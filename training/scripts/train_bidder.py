"""
叫地主模型（BidNet）数据采集、训练、评估与 ONNX 导出。

特征（BID_DIM = 80）：基于地主拿到 8 张底牌**之前**的 25 张初始手牌
- hand_25 / MAX_COUNT (15)
- hand_ge (>=1, >=2, >=3, >=4) (60)
- summary (5): [bomb_cnt/4, joker_cnt/4, two_cnt/8, pair_cnt/12, max_straight_len/12]

用法：
  python -u -m training.scripts.train_bidder --ckpt training/export/champion.pt --games 100000
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from multiprocessing import shared_memory
from pathlib import Path
from queue import Empty
from typing import List, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.multiprocessing as mp
from torch import nn

from rules.engine import RANK_ORDER, GameState, PlayerState, dealInitialHands
from training.env.ddz_env import DDZEnv
from training.env.encodings_v2 import MAX_COUNT, _RANK_INDEX
from training.env.encodings_v3 import ACTION_DIM, STATE_DIM
from training.models.q_net import load_four_nets

BID_DIM = 80


def encode_bid_hand(cards: Sequence[str]) -> np.ndarray:
    """将 25 张初始手牌编码为 80 维 float32 向量。"""
    cnt = np.zeros(15, dtype=np.float32)
    ri = _RANK_INDEX
    for c in cards:
        cnt[ri[c]] += 1.0
    out = np.zeros(BID_DIM, dtype=np.float32)
    out[:15] = cnt / MAX_COUNT
    hg = out[15:75].reshape(4, 15)
    hg[0] = cnt >= 1.0
    hg[1] = cnt >= 2.0
    hg[2] = cnt >= 3.0
    hg[3] = cnt >= 4.0

    # 最长连续单牌（3..A，索引 0..11）
    max_run = 0
    cur_run = 0
    for i in range(12):
        if cnt[i] >= 1.0:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0

    out[75] = min(float((cnt >= 4.0).sum()) / 4.0, 1.0)
    out[76] = float(cnt[13] + cnt[14]) / 4.0
    out[77] = float(cnt[12]) / 8.0
    out[78] = min(float((cnt >= 2.0).sum()) / 12.0, 1.0)
    out[79] = float(max_run) / 12.0
    return out


def extract_pre_bottom_hand(state: GameState, seat: int) -> List[str]:
    """从开局状态还原指定座位拿底牌前的 25 张手牌。"""
    cards = list(state.players[seat].hand_cards)
    if seat == state.landlord_id and state.bottom_cards:
        for b in state.bottom_cards:
            cards.remove(b)
    return cards


class BidNet(nn.Module):
    def __init__(self, in_dim: int = BID_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class BidProbWrapper(nn.Module):
    def __init__(self, model: BidNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, hand_feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(hand_feat))


def _shm_views(shm: shared_memory.SharedMemory, E: int, S: int, K: int, max_act: int):
    buf = shm.buf
    off = 0
    st = np.ndarray((E, S), dtype=np.float32, buffer=buf, offset=off)
    off += E * S * 4
    ac = np.ndarray((max_act, K), dtype=np.float32, buffer=buf, offset=off)
    off += max_act * K * 4
    cnt = np.ndarray((E,), dtype=np.int32, buffer=buf, offset=off)
    off += E * 4
    roles = np.ndarray((E,), dtype=np.int32, buffer=buf, offset=off)
    return st, ac, cnt, roles


def _collect_worker(rank: int, n_envs: int, max_act: int, seed: int, shm_name: str, conn, req_q, res_q, stop):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed + rank * 4999)
    S, K = STATE_DIM, ACTION_DIM
    shm = shared_memory.SharedMemory(name=shm_name)
    shm_st, shm_ac, shm_cnt, shm_roles = _shm_views(shm, n_envs, S, K, max_act)
    envs = [DDZEnv(encoding="v3") for _ in range(n_envs)]
    cur_s = [e.reset(seed=int(rng.integers(0, 2**31 - 1))) for e in envs]
    init_feat = [encode_bid_hand(extract_pre_bottom_hand(e._internal_state, e._internal_state.landlord_id)) for e in envs]

    batch_x, batch_y = [], []
    try:
        while not stop.is_set():
            pending = []
            n_req = 0
            total_a = 0
            for i in range(n_envs):
                env = envs[i]
                moves = env.get_current_legal_moves()
                if len(moves) == 1:
                    ns, _, done, info = env.step(0)
                    cur_s[i] = ns
                    if done:
                        batch_x.append(init_feat[i])
                        batch_y.append(1.0 if info["winner"] == "landlord" else 0.0)
                        cur_s[i] = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                        init_feat[i] = encode_bid_hand(extract_pre_bottom_hand(env._internal_state, env._internal_state.landlord_id))
                    continue
                a_mat = env.encode_actions()
                if total_a + len(moves) > max_act:
                    if n_req == 0:
                        ns, _, done, info = env.step(int(rng.integers(0, len(moves))))
                        cur_s[i] = ns
                        if done:
                            batch_x.append(init_feat[i])
                            batch_y.append(1.0 if info["winner"] == "landlord" else 0.0)
                            cur_s[i] = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                            init_feat[i] = encode_bid_hand(extract_pre_bottom_hand(env._internal_state, env._internal_state.landlord_id))
                    continue
                st = env._internal_state
                shm_st[n_req] = cur_s[i]
                shm_ac[total_a : total_a + len(moves)] = a_mat
                shm_cnt[n_req] = len(moves)
                shm_roles[n_req] = (st.current_player - st.landlord_id) & 3
                pending.append(i)
                n_req += 1
                total_a += len(moves)

            if n_req > 0:
                req_q.put((rank, n_req, total_a))
                ans = conn.recv()
                if ans is None:
                    break
                for i, idx in zip(pending, ans):
                    env = envs[i]
                    ns, _, done, info = env.step(int(idx))
                    cur_s[i] = ns
                    if done:
                        batch_x.append(init_feat[i])
                        batch_y.append(1.0 if info["winner"] == "landlord" else 0.0)
                        cur_s[i] = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                        init_feat[i] = encode_bid_hand(extract_pre_bottom_hand(env._internal_state, env._internal_state.landlord_id))

            if len(batch_x) >= 64:
                res_q.put((np.stack(batch_x), np.asarray(batch_y, dtype=np.float32)))
                batch_x.clear()
                batch_y.clear()
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        shm.close()
        conn.close()


def collect_data(ckpt: str, target_games: int, workers: int, envs_per_worker: int, seed: int):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets, enc = load_four_nets(ckpt, str(dev))
    assert enc == "v3", f"expected v3 champion, got {enc}"
    S, K = STATE_DIM, ACTION_DIM
    max_act = envs_per_worker * 512
    nbytes = (envs_per_worker * S + max_act * K + envs_per_worker * 2) * 4

    ctx = mp.get_context("spawn")
    req_q = ctx.Queue(maxsize=workers * 4)
    res_q = ctx.Queue(maxsize=workers * 8)
    stop = ctx.Event()
    pid = os.getpid()
    shms, views, pconns, procs = [], [], [], []
    xs, ys = [], []
    collected = 0
    t0 = time.time()

    try:
        for r in range(workers):
            name = f"ddz_bid_{pid}_{r}"
            shm = shared_memory.SharedMemory(create=True, size=nbytes, name=name)
            shms.append(shm)
            views.append(_shm_views(shm, envs_per_worker, S, K, max_act))
            pc, cc = ctx.Pipe(duplex=True)
            pconns.append(pc)
            p = ctx.Process(target=_collect_worker, args=(r, envs_per_worker, max_act, seed, name, cc, req_q, res_q, stop), daemon=True)
            p.start()
            cc.close()
            procs.append(p)

        last_log = t0
        while collected < target_games:
            reqs = []
            try:
                reqs.append(req_q.get(timeout=0.008))
                deadline = time.perf_counter() + 0.002
                while len(reqs) < workers:
                    try:
                        reqs.append(req_q.get_nowait())
                    except Empty:
                        if time.perf_counter() >= deadline:
                            break
            except Empty:
                pass

            if reqs:
                groups = defaultdict(list)
                ans_by_rank = {r: [0] * nr for r, nr, _ in reqs}
                for r, nr, _ in reqs:
                    _, _, cnt_v, role_v = views[r]
                    off = 0
                    for j in range(nr):
                        c = int(cnt_v[j])
                        ri = int(role_v[j])
                        groups[ri].append((r, j, off, c))
                        off += c
                with torch.no_grad():
                    for ri, items in groups.items():
                        nb = len(items)
                        tot_a = sum(x[3] for x in items)
                        st_np = np.empty((nb, S), dtype=np.float32)
                        ac_np = np.empty((tot_a, K), dtype=np.float32)
                        cnt_np = np.empty((nb,), dtype=np.int64)
                        p = 0
                        for bi, (r, j, off, c) in enumerate(items):
                            sv, av, _, _ = views[r]
                            st_np[bi] = sv[j]
                            ac_np[p : p + c] = av[off : off + c]
                            cnt_np[bi] = c
                            p += c
                        logits = nets[ri].score_batch_logits(
                            torch.from_numpy(st_np).to(dev),
                            torch.from_numpy(ac_np).to(dev),
                            torch.from_numpy(cnt_np).to(dev),
                        ).cpu().numpy()
                        p = 0
                        for r, j, _, c in items:
                            ans_by_rank[r][j] = int(np.argmax(logits[p : p + c]))
                            p += c
                for r, _, _ in reqs:
                    try:
                        pconns[r].send(ans_by_rank[r])
                    except (BrokenPipeError, OSError):
                        pass

            try:
                for _ in range(16):
                    bx, by = res_q.get_nowait()
                    xs.append(bx)
                    ys.append(by)
                    collected += len(by)
            except Empty:
                pass

            if time.time() - last_log >= 15.0:
                last_log = time.time()
                el = time.time() - t0
                print(f"[collect] {collected}/{target_games} games ({collected/el:.0f} games/s)", flush=True)
    finally:
        stop.set()
        for pc in pconns:
            try:
                pc.send(None)
            except Exception:
                pass
        for p in procs:
            p.join(timeout=1.5)
            if p.is_alive():
                p.terminate()
        for pc in pconns:
            try:
                pc.close()
            except Exception:
                pass
        for shm in shms:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass

    X = np.concatenate(xs, axis=0)[:target_games]
    Y = np.concatenate(ys, axis=0)[:target_games]
    print(f"[collect] done: {len(Y)} games in {time.time()-t0:.1f}s, landlord_wr={Y.mean():.3f}", flush=True)
    return X, Y


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos = y_true == 1.0
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_bidding_winrate(ckpt: str, bidder: BidNet, num_games: int = 500, seed: int = 99999) -> dict:
    """对比：用 BidNet 选 4 人中预测地主胜率最高者当选地主 vs 随机地主。"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets, _ = load_four_nets(ckpt, str(dev))
    bidder = bidder.to(dev).eval()
    env = DDZEnv(encoding="v3")

    def run_set(use_bidder: bool) -> float:
        wins = 0
        for g in range(num_games):
            st0 = dealInitialHands(seed + g)
            if use_bidder:
                # 还原 4 人拿到各自初始 25 张牌，按 BidNet 选最高分当选地主并重新塞回 8 张底牌
                hands_25 = [extract_pre_bottom_hand(st0, i) for i in range(4)]
                feats = np.stack([encode_bid_hand(h) for h in hands_25])
                with torch.no_grad():
                    probs = torch.sigmoid(bidder(torch.from_numpy(feats).to(dev))).cpu().numpy()
                best = int(np.argmax(probs))
                players = []
                for i in range(4):
                    cards = list(hands_25[i])
                    if i == best:
                        cards.extend(st0.bottom_cards)
                    cards.sort(key=lambda c: _RANK_INDEX[c])
                    players.append(PlayerState(cards, "landlord" if i == best else "farmer"))
                st_new = GameState(
                    players=players,
                    current_player=best,
                    landlord_id=best,
                    bottom_cards=list(st0.bottom_cards),
                )
                env.reset(seed=0)
                env._internal_state = st_new
            else:
                env.reset(seed=0)
                env._internal_state = st0

            done = False
            while not done:
                st = env._internal_state
                moves = env.get_current_legal_moves()
                if len(moves) == 1:
                    _, _, done, info = env.step(0)
                    continue
                s = torch.from_numpy(env.encode_state()).to(dev)
                a = torch.from_numpy(env.encode_actions()).to(dev)
                ri = (st.current_player - st.landlord_id) & 3
                with torch.no_grad():
                    idx = int(torch.argmax(nets[ri].score_actions(s, a)).item())
                _, _, done, info = env.step(idx)
            wins += int(info["winner"] == "landlord")
        return wins / num_games

    wr_rand = run_set(False)
    wr_bid = run_set(True)
    return {"random_landlord_wr": round(wr_rand, 4), "bidder_landlord_wr": round(wr_bid, 4), "gain": round(wr_bid - wr_rand, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="training/export/champion.pt")
    ap.add_argument("--games", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--envs-per-worker", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out-dir", default="training/export")
    ap.add_argument("--eval-games", type=int, default=500)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, Y = collect_data(args.ckpt, args.games, args.workers, args.envs_per_worker, args.seed)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(Y))
    n_val = max(len(Y) // 10, 1000)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr = torch.from_numpy(X[tr_idx]).to(dev)
    Y_tr = torch.from_numpy(Y[tr_idx]).to(dev)
    X_va = torch.from_numpy(X[va_idx]).to(dev)
    Y_va_np = Y[va_idx]

    model = BidNet(BID_DIM).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    bs = 1024
    best_auc = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(X_tr), device=dev)
        for p in range(0, len(order), bs):
            bi = order[p : p + bs]
            loss = loss_fn(model(X_tr[bi]), Y_tr[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(X_va)).cpu().numpy()
        auc = roc_auc(Y_va_np, probs)
        acc = float(((probs >= 0.5) == (Y_va_np >= 0.5)).mean())
        print(f"epoch {ep:2d}: val_auc={auc:.4f} val_acc={acc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_probs = torch.sigmoid(model(X_va)).cpu().numpy()
    va_acc = float(((va_probs >= 0.5) == (Y_va_np >= 0.5)).mean())
    qs = np.quantile(va_probs, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    calib = []
    for i in range(5):
        m = (va_probs >= qs[i]) & (va_probs <= qs[i + 1])
        calib.append((round(float(va_probs[m].mean()), 3), round(float(Y_va_np[m].mean()), 3)))
    print(f"best val_auc={best_auc:.4f} val_acc={va_acc:.4f} calib(pred,actual)={calib}", flush=True)

    # 保存 PyTorch checkpoint
    pt_path = out_dir / "bidder.pt"
    torch.save({"model": best_state, "in_dim": BID_DIM, "val_auc": best_auc, "val_acc": va_acc}, pt_path)

    # 导出 ONNX 并验证精度
    cpu_wrapper = BidProbWrapper(BidNet(BID_DIM)).eval()
    cpu_wrapper.model.load_state_dict(best_state)
    onnx_path = out_dir / "ddz_bidder.onnx"
    dummy = torch.zeros((4, BID_DIM), dtype=torch.float32)
    torch.onnx.export(
        cpu_wrapper,
        dummy,
        onnx_path.as_posix(),
        input_names=["hand_feat"],
        output_names=["win_prob"],
        dynamic_axes={"hand_feat": {0: "batch"}, "win_prob": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(onnx_path.as_posix()))
    sess = ort.InferenceSession(onnx_path.as_posix(), providers=["CPUExecutionProvider"])
    test_np = X[va_idx[:32]]
    with torch.no_grad():
        pt_out = cpu_wrapper(torch.from_numpy(test_np)).numpy()
    ort_out = sess.run(None, {"hand_feat": test_np})[0]
    diff = float(np.max(np.abs(pt_out - ort_out)))
    assert diff < 1e-4, f"ddz_bidder.onnx diff={diff}"
    print(f"exported {onnx_path.as_posix()} ({onnx_path.stat().st_size/1024:.1f} KB), max_abs_diff={diff:.3e}", flush=True)

    ev = eval_bidding_winrate(args.ckpt, cpu_wrapper.model, num_games=args.eval_games)
    print(f"[bidder eval {args.eval_games} games] {ev}", flush=True)


if __name__ == "__main__":
    main()
