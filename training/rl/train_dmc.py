"""
自博弈 Monte-Carlo 训练（DouZero 式 DMC v3）：
- 地主网（landlord_net）与农民网（farmer_net）完全分离，独立缓冲与 AdamW 优化器。
- 支持 MLP (QNet) 与残差网络 (ResQNet)，历史对手池按 checkpoint 动态加载支持跨架构/跨代对抗。
- 准 on-policy 小滑动缓冲 + 历史对手池 + 规则策略混合（防止遗忘对人类/贪心打法的克制）。
- 支持 Huber / MSE 损失、余弦学习率衰减、探索率平滑衰减、--seed-pool 预填充对手池。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import time
from collections import deque
from pathlib import Path
from queue import Empty

import numpy as np
import torch
import torch.multiprocessing as mp

from training.env.ddz_env import DDZEnv
from training.models.q_net import build_model, load_role_nets, make_dual_checkpoint
from training.policies.rule_based import RuleBasedConfig, RuleBasedPolicy


def _publish(ll: torch.nn.Module, fm: torch.nn.Module, path: Path, version, step: int) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(make_dual_checkpoint(ll, fm, step), tmp)
    os.replace(tmp, path)
    with version.get_lock():
        version.value += 1


def _load_dual_into(path: str, ll: torch.nn.Module, fm: torch.nn.Module) -> bool:
    for _ in range(5):
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            ll.load_state_dict(ck["landlord"])
            fm.load_state_dict(ck["farmer"])
            ll.eval()
            fm.eval()
            return True
        except Exception:
            time.sleep(0.15)
    return False


def _load_dynamic_pair(path: str):
    for _ in range(5):
        try:
            return load_role_nets(path, "cpu")
        except Exception:
            time.sleep(0.15)
    return None, None


def actor_main(
    rank: int,
    args,
    queue,
    version,
    pool_count,
    eps_scale,
    stop,
    weights_path: str,
    pool_dir: str,
) -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed + rank * 1009)
    env = DDZEnv(encoding="v2")
    base_eps = float(np.geomspace(args.eps_min, args.eps_max, max(args.actors, 2))[rank % max(args.actors, 2)])

    cur_ll = build_model(args.model_type, env.state_dim, env.action_dim, **args.arch)
    cur_fm = build_model(args.model_type, env.state_dim, env.action_dim, **args.arch)
    opp_ll = None
    opp_fm = None
    rule_opp = RuleBasedPolicy(RuleBasedConfig(mode="advanced"))

    local_ver = -1
    opp_slot = -1
    games = 0
    while not stop.is_set():
        if version.value != local_ver:
            if _load_dual_into(weights_path, cur_ll, cur_fm):
                local_ver = version.value

        cur_eps = base_eps * float(eps_scale.value)

        # 模式：
        # 0 = 纯自博弈（两方都采集）
        # 1 = 当前地主 vs 历史农民（仅采地主）
        # 2 = 历史地主 vs 当前农民（仅采农民）
        # 3 = 当前地主 vs 规则农民（仅采地主）
        # 4 = 规则地主 vs 当前农民（仅采农民）
        mode = 0
        r_draw = rng.random()
        if args.rule_opp_prob > 0.0 and r_draw < args.rule_opp_prob:
            mode = 3 if rng.random() < 0.5 else 4
        else:
            pc = pool_count.value
            if pc > 0 and r_draw < (args.rule_opp_prob + args.pool_prob):
                if opp_slot < 0 or games % 5 == 0:
                    slot = int(rng.integers(0, min(pc, args.pool_size)))
                    snap = os.path.join(pool_dir, f"pool_{slot}.pt")
                    nl, nf = _load_dynamic_pair(snap)
                    if nl is not None:
                        opp_ll, opp_fm = nl, nf
                        opp_slot = slot
                if opp_ll is not None and opp_fm is not None:
                    mode = 1 if rng.random() < 0.5 else 2

        s = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        roles = env.get_player_roles()
        ll_s, ll_a = [], []
        fm_s, fm_a = [], []
        done, info = False, {}
        while not done:
            is_ll = roles[env.get_current_player_index()] == "landlord"
            use_cur = (
                mode == 0
                or (mode in (1, 3) and is_ll)
                or (mode in (2, 4) and not is_ll)
            )
            use_rule = (mode == 3 and not is_ll) or (mode == 4 and is_ll)

            if use_rule:
                moves = env.get_current_legal_moves()
                idx = rule_opp.select_action(env.get_current_hand_cards(), env.get_last_move(), moves)
            else:
                a = env.encode_actions()
                if local_ver >= 0 and (not use_cur or rng.random() >= cur_eps):
                    net = (cur_ll if is_ll else cur_fm) if use_cur else (opp_ll if is_ll else opp_fm)
                    with torch.no_grad():
                        q = net.score_actions(torch.from_numpy(s), torch.from_numpy(a))
                    idx = int(torch.argmax(q).item())
                else:
                    idx = int(rng.integers(0, a.shape[0]))
                if use_cur:
                    if is_ll:
                        ll_s.append(s)
                        ll_a.append(a[idx])
                    else:
                        fm_s.append(s)
                        fm_a.append(a[idx])
            s, _, done, info = env.step(idx)

        landlord_won = info["winner"] == "landlord"
        ll_t = 1.0 if landlord_won else -1.0
        fm_t = -ll_t
        pack_ll = (np.stack(ll_s), np.stack(ll_a), np.full(len(ll_s), ll_t, dtype=np.float32)) if ll_s else None
        pack_fm = (np.stack(fm_s), np.stack(fm_a), np.full(len(fm_s), fm_t, dtype=np.float32)) if fm_s else None
        queue.put((pack_ll, pack_fm, landlord_won, mode == 0))
        games += 1


class RingBuffer:
    def __init__(self, cap: int, state_dim: int, action_dim: int, device: torch.device) -> None:
        self.cap = cap
        self.device = device
        self.s = torch.zeros((cap, state_dim), device=device)
        self.a = torch.zeros((cap, action_dim), device=device)
        self.t = torch.zeros((cap,), device=device)
        self.ptr = 0
        self.size = 0

    def push(self, st: np.ndarray, ac: np.ndarray, tg: np.ndarray) -> int:
        n = len(tg)
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.cap
        self.s[idx] = torch.from_numpy(st).to(self.device)
        self.a[idx] = torch.from_numpy(ac).to(self.device)
        self.t[idx] = torch.from_numpy(tg).to(self.device)
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)
        return n

    def sample(self, batch: int):
        bi = torch.randint(0, self.size, (batch,), device=self.device)
        return self.s[bi], self.a[bi], self.t[bi]


def _train_role(model: torch.nn.Module, opt, buf: RingBuffer, n_steps: int, batch: int, loss_name: str):
    if n_steps <= 0 or buf.size < batch:
        return 0, None
    model.train()
    last_loss = None
    for i in range(n_steps):
        bs, ba, bt = buf.sample(batch)
        pred = model(bs, ba)
        if loss_name == "huber":
            loss = torch.nn.functional.smooth_l1_loss(pred, bt, beta=0.5)
        else:
            loss = torch.nn.functional.mse_loss(pred, bt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if i == n_steps - 1:
            last_loss = float(loss.item())
    model.eval()
    return n_steps, last_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors", type=int, default=max(os.cpu_count() // 2, 2))
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--out", default="training/runs/default")
    ap.add_argument("--model-type", choices=["mlp", "resq"], default="mlp")
    ap.add_argument("--state-hidden", type=int, default=512)
    ap.add_argument("--action-hidden", type=int, default=256)
    ap.add_argument("--head-hidden", type=int, default=512)
    ap.add_argument("--loss", choices=["mse", "huber"], default="huber")
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--fm-lr-scale", type=float, default=1.0, help="农民网学习率相对倍率")
    ap.add_argument("--ll-buffer", type=int, default=32_768)
    ap.add_argument("--fm-buffer", type=int, default=65_536)
    ap.add_argument("--min-buffer", type=int, default=8_192)
    ap.add_argument("--replay-ratio", type=float, default=2.5)
    ap.add_argument("--sync-every", type=int, default=100)
    ap.add_argument("--pool-every", type=int, default=2500)
    ap.add_argument("--pool-size", type=int, default=16)
    ap.add_argument("--pool-prob", type=float, default=0.25)
    ap.add_argument("--rule-opp-prob", type=float, default=0.05)
    ap.add_argument("--seed-pool", nargs="*", default=[])
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--eval-games", type=int, default=120)
    ap.add_argument("--eps-min", type=float, default=0.01)
    ap.add_argument("--eps-max", type=float, default=0.12)
    ap.add_argument("--eps-end-scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    args.arch = dict(
        state_hidden=args.state_hidden,
        action_hidden=args.action_hidden,
        head_hidden=args.head_hidden,
    )

    out = Path(args.out)
    pool_dir = out / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out / "actor_weights.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probe = DDZEnv(encoding="v2")
    S, K = probe.state_dim, probe.action_dim
    ll_net = build_model(args.model_type, S, K, **args.arch).to(dev)
    fm_net = build_model(args.model_type, S, K, **args.arch).to(dev)
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        ck_mt = ck.get("model_type", "mlp")
        if ck_mt != args.model_type:
            raise ValueError(f"resume checkpoint model_type={ck_mt!r} != --model-type={args.model_type!r}")
        ll_net.load_state_dict(ck["landlord"])
        fm_net.load_state_dict(ck["farmer"])
        step = int(ck.get("step", 0))
    opt_ll = torch.optim.AdamW(ll_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_fm = torch.optim.AdamW(fm_net.parameters(), lr=args.lr * args.fm_lr_scale, weight_decay=args.weight_decay)

    n_params = sum(p.numel() for p in ll_net.parameters())

    # 预填充历史对手池（如跨代种子模型）并固定前 n_seed 个槽位不被覆盖
    seed_paths = [p for p in (args.seed_pool or []) if Path(p).exists()]
    n_seed = min(len(seed_paths), max(args.pool_size - 1, 0))
    for i in range(n_seed):
        shutil.copy2(seed_paths[i], pool_dir / f"pool_{i}.pt")

    ctx = mp.get_context("spawn")
    queue = ctx.Queue(maxsize=2000)
    version = ctx.Value("i", 0)
    pool_count = ctx.Value("i", n_seed)
    eps_scale = ctx.Value("d", 1.0)
    stop = ctx.Event()
    _publish(ll_net, fm_net, weights_path, version, step)
    procs = [
        ctx.Process(
            target=actor_main,
            args=(r, args, queue, version, pool_count, eps_scale, stop, str(weights_path), str(pool_dir)),
            daemon=True,
        )
        for r in range(args.actors)
    ]
    for p in procs:
        p.start()

    buf_ll = RingBuffer(args.ll_buffer, S, K, dev)
    buf_fm = RingBuffer(args.fm_buffer, S, K, dev)

    from training.rl.eval_utils import ModelPolicy, RulePolicy, evaluate

    log_f = open(out / "train_log.csv", "a", newline="")
    log = csv.writer(log_f)
    if log_f.tell() == 0:
        log.writerow(
            ["time", "step", "samples", "games", "lr", "loss_ll", "loss_fm", "recent_ll_wr", "eval_rule_ll", "eval_rule_fm"]
        )

    t0 = time.time()
    total_secs = max(args.minutes * 60.0, 1.0)
    deadline = t0 + total_secs
    games = total_samples = 0
    recent_sp_ll = deque(maxlen=2000)
    loss_ll_ema = loss_fm_ema = None
    last_print = t0
    credit_ll = credit_fm = 0.0
    dyn_slots = max(args.pool_size - n_seed, 1)
    dyn_added = 0
    last_sync_step = last_pool_step = last_eval_step = last_ckpt_step = step
    print(
        f"device={dev} actors={args.actors} model={args.model_type} arch={args.arch} "
        f"params/net={n_params:,} state_dim={S} action_dim={K} loss={args.loss} "
        f"seed_pool={n_seed} rule_opp={args.rule_opp_prob} fm_lr_scale={args.fm_lr_scale}",
        flush=True,
    )

    try:
        while time.time() < deadline:
            new_ll = new_fm = 0
            try:
                for _ in range(200):
                    pack_ll, pack_fm, landlord_won, is_selfplay = queue.get(
                        timeout=0.05 if (new_ll + new_fm) == 0 else 0.0
                    )
                    if pack_ll is not None:
                        new_ll += buf_ll.push(*pack_ll)
                    if pack_fm is not None:
                        new_fm += buf_fm.push(*pack_fm)
                    games += 1
                    if is_selfplay:
                        recent_sp_ll.append(1.0 if landlord_won else 0.0)
            except Empty:
                pass
            total_samples += new_ll + new_fm

            # 余弦学习率与线性探索率衰减
            prog = min((time.time() - t0) / total_secs, 1.0)
            cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt_ll.param_groups:
                pg["lr"] = cur_lr
            for pg in opt_fm.param_groups:
                pg["lr"] = cur_lr * args.fm_lr_scale
            eps_scale.value = 1.0 + (args.eps_end_scale - 1.0) * prog

            did_steps = 0
            if buf_ll.size >= args.min_buffer:
                credit_ll += new_ll * args.replay_ratio / args.batch
                n_ll = int(credit_ll)
                credit_ll -= n_ll
                k, lv = _train_role(ll_net, opt_ll, buf_ll, n_ll, args.batch, args.loss)
                did_steps += k
                if lv is not None:
                    loss_ll_ema = lv if loss_ll_ema is None else 0.9 * loss_ll_ema + 0.1 * lv

            if buf_fm.size >= args.min_buffer:
                credit_fm += new_fm * args.replay_ratio / args.batch
                n_fm = int(credit_fm)
                credit_fm -= n_fm
                k, lv = _train_role(fm_net, opt_fm, buf_fm, n_fm, args.batch, args.loss)
                did_steps += k
                if lv is not None:
                    loss_fm_ema = lv if loss_fm_ema is None else 0.9 * loss_fm_ema + 0.1 * lv

            step += did_steps
            if step - last_sync_step >= args.sync_every:
                last_sync_step = step
                _publish(ll_net, fm_net, weights_path, version, step)

            if step - last_pool_step >= args.pool_every:
                last_pool_step = step
                slot = n_seed + (dyn_added % dyn_slots)
                dyn_added += 1
                snap = pool_dir / f"pool_{slot}.pt"
                tmp = snap.with_suffix(".tmp")
                torch.save(make_dual_checkpoint(ll_net, fm_net, step), tmp)
                os.replace(tmp, snap)
                with pool_count.get_lock():
                    pool_count.value = min(n_seed + dyn_added, args.pool_size)

            if step - last_ckpt_step >= args.ckpt_every:
                last_ckpt_step = step
                ck = make_dual_checkpoint(ll_net, fm_net, step)
                torch.save(ck, out / f"ckpt_{step}.pt")
                torch.save(ck, out / "latest.pt")

            if step - last_eval_step >= args.eval_every:
                last_eval_step = step
                pol_ll = build_model(args.model_type, S, K, **args.arch)
                pol_fm = build_model(args.model_type, S, K, **args.arch)
                pol_ll.load_state_dict({k: v.cpu() for k, v in ll_net.state_dict().items()})
                pol_fm.load_state_dict({k: v.cpu() for k, v in fm_net.state_dict().items()})
                pol = ModelPolicy(pol_ll, "cpu", name="cur", farmer_net=pol_fm)
                r = evaluate(pol, RulePolicy("advanced"), args.eval_games)
                eval_ll, eval_fm = round(r["as_landlord"], 3), round(r["as_farmers"], 3)
                wr = sum(recent_sp_ll) / max(len(recent_sp_ll), 1)
                print(
                    f"[eval] step={step} lr={cur_lr:.1e} pool={pool_count.value} "
                    f"vs rule_advanced: landlord={eval_ll} farmers={eval_fm}",
                    flush=True,
                )
                log.writerow([
                    round(time.time() - t0), step, total_samples, games,
                    f"{cur_lr:.2e}",
                    round(loss_ll_ema or 0, 4), round(loss_fm_ema or 0, 4),
                    round(wr, 3), eval_ll, eval_fm,
                ])
                log_f.flush()

            if time.time() - last_print > 30:
                last_print = time.time()
                el = time.time() - t0
                wr = sum(recent_sp_ll) / max(len(recent_sp_ll), 1)
                print(
                    f"t={el:6.0f}s step={step} games={games} samples/s={total_samples / el:7.0f} "
                    f"lr={cur_lr:.1e} eps_s={eps_scale.value:.2f} "
                    f"loss_ll={round(loss_ll_ema, 4) if loss_ll_ema is not None else None} "
                    f"loss_fm={round(loss_fm_ema, 4) if loss_fm_ema is not None else None} "
                    f"recent_ll_wr={wr:.3f} pool={pool_count.value}",
                    flush=True,
                )
    finally:
        stop.set()
        ck = make_dual_checkpoint(ll_net, fm_net, step)
        torch.save(ck, out / "latest.pt")
        torch.save(ck, out / f"ckpt_{step}.pt")
        for p in procs:
            p.terminate()
        log_f.close()
        print(f"done. step={step} samples={total_samples} games={games}", flush=True)


if __name__ == "__main__":
    main()
