"""
GPU 批量推理 4 角色自博弈 DMC 训练引擎（方案 B）：
- CPU Workers (默认 20 进程 × 16 并发局 = 320 局)：共享内存 + Pipe 零拷贝提交推理请求，绝不跑 CPU 神经网络。
- 主进程 (单 GPU 统一循环)：
  1. 批量收集所有就绪 worker 的变长动作评分请求，按 (pool_slot, role_idx) 分组在 BF16 autocast 下调用 GPU score_batch_logits；
  2. 分段 argmax 后毫秒级 Pipe 回复 worker；
  3. 吸收完成的轨迹批写入 4 个角色独立的 GPU RingBuffer(s, a, t, w)；
  4. 按 replay_ratio 使用加权 Huber Loss（归一化权重）更新 4 个独立角色网络，零延迟生效于后续推理。
- 显存对手池：历史快照直接驻留显存（零磁盘 IO），支持 --seed-pool 预填充并固定种子槽位。
- 关键状态加权：一手走完 (w_lethal)、炸队友 (w_bomb_mate)、残局<=3张/队友<=3张 (w_endgame)。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from collections import defaultdict, deque
from multiprocessing import shared_memory
from pathlib import Path
from queue import Empty
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp

from rules.engine import HandType
from training.env.ddz_env import DDZEnv
from training.env.encodings_v3 import ACTION_DIM, STATE_DIM
from training.models.q_net import ROLE_NAMES, build_model, load_four_nets, make_quad_checkpoint
from training.policies.rule_based import RuleBasedConfig, RuleBasedPolicy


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
    off += E * 4
    slots = np.ndarray((E,), dtype=np.int32, buffer=buf, offset=off)
    return st, ac, cnt, roles, slots


def _shm_bytes(E: int, S: int, K: int, max_act: int) -> int:
    return (E * S + max_act * K + E * 3) * 4


def _reset_ep(env: DDZEnv, rng: np.random.Generator, pool_count: int, pool_size: int, pool_prob: float, rule_prob: float):
    s = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    # mode: 0=纯自博弈, 1=当前地主vs历史农民, 2=历史地主vs当前农民, 3=当前地主vs规则农民, 4=规则地主vs当前农民
    mode = 0
    opp_slot = -1
    r = rng.random()
    if rule_prob > 0.0 and r < rule_prob:
        mode = 3 if rng.random() < 0.5 else 4
    elif pool_count > 0 and r < (rule_prob + pool_prob):
        opp_slot = int(rng.integers(0, min(pool_count, pool_size)))
        mode = 1 if rng.random() < 0.5 else 2
    traj = ([], [], [], [])  # 4 个角色，每个元素列表 (s, a, w)
    return s, mode, opp_slot, traj


def _compute_step_info(env: DDZEnv, moves):
    st = env._internal_state
    cur = st.current_player
    ll_id = st.landlord_id
    role_idx = (cur - ll_id) & 3
    is_ll = role_idx == 0
    hand_len = len(st.players[cur].hand_cards)
    can_out = any((not m.is_pass) and len(m.cards) == hand_len for m in moves)

    last = st.last_move
    lp = st.last_move_player
    last_is_mate = (
        last is not None
        and not last.is_pass
        and lp is not None
        and lp != cur
        and st.players[lp].role == st.players[cur].role
    )
    mate_left = len(st.players[lp].hand_cards) if last_is_mate else 99
    ll_left = len(st.players[ll_id].hand_cards)
    next_is_ll = ((cur + 1) & 3) == ll_id
    mate_low3 = last_is_mate and mate_left <= 3
    any_low3 = any(len(p.hand_cards) <= 3 for p in st.players)
    return role_idx, is_ll, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3


def worker_main(
    rank: int,
    args,
    shm_name: str,
    conn,
    req_queue,
    traj_queue,
    pool_count,
    eps_scale,
    stop,
) -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed + rank * 7919)
    E = args.envs_per_worker
    S, K = STATE_DIM, ACTION_DIM
    max_act = args.max_act
    shm = shared_memory.SharedMemory(name=shm_name)
    shm_st, shm_ac, shm_cnt, shm_roles, shm_slots = _shm_views(shm, E, S, K, max_act)

    envs = [DDZEnv(encoding="v3") for _ in range(E)]
    rule_opp = RuleBasedPolicy(RuleBasedConfig(mode="advanced"))
    base_eps = float(np.geomspace(args.eps_min, args.eps_max, max(args.workers, 2))[rank % max(args.workers, 2)])

    # 每环境状态
    pc0 = pool_count.value
    cur_s = []
    modes = []
    opp_slots = []
    trajs = []
    for i in range(E):
        s, m, os_, tr = _reset_ep(envs[i], rng, pc0, args.pool_size, args.pool_prob, args.rule_opp_prob)
        cur_s.append(s)
        modes.append(m)
        opp_slots.append(os_)
        trajs.append(tr)

    # 待发送打包缓冲（按角色累积）
    buf_s = [[] for _ in range(4)]
    buf_a = [[] for _ in range(4)]
    buf_t = [[] for _ in range(4)]
    buf_w = [[] for _ in range(4)]
    n_games_buf = 0
    ll_wins_buf = 0
    sp_games_buf = 0
    sp_ll_wins_buf = 0

    def record_step(
        i: int,
        role_idx: int,
        s: np.ndarray,
        a_row: np.ndarray,
        mv,
        hand_len: int,
        can_out: bool,
        last_is_mate: bool,
        mate_left: int,
        ll_left: int,
        next_is_ll: bool,
        mate_low3: bool,
        any_low3: bool,
    ):
        is_out = (not mv.is_pass) and (len(mv.cards) == hand_len)
        is_bomb_mate = last_is_mate and mv.hand_type in (HandType.BOMB, HandType.ROCKET)
        if can_out:
            w = args.w_lethal
        elif is_bomb_mate:
            w = args.w_bomb_mate
        elif any_low3 or mate_low3:
            w = args.w_endgame
        else:
            w = 1.0
        # 干净收官 / 禁止炸队友与顶队友的微小平局打破奖励（不影响正常胜负博弈）
        bonus = 0.0
        if args.use_shaping:
            if can_out:
                bonus = 0.05 if is_out else -0.20
            elif is_bomb_mate and not is_out:
                bonus = -0.25
            elif last_is_mate and mate_left <= 2 and not is_out and not (next_is_ll and ll_left == 1):
                bonus = 0.08 if mv.is_pass else -0.28
            elif (role_idx != 0) and next_is_ll and ll_left == 1 and not is_out:
                # 地主报单时，上家农民不能放小单/随意 PASS 给地主，鼓励顶 A/2/王 或非单牌
                if mv.hand_type == HandType.SINGLE and mv.cards:
                    bonus = 0.05 if mv.cards[0] in ("A", "2", "BJ", "RJ") else -0.15
                elif mv.is_pass:
                    bonus = -0.30
        trajs[i][role_idx].append((s, a_row, w, bonus))

    def finish_ep(i: int, winner: str):
        nonlocal n_games_buf, ll_wins_buf, sp_games_buf, sp_ll_wins_buf
        ll_won = winner == "landlord"
        n_games_buf += 1
        ll_wins_buf += int(ll_won)
        if modes[i] == 0:
            sp_games_buf += 1
            sp_ll_wins_buf += int(ll_won)
        for r_idx in range(4):
            items = trajs[i][r_idx]
            if not items:
                continue
            target = (1.0 if ll_won else -1.0) if r_idx == 0 else (-1.0 if ll_won else 1.0)
            for sv, av, wv, bv in items:
                buf_s[r_idx].append(sv)
                buf_a[r_idx].append(av)
                buf_t[r_idx].append(target + bv)
                buf_w[r_idx].append(wv)
        if n_games_buf >= args.flush_games:
            packs = []
            for r_idx in range(4):
                if buf_s[r_idx]:
                    packs.append((
                        np.stack(buf_s[r_idx]),
                        np.stack(buf_a[r_idx]),
                        np.asarray(buf_t[r_idx], dtype=np.float32),
                        np.asarray(buf_w[r_idx], dtype=np.float32),
                    ))
                    buf_s[r_idx].clear()
                    buf_a[r_idx].clear()
                    buf_t[r_idx].clear()
                    buf_w[r_idx].clear()
                else:
                    packs.append(None)
            traj_queue.put((packs, n_games_buf, ll_wins_buf, sp_games_buf, sp_ll_wins_buf))
            n_games_buf = ll_wins_buf = sp_games_buf = sp_ll_wins_buf = 0
        s, m, os_, tr = _reset_ep(envs[i], rng, pool_count.value, args.pool_size, args.pool_prob, args.rule_opp_prob)
        cur_s[i] = s
        modes[i] = m
        opp_slots[i] = os_
        trajs[i] = tr

    def apply_action(i: int, idx: int, moves, a_mat, role_idx, use_cur, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3):
        if use_cur:
            record_step(i, role_idx, cur_s[i], a_mat[idx], moves[idx], hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3)
        ns, _, done, info = envs[i].step(idx)
        cur_s[i] = ns
        if done:
            finish_ep(i, info["winner"])

    try:
        while not stop.is_set():
            cur_eps = base_eps * float(eps_scale.value)
            pending = []
            n_req = 0
            total_a = 0

            for i in range(E):
                env = envs[i]
                moves = env.get_current_legal_moves()
                n_m = len(moves)
                role_idx, is_ll, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3 = _compute_step_info(env, moves)
                mode = modes[i]
                use_cur = (
                    mode == 0
                    or (mode in (1, 3) and is_ll)
                    or (mode in (2, 4) and not is_ll)
                )
                use_rule = (mode == 3 and not is_ll) or (mode == 4 and is_ll)

                if n_m == 1:
                    a_mat = env.encode_actions() if use_cur else None
                    apply_action(i, 0, moves, a_mat, role_idx, use_cur, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3)
                    continue

                if use_rule:
                    idx = rule_opp.select_action(env.get_current_hand_cards(), env.get_last_move(), moves)
                    apply_action(i, idx, moves, None, role_idx, False, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3)
                    continue

                if use_cur and rng.random() < cur_eps:
                    a_mat = env.encode_actions()
                    idx = int(rng.integers(0, n_m))
                    apply_action(i, idx, moves, a_mat, role_idx, True, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3)
                    continue

                a_mat = env.encode_actions()
                if total_a + n_m > max_act:
                    if n_req == 0:
                        idx = int(rng.integers(0, n_m))
                        apply_action(i, idx, moves, a_mat, role_idx, use_cur, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3)
                    continue

                shm_st[n_req] = cur_s[i]
                shm_ac[total_a : total_a + n_m] = a_mat
                shm_cnt[n_req] = n_m
                shm_roles[n_req] = role_idx
                shm_slots[n_req] = -1 if use_cur else opp_slots[i]
                pending.append((i, moves, a_mat, role_idx, use_cur, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3))
                n_req += 1
                total_a += n_m

            if n_req > 0:
                req_queue.put((rank, n_req, total_a))
                ans = conn.recv()
                if ans is None:
                    break
                for item, idx in zip(pending, ans):
                    i, moves, a_mat, role_idx, use_cur, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3 = item
                    apply_action(i, int(idx), moves, a_mat, role_idx, use_cur, hand_len, can_out, last_is_mate, mate_left, ll_left, next_is_ll, mate_low3, any_low3)
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            shm.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


class WeightedRingBuffer:
    def __init__(self, cap: int, state_dim: int, action_dim: int, device: torch.device) -> None:
        self.cap = cap
        self.device = device
        self.s = torch.zeros((cap, state_dim), device=device)
        self.a = torch.zeros((cap, action_dim), device=device)
        self.t = torch.zeros((cap,), device=device)
        self.w = torch.ones((cap,), device=device)
        self.ptr = 0
        self.size = 0

    def push(self, st: np.ndarray, ac: np.ndarray, tg: np.ndarray, wt: np.ndarray) -> int:
        n = len(tg)
        idx = (torch.arange(n, device=self.device) + self.ptr) % self.cap
        self.s[idx] = torch.from_numpy(st).to(self.device)
        self.a[idx] = torch.from_numpy(ac).to(self.device)
        self.t[idx] = torch.from_numpy(tg).to(self.device)
        self.w[idx] = torch.from_numpy(wt).to(self.device)
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)
        return n

    def sample(self, batch: int):
        bi = torch.randint(0, self.size, (batch,), device=self.device)
        return self.s[bi], self.a[bi], self.t[bi], self.w[bi]


def _clone_nets_gpu(nets: List[torch.nn.Module], device: torch.device, model_type: str, S: int, K: int, arch: dict):
    out = []
    for n in nets:
        c = build_model(model_type, S, K, **arch).to(device)
        c.load_state_dict({k: v.detach().clone() for k, v in n.state_dict().items()})
        c.eval()
        for p in c.parameters():
            p.requires_grad_(False)
        out.append(c)
    return tuple(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--envs-per-worker", type=int, default=16)
    ap.add_argument("--max-act", type=int, default=16 * 512)
    ap.add_argument("--flush-games", type=int, default=24)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--out", default="training/runs/v3_default")
    ap.add_argument("--model-type", choices=["mlp", "resq"], default="resq")
    ap.add_argument("--state-hidden", type=int, default=384)
    ap.add_argument("--action-hidden", type=int, default=192)
    ap.add_argument("--head-hidden", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--fm-lr-scale", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--buffer", type=int, default=131_072)
    ap.add_argument("--min-buffer", type=int, default=16_384)
    ap.add_argument("--replay-ratio", type=float, default=2.5)
    ap.add_argument("--max-steps-per-iter", type=int, default=4)
    ap.add_argument("--pool-every", type=int, default=5000)
    ap.add_argument("--pool-size", type=int, default=16)
    ap.add_argument("--pool-prob", type=float, default=0.25)
    ap.add_argument("--rule-opp-prob", type=float, default=0.05)
    ap.add_argument("--seed-pool", nargs="*", default=[])
    ap.add_argument("--ckpt-every", type=int, default=25000)
    ap.add_argument("--eps-min", type=float, default=0.01)
    ap.add_argument("--eps-max", type=float, default=0.12)
    ap.add_argument("--eps-end-scale", type=float, default=0.5)
    ap.add_argument("--w-lethal", type=float, default=5.0)
    ap.add_argument("--w-bomb-mate", type=float, default=4.0)
    ap.add_argument("--w-endgame", type=float, default=3.0)
    ap.add_argument("--use-shaping", action="store_true", help="启用干净收官/不炸队友/不顶队友的微小平局打破奖励")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    args.arch = dict(
        state_hidden=args.state_hidden,
        action_hidden=args.action_hidden,
        head_hidden=args.head_hidden,
    )
    if args.max_act < args.envs_per_worker * 512:
        args.max_act = args.envs_per_worker * 512

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    S, K = STATE_DIM, ACTION_DIM
    nets = [build_model(args.model_type, S, K, **args.arch).to(dev) for _ in range(4)]
    step = 0
    if args.resume:
        loaded, enc = load_four_nets(args.resume, str(dev))
        if enc != "v3":
            raise ValueError(f"resume checkpoint encoding={enc!r} != 'v3'")
        for i in range(4):
            nets[i].load_state_dict(loaded[i].state_dict())
        ck_meta = torch.load(args.resume, map_location="cpu", weights_only=False)
        step = int(ck_meta.get("step", 0))
    for n in nets:
        n.eval()

    opts = [
        torch.optim.AdamW(
            nets[i].parameters(),
            lr=args.lr if i == 0 else args.lr * args.fm_lr_scale,
            weight_decay=args.weight_decay,
        )
        for i in range(4)
    ]

    # 显存对手池（零磁盘 IO）
    pool_nets: List[Tuple[torch.nn.Module, ...]] = []
    for sp in (args.seed_pool or []):
        if Path(sp).exists() and len(pool_nets) < max(args.pool_size - 1, 1):
            loaded, enc = load_four_nets(sp, str(dev))
            if enc != "v3":
                print(f"[warn] skip seed-pool {sp}: encoding={enc!r} != 'v3'", flush=True)
                continue
            for m in loaded:
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
            pool_nets.append(loaded)
    n_seed = len(pool_nets)
    dyn_slots = max(args.pool_size - n_seed, 1)
    dyn_added = 0

    buffers = [WeightedRingBuffer(args.buffer, S, K, dev) for _ in range(4)]
    credits = [0.0] * 4
    loss_emas = [None] * 4

    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue(maxsize=args.workers * 4)
    traj_queue = ctx.Queue(maxsize=args.workers * 8)
    pool_count = ctx.Value("i", n_seed)
    eps_scale = ctx.Value("d", 1.0)
    stop = ctx.Event()

    nbytes = _shm_bytes(args.envs_per_worker, S, K, args.max_act)
    pid = os.getpid()
    shms: List[shared_memory.SharedMemory] = []
    shm_views = []
    parent_conns = []
    procs = []

    try:
        for r in range(args.workers):
            name = f"ddz_shm_{pid}_{r}"
            shm = shared_memory.SharedMemory(create=True, size=nbytes, name=name)
            shms.append(shm)
            shm_views.append(_shm_views(shm, args.envs_per_worker, S, K, args.max_act))
            p_conn, c_conn = ctx.Pipe(duplex=True)
            parent_conns.append(p_conn)
            p = ctx.Process(
                target=worker_main,
                args=(r, args, name, c_conn, req_queue, traj_queue, pool_count, eps_scale, stop),
                daemon=True,
            )
            p.start()
            c_conn.close()
            procs.append(p)

        n_params = sum(p.numel() for p in nets[0].parameters())
        print(
            f"device={dev} bf16={use_bf16} workers={args.workers}x{args.envs_per_worker} "
            f"model={args.model_type} arch={args.arch} params/net={n_params:,} (x4={n_params*4:,}) "
            f"S={S} K={K} seed_pool={n_seed} w=({args.w_lethal},{args.w_bomb_mate},{args.w_endgame}) "
            f"fm_lr_scale={args.fm_lr_scale} resume_step={step}",
            flush=True,
        )

        log_f = open(out / "train_log.csv", "a", newline="")
        log = csv.writer(log_f)
        if log_f.tell() == 0:
            log.writerow(["time", "step", "samples", "games", "samples_per_s", "lr", "ll_wr_sp", "loss_ll", "loss_fd", "loss_fm", "loss_fu", "pool"])

        t0 = time.time()
        total_secs = max(args.minutes * 60.0, 1.0)
        deadline = t0 + total_secs
        total_samples = 0
        total_games = 0
        total_inf_reqs = 0
        recent_sp_ll = deque(maxlen=4000)
        last_print = t0
        last_pool_step = last_ckpt_step = step
        t_wait = t_grp = t_gpu = t_rep = t_traj = t_trn = 0.0
        n_iters = 0
        n_batches = 0
        active_pool_slot = 0
        last_slot_rotate = t0

        while time.time() < deadline:
            # 1. 批量 GPU 推理（优先低延迟响应 workers）
            n_iters += 1
            _t0 = time.perf_counter()
            reqs = []
            try:
                reqs.append(req_queue.get(timeout=0.008))
                deadline_drain = time.perf_counter() + 0.002
                while len(reqs) < args.workers:
                    try:
                        reqs.append(req_queue.get_nowait())
                    except Empty:
                        if time.perf_counter() >= deadline_drain:
                            break
            except Empty:
                pass
            _t1 = time.perf_counter()
            t_wait += _t1 - _t0

            if reqs:
                if pool_nets and (time.time() - last_slot_rotate >= 15.0):
                    active_pool_slot = (active_pool_slot + 1) % len(pool_nets)
                    last_slot_rotate = time.time()
                if active_pool_slot >= len(pool_nets):
                    active_pool_slot = 0
                groups: Dict[Tuple[int, int], list] = defaultdict(list)
                answers_by_rank = {rank: [0] * nr for rank, nr, _ in reqs}
                for rank, nr, ta in reqs:
                    st_v, ac_v, cnt_v, role_v, slot_v = shm_views[rank]
                    cnt_arr = cnt_v[:nr]
                    role_arr = role_v[:nr]
                    slot_arr = slot_v[:nr]
                    off = 0
                    for j in range(nr):
                        c = int(cnt_arr[j])
                        # 将所有对手池请求路由到当前活跃历史快照（每 15 秒轮换），避免批被切碎成 60+ 小 kernel
                        sl = active_pool_slot if (int(slot_arr[j]) >= 0 and pool_nets) else -1
                        ri = int(role_arr[j])
                        groups[(sl, ri)].append((rank, j, off, c))
                        off += c
                    total_inf_reqs += nr
                _t2 = time.perf_counter()
                t_grp += _t2 - _t1

                with torch.no_grad():
                    for (sl, ri), items in groups.items():
                        net = nets[ri] if sl < 0 else pool_nets[sl][ri]
                        nb = len(items)
                        tot_a = sum(x[3] for x in items)
                        st_np = np.empty((nb, S), dtype=np.float32)
                        ac_np = np.empty((tot_a, K), dtype=np.float32)
                        cnt_np = np.empty((nb,), dtype=np.int64)
                        p = 0
                        for bi, (rank, j, off, c) in enumerate(items):
                            st_v, ac_v, _, _, _ = shm_views[rank]
                            st_np[bi] = st_v[j]
                            ac_np[p : p + c] = ac_v[off : off + c]
                            cnt_np[bi] = c
                            p += c
                        st_t = torch.from_numpy(st_np).to(dev)
                        ac_t = torch.from_numpy(ac_np).to(dev)
                        cnt_t = torch.from_numpy(cnt_np).to(dev)
                        # 推理使用纯 FP32（小 batch 下比 bf16 autocast 快 ~2×，避免 cast 与 dispatch 开销）
                        logits = net.score_batch_logits(st_t, ac_t, cnt_t)
                        lg_cpu = logits.cpu().numpy()
                        p = 0
                        for bi, (rank, j, _, c) in enumerate(items):
                            # 找到对应 rp（直接存 rp 更快，这里用 dict 映射）
                            answers_by_rank[rank][j] = int(np.argmax(lg_cpu[p : p + c]))
                            p += c
                _t3 = time.perf_counter()
                t_gpu += _t3 - _t2

                for rp, (rank, _, _) in enumerate(reqs):
                    try:
                        parent_conns[rank].send(answers_by_rank[rank])
                    except (BrokenPipeError, OSError):
                        pass
                _t4 = time.perf_counter()
                t_rep += _t4 - _t3
                n_batches += 1

            # 2. 吸收轨迹批
            _tt0 = time.perf_counter()
            new_cnt = [0, 0, 0, 0]
            try:
                for _ in range(16):
                    packs, ng, nll, nsp, nsp_ll = traj_queue.get_nowait()
                    total_games += ng
                    if nsp > 0:
                        wr_batch = nsp_ll / nsp
                        for _ in range(min(nsp, 10)):
                            recent_sp_ll.append(wr_batch)
                    for r_idx in range(4):
                        pk = packs[r_idx]
                        if pk is not None:
                            new_cnt[r_idx] += buffers[r_idx].push(*pk)
            except Empty:
                pass
            total_samples += sum(new_cnt)
            _tt1 = time.perf_counter()
            t_traj += _tt1 - _tt0

            # 3. 学习率 & 探索率衰减
            prog = min((time.time() - t0) / total_secs, 1.0)
            cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
            for i in range(4):
                lr_i = cur_lr if i == 0 else cur_lr * args.fm_lr_scale
                for pg in opts[i].param_groups:
                    pg["lr"] = lr_i
            eps_scale.value = 1.0 + (args.eps_end_scale - 1.0) * prog

            # 4. GPU 加权 Huber 训练（限步防阻塞推理）
            for i in range(4):
                if buffers[i].size < args.min_buffer:
                    continue
                credits[i] += new_cnt[i] * args.replay_ratio / args.batch
                n_do = min(int(credits[i]), args.max_steps_per_iter)
                if n_do <= 0:
                    continue
                credits[i] -= n_do
                net = nets[i]
                opt = opts[i]
                net.train()
                last_lv = None
                for _ in range(n_do):
                    bs, ba, bt, bw = buffers[i].sample(args.batch)
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred = net(bs, ba)
                            per = F.smooth_l1_loss(pred, bt, beta=0.5, reduction="none")
                            loss = (bw * per).sum() / bw.sum().clamp_min(1e-6)
                    else:
                        pred = net(bs, ba)
                        per = F.smooth_l1_loss(pred, bt, beta=0.5, reduction="none")
                        loss = (bw * per).sum() / bw.sum().clamp_min(1e-6)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                    last_lv = float(loss.item())
                net.eval()
                step += n_do
                if last_lv is not None:
                    loss_emas[i] = last_lv if loss_emas[i] is None else 0.9 * loss_emas[i] + 0.1 * last_lv
            t_trn += time.perf_counter() - _tt1

            # 5. 显存对手池快照
            if step - last_pool_step >= args.pool_every:
                last_pool_step = step
                snap = _clone_nets_gpu(nets, dev, args.model_type, S, K, args.arch)
                slot = n_seed + (dyn_added % dyn_slots)
                if slot < len(pool_nets):
                    pool_nets[slot] = snap
                else:
                    pool_nets.append(snap)
                dyn_added += 1
                with pool_count.get_lock():
                    pool_count.value = len(pool_nets)

            # 6. 周期性保存
            if step - last_ckpt_step >= args.ckpt_every:
                last_ckpt_step = step
                ck = make_quad_checkpoint(nets, step, encoding="v3")
                torch.save(ck, out / f"ckpt_{step}.pt")
                torch.save(ck, out / "latest.pt")

            # 7. 打印日志
            now = time.time()
            if now - last_print >= 30.0:
                last_print = now
                el = max(now - t0, 1e-3)
                sps = total_samples / el
                wr = sum(recent_sp_ll) / max(len(recent_sp_ll), 1)
                ls = [round(v, 4) if v is not None else None for v in loss_emas]
                print(
                    f"t={el:6.0f}s step={step:6d} games={total_games:7d} samples/s={sps:7.0f} "
                    f"lr={cur_lr:.1e} eps_s={eps_scale.value:.2f} ll_wr={wr:.3f} "
                    f"loss={ls} pool={len(pool_nets)} "
                    f"[b={round(total_inf_reqs/max(n_batches,1),1)} w={t_wait:.1f} g={t_grp:.1f} gpu={t_gpu:.1f} r={t_rep:.1f} trj={t_traj:.1f} trn={t_trn:.1f}]",
                    flush=True,
                )
                log.writerow([
                    round(el), step, total_samples, total_games, round(sps), f"{cur_lr:.2e}",
                    round(wr, 3), *(round(v, 4) if v is not None else "" for v in loss_emas), len(pool_nets),
                ])
                log_f.flush()
    finally:
        stop.set()
        for pc in parent_conns:
            try:
                pc.send(None)
            except Exception:
                pass
        ck = make_quad_checkpoint(nets, step, encoding="v3")
        torch.save(ck, out / "latest.pt")
        torch.save(ck, out / f"ckpt_{step}.pt")
        for p in procs:
            p.join(timeout=1.5)
            if p.is_alive():
                p.terminate()
        for pc in parent_conns:
            try:
                pc.close()
            except Exception:
                pass
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        try:
            log_f.close()
        except Exception:
            pass
        print(f"done. step={step} samples={total_samples} games={total_games} inf_reqs={total_inf_reqs}", flush=True)


if __name__ == "__main__":
    main()
