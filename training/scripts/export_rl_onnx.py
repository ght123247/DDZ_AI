"""
将 4 角色（或双角色）RL checkpoint 导出为 ONNX 模型，并生成跨设备部署元信息与黄金校验向量：
- ddz_landlord.onnx
- ddz_farmer_down.onnx
- ddz_farmer_mid.onnx
- ddz_farmer_up.onnx
- model_spec.json
- golden_vectors.json（含 5 个真实对局状态 + 3 组叫地主样本，用于前端编码器对齐单元测试）

输入（4 个出牌模型一致）：
- state:   (1, state_dim)  float32  （V3 = 397）
- actions: (num_actions, action_dim)  float32  （V3 = 53）
输出：
- scores:  (num_actions,)  float32

示例：
  python -m training.scripts.export_rl_onnx --ckpt training/export/champion.pt --out-dir training/export --bidder-onnx training/export/ddz_bidder.onnx
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from rules.engine import RANK_ORDER, dealInitialHands
from training.env.ddz_env import DDZEnv
from training.env.encodings_v2 import HAND_SIZE, HAND_TYPE_ORDER, HISTORY_LEN, MAX_COUNT, TOTAL_CARDS
from training.env.encodings_v3 import ACTION_DIM, ACTION_LAYOUT, STATE_DIM, STATE_LAYOUT
from training.models.q_net import ROLE_NAMES, load_four_nets
from training.scripts.train_bidder import BID_DIM, encode_bid_hand, extract_pre_bottom_hand


class ActionScorerWrapper(nn.Module):
    """单角色评分网络包装：只算一次 state_net 并 expand 到所有候选动作。"""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.state_net = net.state_net
        self.action_net = net.action_net
        self.head = net.head

    def forward(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        hs = self.state_net(state).expand(actions.shape[0], -1)
        ha = self.action_net(actions)
        return self.head(torch.cat([hs, ha], dim=-1)).squeeze(-1)


def _export_one(net: nn.Module, out_path: Path, state_dim: int, action_dim: int, seed: int):
    wrapper = ActionScorerWrapper(net).eval()
    dummy_state = torch.zeros((1, state_dim), dtype=torch.float32)
    dummy_actions = torch.zeros((8, action_dim), dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_state, dummy_actions),
        out_path.as_posix(),
        input_names=["state", "actions"],
        output_names=["scores"],
        dynamic_axes={
            "actions": {0: "num_actions"},
            "scores": {0: "num_actions"},
        },
        opset_version=17,
        dynamo=False,
    )

    onnx.checker.check_model(onnx.load(out_path.as_posix()))

    sess = ort.InferenceSession(out_path.as_posix(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    max_diff = 0.0
    for n_act in (1, 15, 45):
        s_np = rng.random((1, state_dim), dtype=np.float32)
        a_np = rng.random((n_act, action_dim), dtype=np.float32)
        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(s_np), torch.from_numpy(a_np)).numpy()
        ort_out = sess.run(None, {"state": s_np, "actions": a_np})[0]
        assert ort_out.shape == (n_act,), f"unexpected shape {ort_out.shape} for A={n_act}"
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-4, f"{out_path.name} max_abs_diff={max_diff:.3e} >= 1e-4"

    # 测量 A=30 单步推理延迟（200 次平均）
    s_np = rng.random((1, state_dim), dtype=np.float32)
    a_np = rng.random((30, action_dim), dtype=np.float32)
    for _ in range(20):
        sess.run(None, {"state": s_np, "actions": a_np})
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        sess.run(None, {"state": s_np, "actions": a_np})
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "file": out_path.name,
        "path": out_path.as_posix(),
        "size_mb": round(size_mb, 2),
        "max_abs_diff": float(f"{max_diff:.3e}"),
        "latency_ms_a30": round(avg_ms, 3),
    }, sess


def _serialize_layout(layout: Dict[str, slice]) -> Dict[str, List[int]]:
    return {k: [int(s.start), int(s.stop)] for k, s in layout.items()}


def _build_golden_vectors(sessions: List[ort.InferenceSession], bidder_onnx: Path | None) -> dict:
    env = DDZEnv(encoding="v3")
    play_cases = []

    targets = [
        (11, 0),   # 开局地主领出
        (11, 1),   # 农民下家跟牌
        (11, 6),   # 前期回合
        (23, 25),  # 中期（含完整 8 手历史）
        (37, 45),  # 中后期残局
    ]
    for seed, step_idx in targets:
        env.reset(seed=seed)
        done = False
        for _ in range(step_idx):
            s = env.encode_state()
            a = env.encode_actions()
            ri = (env._internal_state.current_player - env._internal_state.landlord_id) & 3
            scores = sessions[ri].run(None, {"state": s[None, :], "actions": a})[0]
            _, _, done, _ = env.step(int(np.argmax(scores)))
            if done:
                break
        if done:
            continue
        st = env._internal_state
        cur = st.current_player
        ri = (cur - st.landlord_id) & 3
        moves = env.get_current_legal_moves()
        s_vec = env.encode_state()
        a_mat = env.encode_actions()
        scores = sessions[ri].run(None, {"state": s_vec[None, :], "actions": a_mat})[0]

        order = np.argsort(scores)[::-1].tolist()
        keep = order[:8]
        for idx in (len(moves) - 1, 0):
            if idx not in keep and len(keep) < 10:
                keep.append(idx)
        keep = sorted(set(keep))

        play_cases.append({
            "case_id": f"seed{seed}_step{step_idx}",
            "role_idx": int(ri),
            "role_name": ROLE_NAMES[ri],
            "current_player": int(cur),
            "landlord_id": int(st.landlord_id),
            "bottom_cards": list(st.bottom_cards),
            "players_hand_cards": [list(p.hand_cards) for p in st.players],
            "consecutive_passes": int(st.consecutive_passes),
            "last_move_player": int(st.last_move_player) if st.last_move_player is not None else None,
            "last_move": None if st.last_move is None else {
                "cards": list(st.last_move.cards),
                "hand_type": st.last_move.hand_type.name,
                "is_pass": bool(st.last_move.is_pass),
            },
            "history": [
                {
                    "player": int(seat),
                    "cards": list(mv.cards),
                    "hand_type": mv.hand_type.name,
                    "is_pass": bool(mv.is_pass),
                }
                for seat, mv in st.history
            ],
            "state_vec": [round(float(x), 6) for x in s_vec],
            "sample_actions": [
                {
                    "action_index": int(idx),
                    "cards": list(moves[idx].cards),
                    "hand_type": moves[idx].hand_type.name,
                    "is_pass": bool(moves[idx].is_pass),
                    "action_vec": [round(float(x), 6) for x in a_mat[idx]],
                    "expected_score": round(float(scores[idx]), 6),
                }
                for idx in keep
            ],
            "best_action_index": int(np.argmax(scores)),
            "best_action_cards": list(moves[int(np.argmax(scores))].cards),
        })

    bid_cases = []
    if bidder_onnx is not None and bidder_onnx.exists():
        b_sess = ort.InferenceSession(bidder_onnx.as_posix(), providers=["CPUExecutionProvider"])
        for seed in (101, 202, 303):
            st0 = dealInitialHands(seed)
            hand_25 = extract_pre_bottom_hand(st0, st0.landlord_id)
            feat = encode_bid_hand(hand_25)
            prob = float(b_sess.run(None, {"hand_feat": feat[None, :]})[0][0])
            bid_cases.append({
                "seed": seed,
                "hand_25": hand_25,
                "hand_feat": [round(float(x), 6) for x in feat],
                "expected_win_prob": round(prob, 6),
            })

    return {
        "encoding": "v3",
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "bidder_dim": BID_DIM,
        "play_cases": play_cases,
        "bid_cases": bid_cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="training/export")
    ap.add_argument("--bidder-onnx", default="training/export/ddz_bidder.onnx")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nets, enc = load_four_nets(args.ckpt, "cpu")
    assert enc == "v3", f"expected v3 checkpoint, got {enc!r}"
    s_dim, a_dim = int(nets[0].state_dim), int(nets[0].action_dim)

    metrics = {}
    sessions = []
    for idx, role in enumerate(ROLE_NAMES):
        out_path = out_dir / f"ddz_{role}.onnx"
        info, sess = _export_one(nets[idx], out_path, s_dim, a_dim, seed=100 + idx * 101)
        metrics[role] = info
        sessions.append(sess)
        print(f"[{role:11s}] {info}", flush=True)

    bidder_path = Path(args.bidder_onnx) if args.bidder_onnx else None
    spec = {
        "encoding": enc,
        "model_type": getattr(nets[0], "model_type", "resq"),
        "arch": nets[0].arch,
        "state_dim": s_dim,
        "action_dim": a_dim,
        "bidder_dim": BID_DIM,
        "total_cards": TOTAL_CARDS,
        "hand_size_max": HAND_SIZE,
        "history_len": HISTORY_LEN,
        "rank_order": list(RANK_ORDER),
        "max_count": [int(x) for x in MAX_COUNT],
        "hand_type_order": [ht.name for ht in HAND_TYPE_ORDER],
        "role_names": list(ROLE_NAMES),
        "role_routing": "role_idx = (current_player - landlord_id) % 4",
        "state_layout": _serialize_layout(STATE_LAYOUT),
        "action_layout": _serialize_layout(ACTION_LAYOUT),
        "models": metrics,
        "bidder_model": {
            "file": bidder_path.name,
            "input": "hand_feat: float32[batch, 80]",
            "output": "win_prob: float32[batch]",
        } if (bidder_path is not None and bidder_path.exists()) else None,
    }
    spec_path = out_dir / "model_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    golden = _build_golden_vectors(sessions, bidder_path)
    golden_path = out_dir / "golden_vectors.json"
    golden_path.write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {spec_path.as_posix()} and {golden_path.as_posix()} ({len(golden['play_cases'])} play, {len(golden['bid_cases'])} bid cases)", flush=True)


if __name__ == "__main__":
    main()
