"""
将双网 RL checkpoint（QNet / ResQNet）导出为两个 ONNX 模型：
- ddz_landlord.onnx
- ddz_farmer.onnx

输入：
- state:   (1, state_dim)  float32
- actions: (num_actions, action_dim)  float32
输出：
- scores:  (num_actions,)  float32

示例：
  python -m training.scripts.export_rl_onnx --ckpt training/export/champion.pt --out-dir training/export
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from training.models.q_net import load_role_nets


class ActionScorerWrapper(nn.Module):
    """包装单角色评分网络：单次计算 state_net 并 broadcast 到所有候选动作。"""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.state_net = net.state_net
        self.action_net = net.action_net
        self.head = net.head

    def forward(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        hs = self.state_net(state).expand(actions.shape[0], -1)
        ha = self.action_net(actions)
        return self.head(torch.cat([hs, ha], dim=-1)).squeeze(-1)


def _export_one(net: nn.Module, out_path: Path, state_dim: int, action_dim: int, seed: int) -> dict:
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

    onnx_model = onnx.load(out_path.as_posix())
    onnx.checker.check_model(onnx_model)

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

    # 测量 A=30 单步推理耗时（200 次平均）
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
        "file": out_path.as_posix(),
        "size_mb": round(size_mb, 2),
        "max_abs_diff": max_diff,
        "latency_ms_a30": round(avg_ms, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="training/export")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ll_net, fm_net = load_role_nets(args.ckpt, "cpu")
    s_dim, a_dim = int(ll_net.state_dim), int(ll_net.action_dim)

    r_ll = _export_one(ll_net, out_dir / "ddz_landlord.onnx", s_dim, a_dim, seed=101)
    r_fm = _export_one(fm_net, out_dir / "ddz_farmer.onnx", s_dim, a_dim, seed=202)
    print(f"model_type={getattr(ll_net, 'model_type', 'mlp')} arch={ll_net.arch} state_dim={s_dim} action_dim={a_dim}")
    print("landlord:", r_ll)
    print("farmer:  ", r_fm)


if __name__ == "__main__":
    main()
