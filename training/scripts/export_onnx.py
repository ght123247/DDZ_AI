from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from training.models.mlp_scorer import MLPScorer


def load_scorer(ckpt_path: Path, device: str = "cpu") -> MLPScorer:
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dim = ckpt["state_dim"]
    action_dim = ckpt["action_dim"]
    model = MLPScorer(state_dim=state_dim, action_dim=action_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def export_to_onnx(ckpt_path: Path, onnx_path: Path, device: str = "cpu") -> None:
    model = load_scorer(ckpt_path, device=device)

    # 构造 dummy 输入
    # 这里假设 state_dim 与 action_dim 可由 checkpoint 推断
    with torch.no_grad():
        dummy_state = torch.zeros(1, model.net[0].in_features - 1, dtype=torch.float32).to(device)
    # 为避免依赖 net 结构的细节，我们重新从 ckpt 读一次维度
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dim = ckpt["state_dim"]
    action_dim = ckpt["action_dim"]

    dummy_state = torch.zeros(1, state_dim, dtype=torch.float32).to(device)  # (1, S)
    dummy_actions = torch.zeros(1, 4, action_dim, dtype=torch.float32).to(device)  # (1, A, K)，假设最多 4 个候选动作

    input_names = ["state", "actions"]
    output_names = ["scores"]

    torch.onnx.export(
        model,
        (dummy_state, dummy_actions),
        onnx_path.as_posix(),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={
            "state": {0: "batch"},
            "actions": {0: "batch", 1: "num_actions"},
            "scores": {0: "batch", 1: "num_actions"},
        },
        opset_version=17,
    )

    print(f"Exported ONNX model to {onnx_path}")

    # 使用 onnxruntime 做一次简单验证
    onnx_model = onnx.load(onnx_path.as_posix())
    onnx.checker.check_model(onnx_model)

    ort_session = ort.InferenceSession(onnx_path.as_posix())
    state_np = np.zeros((1, state_dim), dtype=np.float32)
    actions_np = np.zeros((1, 4, action_dim), dtype=np.float32)
    ort_outputs = ort_session.run(None, {"state": state_np, "actions": actions_np})
    print(f"ONNX forward ok, output shape: {ort_outputs[0].shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BC scorer checkpoint to ONNX.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to BC checkpoint (.pt).")
    parser.add_argument("--out", type=str, default="training/export/bc_scorer_v1.onnx", help="Output ONNX path.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    onnx_path = Path(args.out)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    export_to_onnx(ckpt_path, onnx_path, device=args.device)


if __name__ == "__main__":
    main()

