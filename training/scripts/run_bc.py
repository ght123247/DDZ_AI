from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from training.models.mlp_scorer import MLPScorer


class BCDataset(Dataset):
    """
    行为克隆数据集。

    对应 generate_bc_data.py 中保存的 npz 结构：
    - states: (N, S)
    - actions: (M, K)
    - chosen_indices: (N,)
    - action_offsets: (N,)
    - action_lengths: (N,)
    """

    def __init__(self, npz_path: Path) -> None:
        data = np.load(npz_path)
        self.states = data["states"]  # (N, S)
        self.actions = data["actions"]  # (M, K)
        self.chosen_indices = data["chosen_indices"]  # (N,)
        self.action_offsets = data["action_offsets"]  # (N,)
        self.action_lengths = data["action_lengths"]  # (N,)

    def __len__(self) -> int:
        return self.states.shape[0]

    def __getitem__(self, idx: int):
        state = self.states[idx]  # (S,)
        offset = int(self.action_offsets[idx])
        length = int(self.action_lengths[idx])
        actions = self.actions[offset : offset + length]  # (A, K)
        chosen = int(self.chosen_indices[idx])
        return (
            torch.from_numpy(state).float(),
            torch.from_numpy(actions).float(),
            torch.tensor(chosen, dtype=torch.long),
        )


def collate_fn(batch):
    """
    batch: List[(state, actions, chosen)]
    动作数量 A 可能不同，这里简单做“逐样本前向”，不在 collate 里拼接。
    为了简单起见，本脚本采用 per-sample 迭代，而不是单个大 batch。
    """
    return batch


def train_bc(
    dataset_path: Path,
    output_dir: Path,
    batch_size: int = 32,
    lr: float = 1e-3,
    epochs: int = 5,
    device: str = "cpu",
) -> None:
    ds = BCDataset(dataset_path)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    # 从数据集中推断维度
    sample_state, sample_actions, _ = ds[0]
    state_dim = sample_state.shape[0]
    action_dim = sample_actions.shape[1]

    model = MLPScorer(state_dim=state_dim, action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        pbar = tqdm(dl, desc=f"Epoch {epoch}/{epochs}")
        for batch in pbar:
            # batch 是一个 list，每个元素是 (state, actions, chosen)
            batch_loss = 0.0
            batch_correct = 0
            batch_count = 0

            optimizer.zero_grad()

            for state, actions, chosen in batch:
                state = state.to(device).unsqueeze(0)  # (1, S)
                actions = actions.to(device).unsqueeze(0)  # (1, A, K)
                chosen = chosen.to(device).unsqueeze(0)  # (1,)

                scores = model(state, actions)  # (1, A)
                loss = criterion(scores, chosen)
                loss.backward()

                batch_loss += loss.item()
                pred = scores.argmax(dim=-1)
                batch_correct += (pred == chosen).sum().item()
                batch_count += 1
                total_samples += 1

            optimizer.step()

            if batch_count > 0:
                avg_loss = batch_loss / batch_count
                avg_acc = batch_correct / batch_count
            else:
                avg_loss = 0.0
                avg_acc = 0.0

            total_loss += batch_loss
            total_correct += batch_correct

            pbar.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.3f}"})

        epoch_loss = total_loss / max(total_samples, 1)
        epoch_acc = total_correct / max(total_samples, 1)
        print(f"[Epoch {epoch}] loss={epoch_loss:.6f}, acc={epoch_acc:.4f}")

        ckpt_path = output_dir / f"bc_epoch_{epoch}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "state_dim": state_dim,
                "action_dim": action_dim,
            },
            ckpt_path,
        )
        print(f"Saved checkpoint to {ckpt_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BC scorer from self-play dataset.")
    parser.add_argument("--dataset", type=str, default="training/data/bc_dataset_v1.npz", help="Path to npz dataset.")
    parser.add_argument("--out_dir", type=str, default="training/checkpoints", help="Checkpoint output directory.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    train_bc(
        dataset_path=Path(args.dataset),
        output_dir=Path(args.out_dir),
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        device=args.device,
    )


if __name__ == "__main__":
    main()

