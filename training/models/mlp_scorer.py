from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class MLPScorer(nn.Module):
    """
    评分网络：f(state, action) -> score

    输入：
    - state_vec: (B, S)
    - action_vecs: (B, A, K)

    前向时在内部展平成 (B*A, S+K) 送入 MLP，最后再 reshape 回 (B, A)。
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: Tuple[int, int] = (256, 256)) -> None:
        super().__init__()
        input_dim = state_dim + action_dim
        h1, h2 = hidden_sizes
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def forward(self, state_vec: torch.Tensor, action_vecs: torch.Tensor) -> torch.Tensor:
        """
        state_vec: (B, S)
        action_vecs: (B, A, K)
        返回 scores: (B, A)
        """
        b, a, k = action_vecs.shape
        s = state_vec.shape[1]
        # 展平动作维度
        state_expanded = state_vec.unsqueeze(1).expand(-1, a, -1)  # (B, A, S)
        concat = torch.cat([state_expanded, action_vecs], dim=-1)  # (B, A, S+K)
        concat_flat = concat.reshape(b * a, s + k)
        scores_flat = self.net(concat_flat)  # (B*A, 1)
        scores = scores_flat.view(b, a)
        return scores

