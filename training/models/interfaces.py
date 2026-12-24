from __future__ import annotations

from typing import Protocol

import torch


class PolicyValueNetProtocol(Protocol):
    """
    为 PPO / Actor-Critic 预留的统一接口。
    """

    def forward_scores(self, state_vec: torch.Tensor, action_vecs: torch.Tensor) -> torch.Tensor:
        """
        给定：
        - state_vec: (B, S)
        - action_vecs: (B, A, K)

        返回：
        - scores: (B, A)  未归一化 logits 或 Q 值
        """

    def forward_value(self, state_vec: torch.Tensor) -> torch.Tensor:
        """
        给定：
        - state_vec: (B, S)

        返回：
        - value: (B,)  状态价值估计
        """


class ScorerWrapper(torch.nn.Module, PolicyValueNetProtocol):
    """
    使用已有 MLPScorer 作为 policy head 的简单包装，
    value head 先返回 0（BC 阶段可忽略）。
    """

    def __init__(self, scorer: torch.nn.Module) -> None:
        super().__init__()
        self.scorer = scorer

    def forward_scores(self, state_vec: torch.Tensor, action_vecs: torch.Tensor) -> torch.Tensor:
        return self.scorer(state_vec, action_vecs)

    def forward_value(self, state_vec: torch.Tensor) -> torch.Tensor:
        batch_size = state_vec.shape[0]
        return torch.zeros(batch_size, dtype=state_vec.dtype, device=state_vec.device)

