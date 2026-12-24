from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Transition:
    """
    单步轨迹数据，用于 PPO / Actor-Critic。
    """

    state: np.ndarray  # (S,)
    action_index: int
    legal_action_mask: np.ndarray  # (A,) bool 或 {0,1}
    reward: float
    done: bool
    value: float
    logprob: float


class RolloutBuffer:
    """
    简单的按时间展开的轨迹缓存，用于存储一批自博弈样本。
    """

    def __init__(self) -> None:
        self.transitions: List[Transition] = []

    def add(self, transition: Transition) -> None:
        self.transitions.append(transition)

    def clear(self) -> None:
        self.transitions.clear()

    def as_arrays(self):
        """
        将缓存转换为 numpy 数组，便于后续计算 returns / advantage 等。
        """
        states = np.stack([t.state for t in self.transitions], axis=0)
        action_indices = np.array([t.action_index for t in self.transitions], dtype=np.int64)
        rewards = np.array([t.reward for t in self.transitions], dtype=np.float32)
        dones = np.array([t.done for t in self.transitions], dtype=np.bool_)
        values = np.array([t.value for t in self.transitions], dtype=np.float32)
        logprobs = np.array([t.logprob for t in self.transitions], dtype=np.float32)
        # legal_action_mask 由于 A 不定长，这里先保持为列表
        legal_masks = [t.legal_action_mask for t in self.transitions]
        return states, action_indices, rewards, dones, values, logprobs, legal_masks

