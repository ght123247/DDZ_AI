from dataclasses import dataclass
from typing import List

import numpy as np


CARD_POINT_NUM = 15  # 3,4,5,6,7,8,9,10,J,Q,K,A,2,小王,大王


@dataclass
class GameState:
    """
    训练环境内部使用的简化牌局状态表示。

    注意：这里是编码层面的数据结构，不限制你在规则实现中的完整状态，
    只要求能够从完整状态映射/还原到该结构即可。
    """

    self_hand_counts: np.ndarray  # shape: (15,)
    last_move_counts: np.ndarray  # shape: (15,)
    others_card_counts: np.ndarray  # shape: (3,)
    role_one_hot: np.ndarray  # shape: (2,), [地主, 农民]
    current_player_one_hot: np.ndarray  # shape: (4,)
    is_new_round: float  # 1.0 表示新一轮出牌，否则 0.0


@dataclass
class Action:
    """
    单个合法出牌动作的特征，用于编码成向量。

    hand_type_one_hot: 牌型 one-hot 向量，例如 [单张, 对子, 三带一, 顺子, ...]
    card_counts: 出牌的牌面计数向量，长度为 15。
    """

    hand_type_one_hot: np.ndarray  # shape: (H,)
    card_counts: np.ndarray  # shape: (15,)


def build_state_vec(state: GameState) -> np.ndarray:
    """
    将 GameState 编码为一维向量（V1 版本）。

    结构：
    [自己手牌计数15 + 最近一手牌计数15 + 其他三家剩牌数3
     + 身份2 + 当前出牌人one-hot 4 + 是否新一轮1]
    """
    return np.concatenate(
        [
            state.self_hand_counts.astype(np.float32),
            state.last_move_counts.astype(np.float32),
            state.others_card_counts.astype(np.float32),
            state.role_one_hot.astype(np.float32),
            state.current_player_one_hot.astype(np.float32),
            np.array([state.is_new_round], dtype=np.float32),
        ]
    )


def build_action_vec(action: Action) -> np.ndarray:
    """
    将单个 Action 编码为一维向量：
    [牌型 one-hot + 出牌牌面计数(15)]
    """
    return np.concatenate(
        [
            action.hand_type_one_hot.astype(np.float32),
            action.card_counts.astype(np.float32),
        ]
    )


def encode_actions(actions: List[Action]) -> np.ndarray:
    """
    将一组合法动作编码为矩阵，shape = (A, K)。
    若无合法动作，返回 shape = (0, K) 的空矩阵。
    """
    if not actions:
        return np.zeros((0, 0), dtype=np.float32)
    vecs = [build_action_vec(a) for a in actions]
    return np.stack(vecs, axis=0)

