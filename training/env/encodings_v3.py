"""
编码 V3（高性能版）：在 V2（371/48 维）基础上增加显式战术状态与动作特征。

状态向量（STATE_DIM = 397）：
- V2 基础状态 [0, 371)
- cards_left_exact [371, 387) (16): 4 个相对座位各自 [==1, ==2, ==3, <=5]
- tactical_flags   [387, 393) (6):  [ll==1, ll==2, ll<=5, any_mate==1, any_mate==2, next_is_ll]
- control_flags    [393, 397) (4):  [unseen_has_jokers, unseen_twos/8, unseen_max_rank/17, self_max_ge_unseen]

动作向量（ACTION_DIM = 53）：
- V2 基础动作 [0, 48)
- tactical_action  [48, 53) (5): [is_bomb_on_teammate, is_pass_to_teammate, is_low_single_vs_ll1,
                                  beats_all_unseen_single, rem_distinct_ranks/15]
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from rules.engine import GameState, HandType, Move
from training.env.encodings_v2 import (
    ACTION_DIM as ACTION_DIM_V2,
    ACTION_LAYOUT as ACTION_LAYOUT_V2,
    HAND_SIZE,
    HISTORY_LEN,
    MAX_COUNT,
    NUM_RANKS,
    NUM_TYPES,
    STATE_DIM as STATE_DIM_V2,
    STATE_LAYOUT as STATE_LAYOUT_V2,
    _RANK_INDEX,
    _counts,
    build_action_features_v2,
    build_state_v2,
)

STATE_EXTRA_FIELDS = (
    ("cards_left_exact", 16),
    ("tactical_flags", 6),
    ("control_flags", 4),
)
STATE_DIM = STATE_DIM_V2 + sum(sz for _, sz in STATE_EXTRA_FIELDS)  # 397

STATE_LAYOUT: Dict[str, slice] = dict(STATE_LAYOUT_V2)
_off = STATE_DIM_V2
for _name, _sz in STATE_EXTRA_FIELDS:
    STATE_LAYOUT[_name] = slice(_off, _off + _sz)
    _off += _sz

ACTION_LAYOUT: Dict[str, slice] = dict(ACTION_LAYOUT_V2)
ACTION_LAYOUT["tactical"] = slice(ACTION_DIM_V2, ACTION_DIM_V2 + 5)
ACTION_DIM = ACTION_DIM_V2 + 5  # 53

_INV_15 = 1.0 / 15.0
_INV_17 = 1.0 / 17.0
_UNSEEN_SL = STATE_LAYOUT_V2["unseen"]
_HAND_SL = STATE_LAYOUT_V2["hand"]
_CL_OFF = STATE_LAYOUT["cards_left_exact"].start
_TF_OFF = STATE_LAYOUT["tactical_flags"].start
_CF_OFF = STATE_LAYOUT["control_flags"].start
_REM_SL = ACTION_LAYOUT_V2["remaining"]
_HT_SINGLE = HandType.SINGLE
_HT_BOMB = HandType.BOMB
_HT_ROCKET = HandType.ROCKET


def _max_idx_fast(arr: np.ndarray) -> int:
    # 15 元数组直接从高到低扫比 np.flatnonzero 快得多
    for i in range(14, -1, -1):
        if arr[i] > 0.0:
            return i
    return -1


def _compute_unseen(
    state: GameState,
    hand: np.ndarray,
    played_abs: np.ndarray | None = None,
) -> np.ndarray:
    if played_abs is not None:
        return np.maximum(MAX_COUNT - hand - played_abs.sum(axis=0), 0.0)
    played_total = np.zeros(NUM_RANKS, dtype=np.float32)
    ri = _RANK_INDEX
    for _, mv in state.history:
        if mv.is_pass or not mv.cards:
            continue
        for card in mv.cards:
            played_total[ri[card]] += 1.0
    return np.maximum(MAX_COUNT - hand - played_total, 0.0)


def build_state_v3(
    state: GameState,
    played_abs: np.ndarray | None = None,
    bombs_abs: np.ndarray | None = None,
) -> np.ndarray:
    """编码 V3 状态向量，shape=(STATE_DIM,)。"""
    out = np.zeros(STATE_DIM, dtype=np.float32)
    base = build_state_v2(state, played_abs, bombs_abs)
    out[:STATE_DIM_V2] = base

    cur = state.current_player
    players = state.players
    ll_id = state.landlord_id
    cur_role = players[cur].role

    cl_off = _CL_OFF
    ll_left = len(players[ll_id].hand_cards)
    any_mate_1 = 0.0
    any_mate_2 = 0.0
    for seat in range(4):
        n_left = len(players[seat].hand_cards)
        p = cl_off + ((seat - cur) & 3) * 4
        if n_left == 1:
            out[p] = 1.0
            out[p + 3] = 1.0
            if seat != cur and players[seat].role == cur_role:
                any_mate_1 = 1.0
        elif n_left == 2:
            out[p + 1] = 1.0
            out[p + 3] = 1.0
            if seat != cur and players[seat].role == cur_role:
                any_mate_2 = 1.0
        elif n_left == 3:
            out[p + 2] = 1.0
            out[p + 3] = 1.0
        elif n_left <= 5:
            out[p + 3] = 1.0

    tf_off = _TF_OFF
    out[tf_off] = 1.0 if ll_left == 1 else 0.0
    out[tf_off + 1] = 1.0 if ll_left == 2 else 0.0
    out[tf_off + 2] = 1.0 if ll_left <= 5 else 0.0
    out[tf_off + 3] = any_mate_1
    out[tf_off + 4] = any_mate_2
    out[tf_off + 5] = 1.0 if (((cur + 1) & 3) == ll_id) else 0.0

    hand_norm = base[_HAND_SL]
    unseen_norm = base[_UNSEEN_SL]
    unseen_max = _max_idx_fast(unseen_norm)
    self_max = _max_idx_fast(hand_norm)
    cf_off = _CF_OFF
    out[cf_off] = 1.0 if (unseen_norm[13] + unseen_norm[14]) > 0.0 else 0.0
    out[cf_off + 1] = unseen_norm[12]  # 已经按 8 归一化
    out[cf_off + 2] = ((unseen_max + 3.0) * _INV_17) if unseen_max >= 0 else 0.0
    out[cf_off + 3] = 1.0 if (self_max >= 0 and self_max >= unseen_max) else 0.0
    return out


def build_action_features_v3(
    state: GameState,
    moves: Sequence[Move],
    played_abs: np.ndarray | None = None,
) -> np.ndarray:
    """编码 V3 动作特征矩阵，shape=(len(moves), ACTION_DIM)。"""
    n_moves = len(moves)
    out = np.zeros((n_moves, ACTION_DIM), dtype=np.float32)
    if n_moves == 0:
        return out

    base = build_action_features_v2(state, moves)
    out[:, :ACTION_DIM_V2] = base

    cur = state.current_player
    players = state.players
    ll_id = state.landlord_id
    is_landlord = cur == ll_id
    ll_left = len(players[ll_id].hand_cards)

    last = state.last_move
    lp = state.last_move_player
    last_is_teammate = (
        last is not None
        and not last.is_pass
        and lp is not None
        and lp != cur
        and players[lp].role == players[cur].role
    )

    hand = _counts(players[cur].hand_cards)
    unseen = _compute_unseen(state, hand, played_abs)
    unseen_max = _max_idx_fast(unseen)

    out[:, ACTION_DIM_V2 + 4] = np.count_nonzero(base[:, _REM_SL], axis=1).astype(np.float32) * _INV_15

    check_ll1 = (not is_landlord) and (ll_left == 1)
    ri = _RANK_INDEX
    ht_single = _HT_SINGLE
    ht_bomb = _HT_BOMB
    ht_rocket = _HT_ROCKET
    t_off = ACTION_DIM_V2

    for i, mv in enumerate(moves):
        ht = mv.hand_type
        if last_is_teammate:
            if ht == ht_bomb or ht == ht_rocket:
                out[i, t_off] = 1.0
            elif mv.is_pass or not mv.cards:
                out[i, t_off + 1] = 1.0
        if ht == ht_single and mv.cards:
            r_idx = ri[mv.cards[0]]
            if check_ll1 and r_idx < unseen_max:
                out[i, t_off + 2] = 1.0
            if r_idx >= unseen_max:
                out[i, t_off + 3] = 1.0
    return out


__all__ = [
    "NUM_RANKS",
    "HISTORY_LEN",
    "HAND_SIZE",
    "NUM_TYPES",
    "STATE_DIM",
    "ACTION_DIM",
    "STATE_LAYOUT",
    "ACTION_LAYOUT",
    "build_state_v3",
    "build_action_features_v3",
]
