from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from training.env.encodings import Action, GameState, build_state_vec, encode_actions
from training.env.encodings_v2 import (
    ACTION_DIM as ACTION_DIM_V2,
    STATE_DIM as STATE_DIM_V2,
    build_action_features_v2,
    build_state_v2,
)
from training.env.encodings_v3 import (
    ACTION_DIM as ACTION_DIM_V3,
    STATE_DIM as STATE_DIM_V3,
    build_action_features_v3,
    build_state_v3,
)
from rules.engine import (
    HandType,
    Move as RuleMove,
    GameState as RuleGameState,
    RANK_ORDER,
    applyMove,
    dealInitialHands,
    extractHandCards,
    generateAllLegalMoves_from_state,
    getLastMove,
    getWinner,
    isTerminal,
)


_HAND_TYPE_ORDER: List[HandType] = [
    HandType.PASS_MOVE,
    HandType.SINGLE,
    HandType.PAIR,
    HandType.TRIPLE,
    HandType.TRIPLE_WITH_ONE,
    HandType.TRIPLE_WITH_PAIR,
    HandType.STRAIGHT,
    HandType.DOUBLE_STRAIGHT,
    HandType.TRIPLE_STRAIGHT,
    HandType.BOMB,
    HandType.ROCKET,
]

_RANK_INDEX: Dict[str, int] = {r: i for i, r in enumerate(RANK_ORDER)}


class DDZEnv:
    """
    两副牌四人斗地主训练环境的简化 Gym 接口包装。
    """

    def __init__(self, seed: Optional[int] = None, encoding: str = "v2") -> None:
        if encoding not in ("v1", "v2", "v3"):
            raise ValueError(f"unknown encoding {encoding!r}")
        # v1: 旧 40/26；v2: 371/48；v3: 397/53（含显式战术标志）
        self.encoding = encoding
        self._rng = np.random.default_rng(seed)
        self._internal_state: Optional[RuleGameState] = None
        self._latest_reward: float = 0.0
        self._done: bool = False
        self._info: Dict[str, Any] = {}
        self._current_legal_moves: List[RuleMove] = []
        self._legal_cache: Optional[List[Action]] = None
        self._moves_cache: Optional[List[RuleMove]] = None
        # 按绝对座位增量维护的已出牌与炸弹计数（v2 编码热路径 O(1) 更新）
        self._played_abs = np.zeros((4, len(RANK_ORDER)), dtype=np.float32)
        self._bombs_abs = np.zeros(4, dtype=np.float32)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """开始一局新游戏，返回编码后的初始状态向量。"""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._internal_state = self._init_game_state()
        self._done = False
        self._latest_reward = 0.0
        self._info = {}
        self._current_legal_moves = []
        self._legal_cache = None
        self._moves_cache = None
        self._played_abs.fill(0.0)
        self._bombs_abs.fill(0.0)

        return self.encode_state()

    def step(self, action_index: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """执行当前玩家在合法动作列表中的索引。"""
        assert not self._done, "episode already finished"

        if self.encoding in ("v2", "v3"):
            moves = self.get_current_legal_moves()
        else:
            self.get_legal_actions()
            moves = self._current_legal_moves

        if not moves:
            raise RuntimeError("no legal actions available")
        if not (0 <= action_index < len(moves)):
            raise ValueError(f"invalid action_index {action_index}, legal size={len(moves)}")

        chosen_move = moves[action_index]
        self._apply_action(chosen_move)
        self._legal_cache = None
        self._moves_cache = None

        reward, done, info = self._calc_reward_and_done()
        self._latest_reward = reward
        self._done = done
        self._info = info

        next_state_vec = self.encode_state()
        return next_state_vec, reward, done, info

    def get_current_player_index(self) -> int:
        assert self._internal_state is not None, "internal game state is not initialized"
        return int(self._internal_state.current_player)

    def get_player_roles(self) -> List[str]:
        assert self._internal_state is not None, "internal game state is not initialized"
        return [p.role for p in self._internal_state.players]

    def get_current_hand_cards(self) -> List[str]:
        assert self._internal_state is not None, "internal game state is not initialized"
        cur = self._internal_state.current_player
        return extractHandCards(self._internal_state, cur)

    def get_last_move(self) -> Optional[RuleMove]:
        assert self._internal_state is not None, "internal game state is not initialized"
        return getLastMove(self._internal_state)

    def get_current_legal_moves(self) -> List[RuleMove]:
        """返回规则层当前玩家的全部合法出牌列表（含 PASS）。

        v2 路径直接缓存规则层 Move 列表，跳过无用的 v1 Action 对象构造。
        """
        if self.encoding in ("v2", "v3"):
            if self._moves_cache is None:
                assert self._internal_state is not None, "internal game state is not initialized"
                self._moves_cache = generateAllLegalMoves_from_state(self._internal_state)
                self._current_legal_moves = self._moves_cache
            return self._moves_cache
        self._enumerate_legal_actions()
        return self._current_legal_moves

    def get_legal_actions(self) -> List[Action]:
        return self._enumerate_legal_actions()

    def encode_state(self) -> np.ndarray:
        if self.encoding == "v3":
            assert self._internal_state is not None
            return build_state_v3(self._internal_state, self._played_abs, self._bombs_abs)
        if self.encoding == "v2":
            assert self._internal_state is not None
            return build_state_v2(self._internal_state, self._played_abs, self._bombs_abs)
        gs = self._to_game_state(self._internal_state)
        return build_state_vec(gs)

    @property
    def state_dim(self) -> int:
        if self.encoding == "v3":
            return STATE_DIM_V3
        return STATE_DIM_V2 if self.encoding == "v2" else 40

    @property
    def action_dim(self) -> int:
        if self.encoding == "v3":
            return ACTION_DIM_V3
        return ACTION_DIM_V2 if self.encoding == "v2" else 26

    def encode_actions(self, actions: Optional[List[Action]] = None) -> np.ndarray:
        if self.encoding == "v3":
            assert self._internal_state is not None
            moves = self.get_current_legal_moves()
            return build_action_features_v3(self._internal_state, moves, self._played_abs)
        if self.encoding == "v2":
            assert self._internal_state is not None
            moves = self.get_current_legal_moves()
            return build_action_features_v2(self._internal_state, moves)
        if actions is None:
            actions = self.get_legal_actions()
        return encode_actions(actions)

    def _init_game_state(self) -> RuleGameState:
        seed_int = int(self._rng.integers(0, 2**31 - 1))
        return dealInitialHands(seed=seed_int)

    def _enumerate_legal_actions(self) -> List[Action]:
        if self._legal_cache is not None:
            return self._legal_cache
        actions = self._compute_legal_actions()
        self._legal_cache = actions
        return actions

    def _compute_legal_actions(self) -> List[Action]:
        assert self._internal_state is not None, "internal game state is not initialized"
        raw_legal_moves = generateAllLegalMoves_from_state(self._internal_state)

        filtered_moves: List[RuleMove] = []
        actions: List[Action] = []

        for move in raw_legal_moves:
            hand_type_one_hot = np.zeros(len(_HAND_TYPE_ORDER), dtype=np.float32)
            try:
                type_idx = _HAND_TYPE_ORDER.index(move.hand_type)
            except ValueError:
                continue
            hand_type_one_hot[type_idx] = 1.0

            card_counts = np.zeros(len(RANK_ORDER), dtype=np.float32)
            for c in move.cards:
                idx = _RANK_INDEX.get(c)
                if idx is not None:
                    card_counts[idx] += 1.0

            filtered_moves.append(move)
            actions.append(Action(hand_type_one_hot=hand_type_one_hot, card_counts=card_counts))

        self._current_legal_moves = filtered_moves
        return actions

    def _to_game_state(self, internal_state: Optional[RuleGameState]) -> GameState:
        assert internal_state is not None, "internal game state is not initialized"
        num_ranks = len(RANK_ORDER)
        cur = internal_state.current_player
        players = internal_state.players

        def _cards_to_counts(cards: List[str]) -> np.ndarray:
            counts = np.zeros(num_ranks, dtype=np.float32)
            for c in cards:
                idx = _RANK_INDEX.get(c)
                if idx is not None:
                    counts[idx] += 1.0
            return counts

        self_hand_cards = extractHandCards(internal_state, cur)
        self_counts = _cards_to_counts(self_hand_cards)

        last_move = getLastMove(internal_state)
        if last_move is None or last_move.is_pass:
            last_counts = np.zeros(num_ranks, dtype=np.float32)
        else:
            last_counts = _cards_to_counts(last_move.cards)

        others_counts = np.zeros(3, dtype=np.float32)
        for idx, offset in enumerate(range(1, 4)):
            pid = (cur + offset) % 4
            others_counts[idx] = float(len(players[pid].hand_cards))

        role_one_hot = np.array([1.0, 0.0], dtype=np.float32) if players[cur].role == "landlord" else np.array([0.0, 1.0], dtype=np.float32)
        current_player_one_hot = np.zeros(4, dtype=np.float32)
        current_player_one_hot[cur] = 1.0
        is_new_round = 1.0 if last_move is None else 0.0

        return GameState(
            self_hand_counts=self_counts,
            last_move_counts=last_counts,
            others_card_counts=others_counts,
            role_one_hot=role_one_hot,
            current_player_one_hot=current_player_one_hot,
            is_new_round=is_new_round,
        )

    def _apply_action(self, move: RuleMove) -> None:
        assert self._internal_state is not None, "internal game state is not initialized"
        if not move.is_pass and move.cards:
            cur = self._internal_state.current_player
            row = self._played_abs[cur]
            ri = _RANK_INDEX
            for c in move.cards:
                row[ri[c]] += 1.0
            if move.hand_type in (HandType.BOMB, HandType.ROCKET):
                self._bombs_abs[cur] += 1.0
        self._internal_state = applyMove(self._internal_state, move)

    def _calc_reward_and_done(self) -> Tuple[float, bool, Dict[str, Any]]:
        assert self._internal_state is not None, "internal game state is not initialized"
        done = isTerminal(self._internal_state)
        reward = 0.0
        info: Dict[str, Any] = {}

        if done:
            winner = getWinner(self._internal_state)
            info["winner"] = winner
            if self._internal_state.history:
                last_player_idx, _ = self._internal_state.history[-1]
                last_player_role = self._internal_state.players[last_player_idx].role
                info["last_player"] = last_player_idx
                info["last_player_role"] = last_player_role
                if winner is None:
                    reward = 0.0
                elif (winner == "landlord" and last_player_role == "landlord") or (
                    winner == "farmers" and last_player_role == "farmer"
                ):
                    reward = 1.0
                else:
                    reward = -1.0

        return reward, done, info
