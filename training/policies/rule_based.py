from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Sequence

from rules.engine import Move, generateAllLegalMoves


@dataclass
class RuleBasedConfig:
    """
    规则策略配置。

    mode:
      - "simple": 尽量非 PASS，优先出牌张数最少的合法牌
      - "advanced": 在 simple 的基础上，尽量不拆炸弹/顺子/飞机，优先出废牌/小牌
    """

    mode: Literal["simple", "advanced"] = "simple"


class RuleBasedPolicy:
    """
    自博弈与行为克隆数据生成阶段使用的规则策略。

    注意：该策略依赖已有的 `rules.engine.generateAllLegalMoves`，
    这里仅做一个启发式的动作选择，不追求最优，只要求“打得像个人”。
    """

    def __init__(self, config: RuleBasedConfig | None = None) -> None:
        self.config = config or RuleBasedConfig()

    def select_action(
        self,
        hand_cards: Sequence[str],
        last_move,
        legal_moves: List[Move] | None = None,
    ) -> int:
        """
        从当前手牌与上家出牌生成所有合法动作，并基于启发式规则选择其索引。

        参数：
        - hand_cards: 当前玩家手牌（字符串列表，如 ["3", "3", "4", ...]）
        - last_move: 上一家出的牌（Move 或 None），传给规则引擎

        返回：
        - 在 legal_moves 列表中的索引
        """
        if legal_moves is None:
            legal_moves = generateAllLegalMoves(hand_cards, last_move)
        if not legal_moves:
            # 理论上 generateAllLegalMoves 至少会返回 PASS
            return 0

        if self.config.mode == "simple":
            return self._select_simple(legal_moves)
        return self._select_advanced(legal_moves)

    @staticmethod
    def _select_simple(legal_moves) -> int:
        """
        简单策略：优先非 PASS，其次按出牌张数从少到多。
        """
        # 先过滤掉 PASS（通常 Move 有 is_pass 或牌列表为空）
        non_pass_indices = [
            i for i, m in enumerate(legal_moves) if getattr(m, "is_pass", False) is False and getattr(m, "cards", [])
        ]
        candidate_indices = non_pass_indices or list(range(len(legal_moves)))

        def move_key(idx: int) -> tuple[int, int]:
            m = legal_moves[idx]
            cards = getattr(m, "cards", [])
            # 出牌张数越少越好，若相同则按牌型枚举值（假设 HandType 可比较）
            hand_type = getattr(m, "hand_type", None)
            hand_type_rank = int(hand_type.value) if hasattr(hand_type, "value") else 0
            return (len(cards), hand_type_rank)

        best_idx = min(candidate_indices, key=move_key)
        return best_idx

    @staticmethod
    def _select_advanced(legal_moves) -> int:
        """
        稍强策略（简单实现版）：
        - 尽量不拆炸弹/顺子/飞机：优先选择牌型为废牌/小单/小对子
        - 避免过早使用炸弹/王炸（除非明显有利）
        - 若无明显“好牌”，退化为 simple
        """
        # 优先级：非 PASS、小单牌/小对子 -> 普通牌型 -> 炸弹/王炸 -> PASS
        def score_move(idx: int) -> tuple[int, int, int]:
            m = legal_moves[idx]
            cards = getattr(m, "cards", [])
            is_pass = getattr(m, "is_pass", False) or len(cards) == 0
            hand_type = getattr(m, "hand_type", None)
            hand_type_name = getattr(hand_type, "name", "")

            # 粗略区分“炸弹/王炸”
            is_bomb_like = hand_type_name in {"BOMB"} or getattr(getattr(m, "meta", {}), "get", lambda *_: False)(
                "is_rocket", False
            )

            # 1) PASS 最差
            if is_pass:
                primary = 3
            # 2) 炸弹/王炸尽量靠后
            elif is_bomb_like:
                primary = 2
            else:
                primary = 0

            # 出牌张数越少越优
            length = len(cards)
            # 次级排序：按牌型枚举值
            hand_type_rank = int(hand_type.value) if hasattr(hand_type, "value") else 0
            return (primary, length, hand_type_rank)

        best_idx = min(range(len(legal_moves)), key=score_move)
        return best_idx

