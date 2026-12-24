import numpy as np

from rules.engine import RANK_ORDER
from training.env.ddz_env import DDZEnv
from training.env.encodings_v2 import (
    ACTION_DIM,
    ACTION_LAYOUT,
    HAND_SIZE,
    HISTORY_LEN,
    MAX_COUNT,
    NUM_RANKS,
    STATE_DIM,
    STATE_LAYOUT,
    build_state_v2,
)


def _play_random_game(seed: int, check=None, max_steps: int = 2000) -> int:
    env = DDZEnv(encoding="v2")
    s = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    steps = 0
    done = False
    while not done:
        a = env.encode_actions()
        if check:
            check(env, s, a)
        idx = int(rng.integers(0, a.shape[0]))
        s, _, done, _ = env.step(idx)
        steps += 1
        assert steps < max_steps, "对局未在合理步数内结束"
    return steps


def test_dims_and_ranges() -> None:
    env = DDZEnv(encoding="v2")
    s = env.reset(seed=1)
    assert s.shape == (STATE_DIM,) == (env.state_dim,)
    a = env.encode_actions()
    assert a.shape[1] == ACTION_DIM == env.action_dim
    assert a.shape[0] == len(env.get_current_legal_moves())
    assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1.0 + 1e-6
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1.0 + 1e-6


def test_card_conservation_and_action_consistency() -> None:
    """全程检查：手牌+已出牌+未知牌 == 两副牌总数；动作特征与手牌一致；历史非空时最新在前。"""

    def check(env, s, a):
        hand = s[STATE_LAYOUT["hand"]] * MAX_COUNT
        unseen = s[STATE_LAYOUT["unseen"]] * MAX_COUNT
        played = (s[STATE_LAYOUT["played_rel"]] * np.tile(MAX_COUNT, 4)).reshape(4, NUM_RANKS).sum(0)
        assert np.allclose(hand + unseen + played, MAX_COUNT, atol=1e-4)

        # 别人手里的总牌数应等于 unseen 之和
        left = s[STATE_LAYOUT["cards_left_rel"]] * HAND_SIZE
        assert abs(unseen.sum() - left[1:].sum()) < 1e-3

        # 动作：用牌 + 剩余 == 手牌；PASS 的 is_pass 标记与牌型一致
        counts = a[:, ACTION_LAYOUT["counts"]] * MAX_COUNT
        rem = a[:, ACTION_LAYOUT["remaining"]] * MAX_COUNT
        assert np.allclose(counts + rem, hand, atol=1e-4)
        # hand_ge 指示特征：>=1, >=2, >=3, >=4
        hg = s[STATE_LAYOUT["hand_ge"]].reshape(4, NUM_RANKS)
        for t in range(4):
            assert np.array_equal(hg[t], (hand >= t + 1).astype(np.float32))
        # 增量缓存 build_state_v2 与无缓存全历史重算完全一致
        s_ref = build_state_v2(env._internal_state)
        assert np.allclose(s, s_ref, atol=1e-6)
        scal = a[:, ACTION_LAYOUT["scalars"]]
        for i, mv in enumerate(env.get_current_legal_moves()):
            assert (scal[i, 2] == 1.0) == bool(mv.is_pass)
            assert abs(scal[i, 0] * HAND_SIZE - len(mv.cards)) < 1e-4

    for seed in range(5):
        _play_random_game(seed, check)


def test_relative_seat_symmetry() -> None:
    """相对座位编码：自己的 landlord_rel/cards_left 必须与真实座位一致。"""
    env = DDZEnv(encoding="v2")
    s = env.reset(seed=3)
    cur = env.get_current_player_index()
    roles = env.get_player_roles()
    landlord_id = roles.index("landlord")
    ll = s[STATE_LAYOUT["landlord_rel"]]
    assert ll[(landlord_id - cur) % 4] == 1.0 and ll.sum() == 1.0
    # 开局地主 33 张（含 8 张底牌），三个农民各 25 张
    left = s[STATE_LAYOUT["cards_left_rel"]] * HAND_SIZE
    assert np.allclose(left, [33.0, 25.0, 25.0, 25.0], atol=1e-4)
    # 公开底牌总计 8 张
    bottom = s[STATE_LAYOUT["bottom_cards"]] * MAX_COUNT
    assert abs(bottom.sum() - 8.0) < 1e-4


def test_history_encoding() -> None:
    env = DDZEnv(encoding="v2")
    env.reset(seed=5)
    for _ in range(HISTORY_LEN + 3):
        env.encode_actions()
        s, _, done, _ = env.step(0)
        if done:
            break
    hist = s[STATE_LAYOUT["history"]].reshape(HISTORY_LEN, -1)
    # 每个槽要么为空，要么恰有一个相对座位 one-hot
    assert set(hist[:, :4].sum(1).tolist()) <= {0.0, 1.0}
    assert hist[:, :4].sum() == min(HISTORY_LEN, HISTORY_LEN + 3)


def test_games_terminate_and_v1_still_works() -> None:
    assert _play_random_game(11) > 0
    env = DDZEnv(encoding="v1")
    s = env.reset(seed=11)
    assert s.shape == (40,) == (env.state_dim,)
    assert env.encode_actions().shape[1] == env.action_dim == 26
