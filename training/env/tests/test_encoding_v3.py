import numpy as np

from rules.engine import GameState, HandType, Move, PlayerState
from training.env.ddz_env import DDZEnv
from training.env.encodings_v3 import (
    ACTION_DIM,
    ACTION_LAYOUT,
    STATE_DIM,
    STATE_LAYOUT,
    build_action_features_v3,
    build_state_v3,
)


def test_v3_dims_ranges_and_incremental_parity() -> None:
    env = DDZEnv(encoding="v3")
    rng = np.random.default_rng(123)
    for seed in range(5):
        s = env.reset(seed=seed)
        assert s.shape == (STATE_DIM,) == (397,) == (env.state_dim,)
        done = False
        while not done:
            a = env.encode_actions()
            moves = env.get_current_legal_moves()
            assert a.shape == (len(moves), ACTION_DIM) == (len(moves), 53)
            assert np.isfinite(s).all() and s.min() >= 0.0 and s.max() <= 1.0 + 1e-6
            assert np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0 + 1e-6

            # 增量缓存必须与全历史重算完全等价
            s_ref = build_state_v3(env._internal_state)
            a_ref = build_action_features_v3(env._internal_state, moves)
            assert np.allclose(s, s_ref, atol=1e-6)
            assert np.allclose(a, a_ref, atol=1e-6)

            idx = int(rng.integers(0, len(moves)))
            s, _, done, _ = env.step(idx)


def test_v3_tactical_flags_exact() -> None:
    # 场景：地主(0)剩1张 A；farmer_mid(2)刚出 2 且剩1张；farmer_up(3) 轮到出牌，持 3, 5555, BJ
    st = GameState(
        players=[
            PlayerState(["A"], "landlord"),
            PlayerState(["6", "7", "8"], "farmer"),
            PlayerState(["9"], "farmer"),
            PlayerState(["3", "5", "5", "5", "5", "BJ"], "farmer"),
        ],
        current_player=3,
        landlord_id=0,
        last_move=Move(["2"], HandType.SINGLE, meta={"rank": "2", "power": 15}),
        last_move_player=2,
        consecutive_passes=0,
        bottom_cards=["4"] * 8,
    )
    sv = build_state_v3(st)
    tf = sv[STATE_LAYOUT["tactical_flags"]]
    assert tf[0] == 1.0  # ll_left == 1
    assert tf[1] == 0.0  # ll_left == 2
    assert tf[2] == 1.0  # ll_left <= 5
    assert tf[3] == 1.0  # any_teammate_left == 1
    assert tf[5] == 1.0  # next_player (0) is landlord

    moves = [
        Move([], HandType.PASS_MOVE, is_pass=True),
        Move(["5", "5", "5", "5"], HandType.BOMB, meta={"rank": "5", "length": 4, "power": 405}),
        Move(["BJ"], HandType.SINGLE, meta={"rank": "BJ", "power": 16}),
    ]
    af = build_action_features_v3(st, moves)
    tac = af[:, ACTION_LAYOUT["tactical"]]
    # PASS to teammate
    assert tac[0, 1] == 1.0 and tac[0, 0] == 0.0
    # Bomb on teammate
    assert tac[1, 0] == 1.0 and tac[1, 1] == 0.0
    # BJ vs unseen RJ (unseen_max = 14) -> low single vs ll1
    assert tac[2, 2] == 1.0
