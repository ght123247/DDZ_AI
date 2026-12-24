"""对战策略与评估：支持单网 / 双网 / 4 角色跨编码（v2/v3）公平互测。"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch

from training.env.ddz_env import DDZEnv
from training.env.encodings_v2 import build_action_features_v2, build_state_v2
from training.env.encodings_v3 import build_action_features_v3, build_state_v3
from training.models.q_net import load_four_nets
from training.policies.rule_based import RuleBasedConfig, RuleBasedPolicy


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, env: DDZEnv) -> int:
        return int(self.rng.integers(0, len(env.get_current_legal_moves())))


class RulePolicy:
    def __init__(self, mode: str = "advanced") -> None:
        self.name = f"rule_{mode}"
        self.p = RuleBasedPolicy(RuleBasedConfig(mode=mode))

    def act(self, env: DDZEnv) -> int:
        moves = env.get_current_legal_moves()
        return self.p.select_action(env.get_current_hand_cards(), env.get_last_move(), moves)


class ModelPolicy:
    def __init__(
        self,
        nets: Sequence[torch.nn.Module],
        device: str = "cpu",
        name: str = "model",
        encoding: str = "v3",
    ) -> None:
        assert len(nets) == 4
        self.nets = tuple(n.to(device).eval() for n in nets)
        self.device = device
        self.name = name
        self.encoding = encoding

    @classmethod
    def from_ckpt(cls, path: str, device: str = "cpu") -> "ModelPolicy":
        nets, enc = load_four_nets(path, device)
        return cls(nets, device, name=path, encoding=enc)

    def encode_for_env(self, env: DDZEnv):
        st = env._internal_state
        assert st is not None
        moves = env.get_current_legal_moves()
        if self.encoding == "v3":
            s = build_state_v3(st, env._played_abs, env._bombs_abs)
            a = build_action_features_v3(st, moves, env._played_abs)
        elif self.encoding == "v2":
            s = build_state_v2(st, env._played_abs, env._bombs_abs)
            a = build_action_features_v2(st, moves)
        else:
            raise ValueError(f"unsupported encoding {self.encoding!r} in ModelPolicy")
        role_idx = (st.current_player - st.landlord_id) & 3
        return s, a, role_idx, moves

    @torch.no_grad()
    def act(self, env: DDZEnv) -> int:
        s, a, role_idx, _ = self.encode_for_env(env)
        st = torch.from_numpy(s).to(self.device)
        ac = torch.from_numpy(a).to(self.device)
        return int(torch.argmax(self.nets[role_idx].score_actions(st, ac)).item())


def play_game(env: DDZEnv, landlord_policy, farmer_policy, seed: int) -> str:
    """一局：地主座位用 landlord_policy，农民座位用 farmer_policy。返回 'landlord' / 'farmers'。"""
    env.reset(seed=seed)
    roles = env.get_player_roles()
    done, info = False, {}
    while not done:
        pol = landlord_policy if roles[env.get_current_player_index()] == "landlord" else farmer_policy
        _, _, done, info = env.step(pol.act(env))
    return info["winner"]


def evaluate(agent, opponent, num_games: int, seed: int = 12345) -> Dict[str, float]:
    """agent 分别担任地主（对 3 个 opponent 农民）和农民（对 1 个 opponent 地主）的胜率。"""
    env = DDZEnv(encoding="v3")
    wins_ll = wins_fm = 0
    for g in range(num_games):
        if play_game(env, agent, opponent, seed + g) == "landlord":
            wins_ll += 1
        if play_game(env, opponent, agent, seed + 100000 + g) == "farmers":
            wins_fm += 1
    return {"as_landlord": wins_ll / num_games, "as_farmers": wins_fm / num_games}
