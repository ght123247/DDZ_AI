"""对战策略与评估：模型 / 随机 / 规则策略，用于 baseline 评估和训练期间的监控。"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

from training.env.ddz_env import DDZEnv
from training.models.q_net import QNet, load_role_nets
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
        net: QNet,
        device: str = "cpu",
        name: str = "model",
        farmer_net: Optional[QNet] = None,
    ) -> None:
        self.landlord_net = net.to(device).eval()
        self.farmer_net = (farmer_net if farmer_net is not None else net).to(device).eval()
        self.device = device
        self.name = name

    @classmethod
    def from_ckpt(cls, path: str, device: str = "cpu") -> "ModelPolicy":
        ll, fm = load_role_nets(path, device)
        return cls(ll, device, name=path, farmer_net=fm)

    @torch.no_grad()
    def act(self, env: DDZEnv) -> int:
        s = torch.from_numpy(env.encode_state()).to(self.device)
        a = torch.from_numpy(env.encode_actions()).to(self.device)
        is_ll = env.get_player_roles()[env.get_current_player_index()] == "landlord"
        net = self.landlord_net if is_ll else self.farmer_net
        return int(torch.argmax(net.score_actions(s, a)).item())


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
    env = DDZEnv(encoding="v2")
    wins_ll = wins_fm = 0
    for g in range(num_games):
        if play_game(env, agent, opponent, seed + g) == "landlord":
            wins_ll += 1
        if play_game(env, opponent, agent, seed + 100000 + g) == "farmers":
            wins_fm += 1
    return {"as_landlord": wins_ll / num_games, "as_farmers": wins_fm / num_games}
