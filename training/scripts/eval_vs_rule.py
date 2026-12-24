from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch

from training.env.ddz_env import DDZEnv
from training.env.encodings import Action
from training.models.mlp_scorer import MLPScorer
from training.policies.rule_based import RuleBasedConfig, RuleBasedPolicy


def load_model(ckpt_path: Path, device: str = "cpu") -> MLPScorer:
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dim = ckpt["state_dim"]
    action_dim = ckpt["action_dim"]
    model = MLPScorer(state_dim=state_dim, action_dim=action_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def choose_action_with_model(
    model: MLPScorer, state_vec: np.ndarray, legal_actions: List[Action], device: str = "cpu"
) -> int:
    state_t = torch.from_numpy(state_vec).float().unsqueeze(0).to(device)  # (1, S)
    action_mat = np.stack(
        [np.concatenate([a.hand_type_one_hot, a.card_counts]).astype(np.float32) for a in legal_actions], axis=0
    )
    action_t = torch.from_numpy(action_mat).float().unsqueeze(0).to(device)  # (1, A, K)
    with torch.no_grad():
        scores = model(state_t, action_t)  # (1, A)
    idx = int(scores.argmax(dim=-1).item())
    return idx


def play_match(ckpt_path: Path, episodes: int = 100, device: str = "cpu") -> None:
    """
    使用给定 checkpoint 控制某个座位，与规则策略对战若干局，输出胜率等信息。

    假定 DDZEnv 已经接入完整规则：
    - 每步由 env 决定当前出牌座位（0-3）
    - get_player_roles() 返回每个座位的身份（"landlord"/"farmer"）
    - step() 的 info 中包含 winner（"landlord"/"farmers"/None）
    """
    env = DDZEnv()
    rule_policy = RuleBasedPolicy(RuleBasedConfig(mode="advanced"))
    model = load_model(ckpt_path, device=device)

    # 固定让模型控制座位 0，其余 1/2/3 使用规则策略。
    model_seat = 0

    total_episodes = 0
    model_wins = 0

    for _ in range(episodes):
        state = env.reset()
        done = False

        # 每局角色在 reset 后确定
        roles = env.get_player_roles()
        model_role = roles[model_seat]

        while not done:
            cur_player = env.get_current_player_index()

            # 规则层合法出牌列表（Move），与编码层 Action 顺序一一对应
            legal_moves = env.get_current_legal_moves()

            if cur_player == model_seat:
                # 模型控制当前玩家
                legal_actions = env.get_legal_actions()
                action_idx = choose_action_with_model(model, state, legal_actions, device=device)
            else:
                # 规则策略控制其他玩家
                hand_cards = env.get_current_hand_cards()
                last_move = env.get_last_move()
                action_idx = rule_policy.select_action(hand_cards, last_move, legal_moves=legal_moves)

            state, _, done, info = env.step(action_idx)

        winner = info.get("winner")
        if winner is not None:
            # winner: "landlord" 或 "farmers"
            if (winner == "landlord" and model_role == "landlord") or (
                winner == "farmers" and model_role == "farmer"
            ):
                model_wins += 1

        total_episodes += 1

    win_rate = model_wins / max(total_episodes, 1)
    print(f"Evaluated {total_episodes} episodes. Model seat={model_seat}, role={model_role}.")
    print(f"Model win-rate vs rule-based policy: {win_rate:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BC model vs rule-based baseline.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to BC checkpoint (.pt).")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation games.")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    play_match(Path(args.ckpt), episodes=args.episodes, device=args.device)


if __name__ == "__main__":
    main()

