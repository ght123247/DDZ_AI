from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

from training.env.ddz_env import DDZEnv
from training.env.encodings import Action
from training.policies.rule_based import RuleBasedConfig, RuleBasedPolicy


def play_one_episode(env: DDZEnv, policy: RuleBasedPolicy) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    """
    使用同一个规则策略控制 4 个座位，自博弈一整局，并收集行为克隆所需的 (state, actions, chosen_idx)。

    返回：
    - state_vecs: 每一步的状态向量列表
    - action_vecs_list: 每一步对应的合法动作矩阵列表（形状不定）
    - chosen_indices: 每一步被选中动作在该步合法动作列表中的索引
    """
    state_vecs: List[np.ndarray] = []
    action_vecs_list: List[np.ndarray] = []
    chosen_indices: List[int] = []

    state = env.reset()
    done = False

    while not done:
        legal_actions: List[Action] = env.get_legal_actions()
        action_vecs = env.encode_actions(legal_actions)

        # 从环境获取当前真实手牌与最近一手出牌，以及规则层合法 Move 列表
        hand_cards = env.get_current_hand_cards()
        legal_moves = env.get_current_legal_moves()
        last_move = env.get_last_move()

        # 通过规则策略在规则层合法出牌列表中选择一个索引，
        # 该索引与 Action 列表顺序一一对应
        action_idx = policy.select_action(hand_cards, last_move, legal_moves=legal_moves)

        state_vecs.append(state.astype(np.float32))
        action_vecs_list.append(action_vecs.astype(np.float32))
        chosen_indices.append(action_idx)

        state, _, done, _ = env.step(action_idx)

    return state_vecs, action_vecs_list, chosen_indices


def save_dataset(
    out_path: Path, all_states: List[np.ndarray], all_action_mats: List[np.ndarray], all_indices: List[int]
) -> None:
    """
    将采集到的数据保存为 npz 格式，方便后续用 DataLoader 加载。
    """
    # 为了方便，将不同步长的动作矩阵展平成一个大矩阵，并记录每步的 offset 与长度。
    offsets = []
    lengths = []
    flat_actions: List[np.ndarray] = []
    offset = 0
    for mat in all_action_mats:
        a = mat.shape[0]
        offsets.append(offset)
        lengths.append(a)
        flat_actions.append(mat)
        offset += a

    if flat_actions:
        actions_concat = np.concatenate(flat_actions, axis=0)
    else:
        actions_concat = np.zeros((0, 0), dtype=np.float32)

    states_arr = np.stack(all_states, axis=0).astype(np.float32)
    indices_arr = np.array(all_indices, dtype=np.int64)
    offsets_arr = np.array(offsets, dtype=np.int64)
    lengths_arr = np.array(lengths, dtype=np.int64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        states=states_arr,
        actions=actions_concat,
        chosen_indices=indices_arr,
        action_offsets=offsets_arr,
        action_lengths=lengths_arr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate behavior cloning dataset via self-play.")
    parser.add_argument("--episodes", type=int, default=100, help="Number of self-play episodes.")
    parser.add_argument("--output", type=str, default="training/data/bc_dataset_v1.npz", help="Output npz path.")
    parser.add_argument("--mode", type=str, default="simple", choices=["simple", "advanced"], help="Rule policy mode.")
    args = parser.parse_args()

    env = DDZEnv()
    policy = RuleBasedPolicy(RuleBasedConfig(mode=args.mode))

    all_states: List[np.ndarray] = []
    all_action_mats: List[np.ndarray] = []
    all_indices: List[int] = []

    for _ in tqdm(range(args.episodes), desc="Self-play episodes"):
        s, a, idx = play_one_episode(env, policy)
        all_states.extend(s)
        all_action_mats.extend(a)
        all_indices.extend(idx)

    out_path = Path(args.output)
    save_dataset(out_path, all_states, all_action_mats, all_indices)
    print(f"Saved {len(all_states)} steps to {out_path}")


if __name__ == "__main__":
    main()

