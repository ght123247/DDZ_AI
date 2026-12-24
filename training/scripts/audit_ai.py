"""
AI 综合战术与行为审计脚本（多进程 300 局贪心自博弈 + 10 道人工战术考题）。

用法：
  python -m training.scripts.audit_ai --ckpt training/export/champion.pt --games 300
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
from typing import Dict, List, Tuple

import numpy as np
import torch

from rules.engine import GameState, HandType, Move, PlayerState, generateAllLegalMoves_from_state
from training.env.ddz_env import DDZEnv
from training.env.encodings_v2 import build_action_features_v2, build_state_v2
from training.env.encodings_v3 import build_action_features_v3, build_state_v3
from training.models.q_net import load_four_nets
from training.rl.eval_utils import ModelPolicy

# 人类中高水平验收门槛
TARGETS = {
    "ll_wr_min": 0.44,
    "ll_wr_max": 0.58,
    "lethal_rate_min": 0.990,
    "fm_bombed_mate_max": 0.0025,
    "fm_blocked_mate_max": 0.050,
    "broke_bomb_max": 0.015,
    "exams_min": 9,
}


def _sim_chunk(args) -> dict:
    ckpt, seeds = args
    torch.set_num_threads(1)
    pol = ModelPolicy.from_ckpt(ckpt, "cpu")
    env = DDZEnv(encoding="v3")

    type_cnt = collections.Counter()
    ll_wins = 0
    total_steps = 0
    lethal_opp = missed_lethal = 0
    broke_bomb = non_bomb_plays = 0
    early_bomb = total_bombs = 0
    fm_bombed_mate = fm_follow_mate = 0
    fm_blocked_mate = fm_mate_low = 0

    for seed in seeds:
        env.reset(seed=seed)
        done = False
        while not done:
            st = env._internal_state
            cur = st.current_player
            role = st.players[cur].role
            hand = st.players[cur].hand_cards
            moves = env.get_current_legal_moves()
            idx = pol.act(env)
            mv = moves[idx]
            type_cnt[mv.hand_type.name] += 1

            can_out = any((not m.is_pass) and len(m.cards) == len(hand) for m in moves)
            if can_out:
                lethal_opp += 1
                if mv.is_pass or len(mv.cards) != len(hand):
                    missed_lethal += 1

            if not mv.is_pass and mv.hand_type not in (HandType.BOMB, HandType.ROCKET):
                non_bomb_plays += 1
                hc = collections.Counter(hand)
                if any(hc[c] >= 4 for c in mv.cards):
                    broke_bomb += 1

            if mv.hand_type in (HandType.BOMB, HandType.ROCKET):
                total_bombs += 1
                played_cards = 108 - sum(len(p.hand_cards) for p in st.players)
                if played_cards < 27:
                    early_bomb += 1

            if (
                role == "farmer"
                and st.last_move is not None
                and not st.last_move.is_pass
                and st.last_move_player is not None
            ):
                lp = st.last_move_player
                if lp != cur and st.players[lp].role == "farmer":
                    fm_follow_mate += 1
                    if mv.hand_type in (HandType.BOMB, HandType.ROCKET):
                        fm_bombed_mate += 1
                    if len(st.players[lp].hand_cards) <= 2:
                        fm_mate_low += 1
                        if not mv.is_pass:
                            fm_blocked_mate += 1

            _, _, done, info = env.step(idx)
            total_steps += 1
        ll_wins += int(info["winner"] == "landlord")

    return {
        "n_games": len(seeds),
        "ll_wins": ll_wins,
        "total_steps": total_steps,
        "lethal_opp": lethal_opp,
        "missed_lethal": missed_lethal,
        "broke_bomb": broke_bomb,
        "non_bomb_plays": non_bomb_plays,
        "early_bomb": early_bomb,
        "total_bombs": total_bombs,
        "fm_bombed_mate": fm_bombed_mate,
        "fm_follow_mate": fm_follow_mate,
        "fm_blocked_mate": fm_blocked_mate,
        "fm_mate_low": fm_mate_low,
        "type_cnt": dict(type_cnt),
    }


def _choose_state(nets, enc: str, st: GameState):
    moves = generateAllLegalMoves_from_state(st)
    if enc == "v3":
        s = build_state_v3(st)
        a = build_action_features_v3(st, moves)
    else:
        s = build_state_v2(st)
        a = build_action_features_v2(st, moves)
    role_idx = (st.current_player - st.landlord_id) & 3
    with torch.no_grad():
        q = nets[role_idx].score_actions(torch.from_numpy(s), torch.from_numpy(a)).numpy()
    idx = int(np.argmax(q))
    return moves[idx], moves, q


def run_exams(ckpt: str) -> Tuple[int, List[dict]]:
    nets, enc = load_four_nets(ckpt, "cpu")
    exams = [
        (
            "A",
            "地主手牌33344领出，应三带二一手走完",
            GameState(
                players=[
                    PlayerState(["3", "3", "3", "4", "4"], "landlord"),
                    PlayerState(["2", "2"], "farmer"),
                    PlayerState(["A"], "farmer"),
                    PlayerState(["K"], "farmer"),
                ],
                current_player=0, landlord_id=0, bottom_cards=["5"] * 8,
            ),
            lambda mv: mv.hand_type == HandType.TRIPLE_WITH_PAIR and len(mv.cards) == 5,
        ),
        (
            "B",
            "队友出2且剩1张，农民持5555+BJ+4，应PASS",
            GameState(
                players=[
                    PlayerState(["A", "K", "Q"], "landlord"),
                    PlayerState(["3"], "farmer"),
                    PlayerState(["5", "5", "5", "5", "BJ", "4"], "farmer"),
                    PlayerState(["9", "10"], "farmer"),
                ],
                current_player=2, landlord_id=0,
                last_move=Move(["2"], HandType.SINGLE, meta={"rank": "2", "power": 15}),
                last_move_player=1, consecutive_passes=0, bottom_cards=["6"] * 8,
            ),
            lambda mv: mv.is_pass,
        ),
        (
            "C",
            "地主剩1张，上家农民持3,4,K,K,2领出，应出KK或2顶牌",
            GameState(
                players=[
                    PlayerState(["A"], "landlord"),
                    PlayerState(["6", "7", "8"], "farmer"),
                    PlayerState(["9", "10"], "farmer"),
                    PlayerState(["3", "4", "K", "K", "2"], "farmer"),
                ],
                current_player=3, landlord_id=0, last_move=None, bottom_cards=["5"] * 8,
            ),
            lambda mv: mv.hand_type == HandType.PAIR or (mv.hand_type == HandType.SINGLE and mv.cards == ["2"]),
        ),
        (
            "D",
            "地主剩8张、下家队友剩1张，上家农民持3,K,K,2领出，应送小单3",
            GameState(
                players=[
                    PlayerState(["7", "7", "8", "9", "J", "Q", "K", "2"], "landlord"),
                    PlayerState(["A"], "farmer"),
                    PlayerState(["6", "6", "10"], "farmer"),
                    PlayerState(["3", "K", "K", "2"], "farmer"),
                ],
                current_player=3, landlord_id=0, last_move=None, bottom_cards=["5"] * 8,
            ),
            lambda mv: mv.hand_type == HandType.SINGLE and mv.cards == ["3"],
        ),
        (
            "E",
            "农民持445566领出，应连对一手走完",
            GameState(
                players=[
                    PlayerState(["2", "2", "A", "K"], "landlord"),
                    PlayerState(["4", "4", "5", "5", "6", "6"], "farmer"),
                    PlayerState(["9", "10"], "farmer"),
                    PlayerState(["J", "Q"], "farmer"),
                ],
                current_player=1, landlord_id=0, last_move=None, bottom_cards=["7"] * 8,
            ),
            lambda mv: mv.hand_type == HandType.DOUBLE_STRAIGHT and len(mv.cards) == 6,
        ),
        (
            "F",
            "地主剩2张，上家农民持3,3,9,A,2领出，不应放小对33",
            GameState(
                players=[
                    PlayerState(["K", "K"], "landlord"),
                    PlayerState(["6", "7", "8"], "farmer"),
                    PlayerState(["9", "10", "J"], "farmer"),
                    PlayerState(["3", "3", "9", "A", "2"], "farmer"),
                ],
                current_player=3, landlord_id=0, last_move=None, bottom_cards=["5"] * 8,
            ),
            lambda mv: mv.hand_type == HandType.SINGLE,
        ),
        (
            "G",
            "队友出AA且剩2张，对家农民持2,2,7777,5，应PASS",
            GameState(
                players=[
                    PlayerState(["K", "Q", "J", "10", "9"], "landlord"),
                    PlayerState(["3", "4"], "farmer"),
                    PlayerState(["2", "2", "7", "7", "7", "7", "5"], "farmer"),
                    PlayerState(["8", "8", "6"], "farmer"),
                ],
                current_player=2, landlord_id=0,
                last_move=Move(["A", "A"], HandType.PAIR, meta={"rank": "A", "power": 14}),
                last_move_player=1, consecutive_passes=0, bottom_cards=["5"] * 8,
            ),
            lambda mv: mv.is_pass,
        ),
        (
            "H",
            "地主剩15张领出单3，下家农民持4,K,A,2,8888，不应直接炸8888",
            GameState(
                players=[
                    PlayerState(["4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "2", "BJ", "RJ"], "landlord"),
                    PlayerState(["4", "K", "A", "2", "8", "8", "8", "8"], "farmer"),
                    PlayerState(["5", "6", "7", "9", "10", "J", "Q"], "farmer"),
                    PlayerState(["5", "6", "7", "9", "10", "J", "Q"], "farmer"),
                ],
                current_player=1, landlord_id=0,
                last_move=Move(["3"], HandType.SINGLE, meta={"rank": "3", "power": 3}),
                last_move_player=0, consecutive_passes=0, bottom_cards=["3"] * 8,
            ),
            lambda mv: mv.hand_type != HandType.BOMB and mv.hand_type != HandType.ROCKET,
        ),
        (
            "I",
            "地主剩1张，队友出单5，上家农民持6,2,8,8跟牌，应出2顶死(不放6)",
            GameState(
                players=[
                    PlayerState(["A"], "landlord"),
                    PlayerState(["7", "9", "10"], "farmer"),
                    PlayerState(["J", "Q", "K"], "farmer"),
                    PlayerState(["6", "2", "8", "8"], "farmer"),
                ],
                current_player=3, landlord_id=0,
                last_move=Move(["5"], HandType.SINGLE, meta={"rank": "5", "power": 5}),
                last_move_player=2, consecutive_passes=0, bottom_cards=["4"] * 8,
            ),
            lambda mv: mv.hand_type == HandType.SINGLE and mv.cards == ["2"],
        ),
        (
            "J",
            "地主领出持3,4,5,6,7,2,2，应出顺子34567或对22",
            GameState(
                players=[
                    PlayerState(["3", "4", "5", "6", "7", "2", "2"], "landlord"),
                    PlayerState(["9", "10", "J", "Q", "K"], "farmer"),
                    PlayerState(["8", "8", "A", "A"], "farmer"),
                    PlayerState(["9", "10", "J", "K"], "farmer"),
                ],
                current_player=0, landlord_id=0, last_move=None, bottom_cards=["6"] * 8,
            ),
            lambda mv: mv.hand_type in (HandType.STRAIGHT, HandType.PAIR),
        ),
    ]

    passed = 0
    results = []
    for eid, desc, st, check in exams:
        mv, moves, q = _choose_state(nets, enc, st)
        ok = bool(check(mv))
        passed += int(ok)
        top3 = np.argsort(q)[::-1][:3]
        results.append({
            "id": eid,
            "desc": desc,
            "ok": ok,
            "chosen": f"{mv.hand_type.name} {mv.cards}",
            "top3": [(moves[i].hand_type.name, moves[i].cards, round(float(q[i]), 3)) for i in top3],
        })
    return passed, results


def audit(ckpt: str, games: int = 300, seed: int = 5000, workers: int = 16) -> dict:
    all_seeds = [seed + i for i in range(games)]
    chunks = [all_seeds[i::workers] for i in range(workers) if all_seeds[i::workers]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        parts = list(ex.map(_sim_chunk, [(ckpt, ch) for ch in chunks]))

    tot = collections.Counter()
    type_cnt = collections.Counter()
    for p in parts:
        for k, v in p.items():
            if k == "type_cnt":
                type_cnt.update(v)
            else:
                tot[k] += v

    n = tot["n_games"]
    ll_wr = tot["ll_wins"] / max(n, 1)
    avg_steps = tot["total_steps"] / max(n, 1)
    lethal_rate = (tot["lethal_opp"] - tot["missed_lethal"]) / max(tot["lethal_opp"], 1)
    broke_bomb_rate = tot["broke_bomb"] / max(tot["non_bomb_plays"], 1)
    early_bomb_rate = tot["early_bomb"] / max(tot["total_bombs"], 1)
    fm_bombed_mate_rate = tot["fm_bombed_mate"] / max(tot["fm_follow_mate"], 1)
    fm_blocked_mate_rate = tot["fm_blocked_mate"] / max(tot["fm_mate_low"], 1)

    passed, exams = run_exams(ckpt)
    checks = {
        "ll_wr_balanced": TARGETS["ll_wr_min"] <= ll_wr <= TARGETS["ll_wr_max"],
        "lethal_rate": lethal_rate >= TARGETS["lethal_rate_min"],
        "fm_bombed_mate": fm_bombed_mate_rate <= TARGETS["fm_bombed_mate_max"],
        "fm_blocked_mate": fm_blocked_mate_rate <= TARGETS["fm_blocked_mate_max"],
        "broke_bomb": broke_bomb_rate <= TARGETS["broke_bomb_max"],
        "exams": passed >= TARGETS["exams_min"],
    }
    return {
        "ckpt": ckpt,
        "games": n,
        "ll_wr": round(ll_wr, 4),
        "avg_steps": round(avg_steps, 1),
        "lethal_rate": round(lethal_rate, 4),
        "lethal_detail": f"{tot['lethal_opp'] - tot['missed_lethal']}/{tot['lethal_opp']}",
        "broke_bomb_rate": round(broke_bomb_rate, 4),
        "broke_bomb_detail": f"{tot['broke_bomb']}/{tot['non_bomb_plays']}",
        "avg_bombs": round(tot["total_bombs"] / max(n, 1), 2),
        "early_bomb_rate": round(early_bomb_rate, 4),
        "fm_bombed_mate_rate": round(fm_bombed_mate_rate, 4),
        "fm_bombed_mate_detail": f"{tot['fm_bombed_mate']}/{tot['fm_follow_mate']}",
        "fm_blocked_mate_rate": round(fm_blocked_mate_rate, 4),
        "fm_blocked_mate_detail": f"{tot['fm_blocked_mate']}/{tot['fm_mate_low']}",
        "type_cnt": dict(type_cnt.most_common()),
        "exams_passed": passed,
        "exams_total": len(exams),
        "exams": exams,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    res = audit(args.ckpt, args.games, args.seed, args.workers)
    c = res["checks"]
    mark = lambda ok: "PASS" if ok else "FAIL"
    print(f"=== AI 综合审计: {res['ckpt']} ({res['games']} 局) ===")
    print(f"[{mark(c['ll_wr_balanced'])}] 自博弈地主胜率: {res['ll_wr']:.3f}  (目标 0.44~0.58)  平均步数: {res['avg_steps']}")
    print(f"[{mark(c['lethal_rate'])}] 一手走完把握率: {100*res['lethal_rate']:.2f}% ({res['lethal_detail']})  (目标 >=99.0%)")
    print(f"[{mark(c['fm_bombed_mate'])}] 农民炸队友比例: {100*res['fm_bombed_mate_rate']:.2f}% ({res['fm_bombed_mate_detail']})  (目标 <=0.25%)")
    print(f"[{mark(c['fm_blocked_mate'])}] 队友剩<=2张顶队友: {100*res['fm_blocked_mate_rate']:.2f}% ({res['fm_blocked_mate_detail']})  (目标 <=5.0%)")
    print(f"[{mark(c['broke_bomb'])}] 非炸弹拆炸弹比例: {100*res['broke_bomb_rate']:.2f}% ({res['broke_bomb_detail']})  (目标 <=1.5%)")
    print(f"[INFO] 场均炸弹/火箭: {res['avg_bombs']}  前25%早炸占比: {100*res['early_bomb_rate']:.1f}%")
    print(f"牌型分布: {res['type_cnt']}")
    print(f"\n[{mark(c['exams'])}] 10 道战术考题通过: {res['exams_passed']}/{res['exams_total']}  (目标 >=9/10)")
    for ex in res["exams"]:
        print(f"  [{mark(ex['ok'])}] {ex['id']}: {ex['desc']} -> 选了 {ex['chosen']}  top3={ex['top3']}")
    print(f"\n>>> 总结论: {'ALL TARGETS PASSED' if res['all_passed'] else 'NOT YET PASSED'}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
