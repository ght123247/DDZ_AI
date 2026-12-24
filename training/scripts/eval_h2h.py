"""
模型对模型（head-to-head）评估：比较 checkpoint 之间的真实强度。

A 与 B 各打两种座位：A 担任地主 vs B 担任农民，以及 B 担任地主 vs A 担任农民；
报告 A 的总体胜率（两种设置平均，消除先手/身份偏差）。

示例：
  python -m training.scripts.eval_h2h --a training/checkpoints_rl/latest.pt --b training/checkpoints_rl/ckpt_10000.pt --games 300
  （--b 可写 random / rule_advanced / rule_simple）
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

from training.rl.eval_utils import ModelPolicy, RandomPolicy, RulePolicy, evaluate


def _make(spec: str):
    if spec == "random":
        return RandomPolicy(1)
    if spec.startswith("rule_"):
        return RulePolicy(spec[5:])
    return ModelPolicy.from_ckpt(spec, "cpu")


def _job(args):
    a, b, games, seed = args
    import torch
    torch.set_num_threads(1)
    return evaluate(_make(a), _make(b), games, seed=seed)


def h2h(a: str, b: str, games: int, workers: int = 16):
    per = max(games // workers, 1)
    with ProcessPoolExecutor(workers) as ex:
        rs = list(ex.map(_job, [(a, b, per, 1000 + i * 7919) for i in range(workers)]))
    ll = sum(r["as_landlord"] for r in rs) / len(rs)
    fm = sum(r["as_farmers"] for r in rs) / len(rs)
    return ll, fm, per * workers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--bs", nargs="+", required=True, help="对手列表：checkpoint 路径 / random / rule_advanced / rule_simple")
    ap.add_argument("--games", type=int, default=320)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    print(f"A = {args.a}")
    for b in args.bs:
        ll, fm, n = h2h(args.a, b, args.games, args.workers)
        print(f"vs {b:45s} A地主胜率={ll:.3f}  A农民胜率={fm:.3f}  (每项 {n} 局)", flush=True)


if __name__ == "__main__":
    main()
