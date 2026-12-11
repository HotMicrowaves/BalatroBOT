"""Evaluate a trained model (or a random baseline) for N episodes.

    uv run python scripts/evaluate.py runs/fake_test/final_model.zip --fake --episodes 200
    uv run python scripts/evaluate.py random --fake --episodes 200      # masked-random baseline
    uv run python scripts/evaluate.py runs/sim_v1/final_model.zip --sim --episodes 500
    uv run python scripts/evaluate.py runs/live_v1/final_model.zip --episodes 10
"""

from __future__ import annotations

import argparse

import numpy as np

from balatro_rl import BalatroClient, BalatroEnv, FakeBalatroClient


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", help="path to a model .zip, or 'random'")
    p.add_argument("--fake", action="store_true")
    p.add_argument("--sim", action="store_true", help="evaluate on the balatro-rs engine")
    p.add_argument("--boss-effects", action="store_true", help="--sim only: keep real boss blind effects")
    p.add_argument("--url", default="http://127.0.0.1:12346")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--deck", default="RED")
    p.add_argument("--stake", default="WHITE")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the argmax")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--scenario", choices=["econ"], default=None, help="--sim only, as in train.py")
    p.add_argument("--scenario-max-ante", type=int, default=3)
    args = p.parse_args()

    if args.sim:
        from balatro_rl.sim import SimBalatroClient
        client = SimBalatroClient(seed=args.seed, boss_effects=args.boss_effects)
    elif args.fake:
        client = FakeBalatroClient(seed=args.seed)
    else:
        client = BalatroClient(args.url)
    pool = None
    if args.scenario:
        from balatro_rl.jokers import BANNED_JOKERS, JOKER_KEYS
        from balatro_rl.sim import IDLE_WITHOUT_SHOP, SimBalatroClient
        pool = [k for k in JOKER_KEYS if k in SimBalatroClient.implemented_keys()
                and k not in IDLE_WITHOUT_SHOP and k not in BANNED_JOKERS]
    env = BalatroEnv(client, deck=args.deck, stake=args.stake, joker_pool=pool,
                     scenario=args.scenario, scenario_max_ante=args.scenario_max_ante)
    rng = np.random.default_rng(args.seed)

    model = None
    if args.model != "random":
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.model)

    returns, blinds, antes, wins = [], [], [], 0
    results: list[dict] = []
    for ep in range(args.episodes):
        obs, info = env.reset()
        total, done = 0.0, False
        while not done:
            mask = info["action_mask"]
            if model is None:
                action = int(rng.choice(np.flatnonzero(mask)))
            else:
                action, _ = model.predict(obs, action_masks=mask, deterministic=not args.stochastic)
                action = int(action)
            obs, r, term, trunc, info = env.step(action)
            total += r
            if info.get("blind_result"):
                results.append(info["blind_result"])
            done = term or trunc
        returns.append(total)
        blinds.append(info["blinds_beaten"])
        antes.append(info["ante"] or 0)
        wins += bool(env._state.get("won"))
        if not (args.fake or args.sim):
            print(f"episode {ep}: return={total:+.2f} blinds={info['blinds_beaten']} ante={info['ante']}")

    print(f"\n{args.model} over {args.episodes} episodes "
          f"({'sim' if args.sim else 'fake' if args.fake else 'live'}):")
    print(f"  return        mean {np.mean(returns):+.2f}  (std {np.std(returns):.2f})")
    print(f"  blinds beaten mean {np.mean(blinds):.2f}  max {np.max(blinds)}")
    print(f"  ante reached  mean {np.mean(antes):.2f}  max {np.max(antes)}")
    print(f"  wins          {wins}")
    for t in ("SMALL", "BIG", "BOSS"):
        rs = [r for r in results if r["type"] == t]
        if not rs:
            continue
        cleared = [r for r in rs if r["outcome"] == "cleared"]
        unbeat = sum(r["outcome"] == "died_unbeatable" for r in rs)
        beatable = len(rs) - unbeat
        ratio = np.mean([r["money_ratio"] for r in cleared]) if cleared else float("nan")
        print(f"  {t.lower():5}  blinds {len(rs):4}  clear rate {len(cleared) / max(beatable, 1):.2f} "
              f"(unbeatable {unbeat})  money ratio {ratio:.2f}")


if __name__ == "__main__":
    main()
