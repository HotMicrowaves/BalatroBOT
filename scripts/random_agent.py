"""Run a masked random agent for a few episodes.

    uv run python scripts/random_agent.py --fake          # offline, no game needed
    uv run python scripts/random_agent.py --episodes 3    # live game (start `uvx balatrobot serve --fast` first)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from balatro_rl import BalatroClient, BalatroEnv, FakeBalatroClient
from balatro_rl.encoding import PLAY, decode_action


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true", help="use the offline fake game instead of BalatroBot")
    p.add_argument("--sim", action="store_true", help="use the balatro-rs engine instead of BalatroBot")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--url", default="http://127.0.0.1:12346")
    p.add_argument("--deck", default="RED")
    p.add_argument("--stake", default="WHITE")
    p.add_argument("--seed-string", default=None, help="Balatro seed passed to `start`")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.sim:
        from balatro_rl.sim import SimBalatroClient
        client = SimBalatroClient(seed=0)
    elif args.fake:
        client = FakeBalatroClient(seed=0)
    else:
        client = BalatroClient(args.url)
    env = BalatroEnv(client, deck=args.deck, stake=args.stake, seed_string=args.seed_string)
    rng = np.random.default_rng(0)

    for ep in range(args.episodes):
        obs, info = env.reset()
        total, steps, done, t0 = 0.0, 0, False, time.time()
        while not done:
            legal = np.flatnonzero(info["action_mask"])
            action = int(rng.choice(legal))
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated
            if args.verbose:
                kind, cards = decode_action(action)
                print(f"  {'play' if kind == PLAY else 'discard'} {cards} -> r={reward:+.3f} "
                      f"chips={info['chips']:.0f}/{info['target']:.0f} phase={info['phase']}")
        print(f"episode {ep}: steps={steps} return={total:+.2f} ante={info['ante']} "
              f"blinds_beaten={info['blinds_beaten']} end={info['phase']} "
              f"({'truncated' if truncated else 'terminated'}, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
