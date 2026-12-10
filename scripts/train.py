"""Train a MaskablePPO agent on BalatroEnv.

    # offline: check the training loop on the simplified fake game
    uv run python scripts/train.py --fake --timesteps 50000 --run-name fake_test

    # offline on the balatro-rs engine (real scoring, ~1000+ steps/s per env; build once with
    # `uv run maturin develop --release -m sim/Cargo.toml`)
    uv run python scripts/train.py --sim --n-envs 8 --timesteps 2000000 --run-name sim_v1

    # live: start `uvx balatrobot serve --fast` (or --headless --fast) first
    uv run python scripts/train.py --timesteps 200000 --run-name live_v1

    # several game instances, one per port (each started with `uvx balatrobot serve --port N`)
    uv run python scripts/train.py --ports 12346 12347 12348

    # continue from a checkpoint
    uv run python scripts/train.py --resume runs/live_v1/checkpoints/ppo_20000_steps.zip --run-name live_v1b

Watch progress with:  uv run tensorboard --logdir runs
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from balatro_rl import BalatroClient, BalatroEnv, FakeBalatroClient
from balatro_rl.money import MONEY_JOKERS


class EpisodeStats(BaseCallback):
    """Log Balatro-specific results to TensorBoard, once per rollout (with SB3's own stats).

    Everything is written together at the end of each rollout, so all values in one
    TensorBoard step describe the same stretch of play:

    * per episode, over the last `window` finished runs (like SB3's ep_rew_mean):
      balatro/blinds_beaten_mean, blinds_beaten_max, ante_mean
    * per blind, over the blinds that ended during this rollout:
      balatro/{small,big,boss}/cleared, died, clear_rate, money_ratio
    """

    TYPES = ("SMALL", "BIG", "BOSS")

    def __init__(self, window: int = 100) -> None:
        super().__init__()
        self.episodes: deque[tuple[int, int]] = deque(maxlen=window)  # (blinds_beaten, ante)
        self._reset_blinds()

    def _reset_blinds(self) -> None:
        self.cleared = {t: 0 for t in self.TYPES}
        self.died = {t: 0 for t in self.TYPES}
        self.money_ratio: dict[str, list[float]] = {t: [] for t in self.TYPES}

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            br = info.get("blind_result")  # present only on the step a blind ends
            if br and br.get("type") in self.TYPES:
                t = br["type"]
                if br.get("outcome") == "cleared":
                    self.cleared[t] += 1
                    self.money_ratio[t].append(float(br.get("money_ratio") or 0))
                else:  # died, or saved by Mr. Bones
                    self.died[t] += 1
            if done:
                self.episodes.append((int(info.get("blinds_beaten") or 0), int(info.get("ante") or 0)))
        return True

    def _on_rollout_end(self) -> None:
        if self.episodes:
            blinds = [b for b, _ in self.episodes]
            self.logger.record("balatro/blinds_beaten_mean", float(np.mean(blinds)))
            self.logger.record("balatro/blinds_beaten_max", float(np.max(blinds)))
            self.logger.record("balatro/ante_mean", float(np.mean([a for _, a in self.episodes])))
        for t in self.TYPES:
            n = self.cleared[t] + self.died[t]
            if n == 0:
                continue  # no blind of this type ended this rollout: log nothing rather than a stale value
            name = t.lower()
            self.logger.record(f"balatro/{name}/cleared", self.cleared[t])
            self.logger.record(f"balatro/{name}/died", self.died[t])
            self.logger.record(f"balatro/{name}/clear_rate", self.cleared[t] / n)
            if self.money_ratio[t]:
                self.logger.record(f"balatro/{name}/money_ratio", float(np.mean(self.money_ratio[t])))
        self._reset_blinds()


def joker_pool(args) -> list[str]:
    pool = list(args.joker_pool or MONEY_JOKERS)
    if args.sim:  # the engine only implements some jokers; drop the rest so none sit idle
        from balatro_rl.sim import SimBalatroClient
        from balatro_rl.sim import IDLE_WITHOUT_SHOP
        pool = [k for k in pool if k in SimBalatroClient.implemented_keys() and k not in IDLE_WITHOUT_SHOP]
    return pool


def make_env_fn(args, rank: int):
    def _init():
        if args.fake:
            client = FakeBalatroClient(seed=args.seed + rank)
        elif args.sim:
            from balatro_rl.sim import SimBalatroClient
            client = SimBalatroClient(seed=args.seed + rank, boss_effects=args.boss_effects)
        else:
            port = args.ports[rank]
            client = BalatroClient(f"http://{args.host}:{port}", timeout=args.timeout)
        env = BalatroEnv(
            client, deck=args.deck, stake=args.stake, max_steps=args.max_steps,
            start_jokers=args.start_jokers,
            joker_pool=joker_pool(args) if args.n_random_jokers else None,
            n_random_jokers=args.n_random_jokers,
            death_penalty=args.death_penalty, money_weight=args.money_weight,
            discard_penalty=args.discard_penalty, boss_money_weight=args.boss_money_weight,
        )
        return Monitor(env, info_keywords=("blinds_beaten", "ante"))

    return _init


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--fake", action="store_true", help="train on the offline fake game")
    src.add_argument("--sim", action="store_true", help="train on the balatro-rs engine (fast, offline)")
    p.add_argument("--boss-effects", action="store_true",
                   help="--sim only: keep real boss blind effects (default: plain 2x bosses, like the PVP blind)")
    p.add_argument("--n-envs", type=int, default=4, help="parallel offline envs (live uses one per --ports entry)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--ports", type=int, nargs="+", default=[12346])
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--deck", default="RED")
    p.add_argument("--stake", default="WHITE")
    p.add_argument("--max-steps", type=int, default=2000)
    # jokers given at the start of each run (the shop is skipped)
    p.add_argument("--start-jokers", nargs="*", default=[], help="e.g. j_mail j_business")
    p.add_argument("--n-random-jokers", type=int, default=0, help="extra random jokers per run")
    p.add_argument("--joker-pool", nargs="*", default=None, help="pool for random jokers (default: money jokers)")
    # reward weights
    p.add_argument("--death-penalty", type=float, default=-10.0)
    p.add_argument("--money-weight", type=float, default=2.0)
    p.add_argument("--discard-penalty", type=float, default=0.2)
    p.add_argument("--boss-money-weight", type=float, default=0.1)
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--run-name", default="ppo")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--resume", default=None, help="path to a saved model .zip")
    p.add_argument("--save-every", type=int, default=10_000, help="checkpoint interval in env steps")
    p.add_argument("--seed", type=int, default=0)
    # PPO hyperparameters
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-steps", type=int, default=512, help="rollout length per env")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--net", type=int, nargs="+", default=[256, 256], help="hidden layer sizes")
    args = p.parse_args()

    run_dir = Path(args.runs_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    offline = args.fake or args.sim
    if args.sim:
        from balatro_rl.sim import SimBalatroClient
        missing = [k for k in args.start_jokers if k not in SimBalatroClient.implemented_keys()]
        if missing:
            print(f"warning: balatro-rs doesn't implement {missing}; they will not be given")
    n_envs = args.n_envs if offline else len(args.ports)
    fns = [make_env_fn(args, i) for i in range(n_envs)]
    # live envs wait on the game and sim envs are CPU-bound, so both gain from separate processes;
    # the fake game is cheap enough that one process is faster
    use_procs = n_envs > 1 and not args.fake
    vec_env = SubprocVecEnv(fns) if use_procs else DummyVecEnv(fns)

    if args.resume:
        model = MaskablePPO.load(args.resume, env=vec_env, tensorboard_log=str(Path(args.runs_dir)))
        print(f"resumed from {args.resume}")
    else:
        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            policy_kwargs={"net_arch": args.net},
            tensorboard_log=str(Path(args.runs_dir)),
            seed=args.seed,
            verbose=1,
        )

    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=max(args.save_every // n_envs, 1),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        ),
        EpisodeStats(),
    ])

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            tb_log_name=args.run_name,
            reset_num_timesteps=not args.resume,
        )
    except KeyboardInterrupt:
        print("interrupted, saving...")
    finally:
        out = run_dir / "final_model.zip"
        model.save(out)
        print(f"saved {out}")
        vec_env.close()


if __name__ == "__main__":
    main()
