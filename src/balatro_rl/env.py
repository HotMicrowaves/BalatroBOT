"""Gymnasium environment: the agent chooses which cards to play or discard.

Blind selection, cash-out, shop (skipped) and booster packs (skipped) are handled
automatically, so each env step is one play/discard decision.

Reward (see README "Reward"):

* Small / Big blind
  - progress toward the blind's chip target, capped at the target (no reward for overkill)
  - `blind_bonus` for clearing it, `death_penalty` (harsh) for dying to it
  - at cash-out: `money_weight * earned / max_money` (0..1), where max_money is the
    hypothetical ceiling for this blind with the jokers held (balatro_rl.money)
  - `-discard_penalty` per discard left unused, unless keeping discards pays
    (money per discard, e.g. Green Deck, or Delayed Gratification)
* Boss blind (stands in for the multiplayer PVP blind)
  - score only: `boss_score_weight * log1p(chips) / log1p(target)` paid as it accrues
  - a small `boss_money_weight * earned / max_money`
  - `boss_death_penalty` (default 0) if it ends the run
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import gymnasium as gym
import numpy as np

from . import encoding as E
from . import money as M
from . import state as S
from .client import BalatroClient, InvalidState, NotAllowed

STABLE_STATES = {
    "MENU", "BLIND_SELECT", "SELECTING_HAND", "ROUND_EVAL", "SHOP", "SMODS_BOOSTER_OPENED", "GAME_OVER",
}


@dataclass
class BlindContext:
    """Snapshot taken when a blind's first hand decision is reached."""
    blind_type: str            # SMALL, BIG or BOSS
    target: float
    max_money: float
    breakdown: dict = field(default_factory=dict)
    income: dict | None = None  # money.income_snapshot


class BalatroEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        client: Any | None = None,
        deck: str = "RED",
        stake: str = "WHITE",
        seed_string: str | None = None,
        max_steps: int = 2000,
        max_ante: int | None = None,
        # small / big blinds
        progress_weight: float = 1.0,
        blind_bonus: float = 1.0,
        death_penalty: float = -10.0,
        money_weight: float = 2.0,
        discard_penalty: float = 0.2,
        # boss blinds
        boss_score_weight: float = 1.0,
        boss_money_weight: float = 0.1,
        boss_death_penalty: float = 0.0,
        # run
        win_bonus: float = 10.0,
        refusal_penalty: float = -0.1,
        max_refusals: int = 3,
        # jokers given at the start of each run (the shop is skipped, so this is how
        # the agent gets jokers): fixed keys, plus `n_random_jokers` drawn from the pool
        start_jokers: Sequence[str] = (),
        joker_pool: Sequence[str] | None = None,
        n_random_jokers: int = 0,
        poll_interval: float = 0.05,
    ):
        """seed_string: a Balatro seed passed to `start` every reset (None = game picks one)."""
        self.client = client if client is not None else BalatroClient()
        self.deck, self.stake, self.seed_string = deck, stake, seed_string
        self.max_steps, self.max_ante = max_steps, max_ante
        self.progress_weight, self.blind_bonus, self.death_penalty = progress_weight, blind_bonus, death_penalty
        self.money_weight, self.discard_penalty = money_weight, discard_penalty
        self.boss_score_weight, self.boss_money_weight = boss_score_weight, boss_money_weight
        self.boss_death_penalty = boss_death_penalty
        self.win_bonus = win_bonus
        self.refusal_penalty, self.max_refusals = refusal_penalty, max_refusals
        self.start_jokers = list(start_jokers)
        self.joker_pool = list(joker_pool or [])
        self.n_random_jokers = n_random_jokers
        self.poll_interval = poll_interval

        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(E.OBS_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(E.N_ACTIONS)

        self._state: dict = {}
        self._blind: BlindContext | None = None
        self._cashout: dict | None = None
        self._steps = 0
        self._refusals = 0
        self.blinds_beaten = 0
        self.last_blind: dict | None = None
        self._blind_result: dict | None = None  # set only on the step a blind ends

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None and hasattr(self.client, "reseed"):
            self.client.reseed(seed)  # fake client; the live game uses seed_string instead
        self._steps = self._refusals = self.blinds_beaten = 0
        self._blind, self.last_blind = None, None
        self.client.menu()
        state = self._advance(self.client.start(self.deck, self.stake, self.seed_string))
        state = self._give_jokers(state)
        self._state = state
        self._ensure_blind()
        return self._obs(), self._info()

    def step(self, action: int):
        self._steps += 1
        prev = self._state
        self._ensure_blind()
        blind = self._blind
        kind, cards = E.decode_action(action)

        if not self.action_masks()[int(action)]:
            return self._refused()

        order = E.hand_order(prev)  # agent positions -> real hand indices
        real = sorted(order[i] for i in cards)
        try:
            new = self.client.play(real) if kind == E.PLAY else self.client.discard(real)
        except (NotAllowed, InvalidState):
            return self._refused()
        self._refusals = 0
        new = self._settle(new)

        is_boss = blind.blind_type == "BOSS"
        phase = new.get("state")
        terminated = False
        # score reward, measured before auto-advancing (chips reset at the next blind)
        reward = self._score_reward(prev, new, blind)

        if phase == "GAME_OVER":
            terminated = True
            reward += self.boss_death_penalty if is_boss else self.death_penalty
            self._finish_blind(blind, outcome="died")
        elif phase != "SELECTING_HAND":  # the blind ended -> ROUND_EVAL (or later)
            saved = self._was_saved(new, blind)  # Mr. Bones
            if saved:
                reward += self.boss_death_penalty if is_boss else self.death_penalty
            else:
                self.blinds_beaten += 1
                if not is_boss:
                    reward += self.blind_bonus
                    if not M.discard_penalty_exempt(new):
                        reward -= self.discard_penalty * S.discards_left(new)
            won = bool(new.get("won"))
            if won:
                terminated = True
                reward += self.win_bonus

            # auto-advance (cash_out happens in here), then add the money reward
            self._cashout = None
            self._state = new if terminated else self._advance(new)
            earned = None
            if self._cashout is not None and not saved:
                earned = M.earned_money(blind.income, self._cashout)
            ratio = 0.0
            if earned is not None and blind.max_money > 0:
                ratio = float(np.clip(earned / blind.max_money, 0.0, 1.0))
            reward += (self.boss_money_weight if is_boss else self.money_weight) * ratio
            self._finish_blind(blind, outcome="saved" if saved else "cleared",
                               earned=earned, ratio=ratio, discards_left=S.discards_left(new))
            if self._state.get("state") == "GAME_OVER" and not terminated:
                terminated = True
            new = self._state

        self._state = new
        if not terminated:
            self._ensure_blind()
        truncated = not terminated and (
            self._steps >= self.max_steps
            or (self.max_ante is not None and int(self._state.get("ante_num") or 0) > self.max_ante)
        )
        return self._obs(), float(reward), terminated, truncated, self._info()

    def action_masks(self) -> np.ndarray:
        """Legal-action mask (name matches sb3-contrib MaskablePPO)."""
        return E.action_mask(self._state)

    def _progress_now(self) -> float:
        """Capped progress toward the current blind (for tests and logging)."""
        target = S.blind_target(self._state)
        return min(S.chips_scored(self._state) / target, 1.0) if target > 0 else 0.0

    # ---------------------------------------------------------------- reward pieces
    def _score_reward(self, prev: dict, new: dict, blind: BlindContext) -> float:
        before, after = S.chips_scored(prev), S.chips_scored(new)
        if blind.target <= 0:
            return 0.0
        if blind.blind_type == "BOSS":
            # uncapped, log scale so late antes don't swamp early ones
            return self.boss_score_weight * (math.log1p(after) - math.log1p(before)) / math.log1p(blind.target)
        # capped at the target: no reward for scoring past the requirement
        return self.progress_weight * (min(after / blind.target, 1.0) - min(before / blind.target, 1.0))

    @staticmethod
    def _was_saved(state: dict, blind: BlindContext) -> bool:
        """Mr. Bones: prefer the mod's flag on this blind's evaluation, else compare chips."""
        ev = (state.get("rl") or {}).get("last_eval")
        if blind.income and isinstance(ev, dict) and int(ev.get("seq") or 0) > blind.income["eval_seq"]:
            return bool(ev.get("saved"))
        return S.chips_scored(state) < blind.target

    def _ensure_blind(self) -> None:
        """Snapshot the blind the first time its hand decision is reached."""
        if self._blind is not None or self._state.get("state") != "SELECTING_HAND":
            return
        b = S.current_blind(self._state) or {}
        rl = self._state.get("rl") or {}
        if "version" in rl and int(rl.get("version") or 0) < M.MIN_MOD_VERSION and not getattr(self, "_warned", False):
            self._warned = True
            warnings.warn(f"companion mod version {rl.get('version')} is older than {M.MIN_MOD_VERSION}: "
                          "rerun scripts/install_mod.py and restart serve (static jokers would be counted)")
        total, parts = M.max_money(self._state)
        self._blind = BlindContext(
            blind_type=str(b.get("type") or "SMALL"),
            target=S.blind_target(self._state),
            max_money=total,
            breakdown=parts,
            income=M.income_snapshot(self._state),
        )

    def _finish_blind(self, blind: BlindContext, outcome: str, earned: float | None = None,
                      ratio: float = 0.0, discards_left: int = 0) -> None:
        self._blind_result = self.last_blind = {
            "type": blind.blind_type, "outcome": outcome, "target": blind.target,
            "money_max": blind.max_money, "money_breakdown": blind.breakdown,
            "money_earned": earned, "money_ratio": ratio, "discards_left": discards_left,
        }
        self._blind = None

    # ---------------------------------------------------------------- helpers
    def _obs(self) -> np.ndarray:
        money_max = self._blind.max_money if self._blind else 0.0
        return E.encode_observation(self._state, money_max=money_max)

    def _give_jokers(self, state: dict) -> dict:
        keys = list(self.start_jokers)
        if self.joker_pool and self.n_random_jokers > 0:
            k = min(self.n_random_jokers, len(self.joker_pool))
            keys += [str(x) for x in self.np_random.choice(self.joker_pool, size=k, replace=False)]
        for key in keys:
            try:
                state = self.client.add(key)
            except (NotAllowed, InvalidState):
                pass  # e.g. joker slots full
        return self._settle(state) if keys else state

    def _refused(self):
        self._refusals += 1
        truncated = self._refusals >= self.max_refusals or self._steps >= self.max_steps
        return self._obs(), float(self.refusal_penalty), False, truncated, self._info(refused=True)

    def _settle(self, state: dict, max_polls: int = 200) -> dict:
        """Poll until the game reports a known state."""
        for _ in range(max_polls):
            if state.get("state") in STABLE_STATES:
                return state
            time.sleep(self.poll_interval)
            state = self.client.gamestate()
        raise TimeoutError(f"game stuck in state {state.get('state')!r}")

    def _advance(self, state: dict, max_iters: int = 200) -> dict:
        """Auto-play every phase that is not a hand decision."""
        for _ in range(max_iters):
            state = self._settle(state)
            phase = state.get("state")
            if phase in ("SELECTING_HAND", "GAME_OVER"):
                return state
            try:
                if phase == "BLIND_SELECT":
                    state = self.client.select()
                elif phase == "ROUND_EVAL":
                    state = self.client.cash_out()
                    self._cashout = state  # round-end payout rows are complete here
                elif phase == "SHOP":
                    state = self.client.next_round()
                elif phase == "SMODS_BOOSTER_OPENED":
                    state = self.client.pack(skip=True)
                elif phase == "MENU":
                    raise RuntimeError("game returned to MENU mid-episode")
            except InvalidState:
                time.sleep(self.poll_interval)
                state = self.client.gamestate()
        raise TimeoutError(f"could not reach a hand decision; last state {state.get('state')!r}")

    def _pop_blind_result(self) -> dict | None:
        r, self._blind_result = self._blind_result, None
        return r

    def _info(self, refused: bool = False) -> dict:
        s = self._state
        return {
            "phase": s.get("state"),
            "ante": s.get("ante_num"),
            "round": s.get("round_num"),
            "chips": S.chips_scored(s),
            "target": S.blind_target(s),
            "blind_type": self._blind.blind_type if self._blind else None,
            "money_max": self._blind.max_money if self._blind else None,
            "blinds_beaten": self.blinds_beaten,
            "last_blind": self.last_blind,
            "blind_result": self._pop_blind_result(),
            "refused": refused,
            "action_mask": self.action_masks(),
        }
