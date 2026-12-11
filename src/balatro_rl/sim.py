"""BalatroBot-compatible client backed by the balatro-rs engine (fast, offline).

`SimBalatroClient` answers the same calls as `BalatroClient` (menu, start, select, play,
discard, cash_out, next_round, add, ...) and returns states in BalatroBot's shape,
including the `rl` block the companion mod adds, so `BalatroEnv` runs on it unchanged.

Build the engine bridge once (needs Rust):  uv run maturin develop --release -m sim/Cargo.toml

Engine coverage (balatro-rs): real scoring, enhancements/editions/seals, boss blinds,
140/150 jokers (`implemented_keys`), White Stake rules with 4 discards (like Red Deck).
Missing: other decks and stakes, skip tags, 10 jokers (Blueprint, Brainstorm, Credit Card, ...).
`add` refuses jokers the engine doesn't implement and the banned ones (Matador, Mr. Bones),
so they never sit in the observation doing nothing.
"""

from __future__ import annotations

import json
import random
import re
import warnings
import zlib

from .client import BadRequest, InvalidState, NotAllowed
from .jokers import BANNED_JOKERS
from .money import JOKER_DEFAULTS
from .sim_jokers import ENGINE_TO_KEY, KEY_TO_ENGINE

try:
    from balatro_sim import Sim
except ImportError as e:  # pragma: no cover - depends on the local build
    Sim = None
    _IMPORT_ERROR = e

RANK = {"Two": "2", "Three": "3", "Four": "4", "Five": "5", "Six": "6", "Seven": "7", "Eight": "8",
        "Nine": "9", "Ten": "T", "Jack": "J", "Queen": "Q", "King": "K", "Ace": "A"}
RANK_TO_ENGINE = {v: k for k, v in RANK.items()}
SUIT = {"Spade": "S", "Club": "C", "Heart": "H", "Diamond": "D"}
EDITION = {"Foil": "FOIL", "Holographic": "HOLO", "Polychrome": "POLYCHROME", "Negative": "NEGATIVE"}
ANTE = {"Zero": 0, "One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5, "Six": 6, "Seven": 7, "Eight": 8}
BLIND_TYPES = ["Small", "Big", "Boss"]
BLIND_DOLLARS = {"Small": 3, "Big": 4, "Boss": 5}
HAND_NAMES = {"HighCard": "High Card", "OnePair": "Pair", "TwoPair": "Two Pair",
              "ThreeOfAKind": "Three of a Kind", "Straight": "Straight", "Flush": "Flush",
              "FullHouse": "Full House", "FourOfAKind": "Four of a Kind", "StraightFlush": "Straight Flush",
              "RoyalFlush": "Straight Flush", "FiveOfAKind": "Five of a Kind", "FlushHouse": "Flush House",
              "FlushFive": "Flush Five"}
# Implemented, but they need the shop, planets, consumables, skips or selling to do
# anything, or only pay interest (left out of the reward), so the random joker pool
# leaves them out.
IDLE_WITHOUT_SHOP = {"j_ring_master", "j_throwback", "j_constellation", "j_hologram",
                     "j_satellite", "j_egg", "j_gift", "j_luchador", "j_to_the_moon",
                     "j_sixth_sense", "j_fortune_teller", "j_red_card", "j_flash", "j_campfire",
                     "j_cartomancer", "j_vagabond", "j_superposition", "j_seance", "j_8_ball",
                     "j_hallucination"}
FINAL_BOSSES = {"AmberAcorn", "CeruleanBell", "CrimsonHeart", "VerdantLeaf", "VioletVessel"}


def _boss_name(engine_name: str | None) -> str:
    if not engine_name:
        return ""
    spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", engine_name)
    return spaced if engine_name in FINAL_BOSSES else f"The {spaced}"


def _variant(obj):
    """Engine enum value -> (variant name, payload). Unit variants serialize as strings."""
    if isinstance(obj, str):
        return obj, None
    if isinstance(obj, dict) and len(obj) == 1:
        return next(iter(obj.items()))
    return None, None


def _api_card(c: dict, debuffed: bool = False) -> dict:
    rank, suit = RANK.get(c.get("value")), SUIT.get(c.get("suit"))
    enh, seal = c.get("enhancement"), c.get("seal")
    return {
        "id": c.get("id"),
        "key": f"{suit}_{rank}",
        "set": "ENHANCED" if enh else "DEFAULT",
        "label": f"{c.get('value')} of {c.get('suit')}s",
        "value": {"rank": None if enh == "Stone" else rank, "suit": None if enh == "Stone" else suit},
        "modifier": {"enhancement": enh.upper() if enh else None,
                     "edition": EDITION.get(c.get("edition")),
                     "seal": seal.upper() if seal else None},
        "state": {"debuff": debuffed, "hidden": False, "highlight": False},
        "cost": {"sell": 1, "buy": 0},
    }


def _rl_card(c: dict) -> dict:
    enh, seal = c.get("enhancement"), c.get("seal")
    return {"rank": RANK.get(c.get("value")), "suit": SUIT.get(c.get("suit")),
            "enhancement": f"m_{enh.lower()}" if enh else "c_base",
            "seal": seal, "edition": None, "debuff": False}


class SimBalatroClient:
    """Drop-in replacement for BalatroClient over the balatro-rs engine."""

    def __init__(self, seed: int | None = None, warn_unsupported: bool = True, boss_effects: bool = False):
        """boss_effects=False (default): bosses are plain 2x blinds with no effects (PVP stand-in)."""
        if Sim is None:
            raise ImportError("balatro_sim is not built: run "
                              "`uv run maturin develop --release -m sim/Cargo.toml`") from _IMPORT_ERROR
        self.rng = random.Random(seed)
        self.warn_unsupported = warn_unsupported
        self.boss_effects = boss_effects
        self.sim = None
        self.phase_menu = True
        # rl-block counters, cumulative like the companion mod
        self.income_total = 0
        self.eval_seq = 0
        self.last_eval: dict | None = None
        self._prev_stage = None
        # The engine resets chips/hands/discards the moment a blind is cleared, while
        # BalatroBot still shows the final values at ROUND_EVAL. Keep them here.
        self._pending: tuple[int, int] | None = None  # (hands_left, discards_left) after the last play
        self._round_end: dict | None = None
        # Clearing a boss moves the engine to the next ante (blind=None, new targets) before
        # PostBlind, so remember the blind being played and report it until the next one.
        self._played: dict | None = None

    # ------------------------------------------------------------ engine facts
    _implemented: set[str] | None = None

    @classmethod
    def implemented_keys(cls) -> set[str]:
        if cls._implemented is None:
            cls._implemented = {ENGINE_TO_KEY[n] for n in Sim.implemented_jokers() if n in ENGINE_TO_KEY}
        return cls._implemented

    def reseed(self, seed: int) -> None:
        self.rng = random.Random(seed)

    # ------------------------------------------------------------ state
    def _stage(self, st: dict):
        return _variant(st.get("stage"))

    def _snapshot(self) -> dict:
        if self.phase_menu or self.sim is None:
            return {"state": "MENU"}
        st = json.loads(self.sim.state_json())
        info = json.loads(self.sim.info_json())
        name, payload = self._stage(st)
        won = name == "End" and payload == "Win"
        phase = {"PreBlind": "BLIND_SELECT", "Blind": "SELECTING_HAND", "PostBlind": "ROUND_EVAL",
                 "Shop": "SHOP", "PackOpen": "SMODS_BOOSTER_OPENED"}.get(name)
        if name == "End":
            phase = "ROUND_EVAL" if won else "GAME_OVER"
        if phase is None:
            phase = "SELECTING_HAND"  # temp tarot/spectral stages are never entered here

        ended = name == "PostBlind" or won
        ante = ANTE.get(st.get("ante_current"), 1)
        scores = info["blind_scores"]
        current = st.get("blind")  # Small/Big/Boss during the blind and after it
        if name == "Blind":
            self._played = {"blind": current, "ante": ante, "scores": scores,
                            "required": info["required_score"]}
        elif ended and self._played:
            current, ante, scores = self._played["blind"], self._played["ante"], self._played["scores"]
        if name == "PreBlind":
            nxt = [_variant(a)[1] for a in json.loads(self.sim.actions_json())
                   if _variant(a)[0] == "SelectBlind"]
            current = nxt[0] if nxt else current
        cur_i = BLIND_TYPES.index(current) if current in BLIND_TYPES else 0
        blinds = {}
        for i, t in enumerate(BLIND_TYPES):
            if i < cur_i:
                status = "DEFEATED"
            elif i > cur_i:
                status = "UPCOMING"
            else:
                status = "SELECT" if name == "PreBlind" else "CURRENT"
            blinds[t.lower()] = {
                "type": t.upper(), "status": status,
                "name": (_boss_name(st.get("current_boss")) or "Boss Blind") if t == "Boss" else f"{t} Blind",
                "effect": "", "score": scores[i],
                "tag_name": "", "tag_effect": "",
            }

        hand_raw = [c for c, _sel in st["available"]["cards"]]
        debuffed = set(self.sim.debuffed_ids()) if name == "Blind" else set()
        hand = [_api_card(c, c.get("id") in debuffed) for c in hand_raw]
        draw = [_api_card(c) for c in st["deck"]["cards"]]
        full_deck = st["deck"]["cards"] + hand_raw + list(st.get("discarded") or [])

        jokers_api, jokers_rl, targets = [], [], {}
        for j in st.get("jokers") or []:
            vname, data = _variant(j)
            key = ENGINE_TO_KEY.get(vname, "")
            jokers_api.append({"key": key, "set": "JOKER", "label": vname,
                               "modifier": {"edition": EDITION.get((data or {}).get("edition"))}})
            jstate = (data or {}).get("state") or {}
            ability = json.loads(json.dumps(JOKER_DEFAULTS.get(key, {})))
            sel_name, sel_val = _variant(jstate.get("selector"))
            if key == "j_mail" and sel_name == "Value":
                targets["mail_rank"] = RANK.get(sel_val)
            elif key == "j_castle" and sel_name == "Suit":
                targets["castle_suit"] = SUIT.get(sel_val)
            elif key == "j_ancient" and sel_name == "Suit":
                targets["ancient_suit"] = SUIT.get(sel_val)
            elif key == "j_idol" and sel_name == "Card":
                targets["idol_rank"], targets["idol_suit"] = RANK.get(sel_val[0]), SUIT.get(sel_val[1])
            elif key == "j_todo_list" and sel_name == "Hand":
                ability.setdefault("extra", {})["poker_hand"] = HAND_NAMES.get(sel_val, sel_val)
            if key == "j_selzer":  # hands of retriggers left (house rule: 8)
                ability["extra"] = max(8 - int(jstate.get("counter") or 0), 0)
            jokers_rl.append({"key": key, "ability": ability, "debuff": False})

        plays_max, discards_max = info["plays_per_round"], info["discards_per_round"]
        if ended and self._prev_stage == "Blind":
            hands_left, discards_left = self._pending or (st.get("plays", 0), st.get("discards", 0))
            self._round_end = {"chips": st.get("last_score", 0), "hands_left": hands_left,
                               "discards_left": discards_left}
            self._record_eval(st, info, blind=current)
        if not ended:
            self._round_end = None
        self._prev_stage = name
        rnd = {"hands_left": st.get("plays", 0), "discards_left": st.get("discards", 0),
               "chips": st.get("score", 0)}
        if ended and self._round_end:
            rnd = dict(self._round_end)

        return {
            "state": phase, "won": won,
            "ante_num": ante, "round_num": st.get("round", 0),
            "money": st.get("money", 0), "deck": "RED", "stake": "WHITE",
            "seed": str(st.get("seed")),
            "round": {"hands_left": rnd["hands_left"], "hands_played": plays_max - rnd["hands_left"],
                      "discards_left": rnd["discards_left"],
                      "discards_used": discards_max - rnd["discards_left"],
                      "reroll_cost": st.get("reroll_cost", 5), "chips": rnd["chips"]},
            "blinds": blinds,
            "hand": {"count": len(hand), "limit": info["hand_size"], "highlighted_limit": 5, "cards": hand},
            "cards": {"count": len(draw), "limit": 52, "cards": draw},
            "jokers": {"count": len(jokers_api), "limit": info["joker_slots"], "cards": jokers_api},
            "consumables": {"count": 0, "limit": 2, "cards": []},
            "rl": {
                "version": 2, "ready": True, "source": "balatro-rs",
                "income_total": self.income_total, "loss_total": 0,
                "eval_seq": self.eval_seq, "last_eval": self.last_eval, "dollars": st.get("money", 0),
                "money_per_hand": info["money_per_hand"], "money_per_discard": 0, "no_interest": False,
                "interest_amount": 1, "interest_cap": info["interest_max"] * 5,
                # Oops! All 6s doubles the game's base probability, like the real G.GAME.probabilities.normal
                "probabilities_normal": st.get("prob_mult", 1)
                * 2 ** sum(j["key"] == "j_oops" for j in jokers_rl),
                "hand_size": info["hand_size"], "round_hands": plays_max, "round_discards": discards_max,
                "blind": {"name": blinds[current.lower()]["name"] if current in BLIND_TYPES else "",
                          "dollars": BLIND_DOLLARS.get(current, 0), "boss": current == "Boss",
                          "disabled": bool(st.get("boss_disabled_by_luchador"))},
                "targets": targets,
                "jokers": jokers_rl,
                "deck": [_rl_card(c) for c in full_deck],
                "planets_used": 0,
            },
        }

    def _record_eval(self, st: dict, info: dict, blind: str | None) -> None:
        """Round-end rows like the mod's, split out of the engine's single reward number."""
        self.eval_seq += 1
        reward = int(st.get("reward") or 0)
        base = BLIND_DOLLARS.get(blind, 0)
        hands = int(self._round_end["hands_left"]) * int(info["money_per_hand"])
        joker_rows = [{"name": "joker", "key": ENGINE_TO_KEY.get(name, name), "dollars": int(d)}
                      for name, d in (st.get("tracking") or {}).get("round_end_rows") or []]
        interest = max(reward - base - hands - sum(r["dollars"] for r in joker_rows), 0)
        self.last_eval = {
            "seq": self.eval_seq, "income_before": self.income_total, "loss_before": 0,
            "rows": [{"name": "blind1", "dollars": base}, {"name": "hands", "dollars": hands},
                     {"name": "interest", "dollars": interest}, *joker_rows],
            "saved": False,  # Mr. Bones is banned
        }

    def _act(self, fn, *args) -> dict:
        before = self.sim.money()
        try:
            fn(*args)
        except (ValueError, IndexError) as e:
            raise NotAllowed(-32003, str(e)) from None
        gained = self.sim.money() - before
        if gained > 0:
            self.income_total += gained
        return self._snapshot()

    def _require(self, *phases: str) -> dict:
        s = self._snapshot()
        if s["state"] not in phases:
            raise InvalidState(-32002, f"not allowed in {s['state']}")
        return s

    def _ids(self, s: dict, cards: list[int]) -> list[int]:
        hand = s["hand"]["cards"]
        if not cards or len(cards) > 5 or len(set(cards)) != len(cards):
            raise BadRequest(-32001, "need 1-5 distinct cards")
        if any(i < 0 or i >= len(hand) for i in cards):
            raise BadRequest(-32001, "card index out of range")
        return [hand[i]["id"] for i in cards]

    # ------------------------------------------------------------ API
    def health(self) -> dict:
        return {"status": "ok"}

    def gamestate(self) -> dict:
        return self._snapshot()

    def menu(self) -> dict:
        self.phase_menu = True
        return self._snapshot()

    def start(self, deck: str = "RED", stake: str = "WHITE", seed: str | None = None) -> dict:
        if not self.phase_menu:
            raise InvalidState(-32002, "start requires MENU")
        if self.warn_unsupported and (deck != "RED" or stake != "WHITE"):
            warnings.warn("balatro-rs only supports Red Deck / White Stake rules; ignoring deck/stake")
            self.warn_unsupported = False
        num_seed = self.rng.getrandbits(63) if seed is None else zlib.crc32(str(seed).encode())
        self.sim = Sim(num_seed, boss_effects=self.boss_effects)
        self.phase_menu = False
        self._prev_stage = None
        self._played = self._round_end = self._pending = None
        return self._snapshot()

    def select(self) -> dict:
        self._require("BLIND_SELECT")
        return self._act(self.sim.do_kind, "SelectBlind")

    def skip(self) -> dict:
        self._require("BLIND_SELECT")
        return self._act(self.sim.do_kind, "SkipBlind")

    def play(self, cards: list[int]) -> dict:
        s = self._require("SELECTING_HAND")
        ids = self._ids(s, cards)
        self._pending = (s["round"]["hands_left"] - 1, s["round"]["discards_left"])
        return self._act(self.sim.play, ids)

    def discard(self, cards: list[int]) -> dict:
        s = self._require("SELECTING_HAND")
        if s["round"]["discards_left"] <= 0:
            raise NotAllowed(-32003, "no discards left")
        return self._act(self.sim.discard, self._ids(s, cards))

    def cash_out(self) -> dict:
        self._require("ROUND_EVAL")
        return self._act(self.sim.do_kind, "CashOut")

    def next_round(self) -> dict:
        self._require("SHOP")
        return self._act(self.sim.do_kind, "NextRound")

    def pack(self, **kwargs) -> dict:
        self._require("SMODS_BOOSTER_OPENED")
        return self._act(self.sim.do_kind, "SkipPack")

    def _engine_joker(self, key: str) -> tuple[str, str | None]:
        name = KEY_TO_ENGINE.get(key)
        if name is None or key not in self.implemented_keys() or key in BANNED_JOKERS:
            raise NotAllowed(-32003, f"{key} is not implemented in balatro-rs (or banned)")
        selector = None
        if key == "j_mail":
            selector = json.dumps({"Value": self.rng.choice(list(RANK_TO_ENGINE.values()))})
        elif key == "j_castle":
            selector = json.dumps({"Suit": self.rng.choice(list(SUIT))})
        return name, selector

    def add(self, key: str, **kwargs) -> dict:
        self._require("SELECTING_HAND", "SHOP", "ROUND_EVAL")
        name, selector = self._engine_joker(key)
        try:
            self.sim.add_joker(name, selector)
        except ValueError as e:
            raise NotAllowed(-32003, str(e)) from None
        return self._snapshot()

    # ------------------------------------------------------------ sim-only extras
    def setup_blind(self, ante: int, blind: str, jokers: list[str]) -> dict:
        """Scenario setup at BLIND_SELECT: make `blind` (SMALL/BIG/BOSS) of `ante` the next
        blind and replace the jokers, before the blind is selected (so on-select jokers act)."""
        self._require("BLIND_SELECT")
        engine = [self._engine_joker(k) for k in jokers]
        try:
            self.sim.setup_blind(int(ante), blind.title(), engine)
        except ValueError as e:
            raise NotAllowed(-32003, str(e)) from None
        return self._snapshot()

    def blind_ceiling(self, deals: int = 8) -> int | None:
        """Optimistic best total score for the current blind, from when it was selected."""
        try:
            return int(self.sim.blind_ceiling(deals))
        except ValueError:
            return None
