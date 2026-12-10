"""A tiny offline stand-in for the BalatroBot server, for tests and wiring checks.

It mirrors the real API's method names, state names and nested shapes (including the
`rl` block from mod/rl_state), but the rules are simplified: basic poker hands, no shop,
no boss effects. Jokers can be added with `add`; only Mail-In Rebate does anything.
Do not treat results against it as meaningful Balatro performance.
"""

from __future__ import annotations

import random
from collections import Counter

from .client import BadRequest, InvalidState, NotAllowed

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
SUITS = ["H", "D", "C", "S"]
CHIP_VALUE = {r: (int(r) if r.isdigit() else 10) for r in RANKS} | {"A": 11}
# hand name -> (chips, mult)
HANDS = {
    "Straight Flush": (100, 8), "Four of a Kind": (60, 7), "Full House": (40, 4),
    "Flush": (35, 4), "Straight": (30, 4), "Three of a Kind": (30, 3),
    "Two Pair": (20, 2), "Pair": (10, 2), "High Card": (5, 1),
}
BASE_SCORE = [300, 800, 2000, 5000, 11000, 20000, 35000, 50000]


def evaluate(cards: list[dict]) -> tuple[str, list[dict]]:
    """Return (hand name, scoring cards) using simplified Balatro rules."""
    ranks = [c["value"]["rank"] for c in cards]
    counts = Counter(ranks)
    groups = sorted(counts.values(), reverse=True)
    flush = len(cards) == 5 and len({c["value"]["suit"] for c in cards}) == 1
    idx = sorted(RANKS.index(r) for r in ranks)
    straight = len(cards) == 5 and len(set(idx)) == 5 and (idx[-1] - idx[0] == 4 or idx == [0, 1, 2, 3, 12])
    if straight and flush:
        return "Straight Flush", cards
    if groups[0] == 4:
        name = "Four of a Kind"
    elif groups[:2] == [3, 2]:
        return "Full House", cards
    elif flush:
        return "Flush", cards
    elif straight:
        return "Straight", cards
    elif groups[0] == 3:
        name = "Three of a Kind"
    elif groups[:2] == [2, 2]:
        name = "Two Pair"
    elif groups[0] == 2:
        name = "Pair"
    else:
        best = max(cards, key=lambda c: RANKS.index(c["value"]["rank"]))
        return "High Card", [best]
    return name, [c for c in cards if counts[c["value"]["rank"]] >= 2]


def _card(rank: str, suit: str, cid: int) -> dict:
    return {
        "id": cid, "key": f"{suit}_{rank}", "set": "DEFAULT", "label": f"{rank} of {suit}",
        "value": {"suit": suit, "rank": rank, "effect": ""},
        "modifier": {"seal": None, "edition": None, "enhancement": None,
                     "eternal": False, "perishable": None, "rental": False},
        "state": {"debuff": False, "hidden": False, "highlight": False},
        "cost": {"sell": 1, "buy": 0},
    }


class FakeBalatroClient:
    def __init__(self, seed: int | None = None, hand_size: int = 8):
        self.rng = random.Random(seed)
        self.hand_size = hand_size
        self.phase = "MENU"
        # rl-block counters, cumulative like the real mod
        self.income_total = 0
        self.eval_seq = 0
        self.last_eval: dict | None = None
        self.jokers: list[str] = []
        self.full_deck: list[dict] = []
        self.mail_rank = "A"

    def reseed(self, seed: int) -> None:
        self.rng = random.Random(seed)

    # ---- state snapshot in the real API's shape
    def _snapshot(self) -> dict:
        if self.phase == "MENU":
            return {"state": "MENU"}
        names = ["SMALL", "BIG", "BOSS"]
        blinds = {}
        for i, t in enumerate(names):
            status = "DEFEATED" if i < self.blind_idx else ("UPCOMING" if i > self.blind_idx else
                     ("CURRENT" if self.phase in ("SELECTING_HAND", "ROUND_EVAL") else "SELECT"))
            blinds[t.lower()] = {"type": t, "status": status, "name": f"{t.title()} Blind",
                                 "effect": "", "score": self._target(i)}
        return {
            "state": self.phase, "ante_num": self.ante, "round_num": self.round_num,
            "money": self.money, "deck": "RED", "stake": "WHITE", "seed": "FAKE", "won": self.won,
            "round": {"hands_left": self.hands_left, "hands_played": 4 - self.hands_left,
                      "discards_left": self.discards_left, "discards_used": 4 - self.discards_left,
                      "reroll_cost": 5, "chips": self.chips},
            "blinds": blinds,
            "hand": {"count": len(self.hand), "limit": self.hand_size, "highlighted_limit": 5,
                     "cards": [dict(c) for c in self.hand]},
            "cards": {"count": len(self.deck), "limit": 52, "cards": [dict(c) for c in self.deck]},
            "jokers": {"count": len(self.jokers), "limit": 5,
                       "cards": [{"key": k, "set": "JOKER", "label": k} for k in self.jokers]},
            "consumables": {"count": 0, "limit": 2, "cards": []},
            "rl": self._rl(),
        }

    def _rl(self) -> dict:
        from .money import JOKER_DEFAULTS
        return {
            "version": 2, "ready": True,
            "income_total": self.income_total, "loss_total": 0,
            "eval_seq": self.eval_seq, "last_eval": self.last_eval, "dollars": self.money,
            "money_per_hand": 1, "money_per_discard": 0, "no_interest": False,
            "interest_amount": 1, "interest_cap": 25, "probabilities_normal": 1,
            "hand_size": self.hand_size, "round_hands": 4, "round_discards": 4,
            "blind": {"name": "", "dollars": self._blind_dollars(), "boss": self.blind_idx == 2,
                      "disabled": False},
            "targets": {"mail_rank": self.mail_rank, "idol_rank": "A", "idol_suit": "S",
                        "ancient_suit": "H", "castle_suit": "D"},
            "jokers": [{"key": k, "ability": dict(JOKER_DEFAULTS.get(k, {})), "debuff": False}
                       for k in self.jokers],
            "deck": [{"rank": c["value"]["rank"], "suit": c["value"]["suit"],
                      "enhancement": "c_base", "debuff": False} for c in self.full_deck],
            "planets_used": 0,
        }

    def _blind_dollars(self) -> int:
        return (3, 4, 5)[self.blind_idx]

    def _earn(self, amount: int) -> None:
        self.money += amount
        if amount > 0:
            self.income_total += amount

    def _target(self, blind_idx: int) -> int:
        base = BASE_SCORE[min(self.ante, 8) - 1]
        return int(base * (1.0, 1.5, 2.0)[blind_idx])

    def _require(self, *phases: str) -> None:
        if self.phase not in phases:
            raise InvalidState(-32002, f"not allowed in {self.phase}")

    def _new_round(self) -> None:
        self.deck = [_card(r, s, i) for i, (r, s) in enumerate((r, s) for s in SUITS for r in RANKS)]
        self.full_deck = list(self.deck)
        self.rng.shuffle(self.deck)
        self.mail_rank = self.rng.choice(RANKS)
        self.hand = []
        self.hands_left, self.discards_left, self.chips = 4, 4, 0
        self._draw()

    def _draw(self) -> None:
        while len(self.hand) < self.hand_size and self.deck:
            self.hand.append(self.deck.pop())

    def _pick(self, cards: list[int]) -> list[dict]:
        if not cards or len(cards) > 5 or len(set(cards)) != len(cards):
            raise BadRequest(-32001, "need 1-5 distinct cards")
        if any(i < 0 or i >= len(self.hand) for i in cards):
            raise BadRequest(-32001, "card index out of range")
        picked = [self.hand[i] for i in cards]
        self.hand = [c for i, c in enumerate(self.hand) if i not in set(cards)]
        return picked

    # ---- API methods
    def health(self) -> dict:
        return {"status": "ok"}

    def gamestate(self) -> dict:
        return self._snapshot()

    def menu(self) -> dict:
        self.phase = "MENU"
        return self._snapshot()

    def start(self, deck: str = "RED", stake: str = "WHITE", seed: str | None = None) -> dict:
        self._require("MENU")
        self.ante, self.round_num, self.blind_idx, self.money, self.won = 1, 0, 0, 4, False
        self.jokers = []
        self.hand, self.deck = [], []
        self.hands_left, self.discards_left, self.chips = 4, 4, 0
        self.phase = "BLIND_SELECT"
        return self._snapshot()

    def select(self) -> dict:
        self._require("BLIND_SELECT")
        self.round_num += 1
        self._new_round()
        self.phase = "SELECTING_HAND"
        return self._snapshot()

    def play(self, cards: list[int]) -> dict:
        self._require("SELECTING_HAND")
        picked = self._pick(cards)
        name, scoring = evaluate(picked)
        chips, mult = HANDS[name]
        self.chips += (chips + sum(CHIP_VALUE[c["value"]["rank"]] for c in scoring)) * mult
        self.hands_left -= 1
        if self.chips >= self._target(self.blind_idx):
            self.phase = "ROUND_EVAL"
            self.eval_seq += 1
            rows = [{"name": "blind1", "dollars": self._blind_dollars()},
                    {"name": "hands", "dollars": self.hands_left}]
            if self.money >= 5:
                rows.append({"name": "interest", "dollars": min(self.money // 5, 5)})
            self.last_eval = {"seq": self.eval_seq, "income_before": self.income_total,
                              "loss_before": 0, "rows": rows, "saved": False}
            if self.ante == 8 and self.blind_idx == 2:
                self.won = True
        elif self.hands_left == 0:
            self.phase = "GAME_OVER"
        else:
            self._draw()
        return self._snapshot()

    def discard(self, cards: list[int]) -> dict:
        self._require("SELECTING_HAND")
        if self.discards_left <= 0:
            raise NotAllowed(-32003, "no discards left")
        picked = self._pick(cards)
        if "j_mail" in self.jokers:
            for c in picked:
                if c["value"]["rank"] == self.mail_rank:
                    self._earn(5)
        self.discards_left -= 1
        self._draw()
        return self._snapshot()

    def cash_out(self) -> dict:
        self._require("ROUND_EVAL")
        self._earn(sum(r["dollars"] for r in self.last_eval["rows"]))
        self.phase = "SHOP"
        return self._snapshot()

    def next_round(self) -> dict:
        self._require("SHOP")
        self.blind_idx += 1
        if self.blind_idx == 3:
            self.blind_idx, self.ante = 0, self.ante + 1
        self.chips = 0
        self.phase = "BLIND_SELECT"
        return self._snapshot()

    def pack(self, **kwargs) -> dict:
        self._require("SMODS_BOOSTER_OPENED")
        self.phase = "SHOP"
        return self._snapshot()

    def add(self, key: str, **kwargs) -> dict:
        self._require("SELECTING_HAND", "SHOP", "ROUND_EVAL")
        if key.startswith("j_"):
            if len(self.jokers) >= 5:
                raise NotAllowed(-32003, "joker slots full")
            self.jokers.append(key)
        return self._snapshot()
