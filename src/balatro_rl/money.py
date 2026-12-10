"""Money accounting for the blind reward.

Two halves:

* `max_money(state)`: a hypothetical ceiling on the money one blind could make with
  the jokers currently held, using expected values for chance-based payouts (Lucky
  cards, Business Card, Reserved Parking). The terms are deliberately optimistic and
  can conflict (e.g. Mail-In Rebate wants discards used, Delayed Gratification wants
  them kept); the total is a ceiling, not a plan.
* `earned_money(...)`: the money the blind actually made, from the companion mod's
  counters: positive `ease_dollars` during the blind plus the round-end rows, minus
  the blind payout, interest and tags (those don't depend on how the hand was played).

Both read the `rl` block added by mod/rl_state. Without it, `max_money` falls back
to the leftover-hands term and `earned_money` returns None.

Static economy jokers (STATIC_JOKERS: Golden Joker, Rocket, Satellite, Cloud 9) pay
no matter how the hand is played, so they are left out of both the ceiling and the
money earned: the reward only covers money the agent's choices can change.

Add a joker: write `def _my_joker(ctx, ability) -> float` and register it in
`JOKER_FLAT` (independent payout) or handle it in the per-card / discard sections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from . import state as S

FACE_RANKS = {"J", "Q", "K"}
LOW_RANKS = {"2", "3", "4", "5"}  # Hack
GOLD_SEAL_DOLLARS = 3
GOLD_CARD_HELD_DOLLARS = 3        # m_gold h_dollars
LUCKY_DOLLARS, LUCKY_ODDS = 20, 15  # m_lucky p_dollars, 1 in 15


# ------------------------------------------------------------------ inputs
@dataclass
class DeckCard:
    rank: str | None
    suit: str | None
    enhancement: str | None  # c_base, m_gold, m_lucky, m_wild, m_stone, ...
    seal: str | None         # Gold, Red, Blue, Purple
    debuff: bool = False


@dataclass
class Joker:
    key: str
    ability: dict = field(default_factory=dict)
    debuff: bool = False

    def extra(self, name: str | None = None, default: float = 0.0) -> float:
        """ability.extra (number) or ability.extra[name] (table), with a default."""
        ex = self.ability.get("extra")
        if name is None:
            return float(ex) if isinstance(ex, (int, float)) else default
        if isinstance(ex, dict) and isinstance(ex.get(name), (int, float)):
            return float(ex[name])
        return default


# defaults from the game's P_CENTERS, used when the mod is missing
JOKER_DEFAULTS: dict[str, dict] = {
    "j_mail": {"extra": 5},
    "j_business": {"extra": 2},
    "j_reserved_parking": {"extra": {"odds": 2, "dollars": 1}},
    "j_faceless": {"extra": {"dollars": 5, "faces": 3}},
    "j_ticket": {"extra": 4},
    "j_rough_gem": {"extra": 1},
    "j_todo_list": {"extra": {"dollars": 4, "poker_hand": "High Card"}},
    "j_trading": {"extra": 3},
    "j_delayed_grat": {"extra": 2},
    "j_golden": {"extra": 4},
    "j_cloud_9": {"extra": 1},
    "j_rocket": {"extra": {"dollars": 1, "increase": 2}},
    "j_satellite": {"extra": 1},
    "j_matador": {"extra": 8},
    "j_mime": {"extra": 1},
    "j_hack": {"extra": 1},
    "j_sock_and_buskin": {"extra": 1},
    "j_hanging_chad": {"extra": 2},
    "j_dusk": {"extra": 1},
    "j_selzer": {"extra": 10},
}


MIN_MOD_VERSION = 2  # round-end rows carry the paying joker's key from version 2

# pay out regardless of play: excluded from the money reward entirely
STATIC_JOKERS = {"j_golden", "j_rocket", "j_satellite", "j_cloud_9"}

# jokers whose money depends on what the agent plays, holds or discards
# (the default pool for random starting jokers)
MONEY_JOKERS = [
    "j_mail", "j_business", "j_reserved_parking", "j_faceless", "j_ticket", "j_rough_gem",
    "j_todo_list", "j_trading", "j_delayed_grat",
]


@dataclass
class MoneyContext:
    hands: int
    discards: int
    hand_size: int
    prob: float
    money_per_hand: float
    money_per_discard: float
    is_boss: bool
    boss_disabled: bool
    planets_used: int
    deck: list[DeckCard]
    jokers: list[Joker]
    mail_rank: str | None

    def count(self, key: str) -> int:
        return sum(1 for j in self.jokers if j.key == key and not j.debuff)

    def total(self, key: str, name: str | None = None) -> float:
        default = _default_extra(key, name)
        return sum(j.extra(name, default) for j in self.jokers if j.key == key and not j.debuff)

    def chance(self, odds: float) -> float:
        return min(self.prob / odds, 1.0) if odds > 0 else 0.0

    def is_face(self, c: DeckCard) -> bool:
        if c.enhancement == "m_stone":
            return False
        return self.count("j_pareidolia") > 0 or c.rank in FACE_RANKS

    @staticmethod
    def is_suit(c: DeckCard, suit: str) -> bool:
        if c.enhancement == "m_stone":
            return False
        return c.suit == suit or c.enhancement == "m_wild"


def _default_extra(key: str, name: str | None) -> float:
    ex = JOKER_DEFAULTS.get(key, {}).get("extra")
    if name is None:
        return float(ex) if isinstance(ex, (int, float)) else 0.0
    return float(ex.get(name, 0)) if isinstance(ex, dict) else 0.0


def build_context(state: dict) -> MoneyContext:
    rl = state.get("rl") or {}
    rnd = S.round_info(state)

    if isinstance(rl.get("jokers"), list):
        jokers = [Joker(j.get("key") or "", j.get("ability") or {}, bool(j.get("debuff")))
                  for j in rl["jokers"] if isinstance(j, dict)]
    else:  # no mod: keys from the API, default numbers
        jokers = [Joker(c.get("key") or "", dict(JOKER_DEFAULTS.get(c.get("key"), {})))
                  for c in S.area_cards(state, "jokers")]

    if isinstance(rl.get("deck"), list):
        deck = [DeckCard(d.get("rank"), d.get("suit"), d.get("enhancement"), d.get("seal"),
                         bool(d.get("debuff"))) for d in rl["deck"] if isinstance(d, dict)]
    else:  # no mod: draw pile + hand from the API
        deck = [_api_card(c) for c in S.hand_cards(state) + S.area_cards(state, "cards")]

    blind = S.current_blind(state) or {}
    rl_blind = rl.get("blind") or {}
    targets = rl.get("targets") or {}
    return MoneyContext(
        hands=int(rl.get("round_hands") or (rnd.get("hands_left", 0) + rnd.get("hands_played", 0)) or 4),
        discards=int(rl.get("round_discards") if rl.get("round_discards") is not None
                     else (rnd.get("discards_left", 0) + rnd.get("discards_used", 0))),
        hand_size=int(rl.get("hand_size") or (state.get("hand") or {}).get("limit") or 8),
        prob=float(rl.get("probabilities_normal") or 1.0),
        money_per_hand=float(rl.get("money_per_hand", 1) or 0),
        money_per_discard=float(rl.get("money_per_discard", 0) or 0),
        is_boss=bool(rl_blind.get("boss")) or blind.get("type") == "BOSS",
        boss_disabled=bool(rl_blind.get("disabled")),
        planets_used=int(rl.get("planets_used") or 0),
        deck=deck,
        jokers=jokers,
        mail_rank=targets.get("mail_rank"),
    )


_ENH = {"BONUS": "m_bonus", "MULT": "m_mult", "WILD": "m_wild", "GLASS": "m_glass",
        "STEEL": "m_steel", "STONE": "m_stone", "GOLD": "m_gold", "LUCKY": "m_lucky"}


def _api_card(c: dict) -> DeckCard:
    enh = S.card_modifier(c, "enhancement")
    seal = S.card_modifier(c, "seal")
    return DeckCard(S.card_rank(c), S.card_suit(c), _ENH.get(enh, "c_base"),
                    seal.title() if isinstance(seal, str) else None, S.card_flag(c, "debuff"))


# ------------------------------------------------------------------ ceiling
def _top_sum(values: list[float], k: int) -> float:
    return sum(sorted((v for v in values if v > 0), reverse=True)[:max(k, 0)])


def _played_triggers(ctx: MoneyContext, c: DeckCard) -> float:
    """Expected times a scored card triggers (1 + retriggers)."""
    t = 1.0
    t += 1.0 if c.seal == "Red" else 0.0
    t += ctx.total("j_sock_and_buskin") if ctx.is_face(c) else 0.0
    t += ctx.total("j_hack") if c.rank in LOW_RANKS and c.enhancement != "m_stone" else 0.0
    t += ctx.count("j_selzer")                              # every played card, while it lasts
    t += ctx.total("j_dusk") / max(ctx.hands, 1)            # final hand only
    t += ctx.total("j_hanging_chad") / 5.0                  # first scored card of each hand
    return t


def _held_triggers(ctx: MoneyContext, c: DeckCard) -> float:
    return 1.0 + (1.0 if c.seal == "Red" else 0.0) + ctx.total("j_mime")


def max_money(state: dict) -> tuple[float, dict[str, float]]:
    """Hypothetical money ceiling for one blind with the current jokers. Returns (total, breakdown)."""
    ctx = build_context(state)
    parts: dict[str, float] = {}
    H, D, HS = ctx.hands, ctx.discards, ctx.hand_size
    live = [c for c in ctx.deck if not c.debuff]

    # leftover hands / discards paid at round end ($1 per hand by default, Green Deck pays discards)
    parts["hands_left"] = ctx.money_per_hand * max(H - 1, 0)
    if ctx.money_per_discard > 0:
        parts["discards_left"] = ctx.money_per_discard * D

    # --- per scored card (best 5 per hand)
    business = ctx.total("j_business") * ctx.chance(2)
    ticket = ctx.total("j_ticket")
    gem = ctx.total("j_rough_gem")
    lucky = LUCKY_DOLLARS * ctx.chance(LUCKY_ODDS)

    def scored_value(c: DeckCard) -> float:
        v = GOLD_SEAL_DOLLARS if c.seal == "Gold" else 0.0
        v += ticket if c.enhancement == "m_gold" else 0.0
        v += gem if ctx.is_suit(c, "D") else 0.0
        v += lucky if c.enhancement == "m_lucky" else 0.0
        v += business if ctx.is_face(c) else 0.0
        return v * _played_triggers(ctx, c)

    played = _top_sum([scored_value(c) for c in live], 5 * H)
    if played:
        parts["scored_cards"] = played

    # --- held in hand each hand played (Reserved Parking)
    parking = sum(
        j.extra("dollars", 1) * ctx.chance(j.extra("odds", 2))
        for j in ctx.jokers if j.key == "j_reserved_parking" and not j.debuff
    )
    if parking:
        held = _top_sum([parking * _held_triggers(ctx, c) for c in live if ctx.is_face(c)], HS - 1)
        parts["held_cards"] = held * H

    # --- gold cards held at end of round
    gold_end = _top_sum([GOLD_CARD_HELD_DOLLARS * _held_triggers(ctx, c)
                         for c in live if c.enhancement == "m_gold"], HS)
    if gold_end:
        parts["gold_cards_end"] = gold_end

    # --- discards
    if ctx.count("j_mail") and ctx.mail_rank:
        n = sum(1 for c in ctx.deck if c.rank == ctx.mail_rank and c.enhancement != "m_stone")
        parts["j_mail"] = ctx.total("j_mail") * min(n, 5 * D)
    if ctx.count("j_faceless"):
        faces = sum(1 for c in ctx.deck if ctx.is_face(c))
        need = next((j.extra("faces", 3) for j in ctx.jokers if j.key == "j_faceless" and not j.debuff), 3)
        parts["j_faceless"] = ctx.total("j_faceless", "dollars") * min(D, faces // max(int(need), 1))
    if ctx.count("j_trading") and D >= 1:
        parts["j_trading"] = ctx.total("j_trading")
    if ctx.count("j_delayed_grat"):
        parts["j_delayed_grat"] = ctx.total("j_delayed_grat") * D

    # --- jokers paid for a specific play (To Do List hand type, triggering the boss)
    for key, fn in JOKER_FLAT.items():
        if ctx.count(key):
            v = fn(ctx)
            if v:
                parts[key] = v

    return float(sum(parts.values())), parts


JOKER_FLAT = {
    "j_todo_list": lambda ctx: ctx.total("j_todo_list", "dollars") * ctx.hands,
    "j_matador": lambda ctx: ctx.total("j_matador") if ctx.is_boss and not ctx.boss_disabled else 0.0,
}


# ------------------------------------------------------------------ actual
EXCLUDED_ROWS = ("blind1", "interest")  # plus every row starting with "tag"


def income_snapshot(state: dict) -> dict | None:
    """Counters to diff against at the end of the blind (None if the mod is missing)."""
    rl = state.get("rl") or {}
    if "income_total" not in rl:
        return None
    return {"income_total": float(rl["income_total"]), "eval_seq": int(rl.get("eval_seq") or 0)}


def earned_money(start: dict | None, end_state: dict) -> float | None:
    """Money made by the blind: in-blind income + round-end rows, except the blind payout,
    interest, tags and static jokers (STATIC_JOKERS; needs mod version 2 to tell them apart).

    `end_state` must be after the round evaluation (the cash_out response). Returns None
    if the mod is missing, the evaluation doesn't belong to this blind, or Mr. Bones saved it.
    """
    rl = end_state.get("rl") or {}
    ev = rl.get("last_eval")
    if start is None or not isinstance(ev, dict):
        return None
    if int(ev.get("seq") or 0) <= start["eval_seq"] or ev.get("saved"):
        return None
    in_blind = max(float(ev.get("income_before") or 0) - start["income_total"], 0.0)
    rows = ev.get("rows") or []
    round_end = sum(float(r.get("dollars") or 0) for r in rows if _counts(r))
    return in_blind + round_end


def _counts(row: Any) -> bool:
    """Round-end rows the agent's play can change."""
    if not isinstance(row, dict):
        return False
    name = str(row.get("name", ""))
    if name in EXCLUDED_ROWS or name.startswith("tag"):
        return False
    return row.get("key") not in STATIC_JOKERS


def discard_penalty_exempt(state: dict) -> bool:
    """Keeping discards pays: Green Deck style money per discard, or Delayed Gratification."""
    rl = state.get("rl") or {}
    if float(rl.get("money_per_discard") or 0) > 0:
        return True
    keys = [j.get("key") for j in rl["jokers"]] if isinstance(rl.get("jokers"), list) else \
        [c.get("key") for c in S.area_cards(state, "jokers")]
    return "j_delayed_grat" in keys
