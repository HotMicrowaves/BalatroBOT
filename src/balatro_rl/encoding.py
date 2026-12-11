"""Turn a BalatroBot game state into a fixed-size float vector, and map actions to card subsets."""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import state as S
from .jokers import JOKER_INDEX, JOKER_KEYS

MAX_HAND = 15  # the agent sees/selects the 15 best hand cards (engine caps hand size at 15)

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
SUITS = ["H", "D", "C", "S"]
ENHANCEMENTS = [None, "BONUS", "MULT", "WILD", "GLASS", "STEEL", "STONE", "GOLD", "LUCKY"]
EDITIONS = [None, "FOIL", "HOLO", "POLYCHROME", "NEGATIVE"]
SEALS = [None, "RED", "BLUE", "GOLD", "PURPLE"]
CARD_FLAGS = ["present", "debuff", "hidden", "no_rank"]

CARD_FEATURES = len(RANKS) + len(SUITS) + len(ENHANCEMENTS) + len(EDITIONS) + len(SEALS) + len(CARD_FLAGS)
GLOBAL_FEATURES = 8 + len(RANKS) + len(SUITS)  # scalars + rank/suit counts
BLIND_TYPES = ["SMALL", "BIG", "BOSS"]
POKER_HANDS = ["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
               "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five"]
# blind type, jokers held, this round's joker targets (Mail-In rank, Idol rank+suit,
# Ancient suit, Castle suit), and money flags
CONTEXT_FEATURES = (len(BLIND_TYPES) + len(JOKER_KEYS)
                    + len(RANKS) + len(RANKS) + len(SUITS) + len(SUITS) + len(SUITS) + 4)
DECK_FEATURES = len(RANKS) + len(SUITS)  # rank/suit counts of the undrawn deck
TODO_FEATURES = len(POKER_HANDS)  # To Do List's target hand this round
OBS_SIZE = MAX_HAND * CARD_FEATURES + GLOBAL_FEATURES + CONTEXT_FEATURES + DECK_FEATURES + TODO_FEATURES

# Every subset of 1..5 card positions out of MAX_HAND: 15+105+455+1365+3003 = 4943
COMBOS: list[tuple[int, ...]] = [
    c for k in range(1, 6) for c in itertools.combinations(range(MAX_HAND), k)
]
N_COMBOS = len(COMBOS)
_COMBO_INDEX = {c: i for i, c in enumerate(COMBOS)}
_COMBO_TOP = np.array([c[-1] for c in COMBOS])  # highest position each combo uses
PLAY, DISCARD = 0, 1
N_ACTIONS = 2 * N_COMBOS  # [0, N_COMBOS) = play, [N_COMBOS, 2*N_COMBOS) = discard


def decode_action(action: int) -> tuple[int, tuple[int, ...]]:
    """Action index -> (PLAY|DISCARD, card positions)."""
    return divmod(int(action), N_COMBOS)[0], COMBOS[int(action) % N_COMBOS]


def encode_action(kind: int, cards: tuple[int, ...]) -> int:
    return kind * N_COMBOS + _COMBO_INDEX[tuple(sorted(cards))]


def _one_hot(vec: np.ndarray, offset: int, options: list, value) -> int:
    if value in options:
        vec[offset + options.index(value)] = 1.0
    return offset + len(options)


def _encode_card(card: dict, out: np.ndarray, offset: int) -> None:
    rank = S.card_rank(card)
    offset = _one_hot(out, offset, RANKS, rank)
    offset = _one_hot(out, offset, SUITS, S.card_suit(card))
    offset = _one_hot(out, offset, ENHANCEMENTS, S.card_modifier(card, "enhancement"))
    offset = _one_hot(out, offset, EDITIONS, S.card_modifier(card, "edition"))
    offset = _one_hot(out, offset, SEALS, S.card_modifier(card, "seal"))
    out[offset + 0] = 1.0
    out[offset + 1] = float(S.card_flag(card, "debuff"))
    out[offset + 2] = float(S.card_flag(card, "hidden"))
    out[offset + 3] = float(rank not in RANKS)


def _log_scale(x: float, max_value: float) -> float:
    return min(math.log1p(max(x, 0.0)) / math.log1p(max_value), 1.0)


def hand_order(state: dict) -> list[int]:
    """Hand indices of the visible cards, sorted by rank (high first) then suit.

    The agent always sees and selects cards in this canonical order; the env maps
    its choices back to real hand indices. Unranked cards (Stone) go last.
    """
    hand = S.hand_cards(state)

    def key(i: int):
        rank, suit = S.card_rank(hand[i]), S.card_suit(hand[i])
        r = RANKS.index(rank) if rank in RANKS else -1
        su = SUITS.index(suit) if suit in SUITS else len(SUITS)
        return (-r, su, i)

    return sorted(range(len(hand)), key=key)[:MAX_HAND]


def encode_observation(state: dict, order: list[int] | None = None, money_max: float = 0.0) -> np.ndarray:
    """money_max: the env's money ceiling for the current blind (0 if unknown)."""
    obs = np.zeros(OBS_SIZE, dtype=np.float32)
    hand = S.hand_cards(state)
    if order is None:
        order = hand_order(state)
    visible = [hand[j] for j in order]
    for i, card in enumerate(visible):
        _encode_card(card, obs, i * CARD_FEATURES)

    g = MAX_HAND * CARD_FEATURES
    target = S.blind_target(state)
    chips = S.chips_scored(state)
    obs[g + 0] = min(S.hands_left(state) / 10.0, 1.0)
    obs[g + 1] = min(S.discards_left(state) / 10.0, 1.0)
    obs[g + 2] = min(chips / target, 2.0) / 2.0 if target > 0 else 0.0
    obs[g + 3] = _log_scale(target, 1e9)
    obs[g + 4] = min(float(state.get("ante_num") or 0) / 16.0, 1.0)
    obs[g + 5] = _log_scale(float(state.get("money") or 0), 1000.0)
    obs[g + 6] = min(S.deck_remaining(state) / 100.0, 1.0)
    obs[g + 7] = float(len(hand) > MAX_HAND)
    for card in visible:  # how many of each rank / suit are in hand (pairs, flush draws)
        rank, suit = S.card_rank(card), S.card_suit(card)
        if rank in RANKS:
            obs[g + 8 + RANKS.index(rank)] += 0.25
        if suit in SUITS:
            obs[g + 8 + len(RANKS) + SUITS.index(suit)] += 1.0 / MAX_HAND

    c = g + GLOBAL_FEATURES
    blind = S.current_blind(state) or {}
    c = _one_hot(obs, c, BLIND_TYPES, blind.get("type"))
    for card in S.area_cards(state, "jokers"):
        i = JOKER_INDEX.get(card.get("key"))
        if i is not None:
            obs[c + i] += 0.5  # 1 copy = 0.5, 2+ = 1
    c += len(JOKER_KEYS)
    rl = state.get("rl") or {}
    t = rl.get("targets") or {}
    c = _one_hot(obs, c, RANKS, t.get("mail_rank"))
    c = _one_hot(obs, c, RANKS, t.get("idol_rank"))
    c = _one_hot(obs, c, SUITS, t.get("idol_suit"))
    c = _one_hot(obs, c, SUITS, t.get("ancient_suit"))
    c = _one_hot(obs, c, SUITS, t.get("castle_suit"))
    rnd = S.round_info(state)
    obs[c + 0] = _log_scale(money_max, 1000.0)
    obs[c + 1] = float((rnd.get("discards_used") or 0) == 0)      # Delayed Gratification still live
    obs[c + 2] = float(float(rl.get("money_per_discard") or 0) > 0)  # discards pay at round end
    obs[c + 3] = min(float(rl.get("probabilities_normal") or 1) / 4.0, 1.0)
    d = c + 4
    for card in S.area_cards(state, "cards"):  # what can still be drawn this round
        rank, suit = S.card_rank(card), S.card_suit(card)
        if rank in RANKS:
            obs[d + RANKS.index(rank)] += 0.25
        if suit in SUITS:
            obs[d + len(RANKS) + SUITS.index(suit)] += 1.0 / 13
    d += DECK_FEATURES
    for j in rl.get("jokers") or []:
        if j.get("key") == "j_todo_list":
            extra = (j.get("ability") or {}).get("extra")
            if isinstance(extra, dict):
                _one_hot(obs, d, POKER_HANDS, extra.get("poker_hand"))
    np.clip(obs, 0.0, 1.0, out=obs)
    return obs


def action_mask(state: dict) -> np.ndarray:
    """True for actions that are legal as far as the state shows (boss rules may still refuse)."""
    mask = np.zeros(N_ACTIONS, dtype=bool)
    if state.get("state") != "SELECTING_HAND":
        return mask
    n = min(len(S.hand_cards(state)), MAX_HAND)
    fits = _COMBO_TOP < n
    mask[:N_COMBOS] = fits & (S.hands_left(state) > 0)
    mask[N_COMBOS:] = fits & (S.discards_left(state) > 0)
    return mask
