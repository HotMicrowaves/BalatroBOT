"""Defensive accessors for the BalatroBot game-state dict.

Parts of the schema (blinds, hand, deck, shop) are not fully documented, so every
lookup goes through here. Run scripts/inspect_state.py against the live game and
adjust these helpers if the real shape differs.
"""

from __future__ import annotations

from typing import Any, Iterable


def _items(container: Any) -> Iterable[Any]:
    """Iterate values of a dict or a list; nothing for anything else."""
    if isinstance(container, dict):
        return container.values()
    if isinstance(container, list):
        return container
    return ()


def area_cards(state: dict, key: str) -> list[dict]:
    """Cards in an Area such as 'hand', 'jokers', 'cards' (deck). Accepts {cards: [...]} or a bare list."""
    area = state.get(key)
    if isinstance(area, dict):
        return list(area.get("cards") or [])
    if isinstance(area, list):
        return area
    return []


def hand_cards(state: dict) -> list[dict]:
    return area_cards(state, "hand")


def round_info(state: dict) -> dict:
    return state.get("round") or {}


def chips_scored(state: dict) -> float:
    return float(round_info(state).get("chips") or 0)


def hands_left(state: dict) -> int:
    return int(round_info(state).get("hands_left") or 0)


def discards_left(state: dict) -> int:
    return int(round_info(state).get("discards_left") or 0)


def current_blind(state: dict) -> dict | None:
    """The blind being played (status CURRENT), else the next one to select."""
    blinds = list(_items(state.get("blinds")))
    for status in ("CURRENT", "SELECT"):
        for b in blinds:
            if isinstance(b, dict) and b.get("status") == status:
                return b
    return None


def blind_target(state: dict) -> float:
    b = current_blind(state)
    return float(b.get("score") or 0) if b else 0.0


def deck_remaining(state: dict) -> int:
    return len(area_cards(state, "cards"))


def _sub(card: dict, key: str) -> dict:
    """Nested card table; empty Lua tables arrive as [] rather than {}."""
    v = card.get(key)
    return v if isinstance(v, dict) else {}


def card_rank(card: dict) -> str | None:
    return _sub(card, "value").get("rank")


def card_suit(card: dict) -> str | None:
    return _sub(card, "value").get("suit")


def card_modifier(card: dict, name: str) -> str | None:
    return _sub(card, "modifier").get(name)


def card_flag(card: dict, name: str) -> bool:
    return bool(_sub(card, "state").get(name))
