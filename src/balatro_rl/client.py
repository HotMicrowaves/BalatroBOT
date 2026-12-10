"""Thin JSON-RPC 2.0 client for the BalatroBot mod (https://github.com/coder/balatrobot).

Start the game bridge first, e.g.  `uvx balatrobot serve --fast`
"""

from __future__ import annotations

import itertools
from typing import Any

import requests

DEFAULT_URL = "http://127.0.0.1:12346"


class BalatroRPCError(Exception):
    """Base error returned by the BalatroBot server."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.data = data


class InternalError(BalatroRPCError):  # -32000
    pass


class BadRequest(BalatroRPCError):  # -32001
    pass


class InvalidState(BalatroRPCError):  # -32002: action not allowed in this game state
    pass


class NotAllowed(BalatroRPCError):  # -32003: game rules forbid the action
    pass


_ERRORS = {-32000: InternalError, -32001: BadRequest, -32002: InvalidState, -32003: NotAllowed}


class BalatroClient:
    """Calls BalatroBot methods. Every game action returns the new game state dict."""

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 30.0):
        self.url = url
        self.timeout = timeout
        self._ids = itertools.count(1)
        self._session = requests.Session()

    def rpc(self, method: str, params: dict | None = None) -> Any:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "id": next(self._ids)}
        if params:
            payload["params"] = params
        resp = self._session.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            err = data["error"]
            cls = _ERRORS.get(err.get("code"), BalatroRPCError)
            raise cls(err.get("code", 0), err.get("message", ""), err.get("data"))
        return data["result"]

    # --- info ---
    def health(self) -> dict:
        return self.rpc("health")

    def gamestate(self) -> dict:
        return self.rpc("gamestate")

    def discover(self) -> dict:
        return self.rpc("rpc.discover")

    # --- run control ---
    def menu(self) -> dict:
        return self.rpc("menu")

    def start(self, deck: str = "RED", stake: str = "WHITE", seed: str | None = None) -> dict:
        params = {"deck": deck, "stake": stake}
        if seed:
            params["seed"] = seed
        return self.rpc("start", params)

    # --- debug ---
    def add(self, key: str, **kwargs: Any) -> dict:
        """Give a card by key, e.g. add("j_mail"). kwargs: seal, edition, enhancement, eternal, ..."""
        return self.rpc("add", {"key": key, **kwargs})

    # --- blind select ---
    def select(self) -> dict:
        return self.rpc("select")

    def skip(self) -> dict:
        return self.rpc("skip")

    # --- hand ---
    def play(self, cards: list[int]) -> dict:
        return self.rpc("play", {"cards": list(cards)})

    def discard(self, cards: list[int]) -> dict:
        return self.rpc("discard", {"cards": list(cards)})

    # --- round end / shop ---
    def cash_out(self) -> dict:
        return self.rpc("cash_out")

    def next_round(self) -> dict:
        return self.rpc("next_round")

    def buy(self, **kwargs: int) -> dict:  # card=, voucher= or pack=
        return self.rpc("buy", kwargs)

    def sell(self, **kwargs: int) -> dict:  # joker= or consumable=
        return self.rpc("sell", kwargs)

    def reroll(self) -> dict:
        return self.rpc("reroll")

    def pack(self, **kwargs: Any) -> dict:  # card=, targets=, or skip=True
        return self.rpc("pack", kwargs)

    def use(self, consumable: int, cards: list[int] | None = None) -> dict:
        params: dict[str, Any] = {"consumable": consumable}
        if cards:
            params["cards"] = list(cards)
        return self.rpc("use", params)
