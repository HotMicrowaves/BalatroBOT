"""Dump the live game state and the API schema to JSON so you can check field shapes.

    uvx balatrobot serve            # in another terminal, with Balatro running
    uv run python scripts/inspect_state.py
    uv run python scripts/inspect_state.py --start   # go to menu, start a run, select the blind, then dump

Writes dumps/gamestate_<phase>.json and dumps/openrpc.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from balatro_rl import BalatroClient


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:12346")
    p.add_argument("--start", action="store_true", help="start a fresh run and enter the first hand")
    p.add_argument("--out", default="dumps")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    c = BalatroClient(args.url)
    print("health:", c.health())

    try:
        (out / "openrpc.json").write_text(json.dumps(c.discover(), indent=2))
        print(f"wrote {out / 'openrpc.json'}")
    except Exception as e:  # discovery is optional
        print("rpc.discover failed:", e)

    if args.start:
        c.menu()
        s = c.start("RED", "WHITE")
        (out / "gamestate_BLIND_SELECT.json").write_text(json.dumps(s, indent=2))
        s = c.select()
    else:
        s = c.gamestate()

    path = out / f"gamestate_{s.get('state', 'unknown')}.json"
    path.write_text(json.dumps(s, indent=2))
    print(f"wrote {path}")
    print("top-level keys:", sorted(s))
    print("blinds type:", type(s.get("blinds")).__name__, "| hand type:", type(s.get("hand")).__name__)


if __name__ == "__main__":
    main()
