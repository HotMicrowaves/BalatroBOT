"""Copy the companion mod (mod/rl_state) into Balatro's Mods folder.

    uv run python scripts/install_mod.py

Restart `uvx balatrobot serve` afterwards; mods only load at game start.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "mod" / "rl_state"
NAME = "balatro_rl_state"


def main() -> None:
    mods = Path(os.environ["APPDATA"]) / "Balatro" / "Mods"
    if not mods.is_dir():
        raise SystemExit(f"Mods folder not found: {mods}")
    dest = mods / NAME
    dest.mkdir(exist_ok=True)
    for f in SRC.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)
            print(f"copied {f.name} -> {dest}")
    print("Done. Restart `uvx balatrobot serve` to load it.")


if __name__ == "__main__":
    main()
