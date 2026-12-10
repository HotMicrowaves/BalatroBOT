"""Check the companion mod against the live game.

    uv run python scripts/check_rl_state.py                 # is the rl block there?
    uv run python scripts/check_rl_state.py --joker j_mail  # start a run, add a joker, show money ceiling
    uv run python scripts/check_rl_state.py --joker j_mail --discard-target
        # ...then discard the Mail-In rank cards in hand and show the income counter move
    uv run python scripts/check_rl_state.py --joker j_mail --discard-target --clear-blind
        # ...then set chips just under the target, play one card, cash out, and print
        #    the round-end rows and the money the reward would count

Writes dumps/rl_state.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from balatro_rl import BalatroClient
from balatro_rl import money as M
from balatro_rl import state as S


def show(s: dict) -> None:
    rl = s.get("rl")
    if rl is None:
        raise SystemExit("No `rl` block: the mod isn't loaded. Run scripts/install_mod.py and restart serve.")
    if "error" in rl:
        raise SystemExit(f"The mod is loaded but collect() failed: {rl['error']}")
    print(f"state={s.get('state')}  money={s.get('money')}  rl.version={rl.get('version')}")
    if int(rl.get("version") or 0) < M.MIN_MOD_VERSION:
        print(f"WARNING: mod is older than version {M.MIN_MOD_VERSION}; rerun scripts/install_mod.py and restart serve")
    print("targets:", rl.get("targets"))
    print("round: hands", rl.get("round_hands"), "discards", rl.get("round_discards"),
          "hand_size", rl.get("hand_size"), "p", rl.get("probabilities_normal"),
          "$/hand", rl.get("money_per_hand"), "$/discard", rl.get("money_per_discard"))
    print("income_total", rl.get("income_total"), "eval_seq", rl.get("eval_seq"))
    for j in rl.get("jokers") or []:
        print("joker:", j.get("key"), "extra =", (j.get("ability") or {}).get("extra"))
    print("deck size:", len(rl.get("deck") or []))
    if s.get("state") == "SELECTING_HAND":
        total, parts = M.max_money(s)
        print(f"money ceiling this blind: {total:.2f}  {parts}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:12346")
    p.add_argument("--joker", action="append", default=[], help="joker key to add (repeatable)")
    p.add_argument("--discard-target", action="store_true")
    p.add_argument("--clear-blind", action="store_true", help="finish the blind and check the money accounting")
    args = p.parse_args()

    c = BalatroClient(args.url)
    s = c.gamestate()
    snapshot = None
    if args.joker:
        if s.get("state") != "SELECTING_HAND":
            c.menu()
            c.start("RED", "WHITE")
            s = c.select()
        for key in args.joker:
            s = c.add(key)
            print(f"added {key}")
    show(s)
    snapshot = M.income_snapshot(s)

    if args.discard_target:
        rank = (s["rl"].get("targets") or {}).get("mail_rank")
        idx = [i for i, card in enumerate(S.hand_cards(s)) if S.card_rank(card) == rank][:5]
        if not idx and rank:
            for suit in ("H", "S"):  # put two into the hand so the payout path is exercised
                s = c.add(f"{suit}_{rank}")
            print(f"no {rank} in hand: added H_{rank} and S_{rank}")
            idx = [i for i, card in enumerate(S.hand_cards(s)) if S.card_rank(card) == rank][:5]
        if not idx:
            print(f"no {rank} in hand to discard")
        else:
            before = s["rl"]["income_total"]
            s = c.discard(idx)
            print(f"discarded {len(idx)} x {rank}: income_total {before} -> {s['rl']['income_total']}, "
                  f"money {s.get('money')}")

    if args.clear_blind:
        if s.get("state") != "SELECTING_HAND":
            raise SystemExit("--clear-blind needs a hand in progress (use --joker to start one)")
        target = S.blind_target(s)
        s = c.rpc("set", {"chips": int(target) - 1})
        s = c.play([0])
        print(f"played 1 card: state={s.get('state')} chips={S.chips_scored(s)} / target={target}")
        ev = (s.get("rl") or {}).get("last_eval")
        print("last_eval at ROUND_EVAL:", json.dumps(ev))
        if s.get("state") == "ROUND_EVAL":
            s = c.cash_out()
            ev = s["rl"].get("last_eval")
            print("rows after cash_out:", [(r["name"], r["dollars"]) for r in (ev or {}).get("rows", [])])
            print("money the reward counts this blind:", M.earned_money(snapshot, s))

    out = Path("dumps")
    out.mkdir(exist_ok=True)
    (out / "rl_state.json").write_text(json.dumps(s, indent=2))
    print(f"wrote {out / 'rl_state.json'}")


if __name__ == "__main__":
    main()
