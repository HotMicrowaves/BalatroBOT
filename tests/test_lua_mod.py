"""Run the companion mod in LuaJIT (the runtime Balatro uses) against a stubbed game."""

from pathlib import Path

import pytest

luajit = pytest.importorskip("lupa.luajit21")

MOD = Path(__file__).parent.parent / "mod" / "rl_state" / "rl_state.lua"

STUB = r"""
local function card(value, suit, center_key, seal)
  return {base = {value = value, suit = suit}, config = {center = {key = center_key}}, seal = seal}
end
local joker = setmetatable({config = {center = {key = 'j_mail'}}, ability = {
  name = 'Mail-In Rebate', extra = 5, nan = 0/0, inf = 1/0, fn = function() end, empty = {},
}}, nil)
joker.ability.self_ref = joker.ability  -- cycle
joker.ability.card = setmetatable({}, {}) -- object with metatable

G = {
  FUNCS = {},
  P_CENTERS = {c_mercury = {set = 'Planet'}, c_fool = {set = 'Tarot'}, b_red = {key = 'b_red'}},
  hand = {config = {card_limit = 8}},
  jokers = {cards = {joker}},
  playing_cards = {card('Jack', 'Hearts', 'm_gold', 'Gold'), card('10', 'Spades', 'c_base', nil)},
  GAME = {
    dollars = 4, interest_amount = 1, interest_cap = 25,
    probabilities = {normal = 1},
    modifiers = {},
    round_resets = {hands = 4, discards = 3},
    current_round = {
      mail_card = {rank = 'Jack'}, idol_card = {rank = 'Ace', suit = 'Spades'},
      ancient_card = {suit = 'Hearts'}, castle_card = {suit = 'Diamonds'},
    },
    consumeable_usage = {c_mercury = {count = 1}, c_fool = {count = 2}},
    blind = {name = 'Small Blind', dollars = 3, boss = false},
  },
}
rows_seen = {}
ease_calls = {}
function ease_dollars(mod, instant) ease_calls[#ease_calls + 1] = mod end
function add_round_eval_row(config) rows_seen[#rows_seen + 1] = config.name end
function G.FUNCS.evaluate_round()
  add_round_eval_row({name = 'blind1', dollars = 3})
  add_round_eval_row({name = 'hands', dollars = 2})
  add_round_eval_row({name = 'joker1', dollars = 4, card = {config = {center = {key = 'j_golden'}}}})
  add_round_eval_row({name = 'interest', dollars = 1})
  add_round_eval_row({name = 'bottom', dollars = 10})
end
function G.FUNCS.setup_run(e) G.GAME.viewed_back = nil end
function Back(center) return {center = center} end
G.GAME.selected_back = {effect = {center = {key = 'b_red'}}}
BB_GAMESTATE = {get_gamestate = function() return {state = 'SELECTING_HAND'} end}
"""


def run_mod():
    lua = luajit.LuaRuntime(unpack_returned_tuples=True)
    lua.execute(STUB)
    lua.execute(MOD.read_text(encoding="utf-8"))
    return lua


def to_py(obj):
    """Lua table -> python dict/list (1..n integer keys become a list)."""
    if hasattr(obj, "items"):
        d = {k: to_py(v) for k, v in obj.items()}
        if d and all(isinstance(k, int) for k in d) and sorted(d) == list(range(1, len(d) + 1)):
            return [d[i] for i in range(1, len(d) + 1)]
        return d
    return obj


def test_mod_compiles_and_installs():
    lua = run_mod()
    assert lua.eval("RL_STATE.installed") is True


def test_rl_block_contents():
    lua = run_mod()
    s = to_py(lua.eval("BB_GAMESTATE.get_gamestate()"))
    rl = s["rl"]
    assert "error" not in rl, rl.get("error")
    assert rl["targets"] == {"mail_rank": "J", "idol_rank": "A", "idol_suit": "S",
                             "ancient_suit": "H", "castle_suit": "D"}
    assert rl["hand_size"] == 8 and rl["round_hands"] == 4 and rl["round_discards"] == 3
    assert rl["planets_used"] == 1
    assert rl["blind"]["dollars"] == 3 and rl["blind"]["boss"] is False
    assert rl["deck"][0] == {"rank": "J", "suit": "H", "enhancement": "m_gold", "seal": "Gold",
                             "debuff": False}
    assert rl["deck"][1]["rank"] == "T"
    ability = rl["jokers"][0]["ability"]
    assert rl["jokers"][0]["key"] == "j_mail"
    assert ability["extra"] == 5 and ability["name"] == "Mail-In Rebate"
    for dropped in ("nan", "inf", "fn", "empty", "card", "self_ref"):  # self_ref: cycle
        assert dropped not in ability


def test_money_counters_and_eval_rows():
    lua = run_mod()
    lua.execute("ease_dollars(5); ease_dollars(-2); ease_dollars(3)")
    assert list(to_py(lua.eval("ease_calls"))) == [5, -2, 3]  # original still called
    lua.execute("G.FUNCS.evaluate_round()")
    rl = to_py(lua.eval("BB_GAMESTATE.get_gamestate()"))["rl"]
    assert rl["income_total"] == 8 and rl["loss_total"] == 2
    ev = rl["last_eval"]
    assert ev["seq"] == 1 and ev["income_before"] == 8 and ev["saved"] is False
    assert [r["name"] for r in ev["rows"]] == ["blind1", "hands", "joker1", "interest"]
    assert ev["rows"][2]["key"] == "j_golden" and "key" not in ev["rows"][0]
    assert list(to_py(lua.eval("rows_seen")))[-1] == "bottom"  # original still called


def test_collect_errors_do_not_break_api():
    lua = run_mod()
    lua.execute("G.jokers = {cards = 5}")  # ipairs(5) raises inside collect
    s = to_py(lua.eval("BB_GAMESTATE.get_gamestate()"))
    assert s["state"] == "SELECTING_HAND"
    assert "error" in s["rl"]


def test_setup_run_restores_viewed_back():
    lua = run_mod()
    lua.execute("G.FUNCS.setup_run({config = {}})")
    assert lua.eval("G.GAME.viewed_back.center.key") == "b_red"


def test_installs_later_if_balatrobot_loads_after():
    lua = luajit.LuaRuntime(unpack_returned_tuples=True)
    lua.execute(STUB)
    lua.execute("_BB = BB_GAMESTATE; BB_GAMESTATE = nil; Game = {update = function(self, dt) end}")
    lua.execute(MOD.read_text(encoding="utf-8"))
    assert not lua.eval("RL_STATE.installed")
    lua.execute("BB_GAMESTATE = _BB; Game.update(Game, 0.1)")
    assert lua.eval("RL_STATE.installed") is True
    assert lua.eval("BB_GAMESTATE.get_gamestate().rl.ready") is True
