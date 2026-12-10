import pytest

from balatro_rl import money as M


def card(rank, suit="H", enh="c_base", seal=None, debuff=False):
    return {"rank": rank, "suit": suit, "enhancement": enh, "seal": seal, "debuff": debuff}


def state(jokers=(), deck=(), **rl):
    base = {"round_hands": 4, "round_discards": 3, "hand_size": 8, "probabilities_normal": 1,
            "money_per_hand": 1, "money_per_discard": 0, "targets": {"mail_rank": "J"},
            "jokers": [{"key": k, "ability": a} for k, a in jokers], "deck": list(deck),
            "blind": {"boss": False}}
    base.update(rl)
    return {"state": "SELECTING_HAND", "rl": base, "blinds": {"small": {"type": "SMALL", "status": "CURRENT", "score": 300}}}


def test_no_jokers_is_leftover_hands_only():
    total, parts = M.max_money(state())
    assert total == 3 and parts == {"hands_left": 3}


def test_mail_in_uses_rank_count_and_discard_capacity():
    deck = [card("J", s) for s in "HDCS"] + [card("2")]
    total, parts = M.max_money(state([("j_mail", {"extra": 5})], deck))
    assert parts["j_mail"] == 20
    deck = [card("J")] * 20
    _, parts = M.max_money(state([("j_mail", {"extra": 5})], deck, round_discards=1))
    assert parts["j_mail"] == 25  # at most 5 cards per discard


def test_business_card_expected_value_and_probability():
    deck = [card("K")] * 3
    _, parts = M.max_money(state([("j_business", {"extra": 2})], deck))
    assert parts["scored_cards"] == pytest.approx(3 * 2 * 0.5)
    _, parts = M.max_money(state([("j_business", {"extra": 2})], deck, probabilities_normal=2))
    assert parts["scored_cards"] == pytest.approx(3 * 2 * 1.0)  # Oops! All 6s


def test_gold_seal_with_red_seal_retrigger_and_lucky_ev():
    deck = [card("5", seal="Gold"), card("6", seal="Red", enh="m_lucky")]
    _, parts = M.max_money(state((), deck))
    # gold seal: $3 once; lucky + red seal: 2 triggers x 20/15
    assert parts["scored_cards"] == pytest.approx(3 + 2 * 20 / 15)
    _, parts = M.max_money(state([("j_hack", {"extra": 1})], deck))
    assert parts["scored_cards"] == pytest.approx(3 * 2 + 2 * 20 / 15)  # Hack retriggers the 5


def test_reserved_parking_and_mime_and_gold_held():
    deck = [card("Q"), card("K", enh="m_gold")]
    jokers = [("j_reserved_parking", {"extra": {"odds": 2, "dollars": 1}}), ("j_mime", {"extra": 1})]
    _, parts = M.max_money(state(jokers, deck))
    assert parts["held_cards"] == pytest.approx(2 * (0.5 * 2) * 4)  # 2 faces x EV x mime x 4 hands
    assert parts["gold_cards_end"] == pytest.approx(3 * 2)


def test_flat_and_discard_jokers():
    deck = [card("9")] * 2 + [card("K")] * 6
    jokers = [("j_golden", {"extra": 4}), ("j_cloud_9", {"extra": 1}), ("j_faceless", {"extra": {"dollars": 5, "faces": 3}}),
              ("j_delayed_grat", {"extra": 2}), ("j_todo_list", {"extra": {"dollars": 4, "poker_hand": "Pair"}}),
              ("j_rocket", {"extra": {"dollars": 3}}), ("j_satellite", {"extra": 1})]
    _, parts = M.max_money(state(jokers, deck, planets_used=4))
    for static in M.STATIC_JOKERS:  # pay regardless of play: not part of the ceiling
        assert static not in parts
    assert parts["j_faceless"] == 10  # 6 faces -> 2 qualifying discards (of 3)
    assert parts["j_delayed_grat"] == 6 and parts["j_todo_list"] == 16


def test_debuffed_jokers_and_cards_are_ignored():
    deck = [card("K", seal="Gold", debuff=True)]
    st = state([("j_golden", {"extra": 4})], deck)
    st["rl"]["jokers"][0]["debuff"] = True
    total, parts = M.max_money(st)
    assert parts == {"hands_left": 3}


def test_earned_excludes_blind_interest_and_tags():
    start = {"income_total": 10.0, "eval_seq": 2}
    end = {"rl": {"last_eval": {"seq": 3, "income_before": 17, "saved": False, "rows": [
        {"name": "blind1", "dollars": 3}, {"name": "hands", "dollars": 2}, {"name": "joker1", "dollars": 4},
        {"name": "interest", "dollars": 5}, {"name": "tag1", "dollars": 10}]}}}
    assert M.earned_money(start, end) == 7 + 2 + 4


def test_earned_excludes_static_joker_rows():
    start = {"income_total": 0.0, "eval_seq": 0}
    end = {"rl": {"last_eval": {"seq": 1, "income_before": 0, "saved": False, "rows": [
        {"name": "joker1", "dollars": 4, "key": "j_golden"},
        {"name": "joker2", "dollars": 6, "key": "j_delayed_grat"},
        {"name": "joker3", "dollars": 2, "key": "j_cloud_9"}]}}}
    assert M.earned_money(start, end) == 6


def test_earned_none_when_stale_saved_or_missing():
    start = {"income_total": 0.0, "eval_seq": 3}
    ev = {"seq": 3, "income_before": 5, "rows": [], "saved": False}
    assert M.earned_money(start, {"rl": {"last_eval": ev}}) is None  # not a new evaluation
    ev = dict(ev, seq=4, saved=True)
    assert M.earned_money(start, {"rl": {"last_eval": ev}}) is None  # Mr. Bones
    assert M.earned_money(None, {"rl": {"last_eval": ev}}) is None
    assert M.earned_money(start, {}) is None


def test_discard_exemptions():
    assert not M.discard_penalty_exempt(state())
    assert M.discard_penalty_exempt(state(money_per_discard=1))           # Green Deck
    assert M.discard_penalty_exempt(state([("j_delayed_grat", {"extra": 2})]))


def test_works_without_mod():
    st = {"state": "SELECTING_HAND", "round": {"hands_left": 4, "discards_left": 3},
          "hand": {"cards": [], "limit": 8}, "jokers": {"cards": [{"key": "j_todo_list"}]},
          "blinds": {"small": {"type": "SMALL", "status": "CURRENT", "score": 300}}}
    total, parts = M.max_money(st)
    assert parts["j_todo_list"] == 16 and parts["hands_left"] == 3
    assert M.income_snapshot(st) is None
