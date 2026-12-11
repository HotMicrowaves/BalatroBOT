import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from balatro_rl import BalatroEnv, FakeBalatroClient
from balatro_rl import encoding as E
from balatro_rl import state as S
from balatro_rl.fake import evaluate, _card


def make_env(**kw):
    return BalatroEnv(FakeBalatroClient(seed=1), **kw)


def test_action_space_size():
    assert E.N_COMBOS == 4943
    assert E.N_ACTIONS == 9886
    for a in (0, 4942, 4943, 9885):
        kind, cards = E.decode_action(a)
        assert E.encode_action(kind, cards) == a


def test_gymnasium_check_env():
    check_env(make_env(), skip_render_check=True)


def test_reset_lands_on_hand_decision():
    env = make_env()
    obs, info = env.reset()
    assert info["phase"] == "SELECTING_HAND"
    assert obs.shape == (E.OBS_SIZE,) and obs.dtype == np.float32
    assert info["action_mask"].sum() == 2 * 218  # 8 cards (218 subsets), can play and discard


def test_mask_respects_short_hand_and_no_discards():
    state = {"state": "SELECTING_HAND", "hand": {"cards": [{}] * 3},
             "round": {"hands_left": 1, "discards_left": 0}}
    mask = E.action_mask(state)
    assert not mask[E.N_COMBOS:].any()
    legal = [E.decode_action(a)[1] for a in np.flatnonzero(mask)]
    assert all(max(c) < 3 for c in legal) and len(legal) == 7  # 2^3 - 1 subsets


def test_observation_in_bounds_for_odd_cards():
    stone = {"value": {"suit": None, "rank": None}, "modifier": {"enhancement": "STONE"},
             "state": {"debuff": True, "hidden": True}}
    state = {"state": "SELECTING_HAND", "hand": {"cards": [stone] * 10}, "money": 10**9,
             "ante_num": 99, "round": {"chips": 1e12, "hands_left": 50, "discards_left": 50},
             "blinds": [{"status": "CURRENT", "score": 1e15}]}
    obs = E.encode_observation(state)
    assert obs.min() >= 0.0 and obs.max() <= 1.0


def _one_chip_away(env):
    env.client.chips = env.client._target(env.client.blind_idx) - 1
    env._state = env.client.gamestate()
    return env._progress_now()


def test_small_blind_reward_components():
    env = make_env(blind_bonus=1.0, progress_weight=1.0, money_weight=2.0, discard_penalty=0.2)
    env.reset()
    assert env._blind.blind_type == "SMALL"
    assert env._blind.max_money == 3  # $1 x (4 hands - 1)
    prev = _one_chip_away(env)
    _, reward, terminated, _, info = env.step(E.encode_action(E.PLAY, (0,)))
    lb = info["last_blind"]
    assert not terminated and info["blinds_beaten"] == 1 and lb["outcome"] == "cleared"
    assert lb["money_earned"] == 3 and lb["money_ratio"] == 1.0  # 3 hands left paid $3
    expected = (1 - prev) + 1.0 - 0.2 * 4 + 2.0 * 1.0
    assert reward == pytest.approx(expected)
    assert info["phase"] == "SELECTING_HAND" and info["chips"] == 0 and info["blind_type"] == "BIG"


def test_dying_to_small_blind_is_harsh():
    env = make_env(death_penalty=-10.0)
    env.reset()
    env.client.hands_left = 1
    env.client.discards_left = 0
    _, reward, terminated, _, info = env.step(E.encode_action(E.PLAY, (0,)))
    assert terminated and info["phase"] == "GAME_OVER" and reward < -9
    assert info["last_blind"]["outcome"] == "died"


def test_boss_reward_is_log_score_plus_clear_bonus():
    env = make_env(boss_score_weight=1.0, boss_death_penalty=0.0, discard_penalty=5.0, boss_clear_bonus=2.0)
    env.reset()
    env.client.blind_idx = 2
    env._state, env._blind = env.client.gamestate(), None
    env._ensure_blind()
    assert env._blind.blind_type == "BOSS"
    target = env._blind.target
    _, reward, _, _, _ = env.step(E.encode_action(E.PLAY, (0,)))
    chips = env.client.chips
    assert reward == pytest.approx(math.log1p(chips) / math.log1p(target))
    # beating the boss: clear bonus, no discard penalty, small money reward
    _one_chip_away(env)
    _, reward, _, _, info = env.step(E.encode_action(E.PLAY, (0,)))
    assert info["last_blind"]["type"] == "BOSS"
    assert 2.0 < reward < 3.0


def test_mail_in_rebate_money_counts():
    env = make_env(start_jokers=["j_mail"], money_weight=1.0)
    env.reset()
    rank = env.client.mail_rank
    assert env._blind.breakdown["j_mail"] == 5 * 4  # 4 cards of the rank in the deck
    # put two mail-rank cards in hand and discard them
    from balatro_rl.fake import _card
    env.client.hand[0] = _card(rank, "H", 900)
    env.client.hand[1] = _card(rank, "S", 901)
    env._state = env.client.gamestate()
    order = E.hand_order(env._state)
    pos = tuple(sorted(order.index(i) for i in (0, 1)))
    env.step(E.encode_action(E.DISCARD, pos))
    assert env.client.money == 4 + 10
    _one_chip_away(env)
    _, _, _, _, info = env.step(E.encode_action(E.PLAY, (0,)))
    lb = info["last_blind"]
    hands_left = 3
    assert lb["money_earned"] == 10 + hands_left
    assert lb["money_ratio"] == pytest.approx((10 + hands_left) / lb["money_max"])


def test_repeated_refusals_truncate():
    env = make_env(max_refusals=3)
    env.reset()
    env.client.discards_left = 0  # discards now masked
    discard = E.encode_action(E.DISCARD, (0,))
    results = [env.step(discard) for _ in range(3)]
    assert all(r[4]["refused"] for r in results)
    assert not results[1][3] and results[2][3]  # truncated on the 3rd


def test_random_episodes_finish():
    env = make_env(max_steps=500)
    rng = np.random.default_rng(0)
    for _ in range(5):
        _, info = env.reset()
        done = False
        while not done:
            a = int(rng.choice(np.flatnonzero(info["action_mask"])))
            _, _, term, trunc, info = env.step(a)
            done = term or trunc


def test_fake_hand_evaluator():
    c = lambda r, s: _card(r, s, 0)
    assert evaluate([c("A", "H"), c("A", "S")])[0] == "Pair"
    assert evaluate([c(r, "H") for r in "23457"])[0] == "Flush"
    assert evaluate([c("T", "H"), c("J", "S"), c("Q", "D"), c("K", "C"), c("A", "H")])[0] == "Straight"
    assert evaluate([c("K", "H"), c("K", "S"), c("K", "D"), c("2", "C"), c("2", "H")])[0] == "Full House"


def test_live_dump_encodes():
    """Encode the real state dumped by scripts/inspect_state.py, if present."""
    import json, pathlib
    p = pathlib.Path(__file__).parent.parent / "dumps" / "gamestate_SELECTING_HAND.json"
    if not p.exists():
        pytest.skip("no live dump")
    s = json.loads(p.read_text())
    obs = E.encode_observation(s)
    assert obs.min() >= 0 and obs.max() <= 1
    n = min(len(S.hand_cards(s)), E.MAX_HAND)
    assert E.action_mask(s).sum() == 2 * sum(math.comb(n, k) for k in range(1, 6))
    assert S.blind_target(s) > 0 and len(S.hand_cards(s)) > 0


def test_canonical_order_maps_to_real_indices():
    env = make_env()
    env.reset()
    hand = env.client.hand
    order = E.hand_order(env._state)
    ranks = [E.RANKS.index(hand[j]["value"]["rank"]) for j in order]
    assert ranks == sorted(ranks, reverse=True)
    top = hand[order[0]]
    env.client.discards_left = 4
    env.step(E.encode_action(E.DISCARD, (0,)))  # discard the agent's position 0 = highest card
    assert top not in env.client.hand


def test_blind_result_only_on_the_step_the_blind_ends():
    env = make_env()
    _, info = env.reset()
    assert info["blind_result"] is None
    _one_chip_away(env)
    _, _, _, _, info = env.step(E.encode_action(E.PLAY, (0,)))
    assert info["blind_result"]["outcome"] == "cleared"
    _, _, _, _, info = env.step(E.encode_action(E.DISCARD, (0,)))
    assert info["blind_result"] is None and info["last_blind"]["outcome"] == "cleared"


def test_fifteen_card_hand_fully_selectable():
    spec = [(r, "H") for r in "23456789TJQKA"] + [("A", "S"), ("2", "S"), ("3", "C")]
    cards = [_card(r, su, i) for i, (r, su) in enumerate(spec)]
    state = {"state": "SELECTING_HAND", "hand": {"cards": cards},
             "round": {"hands_left": 1, "discards_left": 1}}
    order = E.hand_order(state)
    assert len(order) == 15 and 14 not in order  # the weakest card (2S) is dropped
    assert E.action_mask(state).sum() == E.N_ACTIONS


def test_undrawn_deck_counts():
    spec = [("A", "S"), ("A", "H"), ("2", "S")]
    state = {"state": "SELECTING_HAND", "hand": {"cards": []},
             "cards": {"cards": [_card(r, su, i) for i, (r, su) in enumerate(spec)]}}
    obs = E.encode_observation(state)
    d = E.OBS_SIZE - E.TODO_FEATURES - E.DECK_FEATURES
    assert obs[d + E.RANKS.index("A")] == 0.5 and obs[d + E.RANKS.index("2")] == 0.25
    assert math.isclose(obs[d + len(E.RANKS) + E.SUITS.index("S")], 2 / 13, rel_tol=1e-6)
