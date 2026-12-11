"""SimBalatroClient (balatro-rs engine) behind BalatroEnv. Skipped if the bridge isn't built."""

import numpy as np
import pytest

pytest.importorskip("balatro_sim")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from balatro_rl import BalatroEnv  # noqa: E402
from balatro_rl import encoding as E  # noqa: E402
from balatro_rl import state as S  # noqa: E402
from balatro_rl.client import NotAllowed  # noqa: E402
from balatro_rl.sim import SimBalatroClient  # noqa: E402


def test_check_env():
    check_env(BalatroEnv(SimBalatroClient(seed=0)), skip_render_check=True)


def test_start_shape_matches_balatrobot():
    c = SimBalatroClient(seed=0)
    c.menu()
    s = c.start()
    assert s["state"] == "BLIND_SELECT" and s["money"] == 4 and s["ante_num"] == 1
    assert s["blinds"]["small"]["status"] == "SELECT" and s["blinds"]["small"]["score"] == 300
    s = c.select()
    assert s["state"] == "SELECTING_HAND" and len(S.hand_cards(s)) == 8
    assert s["round"] == {"hands_left": 4, "hands_played": 0, "discards_left": 4, "discards_used": 0,
                          "reroll_cost": s["round"]["reroll_cost"], "chips": 0}
    assert S.current_blind(s)["type"] == "SMALL" and S.blind_target(s) == 300
    assert len(s["rl"]["deck"]) == 52 and s["rl"]["version"] == 2


def test_add_refuses_unimplemented_and_sets_mail_target():
    c = SimBalatroClient(seed=0)
    c.menu(); c.start(); c.select()
    with pytest.raises(NotAllowed):
        c.add("j_blueprint")
    s = c.add("j_mail")
    assert [j["key"] for j in s["jokers"]["cards"]] == ["j_mail"]
    assert s["rl"]["targets"]["mail_rank"] in E.RANKS


def test_mail_in_pays_on_discard():
    c = SimBalatroClient(seed=3)
    for _ in range(50):
        c.menu(); c.start(); c.select()
        s = c.add("j_mail")
        rank = s["rl"]["targets"]["mail_rank"]
        idx = [i for i, card in enumerate(S.hand_cards(s)) if S.card_rank(card) == rank][:5]
        if idx:
            before_money, before_income = s["money"], s["rl"]["income_total"]
            s = c.discard(idx)
            assert s["money"] - before_money == 5 * len(idx)
            assert s["rl"]["income_total"] - before_income == 5 * len(idx)
            return
    pytest.fail("never dealt the Mail-In rank in 50 tries")


def test_round_end_keeps_final_values_like_balatrobot():
    """The engine resets chips/hands at once; the adapter must still report them at ROUND_EVAL."""
    rng = np.random.default_rng(0)
    c = SimBalatroClient(seed=5)
    for _ in range(300):
        c.menu(); c.start(); s = c.select()
        while s["state"] == "SELECTING_HAND":
            hand = S.hand_cards(s)
            pick = sorted(rng.choice(len(hand), size=min(5, len(hand)), replace=False).tolist())
            prev = s
            s = c.play(pick)
        if s["state"] == "ROUND_EVAL":
            assert S.chips_scored(s) >= S.blind_target(s) > 0
            hands_left = prev["round"]["hands_left"] - 1
            assert s["round"]["hands_left"] == hands_left
            assert s["round"]["discards_left"] == prev["round"]["discards_left"]
            ev = s["rl"]["last_eval"]
            rows = {r["name"]: r["dollars"] for r in ev["rows"]}
            assert rows["blind1"] == 3 and rows["hands"] == hands_left and not ev["saved"]
            s2 = c.cash_out()
            assert s2["state"] == "SHOP"
            assert s2["money"] - s["money"] == sum(rows.values())
            return
    pytest.fail("random play never cleared a blind")


def test_env_random_episodes_and_money():
    env = BalatroEnv(SimBalatroClient(seed=1), start_jokers=["j_mail", "j_business"])
    rng = np.random.default_rng(0)
    cleared = 0
    for _ in range(300):
        _, info = env.reset()
        assert info["money_max"] > 3  # jokers add to the ceiling
        done = False
        while not done:
            a = int(rng.choice(np.flatnonzero(info["action_mask"])))
            obs, _, term, trunc, info = env.step(a)
            assert obs.shape == (E.OBS_SIZE,) and 0 <= obs.min() and obs.max() <= 1
            done = term or trunc
            br = info["blind_result"]
            if br and br["outcome"] == "cleared":
                cleared += 1
                assert br["money_earned"] is not None and 0 <= br["money_ratio"] <= 1
    assert cleared > 0


def _force_clear(c: SimBalatroClient) -> dict:
    """Clear the current blind: chips to target-1, then play one card."""
    s = c.gamestate()
    c.sim.debug_set_score(int(S.blind_target(s)) - 1)
    return c.play([0])


def test_forced_boss_clear_reports_the_boss_not_the_next_ante():
    c = SimBalatroClient(seed=7)
    c.menu(); c.start()
    for kind, dollars, target in [("SMALL", 3, 300), ("BIG", 4, 450), ("BOSS", 5, None)]:
        s = c.select()
        assert S.current_blind(s)["type"] == kind and s["ante_num"] == 1
        target = target or S.blind_target(s)
        s = _force_clear(c)
        assert s["state"] == "ROUND_EVAL" and s["ante_num"] == 1
        assert S.current_blind(s)["type"] == kind and S.blind_target(s) == target
        assert S.chips_scored(s) >= target
        rows = {r["name"]: r["dollars"] for r in s["rl"]["last_eval"]["rows"]}
        assert rows["blind1"] == dollars
        assert s["rl"]["blind"]["boss"] == (kind == "BOSS")
        s = c.cash_out()
        s = c.next_round()
    assert s["state"] == "BLIND_SELECT" and s["ante_num"] == 2
    assert s["blinds"]["small"]["status"] == "SELECT" and s["blinds"]["small"]["score"] == 800


def test_env_forced_run_to_win():
    """Every blind cleared through BalatroEnv: boss results are labelled BOSS, ante 8 boss wins."""
    client = SimBalatroClient(seed=11)
    env = BalatroEnv(client)
    _, info = env.reset()
    types, sizes = [], []
    for _ in range(24):
        client.sim.debug_set_score(int(info["target"]) - 1)
        a = int(np.flatnonzero(info["action_mask"][: E.N_ACTIONS // 2])[0])  # a play action
        _, r, term, trunc, info = env.step(a)
        br = info["blind_result"]
        assert br and br["outcome"] == "cleared"
        types.append(br["type"])
        sizes.append(len(client.sim.state_json()))
        if term:
            break
    assert term and not trunc and info["blinds_beaten"] == 24
    assert types == ["SMALL", "BIG", "BOSS"] * 8
    assert r >= env.win_bonus
    assert sizes[-1] < sizes[0] * 1.5  # state JSON doesn't grow with run length


def _reach_boss(c: SimBalatroClient, ante_target: int = 1) -> dict:
    c.menu(); c.start()
    while True:
        s = c.select()
        if S.current_blind(s)["type"] == "BOSS" and s["ante_num"] == ante_target:
            return s
        _force_clear(c); c.cash_out(); c.next_round()


def test_plain_boss_by_default():
    for seed in range(20):
        s = _reach_boss(SimBalatroClient(seed=seed), ante_target=2)
        assert S.blind_target(s) == 1600  # always 2x base, never The Wall / The Needle
        assert s["blinds"]["boss"]["name"] == "Boss Blind"
        assert not any(S.card_flag(card, "debuff") for card in S.hand_cards(s))
        assert s["round"]["discards_left"] == 4 and len(S.hand_cards(s)) == 8


def test_boss_effects_option_keeps_real_bosses():
    names = {_reach_boss(SimBalatroClient(seed=seed, boss_effects=True))["blinds"]["boss"]["name"]
             for seed in range(10)}
    assert "Boss Blind" not in names and len(names) > 1


def test_round_end_joker_rows_static_excluded_delayed_grat_counted():
    client = SimBalatroClient(seed=4)
    env = BalatroEnv(client, start_jokers=["j_golden", "j_delayed_grat"])
    _, info = env.reset()
    client.sim.debug_set_score(int(info["target"]) - 1)
    a = int(np.flatnonzero(info["action_mask"][: E.N_ACTIONS // 2])[0])
    _, _, _, _, info = env.step(a)
    br = info["blind_result"]
    assert br["outcome"] == "cleared"
    # 3 unused hands ($3) + Delayed Gratification 4 discards x $2; Golden Joker's $4 is static
    assert br["money_earned"] == 3 + 8
    assert "j_delayed_grat" in br["money_breakdown"]


def test_new_engine_jokers_are_offered():
    keys = SimBalatroClient.implemented_keys()
    assert len(keys) == 140
    assert {"j_todo_list", "j_delayed_grat", "j_selzer", "j_idol", "j_ancient",
            "j_turtle_bean", "j_juggler", "j_burglar", "j_dna", "j_hiker"} <= keys
    assert "j_matador" not in keys and "j_mr_bones" not in keys


def test_oops_doubles_reported_probability():
    c = SimBalatroClient(seed=0)
    c.menu(); c.start(); c.select()
    assert c.gamestate()["rl"]["probabilities_normal"] == 1
    assert c.add("j_oops")["rl"]["probabilities_normal"] == 2


def test_banned_jokers_refused():
    c = SimBalatroClient(seed=0)
    c.menu(); c.start(); c.select()
    for key in ("j_matador", "j_mr_bones"):
        with pytest.raises(NotAllowed):
            c.add(key)


def test_turtle_bean_and_seltzer_house_rules():
    c = SimBalatroClient(seed=0)
    c.menu(); c.start()
    s = c.setup_blind(1, "SMALL", ["j_turtle_bean", "j_selzer"])
    s = c.select()
    assert s["hand"]["limit"] == 12 and len(S.hand_cards(s)) == 12
    sel = next(j for j in s["rl"]["jokers"] if j["key"] == "j_selzer")
    assert sel["ability"]["extra"] == 8


def _scenario_env(seed=0, **kw):
    from balatro_rl.jokers import BANNED_JOKERS, JOKER_KEYS
    from balatro_rl.sim import IDLE_WITHOUT_SHOP
    pool = [k for k in JOKER_KEYS if k in SimBalatroClient.implemented_keys()
            and k not in IDLE_WITHOUT_SHOP and k not in BANNED_JOKERS]
    return BalatroEnv(SimBalatroClient(seed=seed), joker_pool=pool, scenario="econ", **kw)


def test_econ_scenario_one_blind_per_episode():
    from balatro_rl.env import ECON_JOKERS
    env = _scenario_env()
    seen_antes, seen_types = set(), set()
    for ep in range(30):
        obs, info = env.reset(seed=ep)
        s = env._state
        keys = [j["key"] for j in s["jokers"]["cards"]]
        assert sum(k in ECON_JOKERS for k in keys) == 1
        assert 3 <= len(keys) <= 5
        assert not set(keys) & {"j_matador", "j_mr_bones"}
        seen_antes.add(s["ante_num"]); seen_types.add(env._blind.blind_type)
        assert 1 <= s["ante_num"] <= 3
        done, blinds = False, 0
        while not done:
            mask = info["action_mask"]
            a = int(np.flatnonzero(mask)[0])
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            blinds += bool(info["blind_result"])
        assert blinds == 1  # the episode is exactly one blind
    assert seen_antes == {1, 2, 3} and seen_types == {"SMALL", "BIG", "BOSS"}


def test_unbeatable_death_not_penalized():
    env = _scenario_env(seed=1, death_penalty=-10.0)
    env.reset(seed=1)
    env.client.blind_ceiling = lambda deals=8: 0  # pretend no play could reach the target
    env.client.sim.debug_set_score(0)
    info = env._info()
    rewards = []
    done = False
    while not done:
        a = int(np.flatnonzero(info["action_mask"][: E.N_ACTIONS // 2])[-1])  # weakest plays
        _, r, term, trunc, info = env.step(a)
        rewards.append(r)
        done = term or trunc
    br = info["last_blind"]
    if br["outcome"] != "cleared":
        assert br["outcome"] == "died_unbeatable" and min(rewards) > -10


def test_plus_mult_jokers_ordered_before_x_mult():
    c = SimBalatroClient(seed=1, warn_unsupported=False)
    c.start()
    st = c.setup_blind(1, "SMALL", ["j_duo", "j_joker", "j_banner", "j_family", "j_jolly"])
    assert [j["key"] for j in st["jokers"]["cards"]] == ["j_joker", "j_banner", "j_jolly", "j_duo", "j_family"]


def _episode_rewards(env, seed, rng_seed):
    rng = np.random.default_rng(rng_seed)
    obs, info = env.reset(seed=seed)
    rewards, done = [], False
    while not done:
        a = int(rng.choice(np.flatnonzero(info["action_mask"])))
        obs, r, term, trunc, info = env.step(a)
        rewards.append(r)
        done = term or trunc
    return rewards, env.last_blind


def test_money_shaping_moves_credit_earlier_not_total():
    shaped, flat = _scenario_env(seed=5), _scenario_env(seed=5, money_shaping=False)
    early = 0
    for ep in range(40):
        rs, blind = _episode_rewards(shaped, 100 + ep, ep)
        rf, _ = _episode_rewards(flat, 100 + ep, ep)
        assert len(rs) == len(rf)
        if blind["outcome"] == "cleared":
            assert sum(rs) == pytest.approx(sum(rf), abs=1e-6)
            early += any(abs(a - b) > 1e-9 for a, b in zip(rs[:-1], rf[:-1]))
    assert early > 0  # some econ money was paid before the blind ended


def test_boss_clear_bonus():
    env = _scenario_env(seed=7, boss_clear_bonus=5.0)
    base = _scenario_env(seed=7, boss_clear_bonus=0.0)
    for ep in range(200):
        rs, blind = _episode_rewards(env, 300 + ep, ep)
        if blind["type"] == "BOSS" and blind["outcome"] == "cleared":
            rb, _ = _episode_rewards(base, 300 + ep, ep)
            assert sum(rs) - sum(rb) == pytest.approx(5.0)
            return
    pytest.skip("no boss cleared by random play")


def test_todo_target_observed():
    c = SimBalatroClient(seed=1, warn_unsupported=False)
    c.start()
    st = c.setup_blind(1, "SMALL", ["j_todo_list"])
    want = next(j for j in st["rl"]["jokers"] if j["key"] == "j_todo_list")["ability"]["extra"]["poker_hand"]
    todo = E.encode_observation(st)[-E.TODO_FEATURES:]
    assert todo.sum() == 1 and E.POKER_HANDS[int(todo.argmax())] == want
