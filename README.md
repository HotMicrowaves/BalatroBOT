# balatro-rl

A Gymnasium environment for training RL agents on Balatro. It talks to the
[BalatroBot](https://github.com/coder/balatrobot) mod over its JSON-RPC API.

**Scope (v0):** the agent decides which cards to **play or discard**. Everything else
is automatic: it always selects the blind, cashes out, skips the shop and skips
booster packs. Shop and joker decisions come later.

## Layout

| File | Purpose |
|---|---|
| `src/balatro_rl/client.py` | JSON-RPC client; errors raised as typed exceptions (`NotAllowed`, `InvalidState`, ...) |
| `src/balatro_rl/state.py` | Accessors for the game-state dict; adjust these if the live schema differs |
| `src/balatro_rl/encoding.py` | Observation vector (849 floats) and action mapping (9886 actions) |
| `src/balatro_rl/env.py` | `BalatroEnv` (gymnasium) |
| `src/balatro_rl/money.py` | Money ceiling per blind (joker estimators) and money actually earned |
| `src/balatro_rl/jokers.py` | The 150 joker keys (observation order) |
| `mod/rl_state/` | Companion Balatro mod: adds an `rl` block to every game state |
| `scripts/install_mod.py` | Copies the companion mod into `%AppData%\Balatro\Mods` |
| `scripts/check_rl_state.py` | Checks the companion mod against the live game |
| `src/balatro_rl/fake.py` | Offline stand-in for the game (simplified rules), used by tests and `--fake` |
| `src/balatro_rl/sim.py` | BalatroBot-shaped client over the balatro-rs engine, used by `--sim` |
| `sim/` | Rust bridge (PyO3) exposing `third_party/balatro-rs` to Python as `balatro_sim` |
| `scripts/inspect_state.py` | Dumps the live game state and the API schema to `dumps/` |
| `scripts/random_agent.py` | Masked random agent: live, `--fake` or `--sim` |
| `scripts/train.py` | MaskablePPO training with checkpoints and TensorBoard logs in `runs/` |
| `scripts/evaluate.py` | Score a saved model, or the `random` baseline, over N episodes |

## Spaces

- **Action** `Discrete(9886)`: there are 4943 subsets of 1–5 cards from hand positions 0–14. The agent always sees the hand **sorted by rank (high first), then suit**; the env translates its chosen positions back to the game's real card indices. Actions `0–4942` play the subset; `4943–9885` discard it. Use `info["action_mask"]` or `env.action_masks()`, which works with sb3-contrib `MaskablePPO`.
- **Observation** `Box(0, 1, (540,))`:
  - each of 15 hand slots has 40 features: rank, suit, enhancement, edition and seal one-hots, plus present, debuff, face-down and no-rank (Stone) flags;
  - round scalars: hands left, discards left, progress toward the blind, blind target, ante, money, deck size, "hand larger than 15";
  - counts of each rank (13) and suit (4) in hand;
  - blind type (small, big, boss) and the jokers held (150 keys);
  - this round's joker targets: Mail-In Rebate rank, The Idol rank and suit, Ancient Joker suit, Castle suit;
  - money flags: this blind's money ceiling, "no discards used yet" (Delayed Gratification), "discards pay", probability multiplier;
  - counts of each rank (13) and suit (4) still in the undrawn deck;
  - To Do List's target poker hand (12).

## Reward

| | Small / Big blind | Boss blind |
|---|---|---|
| Scoring | progress toward the target, **capped at the target** | `log1p(chips) / log1p(target)`, uncapped (stands in for the PVP blind) |
| Clearing it | +1 (`blind_bonus`) | +1 (`boss_clear_bonus`, `--boss-clear-bonus`) |
| Dying to it | **−10** (`death_penalty`), or 0 if the blind was **unbeatable** | 0 (`boss_death_penalty`), the run just ends |
| Money | `money_weight` (2) × earned ÷ ceiling, from 0 to 1. In-blind income (econ jokers) is paid on the step it arrives, the rest at cash-out; same total (`--no-money-shaping` pays it all at cash-out) | `boss_money_weight` (0.1) × the same ratio, paid the same way |
| Unused discards | −0.2 each (`discard_penalty`), unless discards pay (Green Deck) or you hold Delayed Gratification | none |
| Under expected value | −`under_ev_weight` (3) × (thr − money ratio) / thr when the ratio is below thr: the random-play median for the economy joker held (`env.ECON_EV_THRESHOLDS`, 0.09–0.20), else `under_ev_threshold` (0.15). Only when the ceiling holds at least $3 beyond leftover hands | none |

Other terms:
- **Winning the run** adds 10.
- **A refused action** costs −0.1.
- **Unbeatable blinds** (sim only): when the bot dies, the engine checks the blind as it was when selected (`Game::estimate_blind_ceiling`): the best single hand over the dealt hand plus 8 random deals from the whole deck (every 1–5 card play, scored on a copy of the game), times the hands per round. If even that optimistic ceiling is below the target, the blind couldn't be beaten with those jokers and deck, so there is no death penalty: it's the shop bot's fault. Logged as outcome `died_unbeatable`. It runs only on deaths (~11 ms each).
- **Banned jokers:** Matador and Mr. Bones (`jokers.BANNED_JOKERS`) are never given and `add` refuses them.

**Money ceiling** (`money.max_money`): computed when each blind starts, from the jokers held and the whole deck. Chance-based payouts use expected values, so a Lucky card is worth 20 × 1/15, not $20. The parts:
- **Leftover hands:** $1 × (hands − 1).
- **Scored cards:** the best 5 × hands cards. These cover gold seals, Golden Ticket, Rough Gem, Lucky cards and Business Card, with retriggers from red seals, Hack, Sock and Buskin, Hanging Chad, Dusk and Seltzer.
- **Held cards:** Reserved Parking and gold cards held at round end, with Mime.
- **Discards:** Mail-In Rebate (copies of the rank in the deck, capped at 5 × discards), Faceless Joker, Trading Card, Delayed Gratification.
- **Play-dependent jokers:** To Do List (playing its hand type).

**Static economy jokers are left out:** Golden Joker, Rocket, Satellite and Cloud 9 (`money.STATIC_JOKERS`) pay no matter how you play. They count neither toward the ceiling nor toward the money earned, so the reward only covers money the bot's choices change.

Some terms conflict (e.g. Mail-In uses discards that Delayed Gratification wants kept), so the total is a ceiling, not a plan. To add a joker, extend `money.py`.

**Money earned** (`money.earned_money`): all income during the blind plus the round-end payouts. It leaves out the blind's own payout, interest, tags and static jokers. It needs the companion mod; without it the money term is 0.

**Econ scenario** (`--scenario econ`, sim only): each episode is one blind, a random small/big/boss blind of ante 1 to `--scenario-max-ante` (3). The bot gets one economy joker (Faceless, Mail-In Rebate, Business Card, To Do List or Reserved Parking) plus 2–4 other random jokers (implemented, not idle, not banned, not economy, not Madness, which can destroy the econ joker). The episode ends at cash-out or death, and the next one starts with new jokers in a new random blind.

**Jokers:** the shop is skipped, so the agent only has jokers you give it at the start of each run:
- `--start-jokers j_mail j_business` gives fixed jokers.
- `--n-random-jokers 2` gives random ones, drawn from the money jokers or from `--joker-pool`.

## Setup

1. Install Python dependencies:
   ```powershell
   uv sync
   uv run pytest
   ```
2. Install the BalatroBot mod and its prerequisites (Lovely Injector `version.dll` in the Balatro folder, plus the mod in `%AppData%\Balatro\Mods`). Follow the official guide: https://coder.github.io/balatrobot
3. Start the game with the API bridge:
   ```powershell
   uvx balatrobot serve --fast
   ```
4. Install the companion mod, then restart the server:
   ```powershell
   uv run python scripts/install_mod.py
   ```
   Check it's working. This starts a run, gives you Mail-In Rebate, discards that rank, finishes the blind and prints the money the reward would count:
   ```powershell
   uv run python scripts/check_rl_state.py --joker j_mail --discard-target --clear-blind
   ```
   The mod also fixes the `start` crash with Steamodded's New Run screen, so the `start.lua` patch is no longer needed after a BalatroBot update.
5. **Check the live schema.** Some parts of the state (blinds, hand, deck) are not fully documented, so dump them and compare against `state.py`:
   ```powershell
   uv run python scripts/inspect_state.py --start
   ```
6. Run a random agent against the real game:
   ```powershell
   uv run python scripts/random_agent.py --episodes 3 --verbose
   ```

To check everything without the game, run `uv run python scripts/random_agent.py --fake`.

## Fast simulator (balatro-rs)

`--sim` runs the [balatro-rs](https://github.com/evanofslack/balatro-rs) Rust engine (cloned into `third_party/balatro-rs`) behind the same env. It is about 400 times faster than the live game: ~825 env steps/s with 4 envs, against ~2/s live. It needs Rust (`cargo`); build the bridge once, and again after updating balatro-rs:

```powershell
uv run maturin develop --release -m sim/Cargo.toml
```

`uv sync` removes the bridge, so run the build again after it. `tests/test_sim.py` is skipped while the bridge isn't built.

What it covers, compared with the real game:

- **House rules** (this project's ruleset, not vanilla): Hanging Chad retriggers the 1st and 2nd scoring cards once each; Turtle Bean gives +4 hand size, −1 after each round; Seltzer lasts 8 hands; Matador and Mr. Bones are banned.
- **Same:** poker-hand scoring and levels, enhancements, editions and seals, boss blinds and their debuffs, blind targets (300/450/600 at ante 1), $4 start, $1 per unused hand, interest, and 140 of the 150 jokers, including every money joker the reward uses (Mail-In, Business Card, Reserved Parking, Faceless, Golden Ticket, Rough Gem, Trading Card, To Do List, Delayed Gratification) and the retrigger jokers (Mime, Hack, Sock and Buskin, Hanging Chad, Dusk, Seltzer).
- **Missing:** 10 of the 150 jokers: Blueprint and Brainstorm (copying scaling jokers' shared counters isn't certain), Credit Card (engine money can't go negative), Diet Cola (tags do nothing in the engine), Mr. Bones (banned), Matador (banned), Astronomer and Chaos the Clown (shop prices / free rerolls touch the move generator), Perkeo (consumables have no Negative edition) and Invisible Joker (copy-on-sell). Also missing: other decks and stakes (always Red Deck rules: 4 hands, 4 discards) and skip tags. `add` refuses unimplemented jokers, and `--sim` drops them from the random joker pool, so none sit in the observation doing nothing.
- **Local engine changes, second batch (17 jokers, uncommitted):** Juggler, Drunkard, Troubadour, Merry Andy, Burglar (derived hand/discard/hand-size limits), Turtle Bean, Marble Joker, Certificate, Riff-raff, DNA, Space Joker, Sixth Sense, Burnt Joker, Hiker (cards keep a permanent `bonus_chips`), Loyalty Card, Glass Joker, Canio (grow when glass / face cards are destroyed) and To the Moon. Third batch (shop/consumable only, idle here): Fortune Teller, Red Card, Flash Card, Campfire, Cartomancer, Vagabond, Superposition, Séance, 8 Ball, Hallucination. Matador is no longer marked implemented. Faceless Joker now uses the real rule (3+ face cards in one discard). Tests are in `added_joker_tests`.
- **Hand slots:** the observation and actions cover 15 hand cards (sorted high first), and the sim caps hand size at 15 (house rule). Only Certificate or DNA adding a card to a full 15-card hand can push past it; the lowest extra card then stays held but can't be selected.
- **Local engine changes:** 39 of those jokers were added in this project's copy of balatro-rs (`third_party/balatro-rs`, branch `local/easy-jokers`, commit `ca3a92a`, not pushed), with a test each in `core/src/joker.rs` (`added_joker_tests`). Joker effects that depend on individual cards (Ancient Joker, The Idol, Triboulet) apply once per card and aren't retriggered, as in the rest of the engine. Hologram only counts cards bought or taken from packs, and Gift Card raises only joker sell values. Mult is a whole number in the engine, so ×Mult jokers round down and are weaker than live at low mult (×1.5 on 1 Mult stays 1).
- **Idle jokers:** Showman, Throwback, Constellation, Hologram, Satellite, Egg, Gift Card, Luchador, To the Moon, Sixth Sense and the third batch above work in the engine but need the shop, planets, skips, selling or consumables, or only pay interest, which this env never uses or rewards. `--sim` leaves them out of the random joker pool (`IDLE_WITHOUT_SHOP` in `sim.py`).
- **Boss blinds:** plain by default: 2× the base score, $5 payout and no effects, standing in for the PVP blind. Pass `--boss-effects` to `train.py` or `evaluate.py` to play the real bosses. The live game still plays real bosses.
- **Different:** Business Card, Reserved Parking, Rough Gem, Golden Ticket, Trading Card and Mail-In pay the real amounts.
- **Money accounting:** the engine pays one round-end lump sum; the adapter splits it into `blind1`, `hands` and `interest` rows. In-blind income is measured from money changes after each action.

The sim is the main place to train. Use the live game to check a trained model (`evaluate.py` without `--sim`) and for fine-tuning with `--resume`.

## Training

```powershell
uv run python scripts/train.py --sim --n-envs 8 --timesteps 2000000 --run-name sim_v1 --n-random-jokers 2
uv run python scripts/evaluate.py runs/sim_v1/final_model.zip --sim --episodes 500
uv run python scripts/evaluate.py random --sim --episodes 500
```

The fake game is still there for checking the pipeline:

```powershell
uv run python scripts/train.py --fake --timesteps 300000 --run-name fake_test
uv run python scripts/evaluate.py runs/fake_test/final_model.zip --fake --episodes 300
uv run python scripts/evaluate.py random --fake --episodes 300
```

For the live game, start `uvx balatrobot serve --headless --fast` first, then:

```powershell
uv run python scripts/train.py --timesteps 200000 --run-name live_v1 --n-random-jokers 2
uv run tensorboard --logdir runs
```

- **Checkpoints:** saved to `runs/<name>/checkpoints/`. Ctrl+C saves `final_model.zip` before exiting. Continue a run with `--resume <checkpoint.zip>`.
- **Parallel games:** if you can run several game instances (`uvx balatrobot serve --port 12347`, ...), pass `--ports 12346 12347 ...` to use one env per instance. This is untested.
- **What to watch:** all `balatro/` stats are written once per rollout. `blinds_beaten_mean` / `_max` and `ante_mean` cover the last 100 finished runs. `small/`, `big/` and `boss/` each show `cleared`, `died`, `clear_rate` and `money_ratio` for the blinds that ended in that rollout, and are skipped when none did.
- **Fake vs real:** the fake game has simplified rules (plain poker scoring; of the jokers, only Mail-In Rebate pays), so use it to debug the pipeline, not to judge the real agent. A model trained on the fake can serve as a warm start for live training (`--resume`), as long as both used the same observation size.

## Next steps

- Add poker-hand levels (`state["hands"]`) and jokers to the observation.
- Give the agent shop actions (`buy`, `sell`, `reroll`) as a second action head or phase.
- Check sim against live: run the same trained model with `evaluate.py --sim` and live, and compare clear rates and money ratios.
