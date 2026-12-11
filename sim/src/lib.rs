//! Thin PyO3 bridge over the balatro-rs engine.
//!
//! Python gets the whole game state and the legal actions as JSON (the engine's own
//! serde format) and applies actions by index into that list. All game logic stays in
//! balatro-rs; the BalatroBot-shaped translation lives in python (balatro_rl/sim.py).

use balatro_rs::action::Action;
use balatro_rs::ante::Ante;
use balatro_rs::stage::{Blind, Stage};
use balatro_rs::config::Config;
use balatro_rs::game::Game;
use balatro_rs::joker::{JokerEffects, Jokers};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use strum::IntoEnumIterator;

#[pyclass]
struct Sim {
    game: Game,
    actions: Vec<Action>,
    next_joker_id: usize,
    boss_effects: bool,
    /// The game right after the current blind was selected (for the beatability check).
    blind_start: Option<Game>,
}

impl Sim {
    fn refresh(&mut self) {
        if !self.boss_effects {
            // no boss drawn = plain boss blind: 2x base score, $5, no effects
            self.game.current_boss = None;
        }
        self.actions = self.game.gen_actions().collect();
    }
}

#[pymethods]
impl Sim {
    /// seed: numeric seed (None = random). money_start: real Balatro starts with $4.
    /// boss_effects=False turns every boss into a plain 2x blind with no effects.
    #[new]
    #[pyo3(signature = (seed=None, money_start=4, boss_effects=true))]
    fn new(seed: Option<u64>, money_start: usize, boss_effects: bool) -> Self {
        let mut config = Config::default();
        if seed.is_some() {
            config.seed = seed;
        }
        config.money_start = money_start;
        config.available_max = 15; // house rule: hand size never exceeds the agent's 15 slots
        config.order_jokers = true; // house rule: +Mult jokers sit left of xMult jokers
        let mut game = Game::new(config);
        game.start();
        let mut s = Sim {
            game,
            actions: Vec::new(),
            next_joker_id: 1_000_000,
            boss_effects,
            blind_start: None,
        };
        s.refresh();
        s
    }

    /// Full engine state as JSON.
    fn state_json(&self) -> PyResult<String> {
        self.game.to_json().map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Legal actions right now, as a JSON list (index = argument to `act`).
    fn actions_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.actions).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn n_actions(&self) -> usize {
        self.actions.len()
    }

    /// Apply legal action `index` (from the last `actions_json`).
    fn act(&mut self, index: usize) -> PyResult<()> {
        let action = self
            .actions
            .get(index)
            .cloned()
            .ok_or_else(|| PyIndexError::new_err(format!("no action {index}")))?;
        let res = self.game.handle_action(action);
        // the engine logs every action; drop it so state_json stays small on long runs
        self.game.action_history.clear();
        self.refresh();
        res.map_err(|e| PyValueError::new_err(format!("{e:?}")))
    }

    /// Derived values the JSON state doesn't contain.
    fn info_json(&self) -> PyResult<String> {
        let g = &self.game;
        let base = g.ante_current.base();
        let v = serde_json::json!({
            "hand_size": g.hand_size(),
            "joker_slots": g.joker_slots(),
            "plays_per_round": g.plays_per_round(),
            "discards_per_round": g.discards_per_round(),
            "required_score": g.required_score(),
            "blind_scores": [base, (base as f32 * 1.5) as usize, g.boss_required_score()],
            "interest_max": g.interest_max(),
            "interest_rate": g.config.interest_rate,
            "money_per_hand": g.config.money_per_hand,
        });
        Ok(v.to_string())
    }

    /// Ids of hand cards the current boss blind debuffs.
    fn debuffed_ids(&self) -> Vec<usize> {
        self.game
            .available
            .cards()
            .iter()
            .filter(|c| self.game.is_card_debuffed(c))
            .map(|c| c.id)
            .collect()
    }

    /// Select the cards with these ids (engine card ids), then Play.
    fn play(&mut self, ids: Vec<usize>) -> PyResult<()> {
        self.select_then(&ids, true)
    }

    /// Select the cards with these ids, then Discard.
    fn discard(&mut self, ids: Vec<usize>) -> PyResult<()> {
        self.select_then(&ids, false)
    }

    /// Apply the first legal action of this kind: SelectBlind, SkipBlind, CashOut,
    /// NextRound, SkipPack. Errors if none is legal.
    fn do_kind(&mut self, kind: &str) -> PyResult<()> {
        let idx = self
            .actions
            .iter()
            .position(|a| action_kind(a) == kind)
            .ok_or_else(|| PyValueError::new_err(format!("{kind} not legal now")))?;
        self.act(idx)?;
        if kind == "SelectBlind" {
            self.blind_start = Some(self.game.clone());
        }
        Ok(())
    }

    /// Optimistic ceiling on the score the current blind could reach, computed from the
    /// game as it was when the blind was selected (see Game::estimate_blind_ceiling).
    #[pyo3(signature = (deals=8))]
    fn blind_ceiling(&self, deals: usize) -> PyResult<usize> {
        let g = self
            .blind_start
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no blind selected yet"))?;
        let seed = g.seed ^ (g.round as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Ok(g.estimate_blind_ceiling(deals, seed))
    }

    /// Scenario setup, before a blind is selected: jump to `ante` (1-8) so that `blind`
    /// ("Small", "Big", "Boss") is the next one, and replace the jokers with `jokers`
    /// (engine names, each with an optional selector JSON).
    fn setup_blind(&mut self, ante: usize, blind: &str, jokers: Vec<(String, Option<String>)>) -> PyResult<()> {
        if self.game.stage != Stage::PreBlind() {
            return Err(PyValueError::new_err("setup_blind needs PreBlind"));
        }
        self.game.ante_current = match ante {
            1 => Ante::One,
            2 => Ante::Two,
            3 => Ante::Three,
            4 => Ante::Four,
            5 => Ante::Five,
            6 => Ante::Six,
            7 => Ante::Seven,
            8 => Ante::Eight,
            _ => return Err(PyValueError::new_err(format!("bad ante {ante}"))),
        };
        self.game.blind = match blind {
            "Small" => None,
            "Big" => Some(Blind::Small),
            "Boss" => Some(Blind::Big),
            _ => return Err(PyValueError::new_err(format!("bad blind {blind}"))),
        };
        self.game.jokers.clear();
        self.game.jokers_changed();
        for (name, sel) in jokers {
            self.add_joker(&name, sel.as_deref())?;
        }
        self.refresh();
        Ok(())
    }

    /// Testing hook: overwrite the chips scored in the current blind.
    fn debug_set_score(&mut self, score: usize) {
        self.game.score = score;
    }

    fn is_over(&self) -> bool {
        self.game.is_over()
    }

    fn is_win(&self) -> bool {
        self.game.result() == Some(balatro_rs::stage::End::Win)
    }

    fn money(&self) -> usize {
        self.game.money
    }

    /// Names of every joker variant the engine knows (implemented or not).
    #[staticmethod]
    fn joker_names() -> Vec<String> {
        Jokers::iter().map(|j| variant_name(&j)).collect()
    }

    /// Variant names of the jokers the engine actually implements (others do nothing).
    #[staticmethod]
    fn implemented_jokers() -> Vec<String> {
        Jokers::iter().filter(|j| j.is_implemented()).map(|j| variant_name(&j)).collect()
    }

    /// Give a joker by engine variant name (e.g. "MailInRebate"), bypassing the shop.
    /// `selector_json`: optional JokerState selector, e.g. '{"Value":"Six"}' for Mail-In.
    #[pyo3(signature = (name, selector_json=None))]
    fn add_joker(&mut self, name: &str, selector_json: Option<&str>) -> PyResult<()> {
        let mut joker = Jokers::iter()
            .find(|j| variant_name(j) == name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown joker {name}")))?;
        if self.game.jokers.len() >= self.game.joker_slots() {
            return Err(PyValueError::new_err("no joker slot"));
        }
        joker.set_instance_id(self.next_joker_id);
        self.next_joker_id += 1;
        if let Some(sel) = selector_json {
            let value = serde_json::from_str(sel).map_err(|e| PyValueError::new_err(e.to_string()))?;
            joker.state_mut().selector = Some(value);
        }
        self.game.jokers.push(joker);
        self.game.jokers_changed();
        self.refresh();
        Ok(())
    }
}

impl Sim {
    fn select_then(&mut self, ids: &[usize], play: bool) -> PyResult<()> {
        for id in ids {
            let idx = self
                .actions
                .iter()
                .position(|a| matches!(a, Action::SelectCard(c) if c.id == *id))
                .ok_or_else(|| PyValueError::new_err(format!("card {id} not selectable")))?;
            self.act(idx)?;
        }
        let kind = if play { "Play" } else { "Discard" };
        self.do_kind(kind)
    }
}

fn action_kind(a: &Action) -> &'static str {
    match a {
        Action::SelectBlind(_) => "SelectBlind",
        Action::SkipBlind(_) => "SkipBlind",
        Action::CashOut(_) => "CashOut",
        Action::NextRound() => "NextRound",
        Action::SkipPack() => "SkipPack",
        Action::Play() => "Play",
        Action::Discard() => "Discard",
        _ => "",
    }
}

fn variant_name(j: &Jokers) -> String {
    let dbg = format!("{j:?}");
    dbg.split('(').next().unwrap_or("").to_string()
}

#[pymodule]
fn balatro_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Sim>()?;
    Ok(())
}
