-- Balatro RL State: companion mod for BalatroBot.
--
-- Wraps BB_GAMESTATE.get_gamestate() so every API response carries an extra `rl`
-- table with data BalatroBot does not export. Everything here is read-only except
-- three passive hooks (ease_dollars, G.FUNCS.evaluate_round, add_round_eval_row)
-- that only record numbers, plus a guard that creates G.GAME.viewed_back when
-- Steamodded's run-select screen left it nil (BalatroBot's `start` needs it).
--
-- Money counters are cumulative for the whole game session (never reset), so the
-- Python side diffs snapshots instead of relying on "blind started" hooks.

RL_STATE = RL_STATE or {}
local R = RL_STATE
R.version = 2
R.income_total = R.income_total or 0 -- sum of all positive ease_dollars calls
R.loss_total = R.loss_total or 0     -- sum of all negative ease_dollars calls (as a positive number)
R.eval_seq = R.eval_seq or 0         -- increments each time a round-end evaluation starts
R.last_eval = R.last_eval            -- {seq, income_before, loss_before, rows = {{name, dollars}}, saved}

local function finite(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

-- Copy a table keeping only strings, booleans and finite numbers, to a limited depth.
-- Skips cycles, metatabled objects (cards, UI nodes) and functions.
local function sanitize(v, depth, seen)
  local t = type(v)
  if t == "string" or t == "boolean" then return v end
  if t == "number" then return finite(v) and v or nil end
  if t ~= "table" or depth <= 0 or seen[v] or getmetatable(v) ~= nil then return nil end
  seen[v] = true
  local out, n = {}, 0
  for k, val in pairs(v) do
    local kt = type(k)
    if kt == "string" or kt == "number" then
      local s = sanitize(val, depth - 1, seen)
      if s ~= nil then
        out[tostring(k)] = s
        n = n + 1
      end
    end
  end
  seen[v] = nil
  if n == 0 then return nil end -- avoid empty tables (they encode as [] in JSON)
  return out
end

local RANK_MAP = {
  ["2"] = "2", ["3"] = "3", ["4"] = "4", ["5"] = "5", ["6"] = "6", ["7"] = "7", ["8"] = "8",
  ["9"] = "9", ["10"] = "T", Jack = "J", Queen = "Q", King = "K", Ace = "A",
}
local SUIT_MAP = { Hearts = "H", Diamonds = "D", Clubs = "C", Spades = "S" }

local function rank_of(x) return x and RANK_MAP[tostring(x)] or nil end
local function suit_of(x) return x and SUIT_MAP[tostring(x)] or nil end

local function card_summary(c)
  local base = c.base or {}
  local center = c.config and c.config.center
  return {
    rank = rank_of(base.value),
    suit = suit_of(base.suit),
    enhancement = center and center.key or nil, -- c_base, m_gold, m_lucky, m_wild, m_stone, ...
    seal = c.seal,                              -- Gold, Red, Blue, Purple
    edition = c.edition and c.edition.key or nil,
    debuff = c.debuff and true or false,
  }
end

local function collect()
  local g = G and G.GAME
  if not g then return { version = R.version, ready = false } end
  local cr = g.current_round or {}
  local mods = g.modifiers or {}
  local rr = g.round_resets or {}

  local jokers = {}
  if G.jokers and G.jokers.cards then
    for _, c in ipairs(G.jokers.cards) do
      jokers[#jokers + 1] = {
        key = c.config and c.config.center and c.config.center.key or nil,
        ability = sanitize(c.ability, 3, {}),
        edition = c.edition and c.edition.key or nil,
        debuff = c.debuff and true or false,
      }
    end
  end

  local deck = {}
  if G.playing_cards then
    for _, c in ipairs(G.playing_cards) do deck[#deck + 1] = card_summary(c) end
  end

  local planets_used = 0
  for k, _ in pairs(g.consumeable_usage or {}) do
    local center = G.P_CENTERS and G.P_CENTERS[k]
    if center and center.set == "Planet" then planets_used = planets_used + 1 end
  end

  local blind = nil
  if g.blind then
    blind = {
      name = g.blind.name,
      dollars = finite(g.blind.dollars) and g.blind.dollars or 0,
      boss = g.blind.boss and true or false,
      disabled = g.blind.disabled and true or false,
    }
  end

  return {
    version = R.version,
    ready = true,
    -- money accounting (cumulative)
    income_total = R.income_total,
    loss_total = R.loss_total,
    eval_seq = R.eval_seq,
    last_eval = R.last_eval,
    dollars = g.dollars,
    -- rules that change money
    money_per_hand = mods.money_per_hand or 1,
    money_per_discard = mods.money_per_discard or 0,
    no_interest = mods.no_interest and true or false,
    interest_amount = g.interest_amount,
    interest_cap = g.interest_cap,
    probabilities_normal = g.probabilities and g.probabilities.normal or 1,
    -- round shape
    hand_size = G.hand and G.hand.config and G.hand.config.card_limit or nil,
    round_hands = rr.hands,
    round_discards = rr.discards,
    blind = blind,
    -- per-round joker targets (exist every round, even without the joker)
    targets = {
      mail_rank = rank_of(cr.mail_card and cr.mail_card.rank),
      idol_rank = rank_of(cr.idol_card and cr.idol_card.rank),
      idol_suit = suit_of(cr.idol_card and cr.idol_card.suit),
      ancient_suit = suit_of(cr.ancient_card and cr.ancient_card.suit),
      castle_suit = suit_of(cr.castle_card and cr.castle_card.suit),
    },
    jokers = jokers,
    deck = deck, -- the whole deck (draw pile + hand + discarded + played)
    planets_used = planets_used,
  }
end

-- ---------------------------------------------------------------- money hooks
if not R.hooked_money then
  R.hooked_money = true

  local orig_ease = ease_dollars
  ease_dollars = function(mod, instant)
    pcall(function()
      if finite(mod) then
        if mod > 0 then
          R.income_total = R.income_total + mod
        elseif mod < 0 then
          R.loss_total = R.loss_total - mod
        end
      end
    end)
    return orig_ease(mod, instant)
  end

  local orig_eval = G.FUNCS.evaluate_round
  G.FUNCS.evaluate_round = function(...)
    pcall(function()
      R.eval_seq = R.eval_seq + 1
      R.last_eval = {
        seq = R.eval_seq,
        income_before = R.income_total,
        loss_before = R.loss_total,
        rows = {},
        saved = false,
      }
    end)
    return orig_eval(...)
  end

  local orig_row = add_round_eval_row
  add_round_eval_row = function(config)
    pcall(function()
      if R.last_eval and type(config) == "table" and config.name ~= "bottom" then
        local rows = R.last_eval.rows
        local card = config.card
        rows[#rows + 1] = {
          name = tostring(config.name),
          dollars = finite(config.dollars) and config.dollars or 0,
          -- which joker paid this row (round-end joker rows only)
          key = card and card.config and card.config.center and card.config.center.key or nil,
        }
        if config.saved then R.last_eval.saved = true end
      end
    end)
    return orig_row(config)
  end

  -- Steamodded's run-select screen does not create G.GAME.viewed_back; BalatroBot's
  -- `start` endpoint indexes it right after calling setup_run.
  local orig_setup = G.FUNCS.setup_run
  G.FUNCS.setup_run = function(...)
    local ret = orig_setup(...)
    pcall(function()
      if G.GAME and not G.GAME.viewed_back and G.GAME.selected_back and Back then
        G.GAME.viewed_back = Back(G.GAME.selected_back.effect and G.GAME.selected_back.effect.center or G.P_CENTERS.b_red)
      end
    end)
    return ret
  end
end

-- ---------------------------------------------------------------- state hook
local function install()
  if R.installed or not BB_GAMESTATE or type(BB_GAMESTATE.get_gamestate) ~= "function" then return end
  local orig = BB_GAMESTATE.get_gamestate
  BB_GAMESTATE.get_gamestate = function(...)
    local s = orig(...)
    if type(s) == "table" then
      local ok, res = pcall(collect)
      s.rl = ok and res or { version = R.version, error = tostring(res) }
    end
    return s
  end
  R.installed = true
  if sendInfoMessage then sendInfoMessage("installed rl block on BB_GAMESTATE", "RL_STATE") end
end

R.collect = collect
R.install = install
install()

-- If this mod loaded before BalatroBot, retry once the game is running.
if not R.installed and Game and Game.update and not R.hooked_update then
  R.hooked_update = true
  local orig_update = Game.update
  Game.update = function(self, dt)
    if not R.installed then install() end
    return orig_update(self, dt)
  end
end
