//! The real game behind the env (DESIGN §7, §8; M0 phase B, M1 plan TE): `sts-engine` combats
//! started from a `CombatSpec` (the starter loadout of the config's class, the Ironclad's by
//! default, [`StsConfig::character`], against an encounter the episode's
//! [`Sampler`] draws, in the room a run meets it in: `SpecRoom::of_encounter`), one combat per
//! episode, terminal when the combat ends (`COMBAT_WON` or `DEATH`).
//!
//! - **Decisions:** COMBAT_TURN, and the in-combat select screens (env v1.1): HAND_SELECT and
//!   GRID_SELECT, whose picks (SELECT_CARD), confirm (CONFIRM) and cancel (SKIP, never legal in
//!   combat) are one agent step each; a selection is its picks followed by CONFIRM, or ends by
//!   itself at the last pick (DESIGN §7.3). The potions (schema 1.2): USE_POTION at COMBAT_TURN
//!   and DISCARD_POTION at every decision, one step each (DESIGN §7.2). The in-combat card
//!   choice (schema 1.3: Nilry's Codex, the Attack, Skill and Power potions): CARD_CHOICE, one
//!   pick of an OFFER_CHOICE row (SELECT_CARD) or SKIP while the screen's skip button is shown.
//! - **Legality** is the engine's UI rule set, mapped into the flat layout by the free functions
//!   of [`mask`] (hand position → hand row, potion slot → potion row, Java monster index →
//!   monster target row, the non-gone monsters in list order, grid card → the GRID row of its
//!   group). The lockstep adapter renders its legal list from the same functions (M1 plan
//!   Decision 9), the potion inputs included.
//! - **Outcomes:** COMBAT_WON and DEATH as the engine ends the combat, except that a combat the
//!   player escapes (Smoke Bomb, `room.smoked`) is ESCAPED: over with the player alive, which the
//!   protocol calls COMBAT_WON, but no reward and no win.
//! - **Observations** are encoded through [`PublicView`] only ([`encode`]).
//! - **`hand_dmg`** runs the literal `calculateCardDamage` on `&mut Game` and restores every
//!   card it touched (DESIGN §7.5); [`guard`] checks the restore in debug builds. It is −1 at the
//!   select decisions, where no card can be played.
//! - **Events** are the deltas of one agent or auto step: of the player's HP and the monsters'
//!   HP and deaths over the step, and of the engine's event tally (`sts_engine::game::Tally`:
//!   block gained, damage taken through block, cards played), which, unlike Java's per-combat
//!   counters, `am.clear()` does not reset in the step that ends a combat.
//! - **Ascension** ([`StsConfig::ascension`]): the spec's level, one per config or drawn per
//!   episode on a stream of the env's own; the act-1 samplers also apply the level's floor-1
//!   run-start effects ([`apply_ascension`], [`sampler::starter_hp`]). The level is public
//!   (`scalars.ascension`, `ep_stats.ascension`; schema 1.5).
//! - **Scenario files** ([`Sampler::File`], [`scenario`]): each episode plays one row of a file
//!   of CombatSpecs (loaded once per config into a shared table), as written but for the seed;
//!   `ep_stats.scenario` names the row (schema 1.6).
//! - **Progress** ([`StsGame::progress_signature`], the env's no-forward-progress rule, schema
//!   1.7): the player's HP, max HP, block (capped at 300) and Strength, and each non-gone
//!   monster's spawn rank and HP in list order. Nothing else counts (the user's decision of
//!   2026-10-02): not Dexterity, Metallicize or any other power, enemy block or Strength, the
//!   piles, relic counters, potions or gold. Under the new-best rule (`EnvConfig::stall_best`,
//!   the user's decision of 2026-10-07; [`EnvGame::progress_best`]) a turn start counts only when
//!   it sets a new best of the same parts: the monsters' summed HP below its minimum so far, the
//!   monster set changed, the player's HP below its minimum or max HP above its maximum, block
//!   (300) or Strength (capped at 50) above its maximum; Awakened One and the 3 Darklings, whose
//!   monsters revive through 0 HP, keep the change-based count and their own turn cap
//!   (`EnvConfig::revive_turn_cap`; [`EnvGame::revive_fight`]).
//! - **Seeds**: the episode seed is the engine seed (`seed as i64`, so evaluation seeds with bit
//!   63 set are negative Java seeds); trial-name seeds are refused ([`EnvGame::seed_allowed`]).
//!   The encounter and HP (or a file's row) are drawn from streams of the env's own
//!   ([`sampler`]), so they touch none of the game's RNG streams.
//! - **Inputs**: every engine input of the episode is recorded ([`StsGame::inputs`]), so an
//!   episode can be exported as an export line ([`export::export_episode`]) and a crash repro
//!   carries its spec and inputs ([`EnvGame::repro_extra`]).
//! - **Act episodes** ([`StsConfig::episode`] = [`Episode::Act`]; [`act`]; schema 1.8): the
//!   spec's combat and the rest of its act, entered at the node rule's map node (`stop =
//!   act_end`), or for [`StsConfig::neow_fraction`] of the episodes a run from Neow; the
//!   out-of-combat decisions (kinds 5-15) are agent steps through [`mask`]'s CHOOSE_OPTION,
//!   CONFIRM, SKIP and SELECT_CARD rows; a gold or stolen-gold reward is claimed (with
//!   [`StsConfig::auto_claim_potions`] a potion reward a free slot can hold too, after the gold)
//!   and a closed chest opened (a non-boss one only without Cursed Key) by the env
//!   ([`EnvGame::forced_action`]), the reopens a skip made useless (the boss chest, a skipped
//!   card reward, the merchant), the deck grid's useless cancels (the confirm step's, the
//!   campfire's and the shop's grids') and a shop potion under Sozu are left out of the mask
//!   ([`reopen`]), and a potion reward
//!   blocked only by full slots keeps DISCARD_POTION in the single-legal count
//!   ([`EnvGame::discard_potion_counts`]); the episode ends `ACT_END` (the win: `events.victory`, `ep_stats.win`) or `DEATH`, and a combat that ends
//!   inside it writes `combat_won`/`elite_won`/`boss_won` (or `escaped`) at that step. The run
//!   state's deltas (`floor_delta`, `gold_delta`, `cards_*`, `relics_added`, `potions_gained`)
//!   are counted per step. A combat episode's observation is unchanged.
//! - **The Act-2 exam** ([`StsConfig::exam`], [`exam`]; schema 1.12): an act episode's `ACT_END`
//!   leads into an Act-2 elite fight built from the run (the next act's `dungeonTransitionSetup`
//!   on the live game, then a `combat_end` scenario at act 2, floor 18): the step that crosses
//!   lands at its first decision with the transition's honest deltas (`hp_healed`,
//!   `floor_delta`, `act_delta`), and its win ends the episode (`COMBAT_WON`, `victory`, `win`).
//!   Its fight is encoded as a combat episode's (the scenario's dungeon is not the run's).
//! - **Run episodes** ([`StsConfig::episode`] = [`Episode::Run`]; [`act`]; M5, schema 1.13): the
//!   act episodes' starts (the spec's combat entered by the node rule, now at any act, or for
//!   [`StsConfig::neow_fraction`] of the episodes a run from Neow) played with `stop = none`:
//!   the engine crosses each act's end (the next act's dungeon built in the step that leaves the
//!   boss chest, whose events carry the heal, `act_delta` and `floor_delta`), and the episode ends
//!   at the run's `VICTORY` (`events.victory`, `ep_stats.win`) or `DEATH`. Observed as an act
//!   episode (the map, options and meta tables at every decision, [`StsGame::plays_on`]).
//!   `ep_stats` 26-28 (schema 1.13) say where an episode started and its last fight.
//! - **The final act** ([`StsConfig::final_act`], schema 1.16; Neow starts, and since HL-ENG row
//!   starts from rows that carry it, [`scenario`]'s "Final-act rows"; the env's default for act
//!   and run episodes since HEART-ROWS, so a config whose starts cannot hold the keys says
//!   `final_act` false): the key hooks
//!   of Acts 1-3 are live (the campfire's Recall, the burning elite and its EMERALD_KEY, a chest's
//!   SAPPHIRE_KEY linked to its relic), and a run holding the three keys at the Act-3 boss goes
//!   through SpireHeart's door (its four clicks, single-legal auto steps) into TheEnding: the
//!   crossing step's events carry `act_delta` 1 and the heal; the run ends `VICTORY` in the
//!   TrueVictoryRoom (`ep_stats.heart_killed` 1) or `DEATH`. Without the keys it ends at Act 3's
//!   VictoryRoom (`heart_killed` 0). The decision cap, the turn cap and the stall rules apply as
//!   in every run.
//! - **The thieves' escrow and the fight's permanent gold** ([`StsConfig::gold_escrow`], schema
//!   1.24, off by default): `monsters.stolen_gold` and `gold_at_risk` ([`view::monster_escrow`])
//!   and, in act and run episodes, the gold events [`gold_events`] writes from each step's
//!   snapshot ([`Before`], [`MonSnap`]) and the engine's `Tally::gold_gained_combat`.
//! - **The key forfeit** ([`StsConfig::key_forfeit`], schema 1.25, off by default; [`forfeit`]):
//!   in a final-act run episode, the step after which Act 3 can no longer give every missing key
//!   ends the episode FORFEIT (a loss; `ep_stats.forfeit_keys`), checked in [`StsGame`]'s `apply`
//!   after the step settles, so the slot's auto chain stops there.
//! - **Reward potions auto-claimed** ([`StsConfig::auto_claim_potions`], the user's decision of
//!   2026-10-20; **on by default** since 2026-11-01, `false` leaves the potion items to the agent
//!   as before; no schema change): at every reward screen (COMBAT_REWARD), after
//!   the gold, the env claims each POTION item a free slot can hold (under Sozu each item: its
//!   claim only removes it), one auto-step per item ([`EnvGame::forced_action`]), recorded in the input log as the gold claim is, so the
//!   export replays it in lockstep and the bridge sends it to the real game. A potion held is
//!   never worse than one left behind: any potion can be discarded at any decision.
//! - **No potion verbs at DECK_SELECT** ([`StsConfig::deck_select_no_potions`], the user's decision
//!   of 2026-10-27; **on by default** since 2026-11-01, `false` keeps the potion verbs as before;
//!   no schema change): at a DECK_SELECT decision (the
//!   out-of-combat card grid: smith, purge, transform, Neow, events) USE_POTION and DISCARD_POTION
//!   are left out of the mask (and so out of the `potions` table's `can_use_now`/`can_discard`),
//!   a mask-only convention like the reopens ([`reopen`]): the engine's legal set is untouched,
//!   so lockstep replays as before, and every potion verb is available again at the next
//!   decision (no potion item waits for a slot at a card grid), so nothing is lost.
//! - **Afterstate nodes** ([`StsConfig::afterstate_nodes`], the user's design of 2026-10-28,
//!   docs/research/2026-10-28-afterstate-nodes-brief.md; **on by default** since 2026-11-01,
//!   `false` auto-applies the single-legal steps out of combat as before; no schema change): out
//!   of combat (the decision kinds NEOW through CHEST, [`out_of_combat`]) the single-legal rule
//!   (§7.3 (h)) is off ([`EnvGame::single_legal_auto`] false there), so every screen the game
//!   shows is a decision row: a forced map click, a reward screen's lone Proceed, a campfire's
//!   lone option, an event's single Continue, a shop's lone Leave and the room's Proceed after
//!   it, a one-card grid and a grid pick's Confirm are agent decisions with one counted legal
//!   action (the rule's count: the potion verbs apart, which stay legal where a potion is held;
//!   Neow's intro screen is the first such row of every run) (the map screen before every room
//!   is then the afterstate of the player's choices, where the macro critic prices the room). The forced actions ([`EnvGame::forced_action`]: the gold
//!   claims, the auto-claimed potions, the chest, Match and Keep's picks under its rule below)
//!   and the reopen and no-op masks ([`reopen`]) are as before, so no one-action node is a loop; in combat the lone END TURN and an exact-k
//!   select's CONFIRM auto-apply as before. The engine's legal set, the inputs applied and the
//!   export line are untouched (the inputs the env applied by itself are the agent's under the
//!   flag; lockstep replays the same line), and a step's events are those of the transition it
//!   took, so a floor credit or a claim stays on the step that made it.
//! - **Match and Keep by rule** ([`StsConfig::match_game_auto`], the user's decision of
//!   2026-10-31; **on by default** since the same day, `false` gives the agent the picks as
//!   before; no schema change): the env plays the event's card picks by a fixed mechanical rule
//!   and never shows a MATCH_GAME decision. The board's cards are labelled
//!   by position (the `opt i` order: the miscRng-shuffled group, J:events/shrines/
//!   GremlinMatchGame.java:47, which a match leaves in order but for its two cards), and at every
//!   MATCH_GAME decision [`EnvGame::forced_action`] flips the face-down card of the lowest
//!   position ([`match_game_pick`]), one auto-step per pick: each of the five attempts flips the
//!   two lowest positions still on the board, so a missed pair is flipped again at every later
//!   attempt and never matches. The first attempt pairs with chance 1/11 when the six pairs are
//!   distinct (then the next two positions try, and so on); at A15+ two of the six pairs are
//!   random curses (J:events/shrines/GremlinMatchGame.java:55-60), which are one card one time
//!   in ten (a pool of ten, J:helpers/CardLibrary.java:1028-1040; four copies: the first
//!   attempt then pairs with chance 10/66). So most events end
//!   with no card, but not all: at A15+ about 4.0% of events add a curse (Omamori aside) and
//!   about 6.4% a non-curse card (below A15, one curse pair: about 1.7% and 7.7%; the exact
//!   odds of the rule over the shuffle, later attempts included). The rule reads the mask
//!   alone (which positions are face down, a public fact), never a card's identity. The picks
//!   are the game's own inputs, recorded in the input log like the gold claim, so the engine,
//!   the action queue and lockstep are untouched (the export replays them, the oracle driver and
//!   the bridge send them). The event's one-button screens (INTRO, RULE_EXPLANATION, COMPLETE) stay
//!   EVENT decisions as without the flag: auto-applied by the single-legal rule, or rows with one
//!   counted action under the afterstate nodes (INTRO the map click's afterstate, where the
//!   room shows; COMPLETE the outcome's, the deck after the matches), so the two conventions
//!   compose without a special case. The potion verbs (legal at MATCH_GAME as at every decision)
//!   wait for the next decision, as at a single-legal step.
//! - **Discards only for a waiting potion** ([`StsConfig::discard_only_for_waiting_potion`], the
//!   user's rule of 2026-10-29; **on by default** since 2026-11-02, the day it was built (a bug
//!   fix), `false` keeps a held potion's discard legal at every decision as before; no schema
//!   change): DISCARD_POTION is left out
//!   of the mask (and so out of the `potions` table's `can_discard`) unless the discard can pay:
//!   every potion slot full, no Sozu, and an obtainable potion waiting at the decision
//!   ([`StsGame::discard_can_pay`]): a POTION item on a reward screen (every drop, Neow's, the
//!   Lab's and the Woman in Blue's come through `RewardItem`, whose claim fails at full slots,
//!   J:rewards/RewardItem.java:263-280), a shop potion unsold whose price as the shop shows it
//!   (the Courier's and Membership Card's discounts applied when the screen opened,
//!   J:shop/ShopScreen.java:316-338) the gold covers (`purchasePotion` drops it at full slots,
//!   J:shop/StorePotion.java:71-100), or Knowing Skull's ask screen (its potion ask takes the HP
//!   and calls `obtainPotion`, which drops the potion at full slots, J:events/city/
//!   KnowingSkull.java:108-122, characters/AbstractPlayer.java:2434-2455). In combat one source
//!   needs a slot (since 2026-11-23): at a COMBAT_TURN an Alchemize (the Silent's, card id
//!   `Venomology`) in hand that the engine's legal set plays now, whose `use` queues
//!   `ObtainPotionAction(returnRandomPotion(true))` (J:cards/green/Alchemize.java:32-34) and
//!   whose `obtainPotion` drops the potion at full slots (J:characters/AbstractPlayer.java:
//!   2434-2455): a player discards first. The clause reads the hand only after the slots are
//!   found full with no Sozu (a scan of at most ten cards for an id no run the env deals to an
//!   Ironclad holds: its masks do not move; a spec or a scenario row may name any ported card,
//!   and there the clause holds as for the Silent). Entropic Brew fills the empty slots alone. Autoplay is out of reach:
//!   Havoc, Mayhem, Distilled Chaos or Omniscience playing an Alchemize from the draw pile at full
//!   slots drops its potion, which the agent cannot see coming. A mask-only convention like the reopens
//!   ([`reopen`]): the engine's legal set is untouched (lockstep replays as before; a discard the
//!   rule allows is an engine-legal input), and out of combat the auto chain takes the same steps
//!   (the single-legal rule counts DISCARD_POTION only where the rule allows it anyway,
//!   [`EnvGame::discard_potion_counts`], the same predicate as the mask's). One combat corner: a COMBAT_TURN whose legal actions
//!   are END TURN and the discards alone (a potion held that cannot be used, Fairy in a Bottle
//!   or Smoke Bomb at a boss, with no playable card) is a lone END TURN under the rule, which the
//!   single-legal rule of §7.3 auto-applies as it does a potion-less hand's: one agent row fewer,
//!   the same engine inputs; a turn whose only plays are a playable Alchemize and END TURN keeps
//!   both and the discards (the single-legal test counts the whole mask at a COMBAT_TURN). The mask is recomputed at every decision, so after the
//!   discard that frees a slot (the env then claims the item under the auto-claim), a purchase,
//!   a drink or a claim the bits follow the new state. Where the discards would be the decision's
//!   only legal actions nothing is masked (never stranding the agent; no such decision exists
//!   today: END TURN in combat, a proceed, skip or option out of it).
//! - **A run-ending kill is terminal** ([`StsConfig::run_ends_at_kill`], the user's rule of
//!   2026-11-03; **on by default** since the same day (a bug fix), `false` is the env of before;
//!   no schema change): the step that kills the Heart, or Act 3's last boss in a run the
//!   VictoryRoom ends (no final act, or the three keys not held), ends the episode `VICTORY`
//!   there. Those boss rooms open no reward screen (J:rooms/AbstractRoom.java:341-347:
//!   TheBeyond's and TheEnding's boss rooms drop nothing), so the kill left one screen, the
//!   room's Proceed (a MAP decision of one legal action, turn 0, `settle::d_screens`), whose
//!   click enters the TrueVictoryRoom or the VictoryRoom and ends the run; under the afterstate
//!   nodes that screen was a decision row the agent could not decide anything at (its step paid
//!   the floor's credit and the win's `victory`, the trailer every won game ended on, where the
//!   macro critic read anything from 2.8 to 5.2 for the certain 5.0). The rule applies the
//!   single-legal rule of §7.3 to that one row ([`StsGame::run_ending_proceed`] in
//!   [`EnvGame::single_legal_auto`]): the Proceed is an auto-step of the killing step, whose
//!   events then carry the Proceed's (`floor_delta` 1, `victory` 1, `auto_steps` 1) beside the
//!   kill's, and `ep_stats` are the end's (`heart_killed` as before). Every earlier row, its
//!   events and the engine inputs are unchanged (the export line is the same: the Proceed is an
//!   input the env applied, as before the afterstate nodes), so the rewards of the rows before
//!   the kill are the same to the bit and the kill's row gets the trailer's reward added. Not
//!   this rule: A20's first Act-3 boss's Proceed (into the second fight), Acts 1-2's boss rooms
//!   (a reward screen, then the chest: decisions), the Act-3 boss's Proceed with the three keys
//!   (SpireHeart's door: the run goes on), a death (terminal at the step already).
//! - **The Secret Portal by rule** ([`StsConfig::secret_portal_decline`], the user's rule of
//!   2026-11-11: the agent never takes the Secret Portal; **on by default** since the same day,
//!   `false` gives the agent the choice as before; no schema change): the event is drawn exactly
//!   as the game draws it (R-PORTAL: always eligible in TheBeyond; every RNG stream untouched),
//!   and at its first page, the one choice it has (J:events/beyond/SecretPortal.java:25-29:
//!   `opt 0` take the portal, `opt 1` leave), [`EnvGame::forced_action`] clicks leave
//!   ([`SECRET_PORTAL_LEAVE`], [`StsGame::at_secret_portal_choice`]): one auto-step, an input
//!   of the episode's log like the gold claim (the export replays it, the oracle driver and the
//!   bridge send it), so the agent never sees the portal's choice. The click is the game's own
//!   decline (:51-56: the screen becomes LEAVE, the first button's label the leave text, the
//!   second button cleared); the LEAVE page's one button, whose click opens the map (:71,
//!   `openMap`: the room COMPLETE, the map screen up, no `nextRoom`, the path untouched), stays
//!   an EVENT decision as at every event's last page: auto-applied by the single-legal rule, or
//!   a row with one counted action under the afterstate nodes (the map click's afterstate,
//!   where the room shows). So the state after it is the real game's after a player declines,
//!   and the floor ends at a map selection screen like every other (taking the portal goes from
//!   the event room straight into the boss room, J:events/beyond/SecretPortal.java:57-67, with
//!   no map screen: what the search's "+M ahead" close rule assumes never happens). A run that
//!   never meets the portal is the same bit for bit under either setting; one that meets it
//!   differs only from that choice on. The potion verbs (legal at the page as at every
//!   decision) wait for the next decision, as at a single-legal step.
//!
//! **Allocation.** A step that does not start an episode allocates nothing fresh: the engine's
//! decision path reuses its buffers (its own gate, `sts-engine/tests/it/alloc.rs`), and so do the
//! mask, the event snapshot, the input record, the encoder, `hand_dmg` and its guard here.
//! Starting an episode builds a new `Game` (`start_combat_in`), which allocates;
//! `tests/it/sts_alloc.rs` bounds it per episode. So does entering the Act-2 exam (a second
//! `start_combat_in`; the spec is read into buffers reserved at construction), bounded like an
//! episode start; the exam's later steps allocate nothing fresh.

pub mod act;
pub mod act_deck;
pub mod bags;
pub mod draw;
pub mod edit;
pub mod encode;
pub mod exam;
pub mod export;
pub mod forfeit;
pub mod guard;
pub mod mask;
pub mod meta;
pub mod paths;
pub mod refresh;
pub mod reopen;
pub mod replay;
pub mod sampler;
pub mod scenario;
pub mod view;

pub use act::Episode;
pub use exam::{ExamConfig, ExamHeal};
pub use sampler::{Sampler, ScenarioPick};
pub use scenario::Scenarios;
pub use view::PublicView;

use crate::buffers::ObsRow;
use crate::game::{EnvGame, GameStats, ProgressBest, StaticTables, Status};
use crate::layout::{
    ACTION_COUNT, Action, CARD_ROWS, CHOOSE_OPTION_BASE, CONFIRM, DISCARD_POTION_BASE,
    IS_POTION_VERB, MAX_HAND, MAX_MONSTERS, MAX_POTIONS, OPTION_ROWS, PLAY_BASE, SELECT_CARD_BASE,
    SKIP, TARGETS_PER_SOURCE, USE_POTION_BASE,
};
use crate::prof::{Lap, Sec};
use crate::schema::{DecisionKind, Outcome, ev, sc};
use encode::{CardRow, EncodeExtra, EncodeScratch, sat16};
use guard::HandDmgGuard;
use mask::Rows;
use reopen::Reopens;
use sampler::SamplerState;
use std::fmt;
use sts_engine::cards::abstract_card;
use sts_engine::content::ContentMask;
use sts_engine::export_line::RunStart;
use sts_engine::free_kill;
use sts_engine::game::{EngineError, Game, Stop};
use sts_engine::generated::enums::{CardColor, CardType, PlayerClass, RoomPhase};
use sts_engine::generated::ids::{CardId, EncounterId, MonsterId, PotionId, PowerId, RelicId};
use sts_engine::generated::monsters::MOVES;
use sts_engine::helpers::{monster_helper, seed_helper};
use sts_engine::input::{self, Input};
use sts_engine::monsters::{MonRef, Monster};
use sts_engine::potions;
use sts_engine::presets;
use sts_engine::relics;
use sts_engine::rewards::reward_item::RewardType;
use sts_engine::rooms::RoomClass;
use sts_engine::settle::{Decision, run_until_decision};
use sts_engine::spec::{
    CombatSpec, DeckEntry, MAX_ASCENSION, MAX_HP_SUPPORTED, RelicEntry, SpecRoom, start_combat_in,
};
use sts_engine::trace::TraceOpts;

/// Content of the real game's episodes. Its `Debug` (`config_repr`, a crash repro's
/// `game_config`) is the derived one's text with [`StsConfig::character`] written only for
/// another class than the Ironclad (`impl Debug` below), so a config that does not name the
/// character prints what it printed before the field.
#[derive(Clone, PartialEq)]
pub struct StsConfig {
    /// The class every episode plays (the multi-character port's step S9; `sts.character`:
    /// `"ironclad"`, `"silent"`, `"defect"`, `"watcher"`, [`parse_character`]). Default the
    /// Ironclad: absent and `"ironclad"` are the same config, byte for byte. It sets the act-1
    /// samplers' and the Uniform sampler's starter loadout ([`starter_spec`]: the class's deck,
    /// relic, HP, gold, energy and hand size; [`sampler::starter_hp_of`]: its HP at a level), a
    /// Neow start's run (`dungeons::new_run_as`), the potions `potions_random` draws
    /// ([`potion_pool_for`]) and what the config's and the edits' doors admit ([`class_card`],
    /// [`class_relic`], [`class_potion`]). A scenario row plays its own spec's `character`. The
    /// observation shows the class the episode plays since schema 2.0 (`scalars.character`).
    pub character: PlayerClass,
    /// What an episode is ([`Episode`]; default [`Episode::Combat`]): the sampler's combat alone,
    /// that combat and the rest of its act, or the rest of the run ([`act`]).
    pub episode: Episode,
    /// Under [`Episode::Act`] and [`Episode::Run`]: the fraction of the episodes that start at
    /// Neow (`Game::new_run` on the episode seed, the starter deck; [`act::neow_start`]) instead
    /// of the sampler's combat. Default 0.0; `0.0..=1.0`; refused when nonzero under
    /// [`Episode::Combat`].
    pub neow_fraction: f32,
    /// The levels a Neow start's ascension is drawn from, as [`StsConfig::ascension`]'s are
    /// (one entry, or uniformly over the entries per episode). Default `[0, 20]`, the scenario
    /// files' even mix of A0 and A20 rows (notes/archive/m3.review.md item 19(b)). Read only by Neow
    /// starts; the other episodes' levels come from `ascension` or the file.
    pub neow_ascension: Vec<i32>,
    /// How an episode seed becomes a combat. Default: [`Sampler::Uniform`].
    pub sampler: Sampler,
    /// [`Sampler::Uniform`]'s encounters, drawn uniformly. Default: Cultist and Jaw Worm. The
    /// act-1 samplers ignore it.
    pub encounters: Vec<EncounterId>,
    /// [`Sampler::Uniform`]'s starting HP; `None` = `max_hp`. The act-1 samplers ignore it.
    pub hp: Option<i32>,
    /// [`Sampler::Uniform`]'s max HP (default 80, the Ironclad's starting HP). The act-1 samplers
    /// draw the class's own ([`sampler::starter_hp_of`]). **Another class:** the default stays 80
    /// in Rust (a struct literal with `..StsConfig::default()` keeps it); set the class with
    /// [`StsConfig::with_character`], which also gives the class's starting HP here, as the
    /// Python parser does.
    pub max_hp: i32,
    /// Also compare the full canonical state hash around every `hand_dmg` call (about 150 µs
    /// and allocating: tests only; M1 plan Decision 12). The cheap snapshot compare runs in
    /// every debug build regardless.
    pub debug_hand_dmg_hash: bool,
    /// The free-kill export (schemas 1.17-1.18; notes/design.md "The free-kill rule";
    /// `sts_engine::free_kill`; default `false`): at every COMBAT_TURN decision the env computes
    /// the free-kill set (each legal play cloned and settled to the win point) and writes it, with
    /// END TURN's exemption and the rule-off bit, into `scalars` 53-56 ([`StsGame`]'s `encode`).
    /// Off, nothing is computed and the columns stay 0: every observation is 1.16's.
    pub free_kill: bool,
    /// The thieves' escrow and the fight's permanent gold (schema 1.24; reward fix II,
    /// docs/research/2026-10-19-persistent-charges-design.md; default `false`): `monsters` 21-22
    /// (`stolen_gold`, `gold_at_risk`: [`view::monster_escrow`]) at every decision of every
    /// episode kind, and in act and run episodes `events` 28-31 (`escrow_lost`,
    /// `room_gold_lost`, `room_gold_x100`, `combat_gold_gained`: [`gold_events`]). Off, nothing
    /// is written and the six columns stay 0: every observation and event is 1.23's.
    pub gold_escrow: bool,
    /// The key forfeit (schema 1.25, [`forfeit`]; the user's decision of 2026-10-20; a training
    /// rule, default `false`; run episodes only): in a run episode that plays the final act, the
    /// step after which the three keys can no longer all be held before the Act-3 boss ends the
    /// episode as a loss, outcome FORFEIT (`ep_stats.win` 0, `ep_stats.forfeit_keys` the keys),
    /// since a keyless Act-3 win loses the Heart run anyway. Off, nothing is computed: every
    /// observation, event and outcome is 1.24's. The evaluation never sets it (the Heart rate
    /// stays exact) and the bridge's real game plays on.
    pub key_forfeit: bool,
    /// Reward potions claimed by the env (DESIGN §6's conventions; the user's decision of
    /// 2026-10-20, notes/design.md "Reward potions auto-claimed (2026-10-20)"; **default `true`**
    /// since 2026-11-01, the user's "one set of defaults": `false` is the env of before the flag,
    /// which a config, a fixture or a trace manifest recorded with the items left to the agent
    /// states):
    /// at COMBAT_REWARD, once no GOLD or STOLEN_GOLD item is left, [`EnvGame::forced_action`]
    /// also claims the screen's first claimable POTION item (its `opt i` enabled: a free slot, or
    /// Sozu, whose claim only removes the item: a dead decision), an auto-step the export records
    /// like the gold claim. Full slots without Sozu leave the item to the agent (discard, then the
    /// env claims it). No schema change: off, every episode, observation and export line is the
    /// env's of before the flag, bit for bit. Inert in combat episodes (no reward screen).
    pub auto_claim_potions: bool,
    /// No potion verbs at DECK_SELECT (a mask convention like the reopens, DESIGN §6; the user's
    /// decision of 2026-10-27, docs/research/2026-10-27-completed-q-build-brief.md change 4;
    /// **default `true`** since 2026-11-01, the user's "one set of defaults": `false` is the env of
    /// before the flag, which a config, a fixture or a trace manifest recorded with the potion verbs
    /// at the grids states): at a DECK_SELECT decision USE_POTION and DISCARD_POTION are left out of
    /// the mask (`refresh_legal`), so the `potions` table's `can_use_now`/`can_discard` read 0
    /// there too. Lossless: every potion verb is legal again at the next decision, and no potion
    /// item waits for a slot at a card grid. The engine's legal set is untouched (lockstep
    /// compares the engine's lists), and the single-legal rule (§7.3 (h)) already ignores potion
    /// verbs outside COMBAT_TURN (DISCARD_POTION counts only at COMBAT_REWARD and SHOP), so the
    /// auto chain takes the same steps. No schema change: off, every episode, observation and
    /// export line is the env's of before the flag, bit for bit. Inert in combat episodes (no deck
    /// grid).
    pub deck_select_no_potions: bool,
    /// Afterstate nodes (the user's design of 2026-10-28,
    /// docs/research/2026-10-28-afterstate-nodes-brief.md; module docs "Afterstate nodes";
    /// **default `true`** since 2026-11-01, the user's "one set of defaults": `false` is the env of
    /// before the flag, which a config, a fixture or a trace manifest recorded with the forced steps
    /// auto-applied states): out of combat the single-legal rule is off ([`EnvGame::single_legal_auto`]
    /// false at every decision of a kind [`out_of_combat`]), so every screen the game shows is a
    /// decision row, a forced step one with a single counted legal action (the potion verbs
    /// apart: the rule's own count); in combat the rule is as
    /// before, and the forced actions and the mask conventions stay. No schema change: off, every
    /// episode, observation and export line is the env's of before the flag, bit for bit; on, a given
    /// sequence of agent actions walks the same engine inputs (the extra rows' actions are the
    /// inputs the env applied by itself), so an episode's export line is the same either way.
    /// Inert in combat episodes (no out-of-combat decision).
    pub afterstate_nodes: bool,
    /// Match and Keep played by a fixed rule (the user's decision of 2026-10-31; module docs
    /// "Match and Keep by rule", notes/design.md of that name; **default `true`** since the same
    /// day, the user's "one set of defaults": `false` is the env of before the flag, which a
    /// config, a fixture or a trace manifest recorded under the agent's picks states): at every
    /// MATCH_GAME decision [`EnvGame::forced_action`] flips the face-down card of the lowest board
    /// position (the `opt i` order: the miscRng-shuffled group, a match taking its two cards out
    /// and keeping the rest in order), so each attempt flips the two lowest positions still on
    /// the board and a missed pair is flipped again at every later attempt: the agent never sees
    /// a MATCH_GAME decision. The rule reads the mask alone (which positions are face down, a
    /// public fact), never a card's identity. The event's one-button screens (INTRO,
    /// RULE_EXPLANATION, COMPLETE) are EVENT decisions as before (the single-legal rule, or rows
    /// under [`StsConfig::afterstate_nodes`]). No schema change: off, every episode, observation
    /// and export line is the env's of before the flag, bit for bit; on, the picks are engine inputs of
    /// the episode's log like the gold claim (the export replays them, the oracle driver and the
    /// bridge send them). Inert in combat episodes (no event).
    pub match_game_auto: bool,
    /// A closed chest opened by the env itself ([`EnvGame::forced_action`]'s rule at CHEST;
    /// **default `true`**, the env of before the flag). `false` (a local addition, 2026-12-05, for
    /// the bridge's advisor: a human may walk past a closed chest, which the real game allows and
    /// an env that has opened it already cannot follow): the env opens no chest. Where the rule
    /// would have opened it the decision is the agent's with the one action it leaves, the open
    /// (`opt 0`): the chest's Proceed is masked ([`StsGame::masked_chest`]; the engine still allows
    /// it, so the bridge can take a human's), and the single-legal rule leaves the decision alone,
    /// whatever [`StsConfig::afterstate_nodes`] says. Any policy therefore opens the chest, as the
    /// rule did, one agent step later. Where the rule left the chest to the agent before (a
    /// non-boss chest under Cursed Key; the boss chest closed again by a boss relic `skip`) nothing
    /// changes. No schema change.
    pub chest_auto: bool,
    /// A reward screen's gold and potions claimed by the env itself ([`EnvGame::forced_action`]'s
    /// rule at COMBAT_REWARD; **default `true`**, the env of before the flag). `false` (a local
    /// addition, 2026-12-05, for the bridge's advisor: a human takes a reward screen's items in
    /// any order, the relic before the potion below it, and an env that has claimed the gold and
    /// the potion already can only follow once the game has too, so the bridge clicked them
    /// itself): the env claims nothing. Where the rule would have claimed an item the decision is
    /// the agent's with that claim its one action: everything else is masked
    /// ([`StsGame::masked_claims`]; the engine still allows it, so the bridge can take a human's
    /// other click), and the single-legal rule leaves the decision alone, whatever
    /// [`StsConfig::afterstate_nodes`] says. Any policy therefore claims what the rule claimed, in
    /// its order, one agent step an item later. No schema change.
    pub claims_auto: bool,
    /// Discards only for a waiting potion (a mask convention like the reopens, DESIGN §6; the
    /// user's rule of 2026-10-29, notes/research.ideas.md "DISCARD_POTION legal only where a
    /// discard can pay"; module docs of that name; **default `true`** since 2026-11-02, the day
    /// it was built, the user's "one set of defaults" (a bug fix, no paired play test): `false` is
    /// the env of before, which a config, a fixture or a trace manifest recorded with a held
    /// potion's discard legal at every decision states): DISCARD_POTION is left out of the mask
    /// (`refresh_legal`), and so of the `potions` table's `can_discard`, unless
    /// [`StsGame::discard_can_pay`]: every slot full, no Sozu, and a potion waiting at this
    /// decision (a reward screen's POTION item, a shop potion the gold covers at its shown price,
    /// Knowing Skull's ask screen; in combat a playable Alchemize in hand). The engine's legal set is untouched
    /// (lockstep compares the engine's lists; a discard the rule allows is engine-legal), and the
    /// single-legal rule (§7.3 (h), [`EnvGame::discard_potion_counts`]) counts DISCARD_POTION
    /// only at COMBAT_REWARD and SHOP with such a potion waiting, which the rule allows, so out of
    /// combat the auto chain takes the same steps under either setting of
    /// [`StsConfig::afterstate_nodes`] and [`StsConfig::auto_claim_potions`]; in combat a turn
    /// whose only action beside the discards is END TURN (an unusable potion held, no playable
    /// card) becomes a lone END TURN the single-legal rule auto-applies (one row fewer, the same
    /// inputs). No schema change: off, every episode, observation and export line is the env's of
    /// before, bit for bit. In a combat episode the flag masks every discard but where a
    /// playable Alchemize waits (an Ironclad's: every discard).
    pub discard_only_for_waiting_potion: bool,
    /// A run-ending kill is terminal at the killing step (the user's rule of 2026-11-03; module
    /// docs "A run-ending kill is terminal"; **default `true`** since 2026-11-03, the day it was
    /// built, the user's "one set of defaults" (a bug fix, no paired play test): `false` is the
    /// env of before, which a config, a fixture or a trace manifest recorded with the trailing
    /// row states): the Proceed of a done boss room whose click ends the run (TheEnding's, the
    /// Heart's room, into the TrueVictoryRoom; TheBeyond's last boss room into the VictoryRoom
    /// without SpireHeart's door opening: no final act, or the three keys not held) is applied
    /// by the single-legal rule (§7.3) even under [`StsConfig::afterstate_nodes`]
    /// ([`StsGame::run_ending_proceed`]), so the step that kills the boss ends the episode
    /// (`VICTORY`, `ep_stats.heart_killed` as before) and carries the Proceed's events (the
    /// floor's credit, `victory`): the trailing MAP row of one legal action (turn 0; nothing to
    /// decide) no longer reaches the agent, the rewards before it are unchanged, and the engine
    /// inputs are the same (the Proceed is an auto-step the export records, as before the
    /// afterstate nodes). No schema change; a no-op without the afterstate nodes (the rule of
    /// §7.3 applied there anyway). Inert in combat episodes (no boss room's Proceed).
    pub run_ends_at_kill: bool,
    /// The Secret Portal by rule (the user's rule of 2026-11-11: the agent never takes the
    /// Secret Portal; module docs "The Secret Portal by rule", notes/design.md of that name;
    /// **default `true`** since the same day, the user's "one set of defaults": `false` is the env
    /// of before the flag, which a config, a fixture or a trace manifest recorded with the
    /// agent's own choice states): at the event's first page (TheBeyond's one-time event,
    /// R-PORTAL; `opt 0` take, `opt 1` leave) [`EnvGame::forced_action`] clicks leave
    /// ([`SECRET_PORTAL_LEAVE`]), the game's own decline (J:events/beyond/SecretPortal.java:
    /// 51-56), so the agent never sees the choice and no run goes from an event room straight
    /// into the boss room. The event is drawn as before (every RNG stream untouched: a run that
    /// never meets it is the same bit for bit); the LEAVE page's one button stays an EVENT
    /// decision (the single-legal rule, or a row under [`StsConfig::afterstate_nodes`]). No
    /// schema change: off, every episode, observation and export line is the env's of before the
    /// flag, bit for bit; on, the decline is an engine input of the episode's log like the gold
    /// claim (the export replays it, the oracle driver and the bridge send it). Inert in combat
    /// episodes (no event).
    pub secret_portal_decline: bool,
    /// Cards added to every episode's deck after the starter's cards (the Ironclad's ten; the
    /// class's, [`starter_deck_len`]), in this order
    /// (every sampler; default none). A curriculum and test knob: [`StsConfig::with_selects`]
    /// deals the select cards this way.
    pub deck_extra: Vec<DeckEntry>,
    /// Relics added after the starter relic (Burning Blood; the class's), in this order (every
    /// sampler; default none), with what
    /// their `onEquip` would do ([`equip_relic`]: energy, hand size, potion slots, counters,
    /// Necronomicon's curse).
    pub relics_extra: Vec<RelicId>,
    /// Potions in the first potion slots, in this order (every sampler; default none).
    pub potions: Vec<PotionId>,
    /// The next this many potion slots get a potion drawn per episode, uniformly over the ported
    /// potions in id order ([`potion_pool`]), from a stream of the env's own (default 0). With
    /// [`StsConfig::potions`] at most [`StsConfig::potion_slots`] (3, or 5 with Potion Belt).
    pub potions_random: u32,
    /// The episodes' content mode (DESIGN §7.8; protocol.md §4.3.1): `None` is exact content
    /// (the default); a mask starts every combat with `start_combat_in` under it (O9), which
    /// refuses a spec that holds masked-off content and filters the dungeon's card pools, so the
    /// random card generators (Infernal Blade, Dead Branch, Enchiridion, …) draw only allowed
    /// cards and a deck may hold them ([`StsConfig::parse_content`]: `masked:implemented` allows
    /// exactly what the engine ports). The oracle filters the same way, so a masked episode's
    /// export line replays in lockstep.
    pub content: Option<Box<ContentMask>>,
    /// The ascension level of every episode (one entry), or the levels one is drawn from per
    /// episode, uniformly over the entries (a repeated level weighs more), from a stream of the
    /// env's own ([`sampler::ascension_for`]). Default `[0]`. The spec carries the level
    /// (`CombatSpec::ascension`: the monsters' HP, damage and moves); the act-1 samplers also
    /// apply the run-start effects the game applies at that level ([`apply_ascension`]: A6 and
    /// A14 the starting HP, A10 Ascender's Bane, A11 one potion slot fewer); the Uniform sampler
    /// applies none of them. The level is public: `scalars.ascension` and `ep_stats.ascension`.
    /// The file sampler takes its levels from the file (this stays `[0]`).
    pub ascension: Vec<i32>,
    /// [`Sampler::File`]'s scenarios (required with it, refused otherwise): a loaded scenario
    /// file ([`Scenarios::load`], which checks every row once; [`StsConfig::validate`] and
    /// [`StsGame::new`] are O(1) in its size). Every episode plays one row as written, with the
    /// episode seed; the loadout knobs (`encounters`, `hp`, `max_hp`, `deck_extra`,
    /// `relics_extra`, `potions`, `potions_random`, a level other than `[0]`) are refused with it.
    pub scenarios: Option<Scenarios>,
    /// The Act-2 exam ([`exam`], 2026-10-06; act episodes from Act 1 only): `ACT_END` is not
    /// terminal, the run heals into an Act-2 elite fight built from its own state, and that
    /// fight's end ends the episode. `None` (the default): every episode, observation and export
    /// line is what it was without the field. Refused under [`Episode::Run`] (a run plays the
    /// real Act 2) and with a scenario file that holds a row past Act 1.
    pub exam: Option<ExamConfig>,
    /// The final act (docs/research/2026-10-07-act4-plan.md decision 1; act and run episodes
    /// only). `None`, the default, is the env's own default ([`StsConfig::plays_final_act`]): **on
    /// for act and run episodes** (the user's decision, notes/design.md "Heart runs by default",
    /// since track HEART-ROWS), off for combat episodes, which cannot play it; `Some(b)` sets it,
    /// and `Some(true)` with a combat episode is refused. On, a Neow start builds its run with
    /// `Settings.isFinalActAvailable` on (`dungeons::new_run_opts`), so the key hooks of Acts 1-3
    /// are live and a run holding the three keys plays on into Act 4, and its export line carries
    /// `run.final_act`. A row start (HL-ENG) plays its row's final act and keys
    /// (`CombatSpec::final_act`, set where the run's final act is set, so the row's act has a
    /// burning elite only without the emerald; an Act-4 row starts at TheEnding's rest site), and
    /// its export line's spec carries them: with `neow_fraction` < 1 the file sampler is required
    /// and every row must carry the final act ([`StsConfig::validate`], a heart file), and the
    /// Act-2 exam is refused, so a config whose starts cannot hold the keys (plain rows, the other
    /// samplers' starts, the exam) must say `Some(false)`. Off, a row's final act is dropped (the
    /// plain row's episode) and Act-4 rest-site rows are refused: every episode is the one the env
    /// played before the final act. The observation shows it (schema 1.16: `scalars` 48-52, the
    /// burning elite's EMERALD node, a chest's key link, TheEnding's map; `view`); a run episode
    /// holding the three keys at the Act-3 boss plays on through SpireHeart's door into Act 4 and
    /// ends at the Heart's death (`VICTORY` with `ep_stats.heart_killed` 1) or at a death; without
    /// them it ends at Act 3's VictoryRoom as before.
    pub final_act: Option<bool>,
}

impl Default for StsConfig {
    fn default() -> Self {
        StsConfig {
            character: PlayerClass::Ironclad,
            episode: Episode::Combat,
            neow_fraction: 0.0,
            neow_ascension: vec![0, 20],
            sampler: Sampler::Uniform,
            encounters: vec![EncounterId::Cultist, EncounterId::JawWorm],
            hp: None,
            max_hp: 80,
            debug_hand_dmg_hash: false,
            free_kill: false,
            gold_escrow: false,
            key_forfeit: false,
            auto_claim_potions: true,
            deck_select_no_potions: true,
            afterstate_nodes: true,
            match_game_auto: true,
            chest_auto: true,
            claims_auto: true,
            discard_only_for_waiting_potion: true,
            run_ends_at_kill: true,
            secret_portal_decline: true,
            deck_extra: Vec::new(),
            relics_extra: Vec::new(),
            potions: Vec::new(),
            potions_random: 0,
            content: None,
            ascension: vec![0],
            scenarios: None,
            exam: None,
            final_act: None,
        }
    }
}

/// The derived `Debug`'s text, field by field in declaration order, with `character` written
/// (first) only for another class than the Ironclad: `config_repr` and a crash repro's
/// `game_config` of every config that does not name the character keep their bytes. The
/// destructuring names every field without `..`, so a field added to the struct and not here
/// fails to compile.
impl fmt::Debug for StsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let StsConfig {
            character,
            episode,
            neow_fraction,
            neow_ascension,
            sampler,
            encounters,
            hp,
            max_hp,
            debug_hand_dmg_hash,
            free_kill,
            gold_escrow,
            key_forfeit,
            auto_claim_potions,
            deck_select_no_potions,
            afterstate_nodes,
            match_game_auto,
            chest_auto,
            claims_auto,
            discard_only_for_waiting_potion,
            run_ends_at_kill,
            secret_portal_decline,
            deck_extra,
            relics_extra,
            potions,
            potions_random,
            content,
            ascension,
            scenarios,
            exam,
            final_act,
        } = self;
        let mut d = f.debug_struct("StsConfig");
        if *character != PlayerClass::Ironclad {
            d.field("character", character);
        }
        d.field("episode", episode)
            .field("neow_fraction", neow_fraction)
            .field("neow_ascension", neow_ascension)
            .field("sampler", sampler)
            .field("encounters", encounters)
            .field("hp", hp)
            .field("max_hp", max_hp)
            .field("debug_hand_dmg_hash", debug_hand_dmg_hash)
            .field("free_kill", free_kill)
            .field("gold_escrow", gold_escrow)
            .field("key_forfeit", key_forfeit)
            .field("auto_claim_potions", auto_claim_potions)
            .field("deck_select_no_potions", deck_select_no_potions)
            .field("afterstate_nodes", afterstate_nodes)
            .field("match_game_auto", match_game_auto)
            .field("chest_auto", chest_auto)
            .field("claims_auto", claims_auto)
            .field(
                "discard_only_for_waiting_potion",
                discard_only_for_waiting_potion,
            )
            .field("run_ends_at_kill", run_ends_at_kill)
            .field("secret_portal_decline", secret_portal_decline)
            .field("deck_extra", deck_extra)
            .field("relics_extra", relics_extra)
            .field("potions", potions)
            .field("potions_random", potions_random)
            .field("content", content)
            .field("ascension", ascension)
            .field("scenarios", scenarios)
            .field("exam", exam)
            .field("final_act", final_act)
            .finish()
    }
}

/// The config names of the classes (`sts.character`), in `PlayerClass::ALL` order.
pub const CHARACTER_NAMES: [(&str, PlayerClass); 4] = [
    ("ironclad", PlayerClass::Ironclad),
    ("silent", PlayerClass::TheSilent),
    ("defect", PlayerClass::Defect),
    ("watcher", PlayerClass::Watcher),
];

/// Parses `sts.character` (and the Python tools' `character` arguments): one of
/// [`CHARACTER_NAMES`], exactly; anything else is refused with the list of names.
pub fn parse_character(name: &str) -> Result<PlayerClass, String> {
    CHARACTER_NAMES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|&(_, c)| c)
        .ok_or_else(|| {
            let have: Vec<&str> = CHARACTER_NAMES.iter().map(|(n, _)| *n).collect();
            format!("unknown character {name:?} (have: {})", have.join(", "))
        })
}

/// The config name of `class` ([`CHARACTER_NAMES`]).
pub fn character_name(class: PlayerClass) -> &'static str {
    CHARACTER_NAMES
        .iter()
        .find(|&&(_, c)| c == class)
        .map(|&(n, _)| n)
        .expect("every class has a config name")
}

/// How a refusal names `class`'s own things ("the Ironclad's pool", "the Silent's pool").
pub fn character_title(class: PlayerClass) -> &'static str {
    match class {
        PlayerClass::Ironclad => "Ironclad",
        PlayerClass::TheSilent => "Silent",
        PlayerClass::Defect => "Defect",
        PlayerClass::Watcher => "Watcher",
    }
}

/// The starter loadout of `class` against `encounter` in a monster room on Act 1 floor 1: what
/// `new <Class>()` and `initializeStarterDeck()` give a run at its start, read from the generated
/// character table (`PlayerClass::def()`, the engine's own source for `create_character`): the
/// deck in `getStartingDeck()` order, the starting relics, the starting HP as HP and max HP, the
/// gold, the energy and the hand size, with three empty potion slots and the spec's `character`.
/// The Ironclad's is `CombatSpec::ironclad_starter`, byte for byte (a test compares it with the
/// table's).
pub fn starter_spec(class: PlayerClass, seed: i64, encounter: EncounterId) -> CombatSpec {
    let mut spec = CombatSpec::ironclad_starter(seed, encounter);
    if class == PlayerClass::Ironclad {
        return spec;
    }
    let def = class.def();
    spec.deck.clear();
    spec.deck
        .extend(def.starting_deck.iter().map(|&id| DeckEntry {
            id,
            upgrades: 0,
            misc: 0,
        }));
    spec.relics.clear();
    spec.relics
        .extend(def.starting_relics.iter().map(|&id| RelicEntry {
            id,
            counter: None,
            used_up: None,
            grayscale: None,
            card: None,
        }));
    spec.hp = def.max_hp;
    spec.max_hp = def.max_hp;
    spec.gold = def.gold;
    spec.energy_master = def.energy;
    spec.master_hand_size = def.hand_size;
    spec.character = class;
    spec
}

/// The cards of `class`'s starter deck (`getStartingDeck()`): an act-1 sampler's Ascender's Bane
/// follows them ([`apply_ascension`]). The Ironclad's ten, the Silent's twelve, the Defect's and
/// the Watcher's ten.
pub fn starter_deck_len(class: PlayerClass) -> usize {
    class.def().starting_deck.len()
}

/// Most cards [`StsConfig::deck_extra`] may add for `class` (its starter deck plus these make
/// [`MAX_SPEC_DECK`]): [`MAX_DECK_EXTRA`] for the Ironclad, two fewer for the Silent.
pub fn max_deck_extra(class: PlayerClass) -> usize {
    MAX_SPEC_DECK - starter_deck_len(class)
}

/// The most cards a spec's deck may hold for the env (DESIGN §7.8's 64-card spec deck): the card
/// table has `CARD_ROWS - MAX_HAND` = 86 rows past the hand, and a grid select (Headbutt,
/// Exhume, Liquid Memories) needs one row per distinct card of the pile it shows, which a
/// 64-card deck fills to at most 64, leaving 22 rows for the distinct cards a combat generates.
/// A grid with more distinct cards than rows cannot be addressed (its excess picks are masked
/// out and counted in `obs_overflow`); the lockstep adapter refuses a longer spec deck.
pub const MAX_SPEC_DECK: usize = 64;
const _: () = assert!(MAX_SPEC_DECK + 22 <= CARD_ROWS - MAX_HAND);

/// Most cards [`StsConfig::deck_extra`] may add to the Ironclad's starter (its ten plus these
/// make [`MAX_SPEC_DECK`]); another class's is [`max_deck_extra`].
pub const MAX_DECK_EXTRA: usize = MAX_SPEC_DECK - STARTER_DECK;
/// Most relics [`StsConfig::relics_extra`] may add (32 with Burning Blood; a spec may hold
/// [`MAX_SPEC_RELICS`]).
pub const MAX_RELICS_EXTRA: usize = 31;
/// Most relics a spec the env plays may hold (DESIGN §7.8: 48), a scenario file's row: the
/// observation's relic rows, so a spec's relics are always shown in full. A long run holds
/// more than [`MAX_RELICS_EXTRA`] + 1 (33 at a Heart, 2026-10-28: Shovel, Calling Bell, Tiny
/// Chest, Matryoshka); live play has no cap, and the encoder counts relics past the rows in
/// `obs_overflow`.
pub const MAX_SPEC_RELICS: usize = crate::schema::RELIC_ROWS;
const _: () = assert!(MAX_RELICS_EXTRA < MAX_SPEC_RELICS);
/// Most upgrades a configured deck entry may ask for (`"Searing Blow+n"`, the one card that
/// upgrades without limit). The engine is literal for any count, but every reset runs `upgrade()`
/// once per upgrade per copy (the spec's `getCopy`, the combat start's stat-equivalent copy), so
/// `+2147483647` would take seconds per episode; a real run reaches about 15-20.
pub const MAX_DECK_UPGRADES: i32 = 100_000;
/// The Ironclad's potion slots at A0 (`CombatSpec::ironclad_starter`): [`StsConfig::potions`]
/// and [`StsConfig::potions_random`] fill at most these (one fewer from A11 under an act-1
/// sampler, [`StsConfig::potion_slots`]).
pub const POTION_SLOTS: usize = 3;
const _: () = assert!(
    POTION_SLOTS <= MAX_POTIONS,
    "the layout addresses every slot"
);

/// Most entries [`StsConfig::ascension`] may list.
pub const MAX_ASCENSION_LEVELS: usize = 64;

/// The decision cap of a run episode ([`Episode::Run`]) when the config names none (`sts-py`'s
/// config parser applies it; `EnvConfig::decision_cap`'s default, 6,000, is an act's): 3,000 for
/// the whole run. The cap counts the whole episode (agent and auto steps) and is a backstop
/// against loops, not a tuning of play; a capped run is a loss under `caps_lose` (the trainer's
/// default, which the evaluator follows from the config or the checkpoint). It was 18,000 from
/// 2026-10-06 (`RANDOM_PLAY_DECISION_CAP` below, the random-play sizing); the user lowered it
/// on 2026-10-12 after a game looping in the Heart fight ran to the old cap (14,741 agent decisions
/// plus auto steps) and cost an own-search evaluation hours at a batch of one. Measured on the
/// trained networks' games (ts_lra's final: 2,048 greedy and 1,536 searched A20 runs from Neow):
/// agent decisions p50 ~990, p99 ~1,600, the longest clean Heart kill 2,721 (its auto steps add
/// about a fifth), the one loop 14,741; so 3,000 applied steps cuts about one clean game in
/// 3,600 (counted as a loss, a marginal cost the user accepted) and every loop within minutes.
pub const RUN_DECISION_CAP: u32 = 3_000;

/// The decision cap of the random-play tools' run episodes (`sts-detcheck`, `sts-scenarios
/// episodes` and `sts-freekill-leak` under `--episode run`): the run cap of 2026-10-06, sized from
/// `sts_run::measure_run_caps` (256 Neow runs of random play under exact content, stall rule 20):
/// an Act 1 at the starter's HP ends within 195 steps (p99 121, every one a death); with the HP
/// refilled to 999 before every step, so every fight is played out, Act 1 takes p50 446, p99 865,
/// at most 1,375 steps (a third of the runs end at a fight's turn cap of 200), so three such acts
/// stay under a third of this cap, and TheEnding's four rooms add a few dozen decisions. Those
/// tools walk refilled-HP rows deep into Acts 3-4 for coverage, which [`RUN_DECISION_CAP`] would
/// cut; the trained networks' episodes keep the lower cap.
pub const RANDOM_PLAY_DECISION_CAP: u32 = 18_000;

/// The turn cap of a run episode's combats when the config names no `turn_cap` (`sts-py`'s config
/// parser applies it; `EnvConfig::turn_cap`'s default, 200, stays for everything else: act and
/// combat episodes, the determinism suites and the random-play tools, which build their config in
/// Rust). A combat past this many turns ends as a loss under `caps_lose` (outcome `TURN_CAP`). The
/// user set it on 2026-10-12 from the trained networks' play (ts_lra's final, 52,710 fights in
/// 2,048 greedy A20 runs from Neow): won fights take p50 5, p90 10, p99 17 turns, at most 69; 29 of
/// 52,207 wins ran past 30 turns (17 of them Act 3 boss kills), which is 1.6% of the winning runs
/// holding one such fight, a cost the user accepted on the reading that most of those fights had a
/// shorter path to victory the network can learn. Below it the stall rule (20 turns without a new
/// best) keeps its role; the revive fights (Awakened One, the 3 Darklings) end at the lower of
/// their own cap (50) and this one, always a loss (`EnvConfig::revive_turn_cap`); a stalemate the
/// stall rule misses (a lone Spiker at 1 HP with lethal Thorns against a player at full HP, found
/// in the macro search's rollouts at 175-188 turns) now ends within 30 turns.
pub const RUN_TURN_CAP: u32 = 30;

/// The cards of the Ironclad starter deck (`CombatSpec::ironclad_starter`), which an act-1
/// sampler's Ascender's Bane follows; another class's is [`starter_deck_len`].
const STARTER_DECK: usize = 10;

/// The run-start effects the game applies at `level` on Exordium's floor 1, applied to an act-1
/// sampler's spec `spec`, rebuilt from the level-free `base` (the starter loadout with the
/// config's extras, [`StsGame::spec_base`]) without allocating past `spec`'s capacity:
/// - A10: `player.masterDeck.addToTop(new AscendersBane())` (J:dungeons/AbstractDungeon.java:
///   2723-2726), so the Bane follows the starter's ten cards and precedes the cards a run gets
///   later (`deck_extra`, Necronomicon's curse); Du-Vu Doll counts it (a curse);
/// - A11: one potion slot fewer (the player's constructor, J:characters/AbstractPlayer.java:
///   188-190, before Potion Belt adds its two); the fixed potions keep the first slots;
/// - A6 and A14: the starting HP and max HP, the sampler's draw ([`sampler::starter_hp`]).
///
/// A5's heal and A1's map, A12 and later are not combat effects of floor 1 (A5 heals at the
/// next act's start; the rest are M3's run).
///
/// The starter's cards are those of `base`'s class ([`starter_deck_len`] of `base.character`:
/// the Ironclad's ten, the Silent's twelve).
pub fn apply_ascension(base: &CombatSpec, spec: &mut CombatSpec, level: i32) {
    let starter = starter_deck_len(base.character);
    spec.ascension = level;
    spec.deck.clear();
    spec.deck.extend_from_slice(&base.deck[..starter]);
    if level >= 10 {
        spec.deck.push(DeckEntry {
            id: CardId::AscendersBane,
            upgrades: 0,
            misc: 0,
        });
    }
    spec.deck.extend_from_slice(&base.deck[starter..]);
    spec.relics.clear();
    spec.relics.extend_from_slice(&base.relics);
    count_du_vu_curses(spec);
    spec.potion_slots = base.potion_slots - (level >= 11) as i32;
    spec.potions.clear();
    spec.potions
        .extend_from_slice(&base.potions[..spec.potion_slots as usize]);
}

/// Du-Vu Doll counts the master deck's curses at its `onEquip` and again at every later change
/// of the deck (`onMasterDeckChange`): the curses of the finished deck.
fn count_du_vu_curses(spec: &mut CombatSpec) {
    let curses = spec
        .deck
        .iter()
        .filter(|d| d.id.def().card_type == CardType::Curse)
        .count() as i32;
    for r in spec.relics.iter_mut() {
        if r.id == COUNTS_CURSES_RELIC {
            r.counter = Some(curses);
        }
    }
}

/// The relics whose `onEquip` is `energy.energyMaster++` (J:relics/BustedCrown.java and the
/// others; DESIGN §7.8 step 3).
pub const ENERGY_RELICS: [RelicId; 10] = [
    RelicId::BustedCrown,
    RelicId::CoffeeDripper,
    RelicId::CursedKey,
    RelicId::Ectoplasm,
    RelicId::FusionHammer,
    RelicId::MarkOfPain,
    RelicId::PhilosophersStone,
    RelicId::RunicDome,
    RelicId::Sozu,
    RelicId::VelvetChoker,
];

/// The bottled relics: their `onEquip` bottles a deck card the player picks. A spec can hold one
/// (`RelicEntry::card`), but a config's dealer ([`StsConfig::relics_extra`]) has no player to
/// pick it, so a config may not deal them.
pub const BOTTLED_RELICS: [RelicId; 3] = [
    RelicId::BottledFlame,
    RelicId::BottledLightning,
    RelicId::BottledTornado,
];

/// The relic whose `onEquip` is `masterHandSize += 2` (J:relics/SneckoEye.java:22).
pub const HAND_SIZE_PLUS_2_RELIC: RelicId = RelicId::SneckoEye;
/// The relic whose `onEquip` adds two potion slots (J:relics/PotionBelt.java).
pub const POTION_SLOTS_PLUS_2_RELIC: RelicId = RelicId::PotionBelt;
/// The relics whose `onEquip` sets their counter, and the value ([`equip_relic`]): Happy
/// Flower, Incense Burner and Sundial 0; Ancient Tea Set charged (-2).
pub const COUNTER_AT_EQUIP: [(RelicId, i32); 4] = [
    (RelicId::HappyFlower, 0),
    (RelicId::IncenseBurner, 0),
    (RelicId::Sundial, 0),
    (RelicId::AncientTeaSet, -2),
];
/// The relic whose `onEquip` adds a curse to the master deck, and the curse.
pub const CURSE_AT_EQUIP: (RelicId, CardId) = (RelicId::Necronomicon, CardId::Necronomicurse);
/// The relic whose counter is the master deck's curses ([`StsGame::spec_base`]).
pub const COUNTS_CURSES_RELIC: RelicId = RelicId::DuVuDoll;

/// What `onEquip` does for relic `id` that a combat can see, applied to `spec` (DESIGN §7.8 step
/// 3: a spec obtains its relics with `callOnEquip = false`, so the dealer states every effect;
/// `relics_extra` deals the relic as a run that picked it up would hold it):
/// - the ten [`ENERGY_RELICS`]: `energy_master` + 1;
/// - Snecko Eye: `master_hand_size` + 2 (J:relics/SneckoEye.java:22);
/// - Potion Belt: two more potion slots (J:relics/PotionBelt.java);
/// - Necronomicon: a Necronomicurse joins the master deck (J:relics/Necronomicon.java, its
///   `ShowCardAndObtainEffect`);
/// - Happy Flower, Incense Burner and Sundial: `counter = 0` (their `onEquip`; the constructor's
///   −1 would read as never counting);
/// - Ancient Tea Set: charged (`counter = -2`, J:relics/AncientTeaSet.java:57-68): a run charges
///   it at every rest site; uncharged it does nothing in combat, so a dealt one is a charged one;
/// - Du-Vu Doll's counter, the master deck's curses, is set once the deck is complete
///   ([`StsGame::spec_base`]).
///
/// Girya's lifts are the dump's constructor counter, 0 (its `onEquip` does nothing). Sacred Bark
/// needs nothing: its `onEquip` re-initialises the held potions' potency, and the engine derives
/// potency from `hasRelic` at every use (`potions::get_potency`). Max-HP and gold relics
/// (Strawberry, Pear, Mango, Waffle, Old Coin) are not ported, so a config cannot deal them yet;
/// the bottled relics are refused ([`BOTTLED_RELICS`]), and so are duplicates (no run holds a
/// relic twice, and the effects above would stack).
pub fn equip_relic(spec: &mut CombatSpec, id: RelicId) {
    if ENERGY_RELICS.contains(&id) {
        spec.energy_master += 1;
    }
    let counter = |spec: &mut CombatSpec, c: i32| {
        if let Some(r) = spec.relics.iter_mut().rev().find(|r| r.id == id) {
            r.counter = Some(c);
        }
    };
    if id == HAND_SIZE_PLUS_2_RELIC {
        spec.master_hand_size += 2;
    }
    if id == POTION_SLOTS_PLUS_2_RELIC {
        spec.potion_slots += 2;
        spec.potions.extend([None, None]);
    }
    if id == CURSE_AT_EQUIP.0 {
        spec.deck.push(DeckEntry {
            id: CURSE_AT_EQUIP.1,
            upgrades: 0,
            misc: 0,
        });
    }
    if let Some(&(_, c)) = COUNTER_AT_EQUIP.iter().find(|(r, _)| *r == id) {
        counter(spec, c);
    }
}

/// Salt of the random potions' stream (separate from every game stream and from the samplers').
pub const POTION_SALT: u64 = 0x706f_7469_6f6e_735f; // "potions_"

/// The potions [`StsConfig::potions_random`] draws from under `content`: `@implemented`'s
/// potions (`presets::implemented_potions`: the ported ones outside the quarantine and
/// `presets::NOOP_USE_POTIONS`), in id order, minus those a content mask turns off; the Attack,
/// Skill and Power potions among them, whose CARD_CHOICE the env maps since schema 1.3, and
/// Entropic Brew, which may obtain any of the Ironclad's 33 potions, and the Colorless Potion
/// (dealt since M3 track X: its use was a no-op before, docs/DEVIATIONS.md §7). A content
/// mask that turns a potion off keeps it out of this pool only: a brew still rolls it, since O9
/// filters no potion pool until M3 (`helpers::potion_helper::potions`, on both sides). As more
/// potions are ported, a seed's draws change.
///
/// Only the playing character's potions are drawn ([`potion_pool_for`]; this is the Ironclad's,
/// [`potion_pool_of`] over [`IRONCLAD_POTION_POOL`]): the other characters' potions, once
/// ported, are implemented but never an Ironclad's (`sts_potions::potion_pool_is_the_ironclads`).
pub fn potion_pool(content: Option<&ContentMask>) -> Vec<PotionId> {
    potion_pool_for(PlayerClass::Ironclad, content)
}

/// [`potion_pool`] of `class`: the implemented potions of its pool
/// (`PotionHelper.getPotions(class, false)`, the generated `ClassPools::potion_pool`), in id
/// order, less those `content` turns off.
pub fn potion_pool_for(class: PlayerClass, content: Option<&ContentMask>) -> Vec<PotionId> {
    potion_pool_of(class.pools().potion_pool, content)
}

/// The Ironclad's potion pool: `PotionHelper.getPotions(IRONCLAD, false)`
/// (J:helpers/PotionHelper.java), the generated `pools::POTION_POOL`, which is
/// `PlayerClass::Ironclad.pools().potion_pool` (a test).
pub const IRONCLAD_POTION_POOL: &[PotionId] = sts_engine::generated::pools::POTION_POOL;

/// The card ids of the vocabulary before the multi-character port (base 806b091c): every card
/// the Ironclad can hold is one of them. The port appended the other characters' ids after
/// these: their coloured cards, and 14 colourless cards no colour test can tell apart, the other
/// characters' temporary and option cards (Shiv, Miracle, Insight, Smite, Safety, Through
/// Violence, Expunger, Beta, Omega; Become Almighty, Fame and Fortune, Live Forever, Calm, Wrath:
/// `sts_potions::the_appended_colourless_cards_are_the_temp_and_option_cards`). Since the port's
/// step S9 [`class_card`] uses the bound for one purpose: a colourless card is any character's
/// only below it (no run's master deck holds a card made in combat or an option of a choice). It
/// guards a config door, not the observation, and outlived the switch (schema 2.0), which
/// removed the relic bound beside it (`PRE_PORT_RELIC_IDS`, 151: no door read it since S9;
/// [`class_relic`] asks the relic's library).
pub const PRE_PORT_CARD_IDS: usize = 133;
const _: () = assert!(PRE_PORT_CARD_IDS <= CardId::COUNT);

/// Whether `class` may hold card `id` (the config's `deck_extra`, the edits' `add_card`): its own
/// colour (`getCardColor()`), or a colorless card (statuses included) or a curse of the
/// card library, never another character's coloured card nor any character's temporary or option
/// card ([`PRE_PORT_CARD_IDS`]: they are colourless in the game and made in combat). No Prismatic
/// Shard in the env's scope. The doors check the port first (`is not ported`), then this.
pub fn class_card(class: PlayerClass, id: CardId) -> bool {
    let color = id.def().color;
    color == class.def().card_color
        || (matches!(color, CardColor::Colorless | CardColor::Curse)
            && id.index() < PRE_PORT_CARD_IDS)
}

/// Whether `class` may hold relic `id` dealt by `relics_extra`: a relic of the shared library,
/// of the class's own or of no library (Circlet, Red Circlet), as a run of the class reads them
/// (`dungeons::run_relic`; J:helpers/RelicLibrary.java:615-650); never another class's starter
/// or class relic.
pub fn class_relic(class: PlayerClass, id: RelicId) -> bool {
    sts_engine::dungeons::run_relic(class, id)
}

/// Whether potion `id` is in `class`'s potion pool (`PotionHelper.getPotions(class, false)`:
/// its three and the 30 shared ones): the config's `potions`, the Python `obtain_potion` and
/// the replay's `obtain_potion` op refuse the rest.
pub fn class_potion(class: PlayerClass, id: PotionId) -> bool {
    class.pools().potion_pool.contains(&id)
}

/// [`class_card`] of the Ironclad (the port's step S2's door, which S9 made the class's).
pub fn ironclad_card(id: CardId) -> bool {
    class_card(PlayerClass::Ironclad, id)
}

/// [`class_relic`] of the Ironclad.
pub fn ironclad_relic(id: RelicId) -> bool {
    class_relic(PlayerClass::Ironclad, id)
}

/// [`class_potion`] of the Ironclad.
pub fn ironclad_potion(id: PotionId) -> bool {
    class_potion(PlayerClass::Ironclad, id)
}

/// [`potion_pool`] for a character whose potion pool is `class_pool`: the implemented potions
/// in id order (not `class_pool`'s order), less those outside `class_pool` or turned off by
/// `content`.
pub fn potion_pool_of(class_pool: &[PotionId], content: Option<&ContentMask>) -> Vec<PotionId> {
    presets::implemented_potions()
        .into_iter()
        .filter(|p| class_pool.contains(p))
        .filter(|&p| content.is_none_or(|m| m.potion(p)))
        .collect()
}

/// `ep_stats.content_mask_id` of a content mode: 0 for exact content, else a nonzero 31-bit
/// digest of the mask's bytes (FNV-1a 64, low 31 bits, bit 0 set), which names the mask without
/// its 152 bytes. Not in the observation (schema 1.4): it is config, not game state.
pub fn content_mask_id(content: Option<&ContentMask>) -> i32 {
    match content {
        None => 0,
        Some(m) => (sts_engine::canonical::json::fnv1a64(m.bytes()) & 0x7fff_ffff) as i32 | 1,
    }
}

/// The ported cards that open an in-combat select (HAND_SELECT or GRID_SELECT), for
/// [`StsConfig::with_selects`]: Armaments (upgrade 1 of the hand), Headbutt (discard pile to the
/// top of the draw pile: a grid), Warcry (put 1 on the draw pile), True Grit+ (exhaust 1), Burning
/// Pact (exhaust 1), Exhume (exhaust pile to the hand: a grid, Exhumes set aside).
pub const SELECT_CARDS: [(CardId, i32); 6] = [
    (CardId::Armaments, 0),
    (CardId::Headbutt, 0),
    (CardId::Warcry, 0),
    (CardId::TrueGrit, 1),
    (CardId::BurningPact, 0),
    (CardId::Exhume, 0),
];

impl StsConfig {
    /// `self` playing `class` ([`StsConfig::character`]): the Uniform sampler's `max_hp`, when it
    /// is the default (the Ironclad's 80), becomes the class's starting HP (the Silent's 70);
    /// an explicit other value stays. The Python parser's rule (`sts.character` without
    /// `max_hp`); the Ironclad's config is `self` unchanged.
    pub fn with_character(self, class: PlayerClass) -> StsConfig {
        let default_hp = StsConfig::default().max_hp;
        StsConfig {
            character: class,
            max_hp: if self.max_hp == default_hp {
                class.def().max_hp
            } else {
                self.max_hp
            },
            ..self
        }
    }

    /// A config with the act-1 weak sampler at full HP.
    pub fn act1_starter_weak() -> StsConfig {
        StsConfig {
            sampler: Sampler::Act1StarterWeak { hp_min: 80 },
            ..StsConfig::default()
        }
    }

    /// `cfg` with the select cards ([`SELECT_CARDS`], twice each) and Gambling Chip (an
    /// any-number hand select on turn 1) added: the env's test and smoke preset for HAND_SELECT
    /// and GRID_SELECT. The training presets' content is unchanged.
    pub fn with_selects(cfg: StsConfig) -> StsConfig {
        let mut deck_extra = Vec::new();
        for _ in 0..2 {
            for (id, upgrades) in SELECT_CARDS {
                deck_extra.push(DeckEntry {
                    id,
                    upgrades,
                    misc: 0,
                });
            }
        }
        StsConfig {
            deck_extra,
            relics_extra: vec![RelicId::GamblingChip],
            ..cfg
        }
    }

    /// `cfg` with every potion slot filled by a random ported potion
    /// ([`StsConfig::potions_random`] = [`StsConfig::potion_slots`]: 3, or 5 when `cfg` deals
    /// Potion Belt, and one fewer when an act-1 sampler can draw A11 or higher, the fewest any
    /// episode has): the env's test and smoke preset for the potion verbs. The training presets'
    /// content is unchanged.
    pub fn with_potions(cfg: StsConfig) -> StsConfig {
        let slots = cfg.potion_slots().min(MAX_POTIONS) as u32;
        StsConfig {
            potions: Vec::new(),
            potions_random: slots,
            ..cfg
        }
    }

    /// The fewest potion slots an episode of the config has: the Ironclad's [`POTION_SLOTS`], 2
    /// more per Potion Belt dealt, and one fewer when an act-1 sampler can draw a level from A11
    /// ([`apply_ascension`]).
    pub fn potion_slots(&self) -> usize {
        let a11 = self.sampler != Sampler::Uniform && self.ascension.iter().any(|&a| a >= 11);
        self.most_potion_slots() - a11 as usize
    }

    /// The most potion slots an episode of the config has: the Ironclad's [`POTION_SLOTS`] and 2
    /// more per Potion Belt dealt.
    fn most_potion_slots(&self) -> usize {
        POTION_SLOTS
            + 2 * self
                .relics_extra
                .iter()
                .filter(|&&r| r == RelicId::PotionBelt)
                .count()
    }

    /// The config's distinct ascension levels, ascending.
    fn levels(&self) -> Vec<i32> {
        let mut v = self.ascension.clone();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Whether the episodes play the final act: [`StsConfig::final_act`] when set, else the env's
    /// default, on for act and run episodes and off for combat episodes.
    pub fn plays_final_act(&self) -> bool {
        self.final_act.unwrap_or(self.episode.plays_on())
    }

    /// How a refusal names the final act: set, or the default.
    fn final_act_said(&self) -> &'static str {
        if self.final_act.is_some() {
            "final_act"
        } else {
            "final_act (the env's default for act and run episodes)"
        }
    }

    /// Refuses configs no episode could start from.
    pub fn validate(&self) -> Result<(), String> {
        SamplerState::for_class(self.sampler, self.character)?;
        if !(0.0..=1.0).contains(&self.neow_fraction) || self.neow_fraction.is_nan() {
            return Err(format!("neow_fraction {} not in 0..=1", self.neow_fraction));
        }
        if self.neow_fraction > 0.0 && !self.episode.plays_on() {
            return Err(
                "neow_fraction applies to act and run episodes only (episode = \"act\" or \
                 \"run\")"
                    .into(),
            );
        }
        if self.final_act == Some(true) && !self.episode.plays_on() {
            return Err(
                "final_act applies to act and run episodes (episode = \"act\" or \"run\")".into(),
            );
        }
        // The key forfeit ends a run that can no longer reach the Heart: only a run episode plays
        // on to it (an act episode ends at its act's end, a combat episode at its fight's).
        if self.key_forfeit && self.episode != Episode::Run {
            return Err(
                "key_forfeit applies to run episodes only (episode = \"run\"): only a run plays \
                 on to the Heart"
                    .into(),
            );
        }
        if self.key_forfeit && !self.plays_final_act() {
            return Err(format!(
                "key_forfeit needs the final act (its keys): {} is off",
                self.final_act_said()
            ));
        }
        // Row starts under the final act (HL-ENG) need rows that carry it (`validate_file`); no
        // other sampler's start holds the keys.
        if self.plays_final_act()
            && self.neow_fraction < 1.0
            && !matches!(self.sampler, Sampler::File { .. })
        {
            return Err(format!(
                "{} with row starts (neow_fraction < 1) needs the file sampler and a heart file \
                 (a scenario file whose rows carry the final act, spec \"final_act\": e.g. \
                 2020-10-11-v4's train_a20_act23_heart.jsonl; the {} sampler's starts hold no \
                 keys); or neow_fraction 1, or final_act false",
                self.final_act_said(),
                self.sampler.name()
            ));
        }
        if let Some(x) = &self.exam {
            if self.episode != Episode::Act {
                return Err(format!(
                    "exam applies to act episodes only (episode = \"act\"; a {} episode {})",
                    self.episode.name(),
                    if self.episode == Episode::Run {
                        "plays the real Act 2"
                    } else {
                        "ends with its combat"
                    }
                ));
            }
            // The exam's fight is a combat scenario built from the run (`exam::exam_spec`), which
            // carries no final act: the keys and the flag would vanish from its observation.
            if self.plays_final_act() {
                return Err(format!(
                    "{} with exam: the exam's fight is a combat scenario without the final act \
                     (set final_act false)",
                    self.final_act_said()
                ));
            }
            // The exam follows Act 1's end: an act episode started past Act 1 would reach it at
            // a later act's end.
            if let Some(t) = &self.scenarios
                && t.max_act() > 1
            {
                return Err(format!(
                    "exam: {} holds rows of Act {} (the exam follows Act 1's end)",
                    t.path().display(),
                    t.max_act()
                ));
            }
            x.validate()?;
            // The exam's spec must pass the mask, which refuses an off encounter (the deck,
            // relics and potions are the run's, dealt under the same mask).
            if let Some(m) = self.content.as_deref()
                && let Some(e) = x.encounters.iter().find(|&&e| !m.encounter(e))
            {
                return Err(format!(
                    "exam: encounter {:?} is off under the content mask",
                    e.java_id()
                ));
            }
        }
        if self.neow_ascension.is_empty() || self.neow_ascension.len() > MAX_ASCENSION_LEVELS {
            return Err(format!(
                "neow_ascension lists {} levels (1..={MAX_ASCENSION_LEVELS})",
                self.neow_ascension.len()
            ));
        }
        if let Some(a) = self
            .neow_ascension
            .iter()
            .find(|a| !(0..=MAX_ASCENSION).contains(*a))
        {
            return Err(format!("neow_ascension {a} not in 0..={MAX_ASCENSION}"));
        }
        // An act or run episode builds its dungeon under the mask (`Game::new_run`): a mask that
        // cannot build and play Act 1 (the monster and boss lists, the pool rules: a reward,
        // shop, potion or event draw that would never end) is refused here, as the oracle
        // refuses it (`ContentMask::act1_closed`, `O9.act1Closed`). A later act the mask closes
        // ends a run there, UNIMPLEMENTED (`ContentMask::act_closed`, checked at the transition
        // on both sides), and refuses an act start of that act (`ContentMask::spec_refusal`).
        // The pool rules are the run's class's (`ContentMask::act1_closed_for`: its card and
        // potion pools, as `Game::new_run` checks them; the multi-character plumbing): the
        // config's class (`character`: every Neow start, every episode of the other samplers),
        // and under a scenario file each class its rows hold (an act start builds Act 1 for its
        // row's class, `ScenarioTable::kinds`), the config's first and its message as before.
        if self.episode.plays_on()
            && let Some(m) = self.content.as_deref()
        {
            if let Some(why) = m.act1_closed_for(self.character) {
                return Err(format!("content: {why}"));
            }
            if let Some(t) = &self.scenarios
                && let Some((c, why)) = t
                    .kinds()
                    .classes()
                    .filter(|&c| c != self.character)
                    .find_map(|c| m.act1_closed_for(c).map(|why| (c, why)))
            {
                return Err(format!(
                    "content: {why} (the {}'s rows of {})",
                    character_title(c),
                    t.path().display()
                ));
            }
        }
        // An act start of a later act builds the run's acts up to its own under the mask
        // (`dungeons::build_acts_through`): a scenario file with rows past Act 1 needs each of
        // those acts open (`ContentMask::act_closed`; `spec_refusal` refuses such a row, and
        // every start of it would fail). Past Act 1 the rules read no class
        // (`ContentMask::act_closed_for`), so the config's stands for every row's.
        if self.episode.plays_on()
            && let (Some(m), Some(t)) = (self.content.as_deref(), &self.scenarios)
            && let Some(why) = (2..=t.max_act()).find_map(|a| m.act_closed_for(a, self.character))
        {
            return Err(format!(
                "content: {why} ({} holds rows of Act {})",
                t.path().display(),
                t.max_act()
            ));
        }
        if let Sampler::File { .. } = self.sampler {
            return self.validate_file();
        }
        if self.scenarios.is_some() {
            return Err(format!(
                "scenarios apply to the file sampler only (the sampler is {})",
                self.sampler.name()
            ));
        }
        if self.ascension.is_empty() || self.ascension.len() > MAX_ASCENSION_LEVELS {
            return Err(format!(
                "ascension lists {} levels (1..={MAX_ASCENSION_LEVELS})",
                self.ascension.len()
            ));
        }
        if let Some(a) = self
            .ascension
            .iter()
            .find(|a| !(0..=MAX_ASCENSION).contains(*a))
        {
            return Err(format!("ascension {a} not in 0..={MAX_ASCENSION}"));
        }
        let class = self.character;
        let max_extra = max_deck_extra(class);
        if self.deck_extra.len() > max_extra {
            return Err(format!(
                "deck_extra has {} cards (at most {max_extra})",
                self.deck_extra.len()
            ));
        }
        for d in &self.deck_extra {
            if !abstract_card::is_implemented(d.id) {
                return Err(format!("card {:?} is not ported", d.id.java_id()));
            }
            if !class_card(class, d.id) {
                return Err(format!("card {:?} is another character's", d.id.java_id()));
            }
            if d.upgrades < 0 {
                return Err(format!("card {:?}: negative upgrades", d.id.java_id()));
            }
        }
        if self.relics_extra.len() > MAX_RELICS_EXTRA {
            return Err(format!(
                "relics_extra has {} relics (at most {MAX_RELICS_EXTRA})",
                self.relics_extra.len()
            ));
        }
        for r in &self.relics_extra {
            if !relics::is_implemented(*r) {
                return Err(format!("relic {:?} is not ported", r.java_id()));
            }
            if !class_relic(class, *r) {
                return Err(format!("relic {:?} is another character's", r.java_id()));
            }
        }
        // The class's starter relic (Burning Blood, Ring of the Snake, Cracked Core, Pure Water)
        // is held already.
        let starter_relics = class.def().starting_relics;
        for (i, r) in self.relics_extra.iter().enumerate() {
            if starter_relics.contains(r) || self.relics_extra[..i].contains(r) {
                return Err(format!(
                    "relic {:?} is dealt twice: no run holds a relic twice, and its onEquip \
                     effects would stack",
                    r.java_id()
                ));
            }
        }
        if let Some(r) = self
            .relics_extra
            .iter()
            .find(|r| BOTTLED_RELICS.contains(r))
        {
            return Err(format!(
                "relic {:?} bottles a card its onEquip lets the player pick, which a config's \
                 dealer cannot choose",
                r.java_id()
            ));
        }
        let most = self.most_potion_slots();
        if most > MAX_POTIONS {
            return Err(format!(
                "{most} potion slots (Potion Belt adds 2 each): the env layout addresses at most \
                 {MAX_POTIONS}"
            ));
        }
        let slots = self.potion_slots();
        if self.potions.len() + self.potions_random as usize > slots {
            return Err(format!(
                "potions ({}) and potions_random ({}) fill more than the {slots} potion slots{}",
                self.potions.len(),
                self.potions_random,
                if slots < most {
                    " (one fewer from A11)"
                } else {
                    ""
                }
            ));
        }
        for p in &self.potions {
            if !potions::is_implemented(*p) {
                return Err(format!("potion {:?} is not ported", p.java_id()));
            }
            if !class_potion(class, *p) {
                return Err(format!(
                    "potion {:?} is not in the {}'s pool",
                    p.java_id(),
                    character_title(class)
                ));
            }
        }
        if self.potions_random > 0 && potion_pool_for(class, self.content.as_deref()).is_empty() {
            return Err("potions_random: no potion is ported (and allowed)".into());
        }
        // Necronomicon's curse joins the deck_extra cards (`equip_relic`), and an act-1
        // sampler's Ascender's Bane the deck from A10 (`apply_ascension`).
        let base = StsGame::spec_base(self);
        // A start from the sampler's spec (every episode but a Neow start) plays the class's
        // starter loadout, which the engine refuses while a card or relic of it is a stub (the
        // Defect's and the Watcher's until their waves): refused here, so no reset panics.
        // Their episodes start at Neow (neow_fraction 1), whose run stops cleanly at its first
        // fight (`UNIMPLEMENTED`, the class named in the engine's error).
        if self.neow_fraction < 1.0 {
            let unported = base.deck[..starter_deck_len(class)]
                .iter()
                .map(|d| (d.id.java_id(), abstract_card::is_implemented(d.id), "card"))
                .chain(
                    class
                        .def()
                        .starting_relics
                        .iter()
                        .map(|&r| (r.java_id(), relics::is_implemented(r), "relic")),
                )
                .find(|&(_, ported, _)| !ported);
            if let Some((id, _, what)) = unported {
                return Err(format!(
                    "character {:?}: its starter {what} {id:?} is not ported (until it is, an \
                     episode of the class starts at Neow only: episode \"act\" or \"run\" with \
                     neow_fraction 1)",
                    character_name(class)
                ));
            }
        }
        let st = SamplerState::for_class(self.sampler, class)?;
        let pool: Vec<EncounterId> = st.pool().iter().map(|&(e, _)| e).collect();
        let encounters = if pool.is_empty() {
            &self.encounters[..]
        } else {
            &pool[..]
        };
        for level in self.levels() {
            let mut spec = base.clone();
            if self.sampler != Sampler::Uniform {
                apply_ascension(&base, &mut spec, level);
            }
            let deck = spec.deck.len();
            if deck > MAX_SPEC_DECK {
                return Err(format!(
                    "the deck holds {deck} cards with the dealt relics' and the ascension's (at \
                     most {MAX_SPEC_DECK})"
                ));
            }
            if let Some(m) = &self.content {
                // Every spec an episode can play must pass the mask: the starter loadout with the
                // extras, fixed potions and level effects, against each encounter the sampler can
                // draw.
                for &e in encounters {
                    spec.encounter = e;
                    if let Some(why) = m.spec_refusal(&spec) {
                        return Err(format!("content: {why}"));
                    }
                }
            }
        }
        if self.sampler != Sampler::Uniform {
            return Ok(());
        }
        if self.encounters.is_empty() {
            return Err("encounters must not be empty".into());
        }
        for e in &self.encounters {
            if !monster_helper::is_implemented(*e) {
                let have: Vec<&str> = presets::all_implemented_encounters()
                    .iter()
                    .map(|e| e.java_id())
                    .collect();
                return Err(format!(
                    "encounter {:?} is not ported (have: {})",
                    e.java_id(),
                    have.join(", ")
                ));
            }
        }
        let hp = self.hp.unwrap_or(self.max_hp);
        if !(1 <= hp && hp <= self.max_hp && self.max_hp <= MAX_HP_SUPPORTED) {
            return Err(format!(
                "need 1 <= hp <= max_hp <= {MAX_HP_SUPPORTED} (hp {hp}, max_hp {})",
                self.max_hp
            ));
        }
        Ok(())
    }

    /// [`Sampler::File`]'s part of [`StsConfig::validate`]: O(1) in the file's size (every row
    /// was checked when it was loaded; the content mask against the ids the table uses).
    fn validate_file(&self) -> Result<(), String> {
        let t = self
            .scenarios
            .as_ref()
            .ok_or("the file sampler needs scenarios (a scenario file)")?;
        let d = StsConfig::default();
        // (`max_hp` against the class's default: `with_character` set it to the class's starting
        // HP, so a `character` alone is refused as itself, not as `max_hp`.)
        let class_max_hp = StsConfig::default().with_character(self.character).max_hp;
        for (set, key) in [
            (self.encounters != d.encounters, "encounters"),
            (self.hp.is_some(), "hp"),
            (self.max_hp != class_max_hp, "max_hp"),
            (!self.deck_extra.is_empty(), "deck_extra"),
            (!self.relics_extra.is_empty(), "relics_extra"),
            (!self.potions.is_empty(), "potions"),
            (self.potions_random != 0, "potions_random"),
            (self.ascension != d.ascension, "ascension"),
            // Each row plays its spec's own `character` (`ScenarioTable::fill`).
            (self.character != d.character, "character"),
        ] {
            if set && key == "character" {
                return Err(format!(
                    "character does not apply to the file sampler, which plays each scenario's \
                     loadout and level as written: each row plays its spec's own character \
                     (absent: the Ironclad) and a Neow start the Ironclad; a {:?} run from Neow \
                     takes the default sampler with neow_fraction 1",
                    character_name(self.character)
                ));
            }
            if set {
                return Err(format!(
                    "{key} does not apply to the file sampler, which plays each scenario's \
                     loadout and level as written"
                ));
            }
        }
        if t.is_empty() {
            return Err(format!("{}: no scenarios", t.path().display()));
        }
        // The rows only some episodes can play (HL-ENG; `scenario::RowKinds`).
        let (k, path) = (t.kinds(), t.path().display());
        if k.act4_rest > 0 && !(self.episode.plays_on() && self.plays_final_act()) {
            return Err(format!(
                "{path}: {} Act-4 rest-site rows (TheEnding's first room: an act start under the \
                 final act) need an act or run episode with final_act",
                k.act4_rest
            ));
        }
        if k.act4_fight > 0 && self.episode.plays_on() {
            return Err(format!(
                "{path}: {} Act-4 fight rows: an act or run episode starts Act 4 only at \
                 TheEnding's rest site (room \"rest\"); play them as combat episodes",
                k.act4_fight
            ));
        }
        if self.plays_final_act() && self.neow_fraction < 1.0 && k.final_act < t.len() {
            return Err(format!(
                "{} with row starts (neow_fraction < 1): {path} has {} of {} rows without the \
                 final act (spec \"final_act\": the keys held at the row's start); use a heart \
                 file (every row carries it: e.g. 2020-10-11-v4's train_a20_act23_heart.jsonl \
                 and train_a20_act4.jsonl, `scenarios.py act-starts --final-act`), or final_act \
                 false, or neow_fraction 1",
                self.final_act_said(),
                t.len() - k.final_act,
                t.len()
            ));
        }
        match t.content_refusal(self.content.as_deref()) {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }

    /// Parses an encounter key (`"Jaw Worm"`, …).
    pub fn parse_encounter(name: &str) -> Result<EncounterId, String> {
        EncounterId::from_java_id(name).ok_or_else(|| format!("unknown encounter {name:?}"))
    }

    /// Parses a deck entry: a card's Java id (`"Armaments"`), upgraded once with a trailing
    /// `+` (`"True Grit+"`) or `n` times with `+n`, at most [`MAX_DECK_UPGRADES`].
    pub fn parse_card(name: &str) -> Result<DeckEntry, String> {
        let (id, upgrades) = match name.rsplit_once('+') {
            None => (name, 0),
            Some((id, "")) => (id, 1),
            Some((id, k)) => match k.parse::<i32>() {
                Ok(n) if n > MAX_DECK_UPGRADES && n.to_string() == k => {
                    return Err(format!(
                        "card {name:?}: upgrade count {n} above the maximum {MAX_DECK_UPGRADES}"
                    ));
                }
                Ok(n) if n >= 0 && n.to_string() == k => (id, n),
                _ => return Err(format!("card {name:?}: bad upgrade count {k:?}")),
            },
        };
        let id = CardId::from_java_id(id).ok_or_else(|| format!("unknown card {id:?}"))?;
        Ok(DeckEntry {
            id,
            upgrades,
            misc: 0,
        })
    }

    /// Parses a relic's Java id (`"Gambling Chip"`).
    pub fn parse_relic(name: &str) -> Result<RelicId, String> {
        RelicId::from_java_id(name).ok_or_else(|| format!("unknown relic {name:?}"))
    }

    /// Parses a potion's Java id (`"Fire Potion"`).
    pub fn parse_potion(name: &str) -> Result<PotionId, String> {
        PotionId::from_java_id(name).ok_or_else(|| format!("unknown potion {name:?}"))
    }

    /// Parses a content mode: `exact` (`None`), `masked:implemented` (what the engine ports now,
    /// `ContentMask::implemented`), `masked:all`, or `masked:<base64>` (a bitset as
    /// `ContentMask::to_base64` writes it), as `sts-diff --content` names them.
    pub fn parse_content(mode: &str) -> Result<Option<Box<ContentMask>>, String> {
        Ok(Some(Box::new(match mode {
            "exact" => return Ok(None),
            "masked:implemented" => ContentMask::implemented(),
            "masked:all" => ContentMask::all(),
            other => match other.strip_prefix("masked:") {
                Some(bits) => ContentMask::from_base64(bits).map_err(|e| e.to_string())?,
                None => {
                    return Err(format!(
                        "content {mode:?}: exact, masked:implemented, masked:all or \
                         masked:<base64 bitset>"
                    ));
                }
            },
        })))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// At an agent decision: COMBAT_TURN, HAND_SELECT, GRID_SELECT or CARD_CHOICE, or one of
    /// the out-of-combat kinds of the act and run episodes.
    At(DecisionKind),
    Over(Status),
}

/// The out-of-combat decision kinds (DESIGN §7.3: NEOW through CHEST, the act and run episodes'
/// screens; the trainer's macro kinds): where [`StsConfig::afterstate_nodes`] keeps a
/// single-legal decision for the agent. The four combat kinds and TERMINAL are not.
pub fn out_of_combat(kind: DecisionKind) -> bool {
    matches!(
        kind,
        DecisionKind::Neow
            | DecisionKind::Map
            | DecisionKind::Event
            | DecisionKind::MatchGame
            | DecisionKind::CombatReward
            | DecisionKind::CardReward
            | DecisionKind::BossRelic
            | DecisionKind::Shop
            | DecisionKind::Campfire
            | DecisionKind::DeckSelect
            | DecisionKind::Chest
    )
}

/// Match and Keep's pick under [`StsConfig::match_game_auto`] (module docs "Match and Keep by
/// rule"): the lowest board position whose card is face down, from `face_down`, the MATCH_GAME
/// decision's CHOOSE_OPTION rows (row `i` is the engine's `opt i`, card `i` of the board's group,
/// enabled while that card is face down: `GremlinMatchGame::special_legal`); `None` when no card
/// is face down (never at a decision). This is the rule "flip the two lowest positions still on
/// the board": every attempt starts with each card on the board face down (a miss turns both
/// back, J:events/shrines/GremlinMatchGame.java:237-238; a match takes both off the board and
/// keeps the rest in order, :230-231), so the attempt's first pick is the lowest position on
/// the board and its second the next one; a missed pair is picked again at every later attempt.
/// Public information alone: which positions are face down, never a card's identity.
pub fn match_game_pick(face_down: &[bool]) -> Option<usize> {
    face_down.iter().position(|&d| d)
}

/// The Secret Portal's leave button at its first page (module docs "The Secret Portal by rule"):
/// the CHOOSE_OPTION row of the engine's `opt 1`, the dialog's second button
/// (J:events/beyond/SecretPortal.java:27-28: OPTIONS[0] takes the portal, OPTIONS[1] leaves; the
/// event rows are the dialog's buttons in slot order). What [`EnvGame::forced_action`] clicks
/// under [`StsConfig::secret_portal_decline`].
pub const SECRET_PORTAL_LEAVE: u8 = 1;

impl Phase {
    fn live(self) -> bool {
        matches!(self, Phase::At(_))
    }
}

/// The public numbers an event delta is taken from, before a step.
#[derive(Clone, Copy, Debug, Default)]
struct Before {
    hp: i32,
    max_hp: i32,
    tally: sts_engine::game::Tally,
    /// The run state (the act episodes' `events` columns, schema 1.8): the floor and act, the
    /// gold, the master deck's size and total upgrades, the relics, the filled potion slots, and
    /// whether the room was in COMBAT.
    floor: i32,
    act: i32,
    gold: i32,
    deck: i32,
    upgrades: i32,
    relics: i32,
    potions: i32,
    in_combat: bool,
    /// The gold events' state (schema 1.24, [`gold_events`]): the player had escaped the room
    /// (`room.smoked`), every monster of the room's group had escaped, the thieves' summed
    /// escrow.
    smoked: bool,
    all_escaped: bool,
    escrow: i32,
}

/// The run-state numbers of `g` an event delta is taken from ([`Before`]).
fn run_numbers(g: &Game) -> (i32, i32, i32, i32) {
    let deck = &g.player.master_deck;
    let upgrades = deck.iter().map(|c| c.times_upgraded).sum();
    let potions = g.player.potions.iter().filter(|p| p.is_some()).count() as i32;
    (
        deck.len() as i32,
        upgrades,
        g.player.relics.len() as i32,
        potions,
    )
}

/// A monster before a step ([`monster_deltas`]): its handle, HP, the turns it has taken (public:
/// `know.turns_taken`), whether it had started dying, and whether it had started escaping
/// ([`gold_events`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonSnap {
    pub r: MonRef,
    pub hp: i32,
    pub turns: u32,
    pub dying: bool,
    pub escaping: bool,
}

impl MonSnap {
    pub fn of(m: &Monster) -> MonSnap {
        MonSnap {
            r: m.r,
            hp: m.c.hp,
            turns: m.know.turns_taken,
            dying: m.c.is_dying,
            escaping: m.c.is_escaping,
        }
    }
}

/// Whether every monster of the room's group has escaped, over a non-empty group: the engine's
/// `monster_group::have_monsters_escaped` (`haveMonstersEscaped()`,
/// J:monsters/MonsterGroup.java:123-131, true only when all have; a dead monster has not).
fn all_escaped(list: &[Monster]) -> bool {
    !list.is_empty() && list.iter().all(|m| m.escaped)
}

/// The thieves' summed escrow ([`view::thief_escrow`]).
fn escrow_total(list: &[Monster]) -> i32 {
    list.iter().filter_map(|m| view::thief_escrow(&m.ai)).sum()
}

/// A thief that took its escrow away: its escape began (`isEscaping`) and it was not dying (a
/// dying thief's `die()` had put its escrow in the room's rewards; EscapeAction does not check
/// it, J:actions/common/EscapeAction.java:13-21).
fn escaped_with_escrow(m: &Monster) -> bool {
    m.c.is_escaping && !m.c.is_dying
}

/// `events.room_gold_x100` (schema 1.24): 100 × the expected gold the room's own gold reward
/// would pay the player, rounded half up, from the room's class and the relics alone (no RNG
/// state): a MonsterRoom's `treasureRng.random(10, 20)` and a MonsterRoomElite's
/// `treasureRng.random(25, 35)` (J:rooms/AbstractRoom.java:328, 337; the engine's
/// `abstract_room::end_battle_block`), each of the eleven draws `x` as the GOLD item
/// `new RewardItem(x)` would pay it (`RewardItem::gold`: `x` plus Golden Idol's
/// `MathUtils.round(x * 0.25F)`, J:rewards/RewardItem.java:85-106; claimed as `goldAmt +
/// bonusGold`, :282-288), 0 under Ectoplasm (`gainGold` gains nothing,
/// J:characters/AbstractPlayer.java:799-801) and in every other room. No ascension scales either
/// room's gold (A13's three quarters are the boss's, J:rooms/AbstractRoom.java:296-298). A GOLD
/// item already in the room (an event fight's; never a hallway's or an elite's) is not merged in.
pub fn expected_room_gold_x100(g: &Game) -> i32 {
    use sts_engine::rewards::reward_item::RewardItem;
    if sts_engine::characters::abstract_player::has_relic(g, RelicId::Ectoplasm) {
        return 0;
    }
    let (lo, hi) = match g.room.class {
        RoomClass::MonsterRoom => (10, 20),
        RoomClass::MonsterRoomElite => (25, 35),
        _ => return 0,
    };
    let sum: i32 = (lo..=hi)
        .map(|x| {
            let it = RewardItem::gold(g, x);
            it.gold_amt + it.bonus_gold
        })
        .sum();
    let n = hi - lo + 1;
    // round(100 * sum / n), halves up.
    (200 * sum + n) / (2 * n)
}

/// The step's permanent gold events (schema 1.24, `sts.gold_escrow`, act and run episodes;
/// [`crate::schema::ev`]'s docs), from the state before the step (`b`, `snap`) and after it:
/// `escrow_lost` (each thief whose escape began in the step takes its escrow; the player's escape
/// forfeits every thief's escrow but the escaped ones', and in a mugged room the living ones'
/// alone; under Ectoplasm the step's rise of the summed escrow instead, a theft being final at
/// once), `room_gold_lost` and `room_gold_x100` (in a MonsterRoom the escape that leaves every
/// monster escaped, J:rooms/AbstractRoom.java:331; the player's escape from a MonsterRoom or a
/// MonsterRoomElite no thief has escaped from) and `combat_gold_gained` (the engine's
/// `Tally::gold_gained_combat`).
///
/// **A mugged room** (a thief's ESCAPE move sets `room.mugged`, J:monsters/exordium/Looter.java:122,
/// J:monsters/city/Mugger.java:124) shows its whole reward screen even after the player's escape:
/// `AbstractRoom.update` asks `mugged` before `smoked` (J:rooms/AbstractRoom.java:352-355; the
/// engine's `end_battle_block`), so its GOLD item (paid, since a living monster has not escaped)
/// and a dead thief's STOLEN_GOLD are claimed as after a won fight, and only the living thieves'
/// escrow is lost.
fn gold_events(g: &Game, b: &Before, snap: &[MonSnap], e: &mut [i32]) {
    let list = &g.mons.list[..];
    let player_escape = b.in_combat && !b.smoked && g.room.smoked;
    // The player's escape that shows the smoked screen: no reward at all.
    let smoked_screen = player_escape && !g.room.mugged;
    let mut lost = 0i32;
    if sts_engine::characters::abstract_player::has_relic(g, RelicId::Ectoplasm) {
        if b.in_combat {
            lost += (escrow_total(list) - b.escrow).max(0);
        }
    } else {
        for m in list {
            let Some(gold) = view::thief_escrow(&m.ai) else {
                continue;
            };
            let was = snap.iter().any(|s| s.r == m.r && s.escaping);
            if escaped_with_escrow(m) {
                if !was && b.in_combat {
                    lost += gold;
                }
            } else if smoked_screen || (player_escape && !m.c.is_dying && !m.c.is_dead) {
                // The smoked screen loses every escrow; a mugged room's screen pays a dead
                // thief's STOLEN_GOLD, so only a living thief's is lost.
                lost += gold;
            }
        }
    }
    e[ev::ESCROW_LOST] += lost;
    let room_lost = b.in_combat
        && match g.room.class {
            RoomClass::MonsterRoom => smoked_screen || (!b.all_escaped && all_escaped(list)),
            RoomClass::MonsterRoomElite => smoked_screen,
            _ => false,
        };
    if room_lost {
        e[ev::ROOM_GOLD_LOST] += 1;
        e[ev::ROOM_GOLD_X100] += expected_room_gold_x100(g);
    }
    e[ev::COMBAT_GOLD_GAINED] += (g.tally.gold_gained_combat - b.tally.gold_gained_combat) as i32;
}

/// The move by which a monster kills itself and gives its HP to two children (a slime's split),
/// and the children's classes. In M2 content only the large slimes and Slime Boss do it, with
/// SPLIT (3): the move queues `SuicideAction(this, false)` and then two `SpawnMonsterAction`s
/// whose children are built with the slime's `currentHealth` as their max HP
/// (J:monsters/exordium/AcidSlime_L.java:110-126, SpikeSlime_L.java:96-113,
/// SlimeBoss.java:122-132), and nothing between the move and the SuicideAction changes that HP.
/// The game's other SuicideAction users (ExplosivePower on the Exploder, FadingPower on the
/// Transient, and TheCollector, BronzeAutomaton and Reptomancer on their minions) are counted
/// by the HP the action took (`MonsterKnow::suicide_hp`; [`monster_deltas`]).
pub fn split_move(id: MonsterId) -> Option<(i8, [MonsterId; 2])> {
    let kids = match id {
        MonsterId::AcidSlimeL => [MonsterId::AcidSlimeM; 2],
        MonsterId::SpikeSlimeL => [MonsterId::SpikeSlimeM; 2],
        MonsterId::SlimeBoss => [MonsterId::SpikeSlimeL, MonsterId::AcidSlimeL],
        _ => return None,
    };
    let split = MOVES
        .iter()
        .find(|d| d.monster == id && d.name == "SPLIT")
        .map(|d| d.byte)
        .expect("the slimes' SPLIT move");
    Some((split, kids))
}

/// What a step did to the monsters: (`dmg_dealt`, `kills`), from the monsters before it
/// (`before`) and after it (`list`). A monster that is in both counts the HP it lost, clamped at
/// 0 (one that gained HP adds nothing and cancels no other monster's loss), and a kill if it
/// started dying (`isDying`, not `isDead`: at a decision R-DEATH has finalised every pending
/// death, so the two agree there, but a DEATH terminal returns before the release point,
/// protocol.md §6.3, so a monster that started dying in the step the player died is not dead
/// yet, and it is still the step's kill). Three exceptions, all decided from public state:
/// - **A slime's split** is neither a kill nor damage: a monster that started dying in a step in
///   which it took its turn with its [`split_move`] (its executed moves are public) died by its
///   own SuicideAction; only the HP it lost before the split counts, which is the HP above its
///   children's max HP.
/// - **Any other death by a SuicideAction** (an Exploder's explosion and a Transient's fade in
///   their own turn, a leader's minions at its death) is neither a kill nor damage either: only
///   the HP it lost before the action counts, the HP the action took being the monster's
///   `know.suicide_hp` (what its health bar showed).
/// - **A monster spawned in the step** (not in `before`) counts the HP it lost since it spawned
///   (it is built at full HP; up to the HP a SuicideAction took, if one did) and a kill if it is
///   dying by any other cause, so the HP a split gives its children is never damage.
pub fn monster_deltas(before: &[MonSnap], list: &[Monster]) -> (i32, i32) {
    let snap = |m: &Monster| before.iter().find(|b| b.r == m.r);
    // The children's classes if `m` split in the step (it started dying in a step in which it
    // took its turn with its split move).
    let split = |m: &Monster, b: &MonSnap| {
        let (mv, kids) = split_move(m.id)?;
        let now =
            !b.dying && m.c.is_dying && m.know.turns_taken > b.turns && m.know.last_moves[0] == mv;
        now.then_some(kids)
    };
    let (mut dealt, mut kills) = (0, 0);
    for m in list {
        // The HP a SuicideAction took, if one killed `m`.
        let suicide = (m.know.suicide_hp >= 0).then_some(m.know.suicide_hp);
        let Some(b) = snap(m) else {
            dealt += (m.c.max_hp - suicide.unwrap_or(m.c.hp)).max(0);
            kills += (m.c.is_dying && suicide.is_none()) as i32;
            continue;
        };
        if let Some(kids) = split(m, b) {
            // The slime's HP at the split: its children's max HP. At most one split per class
            // per step in Act 1 (no encounter holds two large slimes of a class), so the first
            // new monster of the children's class is its own child.
            debug_assert_eq!(
                list.iter()
                    .filter(|o| o.id == m.id && snap(o).is_some_and(|ob| split(o, ob).is_some()))
                    .count(),
                1,
                "two {:?} splits in one step",
                m.id
            );
            let h = list
                .iter()
                .find(|c| snap(c).is_none() && c.id == kids[0])
                .map(|c| c.c.max_hp);
            debug_assert!(h.is_some(), "a {:?} split without its children", m.id);
            dealt += (b.hp - h.unwrap_or(b.hp)).max(0);
            continue;
        }
        if let Some(hp) = suicide
            && !b.dying
            && m.c.is_dying
        {
            dealt += (b.hp - hp).max(0);
            continue;
        }
        kills += (!b.dying && m.c.is_dying) as i32;
        dealt += (b.hp - m.c.hp).max(0);
    }
    (dealt, kills)
}

/// The step's deltas of the monsters it removed from the room's list at a won combat's end
/// (`dmg_dealt`, `kills`): an image event's fight returns to its dialog inside the step that
/// ends it, and `enterImageFromCombat` empties the group (J:events/AbstractImageEvent.java:81-92:
/// Colosseum's reopen after its first fight), so [`monster_deltas`] no longer sees the monsters
/// the step killed. Each snapshot monster missing from `list` and not already dying died in the
/// step: the HP it had left is damage and it is a kill (no such fight holds a splitting slime
/// or a SuicideAction user, whose finer rules need the monster itself).
pub fn vanished_monsters(before: &[MonSnap], list: &[Monster]) -> (i32, i32) {
    let (mut dealt, mut kills) = (0, 0);
    for b in before {
        if b.dying || list.iter().any(|m| m.r == b.r) {
            continue;
        }
        dealt += b.hp.max(0);
        kills += 1;
    }
    (dealt, kills)
}

/// What the mask says about each potion slot: some USE_POTION of it is legal, its
/// DISCARD_POTION is legal (`potions.can_use_now`, `potions.can_discard`).
fn potion_flags(mask: &[u8; ACTION_COUNT]) -> ([bool; MAX_POTIONS], [bool; MAX_POTIONS]) {
    let mut use_ = [false; MAX_POTIONS];
    let mut discard = [false; MAX_POTIONS];
    for s in 0..MAX_POTIONS {
        let base = USE_POTION_BASE as usize + s * TARGETS_PER_SOURCE;
        use_[s] = mask[base..base + TARGETS_PER_SOURCE]
            .iter()
            .any(|&b| b != 0);
        discard[s] = mask[DISCARD_POTION_BASE as usize + s] != 0;
    }
    (use_, discard)
}

/// The free-kill words of a detector summary, its set (after the rule-off conditions) and its
/// exempt plays (the counter relics'; written only while the rule is on), the plays mapped to
/// PLAY slots through the decision's rows (a play the layout cannot address has no slot and is
/// dropped).
fn free_kill_words(
    rows: &Rows,
    s: &free_kill::Summary,
    set: &[Input],
    exempt: &[Input],
) -> FreeKillWords {
    let mut w = FreeKillWords::default();
    for &i in set {
        if let Some(a @ Action::Play { .. }) = mask::action_of_rows(rows, i) {
            w.set_play(a.index());
        }
    }
    if s.rule_off.is_none() {
        for &i in exempt {
            if let Some(a @ Action::Play { .. }) = mask::action_of_rows(rows, i) {
                w.set_exempt(a.index());
            }
        }
    }
    if s.end_turn_exempt {
        w.flags |= FREE_KILL_END_TURN_EXEMPT;
    }
    if s.rule_off.is_some() {
        w.flags |= FREE_KILL_RULE_OFF;
    }
    w
}

/// A probe's set ([`free_kill::Detector::raw`] after [`free_kill::Detector::probe`]) as packed
/// PLAY words, no flags.
fn probe_words(rows: &Rows, set: &[Input]) -> FreeKillWords {
    let mut w = FreeKillWords::default();
    for &i in set {
        if let Some(a @ Action::Play { .. }) = mask::action_of_rows(rows, i) {
            w.set_play(a.index());
        }
    }
    w
}

/// One real-game env slot.
pub struct StsGame {
    cfg: StsConfig,
    sampler: SamplerState,
    /// [`potion_pool`] (built once; [`StsConfig::potions_random`] draws from it).
    potion_pool: Vec<PotionId>,
    /// [`content_mask_id`] of the config's content mode.
    content_mask_id: i32,
    /// Every episode's spec before its seed: the starter loadout with the config's extras, at A0
    /// ([`StsGame::spec_base`]).
    base: CombatSpec,
    /// The episode's spec: `base`, and `reset` sets the seed, the level and its effects, the
    /// encounter, HP and the random potions; or a scenario file's row with the seed.
    spec: CombatSpec,
    /// `ep_stats.scenario`: the file row the episode plays plus one, 0 for the other samplers.
    scenario: i32,
    g: Game,
    phase: Phase,
    /// Legal inputs (as a set: in the rules' order, not the protocol's; `mask::mask_into`), mask,
    /// rows, hand playability and SELECT_CARD legality of the current decision (lazily).
    legal: Vec<Input>,
    mask: [u8; ACTION_COUNT],
    rows: Rows,
    playable: [bool; MAX_HAND],
    selectable: [bool; CARD_ROWS],
    /// Per potion slot: some USE_POTION is legal; DISCARD_POTION is legal.
    potion_use: [bool; MAX_POTIONS],
    potion_discard: [bool; MAX_POTIONS],
    /// Per option row: its CHOOSE_OPTION is legal (`options.enabled`).
    option_enabled: [bool; OPTION_ROWS],
    /// The grid's sorted keys (the mask's row mapping).
    grid_keys: Vec<(CardRow, u32)>,
    legal_fresh: bool,
    /// The golden test's bridge only ([`StsGame::override_next_input`]): the engine input the
    /// next applied action takes in place of its own.
    input_override: Option<Input>,
    /// The agent's skips in the current room ([`reopen`]), and the option rows whose reopen the
    /// current decision's mask leaves out because of them (bit `r` = CHOOSE_OPTION row `r`);
    /// whether it leaves out the deck grid's cancel (`skip`, [`reopen::noop_cancel`]).
    reopens: Reopens,
    masked_reopens: u32,
    masked_cancel: bool,
    /// Whether the current decision's mask leaves out the potion verbs
    /// ([`StsConfig::deck_select_no_potions`] at a DECK_SELECT that had some).
    masked_deck_potions: bool,
    /// Whether the current decision's mask leaves out the engine's legal discards
    /// ([`StsConfig::discard_only_for_waiting_potion`] where no potion waits).
    masked_discards: bool,
    /// Whether the chest's Proceed was left out of the current decision's mask
    /// ([`StsConfig::chest_auto`] off; [`StsGame::mask_chest`]).
    masked_chest: bool,
    /// Whether the current decision's mask holds the reward screen's next claim alone
    /// ([`StsConfig::claims_auto`] off; [`StsGame::mask_claims`]).
    masked_claims: bool,
    /// Every engine input applied this episode, in order.
    inputs: Vec<Input>,
    /// The episode started at Neow (`Game::new_run`; [`act::neow_start`]): its export line is a
    /// `run` line, and `ep_stats.encounter_id` is 0.
    neow_start: bool,
    /// Where the episode started (`ep_stats.start_act`, `start_floor`; schema 1.13): the spec's
    /// act and floor after the node rule, or act 1 and floor 0 for a Neow start.
    start_act: i32,
    start_floor: i32,
    /// HP lost this combat (the `hp_lost` events so far; reset when a combat starts).
    hp_lost_combat: i32,
    /// `GameActionManager.turn` at the latest decision (`endBattle`'s `am.clear()` resets the
    /// Java field to 1 in the step that wins the combat).
    turn: i32,
    /// The monsters before a step ([`monster_deltas`]).
    snap: Vec<MonSnap>,
    /// The Act-2 exam ([`exam`]; `StsConfig::exam`): whether `g` is the exam's fight; its spec
    /// (the second export line's); where its inputs start in `inputs` (0 in a pool copy, whose
    /// log starts empty); the drawn encounter and the HP and max HP the run carried into it
    /// (`ep_stats`, schema 1.12).
    in_exam: bool,
    exam_spec: CombatSpec,
    exam_split: usize,
    exam_encounter: Option<EncounterId>,
    exam_hp: i32,
    exam_max_hp: i32,
    /// The key forfeit's keys (schema 1.25, [`forfeit`]): `ep_stats.forfeit_keys` of the episode's
    /// FORFEIT end, 0 before it or without one.
    forfeit_keys: u8,
    enc: EncodeScratch,
    /// The refreshed card values of the current observation ([`refresh`]): per `encode`, never
    /// copied with the episode.
    fresh: refresh::Refreshed,
    guard: HandDmgGuard,
    /// The free-kill detector ([`StsConfig::free_kill`]; `None` with the flag off), its findings
    /// at the current decision packed as `scalars` 53-56 ([`FreeKillWords`]), and whether they
    /// are the current decision's (computed lazily, at `encode`).
    fk: Option<Box<free_kill::Detector>>,
    fk_words: FreeKillWords,
    fk_fresh: bool,
}

/// `scalars` 53-56 (schema 1.17): the free-kill set as packed PLAY-slot bits and the flags word
/// (`schema` column docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FreeKillWords {
    pub plays: [i32; 3],
    pub flags: i32,
    /// `scalars` 57-59 (schema 1.18): the plays exempt from the penalty, packed as `plays`.
    pub exempt: [i32; 3],
}

/// `free_kill_flags` bit 0: END TURN's exemption.
pub const FREE_KILL_END_TURN_EXEMPT: i32 = 1;
/// `free_kill_flags` bit 1: a rule-off condition holds (the set is empty).
pub const FREE_KILL_RULE_OFF: i32 = 2;

// The search's free-kill probe (track FK-3b; [`StsGame::free_kill_probe`]): its flags word, beside
// bits 0 and 1 above (END TURN's exemption is not reported by the probe).
/// The decision is a COMBAT_TURN.
pub const PROBE_AT_TURN: i32 = 4;
/// The prefilter let the detector run ([`free_kill::might_kill`]); the words are the set.
pub const PROBE_RAN: i32 = 8;
/// The policy's own play was judged first and is free: the words hold it alone.
pub const PROBE_FIRST_FREE: i32 = 16;
/// Audit: the words are the full detector's set whatever the prefilter said.
pub const PROBE_AUDIT: i32 = 32;
/// Audit: the probe (the prefilter having passed) disagreed with the full detector (a check: never).
pub const PROBE_MISMATCH: i32 = 64;
/// The probe's words per decision: three packed PLAY words, then the flags.
pub const PROBE_WORDS: usize = 4;

thread_local! {
    /// The search probe's detector, one per worker thread (warm after its first use: the pool's
    /// slots keep no detector of their own).
    static PROBE: std::cell::RefCell<Option<Box<free_kill::Detector>>> = const { std::cell::RefCell::new(None) };
}

impl FreeKillWords {
    /// Adds PLAY slot `slot` (1..=70) to the set.
    pub fn set_play(&mut self, slot: u16) {
        let k = slot as usize - PLAY_BASE as usize;
        self.plays[k / 28] |= 1 << (k % 28);
    }

    /// Whether PLAY slot `slot` is in the set.
    pub fn has_play(&self, slot: u16) -> bool {
        let k = slot as usize - PLAY_BASE as usize;
        self.plays[k / 28] & (1 << (k % 28)) != 0
    }

    /// Marks PLAY slot `slot` (1..=70) exempt from the penalty.
    pub fn set_exempt(&mut self, slot: u16) {
        let k = slot as usize - PLAY_BASE as usize;
        self.exempt[k / 28] |= 1 << (k % 28);
    }

    /// Whether PLAY slot `slot` is exempt from the penalty.
    pub fn has_exempt(&self, slot: u16) -> bool {
        let k = slot as usize - PLAY_BASE as usize;
        self.exempt[k / 28] & (1 << (k % 28)) != 0
    }
}

/// The free-kill detector's findings at a decision, for tools and tests ([`StsGame::free_kill`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FreeKillReport {
    /// The detector's summary: at a COMBAT_TURN, the rule-off condition, END TURN's exemption.
    pub summary: free_kill::Summary,
    /// The raw set (before the rule-off conditions), as engine inputs.
    pub raw: Vec<Input>,
    /// The set after the rule-off conditions, as PLAY slots.
    pub slots: Vec<u16>,
    /// The plays exempt from the penalty (the counter relics'; empty while the rule is off), as
    /// PLAY slots.
    pub exempt_slots: Vec<u16>,
    /// The words the env writes into `scalars` 53-59.
    pub words: FreeKillWords,
}

impl StsGame {
    /// The engine game (tests, diagnostics). The encoder never reads it except through
    /// [`PublicView`].
    pub fn game(&self) -> &Game {
        &self.g
    }

    /// Mutable engine game, for tests that perturb hidden state.
    pub fn game_mut(&mut self) -> &mut Game {
        self.legal_fresh = false;
        self.fk_fresh = false;
        &mut self.g
    }

    /// The `hand_dmg` guard (its check count).
    pub fn hand_dmg_guard(&self) -> &HandDmgGuard {
        &self.guard
    }

    /// The current episode's spec.
    pub fn spec(&self) -> &CombatSpec {
        &self.spec
    }

    /// Every engine input applied this episode, in order (auto-applied ones included); for a search
    /// pool copy, only the inputs since the copy (a pool copy starts its logs empty).
    pub fn inputs(&self) -> &[Input] {
        &self.inputs
    }

    /// The golden test's bridge only (the advisor, python/sts_bridge/advisor.py: a human plays the
    /// real game and the shadow follows): every flat action whose engine input the engine allows
    /// at the current decision, whatever the env's conventions mask (a reopened card reward, a
    /// grid's cancel, a potion's discard with nothing waiting), with that input. Empty once the
    /// episode is over.
    pub fn engine_actions(&mut self) -> Vec<(u16, Input)> {
        if !self.phase.live() {
            return Vec::new();
        }
        self.refresh_legal();
        (0..ACTION_COUNT as u16)
            .filter_map(|a| {
                let i = mask::input_of_rows(&self.rows, Action::decode(a)?)?;
                self.legal.contains(&i).then_some((a, i))
            })
            .collect()
    }

    /// The bridge only ([`Self::engine_actions`]): the next applied action takes `input` in place
    /// of its own input (a human's pick of another of several identical grid cards: the grid's
    /// rows hold one row a key, so the other copies have no action; the action recorded is the
    /// key's own, the input the human's). False, and nothing set, unless the engine allows
    /// `input` at the current decision and it is an input of the same kind as `a`'s own.
    pub fn override_next_input(&mut self, a: u16, input: Input) -> bool {
        if !self.phase.live() {
            return false;
        }
        self.refresh_legal();
        // An input of the same kind as `a`'s own: the action recorded (which the history and the
        // turn guards read) stays the move's verb.
        let own = Action::decode(a).and_then(|act| mask::input_of_rows(&self.rows, act));
        let open = self.legal.contains(&input)
            && own.is_some_and(|o| std::mem::discriminant(&o) == std::mem::discriminant(&input));
        if open {
            self.input_override = Some(input);
        }
        open
    }

    /// The bridge only ([`Self::engine_actions`]): opens flat action `a` in the current decision's
    /// mask when the engine allows its input, so that the next step takes it (the human's move in
    /// the real game). The mask is recomputed at the next decision as ever. False, and nothing
    /// changed, when the engine has no such input here.
    pub fn unmask(&mut self, a: u16) -> bool {
        let open = self.engine_actions().iter().any(|&(b, _)| b == a);
        if open {
            self.mask[a as usize] = 1;
        }
        open
    }

    /// Sets one RNG stream of the episode's game (the golden test's bridge resynchronises a
    /// stream from the real game after a frame-time hazard, python/sts_bridge). The observation
    /// holds no RNG state, so nothing else changes.
    pub fn set_rng(&mut self, stream: sts_engine::rng::Stream, r: sts_engine::rng::StsRandom) {
        *self.g.rng.get_mut(stream) = r;
    }

    /// The episode's game's RNG streams (the bridge checks them against its engine replica's).
    pub fn rng(&self) -> &sts_engine::rng::RngBundle {
        &self.g.rng
    }

    /// R-COURIER's draw count and overrides of the episode's game
    /// ([`sts_engine::draw::UnseededDraws`]; the bridge's Courier resync).
    pub fn unseeded(&self) -> &sts_engine::draw::UnseededDraws {
        &self.g.unseeded
    }

    /// Sets the overrides of R-COURIER's draws (`(n, k)`: draw `n` returns `k`;
    /// [`sts_engine::draw::UnseededDraws`]): the golden test's bridge only, which replays the
    /// episode's actions with the value the real game's unseeded Courier restock drew. Never
    /// set in training: empty, the game is unchanged. A draw already made is not redone.
    pub fn set_unseeded_overrides(&mut self, overrides: &[(u32, i32)]) {
        self.g.unseeded.overrides.clear();
        self.g.unseeded.overrides.extend_from_slice(overrides);
    }

    /// The cut of a fight's post-kill tail the episode's game holds
    /// ([`sts_engine::game::TailCut`]; the bridge's tail-cut resync).
    pub fn tail_cut(&self) -> sts_engine::game::TailCut {
        self.g.tail_cut
    }

    /// Arms (`Some(n)`: the next fight end's tail gets `n` more calls of the action manager's
    /// `update()`, then the pending deaths finalise with the queue still busy) or disarms the cut
    /// of a fight's post-kill tail ([`sts_engine::game::TailCut`]): the golden test's bridge
    /// only, which replays the episode's actions with the cut the real game's death timer made.
    /// Never set in training: unarmed, the game is unchanged.
    pub fn set_tail_cut(&mut self, updates: Option<u32>) {
        self.g.tail_cut.arm(updates);
    }

    /// The TERMINAL decision's outcome as the protocol names it (`"DEATH"`, `"COMBAT_WON"`,
    /// `"ACT_END"`, `"VICTORY"`), once the episode's game has ended; `None` while it runs or
    /// after a truncation.
    pub fn terminal_outcome(&self) -> Option<&'static str> {
        match self.phase {
            Phase::Over(Status::Terminated(Outcome::Death)) => {
                Some(sts_engine::Outcome::Death.protocol_name())
            }
            // An escape is the protocol's COMBAT_WON (the battle is over, the player alive).
            Phase::Over(Status::Terminated(Outcome::CombatWon | Outcome::Escaped)) => {
                Some(sts_engine::Outcome::CombatWon.protocol_name())
            }
            Phase::Over(Status::Terminated(Outcome::ActEnd)) => {
                Some(sts_engine::Outcome::ActEnd.protocol_name())
            }
            Phase::Over(Status::Terminated(Outcome::Victory)) => {
                Some(sts_engine::Outcome::Victory.protocol_name())
            }
            _ => None,
        }
    }

    /// The `new_run` start of a Neow episode (its export line's `run`), `None` for an episode
    /// started from a spec.
    pub fn run_start(&self) -> Option<RunStart> {
        self.neow_start.then_some(RunStart {
            seed: self.spec.seed,
            ascension: self.spec.ascension,
            survival: false,
            final_act: self.g.final_act.available,
            class: self.cfg.character,
        })
    }

    /// Whether the episode plays out of combat (an act or a run: `stop` is `act_end` or `none`):
    /// a scenario played on, or a Neow start; also in the act's exam ([`exam`]), whose game is a
    /// combat scenario. The run's deltas (`events`) are counted only then.
    pub fn plays_on(&self) -> bool {
        self.g.cfg.stop != Stop::CombatEnd || self.in_exam
    }

    /// The Act-2 exam's spec and where its inputs start in [`StsGame::inputs`], once the episode
    /// has entered the exam ([`exam`]); `None` before and without it.
    pub fn exam(&self) -> Option<(&CombatSpec, usize)> {
        self.in_exam.then_some((&self.exam_spec, self.exam_split))
    }

    /// The transition into the Act-2 exam at the act's `ACT_END` ([`exam`]): the next act's
    /// `dungeonTransitionSetup` on the live game (the heal), the exam's spec read from it, its
    /// fight started and settled to its first decision. The step's events gain the transition's
    /// honest deltas against the run at `ACT_END` (`hp_healed`, `floor_delta` 1, `act_delta` 1;
    /// the spec carries the deck, relics, potions and gold, though the room's entry may move one:
    /// Maw Bank's 12 gold, a `gold_delta`) and then the fight's start's
    /// against the new game (its own tallies and monsters: no delta is taken across the swap).
    /// A spec the engine refuses (a mask that lets the run hold what the spec may not) ends the
    /// episode UNIMPLEMENTED.
    fn start_exam(&mut self, e: &mut [i32]) -> Decision {
        let b = self.before();
        sts_engine::dungeons::abstract_dungeon::dungeon_transition_setup(&mut self.g);
        let x = self
            .cfg
            .exam
            .as_ref()
            .expect("start_exam needs the exam's config");
        // (The seed read: a mark of the world signature, `sts_engine::world`.)
        sts_engine::world::mark(&mut self.g, sts_engine::world::WorldRead::Seed);
        let encounter = exam::draw_encounter(&x.encounters, self.g.seed);
        exam::exam_spec(&self.g, encounter, &mut self.exam_spec);
        match start_combat_in(
            &self.exam_spec,
            self.cfg.content.as_deref(),
            TraceOpts::NONE,
        ) {
            Ok(mut g) => {
                // (The episode's marks go on in the game that takes its place: `sts_engine::world`.)
                g.world.add(&self.g.world);
                self.g = g;
            }
            Err(_) => {
                return Decision::Error(EngineError::Unimplemented(
                    "the Act-2 exam's spec was refused (StsGame::start_exam)",
                ));
            }
        }
        // The spec carries the run's deck, relics, potions and gold (`exam_spec` reads them from
        // the run after the transition, which changes none of them). The new game may differ
        // already: its room entry runs `onEnterRoom` (Maw Bank's 12 gold, as on the real floor
        // 18), so the deltas below are taken against it, honestly.
        debug_assert_eq!(
            {
                let x = &self.exam_spec;
                (
                    x.deck.len() as i32,
                    x.deck.iter().map(|d| d.upgrades).sum::<i32>(),
                    x.relics.len() as i32,
                    x.potions.iter().flatten().count() as i32,
                    x.gold,
                )
            },
            (b.deck, b.upgrades, b.relics, b.potions, b.gold),
            "the exam's spec carries the run's deck, relics, potions and gold"
        );
        let g = &self.g;
        let (deck, upgrades, relics, potions) = run_numbers(g);
        e[ev::FLOOR_DELTA] += g.floor_num - b.floor;
        e[ev::ACT_DELTA] += g.act_num - b.act;
        e[ev::GOLD_DELTA] += g.player.c.gold - b.gold;
        e[ev::CARDS_ADDED] += (deck - b.deck).max(0);
        e[ev::CARDS_REMOVED] += (b.deck - deck).max(0);
        e[ev::CARDS_UPGRADED] += (upgrades - b.upgrades).max(0);
        e[ev::RELICS_ADDED] += (relics - b.relics).max(0);
        e[ev::POTIONS_GAINED] += (potions - b.potions).max(0);
        e[ev::HP_LOST] += (b.hp - g.player.c.hp).max(0);
        e[ev::HP_HEALED] += (g.player.c.hp - b.hp).max(0);
        e[ev::MAX_HP_DELTA] += g.player.c.max_hp - b.max_hp;
        self.in_exam = true;
        self.exam_split = self.inputs.len();
        self.exam_encounter = Some(encounter);
        self.exam_hp = g.player.c.hp;
        self.exam_max_hp = g.player.c.max_hp;
        self.reopens = Reopens::NONE;
        self.hp_lost_combat = 0;
        let b = self.before();
        let d = run_until_decision(&mut self.g);
        self.events_since(&b, e);
        d
    }

    /// The Uniform sampler's encounter for an episode seed (M0's pick).
    pub fn encounter_for(cfg: &StsConfig, seed: u64) -> EncounterId {
        sampler::uniform_encounter(&cfg.encounters, seed)
    }

    /// The spec an episode seed plays under `cfg` (the sampler's draw on the starter loadout,
    /// with `deck_extra`, `relics_extra`, the potions and the ascension level added; or the file
    /// sampler's row with the seed).
    pub fn spec_for(cfg: &StsConfig, seed: u64) -> Result<CombatSpec, String> {
        let st = SamplerState::for_class(cfg.sampler, cfg.character)?;
        let base = Self::spec_base(cfg);
        let mut spec = base.clone();
        let pool = potion_pool_for(cfg.character, cfg.content.as_deref());
        Self::fill_spec(cfg, &st, &pool, &base, &mut spec, seed);
        Ok(spec)
    }

    /// The file row an episode seed plays under `cfg` (the file sampler only).
    pub fn scenario_for(cfg: &StsConfig, seed: u64) -> Option<usize> {
        match (cfg.sampler, &cfg.scenarios) {
            (Sampler::File { pick }, Some(t)) => Some(sampler::scenario_row(pick, seed, t.len())),
            _ => None,
        }
    }

    /// The starter loadout with `deck_extra`, `relics_extra` (and what their `onEquip` does:
    /// [`equip_relic`]) and the fixed potions, at A0: what every episode's spec shares before
    /// its level ([`apply_ascension`]).
    fn spec_base(cfg: &StsConfig) -> CombatSpec {
        let mut spec = starter_spec(cfg.character, 0, EncounterId::Cultist);
        // `apply_ascension` puts Ascender's Bane after exactly these cards (checked here, where
        // the base is built once, so a reset stays allocation-free).
        debug_assert_eq!(
            spec.deck.len(),
            starter_deck_len(cfg.character),
            "the class's starter deck"
        );
        spec.deck.extend_from_slice(&cfg.deck_extra);
        for &id in &cfg.relics_extra {
            spec.relics.push(RelicEntry {
                id,
                counter: None,
                used_up: None,
                grayscale: None,
                card: None,
            });
            equip_relic(&mut spec, id);
        }
        count_du_vu_curses(&mut spec);
        for (slot, &p) in cfg.potions.iter().enumerate() {
            spec.potions[slot] = Some(p);
        }
        spec
    }

    /// Sets the episode's seed-dependent fields of `spec`, a copy of `base` (allocation-free:
    /// the env's reset): the level and its effects, the random potions, the sampler's draw; under
    /// the file sampler, the row's every field (`spec` has the table's maxima as capacity) and
    /// the seed. Returns `ep_stats.scenario`: the row plus one, or 0.
    fn fill_spec(
        cfg: &StsConfig,
        st: &SamplerState,
        pool: &[PotionId],
        base: &CombatSpec,
        spec: &mut CombatSpec,
        seed: u64,
    ) -> i32 {
        if let (Sampler::File { pick }, Some(t)) = (st.sampler, &cfg.scenarios) {
            let row = sampler::scenario_row(pick, seed, t.len());
            t.fill(row, spec);
            spec.seed = seed as i64;
            // A row's final act (HL-ENG) plays only in an act or run episode under the final
            // act; any other episode plays the row without it, as before the field.
            if !(cfg.plays_final_act() && cfg.episode.plays_on()) {
                spec.final_act = None;
            }
            return row as i32 + 1;
        }
        spec.seed = seed as i64;
        // The level: its own stream, so it leaves the sampler's and the potions' draws alone.
        let level = sampler::ascension_for(&cfg.ascension, seed);
        if st.sampler == Sampler::Uniform {
            spec.ascension = level;
        } else {
            apply_ascension(base, spec, level);
        }
        // The random potions: their own stream, so they leave the sampler's draws alone.
        let mut r = crate::seed::SplitMix(crate::seed::splitmix64(seed ^ POTION_SALT));
        let first = cfg.potions.len();
        for slot in first..first + cfg.potions_random as usize {
            spec.potions[slot] = Some(pool[r.below(pool.len() as u64) as usize]);
        }
        match st.draw(seed, level) {
            Some(d) => {
                spec.encounter = d.encounter;
                spec.max_hp = d.max_hp;
                spec.hp = d.hp;
            }
            None => {
                spec.encounter = sampler::uniform_encounter(&cfg.encounters, seed);
                spec.max_hp = cfg.max_hp;
                spec.hp = cfg.hp.unwrap_or(cfg.max_hp);
            }
        }
        // The room a run meets the encounter in: an elite in a MonsterRoomElite (its
        // `eliteTrigger` relics fire), a boss in a MonsterRoomBoss, the rest (every M1 key) in a
        // MonsterRoom.
        spec.room = SpecRoom::of_encounter(spec.encounter);
        0
    }

    /// Recomputes the legal inputs, the mask, the rows, the hand's playability and the card
    /// rows' SELECT_CARD legality if the state changed since.
    fn refresh_legal(&mut self) {
        if self.legal_fresh {
            return;
        }
        let mut lap = Lap::start();
        self.rows = mask::mask_into(
            &self.g,
            &mut self.legal,
            &mut self.mask,
            &mut self.grid_keys,
        );
        (self.masked_reopens, self.masked_cancel) = self.mask_reopens();
        self.masked_deck_potions = self.mask_deck_potions();
        self.masked_discards = self.mask_discards();
        self.masked_chest = self.mask_chest();
        self.masked_claims = self.mask_claims();
        // playable_now[h]: some PLAY(h, ·) is legal in the mask.
        for h in 0..MAX_HAND {
            let base = PLAY_BASE as usize + h * TARGETS_PER_SOURCE;
            self.playable[h] = self.mask[base..base + TARGETS_PER_SOURCE]
                .iter()
                .any(|&b| b != 0);
        }
        for r in 0..CARD_ROWS {
            self.selectable[r] = self.mask[SELECT_CARD_BASE as usize + r] != 0;
        }
        for i in 0..OPTION_ROWS {
            self.option_enabled[i] = self.mask[CHOOSE_OPTION_BASE as usize + i] != 0;
        }
        (self.potion_use, self.potion_discard) = potion_flags(&self.mask);
        self.legal_fresh = true;
        lap.mark(Sec::Legal);
    }

    /// The refreshed card values of the observation ([`refresh`]): at a `live` decision in
    /// combat (play and select alike), the hand's and the piles' (the state writers' field);
    /// cleared elsewhere,
    /// where the view shows the cached fields. The game is left as found; debug builds check it
    /// with the `hand_dmg` guard ([`guard`]).
    fn refresh_cards(&mut self, live: bool) {
        self.fresh.clear();
        if !live || self.g.room.phase != RoomPhase::Combat {
            return;
        }
        let check = cfg!(debug_assertions) || self.cfg.debug_hand_dmg_hash;
        if check {
            self.guard.snapshot(&self.g, self.cfg.debug_hand_dmg_hash);
        }
        refresh::refresh(&mut self.g, &mut self.fresh);
        if check {
            self.guard.check(&self.g);
        }
    }

    /// The refreshed card values the last observation showed ([`refresh`]; tests).
    pub fn refreshed(&self) -> &refresh::Refreshed {
        &self.fresh
    }

    /// The free-kill words of the current decision ([`StsConfig::free_kill`]), computed once per
    /// decision: zero but at a COMBAT_TURN; with a rule-off condition only the flags (no play is
    /// cloned). Allocation-free once the detector's buffers are warm.
    fn refresh_fk(&mut self) {
        if self.fk_fresh {
            return;
        }
        self.fk_fresh = true;
        self.fk_words = FreeKillWords::default();
        if self.phase != Phase::At(DecisionKind::CombatTurn) {
            return;
        }
        if self.fk.is_none() {
            return;
        }
        self.refresh_legal();
        let det = self.fk.as_deref_mut().expect("checked");
        let s = det.compute(&self.g, true, false);
        self.fk_words = free_kill_words(&self.rows, &s, det.set(&s), &det.exempt);
    }

    /// The search's free-kill probe at the current decision (track FK-3b, whatever
    /// [`StsConfig::free_kill`] says; the search pool's lines): `out` (`PROBE_WORDS` ints) gets the
    /// free-kill set as packed PLAY words and the flags ([`PROBE_AT_TURN`], [`PROBE_RAN`],
    /// [`PROBE_FIRST_FREE`], [`FREE_KILL_RULE_OFF`]). At a COMBAT_TURN the prefilter
    /// ([`free_kill::might_kill`], on the hand's displayed damage) gates the detector; past it,
    /// [`free_kill::Detector::probe`] judges `policy` (an action index) first and, when free,
    /// alone. With `audit` the words are the full detector's set ([`free_kill::Detector::compute`])
    /// whatever the prefilter says, and [`PROBE_RAN`] and [`PROBE_FIRST_FREE`] still tell what the
    /// probe found ([`PROBE_MISMATCH`]: the probe's answer differs, a check). Nothing in the game moves: the
    /// plays are judged on clones, and `hand_dmg` restores the cards it computes on.
    pub fn free_kill_probe(&mut self, policy: i32, audit: bool, out: &mut [i32]) {
        out[..PROBE_WORDS].fill(0);
        if self.phase != Phase::At(DecisionKind::CombatTurn) {
            return;
        }
        self.refresh_legal();
        let mut dmg = [-1i16; MAX_HAND * MAX_MONSTERS];
        self.hand_dmg(&mut dmg);
        let mut max_dmg = [-1i32; MAX_HAND];
        for (h, m) in max_dmg.iter_mut().enumerate() {
            *m = dmg[h * MAX_MONSTERS..(h + 1) * MAX_MONSTERS]
                .iter()
                .map(|&d| d as i32)
                .max()
                .unwrap_or(-1);
        }
        let pass = free_kill::might_kill(&self.g, &max_dmg);
        let mut flags = PROBE_AT_TURN;
        if !pass && !audit {
            out[3] = flags;
            return;
        }
        if pass {
            flags |= PROBE_RAN;
        }
        let first = u16::try_from(policy)
            .ok()
            .and_then(Action::decode)
            .and_then(|a| mask::input_of_rows(&self.rows, a));
        let (g, rows) = (&self.g, &self.rows);
        let words = PROBE.with(|cell| {
            let mut cell = cell.borrow_mut();
            let det = cell.get_or_insert_with(|| Box::new(free_kill::Detector::new()));
            if audit {
                flags |= PROBE_AUDIT;
                let s = det.compute(g, true, false);
                let full = free_kill_words(rows, &s, det.set(&s), &[]);
                if pass {
                    let p = det.probe(g, first);
                    if p.first_free {
                        flags |= PROBE_FIRST_FREE;
                    }
                    let fast = probe_words(rows, &det.raw);
                    let same = if p.first_free {
                        fast.plays.iter().zip(full.plays).all(|(&f, w)| f & w == f)
                    } else {
                        fast.plays == full.plays
                    };
                    if !same || p.rule_off != (full.flags & FREE_KILL_RULE_OFF != 0) {
                        flags |= PROBE_MISMATCH;
                    }
                }
                full
            } else {
                let p = det.probe(g, first);
                if p.first_free {
                    flags |= PROBE_FIRST_FREE;
                }
                let mut w = probe_words(rows, &det.raw);
                if p.rule_off {
                    w.flags |= FREE_KILL_RULE_OFF;
                }
                w
            }
        });
        out[..3].copy_from_slice(&words.plays);
        out[3] = flags | (words.flags & FREE_KILL_RULE_OFF);
    }

    /// The free-kill detector's findings at the current decision (whatever
    /// [`StsConfig::free_kill`] says; tools and tests: allocates): the raw set as computed with
    /// the rule on, the set after the rule-off conditions as PLAY slots, and the words the env
    /// writes with the flag on.
    pub fn free_kill(&mut self) -> FreeKillReport {
        if !self.phase.live() {
            return FreeKillReport::default();
        }
        self.refresh_legal();
        let mut det = free_kill::Detector::new();
        let summary = det.compute(&self.g, false, false);
        let words = free_kill_words(&self.rows, &summary, det.set(&summary), &det.exempt);
        let to_slots = |plays: &[Input]| -> Vec<u16> {
            plays
                .iter()
                .filter_map(|&i| mask::action_of_rows(&self.rows, i).map(Action::index))
                .collect()
        };
        let slots = to_slots(det.set(&summary));
        let exempt_slots = if summary.rule_off.is_none() {
            to_slots(&det.exempt)
        } else {
            Vec::new()
        };
        FreeKillReport {
            summary,
            raw: det.raw.clone(),
            slots,
            exempt_slots,
            words,
        }
    }

    /// The reopen convention ([`reopen`]) on the fresh mask: clears the CHOOSE_OPTION rows of
    /// the reopens the room's skips make useless, of the other no-op options (a shop potion
    /// under Sozu) and of the unsupported path (the shop's purge under a reward screen with items
    /// left, [`reopen::unsupported_rows`]), and the deck grid's useless cancel (SKIP),
    /// unless nothing but potion verbs would be left (never stranding the agent); returns the
    /// rows and whether SKIP was cleared.
    fn mask_reopens(&mut self) -> (u32, bool) {
        let Phase::At(kind) = self.phase else {
            return (0, false);
        };
        let mut rows = self.reopens.rows(&self.g, kind)
            | reopen::noop_rows(&self.g, &self.rows, kind)
            | reopen::unsupported_rows(&self.g, &self.rows, kind);
        for r in 0..OPTION_ROWS {
            if self.mask[CHOOSE_OPTION_BASE as usize + r] == 0 {
                rows &= !(1 << r);
            }
        }
        let cancel = self.mask[SKIP as usize] != 0 && reopen::noop_cancel(&self.g, kind);
        if rows == 0 && !cancel {
            return (0, false);
        }
        let masked = |a: usize| {
            (cancel && a == SKIP as usize)
                || (CHOOSE_OPTION_BASE as usize..CHOOSE_OPTION_BASE as usize + OPTION_ROWS)
                    .contains(&a)
                    && rows & 1 << (a - CHOOSE_OPTION_BASE as usize) != 0
        };
        if !(0..ACTION_COUNT).any(|a| self.mask[a] != 0 && !IS_POTION_VERB[a] && !masked(a)) {
            return (0, false);
        }
        for r in 0..OPTION_ROWS {
            if rows & 1 << r != 0 {
                self.mask[CHOOSE_OPTION_BASE as usize + r] = 0;
            }
        }
        if cancel {
            self.mask[SKIP as usize] = 0;
        }
        (rows, cancel)
    }

    /// The option rows the reopen convention ([`reopen`]) leaves out of the current decision's
    /// mask, its reopens, other no-op options and the unsupported path's purge (bit `r` =
    /// CHOOSE_OPTION row `r`, the engine's
    /// legal `opt r`): the mask is the
    /// engine's legal set ([`mask::mask_into`]) minus exactly these rows and, if
    /// [`StsGame::masked_cancel`], SKIP.
    pub fn masked_reopens(&mut self) -> u32 {
        if !self.phase.live() {
            return 0;
        }
        self.refresh_legal();
        self.masked_reopens
    }

    /// Whether the current decision's mask leaves out the engine's legal SKIP as one of the deck
    /// grid's useless cancels ([`reopen::noop_cancel`]).
    pub fn masked_cancel(&mut self) -> bool {
        if !self.phase.live() {
            return false;
        }
        self.refresh_legal();
        self.masked_cancel
    }

    /// The potion verbs left out of the current decision's mask under
    /// [`StsConfig::deck_select_no_potions`] (module docs "No potion verbs at DECK_SELECT"): at a
    /// DECK_SELECT every legal USE_POTION and DISCARD_POTION, provided some other legal action
    /// stays (a grid always has a pick, a confirm or a skip; the guard is the reopen rule's).
    /// Returns whether any was masked. Off, or at any other decision kind: the mask of before.
    fn mask_deck_potions(&mut self) -> bool {
        if !self.cfg.deck_select_no_potions || self.phase != Phase::At(DecisionKind::DeckSelect) {
            return false;
        }
        if !(0..ACTION_COUNT).any(|a| self.mask[a] != 0 && !IS_POTION_VERB[a]) {
            return false;
        }
        let mut masked = false;
        for (m, &potion) in self.mask.iter_mut().zip(IS_POTION_VERB.iter()) {
            if potion && *m != 0 {
                *m = 0;
                masked = true;
            }
        }
        masked
    }

    /// Whether the current decision's mask leaves out the engine's legal potion verbs
    /// ([`StsConfig::deck_select_no_potions`] at a DECK_SELECT that had some).
    pub fn masked_deck_potions(&mut self) -> bool {
        if !self.phase.live() {
            return false;
        }
        self.refresh_legal();
        self.masked_deck_potions
    }

    /// Whether the env's rule opens the chest of the current CHEST decision ([`EnvGame::forced_action`]
    /// under [`StsConfig::chest_auto`]): the open is enabled, the chest is not the boss chest
    /// closed again by a boss relic `skip`, and it is the boss chest or there is no Cursed Key.
    /// Reads the mask's option rows as [`mask::mask_into`] left them (the reopen convention masks
    /// the reopen itself). False at any other decision.
    fn chest_rule_opens(&self) -> bool {
        if self.phase != Phase::At(DecisionKind::Chest) {
            return false;
        }
        let g = &self.g;
        let boss = g.room.class == RoomClass::TreasureRoomBoss;
        self.mask[CHOOSE_OPTION_BASE as usize] != 0
            && !self.reopens.boss_relics_skipped(g)
            && (boss || !sts_engine::characters::abstract_player::has_relic(g, RelicId::CursedKey))
    }

    /// The chest's Proceed left out of the mask with [`StsConfig::chest_auto`] off, where the
    /// rule would have opened the chest ([`Self::chest_rule_opens`]): the open is then the
    /// decision's one action. Runs on the mask after the reopens' (a masked reopen is no open).
    /// Returns whether it was masked. On: the mask of before (the env opens the chest itself).
    fn mask_chest(&mut self) -> bool {
        if self.cfg.chest_auto || self.mask[CONFIRM as usize] == 0 || !self.chest_rule_opens() {
            return false;
        }
        self.mask[CONFIRM as usize] = 0;
        true
    }

    /// Whether the current decision's mask leaves out the chest's Proceed
    /// ([`StsConfig::chest_auto`] off, at a chest the rule would open).
    pub fn masked_chest(&mut self) -> bool {
        if !self.phase.live() {
            return false;
        }
        self.refresh_legal();
        self.masked_chest
    }

    /// The item the env's rule claims at the current COMBAT_REWARD decision
    /// ([`EnvGame::forced_action`] under [`StsConfig::claims_auto`]): the first gold item, else
    /// with [`StsConfig::auto_claim_potions`] the first claimable potion; `None` where the rule
    /// claims nothing and at any other decision. Reads the mask's option rows as
    /// [`mask::mask_into`] and the conventions before this one left them.
    fn claim_rule_item(&self) -> Option<usize> {
        if self.phase != Phase::At(DecisionKind::CombatReward) {
            return None;
        }
        let items = &self.g.ui.combat_reward.rewards;
        let enabled = |i: usize| i < OPTION_ROWS && self.mask[CHOOSE_OPTION_BASE as usize + i] != 0;
        let gold = items
            .iter()
            .position(|it| matches!(it.ty, RewardType::Gold | RewardType::StolenGold))
            .filter(|&i| enabled(i));
        let potion = || {
            self.cfg
                .auto_claim_potions
                .then(|| {
                    items
                        .iter()
                        .enumerate()
                        .position(|(i, it)| it.ty == RewardType::Potion && enabled(i))
                })
                .flatten()
        };
        gold.or_else(potion)
    }

    /// With [`StsConfig::claims_auto`] off, where the rule would have claimed an item of the
    /// reward screen ([`Self::claim_rule_item`]): every other action left out of the mask, so
    /// the claim is the decision's one action. Runs on the mask after the other conventions.
    /// Returns whether the rule applies there. On: the mask of before (the env claims itself).
    fn mask_claims(&mut self) -> bool {
        if self.cfg.claims_auto {
            return false;
        }
        let Some(i) = self.claim_rule_item() else {
            return false;
        };
        let keep = CHOOSE_OPTION_BASE as usize + i;
        for (a, m) in self.mask.iter_mut().enumerate() {
            if a != keep {
                *m = 0;
            }
        }
        true
    }

    /// Whether the current decision's mask holds a reward screen's claim alone
    /// ([`StsConfig::claims_auto`] off, at an item the rule would claim).
    pub fn masked_claims(&mut self) -> bool {
        if !self.phase.live() {
            return false;
        }
        self.refresh_legal();
        self.masked_claims
    }

    /// The discards left out of the current decision's mask under
    /// [`StsConfig::discard_only_for_waiting_potion`] (module docs "Discards only for a waiting
    /// potion"): every legal DISCARD_POTION unless [`Self::discard_can_pay`], provided some other
    /// legal action stays (the reopen rule's guard; every decision has one today). Runs on the
    /// mask after the deck grid's potion mask (where that one acted nothing is left to do).
    /// Returns whether any was masked. Off: the mask of before.
    fn mask_discards(&mut self) -> bool {
        if !self.cfg.discard_only_for_waiting_potion {
            return false;
        }
        let discards = DISCARD_POTION_BASE as usize..DISCARD_POTION_BASE as usize + MAX_POTIONS;
        if self.mask[discards.clone()].iter().all(|&b| b == 0)
            || self.discard_pays(true, Some(&self.legal))
        {
            return false;
        }
        if !(0..ACTION_COUNT).any(|a| self.mask[a] != 0 && !discards.contains(&a)) {
            return false;
        }
        self.mask[discards].fill(0);
        true
    }

    /// Whether the current decision's mask leaves out the engine's legal discards
    /// ([`StsConfig::discard_only_for_waiting_potion`] where no discard can pay).
    pub fn masked_discards(&mut self) -> bool {
        if !self.phase.live() {
            return false;
        }
        self.refresh_legal();
        self.masked_discards
    }

    /// Whether a discard at the current decision can pay (module docs "Discards only for a
    /// waiting potion"; the rule of [`StsConfig::discard_only_for_waiting_potion`]): every potion
    /// slot full (Potion Belt's two included), no Sozu, and an obtainable potion waiting here
    /// ([`Self::potion_waits`] with Knowing Skull's ask screen; in combat a playable Alchemize).
    /// Reads the engine game alone (no mask), so a probe of a state answers without a
    /// decision's mask (the engine's legal set the decision's when current, else listed afresh).
    pub fn discard_can_pay(&self) -> bool {
        self.discard_pays(true, self.legal_fresh.then_some(&self.legal))
    }

    /// The rule's one predicate, which the mask ([`Self::mask_discards`]), the probe
    /// ([`Self::discard_can_pay`]) and the single-legal count ([`EnvGame::discard_potion_counts`])
    /// share: [`Self::slots_full_no_sozu`] first (a read of the slots and the relics), then
    /// [`Self::potion_waits`], whose combat clause scans the hand (at most ten cards) only then.
    /// `legal` is the engine's legal set of the current decision, `None` where it is not current.
    fn discard_pays(&self, knowing_skull: bool, legal: Option<&[Input]>) -> bool {
        self.slots_full_no_sozu() && self.potion_waits(knowing_skull, legal)
    }

    /// Whether the engine's legal set plays a card with id `Venomology` (Alchemize, the
    /// Silent's: `use` queues `ObtainPotionAction(returnRandomPotion(true))`,
    /// J:cards/green/Alchemize.java:32-34, whose `obtainPotion` drops the potion at full slots,
    /// J:characters/AbstractPlayer.java:2434-2455) from the hand now. The hand is scanned first
    /// (no run the env deals to an Ironclad holds the card: the scan ends there); the playability is the legal
    /// set's (`legal`, the decision's; listed afresh where `None`), never a rule rebuilt here.
    fn alchemize_playable(&self, legal: Option<&[Input]>) -> bool {
        let g = &self.g;
        let alchemize = |h: usize| {
            g.player
                .hand
                .get(h)
                .is_some_and(|&c| g.cards[c].id == CardId::Venomology)
        };
        if !(0..g.player.hand.len()).any(alchemize) {
            return false;
        }
        let plays = |l: &[Input]| {
            l.iter()
                .any(|i| matches!(*i, Input::Play { hand, .. } if alchemize(hand)))
        };
        match legal {
            Some(l) => plays(l),
            None => {
                let mut l = Vec::new();
                input::legal_inputs_unsorted_into(g, &mut l);
                plays(&l)
            }
        }
    }

    /// Whether the current state is a done boss room whose Proceed ends the run (module docs "A
    /// run-ending kill is terminal"; the rule of [`StsConfig::run_ends_at_kill`]): the room a
    /// `MonsterRoomBoss` in its COMPLETE phase with the Proceed button shown (the MAP decision of
    /// one legal action the kill left; `settle::d_screens`), and the click's target the run's
    /// end by `ProceedButton.update`'s dispatch (J:ui/buttons/ProceedButton.java:101-112,
    /// `ui::proceed_button::update`): in Act 4 the TrueVictoryRoom (the Heart's room's Proceed);
    /// in Act 3 the VictoryRoom when it ends the run there (no final act, or the three keys not
    /// held: `FinalAct::door_opens` false, `rooms::victory_room::on_player_entry`), and not A20's
    /// first boss's Proceed into the second fight (`goToDoubleBoss`: the boss list still holds
    /// two). Acts 1-2's boss rooms open a reward screen (a decision), never this. Reads the engine
    /// game alone (no mask), so a probe of a state answers without a decision's mask.
    pub fn run_ending_proceed(&self) -> bool {
        let g = &self.g;
        if g.room.class != RoomClass::MonsterRoomBoss
            || g.room.phase != RoomPhase::Complete
            || g.ui.proceed.hidden
        {
            return false;
        }
        match g.act_num {
            4 => true,
            3 => !(g.ascension_level >= 20 && g.boss_list.len() == 2) && !g.final_act.door_opens(),
            _ => false,
        }
    }

    /// Whether the decision is the Secret Portal's choice (module docs "The Secret Portal by
    /// rule"): an EVENT decision in the event `SecretPortal` on its first page, read from the
    /// dialog (the env names no leaf class): the page with the two buttons, take (OPTIONS label
    /// 0) and leave (label 1), J:events/beyond/SecretPortal.java:25-29; the ACCEPT and LEAVE
    /// pages after it have the one button, label 1 (:41-56: `updateDialogOption(0, OPTIONS[1])`,
    /// `clearRemainingOptions`). Reads the engine game alone (no mask), so a probe of a state
    /// answers without a decision's mask.
    pub fn at_secret_portal_choice(&self) -> bool {
        self.phase == Phase::At(DecisionKind::Event)
            && self.g.room.event.as_deref().is_some_and(|e| {
                e.id == sts_engine::generated::ids::EventId::SecretPortal
                    && e.dialog.options.len() == 2
                    && e.dialog.options[0].label == 0
            })
    }

    /// Every potion slot full and no Sozu: a potion offered now can only be dropped
    /// (`obtainPotion` fails with no `PotionSlot` left, J:characters/AbstractPlayer.java:2434-2455;
    /// under Sozu a reward's claim and a shop's purchase only flash the relic,
    /// J:rewards/RewardItem.java:263-268, shop/StorePotion.java:72-74).
    fn slots_full_no_sozu(&self) -> bool {
        let g = &self.g;
        !sts_engine::characters::abstract_player::has_relic(g, RelicId::Sozu)
            && g.player.potions.iter().all(Option::is_some)
    }

    /// Whether an obtainable potion waits at the current decision, one a free slot would take:
    /// at COMBAT_REWARD a POTION item on the screen (the claim fails at full slots,
    /// J:rewards/RewardItem.java:268-280; the reward screens of fights, chests' potions, Neow's,
    /// the Lab's, the Woman in Blue's: every potion item is a `RewardItem`); on the shop screen an
    /// unsold potion whose price as shown (the discounts applied at the opening,
    /// J:shop/ShopScreen.java:316-338) the gold covers (`purchasePotion`, J:shop/
    /// StorePotion.java:71-100: with enough gold `obtainPotion` fails at full slots); with
    /// `knowing_skull`, Knowing Skull's ask screen, whose potion ask (`opt 0`, always enabled)
    /// takes the HP and calls `obtainPotion`, which drops the potion at full slots (J:events/city/
    /// KnowingSkull.java:108-122). No other out-of-combat screen obtains a potion into a slot
    /// (We Meet Again's potion gift is its own offer, J:events/shrines/WeMeetAgain.java, and no
    /// discard is legal there, `AbstractPotion.canDiscard`). In combat one source does: at
    /// COMBAT_TURN an Alchemize the legal set plays from the hand ([`Self::alchemize_playable`]
    /// with `legal`; Entropic Brew fills the empty slots alone; an Alchemize that autoplay
    /// plays from the draw pile is out of the rule's reach). The single-legal exception
    /// ([`EnvGame::discard_potion_counts`]) reads it without Knowing Skull (whose ask screen has
    /// four options: never a single-legal row), so the rule of before is unchanged there.
    fn potion_waits(&self, knowing_skull: bool, legal: Option<&[Input]>) -> bool {
        let g = &self.g;
        match self.phase {
            Phase::At(DecisionKind::CombatTurn) => self.alchemize_playable(legal),
            Phase::At(DecisionKind::CombatReward) => {
                g.ui.combat_reward
                    .rewards
                    .iter()
                    .any(|it| it.ty == RewardType::Potion)
            }
            Phase::At(DecisionKind::Shop) => {
                reopen::shop_screen_up(g)
                    && g.ui
                        .shop_screen
                        .potions
                        .iter()
                        .any(|p| !p.is_purchased && p.price <= g.player.c.gold)
            }
            Phase::At(DecisionKind::Event) => {
                // Knowing Skull's ask screen, read from the dialog (the env names no leaf class):
                // its four asks start with the potion ask, OPTIONS label 4 (`ask_options`,
                // J:events/city/KnowingSkull.java:76-79); the intro's one button is label 0 and
                // the complete screen's label 8.
                knowing_skull
                    && g.room.event.as_deref().is_some_and(|e| {
                        e.id == sts_engine::generated::ids::EventId::KnowingSkull
                            && e.dialog
                                .options
                                .first()
                                .is_some_and(|o| o.label == 4 && !o.disabled)
                    })
            }
            _ => false,
        }
    }

    fn before(&mut self) -> Before {
        let g = &self.g;
        self.snap.clear();
        for m in &g.mons.list {
            self.snap.push(MonSnap::of(m));
        }
        let (deck, upgrades, relics, potions) = run_numbers(g);
        Before {
            hp: g.player.c.hp,
            max_hp: g.player.c.max_hp,
            tally: g.tally,
            floor: g.floor_num,
            act: g.act_num,
            gold: g.player.c.gold,
            deck,
            upgrades,
            relics,
            potions,
            in_combat: g.room.phase == RoomPhase::Combat,
            smoked: g.room.smoked,
            all_escaped: all_escaped(&g.mons.list),
            escrow: escrow_total(&g.mons.list),
        }
    }

    /// Adds the step's deltas since `b` to `e`.
    fn events_since(&mut self, b: &Before, e: &mut [i32]) {
        let g = &self.g;
        let in_combat = g.room.phase == RoomPhase::Combat;
        if in_combat && !b.in_combat {
            // A combat started in this step (an act episode's room transition): the per-combat
            // count starts again (Java's `damageReceivedThisCombat` is reset at combat start).
            self.hp_lost_combat = 0;
        }
        // The run state's deltas (schema 1.8), in act and run episodes only: a combat episode's
        // rows stay what they were (a Looter's theft is a `gold_delta` only in an act).
        if self.plays_on() {
            let (deck, upgrades, relics, potions) = run_numbers(g);
            e[ev::FLOOR_DELTA] += g.floor_num - b.floor;
            e[ev::ACT_DELTA] += g.act_num - b.act;
            e[ev::GOLD_DELTA] += g.player.c.gold - b.gold;
            e[ev::CARDS_ADDED] += (deck - b.deck).max(0);
            e[ev::CARDS_REMOVED] += (b.deck - deck).max(0);
            e[ev::CARDS_UPGRADED] += (upgrades - b.upgrades).max(0);
            e[ev::RELICS_ADDED] += (relics - b.relics).max(0);
            e[ev::POTIONS_GAINED] += (potions - b.potions).max(0);
            // The fight's permanent gold (schema 1.24), behind `gold_escrow`.
            if self.cfg.gold_escrow {
                gold_events(g, b, &self.snap, e);
            }
        }
        if b.in_combat && !in_combat && !g.player.c.is_dead {
            // The combat ended inside an act episode (the room left COMBAT with the player
            // alive): the win the combat episodes report at their terminal, by room (J:rooms/
            // AbstractRoom.java:291-312), or the player's escape (Smoke Bomb: no reward, no win).
            if g.room.smoked {
                e[ev::ESCAPED] += 1;
            } else {
                e[ev::COMBAT_WON] += 1;
                match g.room.class {
                    RoomClass::MonsterRoomElite => e[ev::ELITE_WON] += 1,
                    RoomClass::MonsterRoomBoss => e[ev::BOSS_WON] += 1,
                    _ => {}
                }
            }
        }
        let hp = g.player.c.hp;
        let lost = (b.hp - hp).max(0);
        e[ev::HP_LOST] += lost;
        e[ev::HP_HEALED] += (hp - b.hp).max(0);
        e[ev::MAX_HP_DELTA] += g.player.c.max_hp - b.max_hp;
        let (t, t0) = (&g.tally, &b.tally);
        e[ev::DMG_TAKEN] += (t.player_damage_received - t0.player_damage_received) as i32;
        e[ev::BLOCK_GAINED] += (t.player_block_gained - t0.player_block_gained) as i32;
        e[ev::CARDS_PLAYED] += (t.cards_played - t0.cards_played) as i32;
        e[ev::POTIONS_USED] += (t.potions_used - t0.potions_used) as i32;
        let (mut dealt, mut kills) = monster_deltas(&self.snap, &g.mons.list);
        if b.in_combat && !in_combat && !g.player.c.is_dead && !g.room.smoked {
            // The combat was won in this step and its group already emptied (an image event's
            // `enterImageFromCombat`, Colosseum's reopen after its first fight): the monsters of
            // the snapshot no longer listed died in the step (`vanished_monsters`).
            let (d, k) = vanished_monsters(&self.snap, &g.mons.list);
            dealt += d;
            kills += k;
        }
        e[ev::DMG_DEALT] += dealt;
        e[ev::KILLS] += kills;
        self.hp_lost_combat += lost;
    }

    /// The status after a settle; adds the terminal events.
    fn settled(&mut self, d: Decision, e: &mut [i32]) -> Status {
        let st = match d {
            Decision::CombatTurn
            | Decision::HandSelect
            | Decision::GridSelect
            | Decision::CardChoice => Status::Ongoing,
            // The out-of-combat decisions (the act episodes, schema 1.8): one agent step each.
            Decision::Neow
            | Decision::Map
            | Decision::Event
            | Decision::MatchGame
            | Decision::CombatReward
            | Decision::CardReward
            | Decision::BossRelic
            | Decision::Shop
            | Decision::Campfire
            | Decision::DeckSelect
            | Decision::Chest => Status::Ongoing,
            Decision::Terminal(sts_engine::Outcome::Death) => {
                e[ev::DEATH] += 1;
                Status::Terminated(Outcome::Death)
            }
            // The player's escape (Smoke Bomb, J:potions/SmokeBomb.java:28): over with the
            // player alive, but the room gives no reward (J:rooms/AbstractRoom.java:354-355).
            Decision::Terminal(sts_engine::Outcome::CombatWon) if self.g.room.smoked => {
                e[ev::ESCAPED] += 1;
                Status::Terminated(Outcome::Escaped)
            }
            Decision::Terminal(sts_engine::Outcome::CombatWon) => {
                e[ev::COMBAT_WON] += 1;
                // The exam's win is the episode's (`ActReward` pays B at `victory`; [`exam`]).
                if self.in_exam {
                    e[ev::VICTORY] += 1;
                }
                // The room says what kind of win it was: a MonsterRoomBoss gives the boss's
                // rewards, a MonsterRoomElite counts an elite slain (J:rooms/AbstractRoom.java:
                // 291-312). Java counts a smoked elite too; the env's escape is no win (above).
                match self.g.room.class {
                    RoomClass::MonsterRoomElite => e[ev::ELITE_WON] += 1,
                    RoomClass::MonsterRoomBoss => e[ev::BOSS_WON] += 1,
                    // A combat is won only in a monster room; the out-of-combat classes never
                    // reach COMBAT_WON.
                    _ => {}
                }
                Status::Terminated(Outcome::CombatWon)
            }
            // The act's end: the env scores it as the win (notes/archive/m3.review.md item 3; the boss
            // fight's own `combat_won`/`boss_won` were the step that ended it, `events_since`).
            Decision::Terminal(sts_engine::Outcome::ActEnd) => {
                e[ev::VICTORY] += 1;
                Status::Terminated(Outcome::ActEnd)
            }
            // The run's end (M5: a run episode's `Stop::Never`; an act episode started in Act 3
            // reaches it too, the Act-3 boss room's Proceed leading to the VictoryRoom before any
            // `ACT_END`): schema 1.0's `VICTORY`, the win.
            Decision::Terminal(sts_engine::Outcome::Victory) => {
                e[ev::VICTORY] += 1;
                Status::Terminated(Outcome::Victory)
            }
            Decision::Error(EngineError::Unimplemented(_)) => {
                Status::Truncated(Outcome::Unimplemented)
            }
            Decision::Error(err) => panic!("sts engine error: {err:?}"),
        };
        self.phase = match st {
            Status::Ongoing => {
                // `combat_turn`'s contract: 0 out of combat (the turn cap and the stall rule
                // are per combat; `am.clear()` leaves Java's field at 1 between fights).
                self.turn = if self.g.room.phase == RoomPhase::Combat {
                    self.g.am.turn
                } else {
                    0
                };
                Phase::At(match d {
                    Decision::HandSelect => DecisionKind::HandSelect,
                    Decision::GridSelect => DecisionKind::GridSelect,
                    Decision::CardChoice => DecisionKind::CardChoice,
                    Decision::Neow => DecisionKind::Neow,
                    Decision::Map => DecisionKind::Map,
                    Decision::Event => DecisionKind::Event,
                    Decision::MatchGame => DecisionKind::MatchGame,
                    Decision::CombatReward => DecisionKind::CombatReward,
                    Decision::CardReward => DecisionKind::CardReward,
                    Decision::BossRelic => DecisionKind::BossRelic,
                    Decision::Shop => DecisionKind::Shop,
                    Decision::Campfire => DecisionKind::Campfire,
                    Decision::DeckSelect => DecisionKind::DeckSelect,
                    Decision::Chest => DecisionKind::Chest,
                    Decision::CombatTurn => DecisionKind::CombatTurn,
                    // Exhaustive on purpose: a decision the engine adds must be mapped here,
                    // not labelled COMBAT_TURN. `settled` returns `Ongoing` for none of these.
                    Decision::Terminal(_) | Decision::Error(_) => {
                        unreachable!("an ongoing status from {d:?}")
                    }
                })
            }
            done => Phase::Over(done),
        };
        self.legal_fresh = false;
        self.fk_fresh = false;
        st
    }
}

impl EnvGame for StsGame {
    type Config = StsConfig;
    const NAME: &'static str = "sts";

    /// The search pool's slots never run the free-kill detector (track FK-3: its cost per leaf
    /// is that of an env step, and the trainer penalizes at the search's roots alone, reading the
    /// env's own observations): their `scalars` 53-56 stay 0. Everything else is the env's.
    fn pool_config(cfg: &StsConfig) -> StsConfig {
        StsConfig {
            free_kill: false,
            ..cfg.clone()
        }
    }

    /// A search-pool slot keeps its `paths` records per worker thread (schema 1.19,
    /// [`paths::write_per_thread`]): a pool slot rarely holds the same map twice in a row, while
    /// a worker thread's consecutive leaves mostly share their root's. The observation is the
    /// same either way.
    fn mark_pool_slot(&mut self) {
        self.enc.use_thread_paths();
    }

    fn free_kill_probe(&mut self, policy: i32, audit: bool, out: &mut [i32]) {
        StsGame::free_kill_probe(self, policy, audit, out);
    }

    fn new(cfg: &StsConfig) -> Self {
        cfg.validate().expect("StsConfig");
        let sampler =
            SamplerState::for_class(cfg.sampler, cfg.character).expect("StsConfig sampler");
        let base = StsGame::spec_base(cfg);
        let mut spec = StsGame::spec_for(cfg, 0).expect("StsConfig");
        // Room for every level's deck (Ascender's Bane) and slots, or for a scenario file's
        // largest row, so a reset never grows them.
        let (deck, relics, slots) = match &cfg.scenarios {
            Some(t) => (t.max_deck(), t.max_relics(), t.max_potion_slots()),
            None => (base.deck.len() + 1, 0, base.potions.len()),
        };
        spec.deck.reserve(deck.saturating_sub(spec.deck.len()));
        spec.relics
            .reserve(relics.saturating_sub(spec.relics.len()));
        spec.potions
            .reserve(slots.saturating_sub(spec.potions.len()));
        StsGame {
            cfg: cfg.clone(),
            sampler,
            potion_pool: potion_pool_for(cfg.character, cfg.content.as_deref()),
            content_mask_id: content_mask_id(cfg.content.as_deref()),
            base,
            spec,
            scenario: 0,
            g: Game::new(0),
            phase: Phase::Over(Status::Terminated(Outcome::None)),
            legal: Vec::with_capacity(128),
            mask: [0; ACTION_COUNT],
            rows: mask::rows(&Game::new(0)),
            playable: [false; MAX_HAND],
            selectable: [false; CARD_ROWS],
            potion_use: [false; MAX_POTIONS],
            potion_discard: [false; MAX_POTIONS],
            grid_keys: Vec::with_capacity(128),
            option_enabled: [false; OPTION_ROWS],
            legal_fresh: false,
            input_override: None,
            reopens: Reopens::NONE,
            masked_reopens: 0,
            masked_cancel: false,
            masked_deck_potions: false,
            masked_discards: false,
            masked_chest: false,
            masked_claims: false,
            inputs: Vec::with_capacity(512),
            neow_start: false,
            start_act: 0,
            start_floor: 0,
            hp_lost_combat: 0,
            turn: 0,
            snap: Vec::with_capacity(8),
            in_exam: false,
            exam_spec: {
                let mut x = CombatSpec::ironclad_starter(0, EncounterId::Cultist);
                if cfg.exam.is_some() {
                    // Room for a long run's loadout, so an exam start grows nothing (the
                    // engine's own game for it allocates; tests/alloc.rs bounds the episode).
                    x.deck.reserve(MAX_SPEC_DECK);
                    x.relics.reserve(MAX_SPEC_RELICS);
                    x.potions.reserve(MAX_POTIONS);
                }
                x
            },
            exam_split: 0,
            exam_encounter: None,
            exam_hp: 0,
            exam_max_hp: 0,
            forfeit_keys: 0,
            enc: EncodeScratch::new(),
            fresh: refresh::Refreshed::default(),
            guard: HandDmgGuard::new(),
            fk: cfg.free_kill.then(|| Box::new(free_kill::Detector::new())),
            fk_words: FreeKillWords::default(),
            fk_fresh: false,
        }
    }

    fn reset(&mut self, seed: u64) {
        let mut lap = Lap::start();
        // The bags' cache names its lists' contents within an episode only (schema 1.19).
        self.enc.clear_bags();
        self.scenario = Self::fill_spec(
            &self.cfg,
            &self.sampler,
            &self.potion_pool,
            &self.base,
            &mut self.spec,
            seed,
        );
        let content = self.cfg.content.as_deref();
        self.neow_start = false;
        let stop = self.cfg.episode.stop();
        self.g = match self.cfg.episode {
            Episode::Combat => start_combat_in(&self.spec, content, TraceOpts::NONE)
                .unwrap_or_else(|e| panic!("sts: CombatSpec refused: {e}")),
            Episode::Act | Episode::Run if act::neow_start(self.cfg.neow_fraction, seed) => {
                // A run from Neow (`Episode::run`'s game): the level drawn from `neow_ascension`
                // as the other episodes draw theirs; the spec keeps the seed and the level for
                // `ep_stats` and the export line (`run_start`), its loadout is not played.
                self.neow_start = true;
                self.spec.ascension = sampler::ascension_for(&self.cfg.neow_ascension, seed);
                // As the config's class (`dungeons::new_run_as`; the Ironclad's is
                // `new_run_opts`'s run, byte for byte).
                let mut g = sts_engine::dungeons::new_run_as(
                    self.cfg.character,
                    self.spec.seed,
                    self.spec.ascension,
                    content,
                    TraceOpts::NONE,
                    sts_engine::game::FinalAct {
                        available: self.cfg.plays_final_act(),
                        ..Default::default()
                    },
                );
                g.cfg.stop = stop;
                // `ep_stats` reports the run's start, not the sampler's unplayed row: the
                // starter's HP at the level, and no scenario row.
                self.spec.hp = g.player.c.hp;
                self.spec.max_hp = g.player.c.max_hp;
                self.scenario = 0;
                g
            }
            Episode::Act | Episode::Run => {
                act::start_act_in(&mut self.spec, content, stop, TraceOpts::NONE)
                    .unwrap_or_else(|e| panic!("sts: act start refused: {e}"))
            }
        };
        // Where the episode started (`ep_stats`, schema 1.13): the spec's act and floor (the node
        // rule's), or Neow's floor 0 of Act 1.
        (self.start_act, self.start_floor) = if self.neow_start {
            (1, 0)
        } else {
            (self.spec.act, self.spec.floor)
        };
        // The layout addresses MAX_POTIONS slots (the real game's maximum): more would leave
        // the extra slots' potion verbs out of the mask.
        assert!(
            self.g.player.potions.len() <= MAX_POTIONS,
            "sts: {} potion slots; the env layout addresses at most {MAX_POTIONS}",
            self.g.player.potions.len()
        );
        self.inputs.clear();
        self.reopens = Reopens::NONE;
        self.hp_lost_combat = 0;
        self.turn = 0;
        self.in_exam = false;
        self.exam_split = 0;
        self.exam_encounter = None;
        self.exam_hp = 0;
        self.exam_max_hp = 0;
        self.forfeit_keys = 0;
        lap.mark(Sec::ResetNew);
        let d = run_until_decision(&mut self.g);
        lap.mark(Sec::ResetSettle);
        let mut scratch = [0i32; crate::schema::EVENTS];
        self.settled(d, &mut scratch);
    }

    fn seed_allowed(seed: u64) -> bool {
        !seed_helper::is_trial_seed(seed as i64)
    }

    /// The episode's state: the spec and its row, the engine game, the phase, the turn and HP
    /// lost this combat. The legality caches are recomputed lazily; the config, the sampler, the
    /// pools and the scratch buffers are this game's own. The log of applied inputs is not
    /// copied: it starts empty and holds the inputs applied since (a search-pool slot never
    /// writes an export line or a repro, the log's only readers, and the log grows with the
    /// episode: about 24 bytes an input, kilobytes deep into an act, per leaf).
    fn copy_episode_from(&mut self, src: &Self) {
        self.spec.clone_from(&src.spec);
        self.scenario = src.scenario;
        self.g.clone_from(&src.g);
        self.phase = src.phase;
        self.legal_fresh = false;
        self.fk_fresh = false;
        self.input_override = None;
        self.inputs.clear();
        self.reopens = src.reopens;
        self.neow_start = src.neow_start;
        self.start_act = src.start_act;
        self.start_floor = src.start_floor;
        self.hp_lost_combat = src.hp_lost_combat;
        self.turn = src.turn;
        self.in_exam = src.in_exam;
        if src.in_exam {
            self.exam_spec.clone_from(&src.exam_spec);
        }
        // The copy's input log starts empty: its exam inputs (if any) start at 0.
        self.exam_split = 0;
        self.exam_encounter = src.exam_encounter;
        self.exam_hp = src.exam_hp;
        self.exam_max_hp = src.exam_max_hp;
        self.forfeit_keys = src.forfeit_keys;
        // The bags' cache is the episode's (schema 1.19): a leaf starts from its root's bags.
        self.enc.copy_bags_from(&src.enc);
    }

    /// [`sts_engine::determinize::determinize`] on the engine game, at any decision of a
    /// combat, act or run episode in Acts 1-4 (the run-level determinizer,
    /// docs/research/2026-10-04-stage3-design.md §2; Acts 2-3 since M5, Act 4 under the final act
    /// since A4-E). Refused in combat under
    /// Runic Dome: the monsters' rolled moves are hidden there and
    /// the determinizer does not re-roll them yet, so a search from such a state would play
    /// against the true moves; out of combat no move is rolled, and the next fight's are rolled
    /// on the determinized streams.
    fn determinize(&mut self, seed: u64) -> Result<(), String> {
        if !sts_engine::determinize::supports(&self.g) {
            return Err(format!(
                "the determinizer regenerates Acts 1-4 only (act {}): no search from this state",
                self.g.act_num
            ));
        }
        if self.g.room.phase == RoomPhase::Combat
            && sts_engine::characters::abstract_player::has_relic(&self.g, RelicId::RunicDome)
        {
            return Err(
                "Runic Dome hides the monsters' rolled moves, which the determinizer does not \
                 re-roll yet: no search from this state"
                    .into(),
            );
        }
        sts_engine::determinize::determinize(&mut self.g, seed);
        self.legal_fresh = false;
        self.fk_fresh = false;
        Ok(())
    }

    fn decision_kind(&self) -> DecisionKind {
        match self.phase {
            Phase::At(k) => k,
            Phase::Over(_) => DecisionKind::Terminal,
        }
    }

    fn legal_mask(&mut self, mask: &mut [u8]) {
        if !self.phase.live() {
            mask.fill(0);
            return;
        }
        self.refresh_legal();
        mask.copy_from_slice(&self.mask);
    }

    fn apply(&mut self, action: Action, e: &mut [i32]) -> Status {
        assert!(self.phase.live(), "sts: apply after the episode ended");
        self.refresh_legal();
        let input = mask::input_of_rows(&self.rows, action)
            .unwrap_or_else(|| panic!("sts: action {action:?} has no engine input here"));
        // (The bridge's override, checked engine-legal when it was set at this decision.)
        let input = self.input_override.take().unwrap_or(input);
        self.inputs.push(input);
        if input == Input::Skip
            && let Phase::At(kind) = self.phase
        {
            self.reopens.note_skip(&self.g, kind);
        }
        let mut lap = Lap::start();
        let b = self.before();
        lap.mark(Sec::Events);
        input::apply_input(&mut self.g, input)
            .unwrap_or_else(|err| panic!("sts: {err} (the env checked the mask)"));
        if input == Input::End {
            e[ev::TURNS_ENDED] += 1;
        }
        let d = run_until_decision(&mut self.g);
        self.reopens.forget_if_left(&self.g);
        lap.mark(Sec::Engine);
        self.events_since(&b, e);
        lap.mark(Sec::Events);
        // The act's end under the exam: not terminal, the exam's fight follows ([`exam`]).
        let d = match d {
            Decision::Terminal(sts_engine::Outcome::ActEnd) if self.cfg.exam.is_some() => {
                self.start_exam(e)
            }
            d => d,
        };
        let st = self.settled(d, e);
        // The key forfeit (schema 1.25, [`forfeit`]): a run that can no longer hold the three keys
        // at the Act-3 boss ends here, a loss.
        if st == Status::Ongoing
            && self.cfg.key_forfeit
            && let Phase::At(kind) = self.phase
        {
            let lost = forfeit::keys_lost(&self.g, kind, &mut self.enc);
            if lost != 0 {
                self.forfeit_keys = lost;
                let end = Status::Terminated(Outcome::Forfeit);
                self.phase = Phase::Over(end);
                return end;
            }
        }
        st
    }

    fn encode(&mut self, obs: &mut ObsRow<'_>) {
        let live = self.phase.live();
        let at_turn = self.phase == Phase::At(DecisionKind::CombatTurn);
        if live {
            self.refresh_legal();
        }
        let extra = EncodeExtra {
            hp_lost_combat: self.hp_lost_combat,
            turn: self.turn,
            playable: if at_turn {
                self.playable
            } else {
                [false; MAX_HAND]
            },
            at_turn,
            selectable: if live {
                self.selectable
            } else {
                [false; CARD_ROWS]
            },
            skip_legal: live && self.mask[SKIP as usize] != 0,
            potion_use: if live {
                self.potion_use
            } else {
                [false; MAX_POTIONS]
            },
            potion_discard: if live {
                self.potion_discard
            } else {
                [false; MAX_POTIONS]
            },
            kind: if live { self.rows.kind } else { None },
            option_enabled: if live {
                self.option_enabled
            } else {
                [false; OPTION_ROWS]
            },
            gold_escrow: self.cfg.gold_escrow,
        };
        // The refreshed card values (schema 2.0, [`refresh`]): at a live combat decision, the
        // hand's and the piles' state writers'; none elsewhere (the cached fields).
        self.refresh_cards(live);
        encode::encode(
            &PublicView::with_refreshed(&self.g, &self.fresh),
            &extra,
            &mut self.enc,
            obs,
        );
        // The free-kill export (schema 1.17, behind `free_kill`): computed from the engine game
        // itself, not through `PublicView` (the clones settle real plays), yet a function of the
        // public state alone (the hidden-read guard; the leak test, `sts_engine::free_kill`).
        if self.fk.is_some() {
            let mut lap = Lap::start();
            self.refresh_fk();
            lap.mark(Sec::FreeKill);
            let w = self.fk_words;
            obs.scalars[sc::FREE_KILL_PLAYS_0] = w.plays[0];
            obs.scalars[sc::FREE_KILL_PLAYS_1] = w.plays[1];
            obs.scalars[sc::FREE_KILL_PLAYS_2] = w.plays[2];
            obs.scalars[sc::FREE_KILL_FLAGS] = w.flags;
            obs.scalars[sc::FREE_KILL_EXEMPT_0] = w.exempt[0];
            obs.scalars[sc::FREE_KILL_EXEMPT_1] = w.exempt[1];
            obs.scalars[sc::FREE_KILL_EXEMPT_2] = w.exempt[2];
        }
    }

    /// Off at every out-of-combat decision under [`StsConfig::afterstate_nodes`] (module docs
    /// "Afterstate nodes"): the decision stays the agent's with its one counted legal action,
    /// except the run-ending Proceed under [`StsConfig::run_ends_at_kill`] (module docs "A
    /// run-ending kill is terminal"; [`Self::run_ending_proceed`]), which the rule applies so the
    /// killing step ends the episode. In
    /// combat, and without the flag, the rule of §7.3 as before. Out of combat is the room's
    /// phase (the env's `turn` contract: 0 out of combat, so the trainer's row classes agree),
    /// which the decision kind's class ([`out_of_combat`]) matches everywhere today (checked).
    fn single_legal_auto(&self) -> bool {
        // (A chest left to the agent, [`StsConfig::chest_auto`] off: its open is no auto-step.)
        if !self.cfg.chest_auto && self.phase == Phase::At(DecisionKind::Chest) && self.masked_chest
        {
            return false;
        }
        // (A reward screen's claim left to the agent, [`StsConfig::claims_auto`] off: no auto-step.)
        if !self.cfg.claims_auto
            && self.phase == Phase::At(DecisionKind::CombatReward)
            && self.masked_claims
        {
            return false;
        }
        if !self.cfg.afterstate_nodes {
            return true;
        }
        let out = self.g.room.phase != RoomPhase::Combat;
        debug_assert!(
            matches!(self.phase, Phase::At(k) if out_of_combat(k) == out),
            "the decision's kind {:?} and the room phase {:?} disagree on being out of combat",
            self.phase,
            self.g.room.phase
        );
        !out || (self.cfg.run_ends_at_kill && self.run_ending_proceed())
    }

    /// DESIGN §7.3's exception: at COMBAT_REWARD a potion item, or on the shop screen an
    /// affordable potion, that only the full potion slots make unclaimable (no Sozu, no free
    /// slot; J:rewards/RewardItem.java:263-280, shop/StorePotion.java:71-80) keeps
    /// DISCARD_POTION a real option, so that a lone Proceed or Leave is not auto-applied over it
    /// ([`Self::discard_pays`] without Knowing Skull, the mask's own predicate; under
    /// [`StsConfig::discard_only_for_waiting_potion`] such a discard is always in the mask). At a
    /// COMBAT_TURN the slot's single-legal test counts the whole mask and never reads this; it
    /// answers there as the mask does (a playable Alchemize at full slots).
    fn discard_potion_counts(&self) -> bool {
        self.discard_pays(false, self.legal_fresh.then_some(&self.legal))
    }

    /// DESIGN §6's conventions, each an auto-step the export records as an input (so the oracle
    /// driver replays it):
    /// - at COMBAT_REWARD a GOLD or STOLEN_GOLD item is claimed (its `opt i`), the first such
    ///   item first, always legal (`claimReward` of a gold item cannot fail);
    /// - with [`StsConfig::auto_claim_potions`] (on by default), at COMBAT_REWARD once no gold
    ///   item is left (gold first: the auto-steps of before keep their order), the first
    ///   claimable POTION item: its `opt i` enabled (the engine lists it with a free slot, which
    ///   the claim fills, or under Sozu, whose claim only flashes the relic and removes the item,
    ///   J:rewards/RewardItem.java:263-280: a dead decision, and a labelled Cauldron screen left
    ///   holding it would keep the shop's purge masked, [`reopen::purge_unsupported`]). Every reward screen is
    ///   COMBAT_REWARD (a fight's, a chest's, the events' and Neow's, Cauldron's and Tiny House's
    ///   labelled ones), so the rule covers each. One potion per auto-step, each while a slot is
    ///   still free; full slots leave the item to the agent (DISCARD_POTION then counts for the
    ///   single-legal test, [`EnvGame::discard_potion_counts`]; after a discard the auto chain
    ///   claims it);
    /// - with [`StsConfig::chest_auto`] (on by default), at CHEST the closed chest is opened
    ///   (`opt 0`: its tier is hidden until then and leaving
    ///   it gains nothing), unless it is a non-boss chest under Cursed Key (opening then adds a
    ///   curse to its reward, J:relics/CursedKey.java:39-44, which spares the boss chest: the
    ///   agent's choice) or the boss chest closed again by a boss relic `skip` (whose reopen the
    ///   reopen convention masks, [`reopen`]: its Proceed is then the one action);
    /// - with [`StsConfig::match_game_auto`] (on by default), at MATCH_GAME the face-down card
    ///   of the lowest board position ([`match_game_pick`]: the rule of module docs "Match and
    ///   Keep by rule");
    /// - with [`StsConfig::secret_portal_decline`] (on by default), at the Secret Portal's first
    ///   page the leave button ([`SECRET_PORTAL_LEAVE`]: the rule of module docs "The Secret
    ///   Portal by rule"; [`StsGame::at_secret_portal_choice`]).
    fn forced_action(&mut self) -> Option<Action> {
        match self.phase {
            Phase::At(DecisionKind::Event)
                if self.cfg.secret_portal_decline && self.at_secret_portal_choice() =>
            {
                self.refresh_legal();
                // (Always enabled: the page's two buttons are never disabled, :27-28.)
                self.option_enabled[SECRET_PORTAL_LEAVE as usize].then_some(Action::ChooseOption {
                    row: SECRET_PORTAL_LEAVE,
                })
            }
            Phase::At(DecisionKind::MatchGame) if self.cfg.match_game_auto => {
                self.refresh_legal();
                match_game_pick(&self.option_enabled).map(|i| Action::ChooseOption { row: i as u8 })
            }
            Phase::At(DecisionKind::CombatReward) if self.cfg.claims_auto => {
                self.refresh_legal();
                let g = &self.g;
                let items = &g.ui.combat_reward.rewards;
                let enabled = |i: usize| i < OPTION_ROWS && self.option_enabled[i];
                let gold = items
                    .iter()
                    .position(|it| matches!(it.ty, RewardType::Gold | RewardType::StolenGold))
                    .filter(|&i| enabled(i));
                // The potions after the gold ([`StsConfig::auto_claim_potions`]; under Sozu too).
                let potion = || {
                    self.cfg
                        .auto_claim_potions
                        .then(|| {
                            items
                                .iter()
                                .enumerate()
                                .position(|(i, it)| it.ty == RewardType::Potion && enabled(i))
                        })
                        .flatten()
                };
                gold.or_else(potion)
                    .map(|i| Action::ChooseOption { row: i as u8 })
            }
            Phase::At(DecisionKind::Chest) if self.cfg.chest_auto => {
                self.refresh_legal();
                self.chest_rule_opens()
                    .then_some(Action::ChooseOption { row: 0 })
            }
            _ => None,
        }
    }

    /// `calculateCardDamage` per hand attack × card-targetable monster row (DESIGN §7.5): what
    /// the UI shows when the card hovers over that monster. The hover refreshes the card first
    /// (schema 2.0, the stale-values fix): the real game runs `calculateCardDamage(m)` then
    /// `applyPowers()` on the hovered card every frame (J:characters/AbstractPlayer.java:
    /// 2029-2061), so each monster's number is `calculateCardDamage(m)` on the card as its own
    /// `applyPowers` leaves it ([`refresh`]: a held Body Slam's hover is its block now, not the
    /// block of its last refresh). Each card is restored afterwards, so the game state is
    /// unchanged; debug builds check that ([`guard`]). −1 everywhere except at COMBAT_TURN: at a
    /// select no card can be played (and the env calls it only there).
    fn hand_dmg(&mut self, out: &mut [i16]) {
        out.fill(-1);
        if self.phase != Phase::At(DecisionKind::CombatTurn) {
            return;
        }
        self.refresh_legal();
        if cfg!(debug_assertions) || self.cfg.debug_hand_dmg_hash {
            self.guard.snapshot(&self.g, self.cfg.debug_hand_dmg_hash);
        }
        let rows = self.rows.monsters;
        let g = &mut self.g;
        // The multi-damage arrays the calls build: past `mark`, dropped once every card is back.
        let mark = g.damage_arrays.mark();
        let n = g.player.hand.len().min(MAX_HAND);
        for h in 0..n {
            let c = g.player.hand[h];
            if g.cards[c].card_type() != CardType::Attack {
                continue;
            }
            let saved = g.cards[c].clone();
            // The refreshed card ([`refresh::refreshed_card`] leaves the live card as it was);
            // each monster's call starts from it, as each hover frame starts from the last one's
            // `applyPowers`. The calls write new arrays, never the card's own (which the restore
            // keeps).
            let fresh = refresh::refreshed_card(g, c);
            for r in 0..rows.n {
                let k = rows.idx[r];
                let m = &g.mons.list[k];
                if m.c.is_dying || m.c.is_escaping || m.c.hp <= 0 {
                    continue;
                }
                let mr = m.r;
                g.cards[c].clone_from(&fresh);
                abstract_card::calculate_card_damage(g, c, Some(mr));
                let card = &g.cards[c];
                let d = if card.is_multi_damage {
                    card.multi_damage
                        .and_then(|md| g.damage_arrays.get(md).get(k).copied())
                        .unwrap_or(card.damage)
                } else {
                    card.damage
                };
                out[h * MAX_MONSTERS + r] = sat16(d);
            }
            g.cards[c] = saved;
        }
        g.damage_arrays.truncate(mark);
        if cfg!(debug_assertions) || self.cfg.debug_hand_dmg_hash {
            self.guard.check(&self.g);
        }
    }

    fn combat_turn(&self) -> u32 {
        self.turn.max(0) as u32
    }

    /// The engine game's signature (`sts_engine::world`: the digest of everything the
    /// determinizer resamples and the count of the marked reads). Nothing of the env's own state
    /// is in it: the slot's counters, the reopen records and the encoder's caches are functions
    /// of the public history, which a determinization leaves alone.
    fn world_sig(&self, detail: bool, out: &mut [u64]) -> bool {
        if detail {
            out.copy_from_slice(&sts_engine::world::world_detail(&self.g));
        } else {
            out.copy_from_slice(&sts_engine::world::world_sig(&self.g));
        }
        true
    }

    fn world_detail_names() -> &'static [&'static str] {
        &sts_engine::world::WORLD_DETAIL_NAMES
    }

    /// The engine stopped the game (`Game::error`; `sts_engine::world::stopped`).
    fn stopped(&self) -> bool {
        sts_engine::world::stopped(&self.g)
    }

    /// The preview's counters ([`crate::preview::tally`]): the engine's `Tally` fields that are
    /// not the `events` row's, and per member of the fight's monster list (the dead and escaped
    /// included, in list order) its `spawn` and its hits by type (`MonsterKnow::hits`).
    /// Cumulative over the episode, as the `Tally` is.
    fn preview_tally(&self, out: &mut [i32]) {
        use crate::preview::tally as t;
        out.fill(0);
        let g = &self.g;
        let tl = &g.tally;
        out[t::DRAWS_HIDDEN] = tl.draws_hidden as i32;
        out[t::DRAWS_KNOWN] = tl.draws_known as i32;
        for i in 0..3 {
            out[t::DECK_TO_HAND + i] = tl.deck_to_hand[i] as i32;
        }
        out[t::SHUFFLES_REFILL] = tl.shuffles_refill as i32;
        out[t::SHUFFLES_FULL] = tl.shuffles_full as i32;
        out[t::RANDOM_CARDS] = tl.random_cards as i32;
        for i in 0..t::RING {
            // The obs coding of a card id: `ids.lock` index + 1.
            out[t::RANDOM_CARD_ID + i] = tl.random_card_ids[i] as i32 + 1;
            out[t::RANDOM_CARD_CLASS + i] = tl.random_card_class[i] as i32;
        }
        out[t::RANDOM_DISCARDS] = tl.random_discards as i32;
        out[t::RANDOM_EXHAUSTS] = tl.random_exhausts as i32;
        out[t::RANDOM_HITS] = tl.random_hits as i32;
        out[t::RANDOM_HIT_DMG] = tl.random_hit_dmg;
        out[t::AUTOPLAYS] = tl.autoplays as i32;
        out[t::FIZZLES] = tl.fizzles as i32;
        out[t::CARDS_PLAYED] = tl.cards_played as i32;
        out[t::RANDOM_COSTS] = tl.random_costs as i32;
        for i in 0..t::RANDOM_COST_BUCKETS {
            out[t::RANDOM_COST_HIST + i] = tl.random_cost_hist[i] as i32;
        }
        out[t::RANDOM_COST_SCOPE] = tl.random_cost_scope;
        out[t::SAVED_FAIRY] = tl.saved_fairy as i32;
        out[t::SAVED_LIZARD] = tl.saved_lizard as i32;
        for i in 0..3 {
            out[t::PLAYER_HITS + i] = tl.player_hits[i] as i32;
        }
        for r in 0..t::MON_SLOTS {
            out[t::MON_SPAWN + r] = -1;
        }
        if g.room.phase == RoomPhase::Combat {
            // Every member of the list, the dead and escaped included (a monster killed in the
            // step keeps its hits), by `spawn`: the dense rank of the spawn handle among the
            // members (the `monsters` table's column); the first `MON_SLOTS` in list order.
            let list = &g.mons.list;
            for (i, m) in list.iter().take(t::MON_SLOTS).enumerate() {
                out[t::MON_SPAWN + i] = list.iter().filter(|o| o.r.0 < m.r.0).count() as i32;
                out[t::MON_HITS_NORMAL + i] = m.know.hits[0] as i32;
                out[t::MON_HITS_THORNS + i] = m.know.hits[1] as i32;
                out[t::MON_HITS_HPLOSS + i] = m.know.hits[2] as i32;
            }
        }
    }

    /// The no-forward-progress rule's signature (the module docs say what counts), read through
    /// [`PublicView`]: `[hp, max_hp, min(block, 300), strength, (spawn, hp) per non-gone
    /// monster]`. A monster that appears or leaves changes its length. The one place the
    /// signature is defined: revisit it here as content grows.
    fn progress_signature(&self, out: &mut Vec<i32>) -> bool {
        /// Block above this is no further progress (a Barricade deck's growing block).
        const BLOCK_CAP: i32 = 300;
        out.clear();
        let g = &self.g;
        let p = PublicView::new(g).player();
        // The public views' fields read directly (the pool steps this at every combat decision):
        // the first Strength among the player's powers in list order (`PublicView::powers`), and
        // each monster's spawn rank and HP (`PublicView::monster`'s `spawn`, `hp`).
        let strength = g
            .player
            .c
            .powers
            .iter()
            .map(|&w| &g.powers[w])
            .find(|w| w.id == PowerId::Strength)
            .map_or(0, |w| w.amount);
        out.extend_from_slice(&[p.hp, p.max_hp, p.block.min(BLOCK_CAP), strength]);
        let list = &g.mons.list;
        for m in list {
            if m.c.is_dead || m.escaped {
                continue;
            }
            let spawn = list.iter().filter(|o| o.r.0 < m.r.0).count();
            out.extend_from_slice(&[spawn as i32, m.c.hp]);
        }
        true
    }

    /// The new-best rule over [`Self::progress_signature`]'s layout (the module docs, "Progress"):
    /// progress is (a) the summed HP of the non-gone monsters below its minimum so far, (b) the
    /// monster set (the spawn ranks, in list order) changed since the previous turn, (c) the
    /// player's HP below its minimum so far or max HP above its maximum, (d) block (the
    /// signature's, capped at 300) above its maximum so far, (e) Strength capped at 50 above its
    /// maximum so far. The bests always advance; a revive fight ([`Self::revive_fight`]) answers
    /// with the change-based rule.
    fn progress_best(
        &self,
        prev: &[i32],
        cur: &[i32],
        best: &mut ProgressBest,
        first: bool,
    ) -> bool {
        /// Strength above this is no further progress: Demon Form or Ritual grew it every turn,
        /// to 999, in the capped fights the agent no longer attacked (a Strike already deals 56
        /// at 50).
        const STRENGTH_CAP: i32 = 50;
        let (mons, _) = cur[4..].as_chunks::<2>();
        let monster_hp: i64 = mons.iter().map(|c| i64::from(c[1])).sum();
        let now = ProgressBest {
            monster_hp,
            hp: cur[0],
            max_hp: cur[1],
            block: cur[2],
            strength: cur[3].min(STRENGTH_CAP),
        };
        if first {
            *best = now;
            return false;
        }
        let (prev_mons, _) = prev[4..].as_chunks::<2>();
        let set_changed = !mons.iter().map(|c| c[0]).eq(prev_mons.iter().map(|c| c[0]));
        let new_best = now.monster_hp < best.monster_hp
            || set_changed
            || now.hp < best.hp
            || now.max_hp > best.max_hp
            || now.block > best.block
            || now.strength > best.strength;
        best.monster_hp = best.monster_hp.min(now.monster_hp);
        best.hp = best.hp.min(now.hp);
        best.max_hp = best.max_hp.max(now.max_hp);
        best.block = best.block.max(now.block);
        best.strength = best.strength.max(now.strength);
        if self.revive_fight() {
            return prev != cur;
        }
        new_best
    }

    /// Awakened One and the 3 Darklings (the combat's encounter, `lastCombatMetricKey`: a combat
    /// room's or a spec's; A20's second Act-3 boss sets its own).
    fn revive_fight(&self) -> bool {
        matches!(
            self.g.last_combat_metric_key,
            Some(EncounterId::AwakenedOne | EncounterId::Darklings3)
        )
    }

    fn stats(&self) -> GameStats {
        let g = &self.g;
        GameStats {
            floor: g.floor_num,
            act: g.act_num,
            turns: self.turn,
            passes: g.passes.min(i32::MAX as u64) as i32,
            deck_size: g.player.master_deck.len() as i32,
            relics: g.player.relics.len() as i32,
            hp: g.player.c.hp,
            max_hp: g.player.c.max_hp,
            content_mask_id: self.content_mask_id,
            // A Neow start plays no spec'd encounter (0: none), nor does an Act-4 start at
            // TheEnding's rest site (HL-ENG).
            encounter_id: if self.neow_start || !self.spec.room.has_fight() {
                0
            } else {
                self.spec.encounter.index() as i32 + 1
            },
            start_hp: self.spec.hp,
            start_max_hp: self.spec.max_hp,
            sampler_id: self.cfg.sampler.code(),
            ascension: self.spec.ascension,
            scenario: self.scenario,
            exam_encounter_id: self.exam_encounter.map_or(0, |e| e.index() as i32 + 1),
            exam_hp: self.exam_hp,
            exam_max_hp: self.exam_max_hp,
            start_act: self.start_act,
            start_floor: self.start_floor,
            // `lastCombatMetricKey`: every combat room's entry sets it (the room's encounter, an
            // event's fight's key), and nothing clears it.
            last_encounter_id: g.last_combat_metric_key.map_or(0, |e| e.index() as i32 + 1),
            // The run's VICTORY in Act 4's TrueVictoryRoom (the Heart's room's Proceed, under the
            // final act with the three keys), not Act 3's VictoryRoom (schema 1.16).
            heart_killed: (self.phase == Phase::Over(Status::Terminated(Outcome::Victory))
                && g.room.class == RoomClass::TrueVictoryRoom) as i32,
            forfeit_keys: self.forfeit_keys as i32,
        }
    }

    fn static_tables(_cfg: &StsConfig) -> StaticTables {
        meta::static_tables()
    }

    /// The episode's spec (protocol.md §4.5), its content mode, and the engine inputs applied so
    /// far: a crash repro is then also an export line's worth of replay data.
    fn repro_extra(&self) -> Option<serde_json::Value> {
        let spec: serde_json::Value = serde_json::from_str(&self.spec.to_json().to_canonical())
            .expect("the engine's canonical JSON is JSON");
        let inputs: Vec<String> = self.inputs.iter().map(|i| i.to_string()).collect();
        let content = match &self.cfg.content {
            None => serde_json::json!({"mode": "exact"}),
            Some(m) => serde_json::json!({"mode": "masked", "bits": m.to_base64()}),
        };
        let mut v = serde_json::json!({
            "spec": spec,
            "content": content,
            "inputs": inputs,
            "episode": self.cfg.episode.name(),
            "neow_start": self.neow_start,
            "stop": self.g.cfg.stop.protocol_name(),
        });
        // The exam's fight (its spec, and where its inputs start in `inputs`).
        if let Some((x, split)) = self.exam() {
            let x: serde_json::Value = serde_json::from_str(&x.to_json().to_canonical())
                .expect("the engine's canonical JSON is JSON");
            v["exam"] = serde_json::json!({"spec": x, "inputs_from": split});
        }
        Some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sts_engine::spec::start_combat;

    fn three_cultists() -> Game {
        let spec = CombatSpec::ironclad_starter(1, EncounterId::Cultists3);
        start_combat(&spec, TraceOpts::NONE).unwrap()
    }

    fn snap(g: &Game) -> Vec<MonSnap> {
        g.mons.list.iter().map(MonSnap::of).collect()
    }

    #[test]
    fn damage_dealt_clamps_each_monster_at_zero() {
        // A monster that gains HP over a step (a heal: no M1 content does it inside a step)
        // adds nothing and does not cancel another monster's loss.
        let mut g = three_cultists();
        let before = snap(&g);
        g.mons.list[0].c.hp -= 5;
        g.mons.list[1].c.hp += 6;
        assert_eq!(monster_deltas(&before, &g.mons.list), (5, 0));
    }

    #[test]
    fn kills_count_the_monsters_that_started_dying() {
        // A death that is pending (`isDying`, not yet `isDead`) counts: the state a DEATH
        // terminal leaves when a monster starts dying in the step the player dies (Thorns-like
        // content; none in M1, so a synthetic state). A monster dying before the step does not.
        let mut g = three_cultists();
        g.mons.list[2].c.is_dying = true;
        let before = snap(&g);
        assert_eq!(monster_deltas(&before, &g.mons.list), (0, 0));
        g.mons.list[1].c.is_dying = true;
        assert_eq!(monster_deltas(&before, &g.mons.list), (0, 1));
        g.mons.list[1].c.is_dead = true;
        assert_eq!(monster_deltas(&before, &g.mons.list), (0, 1));
        // A non-splitting monster that took a turn and died is a kill, whatever its last move.
        g.mons.list[1].know.turns_taken += 1;
        assert_eq!(monster_deltas(&before, &g.mons.list), (0, 1));
    }

    #[test]
    fn a_suicide_counts_only_the_hp_lost_before_it() {
        // A monster a SuicideAction killed (an Exploder's explosion, a Transient's fade, a
        // leader's minions: `know.suicide_hp` is the HP the action took) is no kill, and only the
        // HP it lost before the action is damage; a real kill beside it counts as usual.
        // Synthetic, on Cultists.
        let mut g = three_cultists();
        let before = snap(&g);
        let (hp0, hp1) = (g.mons.list[0].c.hp, g.mons.list[1].c.hp);
        // 7 HP lost earlier in the step (a Combust tick), then the action took the rest.
        g.mons.list[0].know.suicide_hp = hp0 - 7;
        g.mons.list[0].c.hp = 0;
        g.mons.list[0].c.is_dying = true;
        g.mons.list[1].c.hp = 0;
        g.mons.list[1].c.is_dying = true;
        assert_eq!(monster_deltas(&before, &g.mons.list), (7 + hp1, 1));
        // A monster that died before the step adds nothing in a later one.
        let before = snap(&g);
        assert_eq!(monster_deltas(&before, &g.mons.list), (0, 0));
    }

    #[test]
    fn split_moves_are_the_slimes() {
        // A split keeps its own rule (the HP above its children's); every other SuicideAction
        // death goes through `know.suicide_hp`.
        for id in [
            MonsterId::AcidSlimeL,
            MonsterId::SpikeSlimeL,
            MonsterId::SlimeBoss,
        ] {
            assert!(split_move(id).is_some(), "{id:?}");
        }
        for id in [
            MonsterId::Exploder,
            MonsterId::Transient,
            MonsterId::BronzeAutomaton,
            MonsterId::TheCollector,
        ] {
            assert!(split_move(id).is_none(), "{id:?}");
        }
    }
}
