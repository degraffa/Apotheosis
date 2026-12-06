"""The shadow engine: our env and engine running the real game's seed alongside it.

Two views of one deterministic run, both from ``sts_env``:

- **the env** (``EnvEpisode``: one env slot, the machinery ``VecEnv`` steps, a Neow start at the
  run's seed and ascension): the policy's observation and legal mask, and the env conventions
  (masks, auto-steps) applied by construction, exactly as in training;
- **the engine replica** (``EngineEpisode``, the lockstep episode): the env's engine inputs
  replayed one at a time, which gives the decision kind, the legal inputs and the canonical state
  before and after every input. The bridge sends each input to the real game and compares.

After every agent action the env's new engine inputs (the action's own and every input the env
auto-applied after it) are the tail of its input log. ``set_rng`` sets a stream in both, the
bridge's resync from the real game after a frame-time hazard; ``set_card_cost`` sets a card's cost
fields in both, its soul-race repair (`agent.SoulRace`).

**A fight end's tail cut** (docs/DEVIATIONS.md §1 class 2; `agent.tail_cut_resync`): once every
monster is dying, the real game's death timer runs against the queue behind the kill, and when it
expires first ``endBattle`` drops the rest (Reaper's heal behind two Thorns hits and Charon's
Ashes); the engine drains the queue first (R-DEATH). Once the bridge knows where the game's
timer cut the queue it records the cut (``cut_sets``: armed before the agent action that ended the
fight, both engines' bridge-only ``set_tail_cut``), and `rebuild_env` replays the env's actions
with it.

**The Courier's restock** (DESIGN §4.12 R-COURIER): the real game draws the restocked card's index
from the unseeded ``MathUtils.random``, the engine from its own seeded ``logic_unseeded``. Once the
bridge knows the game's value it adds an override (``unseeded_overrides``: draw ``n`` returns
``k``, both engines' bridge-only ``set_unseeded_overrides``) and `rebuild_env` replays the env's
actions from its seed with every override and every ``set_rng`` and ``set_card_cost`` at the point
it was taken: the episode the policy would have played on a game that drew those values.

**Where the shadow stops** (``stop``, the engine's protocol name): ``"act_end"`` (the default)
plays an act episode, Act 1 from Neow to the boss relic (the engine's ``ACT_END``) or a death;
``"none"`` (M5, ``launch --full-run``) a run episode, from Neow through the act transitions to the
run's ``VICTORY`` (the VictoryRoom after the Act-3 boss, after both at A20) or a death.

**The final act** (``final_act``; the bridge's heart runs, the user's default since 2026-10-07):
the env (``sts.final_act``) and the replica (``EngineEpisode(..., final_act=True)``) run with
``Settings.isFinalActAvailable`` on, as the real game does with the profile's three ``_WIN`` prefs
(`gamedir`): the keys (Recall, the burning elite's emerald key, a chest's sapphire key), and with all
three at the Act-3 boss SpireHeart's door into TheEnding, the run's ``VICTORY`` then the Heart's
death in the TrueVictoryRoom. Off (``launch --act3-only``), every config and episode is the one the
bridge played before (the API's default here: a caller names the final act).

**The class** (the multi-character port's step S9): the env's config may name ``sts.character``
(absent: the Ironclad); the replica is built as the same class (``EngineEpisode(...,
character)``), and ``Shadow.character`` names it. The real game is started as that class (`agent.start_command`,
branch ``mc/bridge-chars``): a network's class is its export's (``agent.json``'s ``env_config``), a random policy's
the job's (`with_character`, ``launch --character``).
"""

from __future__ import annotations

import copy
import json

import numpy as np

from sts_env._native import EngineEpisode, EnvEpisode

_MASK64 = (1 << 64) - 1


# The env's episode of each place the shadow stops (the engine's protocol names).
EPISODE = {"act_end": "act", "none": "run"}

# The base config of a shadow given none (`env_config`): the stage-1 run's.
DEFAULT_BASE = {"sts": {"episode": "act", "content": "masked:implemented"}, "stall_turns": 20}


def character_of(cfg: dict | None) -> str:
    """The class an env config plays (``sts.character``; absent: the Ironclad)."""
    return ((cfg or {}).get("sts") or {}).get("character", "ironclad")


def with_character(base: dict | None, character: str) -> dict | None:
    """``base`` (an env config, or None for `DEFAULT_BASE`) playing ``character`` (an env name: ``sts.character``): the
    Ironclad leaves ``base`` as it is (a config that names no class is the Ironclad's, byte for byte), another class is
    written into a copy."""
    if character == "ironclad" and character_of(base) == "ironclad":
        return base
    cfg = copy.deepcopy(base if base is not None else DEFAULT_BASE)
    cfg.setdefault("sts", {})["character"] = character
    return cfg


def env_config(ascension: int, base: dict | None = None, stop: str = "act_end", final_act: bool = False,
               free_kill: bool | None = None) -> dict:
    """The env config of a Neow start at ``ascension``: ``base`` (a run's env config, e.g. the
    exported network's ``agent.json["env_config"]``; by default the stage-1 run's) with every
    episode from Neow, an act episode for ``stop`` ``"act_end"`` and a run episode for ``"none"``
    (a checkpoint of either kind plays either: an act checkpoint never saw Acts 2-3, a run
    checkpoint's Act 1 is the same game). The scenario sampler's keys are dropped: a Neow start
    never reads them, and their file lives on the training box. ``sts.final_act`` is the shadow's
    ``final_act`` whatever ``base`` says (a heart-run checkpoint plays an act3-only run too), off
    written as ``false`` (the env's own default plays the final act in act and run episodes since
    track HEART-ROWS; module docs). ``free_kill`` True turns the env's free-kill export on
    (``sts.free_kill``: the HUD's detector, `sts_bridge.hud`; no network input, the detector plays
    only clones); None keeps ``base``'s. The caps are ``base``'s (a run checkpoint records the
    training defaults, the decision cap 3,000 and the turn cap 30 since 2026-10-12): the mirror
    plays by the same rules as training and evaluation, and a real fight that passes the cap ends
    the shadow TRUNCATED, a loss, which the user chose over a bridge-only exception (the run is
    then abandoned in the game; notes/communication-mod-notes.md "The decision cap"). The key
    forfeit (``sts.key_forfeit``, schema 1.25, a training rule) is always off: the real game plays a
    run on whether or not its keys can still be held, and the evaluation never forfeits either. The
    rules of play are ``base``'s, its keys or their absence kept as they are: a key left out plays the
    env's default, on for all four since 2026-11-01 (Match and Keep by rule since 2026-10-31), as in
    every other component, and only an explicit ``false`` turns a rule off. The reward-potion convention
    (``sts.auto_claim_potions``, 2026-10-20): the env claims each reward potion a free slot can hold as an
    auto-step, and the claim reaches the real game as the gold claim does (an engine input of
    `take_inputs`). The convention of no potion verbs at DECK_SELECT (``sts.deck_select_no_potions``,
    2026-10-27): a mask-only rule the env applies, so the shadow's mask and ``potions`` table
    (`EnvEpisode.observation`, the player's and the search's) leave USE_POTION and DISCARD_POTION out at
    a card grid, and the bridge never sends a potion input there; the engine's legal set and the inputs
    taken are the same. The afterstate nodes (``sts.afterstate_nodes``, 2026-10-28): out of combat the
    forced steps are the network's decisions with one counted action (the search never roots one), whose
    inputs are those the env applied by itself before. Match and Keep by rule (``sts.match_game_auto``):
    the env's picks are auto-steps the translator sends through its board (a run a human may play turns it off:
    `Shadow`'s ``match_picks``)."""
    if stop not in EPISODE:
        raise ValueError(f"stop {stop!r}: \"act_end\" (Act 1) or \"none\" (the whole run)")
    cfg = copy.deepcopy(base if base is not None else DEFAULT_BASE)
    sts = cfg.setdefault("sts", {})
    if sts.get("episode") not in ("act", "run"):
        raise ValueError("the shadow plays act or run episodes (episode = \"act\" or \"run\")")
    sts["episode"] = EPISODE[stop]
    for k in ("sampler", "scenarios", "scenario_pick"):
        sts.pop(k, None)
    sts["neow_fraction"] = 1.0
    sts["neow_ascension"] = [ascension]
    sts["final_act"] = bool(final_act)  # written either way: the env's own default plays it (HEART-ROWS)
    if free_kill is not None:
        sts["free_kill"] = bool(free_kill)
    sts.pop("key_forfeit", None)  # a training rule: the real game never forfeits (module docs)
    return cfg


# The live schema's ``decision_kind`` column, Match and Keep's code in it and the chest's (`rule_pick`; read once, when
# first needed).
_MATCH_KIND: tuple[int, int] | None = None


def rule_pick(obs: dict, mask, match: bool = True, chest: bool = False, claims: bool = False) -> int | None:
    """The action of a rule the release's env applies by itself, at a decision an env shows for a human's sake (None at
    any other decision; ``obs``' ``scalars.decision_kind``):

    - ``match``: Match and Keep's rule (`sts::mod`'s docs "Match and Keep by rule", the env's ``match_game_pick``) at a
      MATCH_GAME decision: the CHOOSE_OPTION action of the lowest face-down board position (the option rows are the
      engine's ``opt i``, enabled while card ``i`` is face down);
    - ``chest``: the closed chest's opening (``opt 0``) at a CHEST decision whose Proceed the env masks (``sts.chest_auto``
      false: exactly the chests the env's rule opens; a chest under Cursed Key, both actions in the mask, is the
      network's as ever);
    - ``claims``: the claim of a reward screen's gold or potion at a COMBAT_REWARD decision whose mask holds that claim
      alone (``sts.claims_auto`` false: exactly the items the env's rule claims, in its order; any policy takes the one
      action there, so only the advisor's display needs to know it for a rule's).

    So a pick made here is the input the env's own rule applies."""
    global _MATCH_KIND
    if _MATCH_KIND is None:
        from sts_env import VecEnv

        sch = VecEnv(1, num_threads=1).schema()
        kinds = list(sch.enums["decision_kind"])
        _MATCH_KIND = (sch.col("scalars", "decision_kind"), kinds.index("MATCH_GAME"), kinds.index("CHEST"),
                       kinds.index("COMBAT_REWARD"))
    col, match_code, chest_code, reward_code = _MATCH_KIND
    kind = int(np.asarray(obs["scalars"]).reshape(-1)[col])
    from sts_env.layout import CHOOSE_OPTION_BASE, CONFIRM, OPTION_ROWS

    m = np.asarray(mask).reshape(-1)
    if match and kind == match_code:
        rows = np.nonzero(m[CHOOSE_OPTION_BASE : CHOOSE_OPTION_BASE + OPTION_ROWS])[0]
        return int(CHOOSE_OPTION_BASE + rows[0]) if rows.size else None
    if chest and kind == chest_code and not m[CONFIRM] and m[CHOOSE_OPTION_BASE]:
        return int(CHOOSE_OPTION_BASE)
    if claims and kind == reward_code and not m[CONFIRM]:
        legal = np.nonzero(m)[0]
        if legal.size == 1 and CHOOSE_OPTION_BASE <= legal[0] < CHOOSE_OPTION_BASE + OPTION_ROWS:
            return int(legal[0])
    return None


def with_match_rule(policy, match: bool = True, chest: bool = False):
    """``policy(obs, mask) -> action`` with Match and Keep played by the rule and a closed chest opened (`rule_pick`):
    for the rollouts of a shadow whose env shows those decisions (`Shadow.match_rule`, `Shadow.chest_rule`), which the
    network never learned to make."""
    def play(obs, mask):
        a = rule_pick(obs, mask, match, chest)
        return policy(obs, mask) if a is None else a

    return play


def rules_of(sh) -> dict:
    """The rules a shadow's own play follows where its env shows a decision for a human's sake, as the keys the worker
    processes read (`with_rules`): ``match_rule``, ``chest_rule``, each only when on."""
    return {k: True for k in ("match_rule", "chest_rule") if getattr(sh, k, False)}


def with_rules(policy, m: dict):
    """``policy`` under the rules message ``m`` names (`rules_of`'s keys): itself when it names none."""
    match, chest = bool(m.get("match_rule")), bool(m.get("chest_rule"))
    return with_match_rule(policy, match, chest) if match or chest else policy


class Shadow:
    """The env and the engine replica at one seed (the game's long) and ascension, played to
    ``stop``, with the final act on or off (``final_act``; module docs) and the free-kill export
    as ``free_kill`` says (`env_config`).

    ``match_picks`` (a run a human may play: `agent.run_shadow` under ``job["manual_steps"]``): Match and Keep's picks
    are the env's decisions (``sts.match_game_auto`` false), so the human can flip any card and the env follows; where
    the config played them by the rule, ``match_rule`` is then True and the agent's own picks are still the rule's
    (`rule_pick`), never the network's, which never saw such a decision. Every other rule of play stays the config's,
    and a run that never meets the event is the same run, input for input.

    The same run leaves a closed chest to the human (``sts.chest_auto`` false, where the engine has the key: this
    fork's, built from crates/; the release's wheel does not, and the env then opens every chest as before):
    ``chest_rule`` is then True, the chest's opening is a step of the agent's (`rule_pick`: the input the env applied
    by itself), and a human's Proceed past the closed chest is an action the engine allows (`step`'s ``unmasked``).

    ``claims`` (the same run, where the reward screen's gold and potions are the human's to click:
    ``job["manual_claims"]``): the env claims nothing by itself (``sts.claims_auto`` false, where the engine has the
    key), ``claim_rule`` is then True, and each claim is a decision with the claim its one action, so the human may
    take the screen's items in any order (the relic before the potion below it: `step`'s ``unmasked``) and the agent
    follows click by click. (Before, the env had claimed them already and the bridge clicked what was left itself as
    soon as another item was taken: the user, 2026-12-05, "clicking a potion can also auto-pick the relic".)"""

    def __init__(self, seed: int, ascension: int, env_base: dict | None = None, stop: str = "act_end",
                 final_act: bool = False, free_kill: bool | None = None, match_picks: bool = False,
                 claims: bool = False):
        self.seed_u64 = seed & _MASK64
        self.seed = self.seed_u64 - (1 << 64) if self.seed_u64 >> 63 else self.seed_u64
        self.ascension = ascension
        self.stop = stop
        self.final_act = final_act
        self.cfg = env_config(ascension, env_base, stop, final_act, free_kill)
        self.match_rule = bool(match_picks) and bool(self.cfg["sts"].get("match_game_auto", True))
        if self.match_rule:
            self.cfg["sts"]["match_game_auto"] = False  # (the config's own false is the network's: its picks stand)
        content = self.cfg["sts"].get("content", "exact")
        self.chest_rule = self.claim_rule = False
        want = {}  # the fork's keys asked for, each with the attribute that says the env has it
        if match_picks and self.cfg["sts"].get("chest_auto", True):
            want["chest_auto"] = "chest_rule"
        if claims and self.cfg["sts"].get("claims_auto", True):
            want["claims_auto"] = "claim_rule"
        while True:
            for key in want:
                self.cfg["sts"][key] = False
            try:
                self.env = EnvEpisode(self.cfg, self.seed_u64)
                break
            except ValueError as e:
                bad = next((key for key in want if key in str(e)), None)
                if bad is None:
                    raise
                del self.cfg["sts"][bad]  # (an engine without the key: the release's wheel)
                del want[bad]
        for attr in want.values():
            setattr(self, attr, True)
        self._obs = self.env.observation()
        self.actions: list[int] = []
        # The replica embarks as the env's class (``sts.character``, absent: the Ironclad), so a
        # Neow start of another class has its twin (`EngineEpisode`'s ``character``).
        self.character = character_of(self.cfg)
        self.replica = EngineEpisode(self.seed, ascension, content, stop, final_act, self.character)
        self.taken = 0  # engine inputs of the env already taken (`take_inputs`)
        self.resyncs: list[dict] = []
        # Every `set_rng` as (agent actions taken then, name, s0, s1, counter): `rebuild_env`
        # replays them where they were taken.
        self.rng_sets: list[tuple[int, str, int, int, int]] = []
        # Every `set_card_cost` (the soul-race repair) as (agent actions taken then, pile, index,
        # cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn): replayed as `rng_sets`.
        self.card_sets: list[tuple[int, str, int, int, int, bool, bool]] = []
        # Every tail cut (`agent.tail_cut_resync`) as (agent actions taken before the action that
        # ended the fight, the action-manager updates the fight end's tail got): the cut is armed
        # there (`EnvEpisode.set_tail_cut`), replayed as `rng_sets`.
        self.cut_sets: list[tuple[int, int]] = []
        # The Courier's draws the real game made otherwise: (draw index, value), set on both.
        self.unseeded_overrides: list[tuple[int, int]] = []
        self.rebuilds = 0  # `rebuild_env` calls
        # The steps taken as a human's move (`step`'s ``unmasked`` and ``input``; `sts_bridge.advisor`), by index in
        # ``actions``: (unmasked, the input in place of the action's own or None). `rebuild_env` replays them the same way.
        self.unmasked: dict[int, tuple[bool, str | None]] = {}

    @property
    def done(self) -> bool:
        """The env's episode ended (terminal or truncated: a cap or the stall rule)."""
        return self.env.done

    @property
    def truncated(self) -> bool:
        return self.env.truncated

    @property
    def terminal(self) -> str | None:
        """The env's TERMINAL outcome (``DEATH``, ``ACT_END``; a run's ``VICTORY``), ``None``
        before it or truncated."""
        return self.env.terminal

    @property
    def inputs(self) -> list[str]:
        """Every engine input the env has applied, in order."""
        return self.env.inputs()

    def mask(self) -> np.ndarray:
        """The legal mask of the env's current decision (``ACTION_COUNT`` bytes)."""
        return self._obs["mask"][0]

    def observation(self) -> dict[str, np.ndarray]:
        """The env's observation tables at the current decision (batch dimension 1)."""
        return self._obs

    def rule_pick(self) -> int | None:
        """The agent's action at a Match and Keep pick under ``match_rule`` and at a closed chest under ``chest_rule``
        (`rule_pick`'s, the input the release's env applies by itself there); None anywhere else, and without the rules
        (the env makes no such decision, or the network makes it)."""
        if not (self.match_rule or self.chest_rule or self.claim_rule) or self.done:
            return None
        return rule_pick(self._obs, self.mask(), self.match_rule, self.chest_rule, self.claim_rule)

    def step(self, action: int, unmasked: bool = False, input: str | None = None) -> None:
        """Takes one agent action in the env; its engine inputs are then ``take_inputs()``. For the advisor (a
        human's move in the real game; `EnvEpisode.step`'s arguments, recorded in ``self.unmasked``): ``unmasked``,
        an action the engine allows though an env convention masks it; ``input``, the engine input the action
        applies in place of its own (another copy of a grid's identical cards)."""
        if self.done:
            raise RuntimeError("the env's episode is over")
        if not unmasked and not self.mask()[action]:
            raise ValueError(f"action {action} is masked out")
        human = unmasked or input is not None
        ended = self.env.step(int(action), unmasked, input) if human else self.env.step(int(action))
        if human:
            self.unmasked[len(self.actions)] = (unmasked, input)
        self.actions.append(int(action))
        if not ended:
            self._obs = self.env.observation()

    def take_inputs(self) -> list[str]:
        """The env's engine inputs not taken yet, in order (the replica has not applied them)."""
        inputs = self.env.inputs()
        new = inputs[self.taken :]
        self.taken = len(inputs)
        return new

    def set_rng(self, name: str, s0: int, s1: int, counter: int) -> None:
        """Sets RNG stream ``name`` (a Java field name) in the env's game and the replica: the
        bridge's resync from the real game after a frame-time hazard. The env must not have
        applied inputs past the replica's (``take_inputs`` all applied), or those inputs ran on the
        old stream."""
        self.env.set_rng(name, s0, s1, counter)
        self.replica.set_rng(name, s0, s1, counter)
        self.rng_sets.append((len(self.actions), name, s0, s1, counter))

    def set_card_cost(self, pile: str, index: int, cost: int, cost_for_turn: int, is_cost_modified: bool,
                      is_cost_modified_for_turn: bool) -> None:
        """Sets the cost fields of the card at ``index`` of the player's ``pile`` (``hand``,
        ``draw``, ``discard``, ``exhaust``: the canonical state's lists) in the env's game and the
        replica, and refreshes the policy's view (the env's mask and observation): the bridge's
        soul-race repair (`agent.SoulRace`). The env must be at the replica's decision (no env
        input past the replica's), or the pile is another state's; an env whose episode ended there
        (a cap or the stall rule) has no decision left and takes nothing."""
        self.replica.set_card_cost(pile, index, cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn)
        if self.env.done:
            return
        self.env.set_card_cost(pile, index, cost, cost_for_turn, is_cost_modified, is_cost_modified_for_turn)
        self.card_sets.append((len(self.actions), pile, index, cost, cost_for_turn, is_cost_modified,
                               is_cost_modified_for_turn))
        self._obs = self.env.observation()

    def sets(self) -> list[tuple]:
        """Every `set_rng`, `set_card_cost` and tail cut in the order to replay them, each with the
        agent action count it came after (``rng_sets``', ``card_sets``' and ``cut_sets``' entries; at
        one count the RNG sets first, then the cards', then the cut's arming: the three touch
        different fields)."""
        order = {"rng": 0, "card": 1, "cut": 2}
        return sorted([("rng", *r) for r in self.rng_sets] + [("card", *c) for c in self.card_sets]
                      + [("cut", *c) for c in self.cut_sets], key=lambda e: (e[1], order[e[0]]))

    def rebuild_env(self, overrides: list[tuple[int, int]]) -> EnvEpisode:
        """A new env of this seed and config with the unseeded ``overrides`` (`EnvEpisode.
        set_unseeded_overrides`) set from its start, then this env's actions replayed with every
        `set_rng`, `set_card_cost` and tail cut at the point it was taken (`sets`): exactly the
        episode a game that drew those values and cut those fight ends would have given the same
        actions (each override changes only its own draw). The inputs
        the replica has applied must come out the same (a ``RuntimeError`` otherwise; an action
        the rebuilt env refuses raises too, and so does a tail cut whose action ended no fight with
        its queue still busy). Changes nothing here: `use_env` adopts it."""
        env = EnvEpisode(self.cfg, self.seed_u64)
        env.set_unseeded_overrides(overrides)
        apply = {"rng": env.set_rng, "card": env.set_card_cost, "cut": env.set_tail_cut}
        sets = iter(self.sets())
        nxt = next(sets, None)
        for j, a in enumerate(self.actions + [None]):
            armed = False
            while nxt is not None and nxt[1] == j:
                apply[nxt[0]](*nxt[2:])
                armed = armed or nxt[0] == "cut"
                nxt = next(sets, None)
            if a is None:
                break
            if env.done:
                raise RuntimeError(f"the rebuilt env ended after {j} of {len(self.actions)} actions")
            if j in self.unmasked:
                env.step(a, *self.unmasked[j])
            else:
                env.step(a)
            if armed and env.tail_cut() != {"left": None, "cut": True}:
                raise RuntimeError(f"the rebuilt env's action {j} did not end a fight under its tail cut")
        applied = self.replica.step
        if env.inputs()[:applied] != self.env.inputs()[:applied]:
            raise RuntimeError(f"the rebuilt env's first {applied} inputs differ from the env's")
        return env

    def use_env(self, env: EnvEpisode, overrides: list[tuple[int, int]]) -> None:
        """Adopts ``env`` (`rebuild_env`'s, under ``overrides``): its inputs past the replica's
        are then `take_inputs`'s, and the observation is its decision's."""
        self.env = env
        self.unseeded_overrides = list(overrides)
        self.taken = self.replica.step
        if not env.done:
            self._obs = env.observation()
        self.rebuilds += 1

    def snapshot(self) -> dict:
        """The shadow as it stands, for `restore`: a copy of the replica, and how far every record of `step`, of the
        resyncs and of the rebuilds goes (`agent._play`'s step back into a room whose map the human closed again:
        neither engine has an input that undoes one; a local addition, 2026-12-05)."""
        return {"replica": self.replica.copy(), "actions": len(self.actions), "unmasked": dict(self.unmasked),
                "resyncs": len(self.resyncs), "rng_sets": len(self.rng_sets), "card_sets": len(self.card_sets),
                "cut_sets": len(self.cut_sets), "overrides": list(self.unseeded_overrides), "rebuilds": self.rebuilds}

    def restore(self, snap: dict) -> None:
        """The shadow back where `snapshot` took ``snap``: the replica is its copy (one restore a snapshot), the
        records are cut back to then, and the env is a new one that replayed the actions of until then
        (`rebuild_env`, then `use_env`: a copy of an env starts a new list of inputs, and `rebuild_env` reads the
        whole one). Nothing changes when that replay fails (the ``RuntimeError`` is raised)."""
        was = (self.replica, list(self.actions), self.unmasked, list(self.resyncs), list(self.rng_sets),
               list(self.card_sets), list(self.cut_sets))
        try:
            self.replica = snap["replica"]
            del self.actions[snap["actions"]:]
            self.unmasked = dict(snap["unmasked"])
            del self.resyncs[snap["resyncs"]:]
            del self.rng_sets[snap["rng_sets"]:]
            del self.card_sets[snap["card_sets"]:]
            del self.cut_sets[snap["cut_sets"]:]
            env = self.rebuild_env(snap["overrides"])
        except Exception:
            self.replica, self.unmasked = was[0], was[2]
            self.actions[:], self.resyncs[:], self.rng_sets[:], self.card_sets[:], self.cut_sets[:] = \
                was[1], was[3], was[4], was[5], was[6]
            raise
        self.use_env(env, snap["overrides"])

    def env_rng(self) -> dict:
        """The env's game's 13 RNG streams, ``{java name: (s0, s1, counter)}``."""
        return self.env.rng()

    def replica_state(self) -> dict:
        return json.loads(self.replica.state_json())


def heart_killed(state: dict) -> bool:
    """Whether a run's VICTORY state (canonical) is the Heart's death: the TrueVictoryRoom (TheEnding,
    act 4), not Act 3's VictoryRoom."""
    return state["room"]["class"].rsplit(".", 1)[-1] == "TrueVictoryRoom"


def simulate(seed: int, ascension: int, choose, env_base: dict | None = None, stop: str = "act_end",
             final_act: bool = False, free_kill: bool | None = None) -> dict:
    """The simulator's prediction for a seed: the env alone plays the run with ``choose(shadow)
    -> action`` to its end (``stop``, ``final_act``: module docs). Returns the terminal (``DEATH``,
    ``ACT_END``, a run's ``VICTORY``, or ``TRUNCATED``), the agent decisions, the engine inputs, and
    the floor and HP at the end (from the replica), and for a run (``stop`` ``"none"``) the act and,
    under the final act, whether the Heart died (``heart_killed``). ``free_kill``: `env_config`'s."""
    sh = Shadow(seed, ascension, env_base, stop, final_act, free_kill)
    while not sh.done:
        sh.step(choose(sh))
    for x in sh.take_inputs():
        sh.replica.act(x)
    st = sh.replica_state()
    out = {
        # A cap or the stall rule ends the env's episode while the game goes on.
        "terminal": "TRUNCATED" if sh.truncated or sh.terminal is None else sh.terminal,
        "decisions": len(sh.actions),
        "inputs": len(sh.inputs),
        "floor": st["run"]["floor"],
        "hp": st["player"]["hp"],
    }
    if stop != "act_end":
        out["act"] = st["run"]["act"]
        if final_act:
            out["heart_killed"] = out["terminal"] == "VICTORY" and heart_killed(st)
    return out
