"""A stand-in for the real game in game-free tests and dry runs: the CommunicationMod message of an
engine state (its canonical state), with what `sts_bridge.compare` reads and `Translator` uses, as
CommunicationMod builds them (its ``ChoiceScreenUtils.getCurrentChoiceType`` for the screen type,
``GameStateConverter`` for the fields). It checks the bridge's own logic (the comparator's screen
expectations at every decision kind, act crossings and the run's end, the translator's choices,
the agent loop), never CommunicationMod: the fake knows the engine's state by construction, so
what it says about the real game's screens is what the bridge assumes (notes/communication-mod-
notes.md says which of those rest on real messages).

- `dry_run` plays the shadow (`sts_bridge.shadow.Shadow`) as the bridge does against the message
  alone: every engine input translated, the replica applying it, the fake of the replica's next
  state compared equal.
- `FakeGame` is the other end of `agent.Link` over an engine episode of its own: `agent.run_shadow`
  plays it end to end (the main menu's `start`, each command matched to the engine input it
  translates, `wait`, Calling Bell's tip at act crossings on request, the bridge mod's `playtime`
  and version marker).
- ``RECORDED`` (tests/data/recorded_runs.json): small recorded action lists (an Act-1 win, an A0
  VICTORY, an A20 VICTORY through the double boss, heart runs) that the tests replay through both.

**The final act** (heart runs; `sts_bridge.shadow`'s ``final_act``): the message carries
CommunicationMod's ``keys``, a reward screen's ``SAPPHIRE_KEY`` (with its ``link`` relic) and
``EMERALD_KEY`` items, Recall among the campfire's options (by class name, as any option), TheEnding's
map with the boss from row 2 (`ChoiceScreenUtils.bossNodeAvailable`), and after the Heart the
TrueVictoryRoom's VictoryScreen (``GAME_OVER``, ``victory``); with the bridge mod's version 4 its
``selfsts`` fields (``final_act``, ``emerald_nodes``, ``flip_horizontal``). SpireHeart's door has no
message of its own (the DOOR_UNLOCK screen sends none): the click after its last page answers with
TheEnding's first map, as the real game's next state.

    OMP_NUM_THREADS=1 uv run python -m sts_bridge.tests.fake_game MODEL_DIR [MODEL_DIR ...] --n 32 \\
        [--ascension 0,20] [--act] [--act3-only] [--seek-keys] [--take-free-kills] [--procs 16] [--max-decisions 6000]
        [--max-seconds 120] [--record FILE --want VICTORY|HEART|HEART_KILLED|ACT_END|ETHEREAL] [--end-to-end]
    OMP_NUM_THREADS=1 uv run python -m sts_bridge.tests.fake_game --policy random --character watcher --act --n 3 \\
        [--ascension 0,20] [--end-to-end]

**The random policies** (``--policy random`` or ``biased``, `agent.choose_random` from the run's seed; no network):
the class ``--character`` (default the Ironclad) plays, as ``launch --policy random --character`` does: a new
class's mechanics through the bridge before a network of its own exists (the user, 2026-11-24: the random policy
first, Act 1 first). With ``--policy net`` a class is the export's own (a ``--character`` naming another is refused).
**``--end-to-end``**: each run goes through `agent.run_shadow` against `FakeGame` (the bridge mod's version 18) as
the real game's bridge plays it, from the main menu's ``start CLASS``, instead of `dry_run`; its line counts the
commands sent and gives the first.

plays ``--n`` seeds per network and ascension greedily (``Net.greedy``), whole runs unless ``--act``,
heart runs (the final act on) unless ``--act3-only``, and prints one line per run and a summary (exit
1 on any difference). numpy's BLAS threads must be 1 (``OMP_NUM_THREADS``) when several processes
share a box. ``--seek-keys`` (heart runs; a test device for recording runs that reach the Heart, as
the Rust suite's key-seeking walks): the network's greedy action, except that on the map it heads for
the burning elite while the emerald key is missing, at a campfire it takes Recall while the ruby key is
missing (HP at half or more, or in Act 3), and on a reward screen it takes a key item.
``--take-free-kills``: the bridge's free-kill takes (`sts_bridge.take`, launch's default; off here,
where the network is measured), counted in the summary. ``--search off|combat|all`` (default off
here; ``default``: the network's own trained setting, launch's default) plays with the play-time
search (`sts_bridge.search`, launch's knobs ``--search-k``, ``--search-beta``, ``--search-macro-beta``,
``--search-max-plies``, ``--search-macro-max-plies``, ``--search-seed``; ``--search-procs`` workers per
run, default 0: the runs themselves are the processes), its cost and changes in the summary;
``--max-seconds`` then defaults to 3600. ``--record``
writes, per network and ascension, the shortest run whose outcome is ``--want`` (at A20 a VICTORY
must pass both Act-3 bosses; ``HEART`` a run that entered the Heart's fight, ``HEART_KILLED`` one that
killed it) as a recorded action list (`RECORDED`'s format).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from sts_bridge.compare import EVENT_ID, PLAYER_CLASS, compare, grid_cards, last_card_type
from sts_bridge.translate import Translator, Unsupported, _match_position

RECORDED = Path(__file__).resolve().parent / "data" / "recorded_runs.json"

_SCREEN = {
    "COMBAT_TURN": "NONE",
    "HAND_SELECT": "HAND_SELECT",
    "GRID_SELECT": "GRID",
    "CARD_CHOICE": "CARD_REWARD",
    "CARD_REWARD": "CARD_REWARD",
    "NEOW": "EVENT",
    "EVENT": "EVENT",
    "MATCH_GAME": "EVENT",
    "COMBAT_REWARD": "COMBAT_REWARD",
    "BOSS_RELIC": "BOSS_REWARD",
    "CAMPFIRE": "REST",
    "CHEST": "CHEST",
}


def _xs128_step(state: list[int], n: int) -> list[int]:
    """``state`` ``[s0, s1, counter]`` stepped ``n`` draws (RandomXS128.nextLong; every draw of a
    game Random is one step, `agent.xs128_ahead`)."""
    m = (1 << 64) - 1
    a, b = state[0] & m, state[1] & m
    for _ in range(n):
        x, y = a, b
        x ^= (x << 23) & m
        a, b = y, (x ^ y ^ (x >> 17) ^ (y >> 26)) & m
    return [v - (1 << 64) if v >> 63 else v for v in (a, b)] + [state[2] + n]


def _cls(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def screen_type(eng: dict, kind: str, outcome: str | None) -> str:
    """CommunicationMod's screen type (`ChoiceScreenUtils.getCurrentChoiceType`) at the engine's
    decision ``kind``."""
    if kind == "TERMINAL":
        # DEATH: the death screen; ACT_END (an act episode's): the next act's map; VICTORY: the
        # Spire Heart's dialog, or after the Heart the TrueVictoryRoom's VictoryScreen.
        if outcome == "VICTORY" and _cls(eng["room"]["class"]) == "TrueVictoryRoom":
            return "GAME_OVER"
        return {"DEATH": "GAME_OVER", "ACT_END": "MAP"}.get(outcome, "EVENT")
    if kind == "MAP" and eng["ui"]["screen"] != "MAP":
        # A done room's Proceed: no screen up, so the room decides.
        room = _cls(eng["room"]["class"])
        if room in ("TreasureRoom", "TreasureRoomBoss"):
            return "CHEST"
        if room == "RestRoom":
            return "REST"
        if room == "ShopRoom":
            return "SHOP_ROOM"
        return "EVENT" if eng["room"].get("event") else "COMPLETE"
    if kind == "MAP":
        return "MAP"
    if kind == "SHOP":
        return "SHOP_SCREEN" if eng["ui"]["screen"] == "SHOP" else "SHOP_ROOM"
    return _SCREEN[kind]


def _card(eng: dict, o: int, handles: dict[int, int] | None = None) -> dict:
    """A card as CommunicationMod writes it; its uuid the card's arena handle when ``handles`` (ordinal
    to handle: `FakeGame`'s combat piles) has it, stable as the real game's, else its ordinal."""
    c = eng["cards"][o]
    uuid = f"c{handles[o]}" if handles and o in handles else f"u{o}"
    out = {"id": c["id"], "name": c["id"], "upgrades": c["times_upgraded"], "cost": c["cost_for_turn"],
           "ethereal": c["is_ethereal"], "uuid": uuid}
    if c.get("misc"):
        out["misc"] = c["misc"]  # (GameStateConverter writes it when it is not 0: Ritual Dagger, Genetic Algorithm)
    return out


def _orb(o: dict, i: int) -> dict:
    """An orb slot as CommunicationMod writes it (``convertOrbToJson``: ``id``, ``name``, ``evoke_amount``,
    ``passive_amount``). An empty slot has no ``id`` at an even place: the ``EmptyOrbSlot`` of the no-arg constructor
    (a new slot, an evoked one) has a null ``ID``, which Gson drops; the ``(x, y)`` one's is ``"Empty"``
    (J:orbs/EmptyOrbSlot.java:16-34). Both kinds appear in a fight with two empty slots or more."""
    out = {"id": o["id"], "name": "Orb Slot" if o["id"] == "Empty" else o["id"], "evoke_amount": o["evoke_amount"],
           "passive_amount": o["passive_amount"]}
    if o["id"] == "Empty" and i % 2 == 0:
        del out["id"]
    return out


# The classes CommunicationMod's ``start`` takes (``PlayerClass`` names without case, and ``silent``), as the env names them.
START_CLASS = {"ironclad": "ironclad", "the_silent": "silent", "silent": "silent", "defect": "defect", "watcher": "watcher"}


def _cards(eng: dict, ordinals, handles: dict[int, int] | None = None) -> list[dict]:
    return [_card(eng, o, handles) for o in ordinals or []]


def _id(x) -> str:
    return x["id"] if isinstance(x, dict) else x


def message(eng: dict, kind: str, outcome: str | None, legal: list[str], seed: int, board: list[int] | None = None,
            *, playtime: float | None = None, mod: dict | None = None, beyond_events: bool = False,
            exhaust: list[int] | None = None, handles: dict[int, int] | None = None, character: str = "ironclad") -> dict:
    """The CommunicationMod message of the engine's state ``eng`` at decision ``kind`` (``legal``
    its inputs; ``board``: a Match and Keep board's construction indices, `Translator.board`).
    ``playtime`` and ``mod`` (``{"version"}``) are the bridge mod's fields (version 2 on), left
    out when None; from version 4 ``mod`` gains the final act's fields from the engine's state
    (module docs; a ``flip_horizontal`` already in ``mod`` is the game's own), from version 18 the stance and the other
    characters' counters (`compare.mod_fields`; a key already in ``mod`` is the game's own); ``character``: the class the
    game plays (CommunicationMod's ``class``, `compare.PLAYER_CLASS`); in combat the player's ``orbs`` (`_orb`) and every
    card's ``misc`` when it is not 0, as CommunicationMod writes them; ``beyond_events``:
    every Act-3 map choice is a `?` room (the engine's state has no map symbols; by default none
    is); ``exhaust``: the game's exhaust pile order (ordinals; the engine's by default), which a
    grid of its cards (Exhume's) follows too; ``handles``: the combat cards' arena handles by ordinal
    (`FakeGame`'s: stable uuids, as the real game's; the ordinals by default)."""
    p, run, room, ui = eng["player"], eng["run"], eng["room"], eng["ui"]
    exhaust = list(p["exhaust"]) if exhaust is None else exhaust
    st = screen_type(eng, kind, outcome)
    opts = [x for x in legal if x.startswith("opt ")]
    act_end = kind == "TERMINAL" and outcome == "ACT_END"
    gs = {
        "seed": seed,
        "screen_type": st,
        # After the Heart: the VictoryScreen opened at the cutscene's end (`Cutscene.openVictoryScreen`).
        "screen_name": "MAP" if act_end else "VICTORY" if st == "GAME_OVER" and outcome == "VICTORY" else ui["screen"],
        "current_hp": p["hp"],
        "max_hp": p["max_hp"],
        "gold": p["gold"],
        "floor": run["floor"],
        "act": run["act"] + 1 if act_end else run["act"],  # ACT_END: the game is in the next act
        "ascension_level": run["ascension"],
        "act_boss": run["boss_key"],
        "room_type": "EmptyRoom" if act_end else _cls(room["class"]),
        "room_phase": room["phase"],
        "deck": _cards(eng, p["master_deck"], handles),
        "relics": [{"id": r["id"], "name": r["id"], "counter": r["counter"]} for r in p["relics"]],
        "potions": [{"id": q["id"], "name": q["id"]} if q else {"id": "Potion Slot", "name": "Potion Slot"} for q in p["potions"]],
        "rng": {k: v for k, v in eng["rng"].items() if v is not None},  # Gson drops nulls
        "class": PLAYER_CLASS[character],
    }
    fa = run.get("final_act") or {}
    gs["keys"] = {k: bool(fa.get(f"has_{k}_key", False)) for k in ("ruby", "emerald", "sapphire")}
    if playtime is not None:
        gs["playtime"] = playtime
    if mod is not None:
        gs["selfsts"] = dict(mod)
        if mod.get("version", 1) >= 4:
            gs["selfsts"].setdefault("communication_mod", "1.2.1")
            gs["selfsts"]["final_act"] = "final_act" in run
            gs["selfsts"]["emerald_nodes"] = [list(n) for n in fa.get("emerald_nodes", [])]
            gs["selfsts"].setdefault("flip_horizontal", p["flip_horizontal"])
        if mod.get("version", 1) >= 18:  # (RngStatePatch's reads: compare.mod_fields)
            am = eng.get("am") or {}
            for k, v in (("stance", (p.get("stance") or {}).get("id", "Neutral")), ("max_orbs", p.get("max_orbs", 0)),
                         ("mantra_gained", am.get("mantra_gained", 0)),
                         ("channeled", dict(am.get("orbs_channeled_this_combat") or {})),
                         ("last_card_type", last_card_type(eng))):
                gs["selfsts"].setdefault(k, v)
    if room["phase"] == "COMBAT" and kind != "TERMINAL":
        monsters = []
        for m in eng["monsters"]:
            mv = m["move"]
            monsters.append({
                "id": m["id"], "name": m["id"], "is_gone": m["is_dying"] or m["half_dead"] or m["is_escaping"],
                "current_hp": m["hp"], "max_hp": m["max_hp"], "block": m["block"],
                "powers": [{"id": q["id"], "amount": q["amount"]} for q in m["powers"]],
                "intent": m["intent"], "move_id": mv["next_move"], "move_base_damage": mv["base_damage"],
                "move_adjusted_damage": m["intent_dmg"] if mv["base_damage"] > 0 else mv["base_damage"],
                "move_hits": mv["multiplier"] if mv["is_multi_damage"] else 1,
            })
        gs["combat_state"] = {
            "player": {"block": p["block"], "energy": p["energy"],
                       "powers": [{"id": q["id"], "amount": q["amount"]} for q in p["powers"]],
                       "orbs": [_orb(o, i) for i, o in enumerate(p.get("orbs") or [])]},
            "hand": _cards(eng, p["hand"], handles), "draw_pile": _cards(eng, p["draw"], handles),
            "discard_pile": _cards(eng, p["discard"], handles), "exhaust_pile": _cards(eng, exhaust, handles),
            "monsters": monsters, "turn": 1,
        }
    ss: dict = {}
    choices: list[str] = []
    if st == "CARD_REWARD" and "card_reward" in ui:
        ss["cards"] = _cards(eng, ui["card_reward"]["reward_group"], handles)
        choices = [c["name"] for c in ss["cards"]] + (["bowl"] if kind == "CARD_REWARD" and opts else [])
    elif st == "COMBAT_REWARD" and "combat_reward" in ui:
        ss["rewards"] = []
        for r in ui["combat_reward"]["rewards"]:
            item = {"reward_type": r["type"]}
            if r["type"] in ("GOLD", "STOLEN_GOLD"):
                item["gold"] = r["gold"] + r["bonus_gold"]
            elif r["type"] == "RELIC":
                item["relic"] = {"id": _id(r["relic"]), "name": _id(r["relic"])}
            elif r["type"] == "POTION":
                item["potion"] = {"id": _id(r["potion"]), "name": _id(r["potion"])}
            elif r["type"] == "SAPPHIRE_KEY" and r.get("relic_link") is not None:
                linked = _id(ui["combat_reward"]["rewards"][r["relic_link"]]["relic"])
                item["link"] = {"id": linked, "name": linked}
            ss["rewards"].append(item)
        choices = [r["reward_type"].lower() for r in ss["rewards"]]
    elif st == "SHOP_SCREEN" and "shop" in ui:
        sh = ui["shop"]
        prices = list(sh["prices"]["colored"]) + list(sh["prices"]["colorless"])
        ss["cards"] = [{**_card(eng, o, handles), "price": pr} for o, pr in
                       zip(list(sh["colored_cards"]) + list(sh["colorless_cards"]), prices)]
        ss["relics"] = [{"id": r["id"], "name": r["id"], "price": r["price"]} for r in sh["relics"]]
        ss["potions"] = [{"id": q["id"], "name": q["id"], "price": q["price"]} for q in sh["potions"]]
        ss["purge_available"], ss["purge_cost"] = sh["purge_available"], sh["actual_purge_cost"]
        choices = (["purge"] if ss["purge_available"] and p["gold"] >= ss["purge_cost"] else []) + [
            x["name"] for k in ("cards", "relics", "potions") for x in ss[k] if x["price"] <= p["gold"]]
    elif st == "SHOP_ROOM":
        choices = ["shop"]
    elif st == "GRID" and "grid" in ui:
        target = grid_cards(eng) or []
        if target and set(target) <= set(p["exhaust"]):
            target = [o for o in exhaust if o in target]  # the game's order
        ss["cards"], ss["selected_cards"] = _cards(eng, target, handles), _cards(eng, ui["grid"]["selected"], handles)
        ss["confirm_up"] = bool(ui["grid"].get("confirm_screen_up") or ui["grid"].get("is_just_for_confirming"))
        for k in ("num_cards", "any_number", "for_upgrade", "for_transform", "for_purge"):  # (GameStateConverter.getGridState)
            if k in ui["grid"]:
                ss[k] = ui["grid"][k]
        choices = [c["name"] for c in ss["cards"]]
    elif st == "HAND_SELECT" and "hand_select" in ui:
        ss["max_cards"] = ui["hand_select"]["num_cards_to_select"]
        ss["selected"] = _cards(eng, ui["hand_select"]["selected"], handles)
        choices = [c["name"] for c in _cards(eng, p["hand"], handles)]
    elif st == "GAME_OVER" and kind == "TERMINAL" and outcome == "VICTORY":  # the Heart's: the VictoryScreen
        ss = {"score": 0, "victory": True}
    elif st == "EVENT" and kind == "TERMINAL":  # VICTORY: the VictoryRoom's Spire Heart
        ss = {"event_name": "Spire Heart", "event_id": "Spire Heart",
              "options": [{"label": "Proceed", "disabled": False, "choice_index": 0}]}
        choices = ["proceed"]
    elif st == "EVENT" and _cls(room["class"]) == "VictoryRoom":
        # SpireHeart's pages with the three keys (one button each; the dump has no VictoryRoom event).
        ss = {"event_name": "Spire Heart", "event_id": "Spire Heart",
              "options": [{"label": f"option {i}", "text": f"[option {i}]", "disabled": False, "choice_index": i}
                          for i in range(len(opts))]}
        choices = [o["label"] for o in ss["options"]]
    elif st == "EVENT" and room.get("event"):
        ev = room["event"]
        if kind == "MATCH_GAME":
            cards = ev["f"]["cards"]
            board = board if board is not None and len(board) == len(cards) else list(range(len(cards)))
            face_down = [int(x.split()[1]) for x in opts]
            choices = [f"card{q}" for q in sorted(_match_position(board[k]) for k in face_down)]
            ss["options"] = [{"label": c, "disabled": False, "choice_index": i} for i, c in enumerate(choices)]
        elif ev.get("dialog_options") and kind in ("NEOW", "EVENT"):
            ss["options"], k = [], 0
            for i, disabled in enumerate(ev["dialog_options"]):
                o = {"label": f"option {i}", "text": f"[option {i}]", "disabled": disabled}
                if not disabled:
                    o["choice_index"], k = k, k + 1
                ss["options"].append(o)
            choices = [o["label"] for o in ss["options"] if not o["disabled"]]
        else:  # no dialog shown: CommunicationMod's stand-ins, one per choice
            ss["options"] = [{"label": f"choice {i}", "disabled": False, "choice_index": i} for i in range(len(opts))]
            choices = [o["label"] for o in ss["options"]]
        ss["event_name"] = _cls(ev["class"])
        ss["event_id"] = EVENT_ID.get(_cls(ev["class"]), "")
    elif st == "BOSS_REWARD" and "boss_relic" in ui:
        ss["relics"] = [{"id": r, "name": r} for r in ui["boss_relic"]["relics"]]
        choices = [r["name"] for r in ss["relics"]]
    elif st == "REST" and "campfire" in room:
        usable = [_cls(b["class"]).removesuffix("Option").lower() for b in room["campfire"]["buttons"] if b["usable"]]
        ss["rest_options"] = usable if room["phase"] != "COMPLETE" else []
        choices = list(ss["rest_options"])
    elif st == "CHEST":
        choices = ["open"] if opts else []
    elif st == "MAP" and not act_end:
        node = run["curr_map_node"]
        if node is not None:
            ss["current_node"] = {"x": node[0], "y": node[1]}
        # `bossNodeAvailable`: row 14, or row 2 of TheEnding (the elite before the Heart).
        boss = ui.get("map", {}).get("at_boss", False) or (run["act"] == 4 and node is not None and node[1] == 2)
        ss["boss_available"] = bool(boss and len(opts) == 1)
        symbol = "?" if beyond_events and run["act"] == 3 else "M"
        ss["next_nodes"] = [] if ss["boss_available"] else [{"x": i, "y": 0, "symbol": symbol} for i in range(len(opts))]
        choices = ["boss"] if ss["boss_available"] else [f"x={i}" for i in range(len(opts))]
    gs["screen_state"] = ss
    gs["choice_list"] = choices
    return {"in_game": True, "ready_for_command": True, "available_commands": ["choose", "proceed", "wait", "state"],
            "game_state": gs}


def dry_run(sh, choose, max_decisions: int = 6000, max_seconds: float = 120.0) -> dict:
    """Plays shadow ``sh`` with ``choose(sh) -> action`` to its end as `agent.run_shadow` does,
    against the fake game's message (module docs): before every engine input the fake of the
    replica's state is compared and the input translated; at the end the TERMINAL state is
    compared. Raises AssertionError on a difference. ``max_decisions`` agent decisions and
    ``max_seconds`` at most (outcome ``LIMIT``: a loop inside one turn, such as Hex, Medical Kit
    and Dark Embrace playing Dazed at 0 energy, runs to the env's decision cap otherwise (3,000 applied steps since 2026-10-12),
    ever slower as its cards pile up: 6,000 decisions took 10 minutes). The message carries the
    bridge mod's version-18 fields, so a heart run compares the burning nodes and the facing too, and every run the
    class (the shadow's), the orbs, the stance and the other characters' counters and the cards' ``misc``.
    Returns counts (inputs, commands per verb, decision kinds), the acts seen, the end (under the
    final act the keys held, whether the Heart's fight was entered and whether it died), and the
    agent's actions."""
    import time

    from sts_bridge.agent import EtherealOrder

    t0 = time.monotonic()
    tr = Translator()
    seen_kinds: dict[str, int] = {}
    verbs: dict[str, int] = {}
    acts: set[int] = set()
    eo, ethereal, exhume = EtherealOrder(), 0, 0
    heart_fight = False

    def check() -> dict:
        nonlocal heart_fight
        eng = sh.replica_state()
        kind, outcome, legal = sh.replica.kind, sh.replica.outcome, sh.replica.legal
        heart_fight |= any(m.get("id") == "CorruptHeart" for m in eng.get("monsters") or [])
        cm = message(eng, kind, outcome, legal, sh.seed, tr.board, mod={"version": 18}, character=sh.character)
        diffs = compare(eng, kind, outcome, cm, legal=legal, seed=sh.seed, character=sh.character)
        assert diffs == [], f"input {sh.replica.step} at {kind}: {diffs}"
        return {"eng": eng, "cm": cm}

    limited = False
    while True:
        for x in sh.take_inputs():
            kind = sh.replica.kind
            got = check()
            seen_kinds[kind] = seen_kinds.get(kind, 0) + 1
            acts.add(got["eng"]["run"]["act"])
            assert x in sh.replica.legal, f"the env's input {x!r} is not legal on the replica at {kind}"
            cmd = tr.command(x, kind, got["eng"], got["cm"]["game_state"], sh.replica.legal)
            verbs[cmd.split()[0]] = verbs.get(cmd.split()[0], 0) + 1
            target = grid_cards(got["eng"]) if kind == "GRID_SELECT" else None
            if eo.active and target and x.startswith("pick grid ") and set(target) <= set(got["eng"]["player"]["exhaust"]):
                exhume += 1  # a pick on a grid of the exhaust pile under the tolerance
            sh.replica.act(x)
            after = sh.replica_state()
            ethereal += eo.update(got["eng"], after)
            tr.after(kind, after, sh.replica.kind)
        st = sh.replica_state()
        apart = [n for n, v in sh.env_rng().items() if list(v) != st["rng"][n]]
        assert not apart, f"the env's and the replica's streams differ: {apart}"
        if sh.replica.kind == "TERMINAL" or sh.done:
            break
        if len(sh.actions) >= max_decisions or time.monotonic() - t0 > max_seconds:
            limited = True
            break
        sh.step(choose(sh))
    end = check()["eng"]
    outcome = "LIMIT" if limited else sh.replica.outcome if sh.replica.kind == "TERMINAL" else "TRUNCATED"
    out = {"inputs": sh.replica.step, "decisions": len(sh.actions), "kinds": seen_kinds, "verbs": verbs,
           "acts": sorted(acts), "outcome": outcome, "env_terminal": sh.terminal, "act": end["run"]["act"],
           "floor": end["run"]["floor"], "hp": end["player"]["hp"], "ethereal": ethereal, "exhume": exhume,
           "actions": list(sh.actions)}
    if "final_act" in end["run"]:
        fa = end["run"]["final_act"]
        out.update(keys=[k for k in ("ruby", "emerald", "sapphire") if fa[f"has_{k}_key"]], heart_fight=heart_fight,
                   heart_killed=outcome == "VICTORY" and _cls(end["room"]["class"]) == "TrueVictoryRoom")
    return out


class FakeGame:
    """The game's end of `agent.Link` (``send``, ``recv``, ``log``) over an engine episode of its
    own (`message` of its state): what `agent.run_shadow` plays in an end-to-end test.

    It starts at the main menu; ``start CLASS A SEED`` begins the run (``EngineEpisode`` at
    ``content`` and ``stop``, as that class: `START_CLASS`, CommunicationMod's names; ``start_as``, when given, is the
    class the game starts whatever the command names: a planted class difference). Each command is matched to the one legal engine input whose
    translation (a `Translator` kept in step, as the bridge's) it is, and that input is applied;
    a command no input translates to is refused as CommunicationMod refuses one (``error``).
    ``wait N`` and ``state`` answer the same state, ``wait N`` adding N/60 s to the playtime; every
    other command adds ``seconds_per_command``.

    - ``tip``: Calling Bell's tip after every input that leaves a boss chest into the next act (as
      if three relic items were left on its reward screen; not SpireHeart's door): the FTUE screen until
      `agent.TIP_GOT_IT`, then the reward screen until ``proceed``, then the next act.
    - ``beyond_events``: every Act-3 map choice is a `?` room (`message`), so the bridge's Secret
      Portal hold runs.
    - ``mod``: the bridge mod's version: 2 and later report ``playtime`` and ``selfsts`` (version 2
      with the O6 patch's ``o6`` flag, gone in 3: R-SHARD, 2026-10-07), 1 neither; 18 and later the stance and the
      other characters' counters (`message`).
    - ``shuffle_exhaust``: the real game's end-of-turn shuffle (R-ETHEREAL): after an input that
      ends a turn with two or more distinct exhausting cards in hand (`agent.EtherealOrder`'s rule)
      the cards it exhausted join the game's exhaust pile in reverse order, for the rest of the
      combat; a grid of the pile (Exhume's) shows that order, and its ``choose`` names the game's
      index.
    - ``final_act``: the game's final act (the profile's ``_WIN`` overlay): its engine episode runs
      with it, and the bridge mod's version 4 reports it (``selfsts.final_act``).
    - ``facing_patch``: the bridge mod's Surrounded facing patch (version 4); without it the game's
      ``flip_horizontal`` stays false, as CommunicationMod's own ``play`` and ``potion use`` leave it.
    - ``ai_behind_at_boss_end``: the real game's cut of a queued half-dead Darkling turn
      (DEVIATIONS §1 class 8; `agent.HazardTracker`'s ``darkling_queue``), as a perturbation the
      recorded runs can reach: at the first input that ends a boss fight that drew ``aiRng``, the
      game's stream goes back one draw (one RollMove's draw fewer than the engine's, within the
      0-2 measured for the cut), and the game plays on from there (an act's boss: no monster
      rolls before the act's end).
    - ``courier``: the real game's unseeded Courier restock (DESIGN §4.12 R-COURIER;
      `agent.courier_resync`): a colored card bought under The Courier restocks another card than
      the engine's, through an override of the purchase's draw (``set_unseeded_overrides``) to a
      fixed other value (`_courier_act`; ``courier_picks``), and the game plays on from there. A
      dict ``{draw: value}`` names the game's values of those draws (a recorded game's).
    - ``rng_at``: ``{inputs: (stream, s0, s1, counter)}``, the game's stream once its engine has
      applied that many inputs (a recorded game's Discovery drift, DEVIATIONS §5, which the bridge
      resyncs).
    - ``discovery_burn``: the real game's per-frame generations (DESIGN V20; `agent.discovery_replay`),
      which an engine episode cannot make: at the pick or skip of a DiscoveryAction's screen the
      game's ``cardRandomRng`` first moves on that many draws (the sets the game throws away: 13
      sets, 39 draws or more, at 60 fps), so the input's own two sets and whatever it draws after
      them (Dead Branch's card) come from the drifted stream; ``burns`` lists each (the input count
      before it, the draws). The game plays on from there. A dict ``{inputs: draws}`` burns at the pick or
      skip its engine applies after that many inputs alone (a recorded game's one pick, the others its
      ``rng_at``).
    - ``soul_last``: ``{inputs: (pile, index)}`` or ``{inputs: (pile, index, seconds)}``, the other
      side of a soul race (`agent.SoulRace`): once its engine has applied that many inputs, the card
      at that place of the canonical state takes its soul's reset (``costForTurn`` its ``cost``,
      ``isCostModifiedForTurn`` false: its own engine's ``set_card_cost``), as when the soul lands
      after the card's draw; with ``seconds``, only once the playtime is that far past the input's
      command (at a ``wait`` or ``state``, or before the next command), as when the soul lands after
      CommunicationMod's report. The game plays on from there. Without it the fake never races: it
      reports the engine's own cards.
    - ``discard_souls``: seconds, the real game's soul in flight (`agent.PileResets`' discard pile): each card a ``play``
      puts in the discard pile carries its soul for that long after the play's command (the real game's flight is
      at most ~1.62 s); a card that leaves the discard pile while its soul flies (Liquid Memories' pick, by the
      command's playtime) takes the soul's reset where it now lies (``costForTurn`` its ``cost``,
      ``isCostModifiedForTurn`` false: ``set_card_cost``), as the soul's next update does in the game
      (J:cards/Soul.java:183-233, 239-260); ``souls_cut`` lists each reset that changed a card (the input count, the
      card, its place, the engine's cost fields before it; a card the shuffle takes from the pile in flight was
      reset at its discard already). The game plays on from there. Without it no soul flies. With ``mod`` 11 the
      bridge mod's ``selfsts.souls`` lists the cards whose soul still flies at the message's playtime.
    - ``exhaust_effects``: seconds, the real game's ExhaustCardEffect (`agent.PileResets`' exhaust pile): each card an
      input puts in the exhaust pile has its reset pending for that long after the input's command (the real game's
      1.0 s); a card that leaves the exhaust pile before (Exhume's pick) takes the reset where it now lies (``costForTurn``
      its ``cost``: under Corruption Exhume's 0 lost), as the effect's end does in the game
      (J:vfx/cardManip/ExhaustCardEffect.java:35-42); ``souls_cut`` lists each (``from``: ``exhaust``). With ``mod`` 12
      ``selfsts.souls`` lists those cards too.
    - ``tail_cut``: ``{inputs: updates}``, the real game's death timer running out on the queue
      behind a kill (docs/DEVIATIONS.md §1 class 2; `agent.tail_cut_resync`): the input its engine
      applies after that many inputs runs with the fight end's tail cut after ``updates`` calls of
      the action manager's ``update()`` (its own engine's ``set_tail_cut``), so what the queue
      still held is dropped (Reaper's heal); ``tail_cuts`` lists each (the input count before it,
      the updates, whether a busy queue was cut). The game plays on from there. Without it the
      fake's fights end as the engine's do, the queue drained.
    - ``human`` and ``autoplay``: the advisor (`sts_bridge.advisor`; the bridge mod's version 13 reports
      ``selfsts.autoplay``, here ``autoplay``): ``human(game, command)`` is asked at every command of a run and answers
      ``"toggle"`` (the hotkey: ``autoplay`` flips, the command then runs), an engine input (the human's click: only at
      a ``wait`` or ``state`` while ``autoplay`` is off; the input is applied in place of the wait's answer, as
      CommunicationMod reports the state a click settles into), a list of engine inputs (clicks the game reports as
      one state, the last one's: a second card queued while the first resolved) or None; ``human_inputs`` lists each
      click (the input count before it, the input). With ``mod`` 13 the message also carries the bridge mod's
      ``selfsts.idle`` (``self.idle``, true unless a test's human sets it: the fake's states are settled ones),
      ``node``, ``played`` and, at a grid's confirm step, ``grid_pick``. What the real game does around a click that a
      test's human can stage: ``"surplus"`` (at a ``wait``: the game answers it, and a copy of that state arrives
      once more before the next command's reply, as a poll's reply does after a state the game reported by itself);
      ``("preempt", x)`` at a command of the agent's (the human's click ``x`` lands first and the command is
      refused, as CommunicationMod refuses one while the click resolves); and the hook is asked with the command
      ``"drain"`` whenever the agent takes the newest message (`drain`): an input answered there is a click whose
      state the game reported by itself. A human that sets ``self.echo`` with a click has that click's state arrive
      once more, ahead of the next command's reply (the surplus message that follows a state the game reported by
      itself); one that clears ``self.idle`` has its messages say the game is still busy."""

    MENU = {"in_game": False, "ready_for_command": True, "available_commands": ["start", "state"]}

    def __init__(self, content: str = "masked:implemented", stop: str = "none", *, tip: bool = False,
                 beyond_events: bool = False, playtime: float = 0.0, mod: int = 3,
                 seconds_per_command: float = 0.5, shuffle_exhaust: bool = False,
                 ai_behind_at_boss_end: bool = False, final_act: bool = False, facing_patch: bool = True,
                 courier: bool | dict[int, int] = False, portal_open: bool = False,
                 rng_at: dict[int, tuple] | None = None, soul_last: dict[int, tuple[str, int]] | None = None,
                 discovery_burn: int | dict[int, int] = 0, tail_cut: dict[int, int] | None = None,
                 discard_souls: float | None = None, exhaust_effects: float | None = None, human=None,
                 autoplay: bool = True, start_as: str | None = None):
        self.content, self.stop, self.tip, self.beyond_events = content, stop, tip, beyond_events
        self.final_act, self.facing_patch, self.portal_open = final_act, facing_patch, portal_open
        self.shuffle_exhaust = shuffle_exhaust
        self.ai_behind_at_boss_end = ai_behind_at_boss_end
        self.fight_ai: list[list[int]] = []  # aiRng at each decision of the current fight
        self.ai_behind: tuple[int, int] | None = None  # (input count, draws) of the one set-back
        self.courier = courier
        self.overrides: list[tuple[int, int]] = []  # the game's own Courier draws (`_courier_act`)
        self.courier_picks: list[dict] = []  # each draw the game took otherwise: its index, range and value
        self.rng_at = dict(rng_at or {})
        self.discovery_burn = discovery_burn
        self.burns: list[tuple[int, int]] = []  # each `discovery_burn`: (the input count before it, the draws)
        self.soul_last = dict(soul_last or {})
        self.souls_last: list[dict] = []  # each reset `soul_last` applied: the input count, place, card, values
        self.soul_due: tuple[str, int, float] | None = None  # a delayed `soul_last` reset: place and playtime
        self.tail_cut = dict(tail_cut or {})
        self.discard_souls = discard_souls
        self.exhaust_effects = exhaust_effects
        # A card's handle -> (its pile, the playtime its pending reset lands): `discard_souls`, `exhaust_effects`.
        self.flying: dict[int, tuple[str, float]] = {}
        self.souls_cut: list[dict] = []  # each reset of a card that left the discard pile in flight
        self.tail_cuts: list[dict] = []  # each `tail_cut` applied: the input count before it, the updates, `cut`
        self.human, self.autoplay = human, autoplay
        self.idle = True  # the bridge mod's ``selfsts.idle`` (a test's human may clear it for a message)
        self.surplus: list[dict] = []  # messages that arrive before the next command's reply
        self.late: dict | None = None  # a state the next command's reply comes behind (a human's ``"surplus"``)
        self.echo = False  # a test's human sets it with a click: that click's state arrives once more, as `late`
        self.grid_pick: int | None = None  # the game's grid index of the last input when it was a grid's pick
        self.played: list[str] = []  # the uuid of each card a command or a click played (the cards a card plays apart)
        self.played_turns: list[int] = []  # the turn each was played in (the mod's version 22)
        self.played_targets: list[int] = []  # the monster each was aimed at, -1 for none (the same version)
        self.search = False  # the search-backed suggestions' key (the mod's version 23: ``selfsts.search``)
        self.human_inputs: list[tuple[int, str]] = []
        # This combat's shuffled exhaust sets: positions in the engine's exhaust pile, in the game's
        # order (a state's ordinals are its own, so positions are what carries over between states).
        self.segments: list[list[int]] = []
        self.shuffles = 0
        self.exhaust_picks: list[tuple[int, int]] = []  # picks on a grid of the exhaust pile: (engine, game) index
        self.times: list[tuple[str, float]] = []  # each command and the playtime it was sent at
        self.playtime, self.mod, self.dt = playtime, mod, seconds_per_command
        self.ep = None
        self.seed = 0
        self.start_as = start_as
        self.character = "ironclad"  # the class `start` named (the env's name)
        self.tr = Translator()
        self.next: dict | None = dict(self.MENU)
        self.sent: list[str] = []
        self.logs: list[str] = []
        self.tip_phase: str | None = None  # "tip", then "reward"
        self.tip_screens: tuple[dict, dict] | None = None  # the reward screen and the next act's
        self.tips = 0

    # ---- agent.Link -----------------------------------------------------------------------------
    def log(self, msg: str) -> None:
        self.logs.append(msg)

    def recv(self) -> dict | None:
        if self.surplus:
            return self.surplus.pop(0)
        msg, self.next = self.next, None
        return msg

    def drain(self, msg: dict | None = None) -> dict | None:
        """`agent.Link.drain`: the newest message already here, or ``msg``. The human is asked first (the command
        ``"drain"``): a click answered here is one whose state the game reported by itself."""
        if self.human is not None and self.ep is not None and self.tip_phase is None and self.ep.kind != "TERMINAL":
            act = self.human(self, "drain")
            if act and act != "toggle" and not self.autoplay:
                self._clicks(act)
                self.surplus.append(self.current())
        if self.surplus:
            msg = self.surplus[-1]
            self.surplus.clear()
        return msg

    def send(self, command: str) -> None:
        late, self.late = self.late, None
        self._send(command)
        if late is not None:
            self.surplus.append(late)  # read before this command's reply (a human's ``"surplus"``)

    def _send(self, command: str) -> None:
        self.sent.append(command)
        self.times.append((command, self.playtime))
        tok = command.split()
        if tok[0] == "wait":
            self.playtime += int(tok[1]) / 60
        else:
            self.playtime += self.dt
        if self.soul_due is not None and (self.playtime >= self.soul_due[2] or tok[0] not in ("wait", "state")):
            self._soul(*self.soul_due[:2])  # the soul landed meanwhile
            self.soul_due = None
        if tok[0] == "start":
            from sts_env._native import EngineEpisode

            from sts_bridge import seeds

            if tok[1].lower() not in START_CLASS:
                self.next = {"error": f"Invalid command: {command} (no class {tok[1]})", "in_game": False,
                             "ready_for_command": True}
                return
            self.seed = seeds.get_long(tok[3])
            self.character = self.start_as or START_CLASS[tok[1].lower()]
            self.ep = EngineEpisode(self.seed, int(tok[2]), self.content, self.stop, self.final_act, self.character)
            self.next = self.current()
        elif self.ep is None or tok[0] in ("wait", "state"):
            if self.ep is not None and self.tip_phase is None and self._human(command, True):
                if self.echo:
                    self.late, self.echo = self.next, False
                return
            self.next = self.current() if self.ep is not None else dict(self.MENU)
        elif self.tip_phase is not None:
            self._at_tip(command)
        elif self._human(command, False):
            # The human's click landed first: the game, busy with it, refuses the agent's command.
            self.next = {"error": f"Invalid command: {command} (the game is not ready for it)", "in_game": True,
                         "ready_for_command": False}
        else:
            self._input(command)

    def _human(self, command: str, idle: bool) -> bool:
        """The advisor's human at ``command`` (class docs): whether a click was applied (``idle``: the command is a
        ``wait`` or ``state``, where a click's state is the command's answer; at another command only a
        ``("preempt", x)`` lands)."""
        if self.human is None:
            return False
        act = self.human(self, command)
        if act == "toggle":
            self.autoplay = not self.autoplay
            return False
        if act == "surplus" and idle:
            self.late = self.current()
            return False
        preempt = isinstance(act, tuple) and len(act) == 2 and act[0] == "preempt"
        if not act or self.autoplay or self.ep.kind == "TERMINAL" or (preempt if idle else not preempt):
            return False
        self._clicks(act[1] if preempt else act)
        return True

    def _clicks(self, act) -> None:
        """The human's click, or the clicks the game reports as one state, applied to the game."""
        for x in [act] if isinstance(act, str) else list(act):
            eng, kind, legal = self.state(), self.ep.kind, self.ep.legal
            cmd = self._translate(copy.deepcopy(self.tr), x, kind, eng, self.current()["game_state"], legal)
            self.human_inputs.append((self.ep.step, x))
            self._input(cmd)

    # ---- the game ---------------------------------------------------------------------------------
    def state(self) -> dict:
        return json.loads(self.ep.state_json())

    def current(self) -> dict:
        if self.tip_phase == "tip":
            return self._ftue
        if self.tip_phase == "reward":
            return self.tip_screens[0]
        mod = {"version": self.mod} if self.mod >= 2 else None
        if mod is not None and self.mod >= 8:
            mod["portal_open"] = self.portal_open  # the bridge mod's PortalGatePatch (-Dselfsts.portal=open)
        if mod is not None and self.mod >= 11:
            # The bridge mod's SoulsReport: the cards whose soul has not landed (`discard_souls`' souls in flight).
            mod["souls"] = [f"c{h}" for h, (home, lands) in self.flying.items()
                            if lands > self.playtime and (home == "discard" or self.mod >= 12)]
        if mod is not None and self.mod >= 13:
            mod["autoplay"] = self.autoplay  # the bridge mod's Advisor: who plays
            mod["idle"] = self.idle  # (true: the fake reports settled states alone)
            node = self.state()["run"].get("curr_map_node")
            if node is not None:
                mod["node"] = list(node)
            kept = 40 if self.mod >= 22 else 12
            mod["played"] = {"n": len(self.played), "last": self.played[-kept:]}  # the cards used (its `Advisor.played`)
            if self.mod >= 22:
                mod["played"]["turns"] = self.played_turns[-kept:]
                mod["played"]["targets"] = self.played_targets[-kept:]
            if self.mod >= 23:
                mod["search"] = self.search
            if self.mod >= 20:
                mod["hand_order"] = True  # the bridge mod's HandOrderPatch: a card put back returns to its place
            if self.mod >= 14 and self.ep.kind == "COMBAT_REWARD":
                # The bridge mod's reward cards (its `RngStatePatch.rewardCards`): what each card reward holds.
                eng = self.state()
                mod["reward_cards"] = [_cards(eng, r["cards"]) if r["type"] == "CARD" else None
                                       for r in eng["ui"]["combat_reward"]["rewards"]]
            grid = self.state()["ui"].get("grid") or {}
            if self.grid_pick is not None and grid.get("confirm_screen_up"):
                mod["grid_pick"] = self.grid_pick  # the grid index of the card picked, at its confirm step
        if mod is not None and self.mod >= 4 and not self.facing_patch:
            mod["flip_horizontal"] = False  # CommunicationMod's commands never turn the player
        eng = self.state()
        refs = self.ep.card_handles()
        handles = {o: h for pile in refs for o, h in zip(eng["player"].get(pile) or [], refs[pile])}
        return message(eng, self.ep.kind, self.ep.outcome, self.ep.legal, self.seed, self.tr.board,
                       playtime=self.playtime if self.mod >= 2 else None, mod=mod, beyond_events=self.beyond_events,
                       exhaust=self._exhaust(eng), handles=handles, character=self.character)

    def _exhaust(self, eng: dict) -> list[int]:
        """The game's exhaust pile order: the engine's, except that the cards of each shuffled set
        (`segments`) fill the places the set holds in it in the set's own order (everything else,
        a card added or taken out, goes as in the engine)."""
        pile = list(eng["player"]["exhaust"])
        order = list(pile)
        for seg in self.segments:
            for i, p in zip(sorted(seg), seg):
                order[i] = pile[p]
        return order

    @staticmethod
    def _carry(segments: list[list[int]], eng: dict, after: dict) -> list[list[int]]:
        """``segments`` moved from ``eng``'s exhaust pile to ``after``'s: a pile only loses cards
        (Exhume), gains them at its end and moves its Exhume cards to the end
        (J:actions/unique/ExhumeAction.java:64-75, 101; never in a shuffled set), so the cards kept
        are matched in order by id and upgrades (a cost can reset once a card is in the pile); a
        position whose card left is dropped."""
        def keys(state: dict) -> list[tuple]:
            cards = state["cards"]
            return [(cards[o]["id"], cards[o]["times_upgraded"]) for o in state["player"]["exhaust"]]

        old, new = keys(eng), keys(after)
        moved, j = {}, 0
        for i, k in enumerate(old):
            if j < len(new) and new[j] == k:
                moved[i], j = j, j + 1
        return [kept for kept in ([moved[p] for p in seg if p in moved] for seg in segments) if len(kept) > 1]

    def _translate(self, tr: Translator, x: str, kind: str, eng: dict, gs: dict, legal: list[str]) -> str:
        """The bridge's command for engine input ``x`` against this game: a pick on a grid of the
        exhaust pile names the game's index (`agent.EtherealOrder.grid_pick`)."""
        target = grid_cards(eng) if kind == "GRID_SELECT" else None
        if target and x.startswith("pick grid ") and set(target) <= set(eng["player"]["exhaust"]):
            shown = [o for o in self._exhaust(eng) if o in target]
            return f"choose {shown.index(target[int(x.split()[2])])}"
        return tr.command(x, kind, eng, gs, legal)

    def _input(self, command: str) -> None:
        from sts_bridge.agent import EtherealOrder, HazardTracker, courier_purchase, discovery_closes

        eng, kind, legal = self.state(), self.ep.kind, self.ep.legal
        before = self.current()
        found = []
        for x in legal:
            tr = copy.deepcopy(self.tr)
            try:
                if self._translate(tr, x, kind, eng, before["game_state"], legal) == command:
                    found.append((x, tr))
            except Unsupported:
                continue
        if len(found) != 1:
            # None: CommunicationMod refuses it; several: the game could not tell them apart.
            self.next = {"error": f"Invalid command: {command} ({len(found)} engine inputs)", "in_game": True,
                         "game_state": before["game_state"]}
            return
        x, self.tr = found[0]
        self.grid_pick = int(command.split()[1]) if x.startswith("pick grid ") else None
        if x.startswith("play "):
            self.played.append(before["game_state"]["combat_state"]["hand"][int(x.split()[1])]["uuid"])
            self.played_turns.append(int((eng.get("am") or {}).get("turn") or 0))
            self.played_targets.append(-1 if x.split()[2] == "tn" else int(x.split()[2][1:]))
        target = grid_cards(eng) if kind == "GRID_SELECT" else None
        if target and x.startswith("pick grid ") and set(target) <= set(eng["player"]["exhaust"]):
            self.exhaust_picks.append((int(x.split()[2]), int(command.split()[1])))
        burn = self.discovery_burn.get(self.ep.step, 0) if isinstance(self.discovery_burn, dict) else self.discovery_burn
        if burn and discovery_closes(x) and HazardTracker().check(kind, eng, x) == "discovery":
            # The sets the real game generates and throws away before its last two (module docs).
            self.ep.set_rng("cardRandomRng", *_xs128_step(eng["rng"]["cardRandomRng"], burn))
            self.burns.append((self.ep.step, burn))
        refs = self.ep.card_handles() if self.discard_souls is not None or self.exhaust_effects is not None else {}
        was = {k: set(refs.get(k) or []) for k in ("discard", "exhaust")}
        if self.courier and courier_purchase(kind, eng, x):
            self._courier_act(x)
        elif self.ep.step in self.tail_cut:
            # The death timer ran out on the queue behind this input's kill (module docs).
            at, updates = self.ep.step, self.tail_cut[self.ep.step]
            self.ep.set_tail_cut(updates)
            self.ep.act(x)
            cut = self.ep.tail_cut()
            self.ep.set_tail_cut(None)  # an input that ended no fight leaves nothing armed
            self.tail_cuts.append({"input": at, "updates": updates, "cut": cut["left"] is None and cut["cut"]})
        else:
            self.ep.act(x)
        if self.discard_souls is not None or self.exhaust_effects is not None:
            self._pending_resets(x, was)
        if self.ep.step in self.rng_at:
            self.ep.set_rng(*self.rng_at[self.ep.step])
        if self.ep.step in self.soul_last:
            pile, i, *delay = self.soul_last[self.ep.step]
            if delay:
                self.soul_due = (pile, i, self.times[-1][1] + delay[0])
            else:
                self._soul(pile, i)
        after = self.state()
        self.tr.after(kind, after, self.ep.kind)
        in_before, in_after = eng["room"]["phase"] == "COMBAT", after["room"]["phase"] == "COMBAT"
        now = list(after["rng"]["aiRng"])
        if in_after:
            self.fight_ai = (self.fight_ai if in_before else []) + [now]
        elif self.ai_behind_at_boss_end and self.ai_behind is None and in_before \
                and eng["room"]["class"].endswith("MonsterRoomBoss"):
            earlier = [a for a in self.fight_ai if a[2] < now[2]]
            if earlier:
                # One draw behind `now`: the last decision's stream with fewer draws, stepped on.
                back = max(earlier, key=lambda a: a[2])
                one_behind = _xs128_step(back, now[2] - 1 - back[2])
                self.ai_behind = (len(self.sent), 1)
                self.ep.set_rng("aiRng", *one_behind)
                after = self.state()
        in_combat = eng["room"]["phase"] == "COMBAT"
        if after["room"]["phase"] != "COMBAT":
            self.segments = []
        elif in_combat and self.segments:
            self.segments = self._carry(self.segments, eng, after)
        if self.shuffle_exhaust and EtherealOrder.shuffled(eng, after):
            new = list(range(len(eng["player"]["exhaust"]), len(after["player"]["exhaust"])))
            if len(new) > 1:
                self.segments.append(new[::-1])  # the unseeded shuffle's order, as one fixed permutation
                self.shuffles += 1
        crossed = after["run"]["act"] > eng["run"]["act"] or self.ep.outcome == "ACT_END"
        if self.tip and crossed and _cls(eng["room"]["class"]) == "TreasureRoomBoss":  # not SpireHeart's door
            self.tips += 1
            reward = copy.deepcopy(before)
            gs = reward["game_state"]
            gs.update(screen_type="COMBAT_REWARD", screen_name="COMBAT_REWARD", screen_state={"rewards": []})
            self._ftue = copy.deepcopy(before)
            self._ftue["game_state"].update(screen_type="NONE", screen_name="FTUE", screen_state={}, choice_list=[])
            self._ftue["available_commands"] = ["key", "click", "wait", "state"]
            self.tip_screens = (reward, self.current())
            self.tip_phase = "tip"
            self.next = self._ftue
            return
        self.next = self.current()

    def _pending_resets(self, x: str, was: dict[str, set[int]]) -> None:
        """``discard_souls`` and ``exhaust_effects`` (module docs) after input ``x``, the two piles' handles before it
        ``was``: the souls of the cards a play put in the discard pile start, and the ExhaustCardEffects of the cards
        any input put in the exhaust pile; a card that left its pile while its reset was pending (by the command's
        playtime) takes the reset where it now lies."""
        sent = self.times[-1][1]
        after = self.state()
        if after["room"]["phase"] != "COMBAT":
            self.flying = {}
            return
        refs = self.ep.card_handles()
        place = {h: (pile, i) for pile in refs for i, h in enumerate(refs[pile])}
        piles = {k: set(refs.get(k) or []) for k in ("discard", "exhaust")}
        for h, (home, lands) in list(self.flying.items()):
            if h in piles[home] and sent < lands:
                continue  # still pending, in its pile
            del self.flying[h]
            if h not in piles[home] and sent < lands and h in place:  # left the pile with its reset pending
                pile, i = place[h]
                c = after["cards"][after["player"][pile][i]]
                ours = [c[k] for k in ("cost", "cost_for_turn", "is_cost_modified", "is_cost_modified_for_turn")]
                reset = [c["cost"], c["cost"], c["is_cost_modified"], False]
                if ours != reset:  # (the shuffle's cards, already reset at their discard: nothing changes)
                    self.souls_cut.append({"input": self.ep.step, "id": c["id"], "pile": pile, "index": i, "engine": ours,
                                           "from": home})
                    self.ep.set_card_cost(pile, i, *reset)
        if self.discard_souls is not None and x.startswith("play "):
            for h in piles["discard"] - was["discard"]:
                self.flying[h] = ("discard", sent + self.discard_souls)
        if self.exhaust_effects is not None:
            for h in piles["exhaust"] - was["exhaust"]:
                self.flying[h] = ("exhaust", sent + self.exhaust_effects)

    def _soul(self, pile: str, i: int) -> None:
        """The soul's reset of the card at ``pile`` ``i`` (``soul_last``), recorded in ``souls_last``."""
        st = self.state()
        c = st["cards"][st["player"][pile][i]]
        self.ep.set_card_cost(pile, i, c["cost"], c["cost"], c["is_cost_modified"], False)
        self.souls_last.append({"input": self.ep.step, "pile": pile, "index": i, "id": c["id"], "playtime": self.playtime,
                                "engine": [c[k] for k in ("cost", "cost_for_turn", "is_cost_modified",
                                                          "is_cost_modified_for_turn")]})

    def _courier_act(self, x: str) -> None:
        """Applies Courier purchase ``x`` with the game's value of its draw (module docs,
        ``courier``): the value ``courier`` names for draw ``n`` (the engine's own, too), else
        ``(3 + 5 n) mod (range + 1)`` or the next value on that is not the engine's; the engine's
        own when the draw has one value only."""
        n = self.ep.unseeded()["count"]
        plain = self.ep.copy()
        plain.act(x)
        u = plain.unseeded()
        if u["count"] != n + 1 or not u["last_range"]:
            self.ep = plain
            return
        r = u["last_range"]
        named = self.courier.get(n) if isinstance(self.courier, dict) else None
        for k in [named] if named is not None else [(3 + 5 * n + j) % (r + 1) for j in range(r + 1)]:
            ep = self.ep.copy()
            ep.set_unseeded_overrides(self.overrides + [(n, k)])
            ep.act(x)
            if ep.hash != plain.hash or named is not None:  # a named value may be the engine's own
                self.overrides.append((n, k))
                if ep.hash != plain.hash:
                    self.courier_picks.append({"draw": n, "range": r, "game": k, "input": len(self.sent)})
                self.ep = ep
                return
        raise AssertionError(f"every value of draw {n} restocks the engine's card")

    def _at_tip(self, command: str) -> None:
        from sts_bridge.agent import TIP_GOT_IT

        if self.tip_phase == "tip" and command == TIP_GOT_IT:
            self.tip_phase = "reward"
            self.next = self.tip_screens[0]
        elif self.tip_phase == "reward" and command == "proceed":
            self.tip_phase = None
            self.next = self.tip_screens[1]
        else:
            self.next = {"error": f"Invalid command: {command} (at the tip)", "in_game": True,
                         "game_state": self.current()["game_state"]}


def recorded() -> list[dict]:
    """The recorded action lists (module docs): ``name``, ``seed`` (the game's long), ``ascension``,
    ``stop``, ``actions`` (the env's, under `sts_bridge.shadow.env_config`'s default config),
    ``expect`` (``outcome``, ``act``, ``floor``), ``source``, and for a run recorded under rules
    the defaults have since left behind an ``env_config`` (the base `env_config` builds on: `a20_exhume`
    holds a fight past 30 turns, the run turn cap since 2026-10-12, so it names the 200 of its day;
    `a0_heart` meets Match and Keep, whose picks were the agent's until the env's rule became its default
    on 2026-10-31, so it names ``"match_game_auto": false``; the other runs never meet the event). Every
    run of the file was recorded before 2026-11-01, with the reward potions left to the agent, the potion
    verbs at the card grids and the forced out-of-combat steps auto-applied, and meets all three (found by
    replaying each under ``false``: potion items it could claim, a card grid with a potion held, Neow's
    intro), so each names ``"auto_claim_potions"``, ``"deck_select_no_potions"`` and
    ``"afterstate_nodes"`` false; a run recorded since under the defaults needs none (`with_rules`)."""
    return json.loads(RECORDED.read_text())


# The shadow's default base (`sts_bridge.shadow.env_config`'s) under the rules of play of before 2026-11-01 (the reward
# potions left to the agent, the potion verbs at the card grids, the forced out-of-combat steps auto-applied: each key
# false), before 2026-11-02 (a held potion's discard legal at every decision) and before 2026-11-03 (the trailing Proceed
# row after a run-ending kill, a no-op without the afterstate nodes), for an action list recorded then that names no config.
BEFORE = {"sts": {"episode": "act", "content": "masked:implemented", "auto_claim_potions": False,
                  "deck_select_no_potions": False, "afterstate_nodes": False, "discard_only_for_waiting_potion": False,
                  "run_ends_at_kill": False, "secret_portal_decline": False},
          "stall_turns": 20}

# The rules of play a recorded action list names (its ``env_config``'s keys; `recorded`).
RULE_KEYS = ("match_game_auto", "auto_claim_potions", "deck_select_no_potions", "afterstate_nodes", "discard_only_for_waiting_potion",
             "run_ends_at_kill", "secret_portal_decline")


def with_rules(base: dict, run: dict) -> dict:
    """``base`` (another env config, e.g. a network's export, which leaves the rules out: the env's defaults) with the rules
    of play recorded ``run``'s actions were played under written over it (`RULE_KEYS` of ``run["env_config"]["sts"]``), so the
    actions replay on it."""
    rules = {k: v for k, v in ((run.get("env_config") or {}).get("sts") or {}).items() if k in RULE_KEYS}
    out = json.loads(json.dumps(base))
    out.setdefault("sts", {}).update(rules)
    return out


def replay(actions: list[int]):
    """A ``choose`` that plays ``actions`` in order (the shadow's actions so far index it)."""
    return lambda sh: actions[len(sh.actions)]


# The env's action of option row i (sts_env.layout.CHOOSE_OPTION_BASE) and its map grid.
CHOOSE_OPTION_BASE, MAP_WIDTH = 207, 7


def _reaches(grid, x: int, y: int, target: tuple[int, int]) -> bool:
    """Whether map node ``(x, y)`` is ``target`` or leads to it along the observation's edges
    (``map`` rows ``y * 7 + x``; ``edges`` bits 0-2: to ``x - 1``, ``x``, ``x + 1`` on row ``y + 1``)."""
    seen, todo = set(), [(x, y)]
    while todo:
        x, y = todo.pop()
        if (x, y) == tuple(target):
            return True
        if (x, y) in seen or not (0 <= x < MAP_WIDTH and 0 <= y < 15):
            continue
        seen.add((x, y))
        edges = int(grid[y * MAP_WIDTH + x])
        todo += [(x + dx, y + 1) for b, dx in ((1, -1), (2, 0), (4, 1)) if edges & b]
    return False


def key_seeker(choose, schema):
    """``--seek-keys`` (module docs): ``choose(sh) -> action`` (the network's greedy action), except
    on the final act's three keys. A test device for recording runs that reach the Heart; the
    replica's state says what each option is (its decision is the env's, every input applied)."""
    col = schema.col
    m_edges = col("map", "edges")
    o_x, o_y = col("options", "p0"), col("options", "p1")

    def pick(sh) -> int:
        a = choose(sh)
        eng = sh.replica_state()
        fa = eng["run"].get("final_act")
        if not fa:
            return a
        mask, obs, kind = sh.mask(), sh.observation(), sh.replica.kind

        def legal(i: int) -> bool:
            return 0 <= i < 32 and bool(mask[CHOOSE_OPTION_BASE + i])

        if kind == "MAP" and eng["ui"]["screen"] == "MAP" and not fa["has_emerald_key"] and fa["emerald_nodes"]:
            grid, opts = obs["map"][0][:, m_edges], obs["options"][0]
            target = tuple(fa["emerald_nodes"][0])
            good = [i for i in range(32) if legal(i) and _reaches(grid, int(opts[i, o_x]), int(opts[i, o_y]), target)]
            if good and a - CHOOSE_OPTION_BASE not in good:
                return CHOOSE_OPTION_BASE + good[0]
        elif kind == "CAMPFIRE" and not fa["has_ruby_key"] and "campfire" in eng["room"]:
            usable = [b for b in eng["room"]["campfire"]["buttons"] if b["usable"]]
            hp, max_hp = eng["player"]["hp"], eng["player"]["max_hp"]
            for i, b in enumerate(usable):
                if _cls(b["class"]) == "RecallOption" and legal(i) and (2 * hp >= max_hp or eng["run"]["act"] == 3):
                    return CHOOSE_OPTION_BASE + i
        elif kind == "COMBAT_REWARD":
            want = {"SAPPHIRE_KEY": not fa["has_sapphire_key"], "EMERALD_KEY": not fa["has_emerald_key"]}
            for i, r in enumerate(eng["ui"]["combat_reward"]["rewards"]):
                if want.get(r["type"]) and legal(i):
                    return CHOOSE_OPTION_BASE + i
        return a

    return pick


def _one(job: tuple) -> dict:
    import traceback

    from sts_env import VecEnv

    from sts_bridge.net import Net, model_files
    from sts_bridge.shadow import Shadow
    from sts_bridge.take import Taker

    model, asc, seed, stop, max_decisions, max_seconds, final_act, seek, take, search, policy, character, e2e = job
    row = {"model": model.rstrip("/").rsplit("/", 1)[-1] if policy == "net" else f"{policy}-{character}",
           "ascension": asc, "seed": seed, "stop": stop, **({"final_act": True} if final_act else {})}
    if e2e:
        return {**row, **_end_to_end(model, policy, character, asc, seed, stop, final_act, take, max_seconds)}
    if policy == "net":
        net = Net.load(model)
        meta = json.loads(model_files(model)[0].read_text())
        env_base = meta["env_config"]
    else:
        import numpy as np

        from sts_bridge.agent import choose_random
        from sts_bridge.shadow import with_character

        rng = np.random.default_rng(seed)
        env_base = with_character(None, character)
    player = None
    try:
        def greedy(sh):
            if policy != "net":
                return choose_random(policy, sh.mask(), rng)
            return net.greedy(sh.observation(), sh.mask())

        sh = Shadow(seed, asc, env_base, stop, final_act)
        choose = greedy
        if search is not None and search.get("search") == "full":
            # The full-strength search by the trainer's own code (`sts_bridge.search_torch`; torch: this interpreter's).
            from sts_bridge.search_torch import from_job

            player = from_job({**search["full"], "search_seed": search.get("seed", 0)}, sh.cfg)
            choose = player
        elif search is not None:
            from sts_bridge.search import Player, configure

            kw, kinds, src = configure(meta, search["search"], search.get("k"), search.get("beta"), search.get("macro_beta"),
                                       search.get("max_plies"), search.get("macro_max_plies"))
            if kinds is not None:
                player = Player(net, kw, sh.cfg, kinds, seed=search.get("seed", 0), procs=search.get("procs", 0), model=model,
                                game_seed=sh.seed_u64, source=src)
                choose = player
        choose = key_seeker(choose, VecEnv(num_envs=1, num_threads=1, seed=0, config=sh.cfg).schema()) if seek else choose
        taker = Taker(choose, net.logits) if take and policy == "net" else None
        r = dry_run(sh, taker or choose, max_decisions, max_seconds)
        if taker is not None:
            taken = taker.finish(sh)
            r.update(free_kills_taken=len(taken), free_kills_unended=sum(t["ended"] is False for t in taken))
        if player is not None:
            r["search"] = player.summary()
        return {**row, "ok": True, **r}
    except Exception:
        return {**row, "ok": False, "error": traceback.format_exc()[-2000:]}
    finally:
        if player is not None:
            player.close()


def _end_to_end(model, policy: str, character: str, asc: int, seed: int, stop: str, final_act: bool, take: bool,
                max_seconds: float) -> dict:
    """One run through `agent.run_shadow` against `FakeGame` (the bridge mod's version 18; module docs'
    ``--end-to-end``): the agent's result, the commands' count and the first (the main menu's ``start``)."""
    import tempfile
    import traceback

    from sts_bridge import seeds
    from sts_bridge.agent import run_shadow

    with tempfile.TemporaryDirectory() as out:
        job = {"mode": "shadow", "seed": seeds.get_string(seed), "seed_long": seed, "ascension": asc, "policy": policy,
               "policy_seed": seed, "fps": 60, "pause": 0, "out": out, "predict": False}
        if policy == "net":
            job["model"] = str(Path(model).absolute())
            job["take_free_kills"] = bool(take)
        elif character != "ironclad":
            job["character"] = character
        if stop == "none":
            job["stop"] = "none"
        if final_act:
            job["final_act"] = True
        game = FakeGame(stop=stop, final_act=final_act, mod=18, portal_open=True)
        try:
            r = run_shadow(job, game)
        except Exception:
            return {"ok": False, "error": traceback.format_exc()[-2000:], "commands": len(game.sent)}
    keep = ("outcome", "floor", "act", "hp", "decisions", "inputs", "why", "class", "character")
    return {"ok": bool(r.get("ok")), **{k: r[k] for k in keep if k in r}, "commands": len(game.sent),
            "start": game.sent[0] if game.sent else None, "ethereal": 0, "exhume": 0}


def main(argv: list[str] | None = None) -> int:
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    ap = argparse.ArgumentParser(prog="python -m sts_bridge.tests.fake_game", description=dry_run.__doc__.split(".")[0])
    ap.add_argument("models", nargs="*", help="numpy exports (sts_train.export_numpy's directories; --policy net)")
    ap.add_argument("--policy", default="net", choices=["net", "random", "biased"],
                    help="net: the networks, greedy; random or biased: agent.choose_random from each run's seed, no network")
    ap.add_argument("--character", default=None, choices=["ironclad", "silent", "defect", "watcher"],
                    help="the class of a random policy's runs (default the Ironclad); a network plays its export's own")
    ap.add_argument("--end-to-end", action="store_true",
                    help="each run through agent.run_shadow against FakeGame (the bridge mod's version 18) instead of dry_run")
    ap.add_argument("--n", type=int, default=16, help="seeds per network and ascension")
    ap.add_argument("--ascension", default="0,20")
    ap.add_argument("--act", action="store_true", help="Act 1 only (the default: whole runs)")
    ap.add_argument("--seed", type=int, default=2026, help="the seeds' generator")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--max-decisions", type=int, default=6000, help="agent decisions per run at most (outcome LIMIT)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="seconds per run at most (outcome LIMIT; default 120, 3600 with --search)")
    ap.add_argument("--record", default=None, help="write the shortest run with outcome --want per network and ascension")
    ap.add_argument("--want", default="VICTORY",
                    help="an outcome, ETHEREAL (agent.EtherealOrder turned on), HEART (the Heart's fight entered) or "
                         "HEART_KILLED")
    ap.add_argument("--act3-only", action="store_true", help="the final act off (default: heart runs, as launch)")
    ap.add_argument("--seek-keys", action="store_true", help="heart runs: head for the three keys (module docs)")
    ap.add_argument("--take-free-kills", action="store_true",
                    help="the bridge takes the free kills the network passes up (sts_bridge.take; launch's default; "
                         "off here: the rehearsal measures the network)")
    ap.add_argument("--search-recipe", default=None, help="--search full: the recipe (launch's flag)")
    ap.add_argument("--search-torch-dir", default=None, help="--search full: the torch checkpoints' directory (launch's flag)")
    ap.add_argument("--search-device", default="auto", help="--search full: auto (cuda, else mps, else cpu) or a torch device")
    ap.add_argument("--search-trace", default=None, help="--search full: a file of one JSON line per decision as it is taken")
    ap.add_argument("--search", default="off", choices=["off", "combat", "all", "default", "full"],
                    help="the play-time search (sts_bridge.search; default off here; default: the network's own trained setting)")
    ap.add_argument("--search-k", type=int, default=None)
    ap.add_argument("--search-beta", type=float, default=None)
    ap.add_argument("--search-macro-beta", type=float, default=None)
    ap.add_argument("--search-max-plies", type=int, default=None)
    ap.add_argument("--search-macro-max-plies", type=int, default=None)
    ap.add_argument("--search-procs", type=int, default=0, help="search worker processes per run (default 0)")
    ap.add_argument("--search-seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.policy == "net" and not args.models:
        ap.error("--policy net needs one or more MODEL_DIRs")
    if args.policy != "net" and (args.models or args.search != "off" or args.take_free_kills):
        ap.error(f"--policy {args.policy} plays no network: leave out MODEL_DIR, --search and --take-free-kills")
    if args.end_to_end and (args.record or args.search != "off" or args.seek_keys):
        ap.error("--end-to-end plays the agent's own loop: no --record, --search or --seek-keys")
    if args.policy == "net" and args.character:
        from sts_bridge.net import export_character

        for m in args.models:
            if export_character(m) != args.character:
                raise SystemExit(f"fake_game: {m} plays the {export_character(m)}, not --character {args.character}")
    final_act = not args.act3_only
    search = None
    if args.search != "off":
        search = {"search": None if args.search == "default" else args.search, "k": args.search_k, "beta": args.search_beta,
                  "macro_beta": args.search_macro_beta, "max_plies": args.search_max_plies,
                  "macro_max_plies": args.search_macro_max_plies, "procs": args.search_procs, "seed": args.search_seed}
        if args.search == "full":  # (run this module with the interpreter that has torch: launch's --search-python)
            from sts_bridge.gamedir import repo_root
            from sts_bridge.search_torch import full_job

            search["full"] = {**full_job(repo_root(), args.search_torch_dir, args.search_recipe, args.search_device),
                              "search_trace": args.search_trace}
            if args.max_seconds is None:
                args.max_seconds = 24 * 3600.0
    if args.max_seconds is None:
        args.max_seconds = 120.0 if search is None else 3600.0
    if final_act and args.policy == "net":
        from sts_bridge.net import heart_run_refusal

        for m in args.models:
            why = heart_run_refusal(m)
            if why:
                raise SystemExit(f"fake_game: {why}")
    rng = np.random.default_rng(args.seed)
    stop = "act_end" if args.act else "none"
    character = args.character or "ironclad"
    jobs = [(m, int(a), int(rng.integers(0, 1 << 63)), stop, args.max_decisions, args.max_seconds, final_act,
             args.seek_keys, args.take_free_kills, search, args.policy, character, args.end_to_end)
            for m in (args.models if args.policy == "net" else [None]) for a in args.ascension.split(",") for _ in range(args.n)]
    rows = []
    with ProcessPoolExecutor(args.procs) as ex:
        for r in ex.map(_one, jobs):
            rows.append(r)
            line = {k: v for k, v in r.items() if k not in ("kinds", "verbs", "actions", "search")}
            if r.get("search"):
                line["search"] = {k: r["search"][k] for k in ("searched", "changed", "seconds", "median_s", "failures", "refused", "exit")
                                  if k in r["search"]}
            print(json.dumps(line), flush=True)
    picked = []
    for m in dict.fromkeys(r["model"] for r in rows):
        for a in dict.fromkeys(r["ascension"] for r in rows):
            rs = [r for r in rows if r["model"] == m and r["ascension"] == a]
            ok = [r for r in rs if r["ok"]]
            outcomes: dict[str, int] = {}
            for r in ok:
                outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
            print(f"{m} A{a}: {len(ok)}/{len(rs)} without a difference; {outcomes}; ended in act 2+ "
                  f"{sum(r.get('act', 1) >= 2 for r in ok)}, act 3 {sum(r.get('act', 1) >= 3 for r in ok)}; "
                  f"{sum(r.get('inputs', 0) for r in ok)} engine inputs; the exhaust-order tolerance on in "
                  f"{sum(r['ethereal'] > 0 for r in ok)} runs, Exhume picks under it {sum(r['exhume'] for r in ok)}")
            if args.take_free_kills:
                print(f"{m} A{a}: free kills taken {sum(r['free_kills_taken'] for r in ok)} in "
                      f"{sum(r['free_kills_taken'] > 0 for r in ok)} runs, "
                      f"{sum(r['free_kills_unended'] for r in ok)} of them not ending the fight")
            if final_act:
                print(f"{m} A{a}: the final act: all three keys in {sum(len(r.get('keys', [])) == 3 for r in ok)} runs, "
                      f"act 4 in {sum(r.get('act', 1) >= 4 for r in ok)}, the Heart's fight in "
                      f"{sum(r.get('heart_fight', False) for r in ok)}, the Heart killed in "
                      f"{sum(r.get('heart_killed', False) for r in ok)}")
            srch = [r["search"] for r in ok if r.get("search")]
            if srch:
                sec = sum(x["seconds"] for x in srch)
                n_dec = sum(x["searched"] for x in srch)
                print(f"{m} A{a}: the search ({args.search}): {n_dec} decisions searched, {sum(x['changed'] for x in srch)} "
                      f"changed the network's pick, {sec / max(n_dec, 1) * 1000:.0f} ms per decision ({sec / len(srch):.0f} s "
                      f"per run), {sum(x['failures'] for x in srch)} fell back, {sum(x['refused'] for x in srch)} roots refused")
                exits = [x["exit"] for x in srch if x.get("exit")]
                if exits:  # the combat exit term (sts_bridge.search's module docs): its counts over the runs
                    tot = {k: sum(int(e.get(k, 0)) for e in exits) for k in exits[0]}
                    print(f"{m} A{a}: the combat exit term: {tot['priced']} exits priced ({tot['no_snapshot']} without a snapshot), "
                          f"{tot['pass_rows']} passed again ({tot['potions']} with the potions reset, {tot['max_hp']} with max HP, "
                          f"{tot.get('gold', 0)} with gold, {tot.get('deck', 0)} with the deck)")
            if args.want == "ETHEREAL":  # the tolerance turned on, best with a pick on Exhume's grid after
                want = [r for r in ok if r["ethereal"]]
                want = [r for r in want if r["exhume"]] or want
            elif args.want in ("HEART", "HEART_KILLED"):
                want = [r for r in ok if r.get("heart_killed" if args.want == "HEART_KILLED" else "heart_fight")]
            else:
                want = [r for r in ok if r["outcome"] == args.want and (args.want != "VICTORY" or a < 20 or r["floor"] >= 52)]
            if want:
                r = min(want, key=lambda r: r["decisions"])
                picked.append({"name": f"{m}_a{a}_{args.want.lower()}", "seed": r["seed"], "ascension": a, "stop": stop,
                               **({"final_act": True} if final_act else {}),
                               "expect": {k: r[k] for k in ("outcome", "act", "floor")},
                               "source": f"{m}, greedy (Net.greedy{' with --seek-keys' if args.seek_keys else ''}"
                                         f"{' with --take-free-kills' if args.take_free_kills else ''}) "
                                         "under shadow.env_config's default config",
                               "actions": r["actions"]})
    if args.record:
        Path(args.record).write_text(json.dumps(picked) + "\n")
        print(f"recorded {[p['name'] for p in picked]} in {args.record}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
