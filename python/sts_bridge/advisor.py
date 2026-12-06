"""The advisor: the human plays the real game and the network recommends (the user, 2026-11-18;
docs/research/2026-11-18-advisor-mode-handoff.md).

A key in the game window (the bridge mod's `Advisor`, version 13: ``P`` by default) flips who plays, and the mod
reports it on every message as ``selfsts.autoplay``. While it is false the agent sends no input: `agent._play`
polls the game (``wait``), finds the env action whose engine input gives the state the game then shows (the
human's click: `moves`, each tried on a copy of the replica; `two_steps` when two clicks came as one report), and steps the shadow with it, so the network's
observation follows the human and autoplay can take over again at any decision. A move the env's conventions mask
(the engine allows it: a card reward opened again, an upgrade's preview cancelled, a potion thrown away) is followed
too, by an unmasked step (`EnvEpisode.step(a, True)`, `shadow.Shadow.step`). The env's own auto-steps after the
human's input (the gold claim, a forced step) are still sent by the bridge: the env has no state without them.

This module is the agent's half of what the human sees: at each decision of the human's it sends the mod an
``adv`` payload on the overlay's UDP port (`hud.Sender`; the mod's HudOverlay): the network's choice and the
alternatives the policy gives at least ``min_p``, each as the CommunicationMod command autoplay would send (the mod
draws a mark where that command would click) with its probability, and the panel's lines. A thread repeats the last
payload every `KEEPALIVE` seconds (the mod hides a silent advisor after 4 s, and reads the key only while one is
live). **The recommendation is the network's greedy action, with the bridge's free-kill take when the job has it:
what autoplay without the search would play.** It reads the shadow's observation and copies of its env; it steps
nothing.

**The style file** (``job["advisor_style"]``, by default ``runs/bridge/advisor_style.json`` in the checkout; optional):
a JSON object overriding `STYLE`'s keys, read again whenever it changes, so the look can be tuned while the game runs:
``color`` and ``alt`` (hex RRGGBB: the choice's and the alternatives' marks), ``glow`` and ``alt_glow`` (strength, 0 to
3), ``pulse`` (seconds), ``labels`` and ``top_label`` (the percent labels, the choice's own), ``min_p`` and
``max_marks`` (which alternatives are marked), ``lines`` (the panel's text lines), the log panel's ``log``,
``log_title``, ``log_lines``, ``log_width``, ``log_y`` and ``log_on_screens``, and the deck panel's ``deck``,
``deck_scale``, ``deck_min_scale``, ``deck_sort``, ``deck_upgraded``, ``deck_rare``, ``deck_uncommon``, ``deck_title``,
``deck_rows`` and ``deck_intents``, ``look_first`` (a reward's cards are opened before the network says what it makes
of them) and ``search_color`` (`STYLE`'s comments).

**The log panel** (`sts_bridge.recent`; the user, 2026-11-19): the run's last rooms, as the summary printed after a
run tells them, ride in the same payload (``log``) and the mod draws them at the top left (its `LogPanel`, version
14; ``L`` hides it). `agent._play` feeds `recent.Recent` every command and state and calls `Advisor.rooms` when a room
is over.

**The deck panel** (the user, 2026-11-19): the player's cards by name with their counts, in columns as wide as each
other (in a fight the hand, the draw pile and the discard pile; elsewhere the run's deck), rare cards first and
tinted gold, uncommon ones blue, an upgraded card's name green and bold: a column at the window's right (in a fight
over the monsters there; while the human plays their intents are left free and drawn again over it), a band along
the top in an event with a picture (its text stands on the right). The mod reads the game's piles itself each frame (its `DeckPanel`, version 15; ``C`` hides it); the
payload's ``deck`` only says how to draw it. With it the win-probability panel and the advisor's moved to the left,
under the log panel (the mod's `HudOverlay`).

**The win rate if an option is taken** (`sts_bridge.winif`; the user, 2026-12-04: a streamer's ask): beside each
option's probability, the estimated probability that the run kills the Heart if the human takes that option and the
network plays on from there: a mark's second label and the panel line's ``win 91.3%``, in blue (the style's
``win_color``; the mod's version 19). It needs the display's two networks (``job["w_model"]`` and ``job["v_model"]``:
the default run's), is computed in `winif`'s worker processes after the recommendation is on screen, and arrives a
moment later in the same payload (the same ``seq``: the marks do not fade in again). The style's ``win`` turns it off,
``win_worlds`` sets the worlds it averages over. The recommendation stays the network's own choice: where a number says
another option is better, both are shown as they are.

``advisor.ndjson`` records each recommendation (each option's ``win`` when it arrived in time) and what the human then
played.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from .hud import Sender, describe
from .shadow import rules_of

# The bridge mod's version with the advisor (``selfsts.autoplay``, the hotkey, the marks).
ADVISOR_MOD_VERSION = 13
POLL_FRAMES = 6  # the pause loop's ``wait`` (0.1 s at 60 fps): how soon a click or the key is seen
# The search-backed suggestion (`sts_bridge.searchhint`; the bridge mod's version 23: its key). What the mark of the
# move on show says of the search is a mark's ``pip``, drawn inside the mark's own label by the mod's version 26
# (versions 23 to 25 drew a text above the label instead, a mark's ``note``; the user, 2026-12-06: "the ... on top looks
# awkward/tall", "the search word on top afterwards is even worse"): `PIP_WAIT` on the network's choice while the
# search runs (a hollow pip), `PIP_DONE` once the search has answered with that very move (a full pip), `PIP_MOVED` on
# the search's move where it is another than the network's (a full pip, the label in the search's own colour).
SEARCH_MOD_VERSION = 23
PIP_MOD_VERSION = 26
PIP_WAIT, PIP_DONE, PIP_MOVED = "wait", "done", "moved"
LOST_POLLS = 30  # idle polls of a state no move explains before the agent says it has lost track (about 3 s)
HAND_WAITS = 3  # polls a human's last input settles for before the pause loop takes the difference (`agent._play`)
# Frames at 60 a second (0.05 s) a move is held for while another move's card may still be on its way to the deck
# (`card_due`): less than a poll, so the next poll's message settles it.
CARD_FRAMES = 3
THOUGHT = 0.3  # seconds of the agent's own choice past which it asks whether the key was pressed meanwhile
KEEPALIVE = 1.0
STYLE = {"color": "5cff7a", "alt": "5cff7a", "glow": 1.0, "alt_glow": 0.45, "pulse": 1.6, "labels": True,
         "top_label": True, "min_p": 0.10, "max_marks": 4, "lines": True,
         # The log panel (`sts_bridge.recent`; the mod's LogPanel, version 14): shown at all, its title (none: no title
         # line), the most lines drawn, its width in the text's measures, its top as a fraction of the window's height
         # (none: below the relic row), and whether it also shows over a full screen (the map, a reward, the shop).
         "log": True, "log_title": "Last rooms", "log_lines": 9, "log_width": 600, "log_y": None, "log_on_screens": False,
         # The deck panel (the mod's DeckPanel, version 15): shown at all; its text's size against the other panels'
         # and the size it may shrink to where a place is too small for every card; its order ("rarity": rare,
         # uncommon, common, the starter's and special cards, then status and curse cards, each by name; "name": by
         # name, status and curse cards last; "type": attacks, skills, powers, statuses, curses); how an upgraded card
         # is told ("bold": its whole name green and bold, over its rarity's tint; "name": green; "plus": its plus
         # sign alone in green; "none"); the tints of a rare and an
         # uncommon card's name (hex RRGGBB); the first cell's word (none: no such cell); the most rows (0: as many as
         # the place holds); when the column in a fight leaves a monster's intent free, with a gap in the list and the
         # intent drawn over the panel ("playing": while the human plays; "always"; "never": the list whole, the
         # intent under it covered).
         "deck": True, "deck_scale": 0.9, "deck_min_scale": 0.76, "deck_sort": "rarity", "deck_upgraded": "bold",
         "deck_rare": "f1d27c", "deck_uncommon": "9fd4ee", "deck_title": "Deck", "deck_rows": 0,
         "deck_intents": "playing",
         # The win rate if an option is taken (`sts_bridge.winif`; the mod's version 19 draws the marks' labels):
         # computed and shown at all, its colour (hex RRGGBB) and the determinized worlds each number averages over.
         # In this fork the number stands in the panel's list of options alone ("win_marks": false; the release
         # draws it on every mark too): the user, 2026-12-04, wants no second number on a mark, the win rate "in its
         # own window". "win_marks": true in the style file brings the marks' labels back, "win": false computes none.
         "win": True, "win_marks": False, "win_color": "6fc3ff", "win_worlds": 8,
         # A reward screen's cards before the human has seen them (`Advisor._card_rows`; the user, 2026-12-06: "avoid
         # making a determination on the cards until the player reveals them"): true, a row of cards not opened yet
         # is marked itself, with no number, and what the network makes of its cards (take one, or leave them) is
         # said once they are on the screen; false, the network's choice at once (it is shown the cards with the
         # reward screen, before the game shows them: it may mark Proceed over a row never opened).
         "look_first": True,
         # The colour of the label of a move the search chose and the network did not (hex RRGGBB; a mark's ``pip``).
         "search_color": "ffba42"}
MOD_STYLE = ("color", "alt", "glow", "alt_glow", "pulse", "labels", "top_label")
# What each style key takes (`Advisor._style` keeps the default for anything else: the file is edited by hand while
# the game runs, and neither a typo nor a null may stop the display, let alone the run).
_KINDS = {**{k: ("bool", "true or false") for k in ("labels", "top_label", "lines", "log", "log_on_screens", "deck", "win",
                                                     "win_marks", "look_first")},
          **{k: ("number", "a number") for k in ("glow", "alt_glow", "pulse", "min_p", "max_marks", "log_lines", "log_width",
                                                 "deck_scale", "deck_min_scale", "deck_rows", "win_worlds")},
          **{k: ("hex", "six hex digits (RRGGBB)") for k in ("color", "alt", "deck_rare", "deck_uncommon", "win_color",
                                                             "search_color")},
          "log_title": ("text", "text or null"), "log_y": ("fraction", "a number or null"),
          "deck_title": ("text", "text or null"),
          "deck_sort": ("choice", '"rarity", "name" or "type"', ("rarity", "name", "type")),
          "deck_upgraded": ("choice", '"bold", "name", "plus" or "none"', ("bold", "name", "plus", "none")),
          "deck_intents": ("choice", '"playing", "always" or "never"', ("playing", "always", "never"))}


def _fits(key: str, value) -> bool:
    kind = _KINDS[key][0]
    # (Finite: `json.loads` reads Infinity and 1e999, and `int(inf)` raises where the payload is dressed.)
    number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "number":
        return number and value >= 0
    if kind == "hex":
        return isinstance(value, str) and len(value) == 6 and all(c in "0123456789abcdefABCDEF" for c in value)
    if kind == "text":
        return value is None or isinstance(value, str)
    if kind == "choice":
        return isinstance(value, str) and value in _KINDS[key][2]
    return value is None or number  # (a fraction)


# The bridge mod's version that draws the log panel (an older one ignores the payload's ``log``).
LOG_MOD_VERSION = 14
# The bridge mod's version that draws the deck panel (an older one ignores the payload's ``deck``).
DECK_MOD_VERSION = 15
# The bridge mod's version that draws the log panel's win column (an older one ignores a row's ``w``).
WIN_MOD_VERSION = 17
# The bridge mod's version that draws a mark's win label and knows the colour ``win`` (an older one ignores a mark's
# ``win`` and draws the panel's ``win`` segments in the text's colour).
WINIF_MOD_VERSION = 19
# The largest payload sent (bytes): macOS refuses a UDP datagram past 9,216 (net.inet.udp.maxdgram), and `hud.Sender`
# swallows the refusal, so a payload past it would silently never arrive.
MAX_DATAGRAM = 8000


def autoplay(msg: dict | None) -> bool:
    """Whether the game says the agent plays (the bridge mod's ``selfsts.autoplay``; an older mod has no key and no
    advisor: the agent plays)."""
    mod = ((msg or {}).get("game_state") or {}).get("selfsts") or {}
    return bool(mod.get("autoplay", True))


# The last payload's ``seq`` of this process's advisors: the mod tells a new payload by its seq differing from the one
# it shows, so the next run's first must not repeat one of the run before (`agent.next_run`).
_SEQ = [0]


def search_asked(msg: dict | None) -> bool | None:
    """Whether the game says the search-backed suggestions are asked for (the bridge mod's ``selfsts.search``, its key;
    version 23: an older mod has no key and never asks). None for a message without the game's state: the advisor's
    own flag stands until the next one that has it (`Advisor.search_wanted`)."""
    gs = (msg or {}).get("game_state")
    if gs is None:
        return None
    return bool((gs.get("selfsts") or {}).get("search", False))


def idle(msg: dict | None) -> bool:
    """Whether the game stood still at the message (the bridge mod's ``selfsts.idle``: no fade, and in a fight with no
    screen up the action manager waiting on the user with nothing queued). A state reported while a click still
    resolves (a ``wait`` that ran out mid-animation) explains nothing yet: the pause loop waits for an idle one."""
    mod = ((msg or {}).get("game_state") or {}).get("selfsts") or {}
    return bool(mod.get("idle", True))


def _moves(env, mask, legal: list[str], eng) -> list[tuple[int, str, bool, bool]]:
    mask = np.asarray(mask)
    out, seen = [], set()
    for a, x in sorted(env.engine_actions(), key=lambda ax: (not mask[ax[0]], ax[0])):
        if x not in seen:
            seen.add(x)
            out.append((int(a), x, not mask[a], False))
    # The other copies of a grid's identical cards: the env's grid rows hold one row a key, so they have no action of
    # their own; each takes its key's action with its own input (`EnvEpisode.step`'s ``input``). Which copy matters
    # where the pick changes the card in place (an upgrade moves nothing, so the deck's order then differs).
    extra = [x for x in legal if x not in seen and x.startswith("pick grid ")]
    if extra:
        from .compare import grid_cards

        eng = eng() if callable(eng) else eng
        target, cards = grid_cards(eng) or [], eng["cards"]

        def key(x: str) -> str | None:
            j = int(x.split()[2])
            if j >= len(target):
                return None
            return json.dumps({k: v for k, v in cards[target[j]].items() if k != "uuid"}, sort_keys=True)

        own = {key(x): (a, masked) for a, x, masked, _ in out if x.startswith("pick grid ")}
        for x in extra:
            if key(x) in own:
                a, masked = own[key(x)]
                out.append((a, x, masked, True))
    return out


def moves(sh, eng=None) -> list[tuple[int, str, bool, bool]]:
    """The moves a human can make at the shadow's decision, as ``(action, input, masked, override)``: each flat
    action whose engine input the engine allows (`EnvEpisode.engine_actions`), ``masked`` when an env convention
    leaves it out of the network's mask (a reopened card reward, a grid's cancel, a discard with no potion waiting);
    and each pick of another copy of a grid's identical cards, which takes its key's action with its own input
    (``override``). The network's own first, one move an input. ``eng``: the replica's state, or a function giving it."""
    return _moves(sh.env, sh.mask(), sh.replica.legal, eng if eng is not None else sh.replica_state)


def _hand(gs: dict | None) -> list:
    return [c.get("uuid") for c in ((gs or {}).get("combat_state") or {}).get("hand") or []]


def used_since(before: dict | None, gs: dict) -> list[str] | None:
    """The uuids of the cards the game used between ``before`` (the game's state at the decision) and ``gs``, in
    order (the bridge mod's ``selfsts.played``: the count and the last few), or None when the mod does not say (an
    older mod, more cards than it keeps)."""
    was, now = ((before or {}).get("selfsts") or {}).get("played"), (gs.get("selfsts") or {}).get("played")
    if not was or not now:
        return None
    k = int(now["n"]) - int(was["n"])
    last = list(now.get("last") or [])
    return [] if k <= 0 else last[-k:] if k <= len(last) else None


def used_turns(before: dict | None, gs: dict) -> list[int] | None:
    """The turn each card of `used_since` was used in (the bridge mod's ``selfsts.played.turns``, version 22), or
    None when the mod does not say."""
    was, now = ((before or {}).get("selfsts") or {}).get("played"), (gs.get("selfsts") or {}).get("played")
    if not was or not now or now.get("turns") is None:
        return None
    k = int(now["n"]) - int(was["n"])
    turns = [int(t) for t in now["turns"]]
    return [] if k <= 0 else turns[-k:] if k <= len(turns) else None


def used_targets(before: dict | None, gs: dict) -> list[int] | None:
    """The monster each card of `used_since` was aimed at, its index or -1 for none (the bridge mod's
    ``selfsts.played.targets``, version 22), or None when the mod does not say."""
    was, now = ((before or {}).get("selfsts") or {}).get("played"), (gs.get("selfsts") or {}).get("played")
    if not was or not now or now.get("targets") is None:
        return None
    k = int(now["n"]) - int(was["n"])
    targets = [int(t) for t in now["targets"]]
    return [] if k <= 0 else targets[-k:] if k <= len(targets) else None


def hinted(x: str, msg: dict, before: dict | None = None) -> bool:
    """Whether engine input ``x`` agrees with what the game's message says of the click itself, where the state does
    not tell: at a grid's confirm step the bridge mod's ``selfsts.grid_pick`` is the grid index of the card picked
    (identical cards); a play from the hand of ``before`` (the game's state at the decision, its cards' uuids) is of
    the first card the game used since (``selfsts.played``: identical cards, and two cards that both end the fight
    leave one state), or without that report of a card no longer in the message's hand."""
    gs = msg.get("game_state") or {}
    k = (gs.get("selfsts") or {}).get("grid_pick")
    if k is not None and x.startswith("pick grid ") and int(x.split()[2]) != int(k):
        return False
    if before is not None and x.startswith("play "):
        hand, i = _hand(before), int(x.split()[1])
        used = used_since(before, gs)
        if used is not None:
            return bool(used) and i < len(hand) and hand[i] == used[0]
        if i < len(hand) and hand[i] is not None and hand[i] in set(_hand(gs)):
            return False
    return True


def hinted_pair(x1: str, x2: str, msg: dict, before: dict | None) -> bool:
    """`hinted` for two clicks reported as one state: the first as ever; a second play's hand index counts in the
    hand the first play left (the cards it left keep their order, what it drew comes after them), and its card is
    one the game used after the first (``selfsts.played``), or without that report one the message's hand no longer
    holds."""
    if not hinted(x1, msg, before) or not hinted(x2, msg):
        return False
    if before is None or not (x1.startswith("play ") and x2.startswith("play ")):
        return True
    hand, i, j = _hand(before), int(x1.split()[1]), int(x2.split()[1])
    rest = hand[:i] + hand[i + 1:]
    if j >= len(rest) or rest[j] is None:
        return True  # (a card the first play drew: its uuid is not known here)
    used = used_since(before, msg.get("game_state") or {})
    return rest[j] in used[1:] if used is not None else rest[j] not in set(_hand(msg.get("game_state")))


def extra_diffs(eng: dict, msg: dict) -> list[str]:
    """What the pause loop checks beside `compare.compare` (which the agent's own play never needed): a grid's
    confirm step (the engine's ``confirm_screen_up`` or ``is_just_for_confirming`` against CommunicationMod's
    ``confirm_up``), which nothing else tells apart from the grid before the pick (a transform's pick clears the
    selection); and the current map node."""
    gs = msg.get("game_state") or {}
    ss = gs.get("screen_state") or {}
    out = []
    grid = (eng.get("ui") or {}).get("grid")
    if gs.get("screen_type") == "GRID" and grid is not None:
        if "confirm_up" in ss:
            ours = bool(grid.get("confirm_screen_up") or grid.get("is_just_for_confirming"))
            if ours != bool(ss["confirm_up"]):
                out.append(f"grid confirm step: engine {ours} != game {bool(ss['confirm_up'])}")
        # What the grid is for: an event's remove, transform and upgrade open the same cards (Living Wall).
        for k in ("for_upgrade", "for_transform", "for_purge", "any_number", "num_cards"):
            if k in ss and k in grid and ss[k] != grid[k]:
                out.append(f"grid {k}: engine {grid[k]} != game {ss[k]}")
    # The room the run stands in (the bridge mod's ``selfsts.node``): two map nodes of one kind give states that
    # differ in nothing else until the next map screen.
    node, ours = (gs.get("selfsts") or {}).get("node"), (eng.get("run") or {}).get("curr_map_node")
    if node is not None and ours is not None and list(node) != list(ours):
        out.append(f"map node: engine {list(ours)} != game {list(node)}")
    return out


def card_due(ep, msg: dict, diffs: list[str]) -> bool:
    """Whether the game's message ``msg`` is engine episode ``ep``'s state but for cards at the end of the deck that
    the game's deck does not hold yet (``diffs``: what the comparator found between them). A card taken at a card
    screen reaches the game's deck a few frames after the screen has closed (the game's FastCardObtainEffect: 0.01 s
    and the frames around it), and CommunicationMod reports the screen's closing at once: where leaving the cards and
    taking one end at the same screen (Neow's cards: its Leave either way; behind a fight the row is gone or still
    there), the state reported first is the skip's, the pick's a moment later (the user's run of 2026-12-06: a rare
    colourless card taken at Neow was followed as Skip, and the agent had lost track before the first map)."""
    if not diffs or not all(d.startswith("deck: ") for d in diffs):
        return False
    try:
        eng = json.loads(ep.state_json())
        cards = eng["cards"]
        ours = [(cards[o]["id"], cards[o]["times_upgraded"]) for o in eng["player"]["master_deck"]]
        theirs = [(c["id"], c["upgrades"]) for c in msg["game_state"]["deck"]]
    except Exception:  # noqa: BLE001 - nothing told: the move that explains the message stands
        return False
    return len(theirs) < len(ours) and ours[:len(theirs)] == theirs


def frame_of(msg: dict | None) -> int | None:
    """The frames the game had drawn at message ``msg`` (the bridge mod's ``selfsts.frames.n``), None without one."""
    n = ((((msg or {}).get("game_state") or {}).get("selfsts") or {}).get("frames") or {}).get("n")
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def same_state(a: dict, b: dict) -> bool:
    """Whether two engine states are one state up to which of several identical cards is which (their ``uuid``s
    apart): two moves that both explain the game's message are then one move for everything that follows."""
    def strip(v):
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if k != "uuid"}
        return [strip(x) for x in v] if isinstance(v, list) else v

    return strip(a) == strip(b)


def two_steps(sh, explains, first=None) -> list[tuple[int, str, bool, bool]] | None:
    """Two clicks the game reported as one state (a second card queued while the first resolved; a grid's pick and
    its confirm): the first pair of moves (`moves`' tuples) after which a copy of the replica is the game's state
    (``explains(episode, first input, second input)``: no difference), or None. The first move (of ``first``, default `moves`)
    must have no auto-step behind it (the bridge sends those before a second click could land) and must not end the
    episode."""
    for a1, x1, m1, o1 in first if first is not None else moves(sh):
        try:
            c1 = sh.env.copy()
            if c1.step(a1, m1, x1 if o1 else None) or len(c1.inputs()) != 1:
                continue
            r1 = sh.replica.copy()
            r1.act(x1)
            second = _moves(c1, c1.observation()["mask"][0], r1.legal, lambda: json.loads(r1.state_json()))
        except Exception:  # noqa: BLE001 - a move a copy refuses starts no pair
            continue
        for a2, x2, m2, o2 in second:
            try:
                ep = r1.copy()
                ep.act(x2)
                if explains(ep, x1, x2):
                    return [(a1, x1, m1, o1), (a2, x2, m2, o2)]
            except Exception:  # noqa: BLE001
                continue
    return None


def with_autos(sh, explains, first=None) -> tuple[list[tuple[int, str, bool, bool]], int] | None:
    """A click whose env's own steps the human made too before the game stood still (a turn's last card and the END
    TURN it forces, pressed while the card resolved: `two_steps` leaves a first move with an auto-step behind it out,
    and a human who ends their own turns makes exactly that pair; a local addition, 2026-12-04): the moves (`moves`'
    tuples: one, or two when another click came before it) and how many of the env's auto-steps behind the last of
    them the game's state already holds (``explains(episode)``: a copy of the replica after them is the game's
    state), or None."""
    def after(env, replica, move):
        """Copies of the env and the replica after ``move`` and the env's auto-steps behind it, or None (it ends the
        episode)."""
        a, x, m, o = move
        c = env.copy()
        if c.step(a, m, x if o else None):
            return None
        r = replica.copy()
        r.act(x)
        return c, r, c.inputs()[1:]

    def held(replica, autos) -> int:
        """How many of ``autos`` the game's state already holds (0: it is not explained by any number of them)."""
        ep = replica.copy()
        for n, x in enumerate(autos, 1):
            ep.act(x)
            if explains(ep):
                return n
        return 0

    for m1 in first if first is not None else moves(sh):
        try:
            got = after(sh.env, sh.replica, m1)
            if got is None:
                continue
            c1, r1, autos = got
            if autos:
                n = held(r1, autos)
                if n:
                    return [m1], n
                continue
            second = _moves(c1, c1.observation()["mask"][0], r1.legal, lambda r=r1: json.loads(r.state_json()))
        except Exception:  # noqa: BLE001 - a move a copy refuses explains nothing
            continue
        for m2 in second:
            try:
                got = after(c1, r1, m2)
                if got is None or not got[2]:
                    continue
                n = held(got[1], got[2])
                if n:
                    return [m1, m2], n
            except Exception:  # noqa: BLE001
                continue
    return None


def forced_run(sh, explains, limit: int = 8) -> list[tuple[int, str, bool, bool]] | None:
    """Several clicks through decisions that have one move each, which the game's state shows only at their end (the
    Spire Heart's four pages: nothing the comparator reads tells one page from the next, so the first message that
    differs is the map behind the last; a local addition, 2026-12-04: `two_steps` explains two clicks at most, and a
    human who reached the Heart's door lost the advisor there): the moves (`moves`' tuples, three or more: one or two
    are `advise`'s and `two_steps`'s) after which a copy of the replica is the game's state (``explains(episode)``),
    or None. Each decision on the way must have exactly one move of the network's own and no auto-step behind it.

    A potion that can be drunk there is no second move (the user's run of 2026-12-06: an Entropic Brew in the belt at
    the Heart's pages, which the game lets one drink at an event; the pages then had two moves each, nothing was
    tried, and the agent lost track at Act 4's map): a potion drunk or thrown away shows in the state, so the first
    message behind it is explained as a step of its own (`advise`), from whichever page the replica stands on."""
    try:
        env, rep, run = sh.env.copy(), sh.replica.copy(), []
        for _ in range(limit):
            own = [m for m in _moves(env, env.observation()["mask"][0], rep.legal, lambda r=rep: json.loads(r.state_json()))
                   if not m[2] and not m[3] and not m[1].startswith(("potion ", "discard_potion "))]
            if len(own) != 1:
                return None
            a, x, _, _ = own[0]
            taken = len(env.inputs())
            if env.step(a) or len(env.inputs()) != taken + 1:
                return None
            rep.act(x)
            run.append(own[0])
            if len(run) > 2 and explains(rep):
                return run
    except Exception:  # noqa: BLE001 - a step a copy refuses explains nothing
        return None
    return None


def ended_turns(sh, explains, limit: int = 20) -> list[tuple[int, str, bool, bool]] | None:
    """END TURN pressed turn after turn with nothing played between, before the game stood still once (a local
    addition, 2026-12-05: a fight given up, END TURN held or hit as fast as the turns come; the bridge mod then calls
    no state of those turns still, and the first that is still is the death screen or a later turn. `two_steps`
    explains two clicks and `played_run` needs a card): the END TURNs (`moves`' tuples, three or more) after which a
    copy of the replica is the game's state (``explains(episode)``), or None. No auto-step of the env's may stand
    between them (a decision the env would take itself is one the human took: not read here)."""
    try:
        env, rep, run = sh.env.copy(), sh.replica.copy(), []
        for _ in range(limit):
            end = [m for m in _moves(env, env.observation()["mask"][0], rep.legal, lambda r=rep: json.loads(r.state_json()))
                   if m[1] == "end" and not m[3]]
            if len(end) != 1:
                return None
            a, x, _, _ = end[0]
            taken = len(env.inputs())
            done = env.step(a)
            if len(env.inputs()) != taken + 1:
                return None
            rep.act(x)
            run.append(end[0])
            if len(run) > 2 and explains(rep):
                return run
            if done:
                return None
    except Exception:  # noqa: BLE001 - a step a copy refuses explains nothing
        return None
    return None


def played_run(sh, explains, used: list[str] | None, before: dict | None, eng: dict | None = None, first=None,
               limit: int = 3000, seconds: float = 2.5, turns: list[int] | None = None,
               targets: list[int] | None = None, start: tuple | None = None) \
        -> tuple[list[tuple[int, str, bool, bool]], int] | None:
    """Several cards played before the game stood still once: each was clicked while the one before it resolved, so
    the first idle state the game reports is the one behind them all (the user's run of 2026-12-05, floor 27: five
    Angers in two and a half seconds, the last of which ended the fight; `two_steps` explains two clicks, and the
    agent lost track). The bridge mod names the cards the game used since the decision, in order (``used``:
    `used_since`), which leaves only each card's target open: the plays are searched for card by card, the states
    that several orders of targets reach kept once.

    ``before`` is the game's state at the decision: its hand, draw pile and discard pile name the engine's cards
    there (the piles compare in order), and the names follow the engine's cards through the plays (their arena
    handles, `EngineEpisode.card_handles`: a state's ``uuid``s are numbered anew in every dump); a card the game used
    that had no name then (one made since: Anger's copy drawn again) is any card of the hand without a name. A card
    the game used that is not in the engine's hand when its turn comes was played by a move before it and not by a
    click (Havoc's card, Double Tap's second play: the mod counts every card used): no move stands for it.

    ``turns`` (`used_turns`: the turn each card was used in, the mod's version 22) carries the search over END TURN:
    a card of a later turn than the engine's stands behind an END TURN, the click's (a move of the result) or the one
    the env makes by itself behind the turn's last playable card (no move: the env's own step, which the human made;
    the caller takes the env's steps behind every move but the last as made). The next turn's cards clicked while
    the hand was still being dealt leave no still state between the turns.

    ``targets`` (`used_targets`: the monster each card was aimed at, the mod's version 22) leaves nothing of a card's
    play open: without it a run of ten attacks at three monsters is more plays than the search's bounds allow. A
    target no play of the card has (a card that takes none, used while a monster was hovered) is not read.

    Besides the cards and those END TURNs the clicks may hold one that is no card and not END TURN between them (a
    potion drunk before the next card), and one that is no card behind them all (END TURN pressed while they
    resolved).

    ``start`` (`Selection.beyond`: the cards came behind a hand selection's end, clicked while the selection's card
    resolved): copies of the env and of the replica behind that end and the moves that lead there, which the search
    starts from in place of the shadow's decision. The cards are named at the shadow's decision all the same
    (``before`` is the game's state there), and the moves returned begin with the ones given.

    Returns the moves (`moves`' tuples) and how many of the env's own steps behind the last of them the game's state
    already holds (as `with_autos`), or None. ``limit`` engine steps and ``seconds`` bound the search: the pause loop
    waits on it."""
    if not used or before is None:
        return None
    if turns is not None and len(turns) != len(used):
        turns = None
    if targets is not None and len(targets) != len(used):
        targets = None

    def held(replica, autos) -> int:
        ep = replica.copy()
        for n, x in enumerate(autos, 1):
            ep.act(x)
            if explains(ep):
                return n
        return 0

    try:
        eng = eng if eng is not None else sh.replica_state()
        cs = before.get("combat_state") or {}
        handles = sh.replica.card_handles()
        name: dict = {}
        for ours, theirs in (("hand", "hand"), ("draw", "draw_pile"), ("discard", "discard_pile")):
            mine, game = handles.get(ours) or [], cs.get(theirs) or []
            if len(mine) != len(game):
                if ours == "hand":
                    return None
                continue
            for h, c in zip(mine, game):
                if c.get("uuid") is not None:
                    name[h] = c["uuid"]
        known = set(name.values())
        started, made = time.monotonic(), 0

        def spent() -> bool:
            nonlocal made
            made += 1
            return made > limit or time.monotonic() - started > seconds

        def moves_of(env, rep, path, st, fresh):
            if fresh and first is not None:
                return first
            st = st if st is not None else json.loads(rep.state_json())
            return _moves(env, sh.mask() if fresh else env.observation()["mask"][0], rep.legal, lambda: st)

        def child(env, rep, mv):
            """The state behind move ``mv``: the env's copy (its own steps made), the replica's (the move alone),
            those steps, and whether they ended the episode (a forced END TURN the player does not survive: the
            state before it is the game's). None for a move a copy refuses."""
            a, x, m, o = mv
            try:
                r = rep.copy()
                r.act(x)
                c = env.copy()
                over = bool(c.step(a, m, x if o else None))
                return c, r, c.inputs()[1:], over
            except Exception:  # noqa: BLE001 - not on the way
                return None

        def turn_of(rep) -> int:
            return int((json.loads(rep.state_json()).get("am") or {}).get("turn") or 0)

        # A node: env, replica, the moves to it, the replica's state (None: not read yet), the env's own steps behind
        # its last move, whether the episode ended in them, whether the click that is no card is among the moves,
        # the replica's turn (None without ``turns``), whether the env is still the shadow's own (its mask and
        # ``first`` then hold).
        root_turn = int((eng.get("am") or {}).get("turn") or 0) if turns is not None else None

        def potioned(node):
            """The node, and it behind each click that is no card and not END TURN (one such click a run)."""
            env, rep, path, st, autos, over, extra, turn, fresh = node
            yield node
            if autos or over or extra:
                return
            for mv in moves_of(env, rep, path, st, fresh):
                if mv[1].startswith("play ") or mv[1] == "end":
                    continue
                if spent():
                    raise TimeoutError
                got = child(env, rep, mv)
                if got is not None and not got[2] and not got[3] and got[1].kind == "COMBAT_TURN":
                    yield got[0], got[1], path + [mv], None, [], False, True, turn, False

        def advanced(node, to: int):
            """The node at turn ``to``: behind the END TURN the env makes by itself (its steps behind the node's last
            move, made by the human) or the one the human clicked (a move). None when there is no way there."""
            env, rep, path, st, autos, over, extra, turn, fresh = node
            for _ in range(6):
                if turn >= to:
                    break
                if over:
                    return None
                if autos:
                    r = rep.copy()
                    for x in autos:
                        r.act(x)
                    rep, st, autos, fresh = r, None, [], False
                else:
                    end = next((mv for mv in moves_of(env, rep, path, st, fresh) if mv[1] == "end"), None)
                    if end is None:
                        return None
                    if spent():
                        raise TimeoutError
                    got = child(env, rep, end)
                    if got is None:
                        return None
                    env, rep, path, st, autos, over, fresh = got[0], got[1], path + [end], None, got[2], got[3], False
                    if autos:
                        continue
                if rep.kind != "COMBAT_TURN":
                    return None
                turn = turn_of(rep)
            return (env, rep, path, st, autos, over, extra, turn, fresh) if turn == to else None

        layer = [(sh.env, sh.replica, [], eng, [], False, False, root_turn, True)]
        if start is not None:
            layer = [(start[0], start[1], list(start[2]), None, [], False, False,
                      turn_of(start[1]) if turns is not None else None, False)]
        for j, u in enumerate(used):
            onward, seen = [], set()

            def keep(node) -> None:
                key = (node[1].hash, len(node[4]), node[5], node[6])
                if key not in seen:
                    seen.add(key)
                    onward.append(node)

            def expand(node) -> bool:
                env, rep, path, st, autos, over, extra, turn, fresh = node
                ids = rep.card_handles().get("hand") or []
                at = {i for i, e in enumerate(ids) if (name.get(e) == u if u in known else e not in name)}
                if not at:
                    if path:
                        keep(node)
                    return True
                if autos or over:
                    return True
                plays = [mv for mv in moves_of(env, rep, path, st, fresh)
                         if mv[1].startswith("play ") and int(mv[1].split()[1]) in at]
                if targets is not None:
                    want = "tn" if targets[j] < 0 else f"t{targets[j]}"
                    plays = [mv for mv in plays if mv[1].split()[2] == want] or plays
                for mv in plays:
                    if spent():
                        return False
                    got = child(env, rep, mv)
                    if got is not None:
                        keep((got[0], got[1], path + [mv], None, got[2], got[3], extra, turn, False))
                return True

            for node in layer:
                for cand in potioned(node):
                    if turns is not None and cand[7] is not None and turns[j] > cand[7]:
                        cand = advanced(cand, turns[j])
                        if cand is None:
                            continue
                        for later in potioned(cand):
                            if not expand(later):
                                return None
                    elif not expand(cand):
                        return None
            layer = onward
            if not layer:
                return None
        tails = []
        for env, rep, path, st, autos, over, extra, turn, fresh in layer:
            if explains(rep):
                return path, 0
            if autos:
                n = held(rep, autos)
                if n:
                    return path, n
            elif not over:
                tails.append((env, rep, path, st, fresh))
        for env, rep, path, st, fresh in tails:
            for mv in moves_of(env, rep, path, st, fresh):
                if mv[1].startswith("play "):
                    continue
                if spent():
                    return None
                got = child(env, rep, mv)
                if got is None:
                    continue
                if explains(got[1]):
                    return path + [mv], 0
                if got[2]:
                    n = held(got[1], got[2])
                    if n:
                        return path + [mv], n
    except Exception:  # noqa: BLE001 - a search that fails (or runs out of its time) explains nothing
        return None
    return None


class Ahead:
    """The shadow as it would stand after moves the human made in the game and can still take back (`Selection`):
    copies of its env and of its replica after them, with what `Advisor.recommend` reads of a shadow. Nothing of the
    shadow itself changes."""

    def __init__(self, sh, env, replica, made: list[tuple[int, str, bool, bool]]):
        self._sh, self.env, self.replica = sh, env, replica
        self.actions = list(sh.actions) + [m[0] for m in made]
        # (The moves made as the shadow would record them, `Shadow.step`: what a worker replays them by,
        # `estimate.snapshot`.)
        self.unmasked = dict(getattr(sh, "unmasked", {}))
        for k, m in enumerate(made):
            if m[2] or m[3]:
                self.unmasked[len(sh.actions) + k] = (bool(m[2]), m[1] if m[3] else None)
        self._obs = env.observation()

    def mask(self) -> np.ndarray:
        return self._obs["mask"][0]

    def observation(self) -> dict:
        return self._obs

    def replica_state(self) -> dict:
        return json.loads(self.replica.state_json())

    def env_rng(self) -> dict:
        return self.env.rng()

    def __getattr__(self, name: str):
        return getattr(self._sh, name)


class Selection:
    """A hand selection's picks under the human's hand, theirs to take back until the selection ends (the user,
    2026-12-05: a changed pick must not cost them the advisor; a local addition).

    The simulator has no step for a card put back, so a pick made in the game is not the shadow's until the
    selection ends (its confirm, or whatever else ends it): the shadow stays at the decision the human came to the
    selection at, and this object holds the cards picked since, each as its place in the hand at that decision
    (``picked``, in the order picked). The game's state after any pick, put-back or swap is then a copy of the
    replica after the picks that are left, which takes a hand that keeps its order when a card returns to it: the
    bridge mod's HandOrderPatch (version 20, ``selfsts.hand_order``; the unmodded game puts the card at the end,
    an order no engine input leads to, and `agent._play` then takes each pick as it is made, as before)."""

    def __init__(self, sh):
        self.sh = sh
        self.size = len(json.loads(sh.replica.state_json())["player"]["hand"])
        self.picked: list[int] = []
        self.start: dict | None = None  # the recommendation at the decision, kept while cards are picked (the caller's)

    @staticmethod
    def inputs(picked: list[int]) -> list[str]:
        """The engine inputs that pick the cards at places ``picked``, in that order (a pick's index is the card's in
        the hand without the cards picked before it)."""
        out, gone = [], []
        for o in picked:
            out.append(f"pick hand {o - sum(g < o for g in gone)}")
            gone.append(o)
        return out

    def place(self, picked: list[int], x: str) -> int:
        """The place of the card that engine input ``x`` (``pick hand i``) picks once ``picked`` are picked."""
        return [o for o in range(self.size) if o not in picked][int(x.split()[2])]

    def follow(self, explains, clicks: int = 2) -> tuple[list[int], str | None] | None:
        """What the human has done at the selection, read from the game's state (``explains(episode)``: a copy of the
        replica is that state): ``(the cards picked now, None)`` while the selection goes on, ``(the cards picked,
        the engine input behind them)`` when that input ended it (its confirm; anything else the engine allows
        there), or None when nothing tried explains the state. Tried, fewest clicks first: the picks as they were;
        one of them put back (all of them, where there are several); then up to ``clicks`` more inputs after each of
        those (a card that replaces the one picked is a put-back and a pick; a pick and its confirm come as one
        state when clicked fast). ``clicks`` 0: only whether the selection stands as it was or with a card put
        back, for a state already searched."""
        bases = [self.picked] + [self.picked[:j] + self.picked[j + 1:] for j in range(len(self.picked))]
        if len(self.picked) > 1:
            bases.append([])
        for depth in range(min(clicks, 2) + 1):
            for picked in bases:
                got = self._ahead(picked, depth, explains)
                if got is not None:
                    return got
        return None

    def _ahead(self, picked: list[int], depth: int, explains) -> tuple[list[int], str | None] | None:
        def goes_on(x: str, ep) -> bool:
            return x.startswith("pick hand ") and ep.kind == "HAND_SELECT"

        try:
            ep = self.sh.replica.copy()
            for x in self.inputs(picked):
                ep.act(x)
            if depth == 0:
                return (picked, None) if explains(ep) else None
        except Exception:  # noqa: BLE001 - picks the copy or the comparator refuses explain nothing
            return None
        for x in ep.legal:
            try:
                e1 = ep.copy()
                e1.act(x)
                if depth == 1:
                    if explains(e1):
                        return (picked + [self.place(picked, x)], None) if goes_on(x, e1) else (picked, x)
                    continue
                if not goes_on(x, e1):
                    continue  # (two clicks of which the first ends the selection are `two_steps`')
                p1 = picked + [self.place(picked, x)]
            except Exception:  # noqa: BLE001
                continue
            for y in e1.legal:
                try:
                    e2 = e1.copy()
                    e2.act(y)
                    if explains(e2):
                        return (p1 + [self.place(p1, y)], None) if goes_on(y, e2) else (p1, y)
                except Exception:  # noqa: BLE001
                    continue
        return None

    def beyond(self, explains, run=None) -> tuple[list[tuple[int, str, bool, bool]], int] | None:
        """The selection ended and the human clicked on before the game stood still (the user's run of 2026-12-06,
        floor 37: Warcry's card picked and confirmed, END TURN pressed while Warcry was exhausted and Dark Embrace
        drew for it; the next still state was the next turn's, `follow` reads no further than the selection's end,
        and the agent lost track; a local addition): the moves (`moves`' tuples: the picks, the input that ended the
        selection where the env does not make it by itself, the clicks behind them) and how many of the env's own
        steps behind the last of them the game's state already holds (as `with_autos`; ``explains(episode)``: a copy
        of the replica is that state), or None. The env's own steps behind a move that is not the last (the confirm
        of a selection of exactly so many cards) were the human's too: the caller takes them as made
        (`agent._play`'s ``through``).

        Tried behind each way the selection may have ended, the picks as they were and with one of them put back
        before those with one more card picked (`follow`'s states): the env's own steps behind the end (a forced END
        TURN); one more move (END TURN, a card, a potion) and the env's own steps behind it; and, where the game
        used cards since, ``run(env, replica, moves)``: `played_run` from there (copies of the env and of the
        replica behind the selection's end, the moves that lead there)."""
        def over(rep) -> bool:
            return rep.kind != "HAND_SELECT"

        def ways(picked: list[int]):
            """Each way the selection ends with ``picked``: `moves`' answer (the moves, the env's own steps behind
            them not yet the replica's, the env's copy, the replica's)."""
            got = self.moves(picked)
            if got is None:
                return
            made, _, rest, env, rep = got
            if rest or over(rep):
                yield made, rest, env, rep
                return
            for x in rep.legal:
                if x.startswith("pick hand "):
                    continue  # (one more card: a list of its own)
                got = self.moves(picked, x)
                if got is not None and not got[1]:
                    yield got[0], got[2], got[3], got[4]

        def held(rep, autos) -> int:
            ep = rep.copy()
            for n, x in enumerate(autos, 1):
                ep.act(x)
                if explains(ep):
                    return n
            return 0

        bases = [self.picked] + [self.picked[:j] + self.picked[j + 1:] for j in range(len(self.picked))]
        if len(self.picked) > 1:
            bases.append([])
        more = []
        for picked in bases:
            try:
                ep = self.sh.replica.copy()
                for x in self.inputs(picked):
                    ep.act(x)
                more += [picked + [self.place(picked, x)] for x in ep.legal if x.startswith("pick hand ")]
            except Exception:  # noqa: BLE001 - picks the copy refuses lead nowhere
                continue
        for group in (bases, more):
            nodes = []
            for picked in group:
                try:
                    for made, rest, env, rep in ways(picked):
                        if not made:
                            continue
                        rep = rep.copy()
                        for n, x in enumerate(rest, 1):
                            rep.act(x)
                            if over(rep) and explains(rep):
                                return made, n
                        if over(rep) and rep.kind != "TERMINAL":
                            nodes.append((made, env, rep))
                except Exception:  # noqa: BLE001 - a step a copy refuses explains nothing
                    continue
            for made, env, rep in nodes:
                try:
                    behind = _moves(env, env.observation()["mask"][0], rep.legal, lambda r=rep: json.loads(r.state_json()))
                except Exception:  # noqa: BLE001
                    continue
                for mv in behind:
                    try:
                        c, r = env.copy(), rep.copy()
                        c.step(mv[0], mv[2], mv[1] if mv[3] else None)
                        r.act(mv[1])
                        if explains(r):
                            return made + [mv], 0
                        n = held(r, c.inputs()[1:])
                        if n:
                            return made + [mv], n
                    except Exception:  # noqa: BLE001
                        continue
            if run is not None:
                for made, env, rep in nodes:
                    got = run(env, rep, made)
                    if got is not None:
                        return got
        return None

    def moves(self, picked: list[int], last: str | None = None):
        """The picks (and the input ``last`` behind them) as the env takes them from the shadow's decision: ``(the
        moves, as `moves`' tuples; how many of the env's own steps behind the last move are among these inputs; its
        own steps behind it that are not, still to be made; copies of the env and of the replica after the inputs)``,
        or None when the env does not take them so (a step of its own between two moves, an input it has no action
        for)."""
        try:
            env, rep = self.sh.env.copy(), self.sh.replica.copy()
            todo = self.inputs(picked) + ([last] if last else [])
            made, autos, rest = [], 0, []
            while todo:
                x = todo.pop(0)
                if rest:  # the env's own steps behind the last move: the inputs left must be those
                    if x != rest.pop(0):
                        return None
                    rep.act(x)
                    autos += 1
                    continue
                if autos:
                    return None
                state = json.loads(rep.state_json())
                move = next((m for m in _moves(env, env.observation()["mask"][0], rep.legal, state) if m[1] == x), None)
                if move is None:
                    return None
                taken = len(env.inputs())
                env.step(move[0], move[2], x if move[3] else None)
                new = env.inputs()[taken:]
                if not new or new[0] != x:
                    return None
                rep.act(x)
                made.append(move)
                rest = list(new[1:])
            return made, autos, rest, env, rep
        except Exception:  # noqa: BLE001 - a step a copy refuses
            return None


def probabilities(logits, mask) -> np.ndarray:
    """The policy's probabilities over the actions (softmax of the masked logits; 0 where illegal)."""
    z = np.asarray(logits, dtype=np.float64)
    legal = np.asarray(mask).astype(bool)
    p = np.zeros(len(z))
    if legal.any():
        e = np.exp(z[legal] - z[legal].max())
        p[legal] = e / e.sum()
    return p


def pct(p: float) -> str:
    return f"{int(np.floor(p * 100 + 0.5))}%"


class Advisor:
    """The agent's side of the advisor's display (module docs). ``net``: the policy's numpy network (None: no
    recommendation, the mode line alone); ``take``: the bridge's free-kill take on the recommendation; ``win``: what
    `winif`'s workers load (``model``, ``w_model``, ``v_model``, ``take``; for tests ``policy`` and ``values``
    ``"simple"``, ``procs``), or None: no win rates; ``search``: what the search's worker is started with
    (`searchhint.available`'s: the torch interpreter and the search's job keys), or None: no search-backed suggestions.

    **The search-backed suggestion** (`search_wanted`: the bridge mod's key turns it on and off). At each decision the
    human has, the network's choice is marked at once, as ever, with the pip `PIP_WAIT`; the search's worker is
    asked for its action there, and when the answer comes for the decision still on show, the mark is the search's:
    the same one with the pip `PIP_DONE` where the search agrees, else the search's action first (`PIP_MOVED`) and the
    network's own behind it as an alternative. A decision the search does not root (a forced row, a kind the recipe
    leaves to the network) keeps the network's mark without a pip. The bridge's free-kill take stands over both (a
    free kill is taken whatever the search says, as autoplay does). Where the shadow is looked ahead (`Ahead`: the
    picks of a selection that can still be put back) the worker is asked for the state after the picks. A click
    before the answer simply leaves it unread."""

    def __init__(self, port: int | None, net=None, take: bool = False, out: Path | None = None, log=None,
                 style_path: str | Path | None = None, win: dict | None = None, search: dict | None = None):
        self.sender = Sender(port) if port else None
        self.net, self.take = net, take
        self.log = log or (lambda m: None)
        self.seq = _SEQ[0]  # (the next run of a launch that stays open goes on where the last stopped: `close`)
        self.last: dict | None = None  # the payload on show (the keepalive's)
        # The card rewards of the floor the game is on (each by its cards, `_row_key`): those the human has seen
        # (`_card_rows`), and those the network would walk past, with its probability of opening them (`_stance`).
        self.cards_floor, self.cards_seen, self.cards_passed = None, set(), {}
        self.auto: bool | None = None
        self.style_path = Path(style_path) if style_path else None
        self.style_mtime: float | None = None
        self.style = dict(STYLE)
        # A style file there at the start is read at once: the first payloads are in it, not in the defaults until the
        # keepalive's first look a second later (the deck panel's text would change size a second into a run).
        try:
            self._style()
        except Exception:  # noqa: BLE001 - the display must never stop the run
            pass
        self.records = open(Path(out) / "advisor.ndjson", "a", buffering=1) if out else None
        self.rec: dict | None = None  # the recommendation at the current decision
        self.log_rows: list[dict] = []  # the log panel's rows (`rooms`)
        self.followed = [0, 0]  # the human's choices that were the network's, and all of them
        # The win rates (`winif`): the workers' init, their client (started at the first recommendation), and whether
        # a failure turned them off for the run.
        self.win = dict(win) if win else None
        self.win_out = Path(out) if out else None
        self.win_client = None
        self.win_off = False
        self.win_said = False
        self.win_errors: set[str] = set()  # the workers' errors already said in the log (each once, a handful at most)
        # The search-backed suggestion (class docs): what the worker starts with, whether the human asks for it, the
        # client (started the first time it is asked for), why it is off for the run if it failed, the shadow and the
        # option builder of the recommendation on show (`_recommend`), and the run's counts.
        self.search = dict(search) if search else None
        self.search_on = False
        self.search_client = None
        self.search_failed: str | None = None
        self.search_errors = 0
        self._search_sh = None
        self._build = self._alike = None
        self._answer: tuple[int, dict] | None = None  # the worker's latest answer, not yet looked at (`search_wanted`)
        self.searches = {"asked": 0, "answered": 0, "searched": 0, "changed": 0, "seconds": []}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="advisor", daemon=True)
        self.thread.start()

    # ---- the style ----------------------------------------------------------------------------
    def _style(self) -> bool:
        """Reads the style file when it changed; whether the style did."""
        if self.style_path is None:
            return False
        try:
            mtime = self.style_path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime == self.style_mtime:
            return False
        self.style_mtime = mtime
        style = dict(STYLE)
        if mtime is not None:
            try:
                given = json.loads(self.style_path.read_text())
                if not isinstance(given, dict):
                    raise ValueError("not a JSON object")
            except (OSError, ValueError) as e:
                self.log(f"advisor: {self.style_path} not read ({type(e).__name__}: {e}); the style stays")
                return False
            for k, v in given.items():
                if k in STYLE and _fits(k, v):
                    style[k] = v
                elif k in STYLE:  # (a value of another kind would raise here or be refused whole by the mod)
                    self.log(f"advisor: {self.style_path}: {k} = {v!r} is not {_KINDS[k][1]}; its default stays")
        changed, self.style = style != self.style, style
        return changed

    # ---- the payloads -------------------------------------------------------------------------
    def _dress(self) -> None:
        """The payload on show in the current style, with the log panel's rows (the lock held)."""
        adv = self.last["adv"]
        adv["style"] = {**{k: self.style[k] for k in MOD_STYLE}, "win": self.style["win_color"],
                        "search": self.style["search_color"]}
        if self.search is not None:  # (what the mod's key for the search-backed suggestions reads)
            adv["search"] = "failed" if self.search_failed else "off" if self.search_client is None else \
                self.search_client.state
        adv.pop("deck", None)
        if self.style["deck"]:
            # How to draw the deck panel: the mod reads the cards from the game's piles itself.
            adv["deck"] = {"scale": float(self.style["deck_scale"]), "min_scale": float(self.style["deck_min_scale"]),
                           "sort": self.style["deck_sort"], "upgraded": self.style["deck_upgraded"],
                           # (The mod keeps 24 characters of the title; a longer one would only weigh on the datagram.)
                           "title": (self.style["deck_title"] or "")[:24] or None, "rows": int(self.style["deck_rows"]),
                           "rare": self.style["deck_rare"], "uncommon": self.style["deck_uncommon"],
                           "intents": self.style["deck_intents"]}
        adv.pop("log", None)
        if self.style["log"] and self.log_rows:
            # The newest rows the panel can draw: about twice its lines (the mod wraps and drops the oldest itself),
            # and a datagram the loopback takes (macOS's limit is 9,216 bytes: `MAX_DATAGRAM`).
            lines, rows = 0, []
            for row in reversed(self.log_rows):
                lines += len(row["lines"])
                if rows and lines > 2 * int(self.style["log_lines"]):
                    break
                rows.insert(0, row)
            adv["log"] = {"rows": rows, "title": self.style["log_title"] or None,
                          "max_lines": int(self.style["log_lines"]), "width": float(self.style["log_width"]),
                          "on_screens": bool(self.style["log_on_screens"]),
                          **({"y": float(self.style["log_y"])} if self.style["log_y"] is not None else {})}
            while rows and len(json.dumps(self.last, separators=(",", ":"), ensure_ascii=False).encode()) > MAX_DATAGRAM:
                del rows[0]
            if not rows:
                del adv["log"]  # (one row past the limit: the marks and the mode go without the panel)

    def _send(self, body: dict) -> None:
        with self.lock:
            self.seq += 1
            self.last = {"adv": {"seq": self.seq, **body}}
            self._dress()
            if self.sender is not None:
                self.sender.send(self.last)

    def _loop(self) -> None:
        while not self.stop.wait(KEEPALIVE):
            with self.lock:
                if self.last is not None and self.sender is not None:
                    if self._style():
                        self._dress()
                    self.sender.send(self.last)

    def rooms(self, rows: list[dict]) -> None:
        """The log panel's rows (`recent.Recent.rows`): kept, and sent with the payload on show (the same ``seq``: the
        marks and their fade are another matter)."""
        with self.lock:
            self.log_rows = rows
            if self.last is not None:
                self._dress()
                if self.sender is not None:
                    self.sender.send(self.last)

    def mode(self, auto: bool, lines: list | None = None) -> None:
        """The agent plays (``auto``) or follows the human with nothing to recommend (``lines``: why)."""
        if self.auto == auto and lines is None and self.rec is None:
            return
        self.auto, self.rec = auto, None
        self._send({"auto": auto, "marks": [], **({"lines": lines} if lines else {})})

    def recommend(self, sh, msg: dict, kind: str, cands: list[tuple[int, str]], command, eng=None,
                  win: bool = True) -> dict | None:
        """The recommendation at the human's decision: computed, sent and returned (None without a network or on a
        failure: the mode line alone). ``cands``: the network's legal actions with their engine inputs (`moves`' unmasked
        ones); ``command(x)``: the CommunicationMod command of engine input ``x`` (None when it has none); ``eng``: the
        replica's state or a function giving it (the shop's labels); ``win``: the win rate if an option is taken is
        estimated too (not where ``sh`` is the shadow looked ahead, `Ahead`: the win rates' workers mirror the shadow
        itself; the search's worker is asked there as well, its snapshot being the picks made on top of the shadow's
        actions: the user, 2026-12-06, "search is off when gambling chip selecting cards after the first one")."""
        self._style()
        self.auto = False
        gs = msg.get("game_state") or {}
        try:
            rec = self._recommend(sh, gs, kind, cands, command, eng)
        except Exception as e:  # noqa: BLE001 - the display must never stop the run
            self.log(f"advisor: no recommendation at decision {len(sh.actions)} ({type(e).__name__}: {e})")
            rec = None
        self.rec = rec
        self._search_sh = sh
        # The search is asked for this decision (below): the network's choice says so while it runs.
        ask = rec is not None and self._search_open(rec)
        if ask and rec["marks"]:
            rec["marks"][0]["pip"] = PIP_WAIT
        hand = [c.get("uuid") for c in (gs.get("combat_state") or {}).get("hand") or []]
        body = {"auto": False, "screen": gs.get("screen_type") or "", "floor": gs.get("floor", -1),
                **({"hand": hand} if gs.get("combat_state") else {}),
                "marks": rec["marks"] if rec else [], **({"lines": rec["lines"]} if rec and rec["lines"] else {})}
        self._send(body)
        if rec is not None:
            rec["seq"] = self.seq
            if win:
                self._win_start(sh, rec)
            if ask:
                self._search_start(sh, rec)
        return rec

    # ---- the search-backed suggestion (`sts_bridge.searchhint`) ---------------------------------
    def search_wanted(self, on: bool | None, sh=None) -> None:
        """The human asks for the search-backed suggestions, or no longer does (the mod's ``selfsts.search``, read by
        the agent at every message: the pause loop's polls). Turned on, the worker is started if it is not there yet
        (``sh``: the shadow, for its config and seed) and the recommendation on show is searched at once; turned off,
        a search under way is left unread. The worker's answer is taken up here too, in the agent's own thread (the
        reader thread only keeps it: the mark of an action not among those shown is made from the shadow's state)."""
        with self.lock:
            answer, self._answer = self._answer, None
        if answer is not None:
            self._search_apply(*answer)
        if on is None:  # (a message that does not say: `search_asked`)
            return
        on = bool(on) and self.search is not None and self.search_failed is None
        if on == self.search_on:
            return
        self.search_on = on
        self.log(f"advisor: search-backed suggestions {'on' if on else 'off'}")
        rec, own = self.rec, self._search_sh
        if on:
            if sh is not None:
                self._search_client(sh)
            if rec is not None and own is not None and rec.get("decision") == len(own.actions) and self._search_open(rec):
                with self.lock:
                    self._pip(rec, PIP_WAIT)
                self._search_start(own, rec)
        elif rec is not None:
            with self.lock:
                if rec.pop("search_job", None) is not None:
                    self._pip(rec, None)

    def _search_open(self, rec: dict) -> bool:
        """Whether the search is asked at the decision of ``rec``: it is on, there are options to choose from, and the
        bridge's free-kill take does not stand there already."""
        return self.search_on and self.search is not None and self.search_failed is None and bool(rec.get("options")) \
            and not rec.get("free_kill") and "search" not in rec

    def _search_client(self, sh):
        """The worker's client, started the first time (its networks load in the worker: nothing here waits)."""
        if self.search_client is None:
            from . import searchhint

            self.search_client = searchhint.Client(
                self.search["python"], {"cfg": sh.cfg, "seed": sh.seed_u64, "job": self.search["job"]}, self._searched,
                self._search_state, self.win_out / "advisor_search_worker.log" if self.win_out else None)
            self.log("advisor: the search-backed suggestions' worker is starting (sts_bridge.searchhint)")
            self._redress()
        return self.search_client

    def _search_state(self, state: str, detail) -> None:
        """The worker is ready, or failed (the client's reader thread): said in the log and to the mod."""
        try:
            if state == "ready":
                self.log(f"advisor: the search is loaded ({detail.get('device')}, {detail.get('seconds')} s)")
            else:
                self._search_fail(str(detail))
            self._redress()
        except Exception:  # noqa: BLE001 - the display must never stop the run (nor kill the reader thread)
            pass

    def _search_fail(self, why: str) -> None:
        if self.search_failed is None:
            self.search_failed = why
            self.search_on = False
            self.log(f"advisor: no search-backed suggestions this run ({why})")
        with self.lock:
            rec = self.rec
            if rec is not None and rec.pop("search_job", None) is not None:
                self._pip(rec, None)

    def _redress(self) -> None:
        """The payload on show sent again as it is (the same ``seq``), for what `_dress` says of the search."""
        with self.lock:
            if self.last is not None:
                self._dress()
                if self.sender is not None:
                    self.sender.send(self.last)

    def _pip(self, rec: dict, pip: str | None) -> None:
        """The pip on the first mark of ``rec`` set or taken off, and the payload sent again if ``rec`` is the one
        on show (the same ``seq``: nothing fades in again). The lock is held."""
        if not rec.get("marks"):
            return
        if pip is None:
            rec["marks"][0].pop("pip", None)
        else:
            rec["marks"][0]["pip"] = pip
        if self.last is not None and self.last["adv"].get("seq") == rec.get("seq"):
            self.last["adv"]["marks"] = rec["marks"]
            if rec.get("lines"):
                self.last["adv"]["lines"] = rec["lines"]
            self._dress()
            if self.sender is not None:
                self.sender.send(self.last)

    def _search_start(self, sh, rec: dict) -> None:
        """Asks the worker for the search's action at the decision of ``rec`` (its answer arrives at `_searched`).
        Never raises: a failure turns the search off for the run."""
        try:
            from .estimate import snapshot

            client = self._search_client(sh)
            snap = snapshot(sh, [list(r) for r in sh.rng_sets])
            with self.lock:  # (`_searched` reads the job's id under the lock: an answer that came at once finds it)
                rec["search_job"] = client.submit(snap)
                rec["search_t0"] = time.monotonic()
                self.searches["asked"] += 1
        except BaseException as e:  # noqa: BLE001 - the display must never stop the run (a Rust panic neither)
            from .estimate import recoverable

            if not recoverable(e):
                raise
            self._search_fail(f"{type(e).__name__}: {e}")

    def _searched(self, jid: int, res: dict) -> None:
        """The worker's answer (the client's reader thread): kept for the agent's next poll (`search_wanted`)."""
        with self.lock:
            self._answer = (jid, res)

    def _search_apply(self, jid: int, res: dict) -> None:
        """The worker's answer shown, if it is of the recommendation still on show (the agent's thread)."""
        try:
            with self.lock:
                rec = self.rec
                if rec is None or rec.get("search_job") != jid or self.last is None \
                        or self.last["adv"].get("seq") != rec.get("seq"):
                    return
                del rec["search_job"]
                st = self.searches
                st["answered"] += 1
                if "error" in res:
                    self.search_errors += 1
                    if self.search_errors <= 5:
                        self.log(f"advisor: the search at decision {rec['decision']} failed: {res['error']}")
                    rec["search"] = {"error": res["error"]}
                    self._pip(rec, None)
                    return
                a, sec = int(res["action"]), round(time.monotonic() - rec["search_t0"], 3)
                rec["search"] = {"action": a, "policy": int(res["policy"]), "searched": bool(res["searched"]), "seconds": sec}
                if not res["searched"]:
                    self._pip(rec, None)
                    return
                st["searched"] += 1
                st["seconds"].append(sec)
                if a == rec["top"] or (self._alike is not None and self._alike(a, rec["top"])):
                    # (The search's move: the mark's own, or another copy of the same card at the same target.)
                    if a != rec["top"]:
                        rec["search"]["same_card"] = True
                    rec["lines"] = self._lines(rec)
                    self._pip(rec, PIP_DONE)
                    return
                if not self._retop(rec, a):
                    self._pip(rec, None)
                    return
                st["changed"] += 1
                # The mark moved: a payload of its own (the marks fade in at their new place).
                self.seq += 1
                adv = self.last["adv"]
                adv["seq"] = rec["seq"] = self.seq
                adv["marks"] = rec["marks"]
                if rec["lines"]:
                    adv["lines"] = rec["lines"]
                self._dress()
                if self.sender is not None:
                    self.sender.send(self.last)
        except Exception as e:  # noqa: BLE001 - the display must never stop the run
            self.log(f"advisor: a search's answer was not shown ({type(e).__name__}: {e})")

    def _retop(self, rec: dict, a: int) -> bool:
        """The search's action ``a`` made the first option and the first mark of ``rec``, the network's own choice the
        next (the lock is held). False, and nothing changed, when ``a`` is no option that can be shown."""
        was = rec["top"]
        i = next((i for i, o in enumerate(rec["options"]) if o["action"] == a), None)
        if i is None:
            made = self._build(a) if self._build is not None else None
            if made is None:
                return False
            option, mark, text = made
        else:
            option, text = rec["options"].pop(i), rec["shown"].pop(i)[1]
            j = next((j for j, m in enumerate(rec["mark_actions"]) if m == a), None)
            mark = None if j is None else rec["marks"].pop(j)
            if j is not None:
                rec["mark_actions"].pop(j)
        for m in rec["marks"]:
            m.pop("pip", None)
        rec["options"].insert(0, option)
        rec["shown"] = [(0, text)] + [(k + 1, t) for k, (_, t) in enumerate(rec["shown"])]
        if mark is not None:
            mark["pip"] = PIP_MOVED
            rec["marks"].insert(0, mark)
            rec["mark_actions"].insert(0, a)
        rec["top"], rec["policy_top"] = a, was
        rec["lines"] = self._lines(rec)
        return True

    # ---- the win rate if an option is taken (`sts_bridge.winif`) --------------------------------
    def _win_start(self, sh, rec: dict) -> None:
        """Starts the estimate of ``rec``'s options in the workers (started here the first time): its numbers arrive
        at `_wins`. Never raises: a failure turns the win rates off for the run."""
        if self.win is None or self.win_off or not self.style["win"] or not rec["options"]:
            return
        try:
            from . import winif
            from .estimate import goal_of, snapshot

            if self.win_client is None:
                init = {k: v for k, v in self.win.items() if k != "procs"}
                n = int(self.win.get("procs") or winif.procs())
                self.win_client = winif.Client(
                    {**init, "cfg": sh.cfg, "seed": sh.seed_u64, "goal": goal_of(sh.stop, sh.final_act),
                     **rules_of(sh)}, n, self._wins,
                    self.win_out / "advisor_win_workers.log" if self.win_out else None)
                self.log(f"advisor: the win rate if an option is taken: {n} worker process{'es' if n != 1 else ''}, "
                         f"{int(self.style['win_worlds'])} worlds an option (sts_bridge.winif)")
            worlds = max(1, min(64, int(self.style["win_worlds"])))
            snap = snapshot(sh, [list(r) for r in sh.rng_sets])
            # (`_wins` reads the job's id under the lock: a job that came back at once finds it there. `submit` only
            # queues the job: nothing here waits on a worker.)
            with self.lock:
                rec["win_job"] = self.win_client.submit(snap, [o["action"] for o in rec["options"]],
                                                        winif.world_seeds(0, rec["decision"], worlds))
        except BaseException as e:  # noqa: BLE001 - the display must never stop the run (a Rust panic neither)
            from .estimate import recoverable

            if not recoverable(e):
                raise
            self.win_off = True
            self.log(f"advisor: no win rates this run ({type(e).__name__}: {e})")

    def _wins(self, jid: int, done: dict) -> None:
        """An estimate's numbers (`winif.Client`'s reader thread): written into the recommendation they belong to, if
        it is still the one on show, and sent in its payload (the same ``seq``)."""
        try:
            from .winif import pct as win_pct

            with self.lock:
                rec = self.rec
                if rec is None or rec.get("win_job") != jid or self.last is None or self.last["adv"].get("seq") != rec.get("seq"):
                    return
                rec["win_seconds"] = done.get("seconds")
                got = False
                for o in rec["options"]:
                    w = (done.get("wins") or {}).get(o["action"]) or {}
                    if w.get("p") is not None:
                        o["win"], o["win_n"], got = round(float(w["p"]), 4), int(w["n"]), True
                if not self.win_said:
                    self.win_said = True
                    self.log(f"advisor: the first win rates took {done.get('seconds')} s" + ("" if got else " and gave none"))
                for e in done.get("errors") or []:
                    if e not in self.win_errors and len(self.win_errors) < 5:
                        self.win_errors.add(e)
                        self.log(f"advisor: win rates at decision {rec['decision']}: {e}")
                if not got:
                    return
                wins = {o["action"]: win_pct(o["win"]) for o in rec["options"] if o.get("win") is not None}
                for m, a in zip(rec["marks"], rec["mark_actions"]):
                    if a in wins and self.style["win_marks"]:
                        m["win"] = wins[a]
                rec["lines"] = self._lines(rec)
                adv = self.last["adv"]
                adv["marks"] = rec["marks"]
                if rec["lines"]:
                    adv["lines"] = rec["lines"]
                self._dress()
                if self.sender is not None:
                    self.sender.send(self.last)
        except Exception as e:  # noqa: BLE001 - the display must never stop the run (nor kill the reader thread)
            self.log(f"advisor: a win rate was not shown ({type(e).__name__}: {e})")

    def _lines(self, rec: dict) -> list:
        """The panel's lines of a recommendation: the choice, then up to two alternatives, each with the policy's
        probability and, once it is known, the win rate if it is taken (the colour ``win``)."""
        lines = []
        if not self.style["lines"]:
            return lines
        from .winif import pct as win_pct

        for o, (rank, text) in zip(rec["options"], rec["shown"]):
            if rank >= 3:
                continue
            line = [["" if rank == 0 else "or ", "dim"], [o["label"], "adv" if rank == 0 else "text"], [f"  {text}", "dim"]]
            if o.get("win") is not None:
                line.append([f"   win {win_pct(o['win'])}", "win"])
            lines.append(line)
        if rec.get("free_kill") and lines:
            lines[0].append(["  (free kill)", "dim"])
        found = rec.get("search") or {}
        if found.get("searched") and lines:
            lines[0].append(["  (search)", "dim"])
            if rec.get("policy_top") is not None and len(lines) > 1 and rec["options"][1]["action"] == rec["policy_top"]:
                lines[1].append(["  (the network alone)", "dim"])
        return lines

    def _recommend(self, sh, gs: dict, kind: str, cands, command, eng) -> dict | None:
        if (kind == "MATCH_GAME" and getattr(sh, "match_rule", False)) or (
                kind == "CHEST" and getattr(sh, "chest_rule", False) and sh.rule_pick() is not None) or (
                kind == "COMBAT_REWARD" and getattr(sh, "claim_rule", False) and sh.rule_pick() is not None):
            return self._match_rule(sh, gs, kind, cands, command, eng)
        if self.net is None or not cands:
            return None
        obs, mask = sh.observation(), sh.mask()
        logits = self.net.logits(obs, mask)
        p = probabilities(logits, mask)
        from .net import greedy_action

        top = int(greedy_action(logits))
        net_top = top
        if self.take:
            from .take import kill_for

            kill = kill_for(sh.env, obs, mask, top, self.net.logits)
            top = top if kill is None else int(kill)
        inputs = dict(cands)
        rows = self._card_rows(kind, gs, inputs, eng)
        self._stance(gs, rows, inputs.get(top), p, top)
        if kind == "CARD_REWARD":
            stayed = self._cards_shown(gs, eng)
            skip = next((int(a) for a, x in inputs.items() if x == "skip"), None)
            if stayed is not None and skip is not None:
                # The cards of a row the network would have walked past (`_stance`): it takes none of them, and
                # the numbers are its policy's from the reward screen on (it opens the row with probability
                # ``stayed``, and only then weighs the cards against Skip).
                p = stayed * p
                p[skip] += 1.0 - stayed
                top = net_top = skip
        unseen = [a for a, _ in rows] if self.style["look_first"] else []
        if unseen and (top in unseen or inputs.get(top) in (None, "confirm")):
            # The network is done with the screen's other items and what is left is its verdict on cards the human
            # has not seen (a row to open, or Proceed past it): the row is marked, the verdict waits for the cards.
            look = self._look(sh, gs, kind, unseen[0], inputs[unseen[0]], top, command, eng)
            if look is not None:
                return look
        order = [top] + [int(a) for a in np.argsort(-p, kind="stable") if int(a) != top and int(a) in inputs
                         and p[a] >= float(self.style["min_p"])]
        # (Beside a row of unseen cards the choice stands alone: the alternatives' numbers are the verdict too.)
        order = order[: 1 if unseen else max(1, int(self.style["max_marks"]))]
        hand = (gs.get("combat_state") or {}).get("hand") or []
        marks, mark_actions, options, shown = [], [], [], []

        def build(a: int):
            """Action ``a`` as an option, its mark (None without a command) and its percent as text; None when it is
            no move of the network's here. (Kept for the search's action, which may be none of those shown.)"""
            x = inputs.get(int(a))
            if x is None:
                return None
            option = {"action": int(a), "input": x, "p": round(float(p[a]), 4), "label": describe(x, kind, gs, eng)}
            cmd, mark = command(x), None
            if cmd:
                mark = {"cmd": cmd, "p": round(float(p[a]), 3)}
                tok = x.split()
                if tok[0] == "play" and int(tok[1]) < len(hand) and hand[int(tok[1])].get("uuid"):
                    mark["uuid"] = hand[int(tok[1])]["uuid"]
            return option, mark, pct(p[a])

        def alike(a: int, b: int) -> bool:
            """Two plays of identical cards at one target: one move, whichever copy is named (the search's network
            and this one break such a tie their own way)."""
            xa, xb = inputs.get(int(a)), inputs.get(int(b))
            if xa is None or xb is None:
                return False
            ta, tb = xa.split(), xb.split()
            if ta[0] != "play" or tb[0] != "play" or ta[2] != tb[2] or max(int(ta[1]), int(tb[1])) >= len(hand):
                return False
            ca, cb = hand[int(ta[1])], hand[int(tb[1])]
            return {k: v for k, v in ca.items() if k != "uuid"} == {k: v for k, v in cb.items() if k != "uuid"}

        self._build, self._alike = build, alike
        for rank, a in enumerate(order):
            made = build(a)
            if made is None:
                continue
            option, mark, text = made
            options.append(option)
            shown.append((rank, text))
            if mark is not None:
                marks.append(mark)
                mark_actions.append(a)
        # (``mark_actions``: each mark's option, and ``shown``: each option's rank among the policy's choices and its
        # percent as text, for the lines made again when the win rates arrive: `_wins`, `_lines`.)
        rec = {"decision": len(sh.actions), "kind": kind, "floor": gs.get("floor"), "top": top, "options": options,
               "marks": marks, "mark_actions": mark_actions, "shown": shown, "free_kill": top != net_top}
        rec["lines"] = self._lines(rec)
        return rec

    @staticmethod
    def _row_key(st: dict, ordinals) -> tuple:
        """What tells one row of reward cards from another, on the reward screen and opened: which cards they are
        (their ordinals into the state's card table and their uuids are the canonical state's, renumbered from one
        state to the next; two rows of the very same cards are one row here, which costs the second its look)."""
        return tuple((st["cards"][o]["id"], st["cards"][o]["times_upgraded"]) for o in ordinals)

    def _cards_floor(self, gs: dict) -> None:
        """The rows of cards kept (`cards_seen`, `cards_passed`) are the floor's the game is on."""
        if self.cards_floor != gs.get("floor"):
            self.cards_floor, self.cards_seen, self.cards_passed = gs.get("floor"), set(), {}

    def _cards_shown(self, gs: dict, eng) -> float | None:
        """The card reward on the screen is one the human has seen (`_card_rows`): its cards, by the floor. Returns
        the probability the network had of opening it where it would have walked past it (`_stance`), else None."""
        try:
            st = eng() if callable(eng) else eng
            key = self._row_key(st, st["ui"]["card_reward"]["reward_group"])
        except (KeyError, TypeError, IndexError):
            return None
        self._cards_floor(gs)
        self.cards_seen.add(key)
        return self.cards_passed.get(key)

    def _card_rows(self, kind: str, gs: dict, inputs: dict, eng) -> list[tuple[int, tuple]]:
        """The network's moves that open a row of cards of the reward screen the human has not seen yet (never
        opened since the screen came up), in the screen's order, each with its row's key (`_row_key`); none off a
        reward screen. The network is shown a reward's cards with the reward screen itself (the env's observation:
        the game has rolled them by then and only draws them at a click), so its choice there is already its
        verdict on them; the human sees them at the click. (A row opened and skipped is no move of the network's
        any more, the env's reopen convention, as long as the env remembers the skip; the rows seen are kept here
        as well.)"""
        if kind != "COMBAT_REWARD" or gs.get("screen_type") != "COMBAT_REWARD":
            return []
        try:
            st = eng() if callable(eng) else eng
            rewards = st["ui"]["combat_reward"]["rewards"]
            self._cards_floor(gs)
            rows = []
            for a, x in inputs.items():
                tok = x.split()
                if tok[0] != "opt" or len(tok) != 2 or not tok[1].isdigit() or int(tok[1]) >= len(rewards):
                    continue
                r = rewards[int(tok[1])]
                key = self._row_key(st, r["cards"]) if r.get("type") == "CARD" and r.get("cards") else None
                if key is not None and key not in self.cards_seen:
                    rows.append((int(tok[1]), int(a), key))
        except (KeyError, TypeError, IndexError):
            return []
        return [(a, key) for _, a, key in sorted(rows)]

    def _stance(self, gs: dict, rows: list[tuple[int, tuple]], x_top: str | None, p, top: int) -> None:
        """What the network makes of the reward screen's rows of cards not seen yet, kept for the card screen
        (`cards_passed`): where its choice is Proceed past them, each row's probability of being opened instead
        (against Proceed). Opened by the human all the same (the row is what the advisor marks: ``look_first``),
        the card screen then says what the network's own play comes to, Skip, where the policy asked afresh inside
        a screen it would not have entered may name a card (measured 2026-12-06 over six runs of the simulator:
        in 3 of 23 such rows)."""
        for a, key in rows:
            if x_top == "confirm" and p[a] + p[top] > 0.0:
                self.cards_passed[key] = float(p[a] / (p[a] + p[top]))
            else:
                self.cards_passed.pop(key, None)

    def _look(self, sh, gs: dict, kind: str, a: int, x: str, net_top: int, command, eng) -> dict | None:
        """The recommendation at a reward screen with a row of cards the human has not seen (`_card_rows`): the row,
        with no number (action ``a``, engine input ``x``). No options: no probability and no win rate is shown, and
        nothing is searched; ``network`` keeps the network's own choice there (``net_top``: the row, or Proceed past
        it), which a human who takes it has followed as well (`played`). None when the row has no command."""
        cmd = command(x)
        if not cmd:
            return None
        lines = [[["", "dim"], [describe(x, kind, gs, eng), "adv"], ["  see the cards first", "dim"]]] if self.style["lines"] else []
        return {"decision": len(sh.actions), "kind": kind, "floor": gs.get("floor"), "top": a, "network": int(net_top),
                "options": [], "marks": [{"cmd": cmd}], "mark_actions": [a], "shown": [], "free_kill": False, "lines": lines}

    def _match_rule(self, sh, gs: dict, kind: str, cands, command, eng) -> dict | None:
        """A Match and Keep pick the env shows for the human (`shadow.Shadow.match_rule`): the network never learned one,
        so the rule's card is marked (the lowest face-down position, what autoplay flips: `shadow.Shadow.rule_pick`) and
        the panel says any card may be flipped; the agent follows whichever is. No options: no policy probability and no
        win rate to show, and a flip of another card is no disagreement with the network for the log panel.

        A closed chest the env leaves to the human (`shadow.Shadow.chest_rule`) likewise: the chest is marked (the
        rule opens it, as the release's env does by itself), and the game's Skip Chest button is followed too.

        A reward screen's gold or potion the env leaves to the human (`shadow.Shadow.claim_rule`) likewise: the item
        the rule claims next is marked, "yours to take" as before the env left it (`forced`), and the screen's other
        items may be taken first."""
        a = sh.rule_pick()
        x = dict(cands).get(a) if a is not None else None
        if x is None:
            return None
        cmd = command(x)
        label = describe(x, kind, gs, eng)
        # (The boss chest has no such button: its relics are skipped once it is open.)
        note = "  any card may be flipped" if kind == "MATCH_GAME" else "  yours to take" if kind == "COMBAT_REWARD" else \
            "" if gs.get("room_type") == "TreasureRoomBoss" else "  (Skip Chest leaves it closed)"
        lines = [[["", "dim"], [label, "adv"], [note, "dim"]]] if self.style["lines"] else []
        return {"decision": len(sh.actions), "kind": kind, "floor": gs.get("floor"), "top": a, "options": [],
                "marks": [{"cmd": cmd, "p": 1.0}] if cmd else [], "mark_actions": [a] if cmd else [], "shown": [],
                "free_kill": False, "lines": lines}

    def forced(self, msg: dict, cmd: str, label: str, why: str = "the only move") -> None:
        """The env's own next step left for the human to click (a forced END TURN, a selection's confirm, a chest:
        `agent._play`'s ``hold_step``; a reward screen's gold or potion: ``hold_claims``): the one move there is,
        marked where CommunicationMod's command ``cmd`` would click, with ``why`` beside its name in the panel."""
        self._style()
        self.auto, self.rec = False, None
        gs = msg.get("game_state") or {}
        hand = [c.get("uuid") for c in (gs.get("combat_state") or {}).get("hand") or []]
        lines = [[["", "dim"], [label, "adv"], [f"  {why}", "dim"]]] if self.style["lines"] else []
        self._send({"auto": False, "screen": gs.get("screen_type") or "", "floor": gs.get("floor", -1),
                    **({"hand": hand} if gs.get("combat_state") else {}),
                    "marks": [{"cmd": cmd, "p": 1.0}], **({"lines": lines} if lines else {})})

    def played(self, action: int, x: str, label: str | None = None) -> None:
        """The human played env action ``action`` (engine input ``x``): recorded against the recommendation."""
        rec = self.rec
        self.followed[1] += 1
        # (At a row of cards not seen yet the mark is the row and the network's own choice may be Proceed: either.)
        agreed = rec is not None and action in (rec["top"], rec.get("network", rec["top"]))
        self.followed[0] += bool(agreed)
        if self.records is not None:
            self.records.write(json.dumps({
                "decision": rec["decision"] if rec else None, "kind": rec["kind"] if rec else None,
                "floor": rec["floor"] if rec else None, "played": action, "input": x, "label": label,
                "agreed": bool(agreed), "options": rec["options"] if rec else None,
                # (The search's answer at the decision, when it was asked and came before the click: its action, the
                # network's own, whether the decision was searched, the seconds from the ask to the answer.)
                **({"search": rec["search"]} if rec and rec.get("search") else {})}) + "\n")
        self.rec = None

    def lost(self, why: str) -> None:
        """The agent no longer follows the game: said on the panel, whoever the key says plays (``lost``: the mod shows
        these lines in place of its own mode line, so the key cannot make the panel promise an autoplay that will
        not come)."""
        self.auto, self.rec = False, None
        self._send({"auto": False, "lost": True, "marks": [],
                    "lines": [[["Lost track of the game", "bad"]], [[why[:80], "dim"]],
                              [["The network plays and suggests no more this run", "dim"]]]})

    def summary(self) -> dict:
        out = {"human_decisions": self.followed[1], "agreed": self.followed[0]}
        if self.searches["asked"]:
            sec = sorted(self.searches["seconds"])
            out["search"] = {**{k: self.searches[k] for k in ("asked", "answered", "searched", "changed")},
                             "median_s": sec[len(sec) // 2] if sec else None,
                             "p90_s": sec[min(len(sec) - 1, int(0.9 * len(sec)))] if sec else None,
                             **({"failed": self.search_failed} if self.search_failed else {})}
        return out

    def close(self) -> None:
        _SEQ[0] = max(_SEQ[0], self.seq)
        self.stop.set()
        self.thread.join(timeout=2.0)
        for client in (self.win_client, self.search_client):
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
        if self.sender is not None:
            self.sender.close()
        if self.records is not None:
            self.records.close()


def win_of(job: dict, net) -> dict | None:
    """What `winif`'s workers load for the job's advisor (`Advisor`'s ``win``), or None: no win rates. They need the
    policy's export and the display's two networks (``w_model`` at map screens, ``v_model`` at a fight's turn
    starts: launch's default run has both), each the kind of export the display takes it for (`wtrack.refusal`);
    ``job["advisor_win"]`` gives the dict itself (tests: stand-ins), or False: off."""
    given = job.get("advisor_win")
    if given is False or net is None:
        return None
    if isinstance(given, dict):
        return dict(given)
    if not (job.get("model") and job.get("w_model") and job.get("v_model")):
        return None
    # The display's own test of what each network is (a W fit's export for the map screens, a win-probability V's for
    # the turn starts): the workers would load anything, and a policy's own W is no probability.
    from .wtrack import refusal

    if refusal(job["w_model"], "map_screen") is not None or refusal(job["v_model"], "turn_start") is not None:
        return None
    return {"model": str(job["model"]), "w_model": str(job["w_model"]), "v_model": str(job["v_model"]),
            "take": bool(job.get("take_free_kills"))}


def from_job(job: dict, net, link) -> Advisor | None:
    """The job's advisor (``job["advisor"]``: launch's default with ``--policy net``), or None."""
    if not job.get("advisor"):
        return None
    return Advisor(job.get("advisor_port"), net=net, take=bool(job.get("take_free_kills")), out=Path(job["out"]),
                   log=link.log, style_path=job.get("advisor_style"), win=win_of(job, net),
                   search=job.get("search_hints") if net is not None else None)
