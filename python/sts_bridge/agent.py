"""The process CommunicationMod spawns (its config's ``command``): reads the job that
``sts_bridge.launch`` wrote, speaks CommunicationMod's protocol on stdin/stdout, and writes
``result.json`` when done.

The protocol: the agent prints ``ready``; the game then sends a state JSON whenever it is stable
and waiting for a command (``ready_for_command``), and the agent answers each with one command.
stdout carries commands only: logs go to ``agent.log`` (stderr lands in the game directory's
``communication_mod_errors.log``).
"""

from __future__ import annotations

import copy
import json
import math
import queue
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path


# The settle loop of the shadow's comparison: up to MAX_WAITS ``wait WAIT_FRAMES`` before a
# difference counts (about 3 s of game time at 60 fps).
MAX_WAITS = 10
WAIT_FRAMES = 20

# Calling Bell's tip (J:ui/buttons/ProceedButton.java:145-159, 255-269): Proceed on a reward screen
# holding three relic items, the first time in an act, shows an FtueTip instead of proceeding. The
# engine's `confirm` there is one composite input (Proceed, the tip's "Got it", Proceed again;
# `calling_bell_tip` in crates/sts-engine/src/ui/proceed_button.rs). CommunicationMod has no
# command for the tip (`screen_name` FTUE, only key/click/wait/state), so a run's bridge clicks the
# button: GotItButton sits at the tip's centre (the screen's) plus (120, -160) scaled, which is
# (1080, 700) in the 1920x1080 coordinates of CommunicationMod's `click` (y from the top). That
# holds for a 16:9 window, where `Settings.scale` is both WIDTH/1920 and HEIGHT/1080: the pinned
# profile's 1280x720 (`gamedir`, data/profile/profile.json's display config). Another aspect ratio
# letterboxes the screen and moves the button.
TIP_GOT_IT = "click Left 1080 700"
TIP_CLICKS = 3

# Secret Portal's gate (J:dungeons/AbstractDungeon.java:2062-2064): TheBeyond's shrine roll offers
# it only once `CardCrawlGame.playtime` reaches 800 s; the engine takes the gate as true (DEVIATIONS
# R-PORTAL; the oracle pins playtime). The real game's playtime is the frame time since Exordium was
# built (the act title screens pause it), so before a run's map choice of a `?` room in Act 3 the
# bridge waits on the map until it is past the gate: by the game's own clock (the bridge mod's
# `playtime`) with PORTAL_MARGIN["game"], else by the wall clock since the run's first state, which
# runs ahead of the game's, with PORTAL_MARGIN["wall"].
PORTAL_PLAYTIME = 800.0
PORTAL_MARGIN = {"game": 1.0, "wall": 30.0}
PORTAL_WAIT_FRAMES = 300  # the longest single `wait` (5 s at 60 fps)
PORTAL_LOG_EVERY = 30.0  # seconds between the hold's log lines after its first (launch echoes them)

# The screens a player opens to look at something, from which the game returns to where it stood (CommunicationMod's
# ``screen_name``, `AbstractDungeon.CurrentScreen`): the advisor's pause loop waits on them (`_play`'s `advise`).
# The reward items the env claims by itself (the gold, a potion a free slot can hold): under the human's hand they are
# the human's to click (`_play`'s ``hold_claims``; CommunicationMod's ``reward_type``).
REWARD_CLAIMS = ("GOLD", "STOLEN_GOLD", "POTION")
# How long a message without a run in it is waited on before the run counts as left (`_play`'s ``between_acts``).
ACT_GRACE = 30.0
PEEK_SCREENS = frozenset({"MASTER_DECK_VIEW", "SETTINGS", "INPUT_SETTINGS", "GAME_DECK_VIEW", "DISCARD_VIEW",
                          "EXHAUST_VIEW", "MAP", "CARD_REWARD", "FTUE"})
# Of those, the screens that only show something: no move can be made on them (`looking`).
VIEW_SCREENS = frozenset({"MASTER_DECK_VIEW", "SETTINGS", "INPUT_SETTINGS", "GAME_DECK_VIEW", "DISCARD_VIEW", "EXHAUST_VIEW"})


def looking(msg: dict | None) -> bool:
    """Whether the game's message shows a screen the player opened, out of a fight, only to look at something: the
    deck, the settings, or the map from a room that is not done. No move can be made there, and the screen hides the
    room's own, so the message says nothing of what the human did in the room: no move is read from it.

    CommunicationMod reports such a screen as ``screen_type`` NONE with no choices, which is also what the comparator
    takes for a done room; a move whose effect its state does not show then explained the message. The user's run of
    2026-12-05, floor 15: Smith cancelled at a campfire, then the deck opened; the agent read Recall (CommunicationMod
    1.2.1 reports no keys), stood at a done campfire while the game still offered the three options, and lost track.
    Rest at full HP and a boss relic's skip read the same way.

    The map is such a screen when the room is not done: its nodes cannot be clicked, yet CommunicationMod lists them
    as choices, so it read as the room's option and its Proceed (Recall and Proceed; an event's last option). At every
    map the player can travel on the game's room phase is COMPLETE (an event's ``openMap`` sets it, an act's first
    room is done), as all recorded runs show. In a fight the state under the screen is reported in full, and the
    moves there are read as ever."""
    gs = (msg or {}).get("game_state") or {}
    phase, name = gs.get("room_phase"), gs.get("screen_name")
    if phase == "COMBAT":
        return False
    return name in VIEW_SCREENS or (name == "MAP" and phase in ("INCOMPLETE", "EVENT"))

# The bridge mod's first version with the HUD's overlay (java/bridge-mod HudOverlay); an older one
# just drops the packets.
HUD_MOD_VERSION = 5
# The first version with the win-probability panel (`sts_bridge.wtrack`); an older one drops its datagrams.
W_MOD_VERSION = 10
# The bridge mod's version that reports the cards whose soul has not landed (``selfsts.souls``: `PileResets`).
SOULS_MOD_VERSION = 11
# The bridge mod's version whose ``selfsts.souls`` lists the cards an ExhaustCardEffect still holds (`PileResets`' exhaust
# pile: Exhume under Corruption).
EXHAUST_MOD_VERSION = 12
# The bridge mod's version that reports the other characters' state CommunicationMod leaves out (``selfsts.stance``,
# ``max_orbs``, ``mantra_gained``, ``channeled``, ``last_card_type``: `compare.mod_fields`); an older one leaves the
# stance seen only through energy, intents and damage.
CHARS_MOD_VERSION = 18


def start_command(character: str, ascension: int, seed: str) -> str:
    """CommunicationMod's ``start`` of the job's run: ``start CLASS A SEED``, the class as the env names it (``ironclad``,
    ``silent``, ``defect``, ``watcher``: CommunicationMod matches ``PlayerClass`` names without case and takes ``silent``
    for ``THE_SILENT``, its CommandExecutor.java:330-338, confirmed on the Mac 2026-11-24)."""
    return f"start {character} {ascension} {seed}"


def soul_bound(gs: dict) -> set[str]:
    """The cards of the bridge mod's ``selfsts.souls`` (a soul not yet landed, an add or exhaust effect not yet over)
    whose pending reset can matter. The reset sets the card's turn cost back to its cost
    (J:cards/AbstractCard.java:2522-2532 ``resetAttributes``; its damage, block and magic number are recomputed by
    the next ``applyPowers`` either way), which differs from the engine's (souls landed at once, R-SOUL) only when
    something changed the turn cost meanwhile. A card that cannot be played (cost -2: a Dazed, a Wound, a Burn, a
    Void, a curse) has no turn cost to change (``setCostForTurn`` and ``modifyCostForCombat`` act on a cost of 0 or
    more, :2484-2519; Confusion and the cards that set costs likewise), so its reset is nothing on either side and
    nothing the bridge plays before it lands can make it something: it is left out, and neither the comparison nor a
    pile's hold waits for it (the user's report, 2026-11-19: every Reckless Charge, Wild Strike and play under the
    Chosen's Hex stood still ~1.6 s for its Dazed or Wound). The game's piles say the cost (CommunicationMod's
    ``cost`` is ``costForTurn``); a listed card found in no pile counts."""
    souls = set((gs.get("selfsts") or {}).get("souls") or [])
    if not souls:
        return souls
    cs = gs.get("combat_state") or {}
    unplayable = {c.get("uuid") for k in ("hand", "draw_pile", "discard_pile", "exhaust_pile") for c in cs.get(k) or []
                  if c.get("cost") == -2}
    return souls - unplayable


class Link:
    """CommunicationMod's stdin/stdout, every message logged to ``messages.ndjson``. A thread reads stdin into a queue:
    `recv` takes the oldest message as before, and `drain` the newest of those already there (the advisor's pause
    loop: CommunicationMod also reports a state the human's click settles into, beside the answers to commands)."""

    def __init__(self, out: Path):
        self.messages = open(out / "messages.ndjson", "a", buffering=1)
        self.log_file = open(out / "agent.log", "a", buffering=1)
        self.t0 = time.monotonic()
        self.t_recv: float | None = None  # the wall clock when the last message arrived (`SoulRace`)
        self.quiet = False  # messages are not logged (`next_run`'s polls of the main menu, hours of them)
        self.inbox: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, name="link", daemon=True).start()

    def retarget(self, out: Path) -> None:
        """The next run's folder (`next_run`): its messages and its log go there, their clock from now."""
        for f in (self.messages, self.log_file):
            try:
                f.close()
            except OSError:
                pass
        self.messages = open(out / "messages.ndjson", "a", buffering=1)
        self.log_file = open(out / "agent.log", "a", buffering=1)
        self.t0 = time.monotonic()

    def _read(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:  # noqa: BLE001 - a read that fails ends the run as a closed stdin does, never a hang
                line = ""
            self.inbox.put((time.monotonic(), line))
            if not line:
                return

    def log(self, msg: str) -> None:
        self.log_file.write(f"[{time.monotonic() - self.t0:8.2f}] {msg}\n")

    def send(self, command: str) -> None:
        if not self.quiet:
            self.messages.write(json.dumps({"t": round(time.monotonic() - self.t0, 3), "to_game": command}) + "\n")
        sys.stdout.write(command + "\n")
        sys.stdout.flush()

    def _take(self, item: tuple[float, str]) -> dict | None:
        t, line = item
        if not line:
            self.inbox.put(item)  # the game closed stdin: every later `recv` says so too
            return None
        self.t_recv = t
        if not self.quiet:
            self.messages.write(json.dumps({"t": round(t - self.t0, 3), "from_game": json.loads(line)}) + "\n")
        return json.loads(line)

    def recv(self) -> dict | None:
        return self._take(self.inbox.get())

    def wait(self, seconds: float):
        """`recv` with a limit: the message, None (the game closed stdin), or False when none came in ``seconds``."""
        try:
            return self._take(self.inbox.get(timeout=max(0.0, seconds)))
        except queue.Empty:
            return False

    def drain(self, msg: dict | None = None) -> dict | None:
        """The newest message already received, or ``msg`` when none waits (each one read is logged)."""
        while True:
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return msg
            got = self._take(item)
            if got is None:
                return msg
            msg = got


def run_log(job: dict, link: Link) -> dict:
    """G1: start the seeded run from the main menu, log the states until the first decision in the
    run (Neow), and stop."""
    started = False
    while True:
        msg = link.recv()
        if msg is None:
            return {"ok": False, "why": "the game closed stdin"}
        if "error" in msg:
            link.log(f"error from the game: {msg['error']}")
            return {"ok": False, "why": f"game error: {msg['error']}"}
        cmds = msg.get("available_commands", [])
        gs = msg.get("game_state") or {}
        link.log(f"state: in_game={msg.get('in_game')} ready={msg.get('ready_for_command')} commands={cmds} "
                 f"screen={gs.get('screen_type')} floor={gs.get('floor')}")
        if not msg.get("in_game"):
            if started:
                link.send("wait 30")
                continue
            if "start" not in cmds:
                link.send("state")
                continue
            link.send(start_command(job.get("character", "ironclad"), job["ascension"], job["seed"]))
            started = True
            continue
        got = gs.get("seed")
        return {
            "ok": got == job["seed_long"] and gs.get("ascension_level") == job["ascension"],
            "seed": got,
            "ascension": gs.get("ascension_level"),
            "screen": gs.get("screen_type"),
            "floor": gs.get("floor"),
            "hp": [gs.get("current_hp"), gs.get("max_hp")],
            "gold": gs.get("gold"),
        }


# `start_run` under ``job["started"]``: how long the run the command asked for may take to be there before the command
# is sent again (the game's fade from the main menu and its first dungeon take about a second and a half).
START_GRACE = 20.0


def job_character(job: dict) -> str:
    """The class the job's run is started as, which is its shadow's (`run_shadow`): under the policy ``net`` the
    network's own (its ``agent.json``'s env config), else the job's (the Ironclad by default). Loads no weights."""
    from .shadow import character_of

    if job.get("policy") == "net":
        from .net import model_files

        return character_of(json.loads(model_files(job["model"])[0].read_text())["env_config"])
    return job.get("character", character_of(job.get("env_config")))


def start_run(job: dict, link: Link, character: str = "ironclad") -> dict | None:
    """From the main menu, starts the job's seeded run as ``character`` (the shadow's class: `start_command`); returns
    the first in-run state.

    Under ``job["started"]`` (`next_run`) the command has gone out already, at the click on the main menu's panel and
    before this run's networks were loaded: what the menu still says meanwhile is passed over and nothing is sent (a
    second ``start`` that reached the game once its dungeon was being made would seed its random streams again). The
    command is sent as ever only where the game answered it with an error, or no run is there after `START_GRACE`
    seconds."""
    sent = bool(job.get("started"))
    until = time.monotonic() + START_GRACE
    while True:
        if sent:
            msg = link.wait(until - time.monotonic())
            if msg is False:
                link.log(f"no run {START_GRACE:.0f} s after the start command sent at the click: asked again")
                sent = False
                link.send("state")
                continue
        else:
            msg = link.recv()
        if msg is None:
            return None
        if msg.get("in_game"):
            return msg
        if sent:
            if "error" not in msg:
                continue
            link.log(f"the start command sent at the click was refused ({msg['error']}): sent again")
            sent = False
        if "start" in msg.get("available_commands", []):
            link.send(start_command(character, job["ascension"], job["seed"]))
        else:
            link.send("state")


def at_tip(msg: dict | None) -> bool:
    """The game shows a first-time tip (an FtueTip: CommunicationMod's `screen_name` FTUE)."""
    return ((msg or {}).get("game_state") or {}).get("screen_name") == "FTUE"


def dismiss_tip(link: Link, msg: dict, proceed_again: bool) -> dict | None:
    """The rest of the engine's composite input at Calling Bell's tip (`TIP_GOT_IT`): "Got it"
    (clicked again while the tip stays up, at most TIP_CLICKS times), then, when the input was the
    Proceed the tip interrupted, Proceed again. Returns the game's next message (None: the game
    closed stdin)."""
    for _ in range(TIP_CLICKS):
        link.send(TIP_GOT_IT)
        msg = link.recv()
        if msg is None or not at_tip(msg):
            break
    if msg is None or at_tip(msg) or not proceed_again or "proceed" not in msg.get("available_commands", []):
        return msg
    link.send("proceed")
    return link.recv()


def enters_beyond_event(kind: str, eng: dict, inp: str, msg: dict) -> bool:
    """Whether engine input ``inp`` is a map choice of a `?` room in TheBeyond (Act 3), where the
    shrine roll reads Secret Portal's playtime gate. The game's ``next_nodes`` list the choices in
    the order of its ``choose`` (and the engine's ``opt``); an unknown target counts as a `?`."""
    if kind != "MAP" or eng["ui"]["screen"] != "MAP" or eng["run"]["act"] != 3 or not inp.startswith("opt "):
        return False
    ss = (msg.get("game_state") or {}).get("screen_state") or {}
    if ss.get("boss_available"):
        return False
    nodes = ss.get("next_nodes") or []
    i = int(inp.split()[1])
    return i >= len(nodes) or nodes[i].get("symbol") == "?"


def portal_open(msg: dict) -> bool:
    """Whether the game runs with Secret Portal's playtime gate open: the bridge mod's
    ``portal_open`` (version 8 under ``-Dselfsts.portal=open``, `launch`'s default; the simulator's
    R-PORTAL), so no hold is needed (`hold_for_portal`)."""
    return bool(((msg.get("game_state") or {}).get("selfsts") or {}).get("portal_open"))


def playtime(msg: dict, t_run: float) -> tuple[float, str]:
    """The game's playtime: the bridge mod's ``playtime`` (``"game"``), else the wall clock since
    the run's first state (``"wall"``)."""
    pt = (msg.get("game_state") or {}).get("playtime")
    if isinstance(pt, (int, float)):
        return float(pt), "game"
    return time.monotonic() - t_run, "wall"


def left_floor(msg: dict, floor) -> bool:
    """Whether the game has left the map's ``floor`` during `hold_for_portal`: out of the run, or on
    another floor (a room clicked in the game window). Another screen on the same floor (the deck
    view, the settings) is not: the hold waits for the map."""
    return not msg.get("in_game", True) or (msg.get("game_state") or {}).get("floor") != floor


def hold_for_portal(link: Link, msg: dict, t_run: float, fps: int) -> tuple[dict | None, float]:
    """Waits on the map (``wait``) until the game's playtime is past Secret Portal's gate (module
    constants) and the game shows the map, or until the game refuses ``wait`` (``error``) or leaves
    the map's floor (`left_floor`): the caller reports those. Returns the game's last message (None:
    the game closed stdin) and the seconds waited. Logs the hold when it starts and every
    PORTAL_LOG_EVERY seconds (launch prints the agent's log: the game sits on the map meanwhile)."""
    t0 = time.monotonic()
    floor = (msg.get("game_state") or {}).get("floor")
    said = None
    while True:
        if "error" in msg or left_floor(msg, floor):
            return msg, time.monotonic() - t0
        screen = msg["game_state"].get("screen_type")
        pt, clock = playtime(msg, t_run)
        left = PORTAL_PLAYTIME + PORTAL_MARGIN[clock] - pt
        if left <= 0 and screen == "MAP":
            return msg, time.monotonic() - t0
        now = time.monotonic()
        if said is None:
            link.log(f"Secret Portal's gate: holding on the map until the game's playtime passes "
                     f"{PORTAL_PLAYTIME + PORTAL_MARGIN[clock]:.0f} s (now {pt:.0f} s, {clock} clock): about "
                     f"{left:.0f} s. A room clicked in the game window ends the run")
            said = now
        elif now - said >= PORTAL_LOG_EVERY:
            link.log(f"Secret Portal's gate: playtime {pt:.0f} s ({clock} clock), {max(left, 0):.0f} s to go"
                     + ("" if screen == "MAP" else f"; the game shows {screen}, waiting for the map"))
            said = now
        # Past the gate off the map: CommunicationMod's `wait` answers early on a state change.
        frames = math.ceil(left * fps) if left > 0 else PORTAL_WAIT_FRAMES
        link.send(f"wait {max(2, min(PORTAL_WAIT_FRAMES, frames))}")
        nxt = link.recv()
        if nxt is None:
            return None, time.monotonic() - t0
        msg = nxt


def _floor_wins(wtrack) -> dict | None:
    """The win probability at each floor's end so far (`summary.floor_wins` of the run's series), for the log panel;
    None without the series or on any failure (display only)."""
    try:
        from .summary import floor_wins

        return None if wtrack is None else floor_wins(list(wtrack.points))
    except Exception:  # noqa: BLE001
        return None


class Back:
    """`_play`'s ``advise`` when the human went back: the game, in message ``msg``, stands again where the shadow stood
    before the human's last move, a room's Proceed, or before the move that came with it (the map that step opened was
    closed again). ``room`` is `_play`'s memory of that moment (its ``room_before``)."""

    def __init__(self, msg: dict, room: dict):
        self.msg = msg
        self.room = room


class Onward:
    """`_play`'s ``hold_step`` and ``before_auto`` when the human made the env's own step and clicked on before the game
    stood still: ``moves`` are those clicks as ``advise`` gives a human's moves, ``autos`` what `_play` keeps as its
    ``auto_made`` (how many of the env's own steps behind the last of them the game's state holds too, and the
    game's message), or None."""

    def __init__(self, moves: list, autos: tuple | None):
        self.moves = moves
        self.autos = autos


def run_shadow(job: dict, link: Link) -> dict:
    """G2/G4: the shadow engine at the job's seed. Each env decision's action (``job["policy"]``:
    ``random``, uniform over the env's legal actions from ``policy_seed``) goes to the env; each
    engine input it produces is sent to the game and replayed on the engine replica, and the two
    states are compared after every input. ``job["stop"]`` (default ``act_end``) is where the
    shadow stops: ``act_end`` plays Act 1 from Neow, ``none`` the whole run (`shadow` module docs).
    Stops at the run's end (DEATH; ACT_END, or a run's VICTORY), when the env truncates the
    episode, or at the first difference (``divergence.json`` holds the repro).

    A run (``none``) also handles what only later acts show: Calling Bell's tip after the boss
    chest's Proceed (`dismiss_tip`) and Secret Portal's playtime gate in TheBeyond
    (`hold_for_portal`).

    **The class** (the multi-character port's bridge): a network plays its export's class (``agent.json``'s
    ``env_config.sts.character``, absent the Ironclad; a job's ``character`` that names another is refused, class
    ``class``), the other policies the job's ``character`` (``launch --character``; absent the Ironclad). The game is
    started as that class (`start_command`), and every comparison checks the game's ``class`` against it, the orbs, the
    bridge mod's stance and counters (version 18, `CHARS_MOD_VERSION`) and every card's ``misc`` (`compare`'s module
    docs). A W or V export of another class than the shadow's is dropped from the display with a log line
    (`wtrack.from_job`). An Ironclad job is the job of before: the same commands, its comparisons stricter by ``misc``
    and, with the mod's version 18, ``last_card_type`` (its other new checks hold for an Ironclad whatever happens).

    **Discovery's generations** (DEVIATIONS §5, DESIGN V20): the real game's DiscoveryAction draws a
    set of three cards from ``cardRandomRng`` at every frame of its 0.25 s and shows the first (16
    sets at 60 fps), the engine the three of its tick, so after the pick or skip of such a screen
    the game's stream stands further on. When the stream is the only difference the engine takes the
    game's (`resync_streams`: nothing drew it again inside the input). When other fields differ too
    (the stream was drawn again before the next decision: the Discovery card under Dead Branch,
    whose card comes from the drifted stream), the input is replayed with the stream moved on first
    (`discovery_replay`): the game's extra sets are draws thrown away, so the engine at the right
    offset draws what the game drew after them. Accepted only when the replayed state equals the
    game's message in full, every stream included; else the divergence stands as it was found. The
    prediction (``predicted``) makes the engine's own three sets, so a run may leave it after such
    an input, as after any resync.

    ``job["hud_port"]`` (``launch --hud``; left out by default since 2026-10-08): the HUD (`sts_bridge.hud`):
    before each action the free-kill set (the detector run on a copy of the shadow's env, whose own
    config never runs it) and the win estimates' snapshots go
    to the HUD's thread, which feeds the bridge mod's overlay over UDP. It changes no play
    (tests/test_hud.py).

    ``job["w_model"]`` (``launch --w-model``, by default the default display's W export, `launch.DEFAULT_W_MODEL`): the
    win-probability display (`sts_bridge.wtrack`): at every map selection screen a second numpy network's W(y) on
    the shadow's observation, recorded in ``w.ndjson`` and sent to the bridge mod's overlay at ``job["w_port"]``
    (version 10 draws it); with ``job["v_model"]`` (``launch --v-model``, by default the default display's
    win-probability V) also at the start of each of the player's turns in a fight, from that third network, and
    the run's own end as the last point. Display only: it changes no play (tests/test_wtrack.py).

    ``job["take_free_kills"]`` (``launch``'s default; ``--no-take-free-kills`` off; the network's
    policy only): the bridge plays a free kill where the network's action would draw the
    training's free-kill penalty (`sts_bridge.take`), in the prediction too. Each take is logged,
    marked in its step (``free_kill_taken``) and listed in the result (``free_kills_taken``).

    ``job["final_act"]`` (default off; ``launch``'s default on, ``--act3-only`` off): a heart run,
    the shadow under the final act (`shadow` module docs) against a game whose profile turned it on
    (`gamedir`'s ``_WIN`` overlay). It needs a network with encoding draft 10
    (`net.heart_run_refusal`) and the bridge mod's version 4 (the Surrounded facing patch and the
    final act's fields). The keys, Recall, the key rewards, SpireHeart's door and TheEnding need no
    command of their own: the translator's ``choose``/``proceed`` cover them, the door's animation
    sends no state (the next message is TheEnding's map), and the Heart's death ends the run at the
    TrueVictoryRoom, whose cutscene sends none either (the next message is the VictoryScreen).
    The result then says ``heart_killed``.

    ``job["search"]`` (``launch --search``, which writes the network's own trained setting by
    default; with ``--policy net``): the play-time search (`sts_bridge.search`: the trainer's
    lookahead on copies of the shadow's env, with the numpy network): ``combat``, ``all`` or a kind
    list; absent or ``off``, the network alone (the bridge as before); ``search_k``,
    ``search_beta``, ``search_macro_beta``, ``search_max_plies``, ``search_macro_max_plies``,
    ``search_combat_k`` and ``search_horizon_turns`` override the export's settings (`search.configure`; a job's
    ``search_macro_complete``, ``search_macro_act_expanded`` and ``search_macro_top_fixed`` from before 2026-11-06 are
    ignored: every legal option is searched), ``search_procs``
    worker processes run a root's lines, ``search_seed`` seeds the determinizations. The free-kill
    taker applies after the search's choice (the user's rule: where the action played would pass up a
    free kill, the kill). A search failure plays the network's action for that decision (logged and
    counted); a search that cannot start leaves the run to the network (logged). The result's
    ``search`` holds the settings and the cost per decision kind; the step of a searched decision's
    first input says ``search`` (its seconds, and whether it changed the network's choice). With the
    search on, the prediction (below) is skipped unless ``job["predict"]``: it would search the whole
    run before the game starts.

    **The Courier** (DEVIATIONS R-COURIER): a colored card bought under The Courier is restocked
    by the real game's unseeded ``MathUtils.random``; when the shop's cards then differ,
    `courier_resync` finds the game's value of the draw, the replica takes it and the env is
    rebuilt from its actions with it (``resyncs``' class ``courier``), and the run goes on. The
    prediction (``predicted``, the simulator's run before the game starts) knows only the engine's
    own draws, so a run with a Courier resync may end elsewhere.

    **A fight end's tail cut** (DEVIATIONS §1 class 2): when the real game's death timer expires
    while the queue behind a kill is still busy, ``endBattle`` drops the rest of it (Reaper's heal
    behind two Thorns hits and Charon's Ashes: bridge_1794871073), where the engine drains the
    queue first. When the states differ after an input that ended a fight, `tail_cut_resync`
    replays the input with the queue cut at each point until the replica equals the game's
    message in full; the replica takes that cut and the env is rebuilt from its actions with it
    (``resyncs``' class ``tail_cut``), and the run goes on. The prediction knows only the engine's
    uncut fight ends, so a run with such a resync may end elsewhere too."""
    import numpy as np

    from .shadow import Shadow, character_of, simulate, with_character
    from .take import Taker

    out = Path(job["out"])
    policy = job.get("policy", "random")
    stop = job.get("stop", "act_end")
    full = stop == "none"
    final_act = bool(job.get("final_act", False))
    take = policy == "net" and bool(job.get("take_free_kills", False))
    env_base = job.get("env_config")  # a replay job may carry the env config its actions were recorded under
    if policy == "net" and final_act:
        from .net import heart_run_refusal

        why = heart_run_refusal(job["model"])
        if why:
            return {"ok": False, "why": why, "class": "draft"}
    if policy == "net":
        # G4: the trained network, greedy (``Net.greedy``'s tie rule: notes/design.md), in
        # numpy, under the env config its run trained with (``agent.json``).
        from .net import Net, model_files

        net = Net.load(job["model"])
        meta = json.loads(model_files(job["model"])[0].read_text())
        env_base = meta["env_config"]
        trained = tuple(meta["schema"]["version"])
        exported = character_of(env_base)
        if job.get("character", exported) != exported:
            return {"ok": False, "class": "class",
                    "why": f"the job's class {job['character']} is not the network's ({exported}: its agent.json's "
                           "env_config.sts.character)"}

        def choose(sh) -> int:
            return int(net.greedy(sh.observation(), sh.mask()))

        logits = net.logits
    else:
        rng = np.random.default_rng(job.get("policy_seed", 0))
        # ``replay``: the job's actions first (a repro), then the biased random policy.
        script = list(job.get("actions") or []) if policy == "replay" else []

        def choose(sh) -> int:
            if len(sh.actions) < len(script):
                return script[len(sh.actions)]
            return choose_random("biased" if policy == "replay" else policy, sh.mask(), rng)

        # The job's class (``launch --character``; absent: the base's, the Ironclad's by default).
        env_base = with_character(env_base, job.get("character", character_of(env_base)))

    search_kw = None
    if policy == "net" and job.get("search") == "full":
        # The full-strength search by the trainer's own code (`search_torch`'s module docs; torch: this interpreter is
        # ``launch --search-python``'s): the same player surface; no prediction of its own (it would play the run twice).
        search_kw = ("full",)
    elif policy == "net" and job.get("search", "off") != "off":
        from .search import configure

        try:
            search_kw = configure(meta, job.get("search"), job.get("search_k"), job.get("search_beta"),
                                  job.get("search_macro_beta"), job.get("search_max_plies"), job.get("search_macro_max_plies"),
                                  job.get("search_combat_k"), job.get("search_horizon_turns"))
        except Exception as e:  # noqa: BLE001 - a search that cannot start leaves the run to the network
            link.log(f"search off: {type(e).__name__}: {e}")
        if search_kw is not None and search_kw != ("full",) and search_kw[1] is None:
            search_kw = None  # "default" for a network that never searched: off
    # The run's player first: a search that cannot start leaves the run to the network, and then the
    # prediction is on by default as without the search.
    player = _search_player(job, net, search_kw, final_act, stop, env_base, link) if search_kw is not None else None
    predict = job.get("predict")
    predict = player is None if predict is None else bool(predict)
    predicted = None
    if policy == "net" and predict:
        # The simulator's prediction for this seed (greedy and the search are deterministic): with a
        # faithful shadow the real run must end the same way (the free kills taken alike, by a taker
        # of its own; the search with the run's seeds, by a player of its own).
        ahead_choose = choose
        if player is not None:
            ahead_choose = _search_player(job, net, search_kw, final_act, stop, env_base, link, prediction=True) or choose
        try:  # a failing prediction ends the run (as before the search): its workers and the run's stop first
            ahead = Taker(ahead_choose, logits) if take else ahead_choose
            predicted = simulate(job["seed_long"], job["ascension"], ahead, env_base=env_base, stop=stop,
                                 final_act=final_act, free_kill=False)
            if take:
                # The decisions of its takes (the run's must be the same), and any that did not end a fight.
                predicted["free_kills_taken"] = [t["decision"] for t in ahead.taken]
                predicted["free_kills_unended"] = sum(t["ended"] is False for t in ahead.taken)
            if ahead_choose is not choose:
                predicted["search"] = {k: ahead_choose.summary()[k] for k in ("searched", "changed", "seconds", "failures")}
        except BaseException:
            if player is not None:
                player.close()
            raise
        finally:
            if ahead_choose is not choose:
                ahead_choose.close()
        link.log(f"predicted: {predicted}")
    elif policy == "net":
        link.log("no prediction: " + ("the search would play the whole run before the game starts (launch --predict computes it)"
                                      if player is not None else "off unless asked for (launch --predict)"))
    if player is not None:
        choose = player
    taker = Taker(choose, logits, log=link.log) if take else None
    hud_on = bool(job.get("hud_port"))
    # The shadow's env never runs the free-kill detector, whatever the checkpoint's config says: the
    # HUD and the taker run it on copies (`take.detect`), so the env the network plays is the same
    # with the HUD on and off by construction (the review, 2026-10-07; the HUD off, the default, means no extra work).
    # A run the human may play with the env's own steps theirs to click (``job["manual_steps"]``): Match and Keep's picks
    # are env decisions there (`Shadow`'s ``match_picks``), so any card the human flips is followed; under the rule each
    # pick was the env's own and only the rule's card could be. Autoplay still plays the rule (`Shadow.rule_pick`).
    sh = Shadow(job["seed_long"], job["ascension"], env_base=env_base, stop=stop, final_act=final_act,
                free_kill=False, match_picks=bool(job.get("advisor") and job.get("manual_steps")),
                claims=bool(job.get("advisor") and job.get("manual_claims")))
    if policy == "net":
        # Schema minors only append (notes/design.md "Interface freeze"): an older checkpoint
        # reads a newer env's tables at its own offsets. Values can still move: 1.20 changes
        # `paths.green_key` under Wing Boots (a node is reachable when its flights fit the charges
        # left), which a 1.19 draft-11 network (ts_map's) never saw.
        from sts_env import VecEnv

        live = tuple(VecEnv(num_envs=1, num_threads=1, seed=0, config=sh.cfg).schema().version)
        if live[0] != trained[0] or live[1] < trained[1]:
            return {"ok": False, "why": f"the env's schema {live} cannot feed a checkpoint of schema {trained}"}
        if (meta.get("encoding") or {}).get("paths") and live > trained:
            link.log(f"the network's schema {trained} is older than the env's {live}: it reads the map paths at its own "
                     "columns (since 1.20 green_key counts Wing Boots' charges, which it never saw)")
    steps = open(out / "steps.ndjson", "a", buffering=1)
    hud = None
    if hud_on:
        from .hud import from_job

        try:
            hud = from_job(job, sh, link)
        except Exception:  # the HUD is for watching: never stop the run over it
            link.log("HUD off: " + traceback.format_exc())
    wtrack = None
    if job.get("w_model"):
        from .wtrack import from_job as w_from_job

        try:
            wtrack = w_from_job(job, sh, link)
        except Exception:  # the display is for watching: never stop the run over it
            link.log("W display off: " + traceback.format_exc())
    adv = None
    if job.get("advisor"):
        from .advisor import from_job as adv_from_job

        try:
            adv = adv_from_job(job, net if policy == "net" else None, link)
        except Exception:  # the advisor is the watcher's: never stop the run over it
            link.log("advisor off: " + traceback.format_exc())
    result = {"ok": False, "why": "the agent stopped"}
    try:
        result = _play(job, link, sh, taker or choose, taker, hud, out, steps, full, final_act, predicted, player, wtrack,
                       adv)
    finally:
        if adv is not None:
            try:
                result["advisor"] = adv.summary()
                adv.close()
            except Exception:  # noqa: BLE001 - the record must never cost the result
                link.log("advisor summary failed: " + traceback.format_exc())
        if wtrack is not None:
            wtrack.finish(result)
        if player is not None:
            try:
                result["search"] = player.summary()
                player.close()
            except Exception:  # noqa: BLE001 - the record must never cost the result
                link.log("search summary failed: " + traceback.format_exc())
        if hud is not None:
            hud.finish(result)
    return result


def _search_player(job: dict, net, search_kw: tuple, final_act: bool, stop: str, env_base, link, prediction: bool = False):
    """The play-time search's `search.Player` for the job (`run_shadow`'s docs), on the shadow's env
    config; None (logged) when it cannot start, so the run plays the network alone."""
    from .search import Player
    from .shadow import env_config

    cfg = env_config(job["ascension"], env_base, stop, final_act, False)
    if search_kw == ("full",):  # the trainer's own search (torch): `search_torch`
        try:
            from .search_torch import from_job

            player = from_job(job, cfg, log=link.log)
        except Exception as e:  # noqa: BLE001
            link.log(f"search off: {type(e).__name__}: {e}")
            return None
        if not prediction:
            link.log(f"search: full (the trainer's Lookahead on {player.device}, float32 eager passes; recipe "
                     f"{job.get('search_recipe')}, kinds {player.kinds_spec}, seed {player.seed})")
        return player
    kw, kinds, src = search_kw
    procs = int(job.get("search_procs", 0) or 0)
    try:
        player = Player(net, kw, cfg, kinds, seed=int(job.get("search_seed", 0) or 0), procs=procs, model=job["model"],
                        game_seed=job["seed_long"], log=link.log, source=src,
                        log_path=Path(job["out"]) / "search_workers.log" if job.get("out") else None)
    except Exception as e:  # noqa: BLE001
        link.log(f"search off: {type(e).__name__}: {e}")
        return None
    if not prediction:
        turns = int(kw.get("horizon_turns") or 1)  # the combat lines' turns (the turn horizon's N)
        link.log(f"search: {kinds} (settings from the {src}: beta {kw.get('beta')}, macro beta "
                 f"{kw.get('macro_beta') if kw.get('macro_beta') is not None else kw.get('beta')}, K {kw.get('macro_k')}, "
                 f"combat K {int(kw.get('combat_k') or 1)}, chains {kw.get('chains') or 'step'} (c_w "
                 f"{float(1.0 if kw.get('c_w') is None else kw['c_w'])}, macro HP scale {float(kw.get('macro_hp_scale') or 0.0)}"
                 + (f", combat exit {kw['combat_exit']} C {player.la.exit_const} resetting {','.join(player.la.exit.items)}"
                    if player.la.exit is not None else "") + "), "
                 f"{kw.get('horizon')} horizon {kw.get('max_plies')} plies"
                 f"{f' over {turns} turns' if turns > 1 else ''}, "
                 f"out-of-combat {kw.get('macro_max_plies')} plies, "
                 f"take free kills {bool(kw.get('take_free_kills'))}, close on win {bool(kw.get('close_on_win'))}), "
                 f"{procs} worker process{'es' if procs != 1 else ''}, seed {int(job.get('search_seed', 0) or 0)}")
    return player


def _play(job, link, sh, choose, taker, hud, out, steps, full, final_act, predicted, player=None, wtrack=None,
          adv=None) -> dict:
    """`run_shadow`'s loop (its docs), with the HUD (``hud``, or None) and the W display (``wtrack``, or None)
    told of each decision and the free kills ``choose`` took (``taker``, the `take.Taker` it is, or None) and the
    search's decisions (``player``, the `search.Player` inside ``choose``, or None) recorded.

    **The advisor** (``adv``, `advisor.Advisor`, or None: the loop as before): at each decision the game's
    ``selfsts.autoplay`` (the bridge mod's hotkey, version 13) says who plays. False: the agent sends nothing, shows
    the network's recommendation and waits for the human's click (`advise`, below): the env action whose own engine
    input turns the replica into the state the game then reports. That action steps the shadow as the network's
    would, its first input taken as played (no command; the game's message is the one already received) and the
    env's auto-steps after it sent as ever, so every check and resync below runs on a human's input as on the
    agent's. A state no input explains is waited on (the human may be looking at the map or the deck); one that a
    move outside the env's rules explains, or that stays unexplained, is said on the panel (the agent has lost
    track: it follows no further, and reports when the run ends in the game)."""
    from .advisor import (ADVISOR_MOD_VERSION, CARD_FRAMES, DECK_MOD_VERSION, HAND_WAITS, LOG_MOD_VERSION, LOST_POLLS,
                          POLL_FRAMES, THOUGHT, WIN_MOD_VERSION, WINIF_MOD_VERSION, Ahead, Selection, autoplay, card_due,
                          ended_turns, extra_diffs, forced_run, frame_of, hinted, hinted_pair, idle, moves, pct, played_run,
                          same_state, two_steps, search_asked, used_since, used_targets, used_turns, with_autos)
    from .recent import Recent
    from .compare import card_costs, compare
    # The pause loop's polls are a tenth of a second whatever the game's frame cap (`launch --match-refresh`: 120
    # frames a second on such a display): `LOST_POLLS` and the other counts of polls are then the same seconds.
    POLL_FRAMES = max(2, round(POLL_FRAMES * job.get("fps", 60) / 60))
    CARD_FRAMES = max(3, round(CARD_FRAMES * job.get("fps", 60) / 60))
    from .translate import Translator, Unsupported

    msg = start_run(job, link, sh.character)
    if msg is None:
        return {"ok": False, "why": "the game closed stdin before the run started"}
    t_run = time.monotonic()  # the run's first state: the wall clock's playtime (`playtime`)
    portal_wait = 0.0

    hazards: list[dict] = []
    tracker = HazardTracker()
    ethereal = EtherealOrder()
    soul = SoulRace()
    resets = (PileResets("discard"), PileResets("exhaust"))
    if "rng" not in (msg.get("game_state") or {}):
        return {"ok": False, "why": "the game reports no RNG streams: is SelfStsBridge.jar loaded? (java/bridge-mod)"}
    mod = (msg.get("game_state") or {}).get("selfsts") or {}  # java/bridge-mod's version 2 on
    if final_act and mod.get("version", 1) < 4:
        return {"ok": False, "class": "mod",
                "why": f"a heart run needs the bridge mod's version 4 (the Surrounded facing patch, the final act's fields); "
                       f"the game runs version {mod.get('version', 1)}: rebuild it with java/bridge-mod/build.sh"}
    if full and "playtime" not in msg["game_state"]:
        link.log("the bridge mod reports no playtime (an older build: rebuild it with java/bridge-mod/build.sh); "
                 "Secret Portal's gate is timed by the wall clock")
    if full and job.get("open_portal") and not mod.get("portal_open"):
        link.log(f"the bridge mod is version {mod.get('version', 1)}: Secret Portal's gate stays shut and the agent holds "
                 "on the Act-3 map for it (version 8 opens it: rebuild with java/bridge-mod/build.sh)")
    if hud is not None and mod.get("version", 1) < HUD_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: no overlay in the game window (the HUD needs "
                 f"version {HUD_MOD_VERSION}: rebuild it with java/bridge-mod/build.sh); the run plays on")
    if wtrack is not None and mod.get("version", 1) < W_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: no win-probability panel in the game window (it "
                 f"needs version {W_MOD_VERSION}: rebuild it with java/bridge-mod/build.sh); w.ndjson records the series, "
                 "the run plays on")
    if adv is not None and mod.get("version", 1) < ADVISOR_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: no advisor (the key that hands the run to you and "
                 f"the network's recommendation need version {ADVISOR_MOD_VERSION}: rebuild it with "
                 "java/bridge-mod/build.sh); the network plays the whole run")
        adv = None
    if adv is not None and mod.get("version", 1) < LOG_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: no log panel of the last rooms (it needs version "
                 f"{LOG_MOD_VERSION}: rebuild it with java/bridge-mod/build.sh); the run plays on")
    if adv is not None and mod.get("version", 1) < DECK_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: no deck panel (it needs version "
                 f"{DECK_MOD_VERSION}: rebuild it with java/bridge-mod/build.sh); the run plays on")
    if adv is not None and wtrack is not None and LOG_MOD_VERSION <= mod.get("version", 1) < WIN_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: the log panel without each floor's win probability "
                 f"(it needs version {WIN_MOD_VERSION}: rebuild it with java/bridge-mod/build.sh); the run plays on")
    if adv is not None and adv.win is not None and ADVISOR_MOD_VERSION <= mod.get("version", 1) < WINIF_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: while you play, the win rate if an option is taken "
                 f"shows in the advisor's panel alone, not on the marks (they need version {WINIF_MOD_VERSION}: rebuild it "
                 "with java/bridge-mod/build.sh); the run plays on")
    if sh.character != "ironclad" and mod.get("version", 1) < CHARS_MOD_VERSION:
        link.log(f"the bridge mod is version {mod.get('version', 1)}: the stance, the orb slots, Mantra gained, the orbs "
                 f"channelled and the last card's type are not compared (version {CHARS_MOD_VERSION} reports them: rebuild "
                 "it with java/bridge-mod/build.sh); the class, the orbs and the cards' misc are, and the run plays on")
    # The run's last rooms for the overlay's log panel (`sts_bridge.recent`): fed every command and state below.
    recent = Recent() if adv is not None else None
    if recent is not None:
        recent.state(msg)

    def report(why: str, **extra) -> dict:
        rep = {
            "ok": False,
            "why": why,
            "class": classify(msg, sh.replica_state(), hazards, extra.get("diffs"), ethereal.active),
            "hazards": hazards,
            "seed": job["seed"],
            "ascension": job["ascension"],
            **({"character": sh.character} if sh.character != "ironclad" else {}),
            "decisions": len(sh.actions),
            "inputs_applied": sh.replica.step,
            "engine_kind": sh.replica.kind,
            **({"free_kills_taken": taker.finish(sh)} if taker is not None else {}),
            **extra,
        }
        (out / "divergence.json").write_text(json.dumps({
            **rep,
            "actions": sh.actions,
            "unmasked": {str(k): list(v) for k, v in sh.unmasked.items()},
            "inputs": sh.inputs,
            "resyncs": sh.resyncs,
            "engine_state": sh.replica_state(),
            "engine_legal": sh.replica.legal,
            "game_message": msg,
            # The env's actions as an export line (sts-diff --inputs-file); a run with resyncs
            # replays without them.
            "export_line": export_line(),
        }, indent=1) + "\n")
        return rep

    def export_line():
        if sh.unmasked:
            return ("no export line: the run holds a human's moves the env's own actions do not spell "
                    "(`unmasked`: the action's index, whether it was taken unmasked, the input in place of its own)")
        try:
            from sts_env import export_episode

            return json.loads(export_episode(sh.cfg, sh.seed_u64, sh.actions))
        except Exception as e:
            return f"export failed: {e}"

    courier_failed: str | None = None  # why the last `courier_resync` could not resync
    tail_failed: str | None = None  # why the last `tail_cut_resync` found no cut
    soul_failed: str | None = None  # why the last `soul_race_repair` could not repair
    replay_failed: str | None = None  # why the last `discovery_replay` found no offset
    # How many inputs the replica had applied when the env took its last action: the input at that
    # index is the action's own (the env stood at its decision), the later ones are auto-applied.
    action_start: int | None = None

    def cost_owned(eng: dict) -> set[str]:
        """The game's card uuids whose cost another rule owns (`compare.card_costs`' ``skip``): the soul race's window
        cards (`SoulRace`: its repair adopts the game's cost or reports it) and the cards the bridge mod reports with a
        soul not yet landed whose reset can matter (`soul_bound`: the game resets them when it lands; an unplayable
        card's cost is compared like any other)."""
        owned = {c.get("uuid") for _, _, c, _ in soul.window(eng, msg, ethereal.active)} if soul.open else set()
        return owned | soul_bound(msg.get("game_state") or {})

    def costs(st: dict, kind: str) -> list[str]:
        """`compare.card_costs` of the engine state ``st`` at decision ``kind`` against the game's last message, none at
        the run's end (a TERMINAL: the play is over, and `compare` checks a death's screen alone, while the game's last
        message still lists the piles)."""
        return [] if kind == "TERMINAL" else card_costs(st, msg, cost_owned(st))

    def souls_pending(st: dict) -> bool:
        """Whether a hand or draw-pile card of the game's message is one the bridge mod reports with a soul not yet
        landed whose reset can matter (`soul_bound`; `cost_owned` leaves its cost out of the comparison: the comparison
        waits for it instead)."""
        gs = msg.get("game_state") or {}
        souls = soul_bound(gs)
        cs = gs.get("combat_state") or {}
        return bool(souls) and any(c.get("uuid") in souls for k in ("hand", "draw_pile") for c in cs.get(k) or [])

    def differs(ep, any_order: bool | None = None) -> list[str]:
        """The differences between engine episode ``ep``'s state and the game's last message
        (``any_order``: the exhaust pile's tolerance, `EtherealOrder`'s as it stands by default), the hand's and the draw
        pile's turn costs among them (`costs`), and at Match and Keep which cards are face down (`Translator.board_diffs`:
        the pause loop tells a human's flip from another card's by it)."""
        st = json.loads(ep.state_json())
        return compare(st, ep.kind, ep.outcome, msg, legal=ep.legal, seed=job["seed_long"],
                       exhaust_any_order=ethereal.active if any_order is None else any_order,
                       character=sh.character) + costs(st, ep.kind) + \
            tr.board_diffs(st, ep.kind, ep.legal, msg.get("game_state") or {})

    def settled_diffs(hazard: str | None = None, courier: tuple | None = None,
                      replay: tuple | None = None, tail: dict | None = None, hand: int = 0) -> tuple[list[str], int]:
        """Compares; while the states differ, lets the game run a few frames (``wait``) and
        compares again. The engine completes the DEFERRED effects (turn 1's intents, cards
        flying to a pile) at the decision boundary (DESIGN §4.7, O12); the real game completes
        them on its timers, and CommunicationMod may report before. When the only differences
        are RNG streams the input's frame-time ``hazard`` moves (``HAZARD_STREAMS``), the engine
        takes the game's streams instead (`resync_streams`), without waiting: frames would only
        draw more. After a colored card bought under The Courier (``courier``: the replica's
        copy before the purchase and the input, `courier_purchase`), when the shop's cards are
        the only difference, the replica and the env take the game's restock (`courier_resync`),
        or the difference stands at once (the restock never changes with frames). After the pick or
        skip of a Discovery screen (``replay``: the replica's copy before the input, the input, the
        action count before it, the state before it and the trackers as they stood before the input's
        end), when ``cardRandomRng`` is the one stream that differs and other fields differ with it
        (`replay_wanted`), the input is replayed with the stream moved on (`discovery_replay`, each
        copy compared under the exhaust pile's tolerance of before the input or the one the copy's
        own end turns on) and the trackers are told of the input's end as it then is
        (`replay_trackers`); while no offset gives the game's state the differences
        stand and the wait goes on (the game may not have settled), each wait followed by one more
        try. After an input that ended a fight (``tail``: the replica's copy before the input, the
        input and the action count before its action), while the states differ, the input is
        replayed with the queue behind the kill cut where the game's death timer cut it
        (`tail_cut_resync`: a full match or nothing); while no cut gives the game's state the
        differences stand and the wait goes on, each wait followed by one more try. In the window of
        a soul race (`SoulRace`), when the comparator finds nothing, a window card's cost the
        soul's reset explains is repaired (`soul_race_repair`, once), one it does not explain is a
        difference, and an equal cost the race can still change waits for the game's frames.

        ``hand`` (a run the human holds: `_play`'s docs): nothing waits for a cost that may still change (the human
        may click meanwhile, and the pause loop compares again), and while the states differ the game is polled as
        the pause loop polls it (``wait POLL_FRAMES``, the newest message taken) until ``hand`` messages of a game
        standing still differed: a result reported late, or a surplus message read first, settles within a poll or
        two."""
        allowed = HAZARD_STREAMS.get(hazard, frozenset())
        nonlocal msg, courier_failed, soul_failed, replay_failed, tail_failed
        waits, still = 0, 0
        resynced: set[str] = set()
        repaired = False
        while True:
            eng = sh.replica_state()
            diffs = compare(eng, sh.replica.kind, sh.replica.outcome, msg, legal=sh.replica.legal,
                            seed=job["seed_long"], exhaust_any_order=ethereal.active,
                            character=sh.character) + costs(eng, sh.replica.kind)
            if "error" in msg:
                # A refused command: the game did not act, so stop here (never wait past it).
                return diffs, waits
            unsettled = False
            if not diffs and soul.open:
                found = soul.differences(eng, msg, ethereal.active)
                if found and not repaired:
                    soul_failed = soul_race_repair(sh, found, hazards, eng["run"]["floor"], link)
                    if soul_failed is None:
                        repaired = True
                        continue
                diffs = [soul_race_text(d) for d in found]
                unsettled = not diffs and soul.unsettled(eng, msg, ethereal.active)
            unsettled = unsettled or not diffs and souls_pending(eng)  # (a soul in flight: its cost after it lands)
            if replay is not None and replay_wanted(diffs):
                # First, before any resync of the stream: an exact state, not just equal fields (`replay_wanted`).
                active, before = replay["trackers"][1]["active"], replay["before"]
                # A copy's own end can turn the tolerance on (a pick can end the turn: `replay_trackers`).
                replay_failed = discovery_replay(
                    sh, replay["pre"], replay["x"], replay["at"], msg["game_state"]["rng"],
                    lambda ep: differs(ep, active or EtherealOrder.shuffled(before, json.loads(ep.state_json()))), link)
                if replay_failed is None:
                    # The replica and the env are the replayed ones: the trackers see that input's end.
                    replay_trackers(replay, sh.replica_state(), sh.replica.step, soul, ethereal, hazards, link)
                    replay = None  # once
                    continue
            streams = rng_only(diffs, allowed)
            if streams and not resynced & set(streams):
                n = len(sh.resyncs)
                if resync_streams(sh, eng, msg["game_state"]["rng"], streams, hazard, link):
                    resynced |= set(streams)
                    if replay is not None and replay_failed is not None:  # the replay's fallback: on the record
                        for r in sh.resyncs[n:]:
                            r["replay_failed"] = replay_failed
                        link.log(f"discovery replay at input {sh.replica.step}: {replay_failed}: the stream alone resynced")
                    continue
            if tail is not None and diffs:
                tail_failed = tail_cut_resync(sh, tail["pre"], tail["x"], tail["at"], diffs, differs, link)
                if tail_failed is None:
                    tail = None  # once
                    continue
            if courier is not None and diffs and all(d.startswith("shop cards") for d in diffs):
                pre, x, courier = *courier, None  # one try
                courier_failed = courier_resync(sh, pre, x, differs, link)
                if courier_failed is None:
                    continue
                return diffs, waits
            unsettled = unsettled and not hand
            over = still >= hand or waits >= 20 * hand if hand else waits >= MAX_WAITS
            if not diffs and not unsettled or over or \
                    sh.replica.kind == "TERMINAL" and "wait" not in msg.get("available_commands", []):
                return diffs, waits
            # WAIT_FRAMES at 60 fps; as many seconds at another frame cap.
            link.send(f"wait {POLL_FRAMES if hand else max(2, round(WAIT_FRAMES * job.get('fps', 60) / 60))}")
            nxt = link.recv()
            if nxt is None:
                return diffs, waits
            if hand:
                nxt = getattr(link, "drain", lambda m: m)(nxt)
                if "error" in nxt or "game_state" not in nxt:
                    return diffs, waits  # (the run left: the caller's next poll says so)
                still += idle(nxt)
            msg = nxt
            waits += 1

    def differs_at(ep, m: dict, any_order: bool | None = None) -> list[str]:
        """`differs` against the message ``m`` in place of the game's last."""
        nonlocal msg
        keep, msg = msg, m
        try:
            return differs(ep, any_order)
        finally:
            msg = keep

    def differs_safely(ep, m: dict) -> list[str]:
        """`differs_at` on a message the agent's own play never compared (a screen the player is looking at, a state
        still resolving): a comparator exception there is a difference, never the run's end."""
        try:
            return differs_at(ep, m)
        except Exception as e:  # noqa: BLE001
            return [f"comparator exception ({type(e).__name__}: {e})"]

    def differs_after(before: dict, ep, m: dict) -> list[str]:
        """`differs_safely` of ``ep``, a copy of the replica after inputs of the human's that took it from state
        ``before``, on message ``m``, with the exhaust pile compared in any order when those inputs ended a turn that
        turns `EtherealOrder`'s tolerance on (`EtherealOrder.shuffled`). The loop turns the tolerance on only once it
        applies the inputs, so until then a human's END TURN with two distinct exhausting cards in hand explained
        nothing wherever the game exhausted them in the other order, and the agent lost track (a local fix,
        2026-12-04; an input the human played before the turn's end may count once too often: the pile is then
        compared as a multiset where its order was certain)."""
        d = differs_safely(ep, m)
        if d and not ethereal.active:
            try:
                if EtherealOrder.shuffled(before, json.loads(ep.state_json())):
                    d = differs_at(ep, m, True)
            except Exception:  # noqa: BLE001 - the strict differences stand
                pass
        return d

    def drained() -> dict | None:
        """The newest message already received and not yet read, or None (`Link.drain`)."""
        take = getattr(link, "drain", None)
        return take(None) if take is not None else None

    def between_acts(m: dict) -> dict | None:
        """A message without a run in it (``in_game`` false, no error) under the human's hand: the game shows none
        while it builds the next act's dungeon, between the boss relic's pick and the new map, and a poll that lands
        there was read as the run left, so launch closed the game at every act's end (the user's run of 2026-12-04, at
        Act 1's: a local fix). The game is asked for its state (the one command it takes there) until the run is back:
        that message, or None when it stays away for `ACT_GRACE` seconds (the main menu: the run was left)."""
        if "error" in m or m.get("in_game", True):
            return None
        until = time.monotonic() + ACT_GRACE
        while time.monotonic() < until:
            time.sleep(0.2)
            link.send("state")
            nxt = link.recv()
            if nxt is None or "error" in nxt:
                return None
            nxt = getattr(link, "drain", lambda n: n)(nxt)
            if nxt.get("in_game", True) and "game_state" in nxt:
                link.log(f"advisor: the game showed no run for a moment at decision {len(sh.actions)} (the next act's "
                         "dungeon being built): waited on")
                return nxt
        return None

    def lost_run(why: str, **extra) -> dict:
        """The agent can no longer follow a run the human holds: said on the panel and in the log, the evidence
        written as a divergence's (``divergence.json``, class ``advisor``), and the report returned only once the game
        shows the run's end or leaves the run. Until then the agent only polls: the game window is the human's, and
        launch closes it at the result."""
        rep = report(f"the agent lost track while you played: {why}", **{**extra, "class": "advisor"})
        link.log(f"advisor: lost track at decision {len(sh.actions)}: {why}. The network follows no further; play on, "
                 "the run is reported when it ends")
        adv.lost(why)
        while True:
            link.send(f"wait {5 * POLL_FRAMES}")
            nxt = link.recv()
            if nxt is None:
                return rep
            nxt = getattr(link, "drain", lambda m: m)(nxt)
            nxt = between_acts(nxt) or nxt
            if "error" in nxt or not nxt.get("in_game", True) or "game_state" not in nxt \
                    or nxt["game_state"].get("screen_type") == "GAME_OVER":
                return rep

    def fail(why: str, **extra) -> dict:
        """`report`, or under the human's hand `lost_run`: nothing closes the game on the human."""
        return lost_run(why, **extra) if in_hand else report(why, **extra)

    def onward(x: str, m: dict):
        """The human made the env's own step ``x``, the last of the steps in hand, and clicked on before the game stood
        still: the game's message ``m`` is the state behind those clicks (a forced END TURN and the next turn's first
        cards, clicked while the hand was dealt; a local addition, 2026-12-06: `hold_step` and `before_auto` knew the
        state behind the step alone, and the simulator's human who did this lost the agent on floor 1). The clicks,
        searched for behind the step as the pause loop searches at a decision (one move, the cards the bridge mod
        names, two moves, a move and the env's own steps behind it), in an `Onward`; None when nothing explains
        ``m``."""
        try:
            before = sh.replica_state()
            post = sh.replica.copy()
            post.act(x)
            if post.kind == "TERMINAL":
                return None
            ahead = Ahead(sh, sh.env, post, [])
            open_moves = moves(ahead, json.loads(post.state_json()))

            def explains(ep) -> bool:
                return not (differs_after(before, ep, m) or extra_diffs(json.loads(ep.state_json()), m))

            # The game's state at the step, where the message in hand is it: its cards' names (`played_run`).
            shown = msg.get("game_state") if "game_state" in msg and not differs_safely(sh.replica, msg) else None
            used = used_since(shown, m["game_state"]) if shown is not None else None

            def cards():
                return played_run(sh, explains, used, shown, before, turns=used_turns(shown, m["game_state"]),
                                  targets=used_targets(shown, m["game_state"]), start=(sh.env, post, []))

            found, autos = None, 0
            for mv in open_moves:
                try:
                    ep = post.copy()
                    ep.act(mv[1])
                    if explains(ep):
                        found = [mv]
                        break
                except Exception:  # noqa: BLE001 - an input the copy or the comparator refuses explains nothing
                    continue
            if found is None and used and len(used) > 1:
                found, autos = cards() or (None, 0)
            if found is None:
                found = two_steps(ahead, lambda ep, x1, x2: explains(ep), open_moves)
            if found is None:
                found, autos = with_autos(ahead, explains, open_moves) or (None, 0)
            if found is None and used and len(used) == 1:
                found, autos = cards() or (None, 0)
            if not found:
                return None
            out = [(a, masked, y, None, override, None) for a, y, masked, override in found]
            if not autos:
                out[-1] = out[-1][:3] + (m,) + out[-1][4:]
            link.log(f"advisor: the game's own step {x!r} and what was clicked behind it ({out[-1][2]!r} last) came as "
                     f"one state, at decision {len(sh.actions)} (floor {before['run']['floor']}): followed")
            return Onward(out, (autos, m) if autos else None)
        except Exception:  # noqa: BLE001 - a search that fails explains nothing: the caller's own answer stands
            return None

    def before_auto(x: str, last: bool = False):
        """In a run the human holds, before the bridge sends the env's own next step ``x`` (the gold's claim, a forced
        END TURN): what the newest message already here says. None: the game stands where the step is for (or nothing
        newer came), so the bridge sends it; a message: the human made that very step first (it is theirs, nothing is
        sent); an `Onward`: they made it and clicked on before the game stood still (``last``: ``x`` is the last of
        the steps in hand, `onward`); a string: something else was clicked first (why the agent cannot go on: the env
        has taken ``x``)."""
        m, polls = drained(), 0
        shown = (msg.get("game_state") or {}).get("screen_name")
        while m is not None and "game_state" in m and "error" not in m:
            if not differs_safely(sh.replica, m):
                return None
            post = sh.replica.copy()
            post.act(x)
            if not differs_after(sh.replica_state(), post, m):
                return m
            # A screen the player opened to look at something is waited on, as the pause loop waits on it.
            peek = m["game_state"].get("screen_name") in PEEK_SCREENS and m["game_state"].get("screen_name") != shown
            if idle(m) and not peek or polls >= LOST_POLLS:
                go = onward(x, m) if last and idle(m) and not peek else None
                return go if go is not None else f"a click landed before the bridge's own step {x!r}"
            polls += not peek  # a click still resolves: its state comes with a later message
            link.send(f"wait {POLL_FRAMES}")
            m = link.recv()
            m = m if m is None else getattr(link, "drain", lambda n: n)(m)
        return None

    def hold_step(x: str, kind: str, last: bool = False):
        """Under the human's hand one of the env's own steps is theirs to click: the forced END TURN (no card to play,
        no potion to use: ``job["manual_end"]``), and every other step the env takes by itself (a hand selection's
        confirm, a chest's opening, Match and Keep's picks: ``job["manual_steps"]``). Both are launch's defaults and
        local additions (the user, 2026-12-04: nothing is clicked for them): the release's bridge sends the step. The
        bridge sends nothing, marks where the step is clicked (`advisor.Advisor.forced`) and polls. Returns the
        game's message once it shows the step made (the click was the human's: `before_auto`'s answer), an `Onward`
        when it shows the step made and more clicked behind it before the game stood still (``last``: ``x`` is the
        last of the steps in hand, `onward`), None once
        the key gave the run back to the network or the game closed (the bridge sends the step), or a string when
        something else was clicked (why the agent cannot go on: the env has taken ``x``, so no other move can be
        followed from here). On a selection screen a state that is neither is waited on while the screen stays up:
        the picked card was put back. It is marked to be picked again, the one pick that can be followed: the env
        has taken it, and the real game puts a card that is put back at the end of the hand (seen in V2.3.4,
        2026-12-04), an order of the hand no engine input leads to. A hand selection's confirm comes here only
        where its pick was taken as it was made: with a bridge mod that keeps the hand's order (version 20) the
        picks are held until the selection ends (`advise`, `advisor.Selection`) and any of them can be changed, so
        this is an older mod's case, ``--no-keep-hand-order``'s, and that of a pick the network made before the key
        gave the run to the human."""
        nonlocal msg
        from .hud import describe

        before = sh.replica_state()
        post = sh.replica.copy()
        post.act(x)
        end = x == "end" and kind == "COMBAT_TURN"
        what = "the turn's end" if end else f"the game's own step {x!r} (at {kind})"
        screen = (msg.get("game_state") or {}).get("screen_type")

        def choices(m: dict) -> list:
            """A selection's cards to pick from (CommunicationMod's list: the hand without the picked ones)."""
            gs = m.get("game_state") or {}
            hand = (gs.get("screen_state") or {}).get("hand")
            return hand if hand is not None else (gs.get("combat_state") or {}).get("hand") or []

        def at_step(m: dict) -> tuple[list, set]:
            """At the step (a selection with its pick made): the cards left to pick from, and the picked ones."""
            chosen = ((m.get("game_state") or {}).get("screen_state") or {}).get("selected") or []
            return [c.get("uuid") for c in choices(m)], {c.get("uuid") for c in chosen} - {None}

        stand, picked = at_step(msg)
        strange, told, back = 0, False, None
        sought = None  # the state the clicks behind the step were last searched for at (`onward`: once a state)

        def put_back(m: dict) -> str:
            """The selection with the picked card back in hand: that card marked (once a state). Its state's key."""
            ss = m["game_state"].get("screen_state") or {}
            hand = choices(m)
            ids = [c.get("uuid") for c in hand]
            key = json.dumps([ss, ids], sort_keys=True, default=str)
            if key != back:
                # The card whose pick leaves the cards as they stood at the step; else the picked card itself, by its
                # id (another card stands picked in its place: it is to be put back first).
                k = next((k for k in range(len(ids)) if ids[:k] + ids[k + 1:] == stand), None)
                if k is None:
                    k = next((k for k, c in enumerate(hand) if c.get("uuid") in picked), None)
                if k is not None:
                    try:
                        adv.forced(m, f"choose {k}", str(hand[k].get("name") or "the card you picked"),
                                   "pick it again: a changed pick cannot be followed")
                    except Exception:  # noqa: BLE001 - the display must never stop the run
                        pass
            return key

        while True:
            link.send(f"wait {POLL_FRAMES}")
            m = link.recv()
            if m is None:
                return None
            m = getattr(link, "drain", lambda n: n)(m)
            m = between_acts(m) or m
            if "error" in m or not m.get("in_game", True) or "game_state" not in m:
                return f"the game left the run before {what} was clicked"
            if not differs_safely(sh.replica, m):  # the game stands at the step, waiting for the click
                strange, msg, back = 0, m, None
                stand, picked = at_step(m)
                if autoplay(m):
                    return None
                if not told and idle(m):
                    told = True
                    try:
                        if end:
                            adv.forced(m, "end", "End turn")
                        else:
                            gs = m["game_state"]  # (a copy: Match and Keep's translator remembers its flips)
                            cmd = ethereal.grid_pick(x, before, gs) or \
                                copy.deepcopy(tr).command(x, kind, before, gs, sh.replica.legal)
                            adv.forced(m, cmd, describe(x, kind, gs, before), "yours to click")
                    except Exception:  # noqa: BLE001 - the display must never stop the run
                        pass
                continue
            if not idle(m):
                continue  # the click still resolves (the monsters' turn): its state comes with a later message
            if looking(m):
                continue  # (as the pause loop: a screen opened to look at something says nothing of the step)
            if not differs_after(before, post, m):
                return m
            told = False  # (the mark is the standing state's: sent again when the game is back there)
            if kind in ("HAND_SELECT", "GRID_SELECT") and m["game_state"].get("screen_type") == screen:
                back = put_back(m)
                continue
            if last:
                sig = json.dumps({k: v for k, v in m["game_state"].items() if k != "playtime"}, sort_keys=True)
                if sig != sought:
                    sought = sig
                    go = onward(x, m)
                    if go is not None:
                        return go
            strange += 1
            if strange >= LOST_POLLS and m["game_state"].get("screen_name") not in PEEK_SCREENS:
                if back is not None:
                    return ("another card than the one picked first was confirmed at a selection (the simulator has "
                            "no step for a card put back: a pick can be made again, not changed)")
                return f"something other than {what} was clicked where it was the only move ({x!r} was the env's)"

    def reward_key(item: dict) -> tuple:
        """What tells one item of the game's reward list from another."""
        return (item.get("reward_type"), item.get("gold"), (item.get("potion") or {}).get("id"),
                (item.get("relic") or {}).get("id"))

    def claims_ahead(x: str, at: int) -> list[tuple[str, dict]]:
        """The run of the env's own steps from ``x`` on (``pending[at:]`` behind it) that claim the gold or a potion
        of the reward screen the game shows (`REWARD_CLAIMS`), each with the game's item; none when the message in
        hand is not the replica's state (the list would not be the one the steps index)."""
        gs = msg.get("game_state") or {}
        if sh.replica.kind != "COMBAT_REWARD" or gs.get("screen_type") != "COMBAT_REWARD" or differs_safely(sh.replica, msg):
            return []
        items = list((gs.get("screen_state") or {}).get("rewards") or [])
        ep, chain = sh.replica.copy(), []
        for c in [x, *pending[at:]]:
            tok = c.split()
            if ep.kind != "COMBAT_REWARD" or tok[0] != "opt" or c not in ep.legal:
                break
            k = int(tok[1])
            if k >= len(items) or items[k].get("reward_type") not in REWARD_CLAIMS:
                break
            chain.append((c, items.pop(k)))
            ep.act(c)
        return chain

    def hold_claims(chain: list[tuple[str, dict]]):
        """Under the human's hand the reward screen's gold and potions, which the env claims by itself, are theirs
        to click (``job["manual_claims"]``, launch's default; the user, 2026-12-04, a local addition: the release's
        bridge sends the claims, and the items vanish as the screen opens). The bridge sends nothing, marks the next
        item (`advisor.Advisor.forced`) and polls. ``chain``: `claims_ahead`'s. Returns

        - ``(message, n)``: the game shows the first ``n`` claims made, in the env's order (the message after them);
        - ``(None, n)``: all ``n`` are made and the human has clicked on (a relic or a card taken before them): the
          steps are theirs, unseen, and `advise` explains what else the game shows;
        - None: the key gave the run back to the network, or the game closed (the bridge sends the step);
        - a string: why the agent cannot go on (the room left with an item unclaimed: the env has it).

        The items may be clicked in any order: a state that holds some of them in another order is waited on. When
        something else of the screen is taken first (a relic, a card), the env's order can no longer be the
        game's, and the moves `advise` can explain from the decision behind the claims are few, so the bridge then
        claims what is left itself, at once, as the release does."""
        nonlocal msg
        from .hud import _reward

        posts, ep = [], sh.replica.copy()
        for c, _ in chain:
            ep.act(c)
            posts.append(ep.copy())
        want = [reward_key(item) for _, item in chain]

        def split(gs: dict) -> tuple[list[tuple[int, int]], list[str]]:
            """The chain's items still on the game's list, as (index there, position in the chain), and the others."""
            now = [reward_key(r) for r in (gs.get("screen_state") or {}).get("rewards") or []]
            used, left = set(), []
            for j, key in enumerate(want):
                for i, k in enumerate(now):
                    if i not in used and k == key:
                        used.add(i)
                        left.append((i, j))
                        break
            return left, sorted(repr(k) for i, k in enumerate(now) if i not in used)

        def mark(m: dict, i: int, j: int) -> None:
            """Marks the game's item ``i`` (the chain's ``j``-th), once per state the game shows: the mod draws a
            mark only in the state its payload came for."""
            nonlocal told
            g = m["game_state"]
            sig = (j, g.get("gold"), tuple(q.get("id") for q in g.get("potions") or []),
                   len((g.get("screen_state") or {}).get("rewards") or []))
            if sig == told or not idle(m):
                return
            told = sig
            try:
                adv.forced(m, f"choose {i}", _reward(chain[j][1]), "yours to take")
            except Exception:  # noqa: BLE001 - the display must never stop the run
                pass

        def made(g: dict) -> bool:
            """Whether the game holds what the claims give (its gold and its potions are the replica's after them),
            whatever else was clicked since."""
            try:
                p = json.loads(posts[-1].state_json())["player"]
                held = [q["id"] if q else None for q in p["potions"]]
                shown = [None if q.get("id") == "Potion Slot" else q.get("id") for q in g.get("potions") or []]
                return g.get("gold") == p["gold"] and held == shown
            except Exception:  # noqa: BLE001 - unknown: not made
                return False

        floor = msg["game_state"].get("floor")
        others0 = split(msg["game_state"])[1]
        strange, told, said = 0, None, False
        while True:
            link.send(f"wait {POLL_FRAMES}")
            m = link.recv()
            if m is None:
                return None
            m = getattr(link, "drain", lambda n: n)(m)
            m = between_acts(m) or m
            if "error" in m or not m.get("in_game", True) or "game_state" not in m:
                return "the game left the run before the reward screen's gold or potion was taken"
            g = m["game_state"]
            if not differs_safely(sh.replica, m):  # the game stands at the claims, waiting for the click
                strange, msg = 0, m
                if autoplay(m):
                    return None
                mark(m, int(chain[0][0].split()[1]), 0)
                continue
            if not idle(m):
                continue  # the click still resolves: its state comes with a later message
            for n, post in enumerate(posts, 1):
                if not differs_safely(post, m):
                    return m, n
            if g.get("floor") != floor:
                if made(g):
                    return None, len(chain)  # (taken, and the room left in the same report: `advise` explains the rest)
                return ("the room was left with its gold or a potion not taken (the env takes them as the reward "
                        "screen opens, so it cannot follow a run that leaves them)")
            if g.get("screen_type") != "COMBAT_REWARD":
                continue  # a card reward opened, the map, the deck: waited on
            left, others = split(g)
            if others == others0:
                # The env's own items alone were clicked, in another order: waited on, the next one marked.
                if not left:
                    strange += 1  # (all taken, yet not the state the env's order gives: two potions in swapped slots)
                    if strange >= LOST_POLLS:
                        return "the reward screen's potions were taken in another order than the env's (their slots differ)"
                else:
                    mark(m, *left[0])
                continue
            # Another item of the screen was taken first.
            if not left:
                return None, len(chain)
            if not said:
                said = True
                link.log(f"advisor: another reward was taken before the screen's gold or potion at decision "
                         f"{len(sh.actions)}: the bridge claims what is left itself (the env's order is fixed)")
            link.send(f"choose {left[0][0]}")
            reply = link.recv()
            if reply is None:
                return None
            if "error" not in reply and len(left) == 1:
                return None, len(chain)  # the last of them is taken: whatever the human clicks next is `advise`'s

    def state_message() -> dict | None:
        """The game's state after a reply that held none (a refused command): asked for, the newest taken."""
        for _ in range(20):
            link.send("state")
            m = link.recv()
            if m is None:
                return None
            m = getattr(link, "drain", lambda n: n)(m)
            if "game_state" in m and "error" not in m:
                return m
        return None

    def advise():
        """The human's decision (`_play`'s docs). Returns None when the agent plays this decision (autoplay is on, or
        came back on: ``msg`` is then the game's latest), the human's moves as a list of ``(action, masked, x,
        message, override, note)`` (env action ``action``, taken unmasked when ``masked``, the engine input ``x`` it
        applies, in place of its own under ``override``, the game's message after it, and a line for the log panel
        where the choice was not the network's; two when two clicks came as one report, the first's message then
        None), or a report (the game left the run). ``auto_made`` is set when the game's state also holds the env's own
        steps behind the last of them (`with_autos`: every move's message is then None, the state being the steps')."""
        nonlocal msg, auto_made, through
        through = False
        if autoplay(msg):
            adv.mode(True)
            return None
        adv.search_wanted(search_asked(msg), sh)
        kind, eng = sh.replica.kind, sh.replica_state()
        open_moves = moves(sh, eng)
        cands = [(a, x) for a, x, masked, override in open_moves if not masked and not override]

        def command(x: str) -> str | None:
            try:  # (a copy: Match and Keep's translator remembers its flips)
                return ethereal.grid_pick(x, eng, gs) or copy.deepcopy(tr).command(x, kind, eng, gs, sh.replica.legal)
            except Exception:  # noqa: BLE001 - no command, no mark
                return None

        def unexplained(ep, m: dict) -> list[str]:
            """What engine episode ``ep`` leaves different from the game's message ``m`` (none: it explains it)."""
            return differs_after(eng, ep, m) or extra_diffs(json.loads(ep.state_json()), m)

        # The game's state at this decision: the message in hand when it is the replica's (after a human's last input
        # the settle may have left a later one: a click already made, which the loop below explains), else the first
        # one that is. The recommendation and what a message says of a click (`hinted`) are read against it.
        gs = msg["game_state"] if not unexplained(sh.replica, msg) else None
        if gs is not None:
            adv.recommend(sh, msg, kind, cands, command, eng)
        else:
            adv.mode(False)
        strange, lost, first, searched = 0, None, None, None
        # A move held back because another move's card may still be on its way to the deck (`advisor.card_due`): the
        # game's frame count at the first message it explained (-1 without the mod's count), None while none is held.
        held = None

        def went_back(m: dict) -> dict | None:
            """The moment of ``rooms`` that message ``m`` shows again, or None: the real game's map, opened from a room
            that is done, can be closed again (Return), and the room is then as it was (a shop still sells, a done
            campfire shows its Proceed, an event its last option); the engine's map has no such step. ``rooms`` holds
            the shadow of before the human's move that opened the map and, when the move before it was a card
            reward's or the shop's wares' ``skip``, of before that one: the game's map
            button opens the map over those screens too, which reads here as leaving the screen and the room's
            Proceed, and closing that map shows the screen again (the user's run of 2026-12-05, floor 5: the deck and
            the map looked at from the card reward's screen; the agent then stood at the map with no hint for the
            cards, until the screen was left and the reward list matched). The latest moment first."""
            if kind != "MAP":
                return None
            name = m["game_state"].get("screen_name")
            for n, was in enumerate(reversed(rooms), 1):
                if len(sh.actions) != was["at"] + n or sh.rebuilds != was["sh"]["rebuilds"] \
                        or len(sh.resyncs) != was["sh"]["resyncs"]:
                    return None
                ep = was["sh"]["replica"]
                # A screen opened to look at something says nothing of the room under it; the card reward's own screen
                # does of the card reward's decision.
                if name in PEEK_SCREENS and not (name == "CARD_REWARD" and ep.kind == "CARD_REWARD"):
                    continue
                try:
                    if not (differs_safely(ep, m) or extra_diffs(json.loads(ep.state_json()), m)):
                        return was
                except Exception:  # noqa: BLE001 - nothing told: the pause loop's own answer stands
                    continue
            return None

        # A hand selection's picks stay the human's to take back until the selection ends: held here, the shadow's
        # only then (`advisor.Selection`; with a bridge mod that keeps the hand's order when a card returns to it).
        sel = Selection(sh) if kind == "HAND_SELECT" and manual_steps and mod.get("hand_order") else None
        deep = None  # the state and the picks the selection's clicks were last searched for at

        def picking(m: dict) -> None:
            """The marks at a hand selection with cards picked that are not the shadow's yet (`Selection`), the game
            showing ``m``: the env's own next step when that is what comes (the confirm of a selection of exactly so
            many cards: the human's to click, or the card's to put back), else the network's choice from there."""
            from .hud import describe

            got = sel.moves(sel.picked)
            if got is None:
                adv.mode(False)
                return
            made, _, rest, env, ep = got
            state = json.loads(ep.state_json())

            def click(x: str) -> str | None:
                try:
                    return copy.deepcopy(tr).command(x, kind, state, m["game_state"], ep.legal)
                except Exception:  # noqa: BLE001 - no command, no mark
                    return None

            if rest:
                cmd = click(rest[0])
                if cmd:
                    adv.forced(m, cmd, describe(rest[0], kind, m["game_state"], state), "yours to click")
                else:
                    adv.mode(False)
            else:
                ahead = Ahead(sh, env, ep, made)
                adv.recommend(ahead, m, kind, [(a, x) for a, x, masked, override in moves(ahead, state)
                                               if not masked and not override], click, state, win=False)
        while True:
            link.send(f"wait {POLL_FRAMES if lost is None else 5 * POLL_FRAMES}")
            nxt = link.recv()
            if nxt is None:
                return report("the game closed stdin")
            nxt = getattr(link, "drain", lambda m: m)(nxt)
            nxt = between_acts(nxt) or nxt
            # The search-backed suggestions' key, and the search's answer for the decision on show (`Advisor.search_wanted`).
            adv.search_wanted(search_asked(nxt), sh)
            if "error" in nxt or not nxt.get("in_game", True) or "game_state" not in nxt:
                # `wait` refused or the run left (the main menu): nothing more to follow.
                return report("the game left the run while you played" + (f" (the agent had lost track: {lost})" if lost else ""),
                              **{"class": "manual"})
            if not unexplained(sh.replica, nxt):  # the game stands at this decision
                strange, deep = 0, None
                msg = nxt
                if lost is not None or gs is None or (sel is not None and sel.picked):
                    if lost is not None:
                        link.log(f"advisor: back in step with the game at decision {len(sh.actions)}")
                    lost, gs = None, nxt["game_state"]
                    if sel is not None:
                        sel.picked = []  # (a selection's cards all put back)
                    adv.recommend(sh, msg, kind, cands, command, eng)
                gs = nxt["game_state"]
                if autoplay(nxt):
                    # A reply still on its way (a poll's, after a state the game reported by itself) would be read as
                    # the answer to autoplay's first command: wait it out, and look again at what the game shows.
                    if getattr(link, "drain", None) is not None:
                        time.sleep(2.5 * POLL_FRAMES / max(1, job.get("fps", 60)))
                        late = drained()
                        if late is not None and ("game_state" not in late or "error" in late
                                                 or unexplained(sh.replica, late) or not autoplay(late)):
                            continue  # (a click, or the key again: the next poll sorts it out)
                        msg = late or msg
                    adv.mode(True)
                    link.log(f"advisor: autoplay on at decision {len(sh.actions)} (floor {eng['run']['floor']})")
                    return None
                continue
            if not idle(nxt):
                continue  # a click still resolves: its state comes with a later message
            if looking(nxt):
                continue  # a screen opened to look at something: what was done in the room shows once it is closed
            found, drifted = [], []
            ended = None  # a hand selection's end: (its moves, how many of the env's own steps behind them were made too)
            if sel is not None:
                # The selection's picks, put-backs and end, read before the moves are: a pick is held, not taken. The
                # clicks are searched for once per state the game shows (its playtime apart) with the same cards
                # picked, as `two_steps`' are (the same state comes again when a card put back is picked again).
                sig = (json.dumps({k: v for k, v in nxt["game_state"].items() if k != "playtime"}, sort_keys=True),
                       tuple(sel.picked))
                fresh = sig != deep
                at = sel.follow(lambda ep: not unexplained(ep, nxt), 2 if fresh else 0)
                deep = sig
                read = at is not None  # (the selection alone explains the state: it goes on, or it ended)
                if at is not None and at[1] is None and at[0] and autoplay(nxt):
                    # The key, with cards picked: they are the human's moves, the rest the agent's. A reply still on
                    # its way would be read as the answer to autoplay's first command (as where the game stands at
                    # the decision, above): it is waited out, and what came is read at the next poll.
                    if getattr(link, "drain", None) is not None:
                        time.sleep(2.5 * POLL_FRAMES / max(1, job.get("fps", 60)))
                        if drained() is not None:
                            deep = None
                            continue
                    at = (at[0], "")
                if at is not None and at[1] is None:
                    if at[0]:  # the selection goes on with these cards picked
                        if lost is not None:
                            link.log(f"advisor: back in step with the game at decision {len(sh.actions)}")
                        if at[0] != sel.picked or lost is not None:
                            if not sel.picked:
                                sel.start = adv.rec  # (the recommendation the selection's picks are read against)
                            sel.picked = at[0]
                            picking(nxt)
                        strange, lost = 0, None
                        continue
                    at = None  # (no card picked: the decision itself, which the check above found changed)
                if at is not None:
                    taken = sel.moves(at[0], at[1] or None)
                    if taken is not None and taken[0]:
                        ended = (taken[0], taken[1])
                elif fresh and not read:
                    # Nothing the selection alone leads to: it ended, and the human clicked on while its card still
                    # resolved (END TURN, the next cards: the game stood still only behind them). Searched for once
                    # per state, as the clicks above; the cards the game used since are the bridge mod's to name.
                    used = used_since(gs, nxt["game_state"]) if gs is not None else None
                    until = time.monotonic() + 2.5

                    def cards_behind(env, rep, made, used=used, until=until):
                        if not used or time.monotonic() >= until:
                            return None
                        return played_run(sh, lambda ep: not unexplained(ep, nxt), used, gs, eng,
                                          turns=used_turns(gs, nxt["game_state"]),
                                          targets=used_targets(gs, nxt["game_state"]),
                                          seconds=until - time.monotonic(), start=(env, rep, made))

                    past = sel.beyond(lambda ep: not unexplained(ep, nxt), cards_behind)
                    if past is not None:
                        ended, through = past, True
                        link.log(f"advisor: the selection's end and what was clicked behind it ({past[0][-1][1]!r} last) "
                                 f"came as one state, at decision {len(sh.actions)} (floor {eng['run']['floor']}): "
                                 "followed")
            # What the message says of the click itself narrows the moves (which of several identical cards); when it
            # leaves none, every move is tried on the state alone.
            before = gs  # (None until a message was this decision's: no hand to read a play against)
            due = False  # a move would explain the message once its card is in the game's deck (`advisor.card_due`)
            for a, x, masked, override in [] if sel is not None and (ended or sel.picked) else \
                    [m for m in open_moves if hinted(m[1], nxt, before)] or open_moves:
                ep = sh.replica.copy()
                try:
                    ep.act(x)
                    d = unexplained(ep, nxt)
                except Exception:  # noqa: BLE001 - an input the copy or the comparator refuses explains nothing
                    continue
                if not d:
                    found.append((a, masked, x, nxt, override))
                elif rng_only(d, HAZARD_STREAMS.get(copy.deepcopy(tracker).check(kind, eng, x), frozenset())):
                    drifted.append((a, masked, x, nxt, override))  # (a frame-time hazard's stream alone: resynced below)
                elif card_due(ep, nxt, d):
                    due = True
            found = found or (drifted if len(drifted) == 1 else [])
            if found and due:
                # The message is one move's state, and another's but for a card the game's deck does not hold yet: the
                # card screen closed a few frames before the card taken there is in the deck, so this may be the pick
                # reported early and not the skip it looks like. Held until a message `CARD_FRAMES` frames on says the
                # same (the next poll's; any later message where the mod counts no frames).
                at = frame_of(nxt)
                if held is None:
                    held = at if at is not None else -1
                    continue
                if at is not None and 0 <= held and 0 <= at - held < CARD_FRAMES:
                    continue
            held = None
            was = None if found else went_back(nxt)
            if was is not None:
                return Back(nxt, was)
            if found:
                top = adv.rec["top"] if adv.rec else None
                # The network's own moves first, its choice before all.
                found.sort(key=lambda f: (f[4], f[1], f[0] != top))
                if len(found) > 1:
                    # Several moves explain the message: one move unless their states differ, which the comparator
                    # then cannot see (recorded in advisor_ambiguous.ndjson: the shadow follows the first; so far two
                    # copies of a card selected in a grid, and two plays that both end a fight under an older mod).
                    ends = []
                    for f in found[:2]:
                        ep = sh.replica.copy()
                        ep.act(f[2])
                        ends.append(json.loads(ep.state_json()))
                    if not same_state(*ends):
                        with open(out / "advisor_ambiguous.ndjson", "a") as f:
                            f.write(json.dumps({"decision": len(sh.actions), "kind": kind, "floor": eng["run"]["floor"],
                                                "moves": [m[2] for m in found], "followed": found[0][2]}) + "\n")
            else:
                # Two clicks in one report, or more: tried once per state the game shows (its playtime apart).
                sig = json.dumps({k: v for k, v in nxt["game_state"].items() if k != "playtime"}, sort_keys=True)
                if sig != searched and not (sel is not None and (ended or sel.picked)):
                    searched = sig
                    # Several cards, each clicked while the one before resolved: the game stood still only behind them
                    # all, and the bridge mod names them in order (`played_run`). Searched for first: the cards are
                    # given, their targets alone are open, so the search is short and follows the cards the game used
                    # in their order (the searches below take the first moves that leave the game's state).
                    used = used_since(before, nxt["game_state"]) if before is not None else None
                    turns = used_turns(before, nxt["game_state"]) if used else None
                    aims = used_targets(before, nxt["game_state"]) if used else None
                    cards = played_run(sh, lambda ep: not unexplained(ep, nxt), used, before, eng, open_moves,
                                       turns=turns, targets=aims) if used and len(used) > 1 else None
                    pair = None if cards else \
                        two_steps(sh, lambda ep, x1, x2: hinted_pair(x1, x2, nxt, before) and not unexplained(ep, nxt),
                                  open_moves) or two_steps(sh, lambda ep, x1, x2: not unexplained(ep, nxt), open_moves)
                    if pair:
                        (a1, x1, m1, o1), (a2, x2, m2, o2) = pair
                        found = [(a1, m1, x1, None, o1), (a2, m2, x2, nxt, o2)]
                    elif not cards:
                        # A click and the env's own steps behind it, made before the game stood still (a turn's last
                        # card and its END TURN).
                        chain = with_autos(sh, lambda ep: not unexplained(ep, nxt), open_moves)
                        if chain:
                            found = [(a, m, x, None, o) for a, x, m, o in chain[0]]
                            auto_made = (chain[1], nxt)
                        else:
                            # (One card with a potion before it and END TURN behind it.)
                            cards = played_run(sh, lambda ep: not unexplained(ep, nxt), used, before, eng, open_moves,
                                               turns=turns, targets=aims) if used and len(used) == 1 else None
                            if not cards:
                                # Clicks through decisions of one move each that the state shows only at their end
                                # (the Spire Heart's pages).
                                run = forced_run(sh, lambda ep: not unexplained(ep, nxt))
                                if not run and kind == "COMBAT_TURN":
                                    # END TURN pressed turn after turn with nothing played (a fight given up).
                                    run = ended_turns(sh, lambda ep: not unexplained(ep, nxt))
                                    if run:
                                        link.log(f"advisor: END TURN was pressed {len(run)} times before the game stood "
                                                 f"still, at decision {len(sh.actions)} (floor {eng['run']['floor']}): "
                                                 "followed")
                                if run:
                                    found = [(a, m, x, None, o) for a, x, m, o in run[:-1]]
                                    found.append((run[-1][0], run[-1][2], run[-1][1], nxt, run[-1][3]))
                    if cards:
                        # (The env's own steps behind a move of the run that is not its last, the END TURN it makes
                        # behind a turn's last playable card, were the human's too: `played_run`.)
                        through = True
                        found = [(a, m, x, None, o) for a, x, m, o in cards[0]]
                        if cards[1]:
                            auto_made = (cards[1], nxt)
                        else:
                            found[-1] = found[-1][:3] + (nxt,) + found[-1][4:]
                        if len(found) > 2:
                            link.log(f"advisor: {len(found)} moves were made before the game stood still, at decision "
                                     f"{len(sh.actions)} (floor {eng['run']['floor']}): followed")
            if ended is not None:
                # The selection's picks and what ended it, in the order made: one report, the state the last one's (or
                # the env's own steps' behind it, when the human made those too: the confirm of exactly so many cards).
                found = [(a, m, x, None, o) for a, x, m, o in ended[0]]
                if sel.picked:
                    adv.rec = sel.start  # (`Advisor.played`: what was taken, against the network's choice there)
                if ended[1]:
                    auto_made = (ended[1], nxt)
                elif len(found) == 1:
                    found = [found[0][:3] + (nxt,) + found[0][4:]]
                else:
                    found[-1] = found[-1][:3] + (nxt,) + found[-1][4:]
            if found:
                steps_ = found if found[0][3] is None else found[:1]
                from .hud import describe

                # Out of a fight, a choice of the human's that is not the network's is said in the log panel's row; on
                # the map, which has no row of its own, with the node the human took.
                rec, note = adv.rec, None
                label = describe(steps_[0][2], kind, gs, eng) if gs is not None else None
                if rec and rec["options"] and rec["top"] != steps_[0][0] and eng["room"]["phase"] != "COMBAT":
                    note = [["Network: ", "dim"], [rec["options"][0]["label"], "adv"], [f" {pct(rec['options'][0]['p'])}", "dim"]]
                    if kind == "MAP" and label:
                        note = [[label, "gold"], [". ", "text"]] + note
                for n, (a, masked, x, _, override) in enumerate(steps_):
                    adv.played(a, x, label if n == 0 else None)
                    if masked:
                        link.log(f"advisor: you played {x!r} at decision {len(sh.actions)} (floor {eng['run']['floor']}), "
                                 "a move the network's rules leave out: followed")
                return [(*f, note if n == 0 else None) for n, f in enumerate(steps_)]
            if nxt["game_state"].get("screen_type") == "GAME_OVER" and lost is not None:
                return report(f"the run ended in the game after the agent lost track: {lost}", **{"class": "advisor"})
            strange += 1
            if strange == 1:
                first = nxt  # the first state no input explained: the repro's evidence
            if lost is None and strange >= LOST_POLLS and nxt["game_state"].get("screen_name") not in PEEK_SCREENS:
                lost = "the game shows a state the agent cannot explain"
                link.log(f"advisor: lost track at decision {len(sh.actions)} (floor {eng['run']['floor']}): {lost}. "
                         "The network follows no further; play on, the run is reported when it ends")
                adv.lost(lost)
                tried = {}
                for _, x, _, _ in open_moves:  # what each move would have left different: the repro's evidence
                    ep = sh.replica.copy()
                    try:
                        ep.act(x)
                        tried[x] = unexplained(ep, first)[:8]
                    except Exception as e:  # noqa: BLE001
                        tried[x] = [f"{type(e).__name__}: {e}"]
                (out / "advisor_lost.json").write_text(json.dumps({
                    "why": lost, "decision": len(sh.actions), "kind": kind, "moves": open_moves,
                    "stay": unexplained(sh.replica, first)[:8], "tried": tried, "actions": sh.actions,
                    "unmasked": {str(k): v for k, v in sh.unmasked.items()}, "game_message": first, "latest_message": nxt,
                    "engine_state": eng}, indent=1) + "\n")

    try:
        diffs, waits = settled_diffs()
    except Exception:
        return report("comparator exception at the run's start", trace=traceback.format_exc())
    if diffs:
        return report("divergence at the run's start", diffs=diffs, waits=waits)
    tr = Translator()
    pending = sh.take_inputs()
    took = None  # the free kill the bridge took at the last decision (its first input's step says so)
    searched = None  # the search at the last decision (its first input's step says so)
    humans: list = []  # the human's moves not yet taken (`advise`)
    # The env's own steps behind the human's last move that the human made too, in one report with it (`with_autos`):
    # how many are left, and the game's message after the last of them.
    auto_made = None
    # Whether the env's own steps behind the human's moves still to take (``humans``) were made by the human as well
    # (a run of cards over END TURN, one report: `advisor.played_run`).
    through = False
    manual_end = bool(job.get("manual_end"))  # a forced END TURN under the human's hand is theirs to click (`hold_step`)
    manual_steps = bool(job.get("manual_steps"))  # and so is every other step the env takes by itself
    manual_claims = bool(job.get("manual_claims"))  # a reward screen's gold and potions too (`hold_claims`)
    # The human's move whose input is the next: (its input, the game's message after it or None, how the env took it).
    human = None
    # The inputs in hand are a human's action's (their own input and the env's auto-steps behind it): whatever goes
    # wrong then is the pause loop's to explain or `lost_run`'s to say, never a report that closes the game (`fail`).
    in_hand = False
    tracked = -1  # the decision the W display was last told of
    # The shadow and the loop's memory as they stood before the human's last move, when that was a room's Proceed or an
    # event's option (the moves that open the map), with before it the same of before the move that preceded it, when
    # that was a card reward's or the shop's wares' ``skip`` (the step back: ``advise``'s `Back` and its
    # ``went_back``); empty otherwise.
    rooms: list[dict] = []

    def room_before() -> dict | None:
        """An entry of ``rooms`` as of now: the shadow (`Shadow.snapshot`), the translator and the trackers, copied."""
        try:
            return {"sh": sh.snapshot(), "tr": copy.deepcopy(tr), "at": len(sh.actions), "hazards": len(hazards),
                    "trackers": copy.deepcopy((tracker, ethereal, soul, *resets)), "recent": copy.deepcopy(recent)}
        except Exception:  # noqa: BLE001 - no copy, no step back: the agent then says it lost track, as before
            return None
    while True:
        i = 0
        while i < len(pending):
            x = pending[i]
            i += 1
            by_human, (human_x, after_human, human_how, note), human = human is not None, human or (None,) * 4, None
            if by_human and x != human_x:
                return fail(f"the env's input {x!r} is not the human's {human_x!r}", input=x)
            kind = sh.replica.kind
            if x not in sh.replica.legal:
                return fail(f"the env's input {x!r} is not legal on the replica", input=x)
            if in_hand and not by_human and humans and through:
                # The human made this step of the env's and went on (the END TURN behind a turn's last playable card,
                # the next turn's cards behind it, in one report: `played_run`): nothing is sent, no message is its.
                by_human, after_human, human_how, note = True, None, "auto", None
            elif in_hand and not by_human and auto_made is not None and not humans:
                # The human made this step of the env's with their own click, in one report (`with_autos`): nothing
                # is sent, and the game's message is the last of these steps'.
                left, made = auto_made
                auto_made = (left - 1, made) if left > 1 else None
                by_human, after_human, human_how, note = True, made if left == 1 else None, "auto", None
            elif in_hand and not by_human:
                chain = claims_ahead(x, i) if manual_claims and not humans else []
                first = hold_claims(chain) if chain else before_auto(x, i >= len(pending))
                # (a reward screen's claim that `hold_claims` left is held only where the claims are the human's:
                # under --auto-pickup the bridge sends it, as the release does)
                if first is None and (manual_end if x == "end" and kind == "COMBAT_TURN"
                                      else manual_steps and (manual_claims or kind != "COMBAT_REWARD")):
                    first = hold_step(x, kind, i >= len(pending))
                if isinstance(first, str):
                    return lost_run(first, input=x)
                if isinstance(first, Onward):
                    # The human made this step and clicked on before the game stood still: the step has no message
                    # of its own, and the clicks behind it are the human's moves to take next (as `advise`'s).
                    humans, auto_made, through = list(first.moves), first.autos, True
                    by_human, after_human, human_how, note = True, None, "auto", None
                elif isinstance(first, tuple):
                    # The human took the first n of the reward screen's claims (`hold_claims`): this step and the
                    # n - 1 behind it are theirs; the message, when there is one, is the last one's.
                    made, n = first
                    if n > 1:
                        auto_made = (n - 1, made)
                    by_human, after_human, human_how, note = True, made if n == 1 else None, "auto", None
                elif first is not None:  # the human made the env's own next step themselves
                    by_human, after_human, human_how, note = True, first, "auto", None
            eng = sh.replica_state()
            h = tracker.check(kind, eng, x)
            hazard_at = {"floor": eng["run"]["floor"], "input": sh.replica.step}
            if h and h not in AFTER_HAZARDS:
                hazards.append({"hazard": h, **hazard_at})
            if full and not by_human and enters_beyond_event(kind, eng, x, msg) and not portal_open(msg):
                floor = msg["game_state"].get("floor")
                msg, waited = hold_for_portal(link, msg, t_run, job.get("fps", 60))
                portal_wait += waited
                if msg is None:
                    return report("the game closed stdin", input=x)
                if "error" in msg:
                    return fail(f"the game refused `wait` during Secret Portal's hold: {msg['error']}", input=x)
                if left_floor(msg, floor):
                    # Not a divergence: someone played on in the game window (classify would call
                    # an Act-3 event room under the gate `secret_portal`).
                    return fail("the game left the map during Secret Portal's hold (a click in the game window?)",
                                input=x, portal_wait=round(portal_wait, 1), **{"class": "manual"})
            held = 0.0
            for r in resets:
                r.observe(msg, getattr(link, "t_recv", None))
                if not by_human and r.pulls(eng, kind, x):
                    msg, more = r.hold(link, msg, job.get("fps", 60), getattr(link, "t_recv", None))
                    held = round(held + more, 2)
                    if msg is None:
                        return report("the game closed stdin", input=x)
                    if "error" in msg:
                        return fail(f"the game refused `wait` while {r.label} waited for the {r.name} pile's {r.things}: "
                                    f"{msg['error']}", input=x)
            try:
                cmd = ethereal.grid_pick(x, eng, msg["game_state"]) or tr.command(x, kind, eng, msg["game_state"], sh.replica.legal)
            except Unsupported as e:
                if not by_human:
                    return fail(f"untranslatable input {x!r}: {e}", input=x)
                cmd = "(click)"  # nothing is sent for the human's input
            except Exception:
                if not by_human:
                    return fail(f"translator exception at {x!r}", input=x, trace=traceback.format_exc())
                cmd = "(click)"
            if job.get("pause") and not by_human and (kind in ("CARD_CHOICE", "CARD_REWARD") or x.startswith("potion")):
                # For a watcher: hold card choice screens (and potions) on screen a moment.
                link.log(f"pausing {job['pause']} s before {cmd!r} at {kind}")
                time.sleep(float(job["pause"]))
            # The replica before a Courier restock: its resync replays the purchase from here.
            courier = (sh.replica.copy(), x) if courier_purchase(kind, eng, x) else None
            # The replica before the pick or skip of a Discovery screen: `discovery_replay` replays the
            # input from here. Only for the env's own action (the env stood at this decision, where
            # the replay sets its stream: after the actions before this one).
            replay = {"pre": sh.replica.copy(), "x": x, "at": len(sh.actions) - 1, "before": eng} \
                if h == "discovery" and discovery_closes(x) and sh.replica.step == action_start else None
            # The replica before an input of a fight: `tail_cut_resync` replays the input from here
            # when it ends the fight and the states then differ.
            tail = {"pre": sh.replica.copy(), "x": x, "at": len(sh.actions) - 1} \
                if sh.actions and eng["room"]["phase"] == "COMBAT" and not basically_dead(eng) else None
            soul.before(eng, msg, getattr(link, "t_recv", None))
            shown = msg.get("game_state")  # the game's state the command (or the click) was made at
            if by_human:
                # The human's click: nothing to send. The game's message after it is here already; the first of two
                # clicks reported as one state has none (``unseen``: nothing to compare until the second's).
                unseen = after_human is None
                msg = msg if unseen else after_human
            else:
                unseen = False
                if cmd == "return" and kind == "COMBAT_REWARD" and mod.get("version", 1) >= REWARD_CANCEL_MOD_VERSION:
                    # A reward screen with the game's cancel button and no Proceed (a relic's: Orrery's cards bought
                    # in a shop, Cauldron's potions, Tiny House's rewards). CommunicationMod knows no cancel there;
                    # the bridge mod adds it from version 25 on (RewardCancel.java; a local addition, 2026-12-05: the
                    # network's run on seed 5T stopped at Orrery, "the game refused 'return'"), listed while the
                    # game shows the button: waited for a moment, the screen may still be opening.
                    for _ in range(CANCEL_WAITS):
                        cmds = set(msg.get("available_commands") or [])
                        if cmds & CANCEL_COMMANDS or "wait" not in cmds:
                            break
                        link.send(f"wait {POLL_FRAMES}")
                        nxt = link.recv()
                        if nxt is None:
                            return report("the game closed stdin", input=x, command=cmd)
                        if "error" in nxt or "game_state" not in nxt:
                            break
                        msg = nxt
                    shown = msg.get("game_state")
                link.send(cmd)
                msg = link.recv()
                if msg is None:
                    return report("the game closed stdin", input=x, command=cmd)
            refused = None
            if in_hand and "error" in msg:
                # The bridge's own step refused under the human's hand (they clicked it first and the game was busy
                # with it): the game's state says whether it is where the step leads.
                refused = msg["error"]
                msg = state_message()
                if msg is None:
                    return report("the game closed stdin", input=x, command=cmd)
            sh.replica.act(x)
            if h in AFTER_HAZARDS:
                # Known only once the input has run: the Darkling group died in that turn.
                h = h if tracker.confirm(h, sh.replica_state()) else None
                if h:
                    hazards.append({"hazard": h, **hazard_at})
                    link.log(f"hazard {h} at input {hazard_at['input']}: the fight ended in the "
                             "monsters' turn with a half-dead Darkling's turn queued")
            ended = sh.replica_state()
            if tail is not None and not basically_dead(ended):
                tail = None  # the fight goes on: nothing was cut
            if replay is not None:
                replay["trackers"] = (dict(vars(soul)), dict(vars(ethereal)))  # before the input's end
            soul.after(eng, ended)
            stale = ethereal_end(ethereal, eng, ended, sh.replica.step, hazards, link)
            if replay is not None:
                replay["stale"] = stale  # that end's hazard: a replay's end replaces it
            tip = full and at_tip(msg) and sh.replica.kind != "TERMINAL"
            if tip:
                # The engine went through Calling Bell's tip inside the input (TIP_GOT_IT).
                link.log(f"Calling Bell's tip after {cmd!r}: clicking its button")
                msg = dismiss_tip(link, msg, proceed_again=x == "confirm")
                if msg is None:
                    return report("the game closed stdin", input=x, command=cmd)
            rebuilds, courier_failed, soul_failed, replay_failed, tail_failed = sh.rebuilds, None, None, None, None
            # Under the human's hand the last input of an action that goes on settles for a few polls only: what then
            # differs is a click already made, which the pause loop explains.
            last = i >= len(pending) and sh.replica.kind != "TERMINAL"
            try:
                tr.after(kind, sh.replica_state(), sh.replica.kind)
                diffs, waits = ([], 0) if unseen else \
                    settled_diffs(h, courier, replay, tail, hand=(HAND_WAITS if last else LOST_POLLS) if in_hand else 0)
            except Exception:
                return fail(f"comparator exception after {x!r}", input=x, command=cmd, trace=traceback.format_exc())
            if replay_failed is not None and diffs:
                link.log(f"discovery replay at input {sh.replica.step}: {replay_failed}: no resync")
            if tail_failed is not None and diffs:
                link.log(f"tail cut at input {sh.replica.step}: {tail_failed}: no resync")
            step = {"i": sh.replica.step, "kind": kind, "input": x, "command": cmd,
                    "next": sh.replica.kind, "hash": sh.replica.hash, "waits": waits}
            if tip:
                step["tip"] = True
            if by_human:
                # "own" (the network's own action), "masked" or "copy" (`advisor.moves`), "auto" (the env's auto-step,
                # clicked before the bridge sent it).
                step["human"] = human_how
                if unseen:
                    step["unseen"] = True  # the first of two clicks reported as one state: nothing was compared
            if refused is not None:
                step["refused"] = True
            if in_hand and diffs:
                step["unsettled"] = True  # (the pause loop's to explain, or the agent lost track)
            if held:
                step["soul_hold"] = held
            if took is not None:
                step["free_kill_taken"] = {"chosen": took["chosen"], "took": took["took"]}
                took = None
            if searched is not None:
                step["search"] = searched
                searched = None
            steps.write(json.dumps(step) + "\n")
            if recent is not None:
                try:  # (the log panel is for reading: never the run's problem)
                    recent.command(cmd, shown, note)
                    if not unseen:
                        recent.state(msg)
                    if recent.changed:
                        adv.rooms(recent.rows(_floor_wins(wtrack)))
                except Exception:  # noqa: BLE001
                    link.log("log panel off: " + traceback.format_exc())
                    recent = None
            if "error" in msg:
                return fail(f"the game refused {cmd!r}: {msg['error']}", input=x, command=cmd, diffs=diffs)
            if diffs and in_hand and last:
                diffs = []  # (`advise` reads the message against the replica itself)
            if diffs:
                soul_only = soul_failed and all(d.startswith("card cost") for d in diffs)
                why = f"divergence: The Courier's restock not resynced: {courier_failed}" if courier_failed else \
                    f"divergence: a soul race not repaired: {soul_failed}" if soul_only else \
                    f"the game refused the bridge's own step {cmd!r} ({refused}) and shows another state" if refused else \
                    "divergence"
                return fail(why, input=x, command=cmd, diffs=diffs, waits=waits,
                            **({"replay": replay_failed} if replay_failed is not None else {}),
                            **({"tail_cut": tail_failed} if tail_failed is not None else {}))
            if sh.rebuilds != rebuilds:
                # A Courier resync, a Discovery replay or a tail cut rebuilt the env: the inputs past the replica's
                # are the new env's.
                pending, i = sh.take_inputs(), 0
        # The env (the policy's view) and the replica must be the same game: after a resync with
        # the env ahead, an env input that drew the stream would make them differ.
        apart = [n for n, v in sh.env_rng().items() if list(v) != sh.replica_state()["rng"][n]]
        eu, ru = sh.env.unseeded(), sh.replica.unseeded()
        if (eu["count"], eu["overrides"]) != (ru["count"], ru["overrides"]):
            apart.append("logicUnseeded")  # the Courier's draws and overrides (a resync's rebuild of the env)
        if apart:
            return fail("the env's RNG streams differ from the replica's (an env input past a resync drew them)",
                        streams=apart)
        if in_hand and sh.done and sh.replica.kind != "TERMINAL":
            # The env's own end (a cap, the stall rule) while the game goes on: no result that would close the game.
            return lost_run("the env ended its episode by a rule of its own (a cap or the stall rule) while the game goes on")
        if sh.replica.kind == "TERMINAL" or sh.done:
            st = sh.replica_state()
            result = {"ok": True,
                      "outcome": sh.replica.outcome if sh.replica.kind == "TERMINAL" else "TRUNCATED",
                      "decisions": len(sh.actions), "inputs": sh.replica.step,
                      "floor": st["run"]["floor"], "hp": st["player"]["hp"], "predicted": predicted,
                      "hazards": hazards, "resyncs": sh.resyncs}
            if sh.character != "ironclad":
                result["character"] = sh.character
            if taker is not None:
                result["free_kills_taken"] = taker.finish(sh)
            if full:
                result.update(act=st["run"]["act"], portal_wait=round(portal_wait, 1), mod=mod.get("version", 1),
                              portal_open=bool(mod.get("portal_open")))
            if final_act:
                from .shadow import heart_killed

                result.update(final_act=True, keys=_keys_held(st),
                              heart_killed=result["outcome"] == "VICTORY" and heart_killed(st))
            return result
        if wtrack is not None and tracked != len(sh.actions):
            point = wtrack.decision(sh)  # (a map selection screen's W, a turn start's V; reads the shadow only, never raises)
            tracked = len(sh.actions)  # (once a decision: the key pressed while the agent thought comes back here)
            if point is not None and point.get("kind") == "map" and recent is not None and adv is not None:
                try:  # (the floor just left has its win probability now: the log panel tells it)
                    adv.rooms(recent.rows(_floor_wins(wtrack)))
                except Exception:  # noqa: BLE001 - the log panel is for reading: never the run's problem
                    link.log("log panel off: " + traceback.format_exc())
                    recent = None
        if adv is not None:
            if not humans:
                got = advise()
                if isinstance(got, Back):
                    # The human closed the map their Proceed had opened and stands in the room again (or at the screen
                    # the map was opened over): the shadow, the translator and the trackers are those of before that
                    # step, and the loop goes on from there (the steps' records stay in steps.ndjson, with this one
                    # behind them).
                    undone, room = sh.replica.step, got.room
                    moves_back = len(sh.actions) - room["at"]
                    try:
                        sh.restore(room["sh"])
                    except Exception as e:  # noqa: BLE001 - the env's replay refused: nothing changed
                        return lost_run("the room was entered again after its Proceed, and the simulator could not be "
                                        f"taken back there ({type(e).__name__}: {e})")
                    tr = room["tr"]
                    for obj, was in zip((tracker, ethereal, soul, *resets), room["trackers"]):
                        vars(obj).clear()
                        vars(obj).update(vars(was))
                    del hazards[room["hazards"]:]
                    if recent is not None and room["recent"] is not None:
                        try:  # (the log panel is for reading: never the run's problem)
                            vars(recent).clear()
                            vars(recent).update(vars(room["recent"]))
                            adv.rooms(recent.rows(_floor_wins(wtrack)))
                        except Exception:  # noqa: BLE001
                            link.log("log panel off: " + traceback.format_exc())
                            recent = None
                    steps.write(json.dumps({"i": undone, "kind": "MAP", "input": "back", "command": "(click)",
                                            "next": sh.replica.kind, "hash": sh.replica.hash, "waits": 0, "human": "back",
                                            "moves": moves_back}) + "\n")
                    link.log(f"advisor: back in the room at decision {len(sh.actions)} (floor "
                             f"{sh.replica_state()['run']['floor']}): the map "
                             + (f"opened over its {sh.replica.kind} screen" if moves_back != 1 else "its last option opened"
                                if sh.replica.kind in ("EVENT", "NEOW") else "its Proceed opened")
                             + " was closed again: followed")
                    msg, pending, humans, auto_made, human, rooms = got.msg, [], [], None, None, []
                    continue
                if isinstance(got, dict):
                    return got
                humans = list(got or [])
            if humans:  # the human's move: the action's own input is theirs, already played in the game
                a, masked, x, after, override, note = humans.pop(0)
                human = (x, after, "copy" if override else "masked" if masked else "own", note)
                if not in_hand:
                    (out / "human").touch()  # (launch: a run a human plays takes a human's time)
                in_hand = True
                if x == "confirm" or sh.replica.kind in ("EVENT", "NEOW"):
                    # A room's Proceed (the reward screen's, the shop's, a done campfire's: the engine's map decision
                    # before its map is up; any other confirm is kept as before: the game shows none of those again),
                    # or an event's option, which may be the one that leaves it for the map.
                    was = room_before()  # (with the moment before the ``skip`` that came right before it)
                    rooms = [] if was is None else [r for r in rooms if r["at"] + 1 == was["at"]] + [was]
                elif x == "skip" and sh.replica.kind in ("CARD_REWARD", "SHOP"):
                    was = room_before()
                    rooms = [] if was is None else [was]
                else:
                    rooms = []
                action_start = sh.replica.step
                sh.step(a, masked, x if override else None)
                pending = sh.take_inputs()
                continue
        in_hand, rooms = False, []
        n_rec = len(player.records) if player is not None else 0
        thought = time.monotonic()
        # A Match and Keep pick the env shows for the human's sake (`Shadow.match_rule`): the network never learned one,
        # so autoplay flips the rule's card, the input the release's env applies by itself.
        a = sh.rule_pick()
        a = choose(sh) if a is None else a
        if adv is not None and time.monotonic() - thought > THOUGHT:
            # The key pressed while the agent thought (a search's seconds): the decision is the human's, not this action's.
            now = state_message()
            if now is None:
                return report("the game closed stdin or left the run")
            if not autoplay(now):
                if taker is not None and taker.last(sh) is not None:
                    taker.taken.pop()
                msg, pending = now, []
                continue
        took = taker.last(sh) if taker is not None else None
        if player is not None and len(player.records) > n_rec and player.records[-1].get("searched"):
            r = player.records[-1]
            searched = {"s": round(r["seconds"], 4), "changed": bool(r["changed"])}
        if took is not None:
            from .estimate import recoverable
            from .hud import Labeler

            try:  # the game's names (env copies); a label must never stop the bridge
                label = Labeler(sh.env, sh.replica.kind, msg.get("game_state") or {})
                names = (label(took["chosen"]), label(a))
            except BaseException as e:  # noqa: BLE001 - a panic too
                if not recoverable(e):
                    raise
                names = (f"action {took['chosen']}", f"action {a}")
            who = "search" if player is not None and player.records and player.records[-1].get("searched") else "network"
            link.log(f"free kill: the {who} chose {names[0]}; the bridge plays {names[1]} "
                     f"(floor {took['floor']}, turn {took['turn']}, decision {took['decision']})")
        if hud is not None:
            hud.decision(sh, msg, a, took["chosen"] if took is not None else None,
                         search=player.hud() if player is not None else None)
        action_start = sh.replica.step  # the replica has applied every input so far
        sh.step(a)
        pending = sh.take_inputs()


def _keys_held(st: dict) -> list[str]:
    """The keys the run holds (a canonical state's ``run.final_act``)."""
    fa = st["run"].get("final_act") or {}
    return [k for k in ("ruby", "emerald", "sapphire") if fa.get(f"has_{k}_key")]


# The cards whose end-of-turn trigger queues ExhaustAllEtherealAction (J:cards/red/GhostlyArmor.java:
# 37-39, J:cards/red/Entrench.java:35-37); every ethereal card queues its own ExhaustSpecificCardAction
# (J:cards/AbstractCard.java:2682-2686, Clumsy's override alike).
EXHAUST_ALL_ETHEREAL = frozenset({"Ghostly Armor", "Entrench"})


class EtherealOrder:
    """R-ETHEREAL's narrow tolerance (the user's decision, 2026-10-07): at the end of the turn the
    real game runs the hand's ``triggerOnEndOfPlayerTurn`` in an unseeded shuffle's order
    (J:actions/common/DiscardAtEndOfTurnAction.java), the engine left to right, so when the hand
    holds two or more distinct cards (id and upgrades) whose trigger exhausts (an ethereal card, or
    Ghostly Armor and Entrench, which queue ExhaustAllEtherealAction; with the cards drawn during
    the end of the turn, `triggers`), the exhaust pile can come out in another order. From such an
    end of turn (an input after which the action manager's turn moved, whatever its kind: ``end``, a
    card that ends it early, Time Warp, or the choice of Nilry's Codex, which the end of the turn
    opens before its discard) to the end of the combat (`active`), the exhaust pile and a grid of
    its cards (Exhume's) compare as multisets (`compare.compare`'s ``exhaust_any_order``), and a
    grid pick there goes to the card that the engine's card maps to (`exhaust_map`: by id, upgrades
    and cost, in order of occurrence, then by id and upgrades; the game's index by its uuid).
    Strict everywhere else; a difference while active is classed ``ethereal_tolerance``."""

    def __init__(self) -> None:
        self.active = False

    @staticmethod
    def triggers(eng: dict, after: dict | None = None) -> int:
        """The distinct cards (id, upgrades) whose end-of-turn trigger exhausts: those in ``eng``'s
        hand and, given ``after`` (the state after the input that ended the turn), those the input
        added to the exhaust pile, so a card drawn during the end of the turn counts. The end-of-turn
        triggers run before DiscardAtEndOfTurnAction (J:rooms/AbstractRoom.java:415-417): in
        bridge_1791504415 Combust's HP loss under Centennial Puzzle drew two Dazed to Ascender's
        Bane, the one ethereal card in hand at the decision. The piles compare by card, not by
        ordinal: every state numbers its cards afresh (docs/contracts/canonical_state.md §5.1)."""
        def keys(state: dict, ordinals) -> list[tuple]:
            cards = state["cards"]
            return [(cards[o]["id"], cards[o]["times_upgraded"]) for o in ordinals
                    if cards[o]["is_ethereal"] or cards[o]["id"] in EXHAUST_ALL_ETHEREAL]

        found = set(keys(eng, eng["player"]["hand"]))
        if after is not None:
            found |= set(Counter(keys(after, after["player"].get("exhaust") or []))
                         - Counter(keys(eng, eng["player"].get("exhaust") or [])))
        return len(found)

    @classmethod
    def shuffled(cls, before: dict, after: dict) -> bool:
        """Whether the input that took the engine from state ``before`` to ``after`` ended a turn in
        combat with two or more distinct exhausting cards (`triggers`), so the game's discard could
        exhaust them in another order. Any input can end the turn, so its kind is not checked:
        Nilry's Codex queues its choice from the end-of-turn relics, ahead of the discard
        (J:relics/NilrysCodex.java:20-23; J:actions/GameActionManager.java:187-189, 411-413 run
        before J:rooms/AbstractRoom.java:415-417 queues the discard), so ``end`` stops at the
        choice and the pick or skip runs the discard (bridge_1791506808)."""
        return before["room"]["phase"] == "COMBAT" and after["room"]["phase"] == "COMBAT" \
            and after["am"]["turn"] != before["am"]["turn"] and cls.triggers(before, after) >= 2

    def update(self, before: dict, after: dict) -> bool:
        """After an input took the engine from state ``before`` to ``after``: whether the tolerance
        turned on there (`active`; it ends with the combat)."""
        if after["room"]["phase"] != "COMBAT":
            self.active = False
            return False
        if self.active or not self.shuffled(before, after):
            return False
        self.active = True
        return True

    def grid_pick(self, inp: str, eng: dict, gs: dict) -> str | None:
        """The command for grid pick ``inp`` on a grid of exhaust pile cards while `active`: the
        game's index of the card the engine's maps to; None when the tolerance does not apply."""
        from .compare import grid_cards
        from .translate import Unsupported

        if not self.active or not inp.startswith("pick grid "):
            return None
        exhaust = list(eng["player"]["exhaust"])
        target = grid_cards(eng)
        if not target or not set(target) <= set(exhaust):
            return None
        game_pile = (gs.get("combat_state") or {}).get("exhaust_pile") or []
        to_game = exhaust_map(eng["cards"], exhaust, game_pile)
        o = target[int(inp.split()[2])]
        card = game_pile[to_game[exhaust.index(o)]]
        uuids = [c.get("uuid") for c in (gs.get("screen_state") or {}).get("cards") or []]
        if card.get("uuid") not in uuids:
            raise Unsupported(f"{inp!r}: the game's exhaust pile card {card.get('id')} is not on its grid")
        return f"choose {uuids.index(card['uuid'])}"


def ethereal_end(ethereal: EtherealOrder, before: dict, after: dict, step: int, hazards: list[dict], link) -> dict | None:
    """``ethereal``'s `EtherealOrder.update` after the input that took the engine from state
    ``before`` to ``after`` (the replica then at input ``step``): when the tolerance turned on there,
    its hazard (``ethereal_order``) appended to ``hazards``, logged on ``link`` and returned; else None."""
    if not ethereal.update(before, after):
        return None
    hazard = {"hazard": "ethereal_order", "floor": before["run"]["floor"], "input": step}
    hazards.append(hazard)
    link.log(f"the end of the turn at input {step} held {EtherealOrder.triggers(before, after)} distinct "
             "exhausting cards: the exhaust pile compares in any order until the combat ends")
    return hazard


def exhaust_map(cards: list[dict], exhaust: list[int], game_pile: list[dict]) -> list[int]:
    """The game's exhaust pile index of each engine exhaust pile card (``exhaust``: ordinals into
    ``cards``): matched by id, upgrades and cost (the game's ``cost`` is ``costForTurn``), equal
    cards in their order of occurrence; an engine card left without such a match then takes the
    first game card left with its id and upgrades. A cost can differ where nothing else does
    (`compare` checks no cost): in bridge_1791764319 Nilry's Codex's Havoc, chosen at the end of a
    turn under Corruption and drawn in that end of turn by Dark Embrace, had its soul's
    ``clearPowers`` land after the draw in the engine (R-FX's turn-start release) and before it in
    the game (the effect's 1.5 s, then the flight, J:vfx/cardManip/ShowCardAndAddToDrawPileEffect.
    java:114-123, J:cards/Soul.java:214-219; the draw waits while a soul flies, the discard's too,
    J:actions/common/DrawCardAction.java:73), so the turn-start draw's ``onCardDrawOrDiscard``
    made Corruption's discount permanent in the engine only (J:characters/AbstractPlayer.java:
    1539-1545; cost 0 against 1 once exhausted)."""
    from .translate import Unsupported

    out: list[int | None] = [None] * len(exhaust)
    taken = [False] * len(game_pile)
    for with_cost in (True, False):
        free: dict[tuple, list[int]] = {}
        for j, c in enumerate(game_pile):
            if not taken[j]:
                free.setdefault((c["id"], c["upgrades"]) + ((c.get("cost"),) if with_cost else ()), []).append(j)
        for i, o in enumerate(exhaust):
            if out[i] is None:
                c = cards[o]
                js = free.get((c["id"], c["times_upgraded"]) + ((c["cost_for_turn"],) if with_cost else ()))
                if js:
                    out[i] = j = js.pop(0)
                    taken[j] = True
    for i, o in enumerate(exhaust):
        if out[i] is None:
            c = cards[o]
            key = (c["id"], c["times_upgraded"], c["cost_for_turn"])
            raise Unsupported(f"the engine's exhaust pile card {key} has no match in the game's")
    return out


# The end-of-turn sequence's actions (R-FX's `player_turn_over`, crates/sts-engine/src/actions/
# game_action_manager.rs): `AbstractRoom.endTurn()`'s anonymous action and the EndTurnAction it
# queues (J:rooms/AbstractRoom.java:435-447), as the canonical state names them.
END_TURN_ACTIONS = frozenset({"rooms.AbstractRoom$1", "actions.common.EndTurnAction"})

# The cost fields of a card record (canonical_state.md §5.3), in `Shadow.set_card_cost`'s order.
COST_FIELDS = ("cost", "cost_for_turn", "is_cost_modified", "is_cost_modified_for_turn")

# The combat piles: the canonical state's ``player`` list and CommunicationMod's ``combat_state`` key.
PILES = (("hand", "hand"), ("draw", "draw_pile"), ("discard", "discard_pile"), ("exhaust", "exhaust_pile"))

# A visual-only soul's timer: `ShowCardAndAddToDrawPileEffect` and `ShowCardAndAddToDiscardEffect`
# send their soul after 1.5 s (J:vfx/cardManip/ShowCardAndAddToDrawPileEffect.java:23, 114-123;
# ShowCardAndAddToDiscardEffect.java:20, 84-89), and a soul whose card has left its pile resets it
# in its first update (J:cards/Soul.java:183-226, 239-260). `SoulRace` lets the game run this long
# after the input that created the effect was sent (the game's playtime) before it trusts an equal
# cost on a card the race can still change: the timer, the frames from the command to the effect
# and to the soul's first update, and a margin.
SOUL_SETTLE = 2.0


def turn_ending(eng: dict) -> bool:
    """Whether the engine's state ``eng`` is past the player's turn: End Turn pressed
    (``end_turn_queued``, ``is_ending_turn``; Nilry's Codex's choice opens there, before
    `AbstractRoom.endTurn()` queues the discard: J:actions/GameActionManager.java:187-189, 411-413),
    the end-of-turn sequence queued (`END_TURN_ACTIONS`) or ``turn_has_ended`` (through the monster
    turn to the start-of-turn block). R-FX's `player_turn_over`, widened to the start of the end of
    the turn."""
    p, am = eng["player"], eng.get("am") or {}
    if p.get("end_turn_queued") or p.get("is_ending_turn") or am.get("turn_has_ended"):
        return True
    return any((a or {}).get("class") in END_TURN_ACTIONS for a in am.get("actions") or [])


def card_uuids(msg: dict | None) -> set[str]:
    """The uuids of the game's combat cards in CommunicationMod's message ``msg`` (its piles and
    limbo; empty out of combat)."""
    cs = ((msg or {}).get("game_state") or {}).get("combat_state") or {}
    return {c["uuid"] for _, key in PILES + (("limbo", "limbo"),) for c in cs.get(key) or []
            if c.get("uuid") is not None}


def _clock(msg: dict | None, received: float | None = None) -> tuple[float | None, float]:
    """The game's playtime now (the bridge mod's in ``msg``, plus the wall clock since the message
    was ``received``: the game runs on meanwhile; None without the mod's) and the wall clock."""
    now = time.monotonic()
    pt = ((msg or {}).get("game_state") or {}).get("playtime")
    if not isinstance(pt, (int, float)):
        return None, now
    return float(pt) + (now - received if received is not None else 0.0), now


class SoulRace:
    """The soul race (hazard ``soul_race``; DESIGN §4.7, R-FX's end-of-turn draw release): a card
    that `ShowCardAndAddToDrawPileEffect` or `ShowCardAndAddToDiscardEffect` adds after the
    player's turn is over (Nilry's Codex's pick; a monster's status) is in its pile at once, and the
    effect's visual-only soul resets it (``clearPowers``: ``costForTurn = cost``,
    ``isCostModifiedForTurn`` false) once its 1.5 s are up, wherever the card is by then
    (`SOUL_SETTLE`). Whether that lands before or after a draw of the card in the same end of turn
    (Dark Embrace's, Evolve's) or at the next turn start is a real-time race in the game; the engine
    takes the soul first (R-FX releases the effect before such a draw and before the turn-start
    draw). Under Corruption the game's other side shows on a drawn skill when the soul lands after
    the turn-start draw's last card (each card drawn runs ``onCardDrawOrDiscard``, which makes the
    discount permanent on a skill whose turn cost is not 0: J:characters/AbstractPlayer.java:
    1539-1545, 1897-1904): Corruption's discount (``costForTurn`` 0), then the soul's reset, so the
    game's card costs its ``cost`` for the turn where the engine's costs 0. That needs the whole end
    of the turn, the monster turn and the turn-start draw inside the soul's 1.5 s;
    bridge_1791764319's Codex Havoc (7.8 s from the pick to the report) took the soul first, and a
    late soul there would most likely have fallen in the gap below.

    **The window** (`before`, `after`): the game's cards at the last decision of the player's turn
    (`known`, by CommunicationMod's uuids), from the input that ends the turn (``end``, or any input
    after which the turn moved or is ending: `turn_ending`) to the comparison after the input that
    reaches the next turn start. Its cards are those with a uuid the game had not shown (`window`):
    the effects' cards and any other card the end of the turn created (Dead Branch's, into the hand),
    which the rule below never matches: the race changes only a card whose turn cost moved since it
    was added, and a card added to the hand gets its turn cost on both sides alike (under Corruption
    `ShowCardAndAddToHandEffect` sets it, J:vfx/cardManip/ShowCardAndAddToHandEffect.java:42-43;
    such a skill only makes `unsettled` wait).

    **The rule** (`differences`, `soul_race_repair`): only the comparator found nothing
    (`compare.compare`, which checks no cost), a window card's ``costForTurn`` (CommunicationMod's
    ``cost``) differs from the engine card's at the same place (the hand, the draw and discard piles,
    the exhaust pile unless `EtherealOrder` compares it in any order), and the soul's reset explains
    it: the game's value is the engine card's ``cost``. Then the replica and the env take the game's
    card (`Shadow.set_card_cost`: ``cost`` kept, ``costForTurn`` the game's, ``isCostModified`` kept,
    ``isCostModifiedForTurn`` false; nothing else, no RNG stream), the hazard is recorded with the
    floor, the input, the card, the engine's cost fields, the game's ``costForTurn`` (the one cost
    CommunicationMod reports) and the fields adopted, and logged, and the comparison goes on exact. A
    window card's cost the reset does not explain, an env past the replica's decision (an
    auto-applied input) or any other difference: no repair, the stop as before (class ``soul_race``
    when only cards' costs differ). While a window card the race can still change (an engine
    ``costForTurn`` other than its ``cost``) is younger than `SOUL_SETTLE`, the comparison waits for
    the game's frames (`unsettled`): the soul may land after CommunicationMod's report.

    **Not covered:** the game's soul landing after the card's draw (at the end of the turn or the
    turn start) but before the turn-start draw's last card, which then makes Corruption's discount
    permanent (``cost`` 0 for the combat in the game, 1 in the engine) with ``costForTurn`` 0 on
    both sides: nothing shows until a reset of the card's turn cost (its exhaust or discard), past
    the window; Exhume's grid matches such a card by id and upgrades (`exhaust_map`). Since 2026-11-18
    the comparison's card costs (`compare.card_costs`: the hand and the draw pile) show such a card once
    its turn cost is reset and it is back in the draw pile or the hand: a ``card_cost`` stop there, where
    it was silent before. The fake game
    never races (it reports the engine's own card), so only its ``soul_last`` option shows the
    hazard there."""

    def __init__(self) -> None:
        self.known: set[str] | None = None  # the game's card uuids at the last decision of the player's turn
        self.open = False  # the last input ran in the end of the turn (the window)
        self.sent: tuple[float | None, float] | None = None  # the clocks when the window's last input was sent
        self._next: tuple[float | None, float] | None = None

    def before(self, eng: dict, msg: dict, received: float | None = None) -> None:
        """Before the engine input at state ``eng`` goes to the game (``msg``: the game's message
        there, ``received`` on the wall clock): a decision of the player's turn sets the window's
        baseline (`known`); the clocks are the send's."""
        if eng["room"]["phase"] != "COMBAT":
            self.known, self.open, self.sent = None, False, None
        elif not turn_ending(eng):
            self.known, self.open, self.sent = card_uuids(msg), False, None
        self._next = _clock(msg, received)

    def after(self, before: dict, after: dict) -> None:
        """After the input took the engine from ``before`` to ``after``: the window is open when the
        input ran in the end of the turn (the turn moved, or the state is still past the player's
        turn: a choice inside the end of the turn), until the next input's `before`."""
        self.open = self.known is not None and after["room"]["phase"] == "COMBAT" and \
            (after["am"]["turn"] != before["am"]["turn"] or turn_ending(after))
        if self.open:
            self.sent = self._next
        else:
            self.known, self.sent = (self.known if after["room"]["phase"] == "COMBAT" else None), None

    def window(self, eng: dict, msg: dict, exhaust_any_order: bool = False) -> list[tuple[str, int, dict, dict]]:
        """The window's cards in the game's message ``msg``: ``(pile, index, game card, engine
        card)`` for each card whose uuid is not `known`, at the same place in the engine's state
        ``eng`` (the comparator found the piles equal by id and upgrades; the exhaust pile is left
        out while it compares in any order)."""
        if not self.open:
            return []
        cs = (msg.get("game_state") or {}).get("combat_state") or {}
        out = []
        for pile, key in PILES:
            if pile == "exhaust" and exhaust_any_order:
                continue
            ours = eng["player"].get(pile) or []
            for j, c in enumerate(cs.get(key) or []):
                if c.get("uuid") is None or c["uuid"] in self.known or j >= len(ours):
                    continue
                card = eng["cards"][ours[j]]
                if (card["id"], card["times_upgraded"]) == (c["id"], c["upgrades"]):
                    out.append((pile, j, c, card))
        return out

    def differences(self, eng: dict, msg: dict, exhaust_any_order: bool = False) -> list[dict]:
        """The window's cards whose ``costForTurn`` differs between the engine's state ``eng`` and
        the game's message ``msg``: the place, the card, the engine's cost fields (`COST_FIELDS`),
        the game's ``costForTurn`` and the repair, the cost fields the soul's reset gives (None when
        it does not give the game's value)."""
        out = []
        for pile, j, c, card in self.window(eng, msg, exhaust_any_order):
            if c["cost"] == card["cost_for_turn"]:
                continue
            ours = [card[f] for f in COST_FIELDS]
            fix = [card["cost"], c["cost"], card["is_cost_modified"], False] if c["cost"] == card["cost"] else None
            out.append({"pile": pile, "index": j, "id": card["id"], "upgrades": card["times_upgraded"],
                        "engine": ours, "game_cost_for_turn": c["cost"], "repair": fix})
        return out

    def unsettled(self, eng: dict, msg: dict, exhaust_any_order: bool = False) -> bool:
        """Whether a window card the race can still change (the engine's ``costForTurn`` other than
        its ``cost``) is younger than `SOUL_SETTLE`, by the game's playtime since the window's last
        input was sent (the wall clock without the bridge mod's playtime)."""
        if self.sent is None or not any(card["cost_for_turn"] != card["cost"]
                                        for *_, card in self.window(eng, msg, exhaust_any_order)):
            return False
        pt, wall = _clock(msg)
        since = pt - self.sent[0] if pt is not None and self.sent[0] is not None else wall - self.sent[1]
        return since < SOUL_SETTLE


def soul_race_text(d: dict) -> str:
    """A `SoulRace.differences` entry as the comparator's differences read."""
    return (f"card cost ({d['pile']} {d['index']}, {d['id']}+{d['upgrades']}): engine costForTurn "
            f"{d['engine'][1]} (cost {d['engine'][0]}) != game {d['game_cost_for_turn']}")


# The bounded number of ``wait`` commands one `PileResets.hold` sends (each asks for the frames left).
DISCARD_HOLD_WAITS = 8

# How long after a card is first seen in the game's discard pile its soul may still land (`PileResets`): a soul
# flies at most its 1.5 s back-up timer after a stutter of at most 0.12 s (J:cards/Soul.java:30-32, 183-200, 347-350),
# and a card `ShowCardAndAddToDiscardEffect` adds (Slimed; a full hand's overflow from Infernal Blade or Dead Branch;
# a Discovery potion's pick) sits in the pile 1.5 s before its visual-only soul starts
# (J:vfx/cardManip/ShowCardAndAddToDiscardEffect.java:20, 33, 47, 83-89): about 3.12 s, and a margin. (Not
# `SOUL_SETTLE`, which counts from an input's send.) The clock's bound, for a bridge mod older than `SOULS_MOD_VERSION`.
DISCARD_SETTLE = 3.5

# With the bridge mod's report of the souls (`SOULS_MOD_VERSION`): the frames of each ``wait`` while a discard-pile
# card's soul is pending (at 60 fps; as many seconds at another frame cap), and the most playtime one hold waits (the
# slowest landing is ~3.12 s: a `ShowCardAndAddToDiscardEffect` card with FAST_MODE off).
SOULS_POLL_FRAMES = 6
SOULS_HOLD_MAX = 5.0

# How long after a card is first seen in the game's exhaust pile its ExhaustCardEffect may still reset it (`PileResets`):
# the effect's 1.0 s, not shortened by FAST_MODE (J:vfx/cardManip/ExhaustCardEffect.java:14-17, 35-42), and a margin.
# The clock's bound, for a bridge mod older than `EXHAUST_MOD_VERSION`.
EXHAUST_SETTLE = 1.5


class PileResets:
    """A card taken out of a pile while the game's reset of it is still pending (hazard class ``card_cost``; the user,
    2026-11-18): the game ends some card movements on its frames and resets the card then, wherever it lies; the engine
    ends them at once. Two of them meet an effect that sets the card's turn cost as it takes it from the pile, so the
    late reset gives the card its full cost back in the game where the engine keeps the effect's cost. One instance per
    pile (``pile``):

    - **``discard``: Liquid Memories** (bridge_1794977851). A card played moves to the discard pile at once and its soul
      carries it there in flight (`CardGroup.moveToDiscardPile`, J:cards/CardGroup.java:884-890; `Soul.discard`,
      J:cards/Soul.java:66-83); a soul whose card has left the pile ends in its next update and runs ``clearPowers()``
      on the card wherever it now lies (J:cards/Soul.java:183-260; ``costForTurn = cost``, J:cards/AbstractCard.java:
      2522-2530, 3076-3079). Liquid Memories takes a card from the discard pile at cost 0 for the turn
      (J:actions/common/BetterDiscardPileToHandAction.java:47-66, 88-102); the engine (R-SOUL) lands souls at once. A
      soul flies at most ~1.62 s; a card `ShowCardAndAddToDiscardEffect` adds sits in the pile 1.5 s before its soul
      starts (`DISCARD_SETTLE`, 3.5 s). Of the 34 Liquid Memories uses in the recorded real runs, one picked a card
      played under ~1.3 s before.
    - **``exhaust``: Exhume under Corruption** (the review of b486; DEVIATIONS §1 class 7's residual). A card exhausted
      moves to the exhaust pile at once and an `ExhaustCardEffect` runs for 1.0 s (not shortened by FAST_MODE), whose
      end runs ``resetAttributes()`` on the card wherever it lies (J:vfx/cardManip/ExhaustCardEffect.java:13-17, 35-42);
      Exhume under Corruption sets a skill's turn cost to 0 as it takes it (J:actions/unique/ExhumeAction.java:37-48,
      and its grid's pick); the engine (R-FX) ends the effect at the decision boundary. **The reset matters only for a
      skill whose cost for the combat is above 0:** Corruption's application sets every skill's cost for the combat to 0
      in the hand and the three piles (J:actions/common/ApplyPowerAction.java:49-73), and its `onCardDraw` sets a drawn
      skill's turn cost alone (a skill added to the hand later is zeroed by `onCardDrawOrDiscard`,
      J:characters/AbstractPlayer.java:1539-1545, J:vfx/cardManip/ShowCardAndAddToHandEffect.java:37-44), so the reset
      to its cost usually leaves it at 0. **Under Snecko Eye or the Snecko's Confusion it does not:** Confusion (priority
      0, before Corruption) sets a drawn card's cost and turn cost to `cardRandomRng.random(3)`
      (J:powers/ConfusionPower.java:31-36), Corruption then its turn cost alone, so about 3 in 4 skills drawn keep a
      cost of 1-3 for the combat, which the late reset gives back after Exhume (and a few others: a full hand's overflow
      to the discard pile, Havoc's Corruption from limbo). Of the 154 Exhume picks in the recorded real runs, 25 took a
      skill under Corruption and two within 1.0 s of its exhaust (True Grit+ at 0.12 s, Intimidate at 0.18 s), both
      harmless (cost 0 after the pick: no Snecko); of 64 fake-game seeds of pi3c7w, 10 exhumed under Corruption, every
      skill at cost 0 for the combat. The hold takes every Exhume under Corruption (narrowing it to a skill of cost
      above 0 was judged not worth it: holds of about a second). **Not covered:** Exhume autoplayed (Distilled Chaos,
      Mayhem) on a one-card pile whose effect is pending. The clock's bound `EXHAUST_SETTLE` (1.5 s).

    **The hold** (`pulls`, `hold`): the bridge follows the game; it takes the engine's side of the race by waiting.
    Before an input that takes a card from the pile (`pulls`: Liquid Memories in a fight with cards in the discard
    pile; under Corruption, Exhume's play or the pick on its grid of the exhaust pile), the game runs (``wait``) until
    no card of the pile has its reset pending. **With the bridge mod's report** (``selfsts.souls``: the combat cards
    whose soul has not landed or whose card effect has not ended, `pending`: from version `SOULS_MOD_VERSION` for the
    discard pile, `EXHAUST_MOD_VERSION` for the exhaust pile, which needs ExhaustCardEffect's cards) it waits in steps
    of `SOULS_POLL_FRAMES` until no card of the pile is listed (usually a fraction of a second; at most
    `SOULS_HOLD_MAX`). **Without it** it waits by the clock: until each card of the pile was first seen there at least
    the pile's bound ago by the game's playtime (the wall clock without the bridge mod's). A card is seen (`observe`)
    in the game's message at the decisions before the bridge's inputs, stamped with that message's playtime, so its
    time is at or after its arrival in the pile; a card that left and came back within one input is seen anew, as is
    every card above a change in the pile's order. The hold errs long. After `DISCARD_HOLD_WAITS` waits the input goes
    anyway. The step records the seconds held (``soul_hold``).

    **When the hold falls short:** the taken card's cost in the hand is the comparison's own (`compare.card_costs`,
    every comparison: class ``card_cost`` at the input). No repair: with the hold the race should not happen.

    Headbutt's pick, the shuffle of the discard pile into the draw pile and Exhume without Corruption also take cards
    out of a pile while a reset may be pending, but nothing changes those cards' turn cost before the reset, so it
    changes nothing there."""

    # Per pile: the label, the message's key, what takes the card, the reset's thing (one, many) and its verb, and why.
    WHAT = {"discard": ("Liquid Memories", "discard_pile", "the potion", "soul", "souls", "land",
                        "a soul resets its card's cost for the turn if the potion takes the card first"),
            "exhaust": ("Exhume", "exhaust_pile", "Exhume", "exhaust effect", "exhaust effects", "end",
                        "an exhaust effect resets its card's cost for the turn if Exhume takes the card first")}

    def __init__(self, pile: str = "discard") -> None:
        if pile not in self.WHAT:
            raise ValueError(f"no such pile: {pile!r}")
        self.name = pile
        self.label, self.key, self.goes, self.thing, self.things, self.verb, self.why = self.WHAT[pile]
        self.settle = DISCARD_SETTLE if pile == "discard" else EXHAUST_SETTLE
        self.mod_version = SOULS_MOD_VERSION if pile == "discard" else EXHAUST_MOD_VERSION
        self.pile: list[str] = []  # the game's pile at the last `observe`, bottom first (uuids)
        self.seen: dict[str, tuple[float | None, float]] = {}  # uuid -> the clocks it was first seen in the pile

    def observe(self, msg: dict, received: float | None = None) -> None:
        """Stamps the cards of the game's pile with the message's clocks (its playtime, the wall clock ``received``)
        unless they hold the place they held at the last `observe` below every change: the pile grows at its top, so a
        card under the first change was there all along and keeps its stamp."""
        cs = (msg.get("game_state") or {}).get("combat_state") or {}
        pt = (msg.get("game_state") or {}).get("playtime")
        now = (float(pt) if isinstance(pt, (int, float)) else None, received if received is not None else time.monotonic())
        pile = [c["uuid"] for c in cs.get(self.key) or [] if c.get("uuid") is not None]
        same = 0
        while same < min(len(pile), len(self.pile)) and pile[same] == self.pile[same]:
            same += 1
        self.seen = {u: self.seen[u] if j < same else now for j, u in enumerate(pile)}
        self.pile = pile

    def pending(self, msg: dict) -> set[str] | None:
        """The uuids of the game's pile cards whose reset the bridge mod reports pending (``selfsts.souls``, from the
        pile's mod version on) and can matter (`soul_bound`: not an unplayable card's), or None without the report."""
        gs = msg.get("game_state") or {}
        mod = gs.get("selfsts") or {}
        souls = mod.get("souls")
        if not isinstance(souls, list) or mod.get("version", 1) < self.mod_version:
            return None
        cs = gs.get("combat_state") or {}
        return soul_bound(gs) & {c.get("uuid") for c in cs.get(self.key) or []}

    def pulls(self, eng: dict, kind: str, x: str) -> bool:
        """Whether the engine input ``x`` at decision ``kind`` and state ``eng`` takes a card from the pile with an effect
        a pending reset would undo: Liquid Memories in a fight with cards in the discard pile (``potion SLOT tn``); under
        Corruption, Exhume's play (``play I ...``: one card in the pile is taken at once) or a pick on the grid of the
        exhaust pile (Exhume's)."""
        if eng["room"]["phase"] != "COMBAT":
            return False
        p, tok = eng["player"], x.split()
        if self.name == "discard":
            if tok[0] != "potion" or not p.get("discard"):
                return False
            pots, slot = p.get("potions") or [], int(tok[1])
            return slot < len(pots) and (pots[slot] or {}).get("id") == "LiquidMemories"
        if not p.get("exhaust") or not any(q.get("id") == "Corruption" for q in p.get("powers") or []):
            return False
        if tok[0] == "play":
            hand, i = p.get("hand") or [], int(tok[1])
            return i < len(hand) and eng["cards"][hand[i]]["id"] == "Exhume"
        if kind == "GRID_SELECT" and x.startswith("pick grid "):
            from .compare import grid_cards

            grid = grid_cards(eng) or []
            return bool(grid) and set(grid) <= set(p["exhaust"])
        return False

    def left(self, msg: dict, received: float | None = None) -> float:
        """The seconds until the youngest card of the pile was seen the pile's bound ago (0 when none is younger), by the
        game's playtime now (`_clock`) when both clocks have it, else by the wall clock."""
        pt, wall = _clock(msg, received)
        ages = [pt - s[0] if pt is not None and s[0] is not None else wall - s[1] for s in self.seen.values()]
        return max([self.settle - a for a in ages] + [0.0])

    def hold(self, link, msg: dict, fps: int, received: float | None = None) -> tuple[dict | None, float]:
        """Waits (``wait``) until no pile card's reset is `pending` (at most `SOULS_HOLD_MAX` of the game's playtime) or,
        without the bridge mod's report, until `left` is 0 (at most `DISCARD_HOLD_WAITS` commands); returns the game's
        last message (None: the game closed stdin; one with ``error``: the game refused ``wait``) and the seconds of the
        hold (0.0 when there was nothing to wait for)."""
        if self.pending(msg) is not None:
            return self._hold_souls(link, msg, fps, received)
        return self._hold_clock(link, msg, fps, received)

    def _hold_clock(self, link, msg: dict, fps: int, received: float | None) -> tuple[dict | None, float]:
        """`hold` by the clock (`left`), without the bridge mod's report."""
        need = self.left(msg, received)
        if need <= 0:
            return msg, 0.0
        version = ((msg.get("game_state") or {}).get("selfsts") or {}).get("version", 1)
        why = f"its report of the {self.things} is off (the game's log says why)" if version >= self.mod_version else \
            f"its version {self.mod_version} reports the {self.things} themselves: java/bridge-mod/build.sh"
        link.log(f"{self.label}: holding {need:.2f} s for the {self.name} pile's {self.things} to {self.verb}, by the clock "
                 f"({self.why}; the bridge mod is version {version}: {why})")
        t0 = _clock(msg, received)
        for _ in range(DISCARD_HOLD_WAITS):
            link.send(f"wait {max(2, math.ceil(need * fps) + 1)}")
            msg = link.recv()
            if msg is None or "error" in msg:
                return msg, 0.0
            received = getattr(link, "t_recv", None)
            self.observe(msg, received)
            need = self.left(msg, received)
            if need <= 0:
                break
        t1 = _clock(msg, received)
        return msg, round(t1[0] - t0[0] if t0[0] is not None and t1[0] is not None else t1[1] - t0[1], 2)

    def _hold_souls(self, link, msg: dict, fps: int, received: float | None) -> tuple[dict | None, float]:
        """`hold` on the bridge mod's report (`pending`); the clock's (`_hold_clock`) from there if the report goes
        away mid-hold (the mod's report off after an error)."""
        waiting = self.pending(msg)
        if not waiting:
            return msg, 0.0
        link.log(f"{self.label}: waiting for the {self.things} of {len(waiting)} {self.name}-pile card(s) to {self.verb} "
                 f"(the bridge mod's report: {self.why})")
        t0 = _clock(msg, received)
        frames = max(2, round(SOULS_POLL_FRAMES * fps / 60))
        held = 0.0
        for _ in range(2 * math.ceil(SOULS_HOLD_MAX * fps / frames)):  # (a game whose playtime stands still)
            link.send(f"wait {frames}")
            msg = link.recv()
            if msg is None or "error" in msg:
                return msg, 0.0
            received = getattr(link, "t_recv", None)
            self.observe(msg, received)
            t1 = _clock(msg, received)
            held = t1[0] - t0[0] if t0[0] is not None and t1[0] is not None else t1[1] - t0[1]
            waiting = self.pending(msg)
            if waiting is None:
                msg, more = self._hold_clock(link, msg, fps, received)
                return msg, round(held + more, 2)
            if not waiting:
                break
            if held >= SOULS_HOLD_MAX:
                link.log(f"{self.label}: {len(waiting)} {self.name}-pile {self.thing}(s) still pending after {held:.1f} s: "
                         f"{self.goes} goes now")
                break
        else:
            link.log(f"{self.label}: {len(waiting)} {self.name}-pile {self.thing}(s) still pending after "
                     f"{2 * math.ceil(SOULS_HOLD_MAX * fps / frames)} waits ({held:.1f} s of playtime): {self.goes} goes now")
        return msg, round(held, 2)


def soul_race_repair(sh, found: list[dict], hazards: list[dict], floor: int, link) -> str | None:
    """`SoulRace`'s repair of the differences ``found`` (`SoulRace.differences`): each card takes
    the soul's reset (`Shadow.set_card_cost`, the replica and the env), recorded in ``hazards``
    (``soul_race``: the floor, the input, the card and its place, the engine's cost fields
    (`COST_FIELDS`), the game's ``costForTurn`` and the fields ``adopted``) and on ``link``. None when it repaired; else why not (a difference the reset does not
    explain, or the env past the replica's decision), changing nothing."""
    if any(d["repair"] is None for d in found):
        return "a window card's cost is not the soul's reset"
    if len(sh.inputs) != sh.replica.step:
        return f"the env applied {len(sh.inputs) - sh.replica.step} inputs past the replica's"
    for d in found:
        sh.set_card_cost(d["pile"], d["index"], *d["repair"])
        hazards.append({"hazard": "soul_race", "floor": floor, "input": sh.replica.step,
                        "card": {"id": d["id"], "upgrades": d["upgrades"], "pile": d["pile"], "index": d["index"]},
                        "engine": d["engine"], "game_cost_for_turn": d["game_cost_for_turn"],
                        "adopted": d["repair"]})
        link.log(f"hazard soul_race at input {sh.replica.step}: {d['id']} ({d['pile']} {d['index']}) costs "
                 f"{d['game_cost_for_turn']} for the turn in the game, {d['engine'][1]} in the engine (the game's "
                 f"soul landed after the card's draw): the engine takes cost {d['repair'][0]}, costForTurn "
                 f"{d['repair'][1]}, isCostModifiedForTurn false")
    return None


# The RNG stream each frame-time hazard moves in the real game (DEVIATIONS §5; DESIGN V20;
# `darkling_queue`: DEVIATIONS §1 class 8).
HAZARD_STREAMS = {"discovery": frozenset({"cardRandomRng"}), "curse_preview": frozenset({"cardRng"}),
                  "darkling_queue": frozenset({"aiRng"})}

# The hazards `HazardTracker.confirm` decides after the input has run.
AFTER_HAZARDS = frozenset({"darkling_queue"})

# The hazards after which the game's stream may be behind the engine's: the engine (R-DEATH) runs
# every queued half-dead Darkling turn of a dead group, the real game drops the one in progress
# when the death timer expires (DEVIATIONS §1 class 8), so it can have drawn fewer.
BEHIND_HAZARDS = frozenset({"darkling_queue"})

# How many draws apart a hazard's resync may find the two streams (`xs128_ahead`'s ``limit``):
# a Discovery screen draws without bound, a Darkling group's cut turns 0-2 measured (one or a few
# RollMoves, each at least one draw), so a wider gap there is no such cut.
HAZARD_LIMITS = {"darkling_queue": 8}


def resync_streams(sh, eng: dict, game_rng: dict, streams: list[str], hazard: str | None, link) -> bool:
    """The resync after a frame-time ``hazard`` (`HAZARD_STREAMS`): the replica and the env take
    the game's ``streams`` (`Shadow.set_rng`) when each game stream is reachable from the
    engine's by `xs128_ahead` (ahead; or, after a `BEHIND_HAZARDS` hazard, behind: the engine's
    reachable from the game's), within the hazard's `HAZARD_LIMITS`, and each resync is logged in
    ``sh.resyncs`` (``class``: the hazard;
    ``draws``: how far the game is ahead, negative when behind). False, changing nothing, when a
    stream is not reachable."""
    dist = {}
    limit = HAZARD_LIMITS.get(hazard, 10_000)
    for n in streams:
        ahead = xs128_ahead(eng["rng"][n], game_rng[n], limit)
        if ahead is None and hazard in BEHIND_HAZARDS:
            behind = xs128_ahead(game_rng[n], eng["rng"][n], limit)
            ahead = None if behind is None else -behind
        dist[n] = ahead
    if any(v is None for v in dist.values()):
        return False
    for name in streams:
        s0, s1, counter = game_rng[name]
        sh.resyncs.append({
            "class": hazard, "stream": name, "floor": eng["run"]["floor"], "input": sh.replica.step,
            "engine": eng["rng"][name], "game": [s0, s1, counter], "draws": dist[name],
            # Env inputs past the replica's ran on the old stream: the check after the step (env
            # against replica) catches one that drew it.
            "env_ahead": len(sh.inputs) - sh.replica.step,
        })
        d = dist[name]
        where = f"{d} draws ahead in the game" if d >= 0 else f"{-d} draws behind in the game"
        link.log(f"resync {name} ({hazard}) at input {sh.replica.step}: {where}")
        sh.set_rng(name, s0, s1, counter)
    return True


# How far from the counters' gap `discovery_replay` looks for the game's offset: the two differ only
# by the redraws of repeated cards (a set draws until it holds three distinct cards), a few draws
# at most.
REPLAY_SPAN = 16


def discovery_closes(x: str) -> bool:
    """Whether engine input ``x`` at a Discovery screen closes it (a pick or the skip), after which
    the game's DiscoveryAction runs on and generates; a potion's discard there leaves the screen up."""
    return x == "skip" or x.startswith("pick choice ")


def replay_wanted(diffs: list[str]) -> bool:
    """Whether ``diffs`` after a Discovery screen's pick or skip are `discovery_replay`'s case: ``cardRandomRng`` is the
    one stream that differs, whatever differs with it. **Tried first, every time** (the user, 2026-11-18): before, a
    drifted stream alone was resynced after the input (`resync_streams`) and only a drift with other differences was
    replayed, so a use of the drifted stream inside the input that the comparator does not see stayed wrong (the card
    Ink Bottle drew inside the pick under Snecko Eye's Confusion, its cost from the drifted stream: bridge_1795015045,
    floor 39 silently, floor 45 its desync). The replay at the game's offset gives the engine the game's exact state;
    when no offset does, a stream alone is still resynced as before."""
    streams = [d.split()[1].rstrip(":") for d in diffs if d.startswith("rng ")]
    return streams == ["cardRandomRng"]


def discovery_replay(sh, pre, x: str, at: int, game_rng: dict, differs, link) -> str | None:
    """The replay of a Discovery screen's pick or skip ``x`` with the game's stream offset, for a
    drifted ``cardRandomRng`` that was drawn again inside the input (the Discovery card under Dead
    Branch: the card exhausts after its action and Dead Branch draws from the drifted stream; seed
    1XR78NT3GVKA5, floor 35), which no resync after the input can repair.

    The game's DiscoveryAction generates a set at every frame after the pick, the engine two more
    (DESIGN V20), and only the screen's first set is ever used: the others are draws thrown away.
    So an engine that throws away the same number of draws before its own two sets draws, for
    those two and for everything after them, exactly what the game drew for its last two sets and
    after: on copies of ``pre`` (the replica before ``x``) the stream is moved on by ``d`` draws
    and ``x`` applied, for ``d`` around the gap of the two counters after the original step (the
    gap itself, then one less, one more, ... within `REPLAY_SPAN`: ``d`` differs from the gap only
    by redraws of repeated cards), until a copy equals the game's message in full (``differs(ep)``
    empty: the decision, the choice count where `compare.compare` checks one, every compared field
    and every stream). Then the replica becomes that copy and the env is rebuilt with the same set
    of the stream before the input's action (``at``: the agent actions taken before it;
    `Shadow.rebuild_env`), so the policy's view and the inputs past the replica's are the replayed
    game's. Logged in ``sh.resyncs`` (``class`` ``discovery``, ``draws`` the counters' gap,
    ``replayed``, ``ahead`` the offset found, ``set`` the stream set before the input, ``[s0, s1,
    counter]``) and on ``link``. ``ahead`` is an offset that gives the game's exact state, not
    always the game's own burn: the two sets thrown away leave no trace, so several offsets can give
    that state (on bridge_1794855630's pick a burn of 24 is found at 25, the replica's hash the game's).

    What keeps it from hiding another divergence: the caller tries it only after the pick or skip
    of a DiscoveryAction's screen (`HazardTracker`'s ``discovery``, `discovery_closes`) that was
    the env's own action, and only when ``cardRandomRng`` is the one stream that differs
    (`replay_wanted`); here the game's stream must be the engine's own further on (reachable from
    the stream before the input, its counter past the engine's); the one thing changed is where
    that stream stands before the input; and nothing is adopted short of a full match. Returns
    None when it resynced, else why not, changing nothing: the caller's divergence then stands
    with its original differences.

    An engine panic on a copy (PyO3's ``PanicException``, a ``BaseException``) skips that offset;
    one in the rebuild fails the replay. A copy that ends the run other than in VICTORY (a death)
    skips it too: `compare.compare` checks the screen alone there, so any offset would match."""
    name = "cardRandomRng"
    before = json.loads(pre.state_json())["rng"][name]
    eng = sh.replica_state()
    engine, game = eng["rng"][name], game_rng[name]
    gap = game[2] - engine[2]
    if gap <= 0:
        return f"the game's {name} is not past the engine's (counters {game[2]} and {engine[2]})"
    total = xs128_ahead(before, game)
    if total is None:
        return f"the game's {name} is not the engine's stream further on"
    found, tried = None, 0
    for d in [gap] + [gap + s * j for j in range(1, REPLAY_SPAN + 1) for s in (-1, 1)]:
        if not 1 <= d <= total:
            continue
        ep = pre.copy()
        stream = xs128_step(before, d)
        ep.set_rng(name, *stream)
        try:
            ep.act(x)
        except BaseException as e:  # PanicException too (docs)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            continue
        if ep.kind == "TERMINAL" and ep.outcome != "VICTORY":
            continue  # nothing but the screen compared (docs)
        tried += 1
        if not differs(ep):
            found = (d, stream, ep)
            break
    if found is None:
        return (f"no offset of {name} within {REPLAY_SPAN} draws of the counters' gap ({gap}) gives the game's "
                f"state ({tried} tried)")
    d, stream, ep = found
    # The env's set goes before the input's action, in the sets' order (`Shadow.sets`, the mirrors).
    k = sum(1 for r in sh.rng_sets if r[0] <= at)
    sh.rng_sets.insert(k, (at, name, *stream))
    replica, sh.replica = sh.replica, ep  # rebuild_env checks the inputs the replica applied
    why = None
    try:
        env = sh.rebuild_env(sh.unseeded_overrides)
        rng = json.loads(ep.state_json())["rng"]
        if len(env.inputs()) == ep.step and any(list(v) != rng[n] for n, v in env.rng().items()):
            why = "the rebuilt env's streams are not the replayed replica's"
    except BaseException as e:  # PanicException too
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        why = f"the env's rebuild failed: {type(e).__name__}: {e}"
    if why is not None:
        sh.replica = replica
        del sh.rng_sets[k]
        return f"{why} (offset {d})"
    sh.use_env(env, sh.unseeded_overrides)
    sh.resyncs.append({
        "class": "discovery", "stream": name, "floor": eng["run"]["floor"], "input": ep.step,
        "engine": engine, "game": game, "draws": gap, "replayed": True, "ahead": d, "tried": tried,
        "set": list(stream), "env_ahead": len(sh.inputs) - ep.step,
    })
    link.log(f"resync {name} (discovery) at input {ep.step}: {gap} draws ahead in the game and drawn again inside "
             f"the input; the input replayed with the stream {d} draws on gives the game's state (the env replayed "
             f"{len(sh.actions)} actions)")
    return None


def replay_trackers(replay: dict, now: dict, step: int, soul: SoulRace, ethereal: EtherealOrder,
                    hazards: list[dict], link) -> None:
    """After an accepted `discovery_replay` of the input ``replay`` describes (`_play`'s:
    ``before`` the state before the input, ``trackers`` `SoulRace`'s and `EtherealOrder`'s
    attributes before the input's end, ``stale`` the ``ethereal_order`` hazard that end appended
    or None), the trackers are put back as they stood and told of the replayed end instead (``now``:
    the replayed replica, at input ``step``): the stale hazard dropped from ``hazards``, the
    replayed end's appended and logged (`ethereal_end`). A pick can end the turn (the Discovery
    card as the turn's 12th card under Time Eater's Time Warp: J:actions/utility/UseCardAction.java:
    85-92, J:powers/TimeWarpPower.java:44-51), so either end can turn the exhaust pile's tolerance
    on where the other does not."""
    vars(soul).update(replay["trackers"][0])
    vars(ethereal).update(replay["trackers"][1])
    if replay["stale"] is not None:
        hazards.remove(replay["stale"])
    soul.after(replay["before"], now)
    ethereal_end(ethereal, replay["before"], now, step, hazards, link)


# How many cuts of a fight end's tail `tail_cut_resync` tries: the action manager's updates behind
# the kill (24 in bridge_1794871073's Reaper kill of two Spikers under Charon's Ashes).
TAIL_CUT_SPAN = 512


def basically_dead(state: dict) -> bool:
    """``MonsterGroup.areMonstersBasicallyDead`` of a canonical state with monsters: every monster
    is dying or escaping (J:monsters/MonsterGroup.java). From the input that makes it true the
    real game's death and escape timers run against the action queue (`tail_cut_resync`)."""
    mons = state.get("monsters") or []
    return bool(mons) and all(m.get("is_dying") or m.get("is_escaping") or m.get("escaped") for m in mons)


def tail_cut_resync(sh, pre, x: str, at: int, diffs: list[str], differs, link) -> str | None:
    """The resync after an input ``x`` that ended a fight (`basically_dead` after it and not
    before) and left the engine's state other than the game's (``diffs``), for the real game's cut
    of the queue behind the kill (docs/DEVIATIONS.md §1 class 2).

    Once every monster is dying the game's death timers (1.0 s each under FAST_MODE,
    J:monsters/AbstractMonster.java:1122-1126) run against the actions still queued: the Thorns
    hits on the attacker, the card's ``UseCardAction`` and what its exhaust queues, Reaper's
    ``HealAction`` (`clearPostCombatActions` keeps those). When a timer expires first,
    ``endBattle``'s ``actionManager.clear()`` drops the rest (:1031-1035,
    J:rooms/AbstractRoom.java:489), at a point that depends on the frame rate. The engine keeps no
    timer and drains the queue before the deaths finalise (R-DEATH), which is the game at 60 fps
    for a short tail and not for a long one: in bridge_1794871073 (seed 1TYTA8L2B09DP, floor 39)
    Reaper killed two Spikers under Charon's Ashes, the tail ran about 1.15 s, and the game ended
    the fight without the heal (HP 123 for the engine's 137).

    On copies of ``pre`` (the replica before ``x``) the cut is armed for ``k`` = 0, 1, ... calls of
    the action manager's ``update()`` behind the kill (`EngineEpisode.set_tail_cut`) and ``x``
    applied, until a copy's tail drains before its cut (the tail's length; at most
    `TAIL_CUT_SPAN`). The copies that equal the game's message in full (``differs(ep)`` empty: the
    decision, every compared field and every stream) are the game's cut as far as it can be told
    apart; the replica becomes the last of them (the longest tail that gives the game's state)
    and the env is rebuilt with the cut armed before the action ``at`` that ended the fight
    (``sh.cut_sets``; `Shadow.rebuild_env`), so the policy's view and the inputs past the
    replica's are the cut game's. Logged in ``sh.resyncs`` (``class`` ``tail_cut``, ``stream``
    None, ``updates`` the cut adopted, ``cuts`` the first and the last that match and ``matches``
    how many do (one range when it is their span), ``tail`` the tail's length (the calls to the
    manager's idleness: the last few change no state), ``hp`` the engine's and the game's,
    ``diffs`` the differences that led here) and on ``link``. The cut is recorded by its agent
    action, which holds one fight end (an action whose automatic steps ended a second fight would
    spend the cut on the first: `Shadow.rebuild_env` cannot tell).

    What keeps it from hiding another divergence: it is tried only after the input that ended a
    fight; every candidate is the engine's own play of that input, less a suffix of the queue
    behind the kill, which is what the game's expired timer leaves; and nothing is adopted short
    of a full match. What it can hide: an action in that queue the game never had (each resync is
    in the result's ``resyncs`` to be read). Returns None when it resynced, else why not, changing
    nothing: the caller's divergence then stands with its original differences.

    An engine panic on a copy (PyO3's ``PanicException``, a ``BaseException``) skips that cut; one
    in the rebuild fails the resync. A copy that ends the run other than in VICTORY (a death in
    the tail) is skipped too: `compare.compare` checks the screen alone there."""
    engine = sh.replica_state()
    found, tail = [], None
    for k in range(TAIL_CUT_SPAN + 1):
        ep = pre.copy()
        ep.set_tail_cut(k)
        try:
            ep.act(x)
        except BaseException as e:  # PanicException too (docs)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            continue
        cut = ep.tail_cut()
        if cut["left"] is not None or not cut["cut"]:
            # No fight end under the cut (a death in the tail: still armed), or the tail drained
            # first: the copy is the replica's own step, and so is every longer cut's.
            tail = k
            break
        if ep.kind == "TERMINAL" and ep.outcome != "VICTORY":
            continue  # nothing but the screen compared (docs)
        if not differs(ep):
            found.append((k, ep))
    length = f"{tail} updates" if tail is not None else f"over {TAIL_CUT_SPAN} updates"
    if not found:
        return f"no cut of the queue behind the kill ({length}) gives the game's state"
    k, ep = found[-1]
    cut = (at, k)
    sh.cut_sets.append(cut)
    replica, sh.replica = sh.replica, ep  # rebuild_env checks the inputs the replica applied
    try:
        env = sh.rebuild_env(sh.unseeded_overrides)
    except BaseException as e:  # PanicException too
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        sh.replica = replica
        sh.cut_sets.remove(cut)
        return f"the env's rebuild with the cut after {k} updates failed: {type(e).__name__}: {e}"
    sh.use_env(env, sh.unseeded_overrides)
    st = json.loads(ep.state_json())
    hp = [engine["player"]["hp"], st["player"]["hp"]]
    sh.resyncs.append({
        "class": "tail_cut", "stream": None, "floor": st["run"]["floor"], "input": ep.step,
        "updates": k, "cuts": [found[0][0], k], "matches": len(found), "tail": tail, "hp": hp, "diffs": list(diffs),
        "env_ahead": len(sh.inputs) - ep.step,
    })
    link.log(f"resync tail cut at input {ep.step}: the game ended the fight with the queue behind the kill cut "
             f"(its death timer ran out first): cuts {found[0][0]}-{k} of its {length} give the game's state "
             f"(hp {hp[1]}, the engine's {hp[0]}); the env replayed {len(sh.actions)} actions with the cut")
    return None


def courier_purchase(kind: str, eng: dict, x: str) -> bool:
    """Whether engine input ``x`` at decision ``kind`` (state ``eng``) buys a colored card under
    The Courier: the shop screen's ``opt i`` on a slot of ``coloredCards``, which the real game
    restocks through ``getCardFromPool(rollRarity(), type, false)``, an unseeded
    ``MathUtils.random`` pick (DESIGN §4.12 R-COURIER; a colorless slot's restock is seeded)."""
    if kind != "SHOP" or eng["ui"].get("screen") != "SHOP" or not x.startswith("opt "):
        return False
    if not any(r["id"] == "The Courier" for r in eng["player"]["relics"]):
        return False
    return int(x.split()[1]) < len((eng["ui"].get("shop") or {}).get("colored_cards") or [])


def courier_resync(sh, pre, x: str, differs, link) -> str | None:
    """The resync after a Courier restock (`courier_purchase` ``x``) that differs from the
    game's: the engine draws the restocked card's index on its seeded ``logic_unseeded``, the
    real game on the unseeded ``MathUtils.random``, which no seed reproduces; the rarity, price
    and upgrade come from seeded streams and match. On copies of ``pre`` (the replica before
    ``x``), each value ``k`` of the purchase's one draw (``0..=range``, the replica's
    ``unseeded()``) is set as an override and ``x`` applied, until a copy's state equals the game's
    (``differs(ep)`` empty). Then the replica becomes that copy and the env, which ran past the
    purchase, is rebuilt with the override (`Shadow.rebuild_env`); the resync is logged in
    ``sh.resyncs`` (``class`` ``courier``, ``stream`` ``logicUnseeded``, ``draw``, ``range``, the
    engine's and the game's ``k`` and cards) and on ``link``. Returns None when it resynced, else
    why not (the purchase did not draw exactly once, no single ``k`` matches, or the env's rebuild
    failed), changing nothing; the caller's report says it (``why``).

    An engine panic on a copy (PyO3's ``PanicException``, a ``BaseException``: ``EngineEpisode.act``
    has no ``catch_unwind``; an override is always in range here, so none is expected) skips that
    ``k``; one in the rebuild fails the resync."""
    n0 = pre.unseeded()["count"]
    u = sh.replica.unseeded()
    if u["count"] != n0 + 1 or u["last_range"] is None:
        why = f"{x!r} made {u['count'] - n0} unseeded draws, not one"
        link.log(f"courier: {why}: no resync")
        return why
    slot = int(x.split()[1])

    def restocked(ep) -> list:
        st = json.loads(ep.state_json())
        c = st["cards"][st["ui"]["shop"]["colored_cards"][slot]]
        return [c["id"], c["times_upgraded"]]

    found, engine_k = [], None
    for k in range(u["last_range"] + 1):
        ep = pre.copy()
        ep.set_unseeded_overrides(sh.unseeded_overrides + [(n0, k)])
        try:
            ep.act(x)
        except BaseException as e:  # PanicException too (docs)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            link.log(f"courier: {x!r} with draw {n0} = {k} failed on the engine: {type(e).__name__}: {e}")
            continue
        if ep.hash == sh.replica.hash:
            engine_k = k
        elif not differs(ep):
            found.append((k, ep))
    if len(found) != 1:
        why = f"no single value of draw {n0} (0..={u['last_range']}) restocks the game's card ({len(found)} match)"
        link.log(f"courier: {why}: no resync")
        return why
    k, ep = found[0]
    overrides = sh.unseeded_overrides + [(n0, k)]
    replica, sh.replica = sh.replica, ep  # rebuild_env checks the inputs the replica applied
    try:
        env = sh.rebuild_env(overrides)
    except BaseException as e:  # PanicException too
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        sh.replica = replica
        why = f"the env's rebuild with draw {n0} = {k} failed: {type(e).__name__}: {e}"
        link.log(f"courier: {why}: no resync")
        return why
    sh.use_env(env, overrides)
    st = json.loads(ep.state_json())
    entry = {
        "class": "courier", "stream": "logicUnseeded", "floor": st["run"]["floor"], "input": ep.step,
        "draw": n0, "range": u["last_range"], "engine": engine_k, "game": k,
        "card": {"engine": restocked(replica), "game": restocked(ep)},
        "env_ahead": len(sh.inputs) - ep.step,
    }
    sh.resyncs.append(entry)
    link.log(f"resync courier at input {ep.step}: The Courier restocked {entry['card']['game'][0]} in the game, "
             f"{entry['card']['engine'][0]} in the engine (draw {n0}: {k} of 0..{u['last_range']}, the engine's "
             f"{engine_k}); the env replayed {len(sh.actions)} actions with the game's draw")
    return None


_M64 = (1 << 64) - 1


def xs128_ahead(engine: list[int], game: list[int], limit: int = 10_000) -> int | None:
    """How many generator steps the game's stream ``[s0, s1, counter]`` is ahead of the engine's
    (RandomXS128.nextLong: every draw of the game's Random is one step), or None when its counter
    is behind or its state is not reachable within ``limit`` steps."""
    if game[2] < engine[2]:
        return None
    a, b = engine[0] & _M64, engine[1] & _M64
    want = (game[0] & _M64, game[1] & _M64)
    for n in range(limit + 1):
        if (a, b) == want:
            return n
        s1, s0 = a, b
        s1 ^= (s1 << 23) & _M64
        a, b = s0, (s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26)) & _M64
    return None


def xs128_step(state: list[int], n: int) -> list[int]:
    """Stream ``[s0, s1, counter]`` after ``n`` more draws (RandomXS128.nextLong, as `xs128_ahead`
    steps it; signed 64-bit words, the counter ``n`` higher)."""
    a, b = state[0] & _M64, state[1] & _M64
    for _ in range(n):
        s1, s0 = a, b
        s1 ^= (s1 << 23) & _M64
        a, b = s0, (s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26)) & _M64
    return [v - (1 << 64) if v >> 63 else v for v in (a, b)] + [state[2] + n]


def rng_only(diffs: list[str], allowed: frozenset[str]) -> list[str]:
    """The streams of ``diffs`` when every difference is an RNG stream in ``allowed``, else []."""
    names = []
    for d in diffs:
        if not d.startswith("rng "):
            return []
        name = d.split()[1].rstrip(":")
        if name not in allowed:
            return []
        names.append(name)
    return names


# The CARD_CHOICE actions that generate their offer once, in their first call, and draw nothing
# per frame after the pick (J:actions/unique/CodexAction.java:24-26; J:actions/utility/
# ChooseOneColorless.java:23-24; the Watcher's Foreign Influence, J:actions/watcher/ForeignInfluenceAction.java:25-27,
# a skippable ``customCombatOpen`` like the Codex's), unlike DiscoveryAction (J:actions/unique/DiscoveryAction.java:
# 38-43): no frame-time hazard (`HazardTracker`). Engine class names (the state's ``am.current``).
ONCE_CHOICES = frozenset({"actions.unique.CodexAction", "actions.utility.ChooseOneColorless",
                          "actions.watcher.ForeignInfluenceAction"})


# Curse ids in the Ironclad's scope (a transform grid previewing one draws cardRng per 0.1 s).
CURSES = {"AscendersBane", "Clumsy", "CurseOfTheBell", "Decay", "Doubt", "Injury", "Necronomicurse",
          "Normality", "Pain", "Parasite", "Pride", "Regret", "Shame", "Writhe"}


class HazardTracker:
    """The inputs after which the real game's RNG use depends on frame time (DEVIATIONS §5, §1
    class 8):
    - ``discovery``: any input at a Discovery screen (DiscoveryAction regenerates its choices on
      every update, 16 times at 60 fps against 3 at the engine's tick; ``cardRandomRng``,
      reseeded at the next floor). Not the screens of `ONCE_CHOICES` (Nilry's Codex, Toolbox, Foreign Influence),
      which generate once, on the first call: bridge_1791764319's 66 Codex choices all matched
      ``cardRandomRng`` with no resync. The stream alone is resynced after the input
      (`resync_streams`); when the pick or skip drew it again before the next decision (Dead
      Branch after the Discovery card) the input is replayed with the stream moved on
      (`discovery_replay`);
    - ``curse_preview``: the pick of a curse in a transform grid, which brings up its confirm
      step, and that step's ``confirm`` (the preview redraws from ``cardRng`` every 0.1 s while
      shown). At the confirm step the grid's selection is already cleared (the game moves the
      card to its preview), so the pick is remembered;
    - ``darkling_queue``: the end of the turn (``end``) in a fight of Darklings alone, when the
      fight then ends in the monsters' turn (`confirm`): the group may have died to retaliation
      (Thorns, Flame Barrier) with a half-dead Darkling's turn still queued, which the engine
      (R-DEATH) runs whole and the real game cuts where its death timer expires, at a point that
      depends on the frame rate and FAST_MODE (DEVIATIONS §1 class 8; ``aiRng``). No half-dead
      Darkling is required at the turn's start: Runic Cube, Centennial Puzzle or Fire Breathing
      can half-kill a later Darkling during an earlier one's turn. The flag only allows an
      ``aiRng``-only resync within `HAZARD_LIMITS`; a fight without the cut shows no difference.

    One more hazard is tracked apart, by `SoulRace` (no RNG stream moves): ``soul_race``, a card a
    draw-pile or discard-pile effect added after the player's turn was over, whose soul's reset
    landed after the card's draw in the game (the engine lands it first). In the window from the
    end of the turn to the next turn start, when the comparator finds nothing and only such cards'
    ``costForTurn`` differs, each by exactly the reset (the game's value is the card's ``cost``),
    the engine takes the game's card (``costForTurn`` the game's, ``isCostModifiedForTurn`` false;
    `soul_race_repair`) and the run goes on; any other difference stops it as before."""

    def __init__(self) -> None:
        self.preview_curse = False

    @staticmethod
    def darklings(eng: dict) -> bool:
        """The room's monsters are all Darklings."""
        mons = eng.get("monsters") or []
        return bool(mons) and all(m.get("id") == "Darkling" for m in mons)

    def confirm(self, hazard: str, after: dict) -> bool:
        """An `AFTER_HAZARDS` hazard holds once its input has run (``after``: the replica's state):
        ``darkling_queue`` when the fight is over (the room left COMBAT)."""
        return hazard == "darkling_queue" and (after.get("room") or {}).get("phase") != "COMBAT"

    def check(self, kind: str, eng: dict, inp: str) -> str | None:
        if kind == "COMBAT_TURN" and inp == "end" and self.darklings(eng):
            return "darkling_queue"
        ui = eng["ui"]
        if kind == "CARD_CHOICE" and (ui.get("card_reward") or {}).get("discovery") and \
                ((eng.get("am") or {}).get("current") or {}).get("class") not in ONCE_CHOICES:
            return "discovery"
        g = ui.get("grid") or {}
        if kind != "GRID_SELECT" or not g.get("for_transform"):
            self.preview_curse = False
            return None
        if g.get("confirm_screen_up"):
            if inp == "confirm" and self.preview_curse:
                self.preview_curse = False
                return "curse_preview"
            return None
        if inp.startswith("pick grid "):
            target = g["target"]
            if isinstance(target, str):
                target = eng["player"][target]
            if eng["cards"][target[int(inp.split()[2])]]["id"] in CURSES:
                self.preview_curse = True
                return "curse_preview"
        return None


# The divergence classes of the fields the multi-character port's bridge compares (`classify`): each `compare` difference
# that starts with the prefix, in `compare`'s wording.
STATE_CLASSES = (("orbs: ", "orbs"), ("max orbs: ", "orbs"), ("stance: ", "stance"), ("mantra gained: ", "mantra_gained"),
                 ("orbs channeled: ", "channeled"), ("last card type: ", "last_card_type"), ("misc (", "misc"))


def classify(msg: dict, eng: dict, hazards: list[dict], diffs: list[str] | None = None, ethereal: bool = False) -> str:
    """The likely cause of a divergence: ``profile`` (the game's final act is on and the shadow's
    off, or the other way: the profile's ``_WIN`` overlay, `gamedir`), ``ethereal_tolerance`` (the
    exhaust pile or a grid, while `EtherealOrder` is active: ``ethereal``), ``calling_bell_tip`` (the game still shows Calling Bell's
    tip after the bridge's clicks, `dismiss_tip`), ``secret_portal`` (an Act-3 event room while the
    game's playtime is below Secret Portal's gate: the shrine roll may have left the portal out,
    `hold_for_portal`), ``courier`` (a shop's cards under The Courier: the game restocks a
    bought colored card by the unseeded ``MathUtils.random``, the engine by its own seeded stream,
    DEVIATIONS R-COURIER, and `courier_resync` found no value of the draw that gives the game's
    card), ``ethereal_order`` (the exhaust pile alone, in another order: the game
    exhausts the ethereal cards in hand in an unseeded shuffle's order at the end of the turn, the
    engine left to right, DEVIATIONS R-ETHEREAL), a time-dependent hazard met before it
    (``discovery`` on this floor, ``curse_preview`` earlier in the run, ``darkling_queue`` on this
    floor when only ``aiRng`` differs: its resync could not reach the game's stream), ``soul_race``
    (only cards' costs: a soul race's window, `SoulRace`, not repaired), ``card_cost`` (only the hand's or the draw
    pile's turn costs, `compare.card_costs`: a cost-only divergence, e.g. Liquid Memories' card whose soul landed after
    the pull, `PileResets`), else
    ``unexplained``.

    **The class and the other characters' state** (`STATE_CLASSES`): ``class`` first, whatever else differs (the game
    plays another class than the shadow: everything else follows from it); then, after the rules above that read a
    hazard's own fields (up to ``ethereal_order``) and before the hazards met earlier, the first difference in a field
    the bridge compares since the multi-character port names its class: ``orbs`` (the orbs or the orb slots),
    ``stance``, ``mantra_gained``, ``channeled``, ``last_card_type``, ``misc`` (a card's): such a field shows a
    divergence where it starts, often beside its first effect (Calm's exit: the energy)."""
    from .compare import _card_keys, _cm_card_keys

    gs = (msg or {}).get("game_state") or {}
    if any(d.startswith("class: ") for d in diffs or []):
        return "class"
    if any(d.startswith("final act available") for d in diffs or []):
        return "profile"
    if ethereal and any(d.startswith(("exhaust pile", "grid")) for d in diffs or []):
        return "ethereal_tolerance"
    if at_tip(msg):
        return "calling_bell_tip"
    pt = gs.get("playtime")
    if eng["run"]["act"] == 3 and isinstance(pt, (int, float)) and pt < PORTAL_PLAYTIME and not portal_open(msg) and \
            "EventRoom" in (gs.get("room_type"), eng["room"]["class"].rsplit(".", 1)[-1]):
        return "secret_portal"
    diffs = diffs or []
    if any(d.startswith("shop cards") for d in diffs) and any(r["id"] == "The Courier" for r in eng["player"]["relics"]):
        return "courier"
    if diffs and all(d.startswith("card cost") for d in diffs):
        return "soul_race"
    if diffs and all(d.startswith("cost (") for d in diffs):
        return "card_cost"
    cs = gs.get("combat_state")
    if diffs and cs and all(d.startswith("exhaust pile") for d in diffs):
        ours, theirs = _card_keys(eng["cards"], eng["player"]["exhaust"]), _cm_card_keys(cs.get("exhaust_pile") or [])
        if ours != theirs and sorted(ours) == sorted(theirs):
            return "ethereal_order"
    for d in diffs:
        for prefix, cls in STATE_CLASSES:
            if d.startswith(prefix):
                return cls
    floor = eng["run"]["floor"]
    if any(h["hazard"] == "discovery" and h["floor"] == floor for h in hazards):
        return "discovery"
    if diffs and all(d.startswith("rng aiRng") for d in diffs) and \
            any(h["hazard"] == "darkling_queue" and h["floor"] == floor for h in hazards):
        return "darkling_queue"
    if any(h["hazard"] == "curse_preview" for h in hazards):
        return "curse_preview"
    return "unexplained"


# The flat action layout (crates/sts-env/src/layout.rs).
END_TURN, PLAYS, POTIONS = 0, range(1, 71), range(71, 111)


def choose_random(policy: str, mask, rng) -> int:
    """``random``: uniform over the legal actions. ``biased``: the same, but ending the turn
    weighs 0.05 and a potion verb 0.2 while a card can be played, so random play lives long
    enough to reach shops, elites, campfires and the boss."""
    import numpy as np

    legal = np.flatnonzero(mask)
    if policy == "random":
        return int(rng.choice(legal))
    if policy != "biased":
        raise ValueError(f"unknown policy {policy!r}")
    w = np.ones(len(legal))
    if any(a in PLAYS for a in legal):
        w[legal == END_TURN] = 0.05
        w[(legal >= POTIONS.start) & (legal < POTIONS.stop)] = 0.2
    return int(rng.choice(legal, p=w / w.sum()))


# `next_run`: how often the main menu is asked for its state, and how often the agent says it waits (the bridge mod
# offers the advised run's panel while a packet is no older than 2.5 s: its `AdvisedRun.READY_NANOS`). The poll is the
# time a click on the panel waits for the agent with the main menu standing (0.2 s until 2026-12-06, and each answer
# read one poll late: up to 0.4 s before the 0.8 s the run's networks then took to load, `next_run`).
MENU_POLL = 0.05
MENU_BEAT = 0.5
# The bridge mod's version with the main menu's panel (`AdvisedRun`, a local addition).
MENU_MOD_VERSION = 24
# CommunicationMod's names for a screen's cancel button; the bridge mod's version that gives a reward screen's to
# CommunicationMod (RewardCancel.java), and how many polls it is waited for.
CANCEL_COMMANDS = frozenset(("return", "skip", "leave", "cancel"))
REWARD_CANCEL_MOD_VERSION = 25
CANCEL_WAITS = 30


def menu_text(job: dict) -> dict:
    """What the advised run's panel says (the bridge mod's `AdvisedRun`): its title and its description."""
    who = str(job.get("character", "ironclad")).replace("_", " ").title()
    return {"title": "Advised", "text": f"The {who} at Ascension {job['ascension']} on a new seed, with the network's "
                                        "suggestions as you play."}


def next_run(job: dict, link: Link, first: Path, rng=None) -> dict | None:
    """Under ``job["stay"]`` (launch ``--stay``; a local addition, 2026-12-05: launch used to close the game at the
    run's result, over the victory or the death screen): the run is over and the game stays open. Its end screens and
    its main menu are the game's own; the agent sends nothing but ``state`` and says on the overlay's port that it
    waits (``{"menu": ...}``), and the bridge mod then shows the advised run as a fourth panel of the main menu's Play
    screen. A click there (``selfsts_menu.requests`` in the menu's message) is the next run: the job again with a new
    seed and a folder of its own beside the first run's (named in ``first``'s ``session.ndjson`` for launch), the link's
    logs moved there. A run started any other way (Standard, a saved run continued) is not followed: the agent waits
    for the main menu again. Returns the next run's job, or None when the game closed.

    **The click starts the run** (the user, 2026-12-06: "it takes quite a while to start, (the game seems to freeze
    during this time)"). The panel's click only counts, and the game shows its main menu again until CommunicationMod's
    ``start`` arrives, which fades the menu out (about a second) and makes the dungeon. That command used to wait for
    the next poll but one (0.2 s apart, each answer read a poll late) and then for the run's networks, shadow and
    advisor (`run_shadow`: 0.8 s), over a second with nothing moving. It is now sent here, as soon as the click is
    read, and the returned job says so (``started``: `start_run` sends none; the key is not written to ``job.json``,
    and the loading goes on while the game fades)."""
    import random

    from . import seeds
    from .hud import Sender

    stay = job["stay"]
    sender = Sender(job["advisor_port"]) if job.get("advisor_port") else None
    link.log("the game stays open: the main menu's Play screen offers the next advised run (the fourth panel)")
    link.quiet = True
    seen, said, beat, other = int(job.get("menu_requests", 0)), None, 0.0, False
    try:
        while True:
            link.send("state")
            msg = link.recv()
            if msg is None:
                return None
            # The answer is there by the game's next frame, so after the wait the newest message is it. (The oldest
            # one waiting may be a message behind: the game also reports its main menu once unasked. Read before the
            # wait, as until 2026-12-06, a click was seen a poll late.)
            time.sleep(MENU_POLL)
            msg = link.drain(msg)
            now = time.monotonic()
            if sender is not None and now - beat >= MENU_BEAT:
                sender.send({"menu": menu_text(job)})
                beat = now
            if "error" in msg or msg.get("in_game"):
                # The run's end screens, or a run the game started by itself (Standard, Continue): not the agent's.
                gs = msg.get("game_state") or {}
                if not other and gs.get("screen_type") != "GAME_OVER" and gs.get("seed") != job["seed_long"]:
                    other = True
                    link.log("a run was started without the advisor (not the Play screen's advised panel): not followed")
                time.sleep(0.5)
                continue
            other = False
            menu = msg.get("selfsts_menu")
            if menu is None:
                if said is None:
                    said = "old"
                    link.log(f"the bridge mod is older than version {MENU_MOD_VERSION}: no advised run from the main menu")
                time.sleep(1.0)
                continue
            n = int(menu.get("requests", 0))
            if n > seen and "start" in msg.get("available_commands", []):
                break
    finally:
        link.quiet = False
        if sender is not None:
            sender.close()
    seed_long = (rng or random.SystemRandom()).getrandbits(63) or 1
    seed = seeds.get_string(seed_long)
    out = Path(stay["runs"]) / f"{stay['name']}_{int(time.time())}"
    while out.exists():  # (two runs within a second: tests)
        out = out.with_name(out.name + "x")
    out.mkdir(parents=True)
    nxt = {**{k: v for k, v in job.items() if k != "started"}, "seed": seed, "seed_long": seeds.get_long(seed),
           "out": str(out), "actions": [], "menu_requests": n}
    (out / "job.json").write_text(json.dumps(nxt, indent=2) + "\n")
    link.retarget(out)
    # The run starts now (the docstring): the command first, what the run needs loaded after it.
    try:
        link.send(start_command(job_character(nxt), nxt["ascension"], nxt["seed"]))
        nxt["started"] = True
    except Exception:  # noqa: BLE001 - `start_run` then sends it, once the run's shadow says the class
        link.log("the start command could not be sent at the click: " + traceback.format_exc())
    link.log(f"agent: the next advised run: {nxt}")
    with open(first / "session.ndjson", "a") as f:
        f.write(str(out) + "\n")
    return nxt


def main() -> int:
    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text())
    first = out = Path(job["out"])
    link = Link(out)
    link.log(f"agent up: {job}")
    sys.stdout.write("ready\n")
    sys.stdout.flush()
    while True:
        try:
            result = {"log": run_log, "shadow": run_shadow}[job["mode"]](job, link)
        except Exception:
            link.log(traceback.format_exc())
            result = {"ok": False, "why": "agent exception", "trace": traceback.format_exc()}
        link.log(f"result: {result}")
        tmp = out / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.rename(out / "result.json")
        if not job.get("stay") or job["mode"] != "shadow":
            return 0
        try:
            job = next_run(job, link, first)
        except Exception:
            link.log(traceback.format_exc())
            return 0
        if job is None:
            return 0
        out = Path(job["out"])


if __name__ == "__main__":
    sys.exit(main())
