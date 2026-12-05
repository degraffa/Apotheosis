"""The HUD: the agent's stats drawn in the game window while it plays (track HUD, 2026-10-07).

The bridge mod draws the panel (``java/bridge-mod``, ``HudOverlay``: render-only, BaseMod's render
hook; version 5 on) from the latest JSON datagram it received on 127.0.0.1 at the port ``launch``
picked (the JVM's ``-Dselfsts.hud.port``, the job's ``hud_port``); this module is the agent's side.
An older mod jar has no listener: the datagrams to a closed port just drop. The HUD is off unless
``launch --hud`` (the user, 2026-10-08): off, nothing here runs (no packets, no rollouts, no free-kill detector).

What the panel shows (a few short lines, `panel`):

- **Free kill:** at each combat turn decision the free-kill detector runs on a copy of the shadow
  env (`sts_bridge.take.detect`: ``EnvEpisode.free_kill``, the words ``scalars`` 53-59 would hold;
  notes/design.md "The free-kill rule"), guarded so that its failure costs this line alone; the
  shadow's env itself never runs it. A non-empty set (the rule on) shows ``FREE KILL: <cards>``,
  and a decision that passed one up (a card play outside the set and not exempt, or END TURN
  without its exemption; potions never: `passed_up`, the trainer's own rule) is flagged for a few
  seconds; when the bridge took a kill in its place (`sts_bridge.take`, on by default), ``Took a
  free kill: <card> (the network: <action>)`` instead (``the search:`` when it searched the
  decision). The env the network reads is untouched by construction (tests/test_hud.py). Cards and actions are named as the game shows them (`describe`:
  CommunicationMod's card, monster, potion and relic names, map nodes, rewards, event options),
  found by stepping copies of the shadow env (`EnvEpisode.copy`) for each action's engine input.
- **Win odds** (`sts_bridge.estimate`): P(win this fight) and the HP it costs if won (the mean over
  the winning copies), refreshed at each turn start, and P(win the run), refreshed once per floor, by determinized rollouts of the same
  numpy network in worker processes.

- **Search** (``launch --search``, `sts_bridge.search`): while the play-time search is on, ``Search all:
  85 ms per decision`` (the kinds searched, the mean of the last 20 searched decisions), and the
  fallbacks to the network's own action if any. Render-only: the agent's loop hands the numbers over.

There is no row for the network's likeliest actions (dropped 2026-10-08, the user: at the agent's
pace it lagged behind the game, and its width changed with every action, moving the whole panel).

**Threads.** The agent's main loop calls `Hud.decision` before each action: it reads the shadow's
observation, names the free kill's cards on env copies (well under a millisecond each) and takes a
snapshot for the estimates when one is due; everything else (the packets, the workers' pipes) is
the HUD thread's. `decision` never raises: after an error (a Rust panic included) the panel says
``HUD off`` once and the keepalive stops, so the overlay greys and then hides. Each packet sent and each estimate is logged to the
run's ``hud.ndjson``.
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .estimate import COPIES, FIGHT, GOALS, RUN, RUNIC_DOME, TURN, Client, det_seeds, goal_of, recoverable, snapshot
from .take import detect, free_kill, passed_up  # noqa: F401 - also this module's names (tests, tools)

FLOOR, DECISION_KIND = 3, 0

PAYLOAD_VERSION = 1
MIN_INTERVAL = 0.25  # seconds between two packets: at most four a second
KEEPALIVE = 1.5  # the last packet again after this long (the overlay greys after a few silent seconds)
MISSED_SECONDS = 4.0  # how long a passed-up free kill stays flagged
MAX_LABEL = 26  # characters of one label

MAP_SYMBOLS = {"M": "Monster", "E": "Elite", "R": "Rest", "$": "Shop", "?": "Unknown", "T": "Treasure"}
REWARDS = {"CARD": "Card reward", "EMERALD_KEY": "Emerald key", "SAPPHIRE_KEY": "Sapphire key"}


# ---- labels -------------------------------------------------------------------------------------
def clean(s, n: int = MAX_LABEL) -> str:
    """A label as the panel shows it: one line, no markup brackets, at most ``n`` characters."""
    s = " ".join(str(s).replace("[", "").replace("]", "").replace("NL", " ").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "."


def _name(obj, default: str = "?") -> str:
    obj = obj or {}
    return clean(obj.get("name") or obj.get("id") or default)


def _at(seq, i):
    return seq[i] if seq is not None and 0 <= i < len(seq) else None


def _target(gs: dict, t: int) -> str:
    """`` > Monster`` when two or more monsters stand (one target needs no name)."""
    mons = (gs.get("combat_state") or {}).get("monsters") or []
    if sum(not m.get("is_gone") for m in mons) <= 1:
        return ""
    m = _at(mons, t)
    return f" > {_name(m)}" if m else ""


def _map_node(ss: dict, k: int) -> str:
    if ss.get("boss_available"):
        return "Boss"
    node = _at(ss.get("next_nodes"), k) or {}
    name = MAP_SYMBOLS.get(node.get("symbol"), clean(node.get("symbol") or "Node"))
    cur = ss.get("current_node")
    x = node.get("x")
    if x is None:
        return name
    if not cur or cur.get("y", -1) < 0:
        return f"{name} (col {x})"
    cx = cur.get("x", x)
    return f"{name} ({'left' if x < cx else 'right' if x > cx else 'ahead'})"


def _reward(item: dict) -> str:
    t = item.get("reward_type", "")
    if t in ("GOLD", "STOLEN_GOLD"):
        return f"{item.get('gold', '?')} gold"
    if t == "RELIC":
        return _name(item.get("relic"))
    if t == "POTION":
        return _name(item.get("potion"))
    return REWARDS.get(t, clean(t.replace("_", " ").title()))


def _shop_item(slot: int, eng: dict, ss: dict) -> str:
    sh = eng["ui"]["shop"]
    n_cards = len(sh["colored_cards"]) + len(sh["colorless_cards"])
    n_relics, n_potions = len(sh["relics"]), len(sh["potions"])
    if slot < n_cards:
        item = _at(ss.get("cards"), slot)
    elif slot < n_cards + n_relics:
        item = _at(ss.get("relics"), slot - n_cards)
    elif slot < n_cards + n_relics + n_potions:
        item = _at(ss.get("potions"), slot - n_cards - n_relics)
    else:
        return "Remove a card"
    if not item:
        return f"Shop item {slot}"
    price = item.get("price")
    return _name(item) + (f" ({price}g)" if price is not None else "")


def describe(inp: str, kind: str, gs: dict, eng=None) -> str:
    """The label of engine input ``inp`` at the replica's decision ``kind``, the game showing
    ``gs`` (CommunicationMod's ``game_state``); ``eng`` (the canonical state, or a function giving
    it) is read at the shop only. Falls back to the input itself, never raises."""
    try:
        return _describe(inp, kind, gs or {}, eng)
    except Exception:  # noqa: BLE001 - a label must never stop the bridge
        return clean(inp)


def _describe(inp: str, kind: str, gs: dict, eng) -> str:
    from .translate import to_command

    tok = inp.split()
    verb = tok[0]
    cs = gs.get("combat_state") or {}
    ss = gs.get("screen_state") or {}
    if verb == "end":
        return "End turn"
    if verb == "play":
        name = _name(_at(cs.get("hand"), int(tok[1])), "Card")
        return name + ("" if tok[2] == "tn" else _target(gs, int(tok[2][1:])))
    if verb == "potion":
        name = _name(_at(gs.get("potions"), int(tok[1])), "Potion")
        return name + ("" if tok[2] == "tn" else _target(gs, int(tok[2][1:])))
    if verb == "discard_potion":
        return "Discard " + _name(_at(gs.get("potions"), int(tok[1])), "potion")
    if verb == "confirm":
        return "Confirm" if kind in ("HAND_SELECT", "GRID_SELECT", "DECK_SELECT") else "Proceed"
    if verb == "skip":
        return {"HAND_SELECT": "Cancel", "GRID_SELECT": "Cancel", "DECK_SELECT": "Cancel", "SHOP": "Leave"}.get(kind, "Skip")
    if verb == "pick":
        i = int(tok[2])
        if tok[1] == "hand":
            return _name(_at(cs.get("hand"), i), "Card")
        return _name(_at(ss.get("cards"), i), "Card")
    if verb != "opt":
        return clean(inp)
    st = gs.get("screen_type")
    i = int(tok[1])
    if kind == "MATCH_GAME":
        return "Flip a card"
    if kind == "SHOP" and st == "SHOP_SCREEN":
        return _shop_item(i, eng() if callable(eng) else eng, ss)
    cmd = to_command(inp, kind, eng if not callable(eng) else None, gs) if kind != "SHOP" else f"choose {i}"
    k = int(cmd.split()[1]) if cmd.startswith("choose ") else i
    if st == "MAP":
        return _map_node(ss, k)
    if st == "CARD_REWARD":
        card = _at(ss.get("cards"), k)
        return ("Take " + _name(card)) if card else "Singing Bowl"
    if st == "COMBAT_REWARD":
        return _reward(_at(ss.get("rewards"), k) or {})
    if st == "BOSS_REWARD":
        return _name(_at(ss.get("relics"), k), "Boss relic")
    if st == "SHOP_ROOM":
        return "Open the shop"
    if st == "REST":
        return clean(str(_at(ss.get("rest_options"), k) or "Campfire").title())
    if st == "CHEST":
        return "Open the chest"
    if st == "EVENT":
        for o in ss.get("options") or []:
            if o.get("choice_index") == k:
                return clean(o.get("label") or o.get("text") or f"Option {k}")
    choice = _at(gs.get("choice_list"), k)
    return clean(str(choice).capitalize()) if choice is not None else clean(inp)


class Labeler:
    """Labels of the agent's actions at one decision: each action's engine input from a copy of the
    shadow env stepped with it (`EnvEpisode.copy`; the env itself is only read), named by `describe`."""

    def __init__(self, env, kind: str, gs: dict, eng=None):
        self.env, self.kind, self.gs = env, kind, gs
        self._eng, self._eng_fn = (None, eng) if callable(eng) else (eng, None)
        self.cache: dict[int, str] = {}

    def eng(self):
        """The canonical state (read once, for the shop's labels)."""
        if self._eng is None and self._eng_fn is not None:
            self._eng = self._eng_fn()
        return self._eng

    def input_of(self, action: int) -> str | None:
        try:
            c = self.env.copy()
            c.step(int(action))
            inputs = c.inputs()
            return inputs[0] if inputs else None
        except Exception:  # noqa: BLE001
            return None

    def __call__(self, action: int) -> str:
        a = int(action)
        if a not in self.cache:
            x = self.input_of(a)
            self.cache[a] = describe(x, self.kind, self.gs, self.eng) if x else f"Action {a}"
        return self.cache[a]

    def card(self, action: int) -> str:
        """A PLAY action's card name alone (no target)."""
        x = self.input_of(int(action))
        if x and x.startswith("play "):
            return _name(_at((self.gs.get("combat_state") or {}).get("hand"), int(x.split()[1])), "Card")
        return self(action)


# ---- the panel ----------------------------------------------------------------------------------
def _pct(p: float) -> str:
    return f"{int(math.floor(p * 100 + 0.5))}%"


def _odds_color(p: float) -> str:
    return "good" if p >= 0.7 else "bad" if p < 0.3 else "gold"


def _odds(est: dict) -> list[list[str]]:
    """An estimate's value: dimmed, with its ``n``, when a quarter or more of its copies were cut
    (a run estimate's cuts drop the longest copies, the winners first: the value is then low)."""
    p, n, cut = est["p"], est.get("n") or 0, est.get("cut") or 0
    if cut and 4 * cut >= n + cut:
        return [[_pct(p), "dim"], [f" n={n}", "dim"]]
    return [[_pct(p), _odds_color(p)]]


def panel(view: dict, now: float) -> list[list[list[str]]]:
    """The panel's lines, each a list of ``[text, colour]`` segments (``title``, ``text``, ``gold``,
    ``good``, ``bad``, ``dim``: the overlay's colours), from the HUD's ``view``."""
    lines = [[[view.get("title") or "self-sts", "title"]]]
    f = view.get("fight")
    if f is not None:
        if f.get("p") is not None:
            seg = [["Fight win ", "text"], *_odds(f)]
            if f.get("hp_lost") is not None:
                hp = max(0, round(f["hp_lost"]))
                seg.append([f" (-{hp} HP if won)", "text"])
            lines.append(seg)
        else:
            lines.append([["Fight win ", "text"], [f.get("note") or "...", "dim"]])
    r = view.get("run")
    goal = view.get("goal", "act3")
    head = "Act 1 win " if goal == "act1" else "Run win "
    tail = "" if goal == "act1" else f" ({GOALS[goal]})"
    if r is not None and r.get("p") is not None:
        lines.append([[head, "text"], *_odds(r), [tail, "text"]])
    elif r is not None:
        lines.append([[head, "text"], [r.get("note") or "...", "dim"], [tail, "text"]])
    # Steady under the odds (the free-kill lines come and go below it).
    search = view.get("search")
    if search:
        mean = search.get("mean_s")
        t = "..." if mean is None else f"{mean * 1000:.0f} ms" if mean < 1 else f"{mean:.1f} s"
        seg = [["Search ", "text"], [str(search.get("kinds")), "gold"], [f": {t} per decision", "dim"]]
        if search.get("failures"):
            seg.append([f" ({search['failures']} fell back to the network)", "bad"])
        lines.append(seg)
    if view.get("off"):
        lines.append([["HUD off: ", "bad"], [view["off"], "dim"]])
        return lines
    if view.get("end"):
        lines.append([["Run over: ", "text"], [view["end"], "gold"]])
        return lines
    if view.get("free_kill"):
        lines.append([["FREE KILL: ", "bad"], [", ".join(view["free_kill"]), "gold"]])
    missed = view.get("missed")
    if missed and now < missed[1]:
        lines.append([["Passed up a free kill: ", "bad"], [missed[0], "text"]])
    took = view.get("took")
    if took and now < took[2]:
        who = took[3] if len(took) > 3 else "network"
        lines.append([["Took a free kill: ", "good"], [took[0], "gold"], [f" (the {who}: {took[1]})", "dim"]])
    return lines


def payload(view: dict, now: float, seq: int) -> dict:
    """The datagram's JSON object (``v`` the format, ``seq`` the change counter, ``lines``)."""
    return {"v": PAYLOAD_VERSION, "seq": seq, "lines": panel(view, now)}


def panel_text(lines) -> list[str]:
    """The panel's lines as plain text (logs, tests)."""
    return ["".join(t for t, _ in line) for line in lines]


class Sender:
    """One UDP socket sending to 127.0.0.1:``port``. `send` never raises: with nobody listening
    (an older mod jar, the game gone) the datagram is dropped."""

    def __init__(self, port: int):
        self.addr = ("127.0.0.1", int(port))
        self.sock = None
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except OSError:
            pass
        self.errors = 0

    def send(self, obj: dict) -> bool:
        try:
            data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.sock.sendto(data, self.addr)
            return True
        except Exception:  # noqa: BLE001 - OSError (refused, unreachable), or no socket at all
            self.errors += 1
            return False

    def close(self) -> None:
        try:
            if self.sock is not None:
                self.sock.close()
        except OSError:
            pass


# ---- the orchestrator ---------------------------------------------------------------------------
class Hud:
    """The agent's HUD (module docs). ``estimates`` (the workers' init: ``model``, ``cfg``,
    ``seed``, ``goal``, ``policy``) turns the win odds on; ``procs`` worker processes compute
    them."""

    def __init__(self, port: int, *, title: str, goal: str, out: Path | None = None, estimates: dict | None = None,
                 procs: int = 4, seed: int = 0x5EED_4D1D, log=None):
        self.sender = Sender(port)
        self.goal = goal
        self.seed = seed
        self.log_fn = log or (lambda m: None)
        self.cond = threading.Condition()
        self.view: dict = {"title": title, "goal": goal, "fight": None, "run": None, "free_kill": [], "missed": None,
                           "took": None}
        self.seq = 0
        self.requests: dict[str, dict] = {}
        # One run estimate at a time: a floor's request while one runs waits for it (and a later
        # floor's replaces it), so the run's odds keep coming however fast the floors pass.
        self.run_busy = False
        self.run_waiting: dict | None = None
        self.resyncs: list[list] = []
        self.combat_index = 0
        self.in_combat = False
        self.turn_key = None
        self.run_floor = None
        self.closed = False
        self.failed = False
        self.fk_failed = False
        self.ndjson = open(out / "hud.ndjson", "a", buffering=1) if out else None
        self.client = None
        if estimates is not None:
            try:
                self.client = Client(estimates, procs, self._estimated, out / "hud_workers.log" if out else None)
            except Exception as e:  # noqa: BLE001
                self.log_fn(f"HUD: no win estimates ({type(e).__name__}: {e})")
        self.thread = threading.Thread(target=self._loop, name="hud", daemon=True)
        self.thread.start()

    # -- the main loop's side --------------------------------------------------------------------
    def decision(self, sh, msg: dict | None, action: int, chosen: int | None = None, search: dict | None = None) -> None:
        """Before the agent's ``action`` at the shadow's current decision (``msg``: the game's
        latest message; ``chosen``: the network's own action when the bridge took a free kill in
        its place, `sts_bridge.take`; ``search``: the play-time search's `search.Player.hud`, or
        None when it is off). Never raises."""
        if self.failed:
            return
        try:
            self._decision(sh, msg or {}, int(action), chosen, search)
        except BaseException as e:  # noqa: BLE001 - the HUD must never stop the bridge (a panic neither)
            if not recoverable(e):
                raise
            self.log_fn("HUD off after an error:\n" + traceback.format_exc())
            # The thread sends this view once, stops the keepalive and the workers: the overlay greys.
            with self.cond:
                self.view["off"] = "an error (agent.log)"
                self.failed = True
                self.seq += 1
                self.cond.notify()

    def _decision(self, sh, msg: dict, action: int, chosen: int | None, search: dict | None = None) -> None:
        now = time.monotonic()
        obs = sh.observation()
        sc = np.asarray(obs["scalars"][0])
        mask = np.asarray(sh.mask())
        gs = msg.get("game_state") or {}
        kind = sh.replica.kind
        # The env's RNG resyncs as the shadow applied them (`Shadow.rng_sets`: each after `at` actions).
        # A Courier resync sets no stream: its override rides in the snapshot (`estimate.snapshot`), as
        # do the soul-race repairs (`Shadow.card_sets`).
        self.resyncs = [list(r) for r in sh.rng_sets]
        label = Labeler(sh.env, kind, gs, sh.replica_state if kind == "SHOP" else None)
        fk_names, missed, took = [], None, None
        if chosen is not None:  # the choice the take replaced: the search's when it searched this decision
            who = "search" if search and search.get("last_searched") else "network"
            took = (label.card(action), label(int(chosen)), now + MISSED_SECONDS, who)
        words = None
        if kind == "COMBAT_TURN" and not self.fk_failed:
            try:
                words = detect(sh.env)
            except BaseException as e:  # noqa: BLE001 - the detector's failure costs the line alone
                if not recoverable(e):
                    raise
                self.fk_failed = True
                self.log_fn(f"HUD: no free-kill line after a detector error ({type(e).__name__}: {e})")
        if words is not None:
            fk_set = free_kill(words)[0] & mask.astype(bool)
            names = []
            for a in np.flatnonzero(fk_set):
                n = label.card(int(a))
                if n not in names:
                    names.append(n)
            fk_names = names
            if passed_up(action, words):
                missed = (label(action), now + MISSED_SECONDS)
            if names:
                self._log({"t": round(now, 3), "free_kill": names, "played": label(action), "passed_up": bool(missed),
                           **({"network": label(int(chosen))} if chosen is not None else {}),
                           "floor": int(sc[FLOOR]), "decision": len(sh.actions)})
        in_combat = int(sc[TURN]) > 0
        if in_combat and not self.in_combat:
            self.combat_index += 1
        self.in_combat = in_combat
        requests = {}
        if self.client is not None:
            dome = bool(sc[RUNIC_DOME])
            if kind == "COMBAT_TURN":
                key = (self.combat_index, int(sc[TURN]))
                if key != self.turn_key:
                    self.turn_key = key
                    requests[FIGHT] = None if dome else snapshot(sh, self.resyncs)
            floor = int(sc[FLOOR])
            if floor != self.run_floor and not (in_combat and dome):
                self.run_floor = floor
                requests[RUN] = snapshot(sh, self.resyncs)
        with self.cond:
            v = self.view
            v["free_kill"] = fk_names
            v["search"] = search
            if missed:
                v["missed"] = missed
            if took:
                v["took"] = took
            if not in_combat:
                v["fight"] = None
            for kind_, snap in requests.items():
                if kind_ == FIGHT and snap is None:
                    v["fight"] = {"p": None, "note": "n/a (Runic Dome)"}
                    continue
                if kind_ == FIGHT and v["fight"] is None:
                    v["fight"] = {"p": None, "note": "..."}
                if kind_ == RUN and v["run"] is None:
                    v["run"] = {"p": None, "note": "..."}
                self.requests[kind_] = snap
            self.seq += 1
            self.cond.notify()

    def finish(self, result: dict) -> None:
        """The run's end: a last panel with the outcome, then the HUD stops."""
        try:
            with self.cond:
                v = self.view
                out = result.get("outcome") or ("stopped" if not result.get("ok") else "?")
                if result.get("heart_killed"):
                    out = "the Heart killed"
                v.update(fight=None, free_kill=[], missed=None, took=None, search=None,
                         end=f"{out} (floor {result.get('floor', '?')})" if result.get("ok") else clean(result.get("why", "stopped"), 40))
                self.seq += 1
                self.cond.notify()
            time.sleep(MIN_INTERVAL + 0.1)
        except Exception:  # noqa: BLE001
            pass
        self.close()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify()
        self.thread.join(timeout=2.0)
        if self.client is not None:
            self.client.close()
        self.sender.close()

    # -- the HUD thread --------------------------------------------------------------------------
    def _estimated(self, s: dict) -> None:
        """An estimate finished (a `Client` reader thread)."""
        self._log({"t": round(time.monotonic(), 3), "estimate": s})
        with self.cond:
            if s["kind"] == FIGHT:
                # The client reports only the latest job of a kind; the fight may have ended since.
                if self.view["fight"] is None:
                    return
                note = "n/a" if s.get("p") is None else None
                self.view["fight"] = {"p": s.get("p"), "hp_lost": s.get("hp_lost"), "n": s.get("n"),
                                      "cut": s.get("cut"), "note": note}
            else:
                self.view["run"] = {"p": s.get("p"), "n": s.get("n"), "cut": s.get("cut"),
                                    "note": None if s.get("p") is not None else "n/a"}
                self.run_busy = False
                if self.run_waiting is not None:
                    self.requests.setdefault(RUN, self.run_waiting)
                    self.run_waiting = None
            self.seq += 1
            self.cond.notify()

    def _log(self, obj: dict) -> None:
        if self.ndjson is not None:
            try:
                self.ndjson.write(json.dumps(obj) + "\n")
            except Exception:  # noqa: BLE001
                pass

    def _loop(self) -> None:
        sent_seq, sent_at = -1, 0.0
        while True:
            with self.cond:
                if not self.closed:
                    self.cond.wait(timeout=MIN_INTERVAL)
                closed = self.closed
                failed = self.failed
                reqs, self.requests = ({}, {}) if failed else (self.requests, {})
                if RUN in reqs:
                    if self.run_busy:
                        self.run_waiting = reqs.pop(RUN)
                    else:
                        self.run_busy = True
                now = time.monotonic()
                seq = self.seq
                if self.view.get("missed") and now >= self.view["missed"][1]:
                    self.view["missed"] = None
                    self.seq += 1
                    seq = self.seq
                pkt = payload(self.view, now, seq)
            for kind, snap in reqs.items():
                try:
                    seeds = det_seeds(self.seed, len(snap["actions"]), kind, COPIES[kind])
                    jid = self.client.submit(kind, snap, seeds)
                    self._log({"t": round(now, 3), "request": kind, "id": jid, "decision": len(snap["actions"])})
                except Exception as e:  # noqa: BLE001
                    self.log_fn(f"HUD: estimate request failed: {type(e).__name__}: {e}")
                    if kind == RUN:
                        with self.cond:
                            self.run_busy = False
            if (seq != sent_seq and now - sent_at >= MIN_INTERVAL) or now - sent_at >= KEEPALIVE or closed:
                self.sender.send(pkt)
                if seq != sent_seq:
                    self._log({"t": round(now, 3), "seq": seq, "panel": panel_text(pkt["lines"])})
                sent_seq, sent_at = seq, now
            if failed:
                # The "HUD off" view went out once; no keepalive from here, so the overlay greys and
                # then hides, and the workers stop.
                self.sender.send(pkt)
                self._log({"t": round(now, 3), "seq": seq, "panel": panel_text(pkt["lines"])})
                if self.client is not None:
                    self.client.close()
                return
            if closed:
                return


def from_job(job: dict, sh, link) -> Hud | None:
    """The HUD of a shadow job (``hud_port``; None without it): the title names the network, the
    estimates run for ``--policy net`` (``hud_policy`` ``simple``: tests' stand-in policy)."""
    port = job.get("hud_port")
    if not port:
        return None
    policy = job.get("policy", "random")
    model = job.get("model") if policy == "net" else None
    title = f"self-sts · {Path(model).name}" if model else f"self-sts · {policy}"
    goal = goal_of(job.get("stop", "act_end"), bool(job.get("final_act", False)))
    estimates = None
    hp = job.get("hud_policy", "net")
    if hp == "simple" or (policy == "net" and hp == "net"):
        # The odds roll out the bridge's own play: the free-kill take too when it takes them (`take`).
        estimates = {"model": model, "cfg": sh.cfg, "seed": sh.seed_u64, "goal": goal, "policy": hp,
                     "take": policy == "net" and bool(job.get("take_free_kills")),
                     **({"match_rule": True} if getattr(sh, "match_rule", False) else {})}
    procs = int(job.get("hud_procs", 4))
    if procs <= 0:
        estimates = None
    hud = Hud(int(port), title=title, goal=goal, out=Path(job["out"]) if job.get("out") else None,
              estimates=estimates, procs=max(1, procs), log=link.log)
    link.log(f"HUD: packets to 127.0.0.1:{port}"
             + (f", win estimates in {max(1, procs)} worker processes" if estimates else ", no win estimates"))
    return hud
