"""Win estimates by determinized rollouts with the bridge's own numpy network: the HUD's fight and
run odds (`sts_bridge.hud`).

An estimate starts from the shadow env's state at a decision (the *root*) and plays copies of it to
an end with the network's greedy action (`Net.greedy`, as the bridge plays; with the bridge's
free-kill take when it takes them, `sts_bridge.take.kill_for`: the init's ``take``). Each copy first has its
hidden information resampled by the env's determinizer (`EnvEpisode.determinize`, the search pool's
root determinizer: the draw order the public tracker does not know, every RNG stream, the run's
unseen lists, pools and pre-rolls), so no estimate reads the true draw order, RNG state or future of
the run (CLAUDE.md "Hidden information"):

- **fight** (`FIGHT`): the rest of the current fight, refreshed at each turn start. P(win) is the
  share of the copies that leave the fight alive; the HP lost is the mean, over those copies, of the
  HP at the root minus the lower of the HP at the fight's last decision and the HP after it (so the
  end-of-combat heals, Burning Blood's, do not count, and a killing blow's thorns do; a fight that
  ends the episode, the Act-3 boss or the Heart, takes the last HP seen in it).
- **run** (`RUN`): the rest of the run, refreshed once per floor. P(win) is the share of the copies
  that reach the run's goal (`GOALS`): the Heart's death in a heart run (VICTORY in Act 4), Act 3's
  VICTORY under ``--act3-only``, ACT_END under ``--act1``.

A copy cut by a cap (the env's truncation, the job's ``max_decisions``, its deadline) counts as
neither a win nor a loss; the env's own ends (the stall rule, ``caps_lose``) are losses, as in
training. **Cuts bias the run's odds down:** the copies that run longest are the ones that survive
longest, so a deadline drops winners first; the panel dims an estimate and shows its ``n`` when a
quarter or more of its copies were cut (`sts_bridge.hud.panel`). A copy whose engine fails (an
exception, or a Rust panic: `recoverable`) is cut too, and the worker lives on. Under Runic Dome the determinizer refuses a root in combat (the rolled moves are hidden
and not re-rolled yet): such a fight has no estimate.

**Processes.** The rollouts run in worker processes (``python -m sts_bridge.estimate``, `Client`'s
children; the GIL), never in the agent's: its main loop only takes a `snapshot` of the shadow (the
env's actions, the bridge's RNG resyncs, soul-race repairs and tail cuts with the action count each
came after, the Courier's unseeded overrides, the env's streams), and the HUD's thread hands it on. Each
worker keeps a *mirror*, its own `EnvEpisode` at the bridge's seed and config with the overrides set from its
start, stepped along the snapshots' actions with the resyncs, repairs and cuts applied where they happened,
and checks the mirror's streams, its
Courier draws and its observation against the snapshot's before every job; a job's root is a copy
of the mirror. The replica and the play env are never touched. Workers run at a lower priority
(``nice`` +10) with one BLAS thread each, so the game's frames and the agent's pacing come first, and
interleave their copies in units of `UNIT` decisions: a new fight job is served before the rest of a
run job, and supersedes the older fight job.

The protocol (JSON lines; stdout carries nothing else, so a stray print goes to stderr): the client
sends ``{"op": "init", "model", "cfg", "seed", "goal", "policy", "take"}`` once, then ``{"op": "job", "id",
"kind", "actions", "human", "resyncs", "card_sets", "cut_sets", "overrides", "unseeded", "rng", "obs", "copies": [[k, det_seed], ...],
"seconds", "max_decisions"}``;
the worker answers one ``{"id", "k", "win", "hp_lost", "decisions", "why"}`` per copy, or ``{"id",
"error"}`` for a job it cannot start.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

FIGHT, RUN = "fight", "run"

# The scalars columns read here (frozen: crates/sts-env/src/schema.rs): the act, the HP, the combat
# turn (above 0 exactly while the room is in combat) and Runic Dome.
ACT, HP, TURN, RUNIC_DOME = 2, 4, 9, 17

# The run's goal by the bridge's mode: a heart run's win is the Heart's death; ``--act3-only``'s Act
# 3's VICTORY; ``--act1``'s the act's end.
GOALS = {"heart": "the Heart", "act3": "through Act 3", "act1": "Act 1"}

# Copies per estimate, the decisions a copy may take, and the wall time a job may take.
COPIES = {FIGHT: 32, RUN: 24}
MAX_DECISIONS = {FIGHT: 1000, RUN: 6000}
SECONDS = {FIGHT: 30.0, RUN: 150.0}
UNIT = 32  # decisions of one copy between two looks at the worker's inbox

_MASK64 = (1 << 64) - 1


def recoverable(e: BaseException) -> bool:
    """Whether a failure is one to report and live on: any Exception, and a Rust panic, which PyO3
    raises as ``pyo3_runtime.PanicException``, a BaseException (`EnvEpisode.determinize` and
    ``copy`` run engine code outside the env's own panic guard). KeyboardInterrupt, SystemExit and
    the like are not."""
    return isinstance(e, Exception) or type(e).__name__ == "PanicException"


def obs_digest(obs: dict) -> str:
    """A digest of one observation (every table, by name): the mirror's check beside the streams."""
    import hashlib

    import numpy as np

    h = hashlib.blake2b(digest_size=16)
    for k in sorted(obs):
        a = np.ascontiguousarray(obs[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def goal_of(stop: str, final_act: bool) -> str:
    """The run's goal (`GOALS`) for the shadow's ``stop`` and ``final_act``."""
    if stop == "act_end":
        return "act1"
    return "heart" if final_act else "act3"


def det_seeds(base: int, decision: int, kind: str, n: int) -> list[int]:
    """The determinization seeds of an estimate's ``n`` copies: a function of the HUD's ``base``
    seed, the root's decision count and the kind alone (never of the game's seed), so an estimate is
    reproducible and two estimates at different decisions draw different worlds."""
    from sts_env import splitmix64

    key = splitmix64((base ^ splitmix64((decision << 1) | (kind == RUN))) & _MASK64)
    return [splitmix64(key ^ k) for k in range(n)]


def snapshot(sh, resyncs: list[list]) -> dict:
    """What a worker needs to mirror the shadow ``sh`` at its current decision: the env's actions,
    the bridge's RNG resyncs (``[at, stream, s0, s1, counter]``: applied after ``at`` actions) and
    soul-race repairs (``card_sets``: `Shadow.card_sets`, ``[at, pile, index, cost, cost_for_turn,
    is_cost_modified, is_cost_modified_for_turn]``), the fight ends' tail cuts (``cut_sets``:
    `Shadow.cut_sets`, ``[at, updates]``: armed after ``at`` actions), the Courier's unseeded overrides (``[n, k]``,
    `Shadow.unseeded_overrides`: set from the episode's start), and for the mirror's check the env's streams, its count of unseeded draws
    (``unseeded``) and a digest of its observation (`obs_digest`); and the steps taken as a human's move (``human``:
    ``[index in actions, unmasked, the input in place of the action's own or None]``, `Shadow.unmasked`, the advisor's).
    Cheap: lists of ints and one hash."""
    return {
        "actions": list(sh.actions),
        "human": [[j, bool(u), x] for j, (u, x) in sorted(getattr(sh, "unmasked", {}).items())],
        "resyncs": [list(r) for r in resyncs],
        "card_sets": [list(c) for c in getattr(sh, "card_sets", [])],
        "cut_sets": [list(c) for c in getattr(sh, "cut_sets", [])],
        "overrides": [list(o) for o in sh.unseeded_overrides],
        "unseeded": sh.env.unseeded()["count"],
        "rng": {k: list(v) for k, v in sh.env_rng().items()},
        "obs": obs_digest(sh.observation()),
    }


# ---- one copy -----------------------------------------------------------------------------------
class Rollout:
    """One determinized copy of ``root`` (an `EnvEpisode` at a decision), played by `advance`.
    Raises ValueError when the determinizer refuses the root (Runic Dome in combat)."""

    def __init__(self, root, det_seed: int, kind: str, goal: str, max_decisions: int):
        self.ep = root.copy()
        self.ep.determinize(int(det_seed))
        self.kind, self.goal, self.max_decisions = kind, goal, max_decisions
        sc = self.ep.observation()["scalars"][0]
        self.hp0 = self.hp = int(sc[HP])
        self.act = int(sc[ACT])
        self.decisions = 0
        self.result: dict | None = None

    def _end(self, win: bool | None, why: str, hp_after: int | None = None) -> dict:
        lost = None if hp_after is None else self.hp0 - hp_after
        self.result = {"win": win, "hp_lost": lost, "decisions": self.decisions, "why": why}
        return self.result

    def _terminal(self) -> dict:
        t = self.ep.terminal
        if t is None:
            # A truncation is a cut; the env's own ends (the stall rule, caps_lose) are losses.
            return self._end(None, "truncated") if self.ep.truncated else self._end(False, "env_end", 0)
        if t == "DEATH":
            return self._end(False, "death", 0)
        if self.kind == FIGHT:
            return self._end(True, t.lower(), self.hp)
        win = {"heart": t == "VICTORY" and self.act == 4, "act3": t == "VICTORY", "act1": t == "ACT_END"}[self.goal]
        return self._end(win, t.lower(), self.hp)

    def advance(self, policy, steps: int, deadline: float | None = None, take=None) -> dict | None:
        """Plays up to ``steps`` decisions with ``policy(obs, mask) -> action`` (and ``take(ep, obs,
        mask, action)``'s kill in its place when it names one: `take.kill_for`; its failure keeps the
        policy's action); the result once the copy has ended (``win`` True, False, or None for a
        cut), else None."""
        if self.result is not None:
            return self.result
        for _ in range(steps):
            if self.ep.done:
                return self._terminal()
            obs = self.ep.observation()
            sc = obs["scalars"][0]
            self.act = int(sc[ACT])
            if self.kind == FIGHT and int(sc[TURN]) == 0:
                return self._end(True, "won", min(self.hp, int(sc[HP])))
            self.hp = int(sc[HP])
            if self.decisions >= self.max_decisions:
                return self._end(None, "max_decisions")
            if deadline is not None and time.monotonic() > deadline:
                return self._end(None, "deadline")
            a = int(policy(obs, obs["mask"][0]))
            if take is not None:
                try:
                    k = take(self.ep, obs, obs["mask"][0], a)
                except BaseException as e:  # noqa: BLE001 - a panic too: this decision plays the policy's action
                    if not recoverable(e):
                        raise
                    k = None
                a = a if k is None else int(k)
            self.ep.step(a)
            self.decisions += 1
        return self._terminal() if self.ep.done else None


def summarize(kind: str, results: list[dict], seconds: float | None = None) -> dict:
    """An estimate from its copies' results: ``p`` (wins over the decided copies; None when none
    decided), ``n`` (decided), ``cut``, ``hp_lost`` (a fight's mean over its wins)."""
    decided = [r for r in results if r.get("win") is not None]
    wins = [r for r in decided if r["win"]]
    out = {"kind": kind, "p": len(wins) / len(decided) if decided else None, "n": len(decided),
           "cut": len(results) - len(decided)}
    if kind == FIGHT:
        lost = [r["hp_lost"] for r in wins if r.get("hp_lost") is not None]
        out["hp_lost"] = sum(lost) / len(lost) if lost else None
    if seconds is not None:
        out["seconds"] = round(seconds, 2)
    errors = sorted({r["error"] for r in results if r.get("error")})
    if errors:
        out["error"] = errors[0]
    return out


def estimate(root, kind: str, goal: str, seeds: list[int], policy, max_decisions: int | None = None,
             seconds: float | None = None, take=None) -> dict:
    """An estimate in this process (tests, tools): every copy of ``root`` played to its end
    (``take``: `Rollout.advance`'s)."""
    t0 = time.monotonic()
    deadline = None if seconds is None else t0 + seconds
    results = []
    for s in seeds:
        try:
            r = Rollout(root, s, kind, goal, max_decisions or MAX_DECISIONS[kind])
            while r.advance(policy, UNIT, deadline, take) is None:
                pass
        except BaseException as e:  # noqa: BLE001 - a panic too (`recoverable`): that copy is cut
            if not recoverable(e):
                raise
            results.append({"win": None, "error": f"{type(e).__name__}: {e}"})
            continue
        results.append(r.result)
    return summarize(kind, results, time.monotonic() - t0)


def simple_policy(obs, mask) -> int:
    """A deterministic stand-in for the network (tests): a legal action picked by the observation's
    scalars."""
    import numpy as np

    legal = np.flatnonzero(mask)
    return int(legal[int(np.asarray(obs["scalars"], dtype=np.int64).sum()) % len(legal)])


# ---- the worker ---------------------------------------------------------------------------------
class Mirror:
    """The worker's own env at the bridge's seed and config (the free-kill detector off: it changes
    no play), with the Courier's unseeded overrides set from its start, stepped along the
    snapshots' actions with the bridge's resyncs, soul-race repairs and tail cuts where they happened."""

    def __init__(self, cfg: dict, seed: int):
        import copy

        self.cfg = copy.deepcopy(cfg)
        self.cfg.setdefault("sts", {})["free_kill"] = False
        self.seed = seed & _MASK64
        self.overrides: list[list[int]] = []
        self.reset()

    def reset(self) -> None:
        from sts_env._native import EnvEpisode

        self.ep = EnvEpisode(self.cfg, self.seed)
        # From the start, as the shadow's rebuilt env (`Shadow.rebuild_env`): a draw already made is
        # not redone, so new overrides mean a replay from the start (`sync`).
        self.ep.set_unseeded_overrides([(int(n), int(k)) for n, k in self.overrides])
        self.actions: list[int] = []
        self.resyncs: list[list] = []
        self.card_sets: list[list] = []
        self.cut_sets: list[list] = []

    def _resync(self, upto: list[list], cards: list[list], cuts: list[list] = ()) -> None:
        """The one place the shadow's RNG resyncs from the real game, its soul-race repairs
        (``cards``) and its fight ends' tail cuts (``cuts``: armed for the next action) are replayed,
        each after the action count it came at (the RNG ones first, then the cards', then the cuts',
        as `Shadow.sets`; the Courier's unseeded overrides apply from the start: `reset`)."""
        for r in upto[len(self.resyncs):]:
            if r[0] != len(self.actions):
                break
            self.ep.set_rng(r[1], int(r[2]), int(r[3]), int(r[4]))
            self.resyncs.append(r)
        for c in cards[len(self.card_sets):]:
            if c[0] != len(self.actions):
                break
            self.ep.set_card_cost(c[1], int(c[2]), int(c[3]), int(c[4]), bool(c[5]), bool(c[6]))
            self.card_sets.append(c)
        for c in cuts[len(self.cut_sets):]:
            if c[0] != len(self.actions):
                break
            self.ep.set_tail_cut(int(c[1]))
            self.cut_sets.append(c)

    def sync(self, snap: dict) -> None:
        """Brings the mirror to the snapshot's decision (new Courier overrides, or a resync, repair or
        tail cut that came at an action count the mirror is past: from the start);
        raises RuntimeError when a tail cut stays armed past its action, or when its streams, its
        Courier draws (count and overrides) or its
        observation then differ from the snapshot's (never expected: the mirror is the shadow's env
        replayed), after which the next job replays from the start."""
        actions, resyncs = snap["actions"], [list(r) for r in snap["resyncs"]]
        cards = [list(c) for c in snap.get("card_sets") or []]
        cuts = [list(c) for c in snap.get("cut_sets") or []]
        overrides = [list(o) for o in snap.get("overrides") or []]
        n = len(self.actions)
        if actions[:n] != self.actions or resyncs[: len(self.resyncs)] != self.resyncs or \
                any(r[0] < n for r in resyncs[len(self.resyncs):]) or overrides != self.overrides or \
                cards[: len(self.card_sets)] != self.card_sets or any(c[0] < n for c in cards[len(self.card_sets):]) or \
                cuts[: len(self.cut_sets)] != self.cut_sets or any(c[0] < n for c in cuts[len(self.cut_sets):]):
            self.overrides = overrides
            self.reset()
        self._resync(resyncs, cards, cuts)
        human = {int(j): (bool(u), x) for j, u, x in snap.get("human") or []}
        for a in actions[len(self.actions):]:
            if len(self.actions) in human:  # a human's move (`Shadow.step`): unmasked, or another copy's input
                self.ep.step(int(a), *human[len(self.actions)])
            else:
                self.ep.step(int(a))
            self.actions.append(int(a))
            if self.ep.tail_cut()["left"] is not None:
                # Never expected (`Shadow.rebuild_env` checks the same): a cut still armed would cut
                # the next fight end of every copy.
                self.actions = [-1]
                raise RuntimeError("the mirror's tail cut was not spent by its action")
            self._resync(resyncs, cards, cuts)
        got = {k: list(v) for k, v in self.ep.rng().items()}
        if got != {k: list(v) for k, v in snap["rng"].items()}:
            self.actions = [-1]  # replay from the start next time
            raise RuntimeError("the mirror's RNG streams differ from the shadow's")
        u = self.ep.unseeded()
        if "unseeded" in snap and (u["count"], [list(o) for o in u["overrides"]]) != (snap["unseeded"], overrides):
            self.actions = [-1]
            raise RuntimeError("the mirror's Courier draws differ from the shadow's")
        if "obs" in snap and obs_digest(self.ep.observation()) != snap["obs"]:
            self.actions = [-1]
            raise RuntimeError("the mirror's observation differs from the shadow's")


@dataclass
class _Job:
    id: int
    kind: str
    root: object
    copies: collections.deque
    deadline: float
    max_decisions: int
    active: Rollout | None = None
    k: int = -1


def _send(out, obj: dict) -> None:
    out.write(json.dumps(obj) + "\n")
    out.flush()


def worker(inp=None, out=None) -> int:
    """The worker process's loop (module docs). Exits at the end of its input."""
    inp = inp or sys.stdin
    out = out or sys.stdout
    inbox: queue.Queue = queue.Queue()

    def read() -> None:
        for line in inp:
            line = line.strip()
            if line:
                try:
                    inbox.put(json.loads(line))
                except ValueError:
                    pass
        inbox.put(None)

    threading.Thread(target=read, daemon=True).start()
    policy = mirror = take = None
    goal = "act3"
    jobs: dict[str, _Job | None] = {FIGHT: None, RUN: None}
    while True:
        busy = any(j is not None for j in jobs.values())
        msgs = []
        try:
            msgs.append(inbox.get(block=not busy))
            while True:
                msgs.append(inbox.get_nowait())
        except queue.Empty:
            pass
        for m in msgs:
            if m is None:
                return 0
            if m.get("op") == "init":
                goal = m.get("goal", goal)
                mirror = Mirror(m["cfg"], int(m["seed"]))
                logits = None
                if m.get("policy", "net") == "simple":
                    policy = simple_policy
                else:
                    from .net import Net

                    net = Net.load(m["model"])
                    policy, logits = net.greedy, net.logits
                if m.get("match_rule") or m.get("chest_rule"):
                    # The shadow shows Match and Keep's picks and a closed chest for a human (`shadow.Shadow.match_rule`,
                    # ``chest_rule``): the bridge's own play follows the rule there, and so do the copies.
                    from .shadow import with_rules

                    policy = with_rules(policy, m)
                if m.get("take"):
                    from .take import kill_for

                    def take(ep, obs, mask, a, logits=logits):
                        return kill_for(ep, obs, mask, a, logits)
            elif m.get("op") == "job":
                try:
                    if mirror is None or policy is None:
                        raise RuntimeError("no init")
                    mirror.sync(m)
                    root = mirror.ep.copy()
                except BaseException as e:  # noqa: BLE001 - reported (a panic too), the worker lives on
                    if not recoverable(e):
                        raise
                    if mirror is not None:
                        mirror.actions = [-1]  # whatever state the failure left: replay next time
                    _send(out, {"id": m.get("id"), "error": f"{type(e).__name__}: {e}"})
                    continue
                jobs[m["kind"]] = _Job(int(m["id"]), m["kind"], root, collections.deque(m["copies"]),
                                       time.monotonic() + float(m.get("seconds", SECONDS[m["kind"]])),
                                       int(m.get("max_decisions", MAX_DECISIONS[m["kind"]])))
        job = jobs[FIGHT] or jobs[RUN]
        if job is None:
            continue
        if job.active is None:
            if not job.copies:
                jobs[job.kind] = None
                continue
            job.k, seed = job.copies.popleft()
        try:
            if job.active is None:
                job.active = Rollout(job.root, seed, job.kind, goal, job.max_decisions)
            res = job.active.advance(policy, UNIT, job.deadline, take)
        except BaseException as e:  # noqa: BLE001 - that copy is cut (a panic too), the worker lives on
            if not recoverable(e):
                raise
            job.active = None
            _send(out, {"id": job.id, "k": job.k, "win": None, "error": f"{type(e).__name__}: {e}"})
            continue
        if res is not None:
            _send(out, {"id": job.id, "k": job.k, **res})
            job.active = None


def _worker_main() -> int:
    # stdout is the protocol: anything else printed goes to stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    try:
        os.nice(10)  # the game's frames and the agent first
    except (AttributeError, OSError):  # no os.nice on Windows
        pass
    return worker(sys.stdin, proto)


# ---- the client (the agent's side) --------------------------------------------------------------
@dataclass
class _Pending:
    kind: str
    expected: int
    t0: float
    deadline: float
    results: list = field(default_factory=list)
    shares: dict = field(default_factory=dict)  # copies per worker (its pid)


class Client:
    """The agent's side of the workers: `submit` splits an estimate's copies over the workers, and
    each finished estimate goes to ``on_result(summary)`` (`summarize`'s, with ``id``) from a reader
    thread. Only the latest job of each kind counts: an older one's late results are dropped.
    Never raises from `submit` or `close`: a dead worker only loses its copies (the estimate is
    finished without them at its deadline)."""

    def __init__(self, init: dict, procs: int, on_result, log_path: Path | None = None):
        self.on_result = on_result
        self.lock = threading.Lock()
        self.pending: dict[int, _Pending] = {}
        self.latest: dict[str, int] = {}
        self.next_id = 1
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[k] = "1"
        err = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self.procs = []
        for _ in range(max(1, procs)):
            p = subprocess.Popen([sys.executable, "-m", "sts_bridge.estimate"], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=err, env=env, text=True, bufsize=1)
            self.procs.append(p)
            self._write(p, {"op": "init", **init})
            threading.Thread(target=self._read, args=(p,), daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()

    @staticmethod
    def _write(p, obj: dict) -> bool:
        try:
            p.stdin.write(json.dumps(obj) + "\n")
            p.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def submit(self, kind: str, snap: dict, seeds: list[int], seconds: float | None = None,
               max_decisions: int | None = None) -> int:
        """Starts an estimate of ``kind`` from snapshot ``snap`` (`snapshot`), one copy per seed."""
        seconds = SECONDS[kind] if seconds is None else seconds
        with self.lock:
            jid, self.next_id = self.next_id, self.next_id + 1
            old = self.latest.get(kind)
            if old is not None:
                self.pending.pop(old, None)
            self.latest[kind] = jid
            now = time.monotonic()
            self.pending[jid] = _Pending(kind, len(seeds), now, now + seconds + 5.0)
        live = [p for p in self.procs if p.poll() is None] or self.procs
        split = [(p, [[k, s] for k, s in enumerate(seeds) if k % len(live) == w]) for w, p in enumerate(live)]
        with self.lock:  # before the writes: a worker may answer at once
            self.pending[jid].shares = {p.pid: len(mine) for p, mine in split}
        for p, mine in split:
            if mine:
                self._write(p, {"op": "job", "id": jid, "kind": kind, **snap, "copies": mine, "seconds": seconds,
                                "max_decisions": max_decisions or MAX_DECISIONS[kind]})
        return jid

    def _add(self, jid, results: list[dict], force: bool = False) -> None:
        done = None
        with self.lock:
            pend = self.pending.get(jid)
            if pend is None:
                return
            pend.results += results
            if force or len(pend.results) >= pend.expected:
                done = summarize(pend.kind, pend.results, time.monotonic() - pend.t0)
                done["id"] = jid
                del self.pending[jid]
        if done is not None:
            self.on_result(done)

    def _read(self, p) -> None:
        for line in p.stdout:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "error" in r and "k" not in r:
                # The worker could not start the job: its whole share is lost.
                with self.lock:
                    pend = self.pending.get(r.get("id"))
                    n = pend.shares.get(p.pid, 0) if pend else 0
                self._add(r.get("id"), [{"win": None, "error": r["error"]}] * n)
                continue
            self._add(r.get("id"), [r])

    def _watch(self) -> None:
        """Finishes an estimate at its deadline with the copies it has (a worker died or hung)."""
        while True:
            time.sleep(1.0)
            now = time.monotonic()
            with self.lock:
                late = [j for j, p in self.pending.items() if now > p.deadline]
            for j in late:
                self._add(j, [], force=True)

    def close(self) -> None:
        for p in self.procs:
            try:
                p.stdin.close()
            except OSError:
                pass
        t = time.monotonic() + 2.0
        for p in self.procs:
            try:
                p.wait(timeout=max(0.0, t - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    sys.exit(_worker_main())
