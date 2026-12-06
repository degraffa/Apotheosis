"""The advisor's "win if": beside each option the advisor shows, the estimated probability that the run kills the
Heart **if the human takes that option and the network plays on from there** (the user, 2026-12-04: a streamer's
ask; `sts_bridge.advisor` draws it, the bridge mod's version 19 in blue).

**What the number is.** The two win-probability networks of the panel (`sts_bridge.wtrack`) are each valid at one kind
of decision only: W at a map selection screen, the win-probability V at the start of a turn of a fight. Neither reads
a state in the middle of a turn, a reward screen or a shop, so an option's value is read where one of them is valid
again: a copy of the game takes the option, the network plays on by its greedy action (with the bridge's free-kill
take when the job has it: what autoplay plays), and the copy stops at the first decision that is

- a **map selection screen**: W there (``sigmoid`` of its logit);
- a **turn start** of a fight (the fit's own rule, `turn_start`: the fight's first decision, or the turn above the
  decision before's): V there;
- the **run's end**: 1 at the run's goal (the Heart's death in a heart run), 0 at a death or any other end.

So an option in a fight is priced at the start of the next turn (or, if the fight ends first, at the map screen after
its rewards), and an option out of a fight at the next map screen or at the first turn of the fight it leads into.

**What is hidden is sampled, the same for every option.** Each copy first has its hidden information resampled by the
env's determinizer (`EnvEpisode.determinize`, as the HUD's rollouts and the search: the draw order the public tracker
does not know, every RNG stream, the run's unseen lists), so no number reads the true draw order or the game's seed. An
estimate is the mean over `WORLDS` such worlds, and **every option is played in the same worlds** (one determinized
copy a world, copied once per option), so the difference between two options is not the worlds' luck. Two options
that lead to the same state (two cards the network would play in either order) read the same number, to the digit.

A copy cut short (`MAX_PLIES` decisions without reaching such a point, the env's truncation, the job's deadline, an
engine failure) counts for nothing; an option with fewer than half its worlds decided has no number, and the others'
numbers are means over the worlds decided for all of them (`summarize`: still the same worlds for every option
shown). Under Runic Dome the determinizer refuses a root in combat: no numbers there.

**Processes** (as `sts_bridge.estimate`, whose `Mirror` and `snapshot` these workers use): the copies run in worker
processes (``python -m sts_bridge.winif``), never in the agent's. Each keeps a mirror of the shadow's env, checked
against the shadow's streams and observation before every job. A newer job replaces the one under way (the human
clicked). The workers start at the first decision a human takes, so a run nobody takes over pays nothing. **The
agent's loop never waits on a worker** (the review, 2026-12-05): `Client.submit` only queues the job, and one thread a
worker does the writes, so a worker that is still starting (a pipe holds about 4 KB on Windows) or has stopped reading
holds up nothing but its own lines.

The protocol (JSON lines; stdout carries nothing else): ``{"op": "init", "model", "w_model", "v_model", "cfg",
"seed", "goal", "take", "policy", "values"}`` once, then ``{"op": "job", "id", <`estimate.snapshot`'s fields>,
"options": [a, ...], "worlds": [[k, det_seed], ...], "seconds", "max_plies"}`` (``options``: the env actions to
price; the snapshot's own ``actions`` are the env's history); the worker answers one ``{"id", "k", "a", "p", "why",
"plies"}`` per world and option (``p`` None: cut), or ``{"id", "error"}`` for a job it cannot start.
"""

from __future__ import annotations

import collections
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from .estimate import ACT, TURN, Mirror, recoverable, simple_policy

FLOOR = 3  # scalars' column (frozen: crates/sts-env/src/schema.rs; `estimate`'s ACT and TURN beside it)

WORLDS = 8  # determinized worlds an estimate averages over (every option in each)
PROCS = 4  # worker processes (`procs`)
MAX_PLIES = 96  # decisions a copy may take after the option before it is cut
SECONDS = 8.0  # a job's wall time: what has not come back by then is cut

_MASK64 = (1 << 64) - 1


def procs() -> int:
    """The worker processes of a machine: `PROCS`, fewer on a machine with fewer than twice as many CPUs."""
    return max(1, min(PROCS, (os.cpu_count() or 2) // 2))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def pct(p: float) -> str:
    """``p`` as the display's text: a percentage with one decimal, as the win-probability panel's."""
    return f"{100.0 * p:.1f}%"


def world_seeds(base: int, decision: int, n: int) -> list[int]:
    """The determinization seeds of an estimate's ``n`` worlds: a function of the advisor's ``base`` seed and the
    root's decision count alone (never of the game's seed), so an estimate is reproducible and two decisions draw
    different worlds."""
    from sts_env import splitmix64

    key = splitmix64((base ^ splitmix64(((decision << 2) | 3) & _MASK64)) & _MASK64)
    return [splitmix64(key ^ k) for k in range(n)]


def turn_start(turn: int, floor: int, prev_turn: int, prev_floor: int) -> bool:
    """Whether a decision at ``turn`` (0: out of combat) and ``floor`` is a turn start of a fight by the win-probability
    V's own rule (`wtrack.WTrack._turn_start`), given the decision before's turn and floor: in combat, and its fight's
    first decision (the one before out of combat or on another floor) or its turn above the one before's."""
    return turn > 0 and (prev_turn == 0 or floor != prev_floor or turn > prev_turn)


def won(terminal: str, act: int, goal: str) -> bool:
    """Whether the env's TERMINAL outcome is the run's goal (`estimate.GOALS`)."""
    return {"heart": terminal == "VICTORY" and act == 4, "act3": terminal == "VICTORY", "act1": terminal == "ACT_END"}[goal]


def follow(ep, prev_turn: int, prev_floor: int, act: int, policy, wnet, vnet, goal: str, take=None,
           max_plies: int = MAX_PLIES, deadline: float | None = None) -> dict:
    """Plays ``ep`` (an `EnvEpisode` copy that has taken the option) by ``policy(obs, mask) -> action`` (``take(ep,
    obs, mask, action)``'s kill in its place when it names one) to the first decision where a win-probability network
    is valid, or the run's end (module docs): ``{"p", "why", "plies"}``, ``why`` ``"map"`` (W), ``"turn"`` (V),
    ``"end"`` (0 or 1), or with ``p`` None a cut (``"plies"``, ``"truncated"``, ``"deadline"``). ``prev_turn``,
    ``prev_floor`` and ``act`` are the root's (the decision the option was taken at)."""
    plies = 0
    while True:
        if ep.done:
            t = ep.terminal
            if t is None:  # a truncation is a cut; the env's own ends (the stall rule, caps_lose) are losses
                if ep.truncated:
                    return {"p": None, "why": "truncated", "plies": plies}
                return {"p": 0.0, "why": "end", "plies": plies}
            return {"p": 1.0 if won(t, act, goal) else 0.0, "why": "end", "plies": plies}
        obs = ep.observation()
        mask, sc = obs["mask"][0], obs["scalars"][0]
        turn, floor, act = int(sc[TURN]), int(sc[FLOOR]), int(sc[ACT])
        if wnet.map_screen(obs, mask):
            return {"p": sigmoid(float(wnet.forward(obs, mask, stack="macro")[1])), "why": "map", "plies": plies}
        if turn_start(turn, floor, prev_turn, prev_floor):
            return {"p": sigmoid(float(vnet.forward(obs, mask, stack="macro")[1])), "why": "turn", "plies": plies}
        prev_turn, prev_floor = turn, floor
        if plies >= max_plies:
            return {"p": None, "why": "plies", "plies": plies}
        if deadline is not None and time.monotonic() > deadline:
            return {"p": None, "why": "deadline", "plies": plies}
        a = int(policy(obs, mask))
        if take is not None:
            try:
                k = take(ep, obs, mask, a)
            except BaseException as e:  # noqa: BLE001 - a panic too: this decision plays the policy's action
                if not recoverable(e):
                    raise
                k = None
            a = a if k is None else int(k)
        ep.step(a)
        plies += 1


class World:
    """One determinized world of a root (an `EnvEpisode` at a decision): `line` plays one option in it. Raises
    ValueError when the determinizer refuses the root (Runic Dome in combat)."""

    def __init__(self, root, det_seed: int):
        self.base = root.copy()
        sc = self.base.observation()["scalars"][0]
        self.turn, self.floor, self.act = int(sc[TURN]), int(sc[FLOOR]), int(sc[ACT])
        self.base.determinize(int(det_seed))

    def line(self, action: int, policy, wnet, vnet, goal: str, take=None, max_plies: int = MAX_PLIES,
             deadline: float | None = None) -> dict:
        ep = self.base.copy()
        ep.step(int(action))
        return follow(ep, self.turn, self.floor, self.act, policy, wnet, vnet, goal, take, max_plies, deadline)


def summarize(actions: list[int], results: list[dict], worlds: int) -> dict:
    """An estimate from its lines' results (``{"k", "a", "p", ...}``): per option ``{"p", "n", "cut", "sd"}``. An option
    with fewer than half of ``worlds`` decided has no number (``p`` None, ``n`` its decided worlds). The others' numbers
    are the means over the worlds decided for every one of them (``n``: how many; ``sd``: their spread), so two numbers
    shown are always of the same worlds, also once a line was cut; with fewer than half the worlds left in common,
    none has a number. ``cut``: the option's own worlds without a value."""
    need = max(1, (worlds + 1) // 2)
    by = {int(a): {} for a in actions}
    for r in results:
        if r.get("a") in by and r.get("p") is not None and r.get("k") is not None:
            by[r["a"]][int(r["k"])] = float(r["p"])
    enough = [a for a in by if len(by[a]) >= need]
    common = sorted(set.intersection(*(set(by[a]) for a in enough))) if enough else []
    out = {}
    for a, mine in by.items():
        if a in enough and len(common) >= need:
            ps = [mine[k] for k in common]  # (by world: the mean must not depend on the order the lines came back in)
            mean = sum(ps) / len(ps)
            out[a] = {"p": mean, "n": len(ps), "cut": worlds - len(mine),
                      "sd": math.sqrt(sum((p - mean) ** 2 for p in ps) / len(ps))}
        else:
            out[a] = {"p": None, "n": len(mine), "cut": worlds - len(mine), "sd": None}
    return out


def estimate(root, actions: list[int], seeds: list[int], policy, wnet, vnet, goal: str, take=None,
             max_plies: int = MAX_PLIES) -> dict:
    """An estimate in this process (tests, tools): every option of ``actions`` in every world of ``seeds``
    (`summarize`'s result, with the lines under ``"lines"``)."""
    results = []
    for k, s in enumerate(seeds):
        try:
            world = World(root, s)
        except BaseException as e:  # noqa: BLE001 - a panic too: that world is cut for every option
            if not recoverable(e):
                raise
            results += [{"k": k, "a": int(a), "p": None, "why": "error", "error": f"{type(e).__name__}: {e}"} for a in actions]
            continue
        for a in actions:
            try:
                results.append({"k": k, "a": int(a), **world.line(a, policy, wnet, vnet, goal, take, max_plies)})
            except BaseException as e:  # noqa: BLE001
                if not recoverable(e):
                    raise
                results.append({"k": k, "a": int(a), "p": None, "why": "error", "error": f"{type(e).__name__}: {e}"})
    return {**summarize(actions, results, len(seeds)), "lines": results}


class SimpleValues:
    """A deterministic stand-in for the W and V exports (tests; a worker's ``"values": "simple"``): map selection
    screens by the env's own columns and layout, the logit a fixed function of the whole observation (a digest of
    every table but the mask: a hand drawn otherwise, a monster hit once more, reads another value)."""

    def __init__(self):
        from sts_env import VecEnv
        from sts_env.layout import CHOOSE_OPTION_BASE, OPTION_ROWS

        sch = VecEnv(1, num_threads=1).schema()
        self.kind = sch.col("scalars", "decision_kind")
        self.map_kind = list(sch.enums["decision_kind"]).index("MAP")
        self.options = slice(CHOOSE_OPTION_BASE, CHOOSE_OPTION_BASE + OPTION_ROWS)

    def map_screen(self, obs, mask=None) -> bool:
        import numpy as np

        sc = np.asarray(obs["scalars"]).reshape(-1)
        mk = np.asarray(obs["mask"] if mask is None else mask).reshape(-1)
        return bool(sc[TURN] == 0 and sc[self.kind] == self.map_kind and mk[self.options].any())

    def forward(self, obs, mask=None, stack=None):
        from .estimate import obs_digest

        return None, 4.0 * int(obs_digest({k: v for k, v in obs.items() if k != "mask"})[:8], 16) / 2.0 ** 32 - 2.0


# ---- the worker ---------------------------------------------------------------------------------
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
    policy = mirror = take = wnet = vnet = None
    goal = "heart"
    job = None  # the job under way: its id, root, worlds and options left, the world in hand
    while True:
        msgs = []
        try:
            msgs.append(inbox.get(block=job is None))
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
                    # ``chest_rule``): autoplay follows the rule there, and so does the network that plays on in a world.
                    from .shadow import with_rules

                    policy = with_rules(policy, m)
                if m.get("values", "net") == "simple":
                    wnet = vnet = SimpleValues()
                else:
                    from .net import Net

                    wnet, vnet = Net.load(m["w_model"]), Net.load(m["v_model"])
                if m.get("take") and logits is not None:
                    from .take import kill_for

                    def take(ep, obs, mask, a, logits=logits):
                        return kill_for(ep, obs, mask, a, logits)
            elif m.get("op") == "job":
                job = None  # a newer job replaces the one under way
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
                job = {"id": int(m["id"]), "root": root, "worlds": collections.deque(m["worlds"]),
                       "actions": [int(a) for a in m["options"]], "left": collections.deque(), "world": None, "k": -1,
                       "deadline": time.monotonic() + float(m.get("seconds", SECONDS)),
                       "max_plies": int(m.get("max_plies", MAX_PLIES))}
        if job is None:
            continue
        if not job["left"]:
            if not job["worlds"]:
                job = None
                continue
            job["k"], seed = job["worlds"].popleft()
            job["left"] = collections.deque(job["actions"])
            try:
                job["world"] = World(job["root"], seed)
            except BaseException as e:  # noqa: BLE001 - that world is cut for every option, the worker lives on
                if not recoverable(e):
                    raise
                for a in job["left"]:
                    _send(out, {"id": job["id"], "k": job["k"], "a": a, "p": None, "why": "error",
                                "error": f"{type(e).__name__}: {e}"})
                job["left"].clear()
                continue
        a = job["left"].popleft()
        try:
            res = job["world"].line(a, policy, wnet, vnet, goal, take, job["max_plies"], job["deadline"])
        except BaseException as e:  # noqa: BLE001 - that line is cut (a panic too), the worker lives on
            if not recoverable(e):
                raise
            res = {"p": None, "why": "error", "error": f"{type(e).__name__}: {e}"}
        _send(out, {"id": job["id"], "k": job["k"], "a": a, **res})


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
class Client:
    """The agent's side of the workers: `submit` splits an estimate's worlds over them, and the finished estimate
    goes to ``on_result(job id, summary)`` (`summarize`'s, with ``"seconds"``) from a reader thread, once every line
    is back or at the job's deadline with those that are. Only the latest job counts: an older one's late lines are
    dropped. **`submit` never waits on a worker**: it queues the job and returns, and one writer thread a worker
    sends it (a worker that is still starting or no longer reads blocks that thread alone, which then sends only the
    newest job once it can). A dead worker only loses its lines; with none alive `submit` raises."""

    def __init__(self, init: dict, procs: int, on_result, log_path: Path | None = None):
        self.on_result = on_result
        self.lock = threading.Lock()
        self.pending: dict | None = None  # the latest job: id, actions, worlds, expected, results, t0, deadline, shares
        self.next_id = 1
        self.closed = False
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[k] = "1"
        self.err = open(log_path, "ab") if log_path else None
        self.procs, self.outbox = [], {}
        for _ in range(max(1, procs)):
            p = subprocess.Popen([sys.executable, "-m", "sts_bridge.winif"], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=self.err or subprocess.DEVNULL, env=env, text=True, bufsize=1)
            self.procs.append(p)
            self.outbox[p.pid] = queue.Queue()
            self.outbox[p.pid].put({"op": "init", **init})
            threading.Thread(target=self._writer, args=(p, self.outbox[p.pid]), daemon=True).start()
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

    def _writer(self, p, outbox: queue.Queue) -> None:
        """One worker's writes, in order, off the caller's thread (class docs). Of the jobs waiting behind a write
        only the newest is sent: the worker would drop the others for it anyway."""
        while True:
            m = outbox.get()
            while m is not None and m.get("op") == "job":
                try:
                    newer = outbox.get_nowait()
                except queue.Empty:
                    break
                m = newer
            if m is None or not self._write(p, m):
                return

    def submit(self, snap: dict, actions: list[int], seeds: list[int], seconds: float = SECONDS,
               max_plies: int = MAX_PLIES) -> int:
        """Starts the estimate of ``actions`` from snapshot ``snap`` (`estimate.snapshot`), one world per seed; the
        job's id. It replaces the job under way. Returns at once (class docs); raises RuntimeError when no worker is
        alive."""
        actions = [int(a) for a in actions]
        live = [p for p in self.procs if p.poll() is None]
        if not live:
            raise RuntimeError("the win-rate workers have exited (advisor_win_workers.log)")
        split = [(p, [[k, s] for k, s in enumerate(seeds) if k % len(live) == w]) for w, p in enumerate(live)]
        with self.lock:  # before the jobs are queued: a worker may answer at once
            jid, self.next_id = self.next_id, self.next_id + 1
            now = time.monotonic()
            self.pending = {"id": jid, "actions": actions, "worlds": len(seeds), "expected": len(seeds) * len(actions),
                            "results": [], "t0": now, "deadline": now + seconds + 2.0,
                            "shares": {p.pid: len(mine) * len(actions) for p, mine in split}}
        for p, mine in split:
            if mine:
                self.outbox[p.pid].put({"op": "job", "id": jid, **snap, "options": actions, "worlds": mine,
                                        "seconds": seconds, "max_plies": max_plies})
        return jid

    def _add(self, jid, results: list[dict], force: bool = False) -> None:
        done = None
        with self.lock:
            pend = self.pending
            if pend is None or pend["id"] != jid:
                return
            pend["results"] += results
            if force or len(pend["results"]) >= pend["expected"]:
                done = summarize(pend["actions"], pend["results"], pend["worlds"])
                done = {"wins": done, "seconds": round(time.monotonic() - pend["t0"], 3),
                        "errors": sorted({r["error"] for r in pend["results"] if r.get("error")})[:3]}
                self.pending = None
        if done is not None and not self.closed:
            self.on_result(jid, done)

    def _read(self, p) -> None:
        for line in p.stdout:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "error" in r and "k" not in r:
                # The worker could not start the job: its whole share is lost.
                with self.lock:
                    pend = self.pending
                    n = pend["shares"].get(p.pid, 0) if pend and pend["id"] == r.get("id") else 0
                self._add(r.get("id"), [{"p": None, "why": "error", "error": r["error"]}] * n)
                continue
            self._add(r.get("id"), [r])

    def _watch(self) -> None:
        """Finishes an estimate at its deadline with the lines it has (a worker died or hung)."""
        while not self.closed:
            time.sleep(0.25)
            with self.lock:
                late = self.pending["id"] if self.pending and time.monotonic() > self.pending["deadline"] else None
            if late is not None:
                self._add(late, [], force=True)

    def close(self) -> None:
        """Stops the workers (they hold nothing worth a goodbye: terminated, so a worker that no longer reads its
        pipe cannot hold the caller up either) and the threads."""
        self.closed = True
        for p in self.procs:
            self.outbox[p.pid].put(None)
            try:
                p.terminate()
            except OSError:
                pass
        t = time.monotonic() + 2.0
        for p in self.procs:
            try:
                p.wait(timeout=max(0.0, t - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
        if self.err is not None:
            try:
                self.err.close()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(_worker_main())
