"""The advisor's search-backed suggestion (a local addition, 2026-12-05; the user: "search-backed hints should be a
toggle"): while the human plays, the action the full-strength search would take at the decision on show
(`sts_bridge.search_torch`: the trainer's own search under a recipe, in torch), computed beside the agent and shown in
place of the network's own choice once it is there.

**Why a process of its own.** The search needs torch, which the agent's interpreter does not have (the checkout's
``.venv`` holds numpy and the engine; ``.venv-torch`` holds torch as well: `search_torch.PYTHON`). ``launch --search
full`` runs the whole agent under the torch interpreter and plays the search's action itself; here the agent stays
what it is and one worker process (``<torch python> -m sts_bridge.searchhint``) holds the networks and the search. It
is started the first time the suggestions are turned on (the bridge mod's key, ``selfsts.search``), so a run that
never asks pays nothing; the networks take a few seconds to load, once.

**One decision.** The worker keeps a mirror of the shadow's env (`estimate.Mirror`, as the win rates' workers: the
env's actions replayed with the bridge's resyncs, checked against the shadow's streams and observation), and at each
job runs `search_torch.TorchPlayer.root` on it: the same call ``--search full`` makes at that decision, with the same
seeds (the search's streams depend on ``--search-seed`` and the decision's index alone), so the suggestion is the action
autoplay under ``--search full`` would take there. A search under way is never interrupted; of the jobs that arrive
meanwhile only the newest is run (the human has moved on from the others).

**The agent's loop never waits on the worker**: `Client.submit` queues the job and returns, a writer thread sends it,
a reader thread hands each answer to ``on_result``.

The protocol (JSON lines; stdout carries nothing else): ``{"op": "init", "cfg", "seed", "job"}`` once (``job``:
`search_torch.full_job`'s keys), answered ``{"ready": true, "device", "seconds"}`` or ``{"ready": false, "error"}``;
then ``{"op": "job", "id", <`estimate.snapshot`'s fields>}``, answered ``{"id", "action", "policy", "searched",
"seconds"}`` (``policy``: the network's own action; ``searched`` false: a decision the search does not root, the
action is then the network's) or ``{"id", "error"}``.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def available(root, torch_dir=None, recipe=None) -> tuple[dict | None, str | None]:
    """What the advisor needs to start the worker from the checkout at ``root``: ``({"python": the torch interpreter,
    "job": `search_torch.full_job`'s keys}, None)``, or ``(None, why not)``: no torch environment, or a checkpoint
    missing. Imports no torch."""
    from . import search_torch

    py = Path(root).absolute() / search_torch.torch_python()
    if not py.exists():
        return None, (f"no torch environment at {py.parent.parent} (README.md, 'Playing with the search': "
                      "UV_PROJECT_ENVIRONMENT=.venv-torch uv sync --group bridge-torch)")
    try:
        job = search_torch.full_job(root, torch_dir, recipe)
    except ValueError as e:
        return None, str(e)
    return {"python": str(py), "job": job}, None


# ---- the worker ---------------------------------------------------------------------------------
def _send(out, obj: dict) -> None:
    out.write(json.dumps(obj) + "\n")
    out.flush()


def worker(inp=None, out=None) -> int:
    """The worker process's loop (module docs). Exits at the end of its input."""
    from .estimate import Mirror, recoverable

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
    mirror = player = None
    while True:
        m = inbox.get()
        # Of the jobs waiting, the newest alone (an init or the end of the input among them is not skipped).
        while m is not None and m.get("op") == "job":
            try:
                newer = inbox.get_nowait()
            except queue.Empty:
                break
            if newer is None or newer.get("op") != "job":
                inbox.put(newer)  # (never expected after the first job: taken up at the next turn of the loop)
                break
            m = newer
        if m is None:
            return 0
        if m.get("op") == "init":
            t0 = time.perf_counter()
            try:
                from . import search_torch

                mirror = Mirror(m["cfg"], int(m["seed"]))
                player = search_torch.from_job(m["job"], m["cfg"], log=lambda s: print(s, file=sys.stderr, flush=True))
                _send(out, {"ready": True, "device": str(player.device), "seconds": round(time.perf_counter() - t0, 2)})
            except BaseException as e:  # noqa: BLE001 - said, and the worker ends: there is nothing to search with
                if not recoverable(e):
                    raise
                import traceback

                print(traceback.format_exc(), file=sys.stderr, flush=True)
                _send(out, {"ready": False, "error": f"{type(e).__name__}: {e}"[:400]})
                return 1
        elif m.get("op") == "job":
            t0 = time.perf_counter()
            try:
                if mirror is None or player is None:
                    raise RuntimeError("no init")
                mirror.sync(m)
                ep = mirror.ep
                obs = dict(ep.observation())
                obs["mask"] = obs["mask"][0]
                r = player.root(ep, obs, len(m["actions"]))
                _send(out, {"id": m.get("id"), "action": int(r["action"]), "policy": int(r["policy_action"]),
                            "searched": bool(r["searched"]), "seconds": round(time.perf_counter() - t0, 3)})
            except BaseException as e:  # noqa: BLE001 - reported (a panic too), the worker lives on
                if not recoverable(e):
                    raise
                if mirror is not None:
                    mirror.actions = [-1]  # whatever state the failure left: replay next time
                if player is not None:
                    player._clear()
                _send(out, {"id": m.get("id"), "error": f"{type(e).__name__}: {e}"[:400]})


def _worker_main() -> int:
    # stdout is the protocol: anything else printed goes to stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    try:
        os.nice(5)  # the game's frames and the agent first
    except (AttributeError, OSError):  # no os.nice on Windows
        pass
    return worker(sys.stdin, proto)


# ---- the client (the agent's side) --------------------------------------------------------------
class Client:
    """The agent's side of the worker: started here (the networks load in the worker, off the agent's loop), `submit`
    queues a decision's snapshot and returns its job id at once, and each answer goes to ``on_result(job id, answer)``
    from a reader thread (an answer of an older job too: the caller knows which job it waits for). ``on_state(state,
    detail)`` says ``"ready"`` (``detail``: the worker's ready line) or ``"failed"`` (``detail``: why) once. ``state``
    is ``"loading"``, ``"ready"`` or ``"failed"``."""

    def __init__(self, python: str, init: dict, on_result, on_state=None, log_path: Path | None = None):
        self.on_result, self.on_state = on_result, on_state
        self.state, self.detail = "loading", None
        self.lock = threading.Lock()
        self.next_id = 1
        self.closed = False
        self.err = open(log_path, "ab") if log_path else None
        self.outbox: queue.Queue = queue.Queue()
        self.outbox.put({"op": "init", **init})
        self.proc = subprocess.Popen([python, "-m", "sts_bridge.searchhint"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.err or subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._writer, daemon=True).start()
        threading.Thread(target=self._read, daemon=True).start()

    def _writer(self) -> None:
        """The writes, in order, off the caller's thread. Of the jobs waiting behind a write only the newest is sent."""
        while True:
            m = self.outbox.get()
            while m is not None and m.get("op") == "job":
                try:
                    newer = self.outbox.get_nowait()
                except queue.Empty:
                    break
                m = newer
            if m is None:
                return
            try:
                self.proc.stdin.write(json.dumps(m) + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):
                return

    def _set(self, state: str, detail) -> None:
        with self.lock:
            if self.state != "loading":
                return
            self.state, self.detail = state, detail
        if self.on_state is not None and not self.closed:
            self.on_state(state, detail)

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "ready" in r:
                if r["ready"]:
                    self._set("ready", r)
                else:
                    self._set("failed", r.get("error") or "the worker could not load the search")
                continue
            if not self.closed and r.get("id") is not None:
                self.on_result(int(r["id"]), r)
        # The worker ended (its init failed, it was killed, the run is over).
        self._set("failed", "the search's worker process ended (advisor_search_worker.log)")

    def submit(self, snap: dict) -> int:
        """Queues the search of the decision of ``snap`` (`estimate.snapshot`); the job's id. Returns at once; raises
        RuntimeError when the worker is gone."""
        if self.state == "failed" or self.proc.poll() is not None:
            raise RuntimeError(self.detail if isinstance(self.detail, str) else "the search's worker process has ended")
        with self.lock:
            jid, self.next_id = self.next_id, self.next_id + 1
        self.outbox.put({"op": "job", "id": jid, **snap})
        return jid

    def close(self) -> None:
        """Stops the worker (terminated: it holds nothing worth a goodbye) and the threads."""
        self.closed = True
        self.outbox.put(None)
        try:
            self.proc.terminate()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        if self.err is not None:
            try:
                self.err.close()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(_worker_main())
