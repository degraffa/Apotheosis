"""A recorded run played back to the agent (a local addition, 2026-12-05): the messages of a run's folder
(``messages.ndjson``, with its ``job.json``) are handed to `agent.run_shadow` in their order, with no game and nothing
sent anywhere (the advisor's and the win bar's ports are left out of the job, the output goes to a temporary folder).
What a human did in the real game, with the real game's timing, is then followed by the code as it is now: where the
agent of the recording lost track and this one does not, the fix holds; where this one loses track, there is a case
to look at.

A poll (``wait``, ``state``) takes the recording's next message; a real command must be the recording's next real
command (the polls the recording's agent made before it are skipped), and where the recording's agent sent a real
command and this one only polls, the command is taken as a click of the human's after a few polls. The recording's
bridge mod is the one that answers: what a later version of the mod changed in the game (a card put back at its place
in the hand, version 20) is not in it.

    python -m sts_bridge.tests.recorded RUN_DIR [UNTIL_SECONDS] [--quiet] [--save=DIR]

``UNTIL_SECONDS``: the recording's clock to stop at; ``--quiet``: the agent's log lines are not printed as they come;
``--save=DIR``: the files the agent wrote (steps.ndjson, advisor_lost.json, its log) are copied there. The last line
printed is the result as JSON: the agent's report, the steps, what was read, and the last log lines.
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

from sts_bridge.agent import run_shadow

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path()
words = [a for a in sys.argv[2:] if not a.startswith("--")]
until = float(words[0]) if words else 1e18
QUIET = "--quiet" in sys.argv


def poll(c: str) -> bool:
    return c.startswith("wait") or c == "state"


class Recorded:
    def __init__(self):
        self.rows = []
        with open(run / "messages.ndjson") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except ValueError:
                    break  # (the last line, half written)
                if o["t"] > until:
                    break
                self.rows.append(o)
        self.i = 0
        self.logs, self.sent = [], []
        self.pending = None
        self.last = None
        self.closed = False
        self.awaiting = False
        self.t = 0.0
        self.t_recv = None
        self.stats = {"polls": 0, "real": 0, "skipped_polls": 0, "stalls": 0, "taken_as_clicks": [], "extra_recv": 0,
                      "drained": 0, "mismatch": None}
        self.stall = 0

    def log(self, msg: str) -> None:
        self.logs.append((round(self.t, 2), msg))
        if not QUIET:
            print(f"[{self.t:8.2f}] {msg[:400]}", flush=True)

    def _to(self, j: int) -> int:
        while j < len(self.rows) and "to_game" not in self.rows[j]:
            j += 1
        return j

    def send(self, command: str) -> None:
        self.sent.append(command)
        j = self._to(self.i)
        if j >= len(self.rows):
            self.closed = True
            return
        rec = self.rows[j]["to_game"]
        if poll(command):
            self.stats["polls"] += 1
            if poll(rec):
                self.i, self.stall, self.awaiting = j + 1, 0, True
                return
            # The old agent sent a real command here; this one waits.
            self.stall += 1
            self.stats["stalls"] += 1
            if self.stall <= 3:
                self.pending = self.last
                return
            self.stats["taken_as_clicks"].append((self.rows[j]["t"], rec))
            self.i, self.stall, self.awaiting = j + 1, 0, True
            return
        self.stats["real"] += 1
        k = j
        while k < len(self.rows) and not ("to_game" in self.rows[k] and not poll(self.rows[k]["to_game"])):
            if "to_game" in self.rows[k]:
                self.stats["skipped_polls"] += 1
            k += 1
        if k >= len(self.rows) or self.rows[k]["to_game"] != command:
            self.stats["mismatch"] = {"t": self.rows[min(k, len(self.rows) - 1)]["t"], "sent": command,
                                      "recorded": self.rows[k]["to_game"] if k < len(self.rows) else None, "at_poll_t": self.rows[j]["t"]}
            self.closed = True
            return
        self.i, self.stall, self.awaiting = k + 1, 0, True

    def recv(self):
        if self.closed:
            return None
        if self.pending is not None:
            m, self.pending = self.pending, None
            return m
        self.awaiting = False
        if self.i >= len(self.rows):
            self.closed = True
            return None
        o = self.rows[self.i]
        if "from_game" in o:
            self.i += 1
            self.t = o["t"]
            self.last = o["from_game"]
            return self.last
        self.stats["extra_recv"] += 1
        return self.last

    def drain(self, msg=None):
        if self.closed or self.awaiting or self.pending is not None:
            return msg
        while self.i < len(self.rows) and "from_game" in self.rows[self.i]:
            o = self.rows[self.i]
            self.i += 1
            self.t = o["t"]
            self.last = msg = o["from_game"]
            self.stats["drained"] += 1
        return msg


def main() -> int:
    job = json.loads((run / "job.json").read_text())
    for k in ("advisor_port", "w_port", "w_model", "v_model", "advisor_style", "hud_port"):
        job.pop(k, None)
    with tempfile.TemporaryDirectory() as out:
        job["out"] = out
        link = Recorded()
        try:
            r = run_shadow(job, link)
        except Exception:
            r = {"ok": False, "error": traceback.format_exc()[-3000:]}
        p = Path(out)
        steps = [json.loads(line) for line in open(p / "steps.ndjson")] if (p / "steps.ndjson").exists() else []
        lost = None
        if (p / "advisor_lost.json").exists():
            L = json.loads((p / "advisor_lost.json").read_text())
            lost = {"why": L["why"], "decision": L["decision"], "kind": L["kind"], "moves": [m[1] for m in L["moves"]][:10], "stay": L["stay"][:8]}
        files = sorted(x.name for x in p.iterdir())
        save = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--save=")]
        if save:
            import shutil
            Path(save[0]).mkdir(parents=True, exist_ok=True)
            for name in files:
                if name != "messages.ndjson" and (p / name).is_file():
                    shutil.copy(p / name, Path(save[0]) / name)
            (Path(save[0]) / "agent.log").write_text("".join(f"[{t:8.2f}] {m}\n" for t, m in link.logs))
    keep = ("ok", "outcome", "floor", "why", "class", "error")
    print(json.dumps({"run": run.name, "rows": len(link.rows), "read": link.i, "t_end": link.t, **{k: r[k] for k in keep if k in r},
                      "steps": len(steps), "human_steps": sum(1 for s in steps if s.get("human")),
                      "last_steps": [(s["i"], s["kind"], s["input"], s.get("human")) for s in steps[-14:]],
                      "stats": link.stats, "lost": lost, "files": files,
                      "logs": [(t, m[:260]) for t, m in link.logs][-14:]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
