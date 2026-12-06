"""Launches the real game through ModTheSpire with BaseMod and CommunicationMod, runs one job of
the agent in it, and closes the game when the agent writes its result.

    uv run python -m sts_bridge.launch --mode shadow --seed 1A2B3C [--ascension 0] [--policy random]
        [--character ironclad|silent|defect|watcher]
    uv run python -m sts_bridge.launch --policy net [--model runs/bridge/models/RUN] --seed-long N [--act1]

**The class** (``--character``; the multi-character port's bridge): the game is started as the run's class and the
shadow plays it (`agent.run_shadow`'s "The class"). With ``--policy net`` it is the network's (its ``agent.json``'s
``env_config.sts.character``, absent the Ironclad; a ``--character`` naming another is refused), else ``--character``
(default the Ironclad). A ``--w-model`` or ``--v-model`` of another class is refused (`class_refusal`); the default
display's exports are the Ironclad's, shown with the default network alone. An Ironclad run's job and commands are
those of before.

By default the shadow plays the whole run (the user's decision, 2026-10-07: Neow to the Heart, or
to the VictoryRoom after the Act-3 boss, after both at A20, or a death: the env's run episode, the
engine replica's ``stop`` none); ``--act1`` plays Act 1 only (Neow to the boss relic, or a death:
the bridge's first mode, the default until then; ``--full-run`` is accepted and changes nothing).
One game launch per run: the profile is rewritten before every launch (``gamedir``).

**The network** (``--policy net``): ``--model`` (an export directory, ``sts_train.export_numpy``'s,
or a prefix ``PREFIX.{json,npz}``; a relative path is the caller's cwd's) is resolved to an absolute
path before the game starts, since the agent runs in the game's directory (`net.resolve_model`); by
default `DEFAULT_MODEL`, the latest heart-run network (update it as better ones arrive:
notes/operations.md "The golden test"): since 2026-11-20 pi3c10, the final network (pi3 after ten rounds of combat
policy improvement, the tenth judged by W(p3c9): 0.9358 Heart kills greedy on 100,000 seeds), whose search the bridge
refuses by name (only its policy was fit: `search.UNTRAINED_CRITICS`), so it plays greedily (the launch line says why
the search is off); ``--model runs/bridge/models/pi3c7w_1794977703`` plays the default before it (pi3c7w, 0.9336 on
the same seeds), ``--model runs/bridge/models/pi3c6_1794958610`` pi3c6 (0.9305 on 80,000),
``--model runs/bridge/models/pi3_hiflat_s70750`` pi3 (0.9117), ``--model runs/bridge/models/ts_lra_105M`` the one
before that. A
missing export fails at once, the default's naming the ``rclone copy`` that fetches it.

**The win-probability display** (`sts_bridge.wtrack`; ``--w-model``): at each map selection screen the agent
evaluates a W fit's network (P(the run kills the Heart) under the play it was fit to: W(p3c10), the default network's
own; a fit of another network's play is said on the launch line, `DEFAULT_W_NOTE` / `DEFAULT_V_NOTE`; the points
inside fights are pi3c10's own V, vp_c10) on the shadow's
observation, and the bridge mod (version 10) draws the series as a sparkline with the latest value,
``xx.x%``, on the right of the window; ``w.ndjson`` records it. Display only: the play is the same with it on
or off. By default it is on with the default network in a whole A20 heart run (``--ascension 20``, neither
``--act1`` nor ``--act3-only``: the runs its W was fit on) when `DEFAULT_W_MODEL` is in the checkout (missing,
launch prints the ``rclone copy`` that fetches it and plays on without it), off with another ``--model`` or
another run; ``--w-model PATH`` names a W export (shown whatever the run), ``--w-model none`` turns it off. It
needs no ``--hud``: launch passes the overlay's port whenever either is on. **Inside a fight** (``--v-model``; the
user, 2026-11-17) the series goes on at the start of each of the player's turns from a second export, the
win-probability V (the same probability, fit inside fights), so the value and the line move during a fight; a heart
run that ends adds the truth as the last point (1 at the Heart's kill, else 0). By default `DEFAULT_V_MODEL` with the
default display (missing, launch prints the ``rclone copy`` that fetches it and the display shows the map screens
alone); with a named ``--w-model`` none unless ``--v-model PATH`` names one; ``--v-model none`` turns it off.

**Heart runs by default** (the user's decision, 2026-10-07): the final act is on, in the game (the
profile's ``_WIN`` overlay, `gamedir`) and in the shadow (`shadow`): the keys from Act 1 on, and in a
full run holding all three at the Act-3 boss, SpireHeart's door into Act 4 (TheEnding) to the Heart
(``VICTORY`` with ``heart_killed`` when it dies). A network must have encoding draft 10 for it
(`net.heart_run_refusal`: refused before the game starts) and the bridge mod version 4.
``--act3-only`` is the bridge as it was before: the pinned profile alone, the final act off, a full
run's win at Act 3's VictoryRoom.

**The HUD** (`sts_bridge.hud`; off unless ``--hud``, the user's decision of 2026-10-08: its rollout
workers kept the laptop busy and warm): with ``--hud`` launch picks a free UDP port on 127.0.0.1 and
passes it to the game's JVM (``-Dselfsts.hud.port``, which the bridge mod's render-only overlay
listens on: version 5, 6 for the larger text) and to the agent's job (``hud_port``); the agent sends
the panel's stats there (the free-kill set, the fight's and the run's win odds from ``--hud-procs``
rollout worker processes). Without it (the default; ``--no-hud`` says so explicitly): no port, no
packets, no rollouts (the HUD's free-kill detector neither). An older mod jar just drops the packets.

**Secret Portal's gate** (on unless ``--no-open-portal``): the game offers Secret Portal only after
800 s of playtime and the simulator always does (docs/DEVIATIONS.md R-PORTAL). Launch passes
``-Dselfsts.portal=open``, and the bridge mod (version 8) opens the gate for the shrine roll alone, so
the agent never holds on the Act-3 map; an older jar, or ``--no-open-portal``, keeps the game's gate,
and the agent holds until the clock passes it (`agent.hold_for_portal`).

**Free kills** (`sts_bridge.take`; on unless ``--no-take-free-kills``, the network's policy only):
where the network's action would draw the training's free-kill penalty (a card play outside a
non-empty free-kill set and not exempt, or END TURN without its exemption; potions never), the
bridge plays a kill of the set instead (the network's likeliest), in the simulator's prediction
too; ``result.json``'s ``free_kills_taken`` lists them and the summary counts them. The plays left
alone include a non-killing play the counter relics exempt (one advancing Pen Nib, Nunchaku, Ink
Bottle or Sundial).

**Search at play time** (`sts_bridge.search`; ``--policy net``; the user, 2026-10-08: search when the
agent plays counts toward the goal): the trainer's lookahead (the evaluation's ``lookahead`` mode) run
on copies of the shadow's env with the numpy network: at a searched decision every legal action's
line is played out by the network (in combat to the turn's end, out of combat to the next fight over
K determinized worlds) and the act is the argmax of the logits plus ``beta`` times the lines' values.
``--search off|combat|all`` or any other ``--search-kinds`` value (a kind list, ``-KIND`` removing one:
``all,-SHOP``; `search_spec`; Match and Keep is never searched, whatever the value or the export says: the
user, 2026-10-20, `search.kind_names`) (default: the network's own trained setting: its run's ``--search-kinds``
when it trained with the search, else off), ``--search-k`` (the out-of-combat worlds),
``--search-beta`` and ``--search-macro-beta``, ``--search-max-plies`` and
``--search-macro-max-plies`` (the lines' caps; each default the export's, `search.configure`),
``--search-combat-k`` and ``--search-horizon-turns`` (the combat roots' worlds and the lines' turn horizon,
e.g. ``--search-combat-k 24 --search-horizon-turns 2 --search-max-plies 16``, near the deep recipe of
2026-10-10 without its adaptive expansion, which the bridge does not port; every legal option of every
searched out-of-combat root is expanded, the DECK_SELECT top-m and its knobs of before 2026-11-06 retired),
``--search-procs`` (worker processes for a root's lines, default `SEARCH_PROCS`; the same choices
sooner) and ``--search-seed``. The free-kill take applies after the search. ``result.json``'s
``search`` and the summary's header and footer record it; the HUD shows it with its time per
decision. The simulator's prediction of the run (its own play of the seed before the game starts, compared with the
real run at its end) is off unless ``--predict`` (the user, 2026-11-19; until then it was on without the search);
``--predict-auto`` is that older rule, which `sts_bridge.batch` asks for.

Outputs go to
``runs/bridge/<name>_<unix seconds>/``: ``job.json``, ``result.json``, the agent's ``agent.log`` (also
printed as it grows, ``[agent]``: Secret Portal's hold on the map, Calling Bell's tip, resyncs) and
``messages.ndjson`` (every message exchanged), ``game.log`` (the game's and ModTheSpire's
output), ``hud.ndjson`` (each panel sent and each win estimate), ``w.ndjson`` (the win-probability series) and ``summary.txt`` (``sts_bridge.summary``'s table of the run, also printed when the game
has closed; ``--no-summary`` skips it). Exit 0 when the agent's result says ok, 1 otherwise, 2 on
a timeout or a launch failure.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import gamedir, seeds

# The default --timeout: an Act 1 takes about 4 minutes (about 1 s per engine input with the
# comparisons), a whole run several times that, plus up to about 5 minutes waiting for Secret
# Portal's playtime gate (agent.hold_for_portal).
TIMEOUT = {"act": 600.0, "run": 10800.0}
# The default --timeout under --advise (a human plays at their own pace).
ADVISE_TIMEOUT = 43200.0
# The default --timeout under --search full (one A20 heart run took ~67 min of search on an M1 Max's GPU; the CPU is slower).
SEARCH_FULL_TIMEOUT = 86400.0

# The advisor's style file, relative to the checkout's root (optional; `sts_bridge.advisor`): read again whenever it
# changes, so the marks' look can be tuned while the game runs.
ADVISOR_STYLE = "runs/bridge/advisor_style.json"

# The default network, relative to the checkout's root, and where the bucket keeps it (the current one at the end of
# this comment). From 2026-10-12 to 2026-11-16:
# `ts_lra_1791776894`'s final `agent.pt` (104.9M steps in the run's own count, its raw weights; ts_ctrl's final
# continued with the LR annealed 1e-4 -> 0 and the EMA beside it; ts_ctrl is ts_wing's final continued with a second
# anneal; ts_wing's architecture and encoding: schema 1.20, encoder draft 11 with history=1, `--combat-exit
# const_diff`): Heart kills from Neow at A20 0.763 greedy on 2,048 VALN seeds (+1.5 over
# ts_ctrl's final, +4.8 over ts_wing's). It plays with its own search by default (every decision kind, the two chains,
# K 4 worlds at combat roots, the combat exit term C 3 with potions and max HP reset; the bridge prices the term since
# b252). Before it (2026-10-11 to 10-12) ts_wing's final (`ts_wing_1791734014`, 157.3M; 0.715 greedy, 0.801 under its
# own search on 1,024; `runs/bridge/models/ts_wing_157M`, from `r2:xxxxxx/runs/ts_wing_1791734014/numpy`: pass it
# with --model), and before that (2026-10-09 to 10-11) the two-stack recipe's 8-rank run
# `ts_shared_k4_r8b_1791570872` at `ckpt_249036800.pt` (greedy 0.476; `runs/bridge/models/ts_k4_r8b_249M_search`,
# from `r2:xxxxxx/runs/ts_shared_k4_r8b_1791570872/numpy_ckpt_249036800_search`), its 235.9M and final, H1's final
# (`h1_1791463307`, 499.9M steps; greedy 31.1% Heart kills from Neow on 2,048 val seeds;
# `runs/bridge/models/h1_500M_search`), H1's 118M (2026-10-08, the user's decision: 17.7% greedy, 26% with its
# search), run500c's final grown to draft 10, and run500b's 144M. Update both as better heart networks arrive
# (notes/operations.md "The golden test").
#
# Since 2026-11-16 (the user): pi3, `net_hiflat_s70750.pt` (sha256 ff7b109f...; draft 15, kind3 policy heads, the W
# tower; `r2:xxxxxx/data/pi3/pi3/`): 0.9117 Heart kills from Neow at A20 greedy on 80,000 seeds (0.9106 on the play
# tests' 2,048). Its trained search is not ported to the bridge, so it plays greedily (`search_job` turns the search off
# and says why; notes/communication-mod-notes.md "2026-11-16"). ts_lra's final, the default before it, stays reachable as
# `--model runs/bridge/models/ts_lra_105M` (`r2:xxxxxx/runs/ts_lra_1791776894/numpy`).
#
# Since 2026-11-20 (the user: the final triplet pi3c10 + W(p3c10) + vp_c10, all three pi3c10's own fits): pi3c10,
# `data/vpwin/pi3c/runs/pi3c10_1795090177/final.pt` (sha256 fdb4c5b8b519d589...), the final network of the lineage:
# round 10 of combat policy improvement (rounds 8-10 from pi3c7w, the judge refit every round or two: round 10's
# W(p3c9)); pi3's architecture, exported by pi3c7w's command; 0.9358 Heart kills greedy on 100,000 val seeds
# (+0.22 (0.09) over pi3c7w's 0.9336 on the same seeds; its own natural games 0.9371 of 1.8M; the recipe's plateau,
# notes/research.ideas.md 2026-11-19 and 2026-11-20). Greedy, as pi3c7w (below): a policy-only fit, its critics pi3's
# (`search.UNTRAINED_CRITICS`). pi3c7w stays reachable as `--model runs/bridge/models/pi3c7w_1794977703`
# (`r2:xxxxxx/data/vpwin/pi3c/runs/pi3c7w_1794977703/numpy`).
#
# From 2026-11-18 ~12:00 UTC to 2026-11-20 (the user, passed on by session self-sts-ac: the triplet pi3c7w + W(p3c6) +
# vp_c7): pi3c7w, `data/vpwin/pi3c/runs/pi3c7w_1794977703/final.pt` (sha256 384d40688b315114...): round 7 of combat
# policy improvement from pi3c6, its labels judged by W(p3c6) (the refit judge); pi3c6's record, so pi3's architecture
# and export command; 0.9330 Heart kills greedy on 80,000 seeds (+0.24 (0.09) over pi3c6, +2.13 over pi3). Greedy, as
# pi3c6 (below): a policy-only fit, its critics pi3's (`search.UNTRAINED_CRITICS`). pi3c6 stays reachable as
# `--model runs/bridge/models/pi3c6_1794958610` (`r2:xxxxxx/data/vpwin/pi3c/runs/pi3c6_1794958610/numpy`).
#
# From 2026-11-18 (the user: "very likely ... the final or penultimate greedy network of this entire training saga"):
# pi3c6, `data/vpwin/pi3c/runs/pi3c6_1794958610/final.pt` (sha256 dbdc47ba88b84954...): pi3 after six rounds of combat
# policy improvement from measured action values (its macro play anchored to pi3's); pi3's record with `model`
# replaced, so pi3's architecture, arguments and export command; 0.9305 Heart kills from Neow at A20 greedy on 80,000
# seeds (pi3 0.9117: +1.88 (0.11)). Greedy: **its own critics were never refit** (pi3's heads, frozen, under a trunk
# that moved), so nothing shown to the user may read them, and the search its export inherited from pi3 was never
# measured for it. The bridge reads a policy export's critics in its search alone, which `search.unsearchable` refuses
# for this export by name (`search.UNTRAINED_CRITICS`: a guard, whatever becomes of pi3's unported search settings; in
# the simulator the trainer's combat search with these critics does win, 96.58% with the staged macro search on a
# separate W), and the display's W and V are separate exports. pi3, the default before it, stays reachable as
# `--model runs/bridge/models/pi3_hiflat_s70750` (`r2:xxxxxx/data/pi3/pi3/numpy_hiflat_s70750`).
#
# Since 2026-12-02 the three defaults are the triplet's re-exports after the switch (schema 2.0, encoder draft 16; the
# `_s2` directories, r2 `numpy_s2/` beside each fit): the switch's migrated checkpoints of 2026-11-23 (every compare
# PASS; r2 `runs/switch-ref/migrated/`) exported by 2026-11-20's commands, W's init pi2_route migrated with them. The
# pre-switch exports (the names without `_s2`) are refused by `Net` since the switch landed (2026-11-24).
DEFAULT_MODEL = "models/pi3c10"
DEFAULT_MODEL_R2 = "r2:xxxxxx/data/vpwin/pi3c/runs/pi3c10_1795090177/numpy_s2"
# The win-probability display's network tied to the default one (`sts_bridge.wtrack`): since 2026-11-20 the W fit
# wfit_p3c10_1795153427 (final.pt sha256 602babeb83a2de45...), pi3c10's own: W(p3c9) (the round-10 judge, itself
# W(p3c6) refit on pi3c7w's then pi3c9's games) resumed for one pass over 17M of pi3c10's games with deviations (lr
# 6e-6; init pi2_route.pt), whose W is P(the run kills the Heart) under **pi3c10's** play in whole A20 heart runs (on
# 711,837 held-out games of pi3c10, predicted less realized: -0.15 points over every row, -0.34 at a game's first
# row, held BCE 0.11147, ECE 0.0016; W(p3c9) on the same games +0.14, -0.24, 0.11150, 0.0014: a tie, kept as the
# final policy's own fit; notes/research.ideas.md 2026-11-20 06:10 UTC). With the default network, such a run and no
# --w-model it is on when the export is in the checkout (else launch prints the line that fetches it and plays on).
# **A new default network without a fit of its own** (the user's rule, 2026-11-18, asked for pi3c6; before it the
# rule was None): the display keeps the previous network's fit and the fit's note (`DEFAULT_W_NOTE`,
# `DEFAULT_V_NOTE`) says on the launch line whose play it describes; None (not shown by default) only when there is
# no fit worth showing. A note is None when the fit is the default network's own, as both are since 2026-11-20.
# Before it, from 2026-11-18 to 11-20: wfit_p3c6_1794969734 (`r2:xxxxxx/data/pi3/wfit/runs/wfit_p3c6_1794969734/numpy`),
# pi3c6's: W(p3f) resumed for one pass over 16M fastgen games of pi3c6 (on held-out games of pi3c6 -0.41 points at
# a game's first row, +0.03 over the natural rows, +0.15 over every row, ECE 0.0015; research.ideas 2026-11-18 03:05
# UTC); beside pi3c7w (the default from 2026-11-18 ~12:00 UTC) it carried the note "fit to pi3c6's play: within a
# point for this network" (-0.55 at a game's first row on pi3c7w's games). From 2026-11-16 to 11-18 W(p3f), pi3's.
DEFAULT_W_MODEL = "models/w_p3c10"
DEFAULT_W_MODEL_R2 = "r2:xxxxxx/data/pi3/wfit/runs/wfit_p3c10_1795153427/numpy_s2"
DEFAULT_W_NOTE = None
# The display's network inside a fight, tied to the default one as W is (`sts_bridge.wtrack` "What V is"): since
# 2026-11-20 (the final triplet) vp_c10_1795162871 (final.pt sha256 8556efc751ed0d8d...), pi3c10's own: vp_c7 resumed
# for one pass over the turn starts of 4M of pi3c10's games (250,000 of them held out), its targets the 4-reroll mean
# of W(p3c10) at the next map screen (0 at a death, 1 at the Heart's kill); on 40.6M held-out turn starts bias +0.06
# points, ECE 0.0006, every act within 0.1 (vp_c7 on the same rows +0.04, ECE 0.0012, Act 1 -0.34; research.ideas
# 2026-11-20 09:58 UTC). So the in-fight points and the map screens' W read one network's play, as under vp_c7 beside
# pi3c7w (Acts 1-2 level on two fake-game runs then; late in a run whose W is low the line can still jump at a
# fight's first turn: wtrack's module docs). On with the default display when the export is in the checkout (else
# launch prints the line that fetches it and the display shows the map screens alone). A better fit is a file swap:
# the same format (`export_numpy --w-fit`, init pi3's net_hiflat_s70750.pt), these two names. None: no V for the
# default. Before it: vp_c7_1794985723 (pi3c7w's V, 2026-11-18 to 11-20: vp_pol resumed on 1.75M of pi3c7w's games,
# targets W(p3c6); `r2:xxxxxx/data/vpwin/fit/runs/vp_c7_1794985723/numpy`); vp_pol_1794883043 (pi3's V;
# `r2:xxxxxx/data/vpwin/fit/runs/vp_pol_1794883043/numpy`).
DEFAULT_V_MODEL = "models/v_c10"
DEFAULT_V_MODEL_R2 = "r2:xxxxxx/data/vpwin/fit/runs/vp_c10_1795162871/numpy_s2"
DEFAULT_V_NOTE = None
# The classes a run can play (``--character``: the env's names, `compare.PLAYER_CLASS`).
CHARACTERS = ("ironclad", "silent", "defect", "watcher")
# The search's worker processes by default (measured on the M1 Max, H1 118M, 300 A20 decisions: 32 s of
# search in the agent's process, 19 s with 2 workers, 12 s with 4, 10 s with 6; the game and the HUD's
# estimate workers share the cores).
SEARCH_PROCS = 4


def fetch_line(r2: str, path: Path) -> str:
    """What to do about a default export missing from the checkout (``path``; ``r2``: where the bucket keeps it)."""
    return f"it ships with the release at {path}: clone or download the release again (README.md)"


def model_path(spec: str | None, cwd: Path | None = None) -> str:
    """``--model`` as the absolute path the job carries (`net.resolve_model`; the default
    `DEFAULT_MODEL` in this checkout). Raises SystemExit with what to do when it is missing, and
    on a W fit's export (``w_fit``: the display's network, ``--w-model``)."""
    from .net import model_files, resolve_model

    if spec:
        try:
            path = resolve_model(spec, cwd)
        except FileNotFoundError as e:
            raise SystemExit(f"--model {spec}: {e}") from None
        try:
            w_fit = json.loads(model_files(path)[0].read_text()).get("w_fit")
        except (OSError, ValueError):
            w_fit = None  # (unreadable: Net.load says why)
        if w_fit:
            from .wtrack import ROWS

            what, opt = ("a win-probability V's export", ROWS["turn_start"]) if w_fit.get("rows") == "turn_start" else \
                ("a W fit's export", ROWS["map_screen"])
            raise SystemExit(f"--model {spec}: {what} (agent.json's w_fit: its W is a win probability, its policy "
                             f"heads were never fit): pass it as {opt}")
        return str(path)
    path = gamedir.repo_root() / DEFAULT_MODEL
    try:
        return str(resolve_model(path))
    except FileNotFoundError:
        raise SystemExit(
            f"the default network {DEFAULT_MODEL} is not in this checkout: {fetch_line(DEFAULT_MODEL_R2, path)}\n"
            "or pass --model (README.md)") from None


def w_model_path(spec: str | None, model: str, root: Path | None = None, cwd: Path | None = None,
                 heart_a20: bool = True, character: str = "ironclad") -> tuple[str | None, str | None]:
    """``--w-model`` resolved against the policy's export ``model`` (an absolute path, `model_path`'s): ``(the W export's
    absolute path, or None for no display; a line for the terminal, or None)``. ``none`` turns the display off. A path is
    that export, which must be a W fit's (`wtrack.refusal`; SystemExit naming why) of the run's ``character``
    (`class_refusal`), whatever the run. Not given:
    `DEFAULT_W_MODEL` when ``model`` is the default network's export (``root``'s, default this checkout's: the W fit is
    P(win) under one network's play, the default's own or, said by `DEFAULT_W_NOTE`, its predecessor's; it is
    shown for no other network) and the run is a whole A20 heart run (``heart_a20``: the runs
    the fit is P(kill the Heart) of) and the W export is there; missing, no display and the ``rclone copy`` line that
    fetches it (the launch goes on); another network or another run, no display."""
    from .net import resolve_model
    from .wtrack import refusal

    if spec is not None and spec.strip().lower() == "none":
        return None, None
    if spec:
        try:
            path = resolve_model(spec, cwd)
        except FileNotFoundError as e:
            raise SystemExit(f"--w-model {spec}: {e}") from None
        why = refusal(path) or class_refusal(path, character)
        if why:
            raise SystemExit(f"--w-model {spec}: {why}")
        return str(path), None
    if not heart_a20 or not DEFAULT_W_MODEL:  # (None: a default network without a W fit)
        return None, None
    root = gamedir.repo_root() if root is None else Path(root)
    try:
        default = resolve_model(root / DEFAULT_MODEL)
    except FileNotFoundError:
        return None, None
    if os.path.realpath(model) != os.path.realpath(default):
        return None, None
    path = root / DEFAULT_W_MODEL
    try:
        path = resolve_model(path)
    except FileNotFoundError:
        return None, (f"no win-probability display: its network {DEFAULT_W_MODEL} is not in this checkout; "
                      f"{fetch_line(DEFAULT_W_MODEL_R2, path)}")
    why = refusal(path)
    if why:
        return None, f"no win-probability display: {DEFAULT_W_MODEL}: {why}"
    return str(path), None


def v_model_path(spec: str | None, w_model: str | None, w_default: bool, root: Path | None = None,
                 cwd: Path | None = None, character: str = "ironclad") -> tuple[str | None, str | None]:
    """``--v-model`` (the display's points inside a fight) resolved beside the display's W export ``w_model``
    (`w_model_path`'s; None: no display): ``(the V export's absolute path, or None for the map screens alone; a line for
    the terminal, or None)``. ``none`` turns the points inside a fight off. A path is that export, which must be a
    win-probability V's (`wtrack.refusal`; SystemExit naming why) of the run's ``character`` (`class_refusal`) and needs
    the display on (SystemExit). Not given:
    `DEFAULT_V_MODEL` when the display is the default one (``w_default``: ``--w-model`` not given, so ``w_model`` is the
    default display's W in a whole A20 heart run: V, like W, is one network's play, shown with the default alone) and the V export is there
    (``root``'s, default this checkout's); missing, the map screens alone and the ``rclone copy`` line that fetches it;
    a named ``--w-model``, no V unless named."""
    from .net import resolve_model
    from .wtrack import refusal

    if spec is not None and spec.strip().lower() == "none":
        return None, None
    if spec:
        if not w_model:
            raise SystemExit(f"--v-model {spec}: the win-probability display is off (--v-model adds a fight's turns to it: "
                             "name its W export with --w-model, or play the default network's whole A20 heart run)")
        try:
            path = resolve_model(spec, cwd)
        except FileNotFoundError as e:
            raise SystemExit(f"--v-model {spec}: {e}") from None
        why = refusal(path, "turn_start") or class_refusal(path, character)
        if why:
            raise SystemExit(f"--v-model {spec}: {why}")
        return str(path), None
    if not w_model or not w_default or not DEFAULT_V_MODEL:  # (None: a default network without a V fit)
        return None, None
    root = gamedir.repo_root() if root is None else Path(root)
    path = root / DEFAULT_V_MODEL
    try:
        path = resolve_model(path)
    except FileNotFoundError:
        return None, (f"the win-probability display shows the map screens alone: its network inside fights "
                      f"{DEFAULT_V_MODEL} is not in this checkout; {fetch_line(DEFAULT_V_MODEL_R2, path)}")
    why = refusal(path, "turn_start")
    if why:
        return None, f"the win-probability display shows the map screens alone: {DEFAULT_V_MODEL}: {why}"
    return str(path), None


def class_refusal(model: str | Path, character: str) -> str | None:
    """Why the export at ``model`` cannot be the display's W or V of a run of ``character`` (a W or V is P(win) under
    one class's play: `net.export_character`), or None."""
    from .net import export_character

    try:
        theirs = export_character(model)
    except (OSError, ValueError) as e:
        return f"cannot read its agent.json ({e})"
    if theirs != character:
        return f"an export of the {theirs}'s play (its agent.json's env_config), the run plays the {character}"
    return None


def search_spec(value: str) -> str:
    """``--search``'s type: ``off`` or a ``--search-kinds`` value (``combat``, ``all``, a kind list, ``-KIND`` removing
    one: `search.parse_kinds`), checked by name before the game starts and kept as given."""
    from .search import KIND_NAMES, parse_kinds

    if not value.strip():
        raise argparse.ArgumentTypeError("an empty --search: off, combat, all or a --search-kinds value")
    if value not in ("off", "full"):  # (full: the trainer's own search, `search_torch`)
        try:
            parse_kinds(value, list(KIND_NAMES))
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
    return value


def search_job(model: str, args) -> dict:
    """The job's search keys (`agent.run_shadow`'s docs) from ``--search`` and its knobs: the kinds
    searched resolved against the export (``search``: ``off`` when the network trained without the
    search and none was asked for), the knobs given, the worker processes and the seed. Raises
    ValueError on a setting out of range (before the game starts)."""
    from .net import model_files
    from .search import configure, unsearchable

    if args.search == "full":
        # The full-strength search by the trainer's own code (`search_torch`): the recipe and the torch checkpoints, the
        # interpreter that has torch (`agent_command`'s ``python``); the numpy search's knobs do not apply.
        from .search_torch import full_job, torch_python

        root = gamedir.repo_root()
        out = {**full_job(root, args.search_torch_dir, args.search_recipe, args.search_device), "search_seed": args.search_seed,
               "search_python": str(Path(args.search_python).absolute() if args.search_python else root / torch_python())}
        # The search plays its own torch checkpoint (pi3c10's): the shadow, the taker and the HUD read --model's export,
        # so another --model would pair a network with the observations of another.
        if getattr(args, "model", None):
            from .net import resolve_model

            default = gamedir.repo_root() / DEFAULT_MODEL
            if not default.exists() or os.path.realpath(resolve_model(args.model)) != os.path.realpath(resolve_model(default)):
                raise ValueError(f"--search full plays the default network's own checkpoint ({DEFAULT_MODEL}): drop --model "
                                 f"{args.model}")
        if not Path(out["search_python"]).exists():
            raise ValueError(f"--search full runs the agent with an interpreter that has torch, and {out['search_python']} is not "
                             "there: `UV_PROJECT_ENVIRONMENT=.venv-torch uv sync --group bridge-torch` in the checkout (its own "
                             "environment: the main .venv stays torch-free), or --search-python PATH")
        return out
    meta = json.loads(model_files(model)[0].read_text())
    knobs = {"search_k": args.search_k, "search_beta": args.search_beta, "search_macro_beta": args.search_macro_beta,
             "search_max_plies": args.search_max_plies, "search_macro_max_plies": args.search_macro_max_plies,
             "search_combat_k": args.search_combat_k, "search_horizon_turns": args.search_horizon_turns}
    kw, kinds, src = configure(meta, args.search, *knobs.values())
    if args.search_procs < 0:
        raise ValueError(f"--search-procs {args.search_procs}: 0 or more")
    out = {"search": kinds or "off", **{k: v for k, v in knobs.items() if v is not None}}
    if not kinds and args.search in (None, "default"):  # the network searched in training, the bridge cannot: say why
        trained = kw.get("searched_in_training", ((meta.get("model") or {}).get("args") or {}).get("search"))
        why = unsearchable(kw, meta) if trained not in (None, "none") else None
        if why:
            out["search_refused"] = why
    if kinds:
        out.update(search_procs=args.search_procs, search_seed=args.search_seed,
                   search_settings={k: kw.get(k) for k in ("beta", "macro_beta", "macro_k", "horizon", "max_plies",
                                                            "macro_max_plies", "take_free_kills", "close_on_win", "chains",
                                                            "c_w", "macro_hp_scale", "combat_k", "horizon_turns",
                                                            "combat_exit", "combat_exit_const", "combat_exit_reset")},
                   search_source=src)
    return out


def search_line(search: dict) -> str:
    """The launch line's words on the search."""
    if search.get("search") == "full":
        return (f", search full (the trainer's own search in torch on {search.get('search_device')}: recipe "
                f"{search.get('search_recipe')}; slow: seconds to minutes a decision)")
    if search.get("search") == "off":
        return ", search off" + (f" (its trained search cannot run in the bridge: {search['search_refused']})"
                                 if search.get("search_refused") else "")
    st = search.get("search_settings") or {}
    chains = f", chains {st['chains']}" if st.get("chains") not in (None, "step") else ""
    if (st.get("combat_exit") or "w") != "w":  # the combat exit term (sts_bridge.search's module docs)
        chains += (f", exit {st['combat_exit']} (C {st.get('combat_exit_const') if st.get('combat_exit_const') is not None else 3.0}"
                   f", resetting {st.get('combat_exit_reset') or 'potions,max_hp'})")
    horizon = f", {st['horizon_turns']} turns, {st.get('max_plies')} plies" if (st.get("horizon_turns") or 1) > 1 else ""
    return (f", search {search['search']} (K {st.get('macro_k')}, combat K {st.get('combat_k') or 1}{horizon}{chains}, beta "
            f"{st.get('beta')}, every legal option, {search.get('search_procs')} worker processes)")


def desktop_mode() -> tuple[int, int] | None:
    """The size of the display a full-screen game fills (``--fullscreen``), or None where it is not known: on Linux
    the primary output's current mode as ``xrandr`` gives it (the first connected output's without a primary)."""
    import re

    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = None
    for line in out.splitlines():
        m = re.match(r"\S+ connected( primary)? (\d+)x(\d+)\+", line)
        if m and (found is None or m.group(1)):
            found = (int(m.group(2)), int(m.group(3)))
            if m.group(1):
                break
    return found


def desktop_refresh() -> float | None:
    """The refresh rate of the display `desktop_mode` names (``--match-refresh``), or None where it is not known:
    the rate ``xrandr`` marks as current (``119.86*+``) under the primary output (the first connected one without
    a primary)."""
    import re

    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found, primary, here = None, False, None  # the rate found, whether it is the primary's, the output being read
    for line in out.splitlines():
        m = re.match(r"\S+ (dis)?connected( primary)?", line)
        if m:
            here = None if m.group(1) else bool(m.group(2))
            continue
        m = re.search(r"(\d+(?:\.\d+)?)\*", line) if here is not None and line[:1].isspace() else None
        if m and (found is None or here and not primary):
            found, primary = float(m.group(1)), here
    return found


def window_spec(value: str):
    """``--window``'s value: ``WxH`` as ``(W, H)`` (a size the bridge runs in: `gamedir.window_ok`), or ``default``
    (the pinned profile's size again)."""
    if value.strip().lower() == "default":
        return "default"
    try:
        w, h = (int(x) for x in value.lower().replace("×", "x").split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r}: a size as WIDTHxHEIGHT (1600x900), or default") from None
    if not gamedir.window_ok(w, h):
        raise argparse.ArgumentTypeError(
            f"{value}: the bridge needs a 16:9 window of at least 800x450 (it clicks Calling Bell's tip by position): "
            "1280x720, 1600x900, 1920x1080, 2560x1440, or any WIDTH x WIDTH*9/16")
    return w, h


def short_path(path: str) -> str:
    """Windows' short (8.3) name of an existing ``path`` (``GetShortPathNameW``), which holds no space; ``path`` itself
    where the volume keeps no short names (or the call fails)."""
    import ctypes

    call = ctypes.windll.kernel32.GetShortPathNameW
    call.argtypes, call.restype = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint], ctypes.c_uint
    n = call(path, None, 0)
    if n == 0:
        return path
    buf = ctypes.create_unicode_buffer(n)
    return buf.value if 0 < call(path, buf, n) < n else path


def command_path(path: str | Path) -> str:
    """``path`` as one word of the agent's command, which CommunicationMod reads from a Java properties file (a
    backslash escapes there) and splits at whitespace: as it is on macOS and Linux; on Windows its short (8.3) name
    when it holds a space (`short_path`), with forward slashes (Windows takes them in a path)."""
    s = str(path)
    if gamedir.windows():
        if any(c.isspace() for c in s):
            s = short_path(s)
        s = s.replace("\\", "/")
    return s


def agent_command(job: Path, python: str | None = None) -> str:
    """The agent's command line, which CommunicationMod runs from the game's JVM (`gamedir.prepare` writes it into the
    mod's config), its two paths written by `command_path`. On Apple silicon the game's Java 8 is x86_64 (run by
    Rosetta) and a translated process's children prefer x86_64, while the agent's Python and the engine's native
    module are arm64: there it starts through ``/usr/bin/arch -arm64``; elsewhere (an Intel Mac, Linux, Windows) as
    it is."""
    # (``python``: --search full's interpreter, with torch)
    agent = f"{command_path(python or sys.executable)} -m sts_bridge.agent {command_path(job)}"
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return f"/usr/bin/arch -arm64 {agent}"
    return agent


def spaced_path(*paths: str | Path) -> str | None:
    """The first of ``paths`` whose word in the agent's command (`command_path`) holds whitespace, or None:
    CommunicationMod splits the command at whitespace (its ``command`` property, run by ``ProcessBuilder`` word by
    word), so such a path never reaches the agent. On Windows a path with a space passes by its short name, and is
    refused only where the volume keeps none."""
    return next((str(p) for p in paths if any(c.isspace() for c in command_path(p))), None)


def spaced_message(spaced: str) -> str:
    """What to do about `spaced_path`'s find."""
    if gamedir.windows():
        return (f"CommunicationMod splits the agent's command at spaces, and {spaced} has one with no short (8.3) name to "
                "use in its place (this drive keeps none: `fsutil 8dot3name query` says so): move the folder (and its "
                ".venv) to a path without spaces, such as C:\\self-sts")
    return (f"CommunicationMod splits the agent's command at spaces, and {spaced} has one: move the checkout "
            "(and its .venv) to a path without spaces")


def free_udp_port() -> int:
    """A UDP port on 127.0.0.1 that nothing listens on now (the HUD's: the game's overlay binds it
    as it starts)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ansi_ok(s: str) -> bool:
    """Whether Windows' ANSI code page holds every character of ``s`` (false off Windows, which has no such codec)."""
    try:
        return s.encode("mbcs", "strict").decode("mbcs") == s
    except (LookupError, UnicodeError):
        return False


def jvm_path(path: str | Path) -> str:
    """``path`` as an argument of the game's JVM: as it is, but on Windows Java 8's ``java.exe`` reads its command line
    in the ANSI code page, so a path with a character outside ASCII goes by its short (8.3) name (`short_path`); where
    the volume keeps none and the code page does not hold the path, ValueError saying what to do."""
    s = str(path)
    if gamedir.windows() and not s.isascii():
        s = short_path(s)
        if not s.isascii() and not ansi_ok(s):
            raise ValueError(f"the game's Java (Java 8) cannot read {s} on its command line: the path holds characters "
                             "outside this system's code page and the drive keeps no short (8.3) names; move the folder "
                             "(and the game or the mods, if the path is theirs) to a path of plain letters, such as "
                             "C:\\self-sts")
    return s


# The launcher's main class (java/bridge-mod/src/selfsts/launch/Launch.java, in `gamedir.LAUNCHER`'s jar).
LAUNCH_CLASS = "selfsts.launch.Launch"


def opacity_spec(text: str) -> float:
    """``--win-opacity``'s value: a number from 0.1 to 1 (the bridge mod's ``-Dselfsts.win.opacity`` takes no other)."""
    try:
        v = float(text)
    except ValueError:
        v = -1.0
    if not 0.1 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from 0.1 to 1")
    return v


def jvm_command(files: gamedir.GameFiles, game: Path, hud_port: int | None, open_portal: bool = False,
                autoplay: bool = True, panels: bool = True, win_opacity: float | None = None, search_on: bool = False,
                hand_order: bool = True) -> list[str]:
    """The game's JVM command: the game's own Java by its path, ModTheSpire's jar and the launcher's on the class path,
    and the launcher (`LAUNCH_CLASS`) told where the game's jar and the game folder's ``mods/`` are: it sets
    ModTheSpire's ``Loader.STS_JAR`` and ``Loader.MOD_DIR`` and calls ``Loader.main`` with the arguments after
    ``--`` (ModTheSpire with BaseMod, CommunicationMod and our bridge mod), so nothing is linked into the game's
    folder (`gamedir`). The profile's home redirected (`gamedir`), the HUD's port when the HUD is on, Secret Portal's
    gate open (``open_portal``: the bridge mod's `PortalGatePatch`, version 8), and the run starting with the
    human playing (``autoplay`` off: the bridge mod's `Advisor`, version 13; ``--advise``). ``panels`` off: the
    advisor's own panel, the deck's and the log's start hidden (the mod's keys O, C and L show them; a local
    addition, as ``win_opacity``: the win-probability panel's box, 0.1 to 1; ``hand_order`` off: a card put back at
    a hand selection goes to the end of the hand, as in the unmodded game: the mod's `HandOrderPatch`, version 20;
    ``search_on``: the search-backed suggestions start asked for, the mod's key T, version 23).
    Every path by `jvm_path`
    (ValueError where Windows' Java cannot read one; the paths exist by then: `gamedir.prepare` ran). On Windows also
    ``-Dfile.encoding=UTF-8``: CommunicationMod writes the game's state to the agent in the JVM's default charset
    (``String.getBytes()``), which is UTF-8 on macOS and Linux and the system's code page on Windows, while the agent
    reads and logs UTF-8 there (`gamedir.game_env`'s ``PYTHONUTF8``): the two ends agree, as where the bridge was
    tested."""
    return [
        jvm_path(files.java),
        "-Xmx1G",
        "-Dsun.java2d.dpiaware=true",
        *(["-Dfile.encoding=UTF-8"] if gamedir.windows() else []),
        f"-Duser.home={jvm_path(game / 'home')}",
        *([f"-Dselfsts.hud.port={hud_port}"] if hud_port else []),
        *(["-Dselfsts.portal=open"] if open_portal else []),
        *([] if autoplay else ["-Dselfsts.autoplay=off"]),
        *([] if panels else ["-Dselfsts.panel=off", "-Dselfsts.deck=off", "-Dselfsts.log=off"]),
        *([] if win_opacity is None else [f"-Dselfsts.win.opacity={win_opacity:g}"]),
        *([] if hand_order else ["-Dselfsts.hand.order=vanilla"]),
        *(["-Dselfsts.search=on"] if search_on else []),
        "-cp",
        f"{jvm_path(files.modthespire)}{os.pathsep}{jvm_path(files.launcher)}",
        LAUNCH_CLASS,
        "--sts-jar",
        jvm_path(files.game_jar),
        "--mod-dir",
        jvm_path(game / "mods"),
        "--",
        "--skip-intro",
        "--mods",
        "basemod,CommunicationMod,selfstsbridge",
    ]


def popen_kwargs() -> dict:
    """How the game's process starts so that `stop_game` can end it with its children (the agent, its workers): a
    session of its own on macOS and Linux, a process group of its own on Windows."""
    if gamedir.windows():
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def taskkill_command(pid: int) -> list[str]:
    """Windows' command that ends the process ``pid`` and every process it started."""
    return ["taskkill", "/PID", str(pid), "/T", "/F"]


def stop_game(proc) -> None:
    """Ends the game's process and its children: SIGTERM to its session, SIGKILL after 15 s; on Windows `taskkill` of
    its tree."""
    if gamedir.windows():
        subprocess.run(taskkill_command(proc.pid), capture_output=True)
        try:
            proc.wait(timeout=15)  # (the handle reaped, the game's files released before the summary reads them)
        except subprocess.TimeoutExpired:
            pass
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


class AgentLog:
    """Prints the agent's ``agent.log`` lines to the terminal as they arrive (``[agent]``), so that
    a watcher sees why the game sits still, e.g. on the map for Secret Portal's gate. The ``result``
    line is left out: launch prints the result itself."""

    def __init__(self, path: Path):
        self.path, self.pos, self.part = path, 0, b""

    def poll(self) -> None:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
                self.pos = f.tell()
        except FileNotFoundError:
            return
        *lines, self.part = (self.part + data).split(b"\n")
        for line in lines:
            text = line.decode("utf-8", "replace")
            if not text.split("] ", 1)[-1].startswith("result: "):
                print(f"[agent] {text}", flush=True)


def _actions(spec: str | None) -> list[int]:
    """``--actions``: a JSON list, or a file holding one (or an object with ``actions``)."""
    if not spec:
        return []
    text = Path(spec).read_text() if Path(spec).exists() else spec
    v = json.loads(text)
    return [int(a) for a in (v["actions"] if isinstance(v, dict) else v)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, with the run's mode resolved: ``stop`` (``none``, the whole run, unless
    ``--act1``), ``final_act`` (unless ``--act3-only``) and the timeout's default."""
    ap = argparse.ArgumentParser(prog="python -m sts_bridge.launch", description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", default="shadow", choices=["log", "shadow"],
                    help="the agent's job (log: start the run and stop; shadow: play it against the shadow engine)")
    ap.add_argument("--policy", default="random", choices=["random", "biased", "net", "replay"],
                    help="the shadow's policy (replay: --actions, then biased random)")
    ap.add_argument("--actions", default=None, help="for --policy replay: a JSON list of env actions, or a file holding one")
    ap.add_argument("--model", default=None,
                    help=f"the numpy network for --policy net: an export directory or a PREFIX.{{json,npz}}, relative to the "
                         f"current directory (default {DEFAULT_MODEL} in the checkout)")
    ap.add_argument("--policy-seed", type=int, default=0)
    ap.add_argument("--character", default=None, choices=list(CHARACTERS),
                    help="the class the run plays (the game's `start`, the shadow's sts.character). Default: with --policy "
                         "net the network's own (its agent.json's env_config; another is refused), else the Ironclad")
    seed = ap.add_mutually_exclusive_group(required=True)
    seed.add_argument("--seed", help="the game's seed string (SeedHelper, as shown in game)")
    seed.add_argument("--seed-long", type=int, help="the seed as the game's long")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--name", default="bridge")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--act1", action="store_true",
                      help="play Act 1 only: Neow to the boss relic, or a death (default: the whole run, Neow to the Heart "
                           "with the three keys or to the Act 3 boss's VictoryRoom, both bosses at A20, or a death)")
    mode.add_argument("--full-run", action="store_true",
                      help="the whole run: the default since 2026-10-07 (accepted so older commands work)")
    ap.add_argument("--act3-only", action="store_true",
                    help="the final act off (the pinned profile alone, no keys; a full run ends at Act 3's VictoryRoom): the "
                         "bridge as before heart runs (default: heart runs, the final act on)")
    ap.add_argument("--timeout", type=float, default=None,
                    help=f"seconds before the game is closed (default {TIMEOUT['run']:.0f}, {TIMEOUT['act']:.0f} with --act1)")
    ap.add_argument("--keep-open", action="store_true", help="leave the game running after the result")
    ap.add_argument("--stay", action=argparse.BooleanOptionalAction, default=None,
                    help="with the advisor: the game stays open when a run ends (a local addition). Its victory or "
                         "death screens and the main menu are the game's own, the agent waits at the main menu, and "
                         "the Play screen there offers the next advised run as a fourth panel beside Standard, Daily "
                         "Climb and Custom (the same character and ascension, a new seed; the bridge mod's version "
                         "24). launch then ends when the game is closed. Default: on with --advise, else off (the "
                         "game is closed at the run's result, as released)")
    ap.add_argument("--no-check-jar", dest="check_jar", action="store_false",
                    help="play on any game jar (desktop-1.0.jar). Without it a build other than the one the engine was "
                         "checked against (V2.2, data/profile/jar.sha256) plays with a note when it is V2.2 or newer, and "
                         "an older or unreadable one is refused; the agent compares every step with the simulator "
                         "either way and stops the run at the first difference")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to hold card choice screens and potion uses on screen (for watching)")
    ap.add_argument("--window", type=window_spec, default=None, metavar="WxH",
                    help="the game window's size, 16:9 (e.g. 1600x900); it is remembered: later launches keep it, as they "
                         "keep a 16:9 size chosen in the game's own settings; 'default' goes back to the pinned "
                         "profile's 1280x720")
    ap.add_argument("--fullscreen", action=argparse.BooleanOptionalAction, default=False,
                    help="run the game in full screen at the display's own size (a local addition; with --window WxH, "
                         "at that mode). The display must be 16:9. Default off: a window")
    ap.add_argument("--fps", type=int, default=None,
                    help="the game's frame cap (vsync off); 10 matches the engine's tick (default: the profile's 60)")
    ap.add_argument("--match-refresh", action=argparse.BooleanOptionalAction, default=False,
                    help="cap the game's frames at the display's refresh rate, vsync on (a local addition): on a "
                         "display faster than 60 Hz the profile's 60 frames a second are shown unevenly. Without "
                         "effect with --fps, on a display of 60 Hz or less, and where the rate is not known. "
                         "Default off: the profile's 60")
    ap.add_argument("--summary", action=argparse.BooleanOptionalAction, default=True,
                    help="print the run's table (sts_bridge.summary) at the end and write summary.txt")
    ap.add_argument("--hud", action=argparse.BooleanOptionalAction, default=False,
                    help="the stats panel in the game window (sts_bridge.hud; needs the bridge mod's version 5, 6 for "
                         "the larger text): free kills, win odds by rollouts; off by default (the user, 2026-10-08)")
    ap.add_argument("--open-portal", action=argparse.BooleanOptionalAction, default=True,
                    help="open Secret Portal's 800 s playtime gate in the game, as the simulator assumes (the bridge "
                         "mod's version 8; no hold on the Act-3 map); --no-open-portal keeps the game's gate and "
                         "the hold")
    ap.add_argument("--take-free-kills", action=argparse.BooleanOptionalAction, default=True,
                    help="with --policy net: play a free kill where the network's action would draw the training's "
                         "free-kill penalty (sts_bridge.take); --no-take-free-kills: the network's own play")
    ap.add_argument("--search", default=None, type=search_spec,
                    help="with --policy net: the play-time search (sts_bridge.search: the trainer's lookahead with the numpy "
                         "network on copies of the shadow's env): combat (the four in-combat decision kinds), all (every "
                         "kind but MATCH_GAME: Match and Keep is never searched, and naming it is refused), off, or any "
                         "--search-kinds value (kind names, -KIND removing one: all,-SHOP); or full: the full-strength "
                         "search by the trainer's own code in torch (sts_bridge.search_torch; --search-recipe, "
                         "--search-torch-dir, --search-python, --search-device; slow). "
                         "Default: the network's own trained setting (its run's --search-kinds when it "
                         "trained with the search, else off)")
    ap.add_argument("--search-k", type=int, default=None,
                    help="the search's determinizations (worlds) per out-of-combat root (default: the export's, 4)")
    ap.add_argument("--search-beta", type=float, default=None,
                    help="the search's sigma(q) = beta * q at combat roots, and at out-of-combat ones unless "
                         "--search-macro-beta (default: the export's, 10)")
    ap.add_argument("--search-macro-beta", type=float, default=None,
                    help="the out-of-combat roots' beta (default: the export's, else the search's beta)")
    ap.add_argument("--search-max-plies", type=int, default=None,
                    help="a combat line's plies at most (END TURN forced at the last; default: the export's, 8)")
    ap.add_argument("--search-macro-max-plies", type=int, default=None,
                    help="an out-of-combat line's plies at most before the critic (default: the export's; 24 where it records none)")
    ap.add_argument("--search-combat-k", type=int, default=None,
                    help="the search's determinizations (worlds) per combat root, q their mean (default: the export's, "
                         "its run's --search-combat-k; the adaptive expansion to more worlds is not ported)")
    ap.add_argument("--search-horizon-turns", type=int, default=None,
                    help="a combat line closes at the first decision whose turn exceeds the root's by N (default: the "
                         "export's, its run's --search-horizon-turns, else 1); raise --search-max-plies with it")
    ap.add_argument("--search-procs", type=int, default=SEARCH_PROCS,
                    help=f"worker processes for a root's lines (default {SEARCH_PROCS}; 0: in the agent's process; the "
                         "choices are the same, only the time differs)")
    ap.add_argument("--search-seed", type=int, default=0, help="the search's determinization seed (default 0)")
    ap.add_argument("--search-hints", choices=("auto", "on", "off"), default="auto",
                    help="with the advisor: the search-backed suggestions (sts_bridge.searchhint, a local addition): "
                         "while you play, the move the full-strength search would make (--search full's: the same "
                         "recipe, checkpoints and torch environment) is worked out beside the agent and marked in "
                         "place of the network's own once it is there (a fraction of a second for most moves on a "
                         "GPU, seconds for some). The key T in the game turns them on and off. auto (default): set up "
                         "when the torch environment and the checkpoints are there, off until the key; on: start "
                         "with them on (refused when they are not there); off: not set up")
    ap.add_argument("--search-recipe", default=None,
                    help="--search full: the recipe's search settings as JSON (critic_rows --search-kw's keys; default "
                         "models/torch/recipe_full.json; its network paths are replaced by --search-torch-dir's files)")
    ap.add_argument("--search-torch-dir", default=None,
                    help="--search full: the directory of the torch checkpoints pi3c10.pt, Wp3c10.pt and vp_c10.pt (default "
                         "models/torch)")
    ap.add_argument("--search-python", default=None,
                    help="--search full: the interpreter the agent runs with, one that has torch (default .venv-torch/bin/python "
                         "in the checkout, .venv-torch\\Scripts\\python.exe on Windows: its own environment, never the "
                         "main .venv)")
    ap.add_argument("--search-device", default="auto", help="--search full: auto (cuda, else mps, else cpu), or a torch device")
    ap.add_argument("--predict", action=argparse.BooleanOptionalAction, default=None,
                    help="the simulator's prediction of the run before the game starts, compared with the real run at "
                         "its end (default: off; it plays the whole run in the simulator first, and with the search it "
                         "would search the whole run)")
    ap.add_argument("--predict-auto", action="store_true",
                    help="without --predict or --no-predict: the prediction on without the search and off with it (the "
                         "default until 2026-11-19; sts_bridge.batch's)")
    ap.add_argument("--w-model", default=None,
                    help="the win-probability display (sts_bridge.wtrack; the bridge mod's version 10 draws it): a W fit's "
                         "export (sts_train.export_numpy --w-fit) evaluated at each map selection screen, drawn as a "
                         f"sparkline with the latest value; 'none' turns it off. Default: {DEFAULT_W_MODEL} with the default "
                         "network in a whole A20 heart run (its W is P(kill the Heart) in those runs under the play it was fit "
                         "to: the default network's, or its predecessor's when the launch line says so), none with another "
                         "--model or run; a path is shown whatever the run")
    ap.add_argument("--v-model", default=None,
                    help="the win-probability display inside a fight (sts_bridge.wtrack): a win-probability V's export "
                         "(sts_train.export_numpy --w-fit on a vpfit checkpoint) evaluated at the start of each of the "
                         f"player's turns, its points added to the sparkline; 'none' turns them off. Default: {DEFAULT_V_MODEL} "
                         "with the default display (the default network in a whole A20 heart run), none with a named "
                         "--w-model; a path needs the display on")
    ap.add_argument("--advisor", action=argparse.BooleanOptionalAction, default=True,
                    help="the advisor (sts_bridge.advisor; the bridge mod's version 13): the P key in the game window "
                         "hands the run to you and back; while you play, the network's choice is marked on the game's own "
                         "UI with the policy's probability, and the alternatives it gives 10%% or more fainter (default on; "
                         "--no-advisor: the bridge as before, the key does nothing)")
    ap.add_argument("--advise", action="store_true",
                    help="start the run with you playing (the advisor's key, P, gives it to the network); raises the "
                         f"default --timeout to {ADVISE_TIMEOUT:.0f} s")
    ap.add_argument("--auto-end-turn", action=argparse.BooleanOptionalAction, default=False,
                    help="while you play, end the turn by itself once no card can be played and no potion used (the "
                         "release's behaviour). Default off (a local change): the End Turn button is marked and the "
                         "turn's end is yours to click")
    ap.add_argument("--panels", action=argparse.BooleanOptionalAction, default=True,
                    help="start with the advisor's list of options, the deck panel and the log panel shown (a local "
                         "addition); --no-panels starts with them hidden, the win-probability panel alone left: the "
                         "keys O, C and L in the game window show each of them (K lists the keys)")
    ap.add_argument("--win-opacity", type=opacity_spec, default=None, metavar="X",
                    help="how opaque the win-probability panel's box is, 0.1 to 1 (a local addition; default: the "
                         "release's 0.85). The panel fades further while the pointer is over it")
    ap.add_argument("--auto-pickup", action=argparse.BooleanOptionalAction, default=False,
                    help="while you play, take a reward screen's gold and potions by itself as the screen opens (the "
                         "release's behaviour). Default off (a local change): the item is marked and yours to click")
    ap.add_argument("--keep-hand-order", action=argparse.BooleanOptionalAction, default=True,
                    help="a card you put back at a hand selection (exhaust, discard, upgrade...) returns to the place "
                         "it was picked from, so the advisor can follow a changed pick (a local change, and the one "
                         "place the mod changes the game: unmodded, the card goes to the end of the hand). "
                         "--no-keep-hand-order: the game's own order; a pick is then final for the advisor (only "
                         "the same card picked again is followed)")
    ap.add_argument("--auto-steps", action=argparse.BooleanOptionalAction, default=False,
                    help="while you play, make every other step the simulator takes by itself for you (a hand "
                         "selection's confirm, a chest's opening, Match and Keep's picks: the release's behaviour). "
                         "Default off (a local change): the step is marked and yours to click")
    ap.add_argument("--hud-procs", type=int, default=4,
                    help="worker processes for the HUD's win estimates (default 4, at low priority; lower it if the "
                         "game stutters; 0: no estimates)")
    args = ap.parse_args(argv)
    args.stop = "act_end" if args.act1 else "none"
    args.final_act = not args.act3_only
    if args.advise and not args.advisor:
        ap.error("--advise needs the advisor (not --no-advisor)")
    if args.timeout is None:
        args.timeout = ADVISE_TIMEOUT if args.advise else TIMEOUT["act" if args.act1 else "run"]
        if args.search == "full":  # (a search run lasts hours on a slow device: fake_game's cap for it, 24 h)
            args.timeout = max(args.timeout, SEARCH_FULL_TIMEOUT)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_str = args.seed.upper() if args.seed else seeds.get_string(args.seed_long)
    if not seed_str:
        # Seed 0's string is empty: `start` would get no seed and the game would pick one.
        raise SystemExit("seed 0 has no seed string; pick another")
    seed_long = seeds.get_long(seed_str)
    final_act = args.final_act
    if args.policy == "net":
        from .net import export_character

        try:
            model = model_path(args.model)
        except SystemExit as e:
            print(f"[launch] {e}", flush=True)
            return 2
        try:
            character = export_character(model)  # the network's class (its agent.json's env_config)
        except (OSError, ValueError) as e:
            print(f"[launch] --model {args.model or DEFAULT_MODEL}: cannot read its agent.json ({e})", flush=True)
            return 2
        if args.character not in (None, character):
            print(f"[launch] --character {args.character}: the network {Path(model).name} plays the {character} (its "
                  "agent.json's env_config.sts.character)", flush=True)
            return 2
    else:  # not loaded: as given, absolute
        model = str(Path(args.model).absolute()) if args.model else str(gamedir.repo_root() / DEFAULT_MODEL)
        character = args.character or "ironclad"
    if args.policy == "net" and final_act and args.mode == "shadow":
        from .net import heart_run_refusal

        why = heart_run_refusal(model)
        if why:
            print(f"[launch] refusing a heart run: {why}", flush=True)
            return 2
    search = None
    if args.policy == "net" and args.mode == "shadow":
        try:
            search = search_job(model, args)
        except (ValueError, OSError) as e:
            print(f"[launch] --search: {e}", flush=True)
            return 2
    w_model = None
    if args.mode == "shadow" and (args.policy == "net" or args.w_model):
        try:
            w_model, note = w_model_path(args.w_model, model,
                                         heart_a20=args.ascension == 20 and args.final_act and args.stop == "none",
                                         character=character)
        except SystemExit as e:
            print(f"[launch] {e}", flush=True)
            return 2
        if note:
            print(f"[launch] {note}", flush=True)
    v_model = None
    if args.mode == "shadow" and (w_model or args.v_model):  # (another mode has no display: both options ignored)
        try:
            v_model, note = v_model_path(args.v_model, w_model, w_default=not args.w_model, character=character)
        except SystemExit as e:
            print(f"[launch] {e}", flush=True)
            return 2
        if note:
            print(f"[launch] {note}", flush=True)
    root = gamedir.repo_root()
    out = root / "runs/bridge" / f"{args.name}_{int(time.time())}"
    out.mkdir(parents=True)
    # --match-refresh: the frame cap is the display's refresh rate where that is faster than the profile's 60.
    refresh = desktop_refresh() if args.match_refresh and args.fps is None else None
    cap = round(refresh) if refresh is not None and refresh > 62 else None
    job = {
        "mode": args.mode,
        "seed": seed_str,
        "seed_long": seed_long,
        "ascension": args.ascension,
        "policy": args.policy,
        "policy_seed": args.policy_seed,
        "model": model,
        "fps": args.fps or cap or 60,
        "pause": args.pause,
        "actions": _actions(args.actions),
        "out": str(out),
    }
    if character != "ironclad":
        job["character"] = character  # the class the game starts and the shadow plays; left out for the Ironclad, as before
    if args.stop == "none":
        job["stop"] = "none"  # the shadow's run episode (agent.run_shadow); left out under --act1, as before
    if final_act:
        job["final_act"] = True  # a heart run (agent.run_shadow); left out under --act3-only, as before
    if args.open_portal:
        job["open_portal"] = True  # the JVM opens Secret Portal's gate (agent.run_shadow logs an older jar)
    if args.policy == "net" and args.take_free_kills:
        job["take_free_kills"] = True  # sts_bridge.take; left out under --no-take-free-kills, the network alone
    if search is not None:
        job.update(search)  # sts_bridge.search: the kinds searched ("off" too) and the knobs given
    if args.predict is not None:
        job["predict"] = args.predict
    elif args.advise or not args.predict_auto:
        # Off unless asked for (the user, 2026-11-19); under --advise whatever the rule (the simulator's own run of the
        # seed says nothing of a run a human plays). --predict-auto leaves the choice to the agent (`run_shadow`).
        job["predict"] = False
    advisor = args.advisor and args.mode == "shadow"
    stay = advisor and (args.stay if args.stay is not None else args.advise)
    search_hints = None  # (what the launch line says of the search-backed suggestions: set with the advisor's job keys)
    # The overlay's one port (the JVM's -Dselfsts.hud.port): the HUD's packets, the W display's and the advisor's go there.
    port = free_udp_port() if (args.hud or w_model or advisor) and args.mode == "shadow" else None
    if advisor:
        job["advisor"] = True  # sts_bridge.advisor; left out under --no-advisor, the bridge as before
        if not args.auto_end_turn:
            job["manual_end"] = True  # agent._play's hold_step; left out under --auto-end-turn, the bridge as released
        if not args.auto_pickup:
            job["manual_claims"] = True  # agent._play's hold_claims; left out under --auto-pickup, the same
        if not args.auto_steps:
            job["manual_steps"] = True  # agent._play's hold_step for every other step of the env's own; the same
        job["advisor_port"] = port
        job["advisor_style"] = str(root / ADVISOR_STYLE)
        if stay:
            # agent.main's `next_run`: the agent outlives the run and starts the next from the main menu; left out
            # without --stay, the bridge as before.
            job["stay"] = {"name": args.name, "runs": str(root / "runs/bridge")}
        if args.search_hints != "off" and args.policy == "net" and job.get("search") != "full":
            from . import searchhint

            hint, why = searchhint.available(root, args.search_torch_dir, args.search_recipe)
            if hint is not None:
                hint["job"].update(search_device=args.search_device, search_seed=args.search_seed)
                job["search_hints"] = hint  # sts_bridge.searchhint; left out without the torch environment
                search_hints = "on" if args.search_hints == "on" else "off until the key T"
            elif args.search_hints == "on":
                print(f"[launch] --search-hints on: {why}", flush=True)
                return 2
            else:
                search_hints = f"not set up ({why})"
    hud_port = port if args.hud and args.mode == "shadow" else None
    if hud_port:
        job["hud_port"] = hud_port  # sts_bridge.hud (--hud); left out by default, the bridge as before
        job["hud_procs"] = args.hud_procs
    if w_model:
        job["w_model"] = w_model  # sts_bridge.wtrack (--w-model, or the default display's)
        job["w_port"] = port
        if v_model:
            job["v_model"] = v_model  # its points inside a fight (--v-model, or the default display's)
    (out / "job.json").write_text(json.dumps(job, indent=2) + "\n")

    # Where the game's files are (`gamedir.game_files`: game.json, else a development checkout's ext-tools/), with a
    # development checkout's own game directory and bridge mod jar (SELFSTS_GAME_DIR, SELFSTS_MOD_JAR,
    # SELFSTS_LAUNCH_JAR): a worktree tries a mod build without touching the installed jar or a game the main checkout runs.
    try:
        files = gamedir.game_files(root)
    except SystemExit as e:
        print(f"[launch] {e}", flush=True)
        return 2
    game = files.game_dir
    mod_jar = files.bridge_mod if os.environ.get("SELFSTS_MOD_JAR") else None
    agent_python = job.get("search_python")  # (--search full: the interpreter that has torch; None: this one)
    spaced = spaced_path(agent_python or sys.executable, out / "job.json")
    if spaced:
        print(f"[launch] {spaced_message(spaced)}", flush=True)
        return 2
    agent = agent_command(out / "job.json", agent_python)
    pinned = tuple(int(x) for x in json.loads((root / "data/profile/profile.json").read_text())["display_config"][:2]) \
        if args.window == "default" else None
    full = None
    if args.fullscreen:
        full = args.window if isinstance(args.window, tuple) else desktop_mode()
        if full is None or not gamedir.window_ok(*full):
            print("[launch] --fullscreen: " + ("the display's size is not known here (no xrandr)" if full is None else
                                               f"the display is {full[0]}x{full[1]}, not 16:9")
                  + ": the game runs in a window (--fullscreen --window WxH names a 16:9 mode of the display)", flush=True)
            full = None
    sized = gamedir.prepare(game, files, agent, check_jar=args.check_jar, fps=args.fps, final_act=final_act,
                            mod_jar=mod_jar, fullscreen=full, cap=cap,
                            window=None if full else pinned if args.window == "default" else args.window)

    env = gamedir.game_env(game)
    env["PYTHONPATH"] = str(root / "python") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        cmd = jvm_command(files, game, port, args.open_portal, autoplay=not args.advise, panels=args.panels,
                          win_opacity=args.win_opacity, hand_order=args.keep_hand_order,
                          search_on=args.search_hints == "on" and "search_hints" in job)
    except ValueError as e:
        print(f"[launch] {e}", flush=True)
        return 2
    # A default fit of another network's play is said beside it (`DEFAULT_W_NOTE`, `DEFAULT_V_NOTE`); a named one is not.
    # (A default V comes with a default W alone: `v_model_path`.)
    w_shown_default = bool(w_model) and not args.w_model
    v_shown_default = bool(v_model) and not args.w_model and not args.v_model
    print(f"[launch] {out.name}: seed {seed_str} ({seed_long}), A{args.ascension}, mode {args.mode}"
          f"{f', the {character}' if character != 'ironclad' else ''}"
          f"{', full run' if args.stop == 'none' else ''}{', heart run (the final act on)' if final_act else ''}"
          f"{f', network {Path(model).name}' if args.policy == 'net' else ''}"
          f"{f', HUD on port {hud_port}' if hud_port else ''}"
          f"{f', win probability from {Path(w_model).name} at each map screen' if w_model else ''}"
          f"{f' ({DEFAULT_W_NOTE})' if w_shown_default and DEFAULT_W_NOTE else ''}"
          f"{f' and from {Path(v_model).name} at each turn of a fight' if v_model else ''}"
          f"{f' ({DEFAULT_V_NOTE})' if v_shown_default and DEFAULT_V_NOTE else ''}"
          f"{search_line(search) if search else ''}"
          f"{', the advisor on (K in the game window lists its keys: P you play / the network plays, H the suggestions, T the search-backed ones, O the options, C the deck, L the last rooms)' if advisor else ''}"
          f"{f', search-backed suggestions {search_hints}' if search_hints else ''}"
          f"{', starting with you playing' if args.advise else ''}"
          f"{', the game stays open after the run (the main menu then offers the next advised run; --no-stay: closed at the result)' if stay else ''}"
          + (f", {cap} frames a second with vsync, the display's {refresh:g} Hz (--no-match-refresh: 60)" if cap else "")
          + (f", full screen {full[0]}x{full[1]} (--no-fullscreen: a window)" if full else
             f", window {sized[0][0]}x{sized[0][1]}" + {"kept": " (kept from the last launch; --window WxH changes it)",
                                                        "asked": " (remembered for the next launches)"}.get(sized[1], "")
             if sized and (sized[1] != "pinned" or args.window) else ""),
          flush=True)
    with open(out / "game.log", "wb") as log:
        proc = subprocess.Popen(cmd, cwd=game, env=env, stdout=log, stderr=subprocess.STDOUT, **popen_kwargs())
    result_path = out / "result.json"
    started = time.monotonic()
    deadline = started + args.timeout
    human = False
    rc = 2
    agent_log = AgentLog(out / "agent.log")

    def summarize(folder: Path) -> None:
        if args.summary:
            try:
                from . import summary

                summary.report(folder)
            except Exception as e:  # the table is for watching: never fail the run over it
                print(f"[launch] no summary: {type(e).__name__}: {e}", flush=True)

    # --stay: the agent's later runs of this launch, one folder a line (`agent.next_run` writes them here as each
    # begins); `cur` is the run in hand, `idle` says its result is in and the agent waits at the main menu.
    session, runs_seen, cur, idle, summed = out / "session.ndjson", 0, out, False, False
    try:
        while True:
            agent_log.poll()
            if not idle and result_path.exists():
                agent_log.poll()  # the lines logged since the loop's last poll, before the result
                result = json.loads(result_path.read_text())
                print(f"[launch] result: {json.dumps(result)}", flush=True)
                rc = 0 if result.get("ok") else 1
                if not stay:
                    break
                summarize(cur)
                idle, summed = True, True
                print("[launch] the game stays open: its end screens and main menu are yours; Play there offers the "
                      "next advised run. Close the game to end.", flush=True)
            if idle and session.exists():
                names = [line for line in session.read_text().splitlines() if line.strip()]
                if len(names) > runs_seen:
                    cur, runs_seen = Path(names[runs_seen]), runs_seen + 1
                    agent_log, result_path = AgentLog(cur / "agent.log"), cur / "result.json"
                    idle, summed, human, rc = False, False, False, 2
                    started = time.monotonic()
                    deadline = started + (ADVISE_TIMEOUT if args.advise else args.timeout)
                    print(f"[launch] {cur.name}: the next advised run", flush=True)
            if proc.poll() is not None:
                agent_log.poll()
                if idle:
                    print("[launch] the game was closed", flush=True)
                else:
                    print(f"[launch] the game exited (rc {proc.returncode}) without a result; see {cur / 'game.log'}")
                break
            if not human and (cur / "human").exists():
                # The key handed the run to a human (the agent's marker): the timeout is a human's from here.
                human, deadline = True, max(deadline, started + ADVISE_TIMEOUT)
            if not idle and time.monotonic() > deadline:  # (no timeout at the main menu: the game is the human's there)
                agent_log.poll()
                print(f"[launch] timeout after {max(args.timeout, ADVISE_TIMEOUT) if human else args.timeout:.0f} s; see {cur}")
                break
            time.sleep(0.5)
    finally:
        agent_log.poll()
        if not args.keep_open and proc.poll() is None:
            stop_game(proc)
    if not summed:
        summarize(cur)
    return rc


if __name__ == "__main__":
    sys.exit(main())
