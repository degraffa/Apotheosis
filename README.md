# Apotheosis: A Superhuman Slay the Spire AI

An engine that plays Slay the Spire at a superhuman level. Currently supports only Ironclad (other characters are under development).
The model was trained with deep RL, using a transformer-backed architecture; more details are available in the [technical report](https://sts-apotheosis.github.io/report-001.pdf).

# Network Performance

| | Heart kills from Neow at Ascension 20 |
|---|---|
| Greedy play (single forward pass per decision) (`./play`) | **93.6%** |
| Play with search (`./play --search full`) | **97.1%** |

# Getting Started
## Prerequisites
- Slay the Spire (we checked against the GOG build V2.2, but the mod should work with Steam installations too)
- The following mods:
  - [ModTheSpire](https://github.com/kiooeht/ModTheSpire) (3.30.0)
  - [BaseMod](https://github.com/daviscook477/BaseMod)
  - [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod), version 1.2.1
- [uv](https://docs.astral.sh/uv/)

## Installation
On macOS and Linux, please use a **folder without spaces** for the checkout.
```sh
git clone https://github.com/StS-Apotheosis/Apotheosis.git self-sts
cd self-sts
uv sync
uv run python setup_game.py  # finds your game and the three mods, and writes where they are to game.json
./play                       # a whole Ascension 20 run on a random seed
./play --search full         # use search (you'll need to download the PyTorch checkpoints; see below)
```

## Keyboard Shortcuts
In the game window, during a run:
- `P`: **pause the network's autoplay**, and take over. (This is most fun!) The network's choices are highlighted. Push `P` again to go back to network autoplay.
- `H`: hide or show the suggestions (the marks on the cards, targets, map nodes and buttons) while you play
- `T`: turn the search-backed suggestions on or off: the pick of the full search instead of the network's alone. A small diamond left of the mark's percentage is hollow while the search runs and full once it has answered; the label turns amber where the search picked another move than the network. (Needs the torch setup under [Search](#search).)
- `O`: toggle the list of options ("You play": every option with the network's probability and the win rate if it is taken)
- `C`: toggle the deck panel
- `L`: toggle the log panel (what happened in the last rooms)
- `K` or `F1`: show or close the list of these keys, each with what it does at the moment

`H`, `T`, `O`, `K` and `F1` are this fork's. The win-probability panel (top left) has no key: it appears at a run's first map screen. `./play --no-panels` starts with the list of options, the deck panel and the log panel hidden (`O`, `C` and `L` show them).

The game's own keys work as ever, and the advisor follows them: `M` the map, `D` the deck, `1` to `0` a card of the hand, `E` end turn.

One button: with `./play --advise` the game stays open when a run ends, and the main menu's Play screen has a fourth panel beside Standard, Daily Climb and Custom, **Advised**: the next run with the suggestions, on a new seed.

## Other Options
```sh
./play                       # a random seed
./play --seed 1A2B3C         # a seed of your choice (the game's seed string)
./play --advise              # you play; the network advises (P hands the run to it and back)
./play --window 1600x900     # the window's size (16:9; remembered for the next runs)
./play --ascension 0         # another ascension (the network was trained at 20)
./play --help                # every option
```

## Search
Playing with search (substantially more expensive; expect around 60-90 minutes for a full run!)
```sh
UV_PROJECT_ENVIRONMENT=.venv-torch uv sync --group bridge-torch    # torch (about 1 GB), once
./play --search full                                              # a whole run with the search
./play --search full --search-device cpu                          # on the CPU (slower; exact float64 features)
```

You need to download the PyTorch checkpoints first; see the **Releases** page. Their SHA-256 checksums are:
```
    3ec882117016018eeeeea115442a5a973cc969128d5da58ee1c38554b14220cc  pi3c10.pt
    81527fdc01a23480c0f49d832d6e9b870e46e714c98f35cd564d08b46bb6046b  Wp3c10.pt
    176592addd0844704785ee5c5240b7b5ddd4c0bc223c481c69760b1de214b310  vp_c10.pt
```
Place them in `models/torch`.

# Enjoy!
Please file issues if you encounter bugs or setup problems. I will try to help, but no guarantees.

# The Rest (Everything below is LLM-generated)

## What you see

- **The network plays** the whole run: Neow, the map, fights, rewards, shops, events, the three keys, and Act 4.
- **The win probability** (top left): a second network estimates at every map screen, and a third at every turn of a
  fight, the chance that the run kills the Heart. It is drawn as a line over the run.
- **The log panel** (`L` hides it) lists what happened in the last rooms: the cards offered and the one picked, what
  the shop sold, the campfire's choice. The choices between fights go by fast; this panel lets you read them.
- **The deck panel** (`C` hides it): your cards by name.
- **The advisor** (`P`): press P in the game window and the run is yours. The network keeps thinking: its choice is
  marked on the game's own UI (a glow behind the card, a reticle on the target, the map node, the reward) with its
  probability, and alternatives it rates at 10% or more are marked fainter. Press P again to hand the run back.
  `./play --advise` starts with you playing.
- **The keys** (`K`, or F1): a list of all of them in the game window, each with what it does as things stand (this
  fork's addition: the panels themselves name no key). "Keyboard Shortcuts" above has them all.

## What you need

- **Slay the Spire** on **Windows**, **macOS** or **Linux**. The engine was checked against the GOG build V2.2
  (12-13-2020), and the bridge was developed and tested with it on macOS (Apple silicon). Windows and Linux are
  supported by the code but not yet tested with the real game.
  - **Steam** ships V2.3.4 (12-18-2022). Its changes since V2.2 concern other platforms, and `./play` plays it, saying
    so when the run starts: the bridge has not yet been tested on it. The agent compares every step with its simulator
    and stops the run at the first difference, so a change in the rules would end the run rather than mislead the
    agent.
- **Three mods**:
  - [ModTheSpire](https://github.com/kiooeht/ModTheSpire) (3.30.0) and [BaseMod](https://github.com/daviscook477/BaseMod):
    from the Steam Workshop (subscribe, then start the game once from Steam so they download). Their GitHub release
    pages point to the Workshop, so without Steam, build them from source (Maven, JDK 8).
  - [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod), version **1.2.1**: the Workshop or its
    GitHub releases.
- **[uv](https://docs.astral.sh/uv/)** (Python 3.11 or later; uv fetches one if needed). Nothing is compiled: the
  engine comes prebuilt from this repository's Releases page for Windows (x64), macOS (Apple silicon and Intel) and
  Linux (x86_64, glibc 2.17 or later), and `uv sync` picks yours. Any other platform builds it from source ("Building
  from source" below).
- About 200 MB of disk: the networks (150 MB, with this repository), the engine and numpy (30 MB). For `--search full` only:
  its three PyTorch checkpoints (170 MB, from the Releases page) and PyTorch itself (about 1 GB; on Windows its CUDA
  build, about 2 GB to download).
- **On macOS and Linux, a folder path without spaces** for the release folder: CommunicationMod starts the agent with a
  command it splits at spaces. (On Windows the bridge uses the path's short name, so spaces are fine there.)

## Install

```sh
git clone https://github.com/StS-Apotheosis/Apotheosis.git self-sts && cd self-sts
uv sync                      # numpy and the prebuilt engine for your platform (seconds, once)
uv run python setup_game.py  # finds your game and the three mods, and writes where they are to game.json
./play                       # a whole Ascension 20 run on a random seed
```

On Windows the last line is `play`, in a Command Prompt or PowerShell (`.\play`).

Without git: download the source ZIP instead (the Releases page's "Source code (zip)" under the latest release, or
the repository page's Code > Download ZIP), unzip it into a folder of its own, and run the other three lines there.

**Windows on ARM** (Snapdragon laptops): the engine is prebuilt for x64 only. Before `uv sync`, run
`uv python pin cpython-3.13-windows-x86_64-none` in the folder: uv then uses an x64 Python, which Windows runs under its
x64 emulation, and installs the x64 engine. (Untested.)

`setup_game.py` looks for a Steam install and the Workshop mods by itself (on Windows it asks the registry where Steam
is, and also looks for a GOG install). Otherwise, point it at them:

```sh
uv run python setup_game.py --game "/path/to/SlayTheSpire"   # the folder holding desktop-1.0.jar (macOS: SlayTheSpire.app)
uv run python setup_game.py --mods ~/Downloads/sts-mods      # a folder holding the three jars
```

It copies nothing, links nothing and changes nothing in your install: it writes `game.json`, a list of five paths (the
game's `desktop-1.0.jar`, the game's own Java, and the three mods' jars) that you can also edit by hand; it is JSON,
so on Windows write a path's backslashes twice (`C:\\Games\\...`) or use forward slashes. `./play` starts the game's
Java from where it is, and runs the game in `bridge-game/` here with its own profile, its own settings and small
copies of the mods' jars, so your saves, your unlocks and your ModTheSpire settings are never touched. Run
`setup_game.py` again if the game or a mod moves.

To check that the network computes what it should on your machine, run
`uv run python -m sts_bridge.net models/pi3c10`. It replays recorded inputs through the network and exits 0 when
every output matches.

### Building from source

**This fork always does**: its engine has two more switches than the release's (`sts.chest_auto` and
`sts.claims_auto`: off for a run a human plays, so the advisor can follow a closed chest that is walked past, and a
reward screen's gold, potions, relics and cards taken in any order), `pyproject.toml` already names
`self-sts-engine = { path = "engine" }`, and `uv sync` (which `./play` runs) compiles the engine the first time, about a
minute. Rust must be on the `PATH` for that (`~/.cargo/bin`).

For developers who change the engine (`crates/`, `engine/`), and for platforms without a prebuilt engine (where
`uv sync` does this by itself). You need [Rust](https://rustup.rs) (rustup installs the pinned toolchain,
`rust-toolchain.toml`, by itself) and a C compiler and linker: Xcode's command line tools on macOS
(`xcode-select --install`), `build-essential` (or gcc) on Linux, Visual Studio's Build Tools ("Desktop development
with C++") on Windows. In `pyproject.toml`, replace the `self-sts-engine = [...]` entry under `[tool.uv.sources]` with
`self-sts-engine = { path = "engine" }`, then

```sh
uv sync                                          # compiles the engine (a few minutes)
uv sync --reinstall-package self-sts-engine      # again after each change to crates/ or engine/
```

`uv build --wheel engine` builds a wheel of the engine alone; `.github/workflows/wheels.yml` builds the release's
wheels the same way, on GitHub, when a release is published.

## Playing

(On Windows, `play` in place of `./play` everywhere below.)

```sh
./play                       # a random seed
./play --seed 1A2B3C         # a seed of your choice (the game's seed string)
./play --advise              # you play; the network advises (P hands the run to it and back)
./play --window 1600x900     # the window's size (16:9; remembered for the next runs)
./play --ascension 0         # another ascension (the network was trained at 20)
./play --help                # every option
```

The game window opens a few seconds after you start, and closes by itself when the run ends. The terminal then
prints the run as a table: each floor, the choices made, HP, gold, and the win probability. Each run's records go to
`runs/bridge/<name>_<time>/`: `summary.txt` (that table), `messages.ndjson` (every message between the game and the
agent), `agent.log` and `game.log`.

**Don't click in the game window while the network plays.** The agent drives the game through CommunicationMod, and a
click of yours can end the run. To take over, press P.

**With `--advise` this fork keeps the game open when the run ends** (`--no-stay`: closed at the result, as the
release). The victory or death screen, the score and the main menu are the game's own; the table is printed as soon as
the run is over. At the main menu, Play then shows a fourth panel beside Standard, Daily Climb and Custom: **Advised**,
the next run with the network's suggestions (the same character and ascension, a new seed; its records in a folder of
its own, listed in the first run's `session.ndjson`). The run starts with the click, as Embark does (the menu fades
out at once; the agent loads what the run needs meanwhile), and the win-probability panel is each run's own: the last
run's is gone when the next begins, and the new one appears at its first map screen. A run started any other way is
the game's alone: it is not followed. Close the game to end the session.

Two more options of this fork's `--advise`: `--match-refresh` draws at the display's refresh rate instead of 60 frames
a second (smooth on a 120 or 144 Hz display), and the key `T` in the game turns **search-backed suggestions** on and
off: the pick the full search would make ("Playing with the search" below; it needs that section's `.venv-torch` and
checkpoints, `--search-hints off` never starts it). The network's own pick is shown at once, with a small diamond
left of its percentage: hollow while the search runs, full once it has answered (typically within half a second, some
decisions several seconds). When the search prefers another option the mark moves there and its label turns amber
(`search_color` in the style file, `runs/bridge/advisor_style.json`). The percentage stays the network's own: the
search weighs each option by the win rate its look-ahead finds, and has no probability of its own to show. The search
also answers at each later pick of a selection of several cards (Gambling Chip's discards, a card to exhaust picked
and not yet confirmed).

A reward screen's cards are not judged before they are seen: the network is shown them with the reward screen (the
game has rolled them by then), so its choice there may be Proceed over a row never opened. With `--advise` a row of
cards not opened yet is marked itself, with no number, and the card to take (or Skip) is marked once the cards are on
the screen (`"look_first": false` in the style file: the network's choice at once). Where the network would have
walked past the row, Skip stays the first mark on its cards: asked again with the cards open it changes its mind now
and then (3 of 23 such rows in six simulated runs), and the advice would then say one thing before the click and
another after.

## Playing with the search (97%)

`./play --search full` plays the full-strength search, the recipe that measured 97.1%: at every decision of a fight
it plays each option out over 12 sampled draws of the hidden cards (52 in the hardest fights) for two to three turns,
and between fights over 32 sampled futures to the end of the next fight; `w_p3c10` and `v_c10` judge where the lines
end, and the network picks with those values. It is our trainer's own search code, run with PyTorch, so it needs a
second environment with torch in it (the plain `.venv` stays numpy-only):

```sh
UV_PROJECT_ENVIRONMENT=.venv-torch uv sync --group bridge-torch    # torch (about 1 GB), once
./play --search full                                              # a whole run with the search
./play --search full --search-device cpu                          # on the CPU (slower; exact float64 features)
```

**The device** (`--search-device`, default `auto`): Apple's GPU (MPS) on Apple silicon, an NVIDIA GPU (CUDA) on
Linux, else the CPU. On MPS a few input features are computed in float32 instead of float64 (MPS has no float64),
which can change a near-tie decision; the CPU is exact. Where it runs:
- **Apple silicon Macs**: MPS. Tested (an M1 Max).
- **Intel Macs**: not supported (PyTorch publishes no current build for them).
- **Linux**: PyTorch's build bundles CUDA 13, which needs an NVIDIA driver 580 or newer; with an older driver, or no
  NVIDIA GPU, `auto` runs on the CPU, which is several times slower. Untested.

**Speed:** measured on an M1 Max's GPU (MPS) in the simulator, one A20 run to the Heart (won): 1,140 decisions, 74 minutes of search. A decision takes 1.3 s at the median and 11 s at the 90th percentile; the hardest fights (the bosses and Act 4) about 6 s a decision; a handful of shop and event decisions 30 s to 2 minutes. With the game's own pace (about 25 minutes a run without the search) expect about an hour and a half a run. The CPU is several times slower. `./play --search full` waits up to 24 hours for a run.

**The search's networks** are PyTorch checkpoints of the same three networks, 58 MB each, too large for the
repository: download `pi3c10.pt`, `Wp3c10.pt` and `vp_c10.pt` from this repository's **Releases** page into
`models/torch/` (beside the recipe, `recipe_full.json`), then check them with `shasum -a 256 models/torch/*.pt`
(`sha256sum` on Linux):

    3ec882117016018eeeeea115442a5a973cc969128d5da58ee1c38554b14220cc  pi3c10.pt
    81527fdc01a23480c0f49d832d6e9b870e46e714c98f35cd564d08b46bb6046b  Wp3c10.pt
    176592addd0844704785ee5c5240b7b5ddd4c0bc223c481c69760b1de214b310  vp_c10.pt

`./play --search full` says which file is missing if one is. To rehearse without the game, the simulator plays the same
job:
`.venv-torch/bin/python -m sts_bridge.tests.fake_game models/pi3c10 --n 1 --ascension 20 --search full`.

## How it works

- **The mod** (`java/bridge-mod`, prebuilt as `mod/SelfStsBridge.jar`) runs beside
  [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod). CommunicationMod sends the game's state to
  the agent and carries out its commands. Our mod adds to that state what the agent needs to follow the game exactly
  (the random number generators' states, among others), and draws the panels.
- **The agent** (`python/sts_bridge`) keeps a *shadow* of the run in our engine (`crates/`, Rust). Every action is
  played in the shadow and in the game, and the two are compared after every step. The network (`models/`, run in
  numpy) reads the shadow's state and picks the next action. If the game and the shadow ever disagree, the agent stops
  the run and writes `divergence.json` in the run's folder, rather than play on from a state it misreads.
- **The networks** (`models/`): `pi3c10` plays (a transformer, 8 layers of width 256, over the game's entities: cards,
  monsters, relics, potions, the map); `w_p3c10` and `v_c10` are the win-probability panel's estimates at map screens
  and inside fights. The search (`--search full`) uses the same three as PyTorch checkpoints (`models/torch/`, from the
  Releases page), `w_p3c10` and `v_c10` to judge the lines it plays out.

## What the mod changes in the game

Nothing about how the game plays, with one exception: Secret Portal's playtime gate. The game offers the Secret Portal
event only after 800 seconds of play, and our simulator has no clock, so the mod opens that gate for the event's roll.
`./play --no-open-portal` keeps the game's rule; the agent then waits on the Act 3 map until the clock passes 800 s.
Everything else the mod does is reading state, drawing panels, and making CommunicationMod's targeted commands face
the player toward the target in the Shield and Spear fight, as the game's own clicks do.

This fork's mod also gives CommunicationMod the Close button of a reward screen a relic opens (Orrery's cards,
Cauldron's potions, Tiny House's rewards: the screen has no Proceed, and CommunicationMod alone knows no way off it,
so a run the network played stopped there with "the game refused 'return'"), adds the Advised panel to the Play screen
while an agent waits at the main menu, and puts a card you put back at a hand selection where it was picked from.

## Troubleshooting

- **"older than V2.2" or "its version cannot be read"**: `./play` plays V2.2 and newer. `./play --no-check-jar` plays
  any build; if it differs from V2.2 in a way that matters, the agent stops the run at the first difference.
- **The game doesn't start, or closes at once**: read `game.log` in the run's folder. The usual causes are another
  CommunicationMod version than 1.2.1, or, on Apple silicon, Rosetta missing for the game's own (Intel) Java
  (`softwareupdate --install-rosetta`).
- **"missing ..." when `./play` starts**: a path in `game.json` is no longer there (the game or a mod moved): run
  `setup_game.py` again, or correct the path in `game.json`.
- **A folder path with spaces**: CommunicationMod splits the agent's command at spaces. On macOS and Linux `./play`
  refuses such a path: move the folder. On Windows it uses the folder's short (8.3) name instead, and refuses only
  where the drive keeps none; then move the folder to a path without spaces, such as `C:\self-sts`.
- **Windows**: the code paths for Windows (finding Steam, starting and stopping the game, the mods' settings kept in
  `bridge-game\home`) are written and unit-tested but have not yet been run on a Windows machine. If something
  fails, `game.log` and `agent.log` in the run's folder say where.
- **The mod jars**: `mod/SelfStsBridge.jar` (the mod) and `mod/SelfStsLaunch.jar` (a small launcher that tells
  ModTheSpire where your game's jar is, so nothing has to be linked or copied) are prebuilt. To build them yourself (a
  JDK 9 or later, bash), run `java/bridge-mod/build.sh` after `setup_game.py`; it replaces the two jars in `mod/`
  (`git checkout mod` puts the prebuilt ones back).

## Repository layout

| Path | What |
|---|---|
| `play`, `play.cmd`, `setup_game.py` | start a run (macOS and Linux; Windows); find your game and the mods |
| `models/` | the three networks (numpy weights and their metadata) |
| `models/torch/` | the search's recipe; its three PyTorch checkpoints go here, from the Releases page (`--search full`) |
| `mod/SelfStsBridge.jar`, `mod/SelfStsLaunch.jar`, `java/bridge-mod/` | the mod and its launcher, prebuilt, and their source |
| `python/sts_bridge/` | the agent: the game connection, the shadow, the network in numpy, the panels |
| `crates/`, `engine/` | the engine: the game's rules in Rust (`crates/`) and its Python package (`engine/`: `sts_env`; prebuilt for each platform by `.github/workflows/wheels.yml`) |
| `python/sts_train/` | the modules of the trainer that the agent reads at play time: three for the network alone, and the search's code and the network's model for `--search full` (the training code is not included) |
| `data/profile/` | the pinned game profile every run starts from, and the game jar's checksum |

## License

MIT (`LICENSE`). Slay the Spire belongs to Mega Crit, and the three mods belong to their authors: see `NOTICE.md`.
