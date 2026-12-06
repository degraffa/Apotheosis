//! `sts_env._native`: the PyO3 + numpy binding of `sts-env` (DESIGN §8).
//!
//! Python owns every buffer. `bind_ring` / `bind_final_pool` validate the numpy arrays once
//! (dtype, shape, C order, alignment, writeability, no overlap) and keep references to them;
//! each `reset` / `step` then turns the stored addresses into slices and runs the whole batch
//! with the GIL released. This is the only crate with `unsafe`.
//!
//! **Contract (the double-buffer rule):** while a `reset`/`step` call runs, Python must not
//! write to the bound arrays or resize them, and must not read the slot being written. Rust
//! holds references to the arrays, so they stay alive while bound.

use numpy::npyffi::flags::{NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE};
use numpy::{
    Element, PyArray1, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1, PyUntypedArray,
    PyUntypedArrayMethods, dtype,
};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use std::path::PathBuf;
use sts_env::buffers::{FinalPool, ObsBlock, Ring};
use sts_env::config::{AutoPolicy, EnvConfig, decision_kind_code};
use sts_env::layout::{ACTION_COUNT, LAYOUT, LAYOUT_VERSION};
use sts_env::schema::{Dtype, OBS_TABLES, RING_ONLY, T_FINAL_GEN, TableSpec};
use sts_env::seed;
use sts_env::sts::{
    Episode, ExamConfig, ExamHeal, Sampler, ScenarioPick, Scenarios, StsConfig, StsGame,
};
use sts_env::toy::{ToyConfig, ToyGame};
use sts_env::{CoreError, EnvGame, VecEnvCore};

mod engine_episode;
mod env_episode;

/// The extension's allocator. The search pool's expansions copy a game per leaf (17 heap blocks
/// freed and allocated, mostly by a thread other than the one that allocated them); glibc's
/// malloc serializes such cross-thread frees, and measured on 13 threads that cost 3x the
/// single-thread time per leaf (57 against 21 us with a modern allocator; notes/design.md
/// 2026-10-03 "The pool's allocator"). mimalloc keeps the per-leaf cost flat under threads.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pyo3::create_exception!(
    _native,
    IllegalActionError,
    PyValueError,
    "An action was masked out and the env is configured to raise (illegal='raise')."
);

/// The game behind the env: the real engine (`"sts"`, the default) or the placeholder toy game
/// (`"toy"`, a test fixture of the env machinery). One per Python env object, built once and
/// never moved in bulk, so the variants' size gap (the real game's config is the larger) costs
/// nothing: clippy's `large_enum_variant` does not apply.
#[allow(clippy::large_enum_variant)]
enum Core {
    Sts(VecEnvCore<StsGame>),
    Toy(VecEnvCore<ToyGame>),
}

/// Runs `$body` with `$c` bound to the inner `VecEnvCore` of either game.
macro_rules! with_core {
    ($core:expr, $c:ident => $body:expr) => {
        match $core {
            Core::Sts($c) => $body,
            Core::Toy($c) => $body,
        }
    };
}

/// A parsed `config`: the env settings and the game with its own settings (one per env built;
/// the size gap of the variants costs nothing, as [`Core`]'s).
#[allow(clippy::large_enum_variant)]
enum GameConfig {
    Sts(StsConfig),
    Toy(ToyConfig),
}

fn core_err(e: CoreError) -> PyErr {
    match e {
        CoreError::IllegalAction { .. } => IllegalActionError::new_err(e.to_string()),
        CoreError::Buffer(_) | CoreError::Config(_) | CoreError::Pool(_) => {
            PyValueError::new_err(e.to_string())
        }
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

/// A bound numpy array: base address and element count, kept alive by `_owner`.
struct Buf {
    _owner: Py<PyAny>,
    addr: usize,
    len: usize,
    bytes: usize,
}

fn check_dtype<T: Element>(
    py: Python<'_>,
    arr: &Bound<'_, PyUntypedArray>,
    name: &str,
) -> PyResult<()> {
    if arr.dtype().is_equiv_to(&dtype::<T>(py)) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "buffer {name:?}: dtype {} does not match the schema's {}",
            arr.dtype(),
            dtype::<T>(py)
        )))
    }
}

/// Validates `d[name]` as a C-contiguous, aligned, writeable array of shape `lead + spec`.
fn bind_one(
    py: Python<'_>,
    d: &Bound<'_, PyDict>,
    name: &str,
    lead: &[usize],
    spec: &TableSpec,
) -> PyResult<Buf> {
    let obj = d
        .get_item(name)?
        .ok_or_else(|| PyKeyError::new_err(format!("missing buffer {name:?}")))?;
    let arr = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("buffer {name:?} is not a numpy array")))?;
    match spec.dtype {
        Dtype::I32 => check_dtype::<i32>(py, arr, name)?,
        Dtype::I16 => check_dtype::<i16>(py, arr, name)?,
        Dtype::U8 => check_dtype::<u8>(py, arr, name)?,
    }
    let want: Vec<usize> = lead.iter().chain(spec.shape).copied().collect();
    if arr.shape() != want.as_slice() {
        return Err(PyValueError::new_err(format!(
            "buffer {name:?}: shape {:?}, expected {want:?}",
            arr.shape()
        )));
    }
    // SAFETY: `as_array_ptr` points to the live PyArrayObject we hold a reference to.
    let (flags, data) = unsafe {
        let raw = &*arr.as_array_ptr();
        (raw.flags, raw.data)
    };
    for (flag, what) in [
        (NPY_ARRAY_C_CONTIGUOUS, "C-contiguous"),
        (NPY_ARRAY_ALIGNED, "aligned"),
        (NPY_ARRAY_WRITEABLE, "writeable"),
    ] {
        if flags & flag == 0 {
            return Err(PyValueError::new_err(format!(
                "buffer {name:?} must be {what}"
            )));
        }
    }
    let len: usize = want.iter().product();
    if len == 0 {
        return Err(PyValueError::new_err(format!("buffer {name:?} is empty")));
    }
    Ok(Buf {
        _owner: obj.unbind(),
        addr: data as usize,
        len,
        bytes: len * spec.dtype.size(),
    })
}

/// An input slice's address range, for the overlap checks.
fn span<'a, T>(s: &[T], name: &'a str) -> (usize, usize, &'a str) {
    (s.as_ptr() as usize, std::mem::size_of_val(s), name)
}

/// Fails if any two ranges overlap.
fn check_disjoint(mut ranges: Vec<(usize, usize, String)>) -> PyResult<()> {
    ranges.sort_by_key(|r| r.0);
    for w in ranges.windows(2) {
        if w[0].0 + w[0].1 > w[1].0 {
            return Err(PyValueError::new_err(format!(
                "buffers {:?} and {:?} overlap",
                w[0].2, w[1].2
            )));
        }
    }
    Ok(())
}

/// # Safety
/// `b` must describe a live, exclusively accessed allocation of `b.len` `T`s.
unsafe fn slice_mut<'a, T>(b: &Buf) -> &'a mut [T] {
    unsafe { std::slice::from_raw_parts_mut(b.addr as *mut T, b.len) }
}

/// # Safety
/// `bufs` must be the obs-table buffers in canonical order (`OBS_TABLES`), valid as for
/// [`slice_mut`].
unsafe fn obs_block<'a>(bufs: &[Buf]) -> ObsBlock<'a> {
    unsafe { obs_block_held(|i| Some(&bufs[i])) }
}

/// [`obs_block`] where `buf(i)` is `OBS_TABLES[i]`'s buffer, `None` for a table the caller left
/// out (an empty slice: `replay_games`' optional tables).
///
/// # Safety
/// As for [`obs_block`], for every buffer given.
unsafe fn obs_block_held<'a, 'b>(buf: impl Fn(usize) -> Option<&'b Buf>) -> ObsBlock<'a> {
    unsafe fn held<'a, T>(b: Option<&Buf>) -> &'a mut [T] {
        match b {
            Some(b) => unsafe { slice_mut(b) },
            None => &mut [],
        }
    }
    unsafe {
        ObsBlock {
            scalars: held(buf(0)),
            cards: held(buf(1)),
            cards_b: held(buf(2)),
            hand_dmg: held(buf(3)),
            monsters: held(buf(4)),
            powers: held(buf(5)),
            potions: held(buf(6)),
            options: held(buf(7)),
            relics: held(buf(8)),
            map: held(buf(9)),
            mask: held(buf(10)),
            paths: held(buf(11)),
            bags: held(buf(12)),
            cards_draw: held(buf(13)),
            next_hand: held(buf(14)),
            act_deck: held(buf(15)),
            orbs: held(buf(16)),
            counts: held(buf(17)),
            hashes: held(buf(18)),
        }
    }
}
// The indices above are `OBS_TABLES`' (schema 2.0: `orbs` at 16, the derived tables after it).
const _: () = {
    assert!(OBS_TABLES.len() == 19);
    assert!(sts_env::schema::HASHED_TABLES == 17);
};

/// The bound ring: obs tables then the ring-only buffers, in schema order.
struct RingBufs {
    t: usize,
    n: usize,
    bufs: Vec<Buf>,
}

impl RingBufs {
    /// # Safety
    /// The bound arrays must be alive (guaranteed by `_owner`) and not accessed by anyone
    /// else for the lifetime of the view (the documented contract).
    unsafe fn view(&self) -> Ring<'_> {
        let o = OBS_TABLES.len();
        unsafe {
            Ring {
                t: self.t,
                n: self.n,
                obs: obs_block(&self.bufs[..o]),
                events: slice_mut(&self.bufs[o]),
                ep_stats: slice_mut(&self.bufs[o + 1]),
                terminated: slice_mut(&self.bufs[o + 2]),
                truncated: slice_mut(&self.bufs[o + 3]),
                outcome: slice_mut(&self.bufs[o + 4]),
                error_code: slice_mut(&self.bufs[o + 5]),
                final_ref: slice_mut(&self.bufs[o + 6]),
            }
        }
    }
}

/// The bound final pool: obs tables then `final_gen`.
struct FinalBufs {
    kf: usize,
    bufs: Vec<Buf>,
}

impl FinalBufs {
    /// # Safety
    /// As for [`RingBufs::view`].
    unsafe fn view(&self) -> FinalPool<'_> {
        let o = OBS_TABLES.len();
        unsafe {
            FinalPool {
                kf: self.kf,
                obs: obs_block(&self.bufs[..o]),
                gen_: slice_mut(&self.bufs[o]),
            }
        }
    }
}

fn all_ranges(ring: Option<&RingBufs>, fin: Option<&FinalBufs>) -> Vec<(usize, usize, String)> {
    let mut v = Vec::new();
    if let Some(r) = ring {
        let names = OBS_TABLES.iter().chain(RING_ONLY.iter()).map(|t| t.name);
        for (b, name) in r.bufs.iter().zip(names) {
            v.push((b.addr, b.bytes, format!("ring.{name}")));
        }
    }
    if let Some(f) = fin {
        let names = OBS_TABLES
            .iter()
            .map(|t| t.name)
            .chain(std::iter::once("final_gen"));
        for (b, name) in f.bufs.iter().zip(names) {
            v.push((b.addr, b.bytes, format!("final.{name}")));
        }
    }
    v
}

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>> {
    match d.get_item(key)? {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => v.extract::<T>().map(Some).map_err(|e| {
            let e: PyErr = e.into();
            PyValueError::new_err(format!("config[{key:?}]: {e}"))
        }),
    }
}

const ENV_KEYS: &[&str] = &[
    "game",
    "sts",
    "decision_cap",
    "turn_cap",
    "stall_turns",
    "turn_stall_plays",
    "caps_lose",
    "stall_best",
    "revive_turn_cap",
    "auto",
    "single_legal_auto",
    "final_obs",
    "illegal",
    "hand_dmg",
    "max_auto_chain",
    "max_start_attempts",
    "crash_dir",
    "toy",
];
/// A config's ascension levels: one level (an int) or a list of ints. A Python bool is an int
/// subclass, so `True` would extract as 1: bools are refused outright.
fn ascension_levels(v: &Bound<'_, PyAny>, key: &str) -> PyResult<Vec<i32>> {
    let bad = || {
        PyValueError::new_err(format!(
            "sts config: {key} must be an int or a list of ints (not a bool)"
        ))
    };
    let is_bool = |x: &Bound<'_, PyAny>| x.is_instance_of::<PyBool>();
    if is_bool(v) {
        return Err(bad());
    }
    if let Ok(a) = v.extract::<i32>() {
        return Ok(vec![a]);
    }
    let items = v.extract::<Vec<Bound<'_, PyAny>>>().map_err(|_| bad())?;
    let mut levels = Vec::with_capacity(items.len());
    for x in &items {
        if is_bool(x) {
            return Err(bad());
        }
        levels.push(x.extract::<i32>().map_err(|_| bad())?);
    }
    Ok(levels)
}

const STS_KEYS: &[&str] = &[
    "character",
    "episode",
    "neow_fraction",
    "final_act",
    "neow_ascension",
    "sampler",
    "hp_min",
    "encounters",
    "hp",
    "max_hp",
    "debug_hand_dmg_hash",
    "free_kill",
    "gold_escrow",
    "key_forfeit",
    "auto_claim_potions",
    "deck_select_no_potions",
    "afterstate_nodes",
    "match_game_auto",
    "chest_auto",
    "claims_auto",
    "discard_only_for_waiting_potion",
    "run_ends_at_kill",
    "secret_portal_decline",
    "deck_extra",
    "relics_extra",
    "potions",
    "potions_random",
    "content",
    "ascension",
    "scenarios",
    "scenario_pick",
    "exam",
];
/// The keys of `sts.exam` (the Act-2 exam, schema 1.12).
const EXAM_KEYS: &[&str] = &["encounters", "heal"];
/// The `sts` keys only the uniform sampler takes.
const UNIFORM_KEYS: &[&str] = &["encounters", "hp", "max_hp"];
/// The `sts` keys the file sampler refuses besides [`UNIFORM_KEYS`] and `hp_min`: they would
/// change the scenarios' loadouts (`ascension` is refused unless 0, by `StsConfig::validate`).
const FILE_REFUSED_KEYS: &[&str] = &["deck_extra", "relics_extra", "potions", "potions_random"];
const TOY_KEYS: &[&str] = &[
    "max_hp",
    "potion_chance_pct",
    "encounter",
    "panic_per_mille",
];

fn check_keys(d: &Bound<'_, PyDict>, allowed: &[&str], what: &str) -> PyResult<()> {
    for k in d.keys() {
        let k: String = k.extract()?;
        if !allowed.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown {what} key {k:?} (allowed: {allowed:?})"
            )));
        }
    }
    Ok(())
}

fn parse_config(cfg: Option<&Bound<'_, PyDict>>) -> PyResult<(EnvConfig, GameConfig)> {
    let mut env = EnvConfig::default();
    let Some(d) = cfg else {
        return Ok((env, GameConfig::Sts(StsConfig::default())));
    };
    check_keys(d, ENV_KEYS, "config")?;
    let game = get::<String>(d, "game")?.unwrap_or_else(|| StsGame::NAME.to_string());
    if game != StsGame::NAME && game != ToyGame::NAME {
        return Err(PyValueError::new_err(format!(
            "game {game:?} is not available (have: 'sts', the real engine, and 'toy', the \
             placeholder test fixture)"
        )));
    }
    for (key, owner) in [("sts", StsGame::NAME), ("toy", ToyGame::NAME)] {
        if game != owner && d.get_item(key)?.is_some() {
            return Err(PyValueError::new_err(format!(
                "config[{key:?}] configures game {owner:?}, but game is {game:?}"
            )));
        }
    }
    if let Some(v) = get(d, "decision_cap")? {
        env.decision_cap = v;
    }
    if let Some(v) = get(d, "turn_cap")? {
        env.turn_cap = v;
    }
    if let Some(v) = get(d, "stall_turns")? {
        env.stall_turns = v;
    }
    if let Some(v) = get(d, "turn_stall_plays")? {
        env.turn_stall_plays = v;
    }
    if let Some(v) = get(d, "caps_lose")? {
        env.caps_lose = v;
    }
    if let Some(v) = get(d, "stall_best")? {
        env.stall_best = v;
    }
    if let Some(v) = get(d, "revive_turn_cap")? {
        env.revive_turn_cap = v;
    }
    if let Some(v) = get(d, "single_legal_auto")? {
        env.single_legal_auto = v;
    }
    if let Some(v) = get(d, "hand_dmg")? {
        env.hand_dmg = v;
    }
    if let Some(v) = get(d, "max_auto_chain")? {
        env.max_auto_chain = v;
    }
    if let Some(v) = get(d, "max_start_attempts")? {
        env.max_start_attempts = v;
    }
    if let Some(v) = get::<String>(d, "crash_dir")? {
        env.crash_dir = Some(PathBuf::from(v));
    }
    if let Some(v) = get::<String>(d, "final_obs")? {
        env.final_obs_all_done = match v.as_str() {
            "truncated" => false,
            "all" => true,
            _ => {
                return Err(PyValueError::new_err(
                    "final_obs must be 'truncated' or 'all'",
                ));
            }
        };
    }
    if let Some(v) = get::<String>(d, "illegal")? {
        env.raise_on_illegal = match v.as_str() {
            "flag" => false,
            "raise" => true,
            _ => return Err(PyValueError::new_err("illegal must be 'flag' or 'raise'")),
        };
    }
    if let Some(auto) = get::<Bound<'_, PyDict>>(d, "auto")? {
        for (k, v) in auto.iter() {
            let kind =
                decision_kind_code(&k.extract::<String>()?).map_err(PyValueError::new_err)?;
            let pol = AutoPolicy::parse(&v.extract::<String>()?).map_err(PyValueError::new_err)?;
            env.auto[kind] = pol;
        }
    }
    if game == StsGame::NAME {
        let mut sts = StsConfig::default();
        // The scenario file's path (`sts.scenarios`), loaded once the content mode is known.
        let mut scenarios: Option<PathBuf> = None;
        if let Some(t) = get::<Bound<'_, PyDict>>(d, "sts")? {
            check_keys(&t, STS_KEYS, "sts config")?;
            // The class every episode plays (the multi-character port's step S9; absent or
            // "ironclad": the Ironclad, the same config). Its starting HP is the Uniform
            // sampler's default `max_hp` (the Ironclad's 80 as before), which `max_hp` sets.
            if let Some(c) = get::<String>(&t, "character")? {
                let class = sts_env::sts::parse_character(&c)
                    .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?;
                sts = sts.with_character(class);
            }
            // `episode` ("combat" | "act", schema 1.8; "run", M5) and `neow_fraction` (act and
            // run only); `neow_ascension` with `ascension` below. A run episode's decision cap
            // defaults to `RUN_DECISION_CAP` and its combats' turn cap to `RUN_TURN_CAP` when the
            // config names none.
            if let Some(e) = get::<String>(&t, "episode")? {
                sts.episode = Episode::parse(&e)
                    .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?;
                if sts.episode == Episode::Run && get::<u32>(d, "decision_cap")?.is_none() {
                    env.decision_cap = sts_env::sts::RUN_DECISION_CAP;
                }
                if sts.episode == Episode::Run && get::<u32>(d, "turn_cap")?.is_none() {
                    env.turn_cap = sts_env::sts::RUN_TURN_CAP;
                }
            }
            if let Some(f) = get::<f64>(&t, "neow_fraction")? {
                sts.neow_fraction = f as f32;
            }
            // The final act (Neow starts, and row starts from rows that carry it, HL-ENG): left
            // out, the env's default (`StsConfig::plays_final_act`: on for act and run episodes
            // since HEART-ROWS); `StsConfig::validate` owns the rules.
            if let Some(b) = get::<bool>(&t, "final_act")? {
                sts.final_act = Some(b);
            }
            // The Act-2 exam (schema 1.12): `{"encounters": [...], "heal": "ascension"}`, act
            // episodes only (`StsConfig::validate`).
            if let Some(x) = get::<Bound<'_, PyDict>>(&t, "exam")? {
                check_keys(&x, EXAM_KEYS, "sts.exam config")?;
                let encounters = get::<Vec<String>>(&x, "encounters")?.ok_or_else(|| {
                    PyValueError::new_err("sts config: exam needs encounters (a list of keys)")
                })?;
                let heal = match get::<String>(&x, "heal")? {
                    None => ExamHeal::default(),
                    Some(h) => ExamHeal::parse(&h)
                        .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?,
                };
                sts.exam = Some(ExamConfig {
                    encounters: encounters
                        .iter()
                        .map(|n| StsConfig::parse_encounter(n))
                        .collect::<Result<_, _>>()
                        .map_err(|e| PyValueError::new_err(format!("sts config: exam: {e}")))?,
                    heal,
                });
            }
            let name = get::<String>(&t, "sampler")?.unwrap_or_else(|| "uniform".to_string());
            sts.sampler = Sampler::parse(&name, get(&t, "hp_min")?)
                .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?;
            let file = matches!(sts.sampler, Sampler::File { .. });
            if let Some(p) = get::<String>(&t, "scenario_pick")? {
                if !file {
                    return Err(PyValueError::new_err(format!(
                        "sts config: scenario_pick applies to the file sampler only (sampler is \
                         {name:?})"
                    )));
                }
                sts.sampler = Sampler::File {
                    pick: ScenarioPick::parse(&p)
                        .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?,
                };
            }
            if sts.sampler != Sampler::Uniform {
                for k in UNIFORM_KEYS {
                    if t.get_item(k)?.is_some() {
                        let why = if file {
                            "plays each scenario's encounter and HP as written"
                        } else {
                            "draws its own encounter and HP (hp_min sets the HP range)"
                        };
                        return Err(PyValueError::new_err(format!(
                            "sts config: {k:?} applies to the uniform sampler only; sampler \
                             {name:?} {why}"
                        )));
                    }
                }
            }
            if file {
                for k in FILE_REFUSED_KEYS {
                    if t.get_item(k)?.is_some() {
                        return Err(PyValueError::new_err(format!(
                            "sts config: {k:?} does not apply to the file sampler, which plays \
                             each scenario's loadout as written"
                        )));
                    }
                }
            }
            // A `str` or any `os.PathLike`.
            scenarios = get::<PathBuf>(&t, "scenarios")?;
            if let Some(v) = get(&t, "debug_hand_dmg_hash")? {
                sts.debug_hand_dmg_hash = v;
            }
            // The free-kill export (schema 1.17; off by default): `scalars` 53-56.
            if let Some(v) = get(&t, "free_kill")? {
                sts.free_kill = v;
            }
            // The thieves' escrow and the fight's permanent gold (schema 1.24; off by default):
            // `monsters` 21-22, and `events` 28-31 in act and run episodes.
            if let Some(v) = get(&t, "gold_escrow")? {
                sts.gold_escrow = v;
            }
            // The key forfeit (schema 1.25; off by default; run episodes under the final act):
            // the outcome FORFEIT and `ep_stats.forfeit_keys`.
            if let Some(v) = get(&t, "key_forfeit")? {
                sts.key_forfeit = v;
            }
            // Reward potions claimed by the env (2026-10-20; on by default since 2026-11-01,
            // `false` the agent's claims of before; no schema change):
            // `StsConfig::auto_claim_potions`.
            if let Some(v) = get(&t, "auto_claim_potions")? {
                sts.auto_claim_potions = v;
            }
            // No potion verbs at DECK_SELECT (2026-10-27; on by default since 2026-11-01,
            // `false` the potion verbs of before; no schema change):
            // `StsConfig::deck_select_no_potions`.
            if let Some(v) = get(&t, "deck_select_no_potions")? {
                sts.deck_select_no_potions = v;
            }
            // Afterstate nodes (2026-10-28; on by default since 2026-11-01, `false` the
            // single-legal auto-steps of before; no schema change): out of combat no
            // single-legal decision is auto-applied. `StsConfig::afterstate_nodes`.
            if let Some(v) = get(&t, "afterstate_nodes")? {
                sts.afterstate_nodes = v;
            }
            // Match and Keep by rule (2026-10-31; on by default since the same day, `false` the
            // agent's picks of before; no schema change): the env flips the lowest face-down
            // position at every MATCH_GAME decision. `StsConfig::match_game_auto`.
            if let Some(v) = get(&t, "match_game_auto")? {
                sts.match_game_auto = v;
            }
            // A closed chest opened by the env (on by default; `false` a local addition of
            // 2026-12-05 for the bridge's advisor: the chest is the agent's decision with the open
            // its one unmasked action, so a human's Proceed past it can be followed; no schema
            // change). `StsConfig::chest_auto`.
            if let Some(v) = get(&t, "chest_auto")? {
                sts.chest_auto = v;
            }
            // A reward screen's gold and potions claimed by the env (on by default; `false` a
            // local addition of 2026-12-05 for the bridge's advisor: each claim is the agent's
            // decision with the claim its one unmasked action, so a human's clicks in another
            // order can be followed; no schema change). `StsConfig::claims_auto`.
            if let Some(v) = get(&t, "claims_auto")? {
                sts.claims_auto = v;
            }
            // Discards only for a waiting potion (the user's rule of 2026-10-29; on by default
            // since 2026-11-02, `false` the discards of before; no schema change): DISCARD_POTION
            // masked unless every slot is full, no Sozu, and a potion waits at the decision.
            // `StsConfig::discard_only_for_waiting_potion`.
            if let Some(v) = get(&t, "discard_only_for_waiting_potion")? {
                sts.discard_only_for_waiting_potion = v;
            }
            // A run-ending kill is terminal at the killing step (the user's rule of 2026-11-03; on
            // by default since the same day, `false` the trailing Proceed row of before; no schema
            // change): the Proceed of a done boss room whose click ends the run is an auto-step of
            // the killing step. `StsConfig::run_ends_at_kill`.
            if let Some(v) = get(&t, "run_ends_at_kill")? {
                sts.run_ends_at_kill = v;
            }
            // The Secret Portal by rule (the user's rule of 2026-11-11; on by default since the
            // same day, `false` the agent's own choice of before; no schema change): the env
            // clicks leave at the Secret Portal's first page. `StsConfig::secret_portal_decline`.
            if let Some(v) = get(&t, "secret_portal_decline")? {
                sts.secret_portal_decline = v;
            }
            if let Some(v) = get::<Vec<String>>(&t, "encounters")? {
                sts.encounters = v
                    .iter()
                    .map(|n| StsConfig::parse_encounter(n))
                    .collect::<Result<_, _>>()
                    .map_err(PyValueError::new_err)?;
            }
            if let Some(v) = get(&t, "max_hp")? {
                sts.max_hp = v;
            }
            if let Some(v) = get(&t, "hp")? {
                sts.hp = Some(v);
            }
            if let Some(v) = get::<Vec<String>>(&t, "deck_extra")? {
                sts.deck_extra = v
                    .iter()
                    .map(|n| StsConfig::parse_card(n))
                    .collect::<Result<_, _>>()
                    .map_err(|e| PyValueError::new_err(format!("sts config: deck_extra: {e}")))?;
            }
            if let Some(v) = get::<Vec<String>>(&t, "relics_extra")? {
                sts.relics_extra = v
                    .iter()
                    .map(|n| StsConfig::parse_relic(n))
                    .collect::<Result<_, _>>()
                    .map_err(|e| PyValueError::new_err(format!("sts config: relics_extra: {e}")))?;
            }
            if let Some(v) = get::<Vec<String>>(&t, "potions")? {
                sts.potions = v
                    .iter()
                    .map(|n| StsConfig::parse_potion(n))
                    .collect::<Result<_, _>>()
                    .map_err(|e| PyValueError::new_err(format!("sts config: potions: {e}")))?;
            }
            if let Some(v) = get(&t, "potions_random")? {
                sts.potions_random = v;
            }
            if let Some(v) = get::<String>(&t, "content")? {
                sts.content = StsConfig::parse_content(&v)
                    .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?;
            }
            // One level (an int) or the levels drawn per episode (a list of ints): `ascension`,
            // and `neow_ascension` (the levels of the Neow starts).
            for key in ["ascension", "neow_ascension"] {
                if let Some(v) = t.get_item(key)?
                    && !v.is_none()
                {
                    let levels = ascension_levels(&v, key)?;
                    if key == "ascension" {
                        sts.ascension = levels;
                    } else {
                        sts.neow_ascension = levels;
                    }
                }
            }
        }
        // The file sampler's table: read and checked here, once per config (a VecEnv shares it
        // between its slots; a live one's table is reused for the same file), without the GIL.
        match (matches!(sts.sampler, Sampler::File { .. }), scenarios) {
            (true, Some(path)) => {
                let content = sts.content.clone();
                let table = d
                    .py()
                    .detach(|| Scenarios::load(&path, content.as_deref()))
                    .map_err(|e| PyValueError::new_err(format!("sts config: scenarios: {e}")))?;
                sts.scenarios = Some(table);
            }
            (true, None) => {
                return Err(PyValueError::new_err(
                    "sts config: sampler \"file\" needs scenarios (a scenario file's path)",
                ));
            }
            (false, Some(_)) => {
                return Err(PyValueError::new_err(format!(
                    "sts config: scenarios apply to the file sampler only (sampler is {:?})",
                    sts.sampler.name()
                )));
            }
            (false, None) => {}
        }
        sts.validate()
            .map_err(|e| PyValueError::new_err(format!("sts config: {e}")))?;
        return Ok((env, GameConfig::Sts(sts)));
    }
    let mut toy = ToyConfig::default();
    if let Some(t) = get::<Bound<'_, PyDict>>(d, "toy")? {
        check_keys(&t, TOY_KEYS, "toy config")?;
        if let Some(v) = get(&t, "max_hp")? {
            toy.max_hp = v;
        }
        if let Some(v) = get(&t, "potion_chance_pct")? {
            toy.potion_chance_pct = v;
        }
        if let Some(v) = get::<u8>(&t, "encounter")? {
            if !(1..=3).contains(&v) {
                return Err(PyValueError::new_err("toy encounter must be 1, 2 or 3"));
            }
            toy.encounter = Some(v);
        }
        if let Some(v) = get(&t, "panic_per_mille")? {
            toy.panic_per_mille = v;
        }
    }
    Ok((env, GameConfig::Toy(toy)))
}

/// The batched env core. The Python class `sts_env.VecEnv` wraps it.
#[pyclass(module = "sts_env._native", name = "VecEnvCore")]
struct PyVecEnv {
    core: Core,
    ring: Option<RingBufs>,
    fin: Option<FinalBufs>,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, num_threads=None, seed=0, config=None))]
    fn new(
        num_envs: usize,
        num_threads: Option<usize>,
        seed: u64,
        config: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (env_cfg, game_cfg) = parse_config(config)?;
        let core = match game_cfg {
            GameConfig::Sts(g) => Core::Sts(
                VecEnvCore::new(num_envs, num_threads, seed, env_cfg, g).map_err(core_err)?,
            ),
            GameConfig::Toy(g) => Core::Toy(
                VecEnvCore::new(num_envs, num_threads, seed, env_cfg, g).map_err(core_err)?,
            ),
        };
        Ok(Self {
            core,
            ring: None,
            fin: None,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        with_core!(&self.core, c => c.num_envs())
    }
    #[getter]
    fn num_threads(&self) -> usize {
        with_core!(&self.core, c => c.num_threads())
    }
    /// The game behind the env (`"sts"` or `"toy"`).
    #[getter]
    fn game(&self) -> &'static str {
        match self.core {
            Core::Sts(_) => StsGame::NAME,
            Core::Toy(_) => ToyGame::NAME,
        }
    }
    #[getter]
    fn ring_t(&self) -> Option<usize> {
        self.ring.as_ref().map(|r| r.t)
    }
    #[getter]
    fn kf(&self) -> Option<usize> {
        self.fin.as_ref().map(|f| f.kf)
    }
    /// Panics caught so far: `ENGINE_ERROR` rows plus `start_errors`.
    #[getter]
    fn engine_errors(&self) -> u64 {
        with_core!(&self.core, c => c.engine_errors())
    }
    /// Panics while starting an episode (counted and skipped; no ring row).
    #[getter]
    fn start_errors(&self) -> u64 {
        with_core!(&self.core, c => c.start_errors())
    }
    /// Episodes that ended before their first agent decision (counted and skipped).
    #[getter]
    fn empty_episodes(&self) -> u64 {
        with_core!(&self.core, c => c.empty_episodes())
    }
    /// Seeds skipped because the game refuses them (trial-name seeds, DESIGN §8).
    #[getter]
    fn refused_seeds(&self) -> u64 {
        with_core!(&self.core, c => c.refused_seeds())
    }
    /// Episodes the within-turn guard ended (`turn_stall_plays`; outcome STALLED).
    #[getter]
    fn play_stalls(&self) -> u64 {
        with_core!(&self.core, c => c.play_stalls())
    }
    /// The env-level config as a debug string.
    fn config_repr(&self) -> String {
        with_core!(&self.core, c => format!("{:?} {:?}", c.cfg, c.game_config()))
    }

    /// The schema as JSON (tables, typed columns, vocabularies, enums, versions, budget).
    fn schema(&self) -> String {
        with_core!(&self.core, c => c.schema_json())
    }

    /// Static per-slot action metadata: `verb u8[256]`, `src_table u8[256]`,
    /// `src_row i16[256]`, `tgt_row i16[256]`, and `version`.
    fn action_layout<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let verb: Vec<u8> = LAYOUT.iter().map(|m| m.verb as u8).collect();
        let src_table: Vec<u8> = LAYOUT.iter().map(|m| m.src_table as u8).collect();
        let src_row: Vec<i16> = LAYOUT.iter().map(|m| m.src_row).collect();
        let tgt_row: Vec<i16> = LAYOUT.iter().map(|m| m.tgt_row).collect();
        d.set_item("verb", PyArray1::from_vec(py, verb))?;
        d.set_item("src_table", PyArray1::from_vec(py, src_table))?;
        d.set_item("src_row", PyArray1::from_vec(py, src_row))?;
        d.set_item("tgt_row", PyArray1::from_vec(py, tgt_row))?;
        d.set_item("version", LAYOUT_VERSION)?;
        d.set_item("action_count", ACTION_COUNT)?;
        Ok(d)
    }

    /// Static per-id tables (`card_meta`, …), `int16`, shaped as in the schema.
    fn static_tables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (spec, data) in with_core!(&self.core, c => c.static_tables()).tables {
            let arr = PyArray1::from_vec(py, data).reshape(spec.shape.to_vec())?;
            d.set_item(spec.name, arr)?;
        }
        Ok(d)
    }

    /// Binds a Python-owned ring: a dict with every obs and ring table shaped `[T, N, ...]`.
    fn bind_ring(&mut self, py: Python<'_>, d: &Bound<'_, PyDict>) -> PyResult<usize> {
        let n = self.num_envs();
        let t = {
            let first = d
                .get_item("scalars")?
                .ok_or_else(|| PyKeyError::new_err("missing buffer \"scalars\""))?;
            let arr = first
                .cast::<PyUntypedArray>()
                .map_err(|_| PyValueError::new_err("buffer \"scalars\" is not a numpy array"))?;
            *arr.shape()
                .first()
                .ok_or_else(|| PyValueError::new_err("buffer \"scalars\" has no T axis"))?
        };
        if t == 0 {
            return Err(PyValueError::new_err("ring needs T >= 1"));
        }
        let mut bufs = Vec::new();
        for spec in OBS_TABLES.iter().chain(RING_ONLY.iter()) {
            bufs.push(bind_one(py, d, spec.name, &[t, n], spec)?);
        }
        let ring = RingBufs { t, n, bufs };
        check_disjoint(all_ranges(Some(&ring), self.fin.as_ref()))?;
        self.ring = Some(ring);
        with_core!(&mut self.core, c => c.invalidate_last_slot());
        Ok(t)
    }

    /// Binds a Python-owned final pool: every obs table shaped `[N, Kf, ...]` plus
    /// `final_gen [N, Kf] int32`.
    fn bind_final_pool(&mut self, py: Python<'_>, d: &Bound<'_, PyDict>) -> PyResult<usize> {
        let n = self.num_envs();
        let kf = {
            let g = d
                .get_item("final_gen")?
                .ok_or_else(|| PyKeyError::new_err("missing buffer \"final_gen\""))?;
            let arr = g
                .cast::<PyUntypedArray>()
                .map_err(|_| PyValueError::new_err("buffer \"final_gen\" is not a numpy array"))?;
            if arr.ndim() != 2 {
                return Err(PyValueError::new_err("final_gen must be [N, Kf]"));
            }
            arr.shape()[1]
        };
        if kf == 0 || kf > i16::MAX as usize {
            return Err(PyValueError::new_err("Kf out of range"));
        }
        let mut bufs = Vec::new();
        for spec in OBS_TABLES.iter() {
            bufs.push(bind_one(py, d, spec.name, &[n, kf], spec)?);
        }
        bufs.push(bind_one(py, d, "final_gen", &[n, kf], &T_FINAL_GEN)?);
        let fin = FinalBufs { kf, bufs };
        check_disjoint(all_ranges(self.ring.as_ref(), Some(&fin)))?;
        self.fin = Some(fin);
        Ok(kf)
    }

    fn unbind_final_pool(&mut self) {
        self.fin = None;
    }

    /// Starts a new episode in every env; writes slot `out_slot` (GIL released).
    fn reset(&mut self, py: Python<'_>, out_slot: usize) -> PyResult<()> {
        let ring = self
            .ring
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("bind_ring() first"))?;
        let core = &mut self.core;
        py.detach(|| {
            // SAFETY: the arrays are alive (held by `ring`), validated at bind time, disjoint,
            // and by contract untouched by Python during the call.
            let mut view = unsafe { ring.view() };
            with_core!(core, c => c.reset(&mut view, out_slot))
        })
        .map_err(core_err)
    }

    /// Steps every env with `actions[i]` (int32 [N]); writes slot `out_slot` (GIL released).
    fn step(
        &mut self,
        py: Python<'_>,
        actions: PyReadonlyArray1<'_, i32>,
        out_slot: usize,
    ) -> PyResult<()> {
        let ring = self
            .ring
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("bind_ring() first"))?;
        let acts = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous int32 array"))?;
        let a0 = acts.as_ptr() as usize;
        let a1 = a0 + std::mem::size_of_val(acts);
        for (addr, bytes, name) in all_ranges(Some(ring), self.fin.as_ref()) {
            if a0 < addr + bytes && addr < a1 {
                return Err(PyValueError::new_err(format!(
                    "actions overlap bound buffer {name:?}"
                )));
            }
        }
        let fin = self.fin.as_ref();
        let core = &mut self.core;
        py.detach(|| {
            // SAFETY: as in `reset`; `acts` is disjoint from every bound buffer (checked).
            let mut view = unsafe { ring.view() };
            let mut pool = fin.map(|f| unsafe { f.view() });
            with_core!(core, c => c.step(acts, &mut view, out_slot, pool.as_mut()))
        })
        .map_err(core_err)
    }

    /// Queues `seeds` (uint64) for env `i`'s next episodes; the training stream resumes after.
    fn set_seed_queue(&mut self, i: usize, seeds: PyReadonlyArray1<'_, u64>) -> PyResult<()> {
        let s = seeds
            .as_slice()
            .map_err(|_| PyValueError::new_err("seeds must be contiguous"))?;
        with_core!(&mut self.core, c => c.set_seed_queue(i, s)).map_err(core_err)
    }

    fn seed_queue_len(&self, i: usize) -> PyResult<usize> {
        if i >= self.num_envs() {
            return Err(PyValueError::new_err("env index out of range"));
        }
        Ok(with_core!(&self.core, c => c.env(i).seed_queue_len()))
    }

    /// Each env's current episode's seed (uint64 `[N]`): the episode its newest ring slot's
    /// decision belongs to (after a done step, the new episode's). O(N), no game state read.
    fn episode_seeds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let mut out = vec![0u64; self.num_envs()];
        with_core!(&self.core, c => c.episode_seeds(&mut out));
        PyArray1::from_vec(py, out)
    }

    /// Python has gathered the final pool: restart the per-env overflow count.
    fn release_final_pool(&mut self) {
        with_core!(&mut self.core, c => c.release_final_pool());
    }

    // -- the search pool (`sts_env::search`, DESIGN §14) ------------------------------------

    /// Copies the episode of an `EnvEpisode` into env `i` (`EnvSlot::copy_episode_from`, the
    /// search pool's own clone: afterwards the two step identically, under this env's game
    /// config), so that `pool_roots` can start the search from it: the bridge's play-time search
    /// on its shadow env (`sts_bridge.search`). The env's ring and seeding are left alone: the ring
    /// rows still hold the env's old decision until the caller writes the episode's observation
    /// there. A `step` plays the loaded episode on (the doors tools' and `sts_train.heart_perturb`'s
    /// worlds; its `test_heart_perturb` checks such worlds against the natural games), its end
    /// autoresets from the env's own seed queue. Refuses the toy game, an episode that ended, and
    /// `i` out of range.
    fn load_episode(&mut self, i: usize, ep: PyRef<'_, env_episode::PyEnvEpisode>) -> PyResult<()> {
        let Core::Sts(c) = &mut self.core else {
            return Err(PyValueError::new_err(
                "load_episode needs the real game (game='sts')",
            ));
        };
        if i >= c.num_envs() {
            return Err(PyValueError::new_err(format!(
                "env {i} out of range (N = {})",
                c.num_envs()
            )));
        }
        let src = ep
            .live_slot()
            .ok_or_else(|| PyRuntimeError::new_err("the episode is over: nothing to load"))?;
        c.env_mut(i).copy_episode_from(src);
        Ok(())
    }

    /// Copies the episodes of the live envs `envs` (int64 [K]) into a new wave of pool slots,
    /// determinized with `det_seeds` (uint64 [K]; `None` keeps the true hidden state: tests
    /// only). Returns `(start, len, failed)`: the wave's slot ids are `start..start + len`, and
    /// `failed` lists the batch indices of roots that could not be determinized (the real game
    /// under Runic Dome; their slots are broken).
    #[pyo3(signature = (envs, det_seeds=None))]
    fn pool_roots(
        &mut self,
        py: Python<'_>,
        envs: PyReadonlyArray1<'_, i64>,
        det_seeds: Option<PyReadonlyArray1<'_, u64>>,
    ) -> PyResult<(u32, usize, Vec<usize>)> {
        let envs: Vec<usize> = envs
            .as_slice()
            .map_err(|_| PyValueError::new_err("envs must be a contiguous int64 array"))?
            .iter()
            .map(|&e| usize::try_from(e).map_err(|_| PyValueError::new_err("envs must be >= 0")))
            .collect::<PyResult<_>>()?;
        let seeds = match &det_seeds {
            Some(s) => Some(s.as_slice().map_err(|_| {
                PyValueError::new_err("det_seeds must be a contiguous uint64 array")
            })?),
            None => None,
        };
        let core = &mut self.core;
        let (r, failed) = py
            .detach(|| with_core!(core, c => c.pool_roots(&envs, seeds)))
            .map_err(core_err)?;
        Ok((r.start, r.len(), failed))
    }

    /// `pool_roots` with pool slots as the sources (`VecEnvCore::pool_fork`): a new wave whose
    /// slot `k` is a copy of pool slot `parents[k]` (uint32 [K]; live slots of any waves, a slot
    /// may repeat), determinized with `det_seeds[k]` (uint64 [K]; `None`: plain clones). Nothing
    /// is stepped and no row is written. Returns `(start, len, failed)` as `pool_roots` does:
    /// `failed` lists the batch indices of the children that could not be determinized (the
    /// real game under Runic Dome in combat; their slots are broken). GIL released.
    #[pyo3(signature = (parents, det_seeds=None))]
    fn pool_fork(
        &mut self,
        py: Python<'_>,
        parents: PyReadonlyArray1<'_, u32>,
        det_seeds: Option<PyReadonlyArray1<'_, u64>>,
    ) -> PyResult<(u32, usize, Vec<usize>)> {
        let p = parents
            .as_slice()
            .map_err(|_| PyValueError::new_err("parents must be a contiguous uint32 array"))?;
        let seeds = match &det_seeds {
            Some(s) => Some(s.as_slice().map_err(|_| {
                PyValueError::new_err("det_seeds must be a contiguous uint64 array")
            })?),
            None => None,
        };
        let core = &mut self.core;
        let (r, failed) = py
            .detach(|| with_core!(core, c => c.pool_fork(p, seeds)))
            .map_err(core_err)?;
        Ok((r.start, r.len(), failed))
    }

    /// A new wave of children: child `k` is pool slot `parents[k]` (uint32 [K]) stepped with
    /// `actions[k]` (int32 [K]) through the env's own step without the autoreset; its row goes
    /// to `out`, a dict of every obs and ring table shaped `[K, ...]` (a ring slot's layout),
    /// bound for this call. Returns `(start, len)` (GIL released).
    fn pool_expand(
        &mut self,
        py: Python<'_>,
        parents: PyReadonlyArray1<'_, u32>,
        actions: PyReadonlyArray1<'_, i32>,
        out: &Bound<'_, PyDict>,
    ) -> PyResult<(u32, usize)> {
        let p = parents
            .as_slice()
            .map_err(|_| PyValueError::new_err("parents must be a contiguous uint32 array"))?;
        let a = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous int32 array"))?;
        let blk = self.bind_block(py, out, p.len(), &[span(p, "parents"), span(a, "actions")])?;
        let core = &mut self.core;
        let r = py
            .detach(|| {
                // SAFETY: as in `step`: the arrays are alive (held by `blk`), validated at bind
                // time, disjoint from every other bound buffer and from the inputs, and
                // untouched by Python during the call.
                let mut view = unsafe { blk.view() };
                let (rows, _) = view.slot(0, None);
                with_core!(core, c => c.pool_expand(p, a, rows))
            })
            .map_err(core_err)?;
        Ok((r.start, r.len()))
    }

    /// Steps the pool slots `slots` (uint32 [K], distinct, of any waves) in place with
    /// `actions` (int32 [K]); row `k` of `out` is slot `slots[k]`'s (GIL released).
    fn pool_step(
        &mut self,
        py: Python<'_>,
        slots: PyReadonlyArray1<'_, u32>,
        actions: PyReadonlyArray1<'_, i32>,
        out: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let s = slots
            .as_slice()
            .map_err(|_| PyValueError::new_err("slots must be a contiguous uint32 array"))?;
        let a = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous int32 array"))?;
        let blk = self.bind_block(py, out, s.len(), &[span(s, "slots"), span(a, "actions")])?;
        let core = &mut self.core;
        py.detach(|| {
            // SAFETY: as in `pool_expand`.
            let mut view = unsafe { blk.view() };
            let (rows, _) = view.slot(0, None);
            with_core!(core, c => c.pool_step(s, a, rows))
        })
        .map_err(core_err)
    }

    /// `pool_step` for lines that play by rule where they have no choice
    /// (`VecEnvCore::pool_step_chain`): each slot is stepped with its action and then, while its
    /// episode goes on, its decision has exactly one legal action, is of no kind in `stop_kinds`
    /// (bit `d`: decision kind `d`) and fewer than `budget[k]` (uint32 [K]) further steps were
    /// taken, with that one action. Returns the further steps taken (uint32 [K]); row `k` of
    /// `out` is the last step's (GIL released).
    fn pool_step_chain<'py>(
        &mut self,
        py: Python<'py>,
        slots: PyReadonlyArray1<'_, u32>,
        actions: PyReadonlyArray1<'_, i32>,
        out: &Bound<'_, PyDict>,
        stop_kinds: u32,
        budget: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let s = slots
            .as_slice()
            .map_err(|_| PyValueError::new_err("slots must be a contiguous uint32 array"))?;
        let a = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous int32 array"))?;
        let b = budget
            .as_slice()
            .map_err(|_| PyValueError::new_err("budget must be a contiguous uint32 array"))?;
        let blk = self.bind_block(
            py,
            out,
            s.len(),
            &[span(s, "slots"), span(a, "actions"), span(b, "budget")],
        )?;
        let mut extra = vec![0u32; s.len()];
        let core = &mut self.core;
        py.detach(|| {
            // SAFETY: as in `pool_expand`.
            let mut view = unsafe { blk.view() };
            let (rows, _) = view.slot(0, None);
            with_core!(core, c => c.pool_step_chain(s, a, rows, stop_kinds, b, &mut extra))
        })
        .map_err(core_err)?;
        Ok(PyArray1::from_vec(py, extra))
    }

    /// The search's free-kill probe (track FK-3b) at the decisions of the pool slots `slots`
    /// (uint32 [K], distinct, of any waves), `actions` (int32 [K]) the lines' policy choices,
    /// `audit` the full detector whatever the prefilter says: returns int32 [K * 4] (per slot the
    /// packed PLAY words and the probe's flags; GIL released).
    #[pyo3(signature = (slots, actions, audit=false))]
    fn pool_free_kill<'py>(
        &mut self,
        py: Python<'py>,
        slots: PyReadonlyArray1<'_, u32>,
        actions: PyReadonlyArray1<'_, i32>,
        audit: bool,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let s = slots
            .as_slice()
            .map_err(|_| PyValueError::new_err("slots must be a contiguous uint32 array"))?;
        let a = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be a contiguous int32 array"))?;
        let mut out = vec![0i32; s.len() * 4];
        let core = &mut self.core;
        py.detach(|| with_core!(core, c => c.pool_free_kill(s, a, audit, &mut out)))
            .map_err(core_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// The preview's counters of the pool slots `slots` (uint32 [K], live slots of any waves;
    /// `sts_env::preview::tally`, `PREVIEW["tally"]` names the columns): int32 `[K * TALLY_COLS]`,
    /// cumulative over each slot's episode, so a child's row minus its root's is the step's
    /// counts (GIL released). Nothing in the slots moves.
    fn pool_tally<'py>(
        &self,
        py: Python<'py>,
        slots: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let s = slots
            .as_slice()
            .map_err(|_| PyValueError::new_err("slots must be a contiguous uint32 array"))?;
        let mut out = vec![0i32; s.len() * sts_env::preview::TALLY_COLS];
        let core = &self.core;
        py.detach(|| with_core!(core, c => c.pool_tally(s, &mut out)))
            .map_err(core_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// The world-dependence signatures of the pool slots `slots` (uint32 [K], live slots of any
    /// waves; `VecEnvCore::pool_world_sig`, `sts_engine::world`): uint64 `[K * W]`, `W` 2 or with
    /// `detail` the count of `world_sig_fields()` (GIL released). Nothing in the slots moves.
    /// Hidden state goes into the words: for a search's bookkeeping, never an observation.
    #[pyo3(signature = (slots, detail=false))]
    fn pool_world_sig<'py>(
        &self,
        py: Python<'py>,
        slots: PyReadonlyArray1<'_, u32>,
        detail: bool,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let s = slots
            .as_slice()
            .map_err(|_| PyValueError::new_err("slots must be a contiguous uint32 array"))?;
        let w = if detail {
            with_core!(&self.core, c => c.world_detail_cols())
        } else {
            2
        };
        let mut out = vec![0u64; s.len() * w];
        let core = &self.core;
        py.detach(|| with_core!(core, c => c.pool_world_sig(s, detail, &mut out)))
            .map_err(core_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Whether each of the pool slots `slots` (uint32 [K], live slots of any waves) is stopped
    /// (`VecEnvCore::pool_stopped`: broken, or its game stopped by the engine): uint8 `[K]`, 1
    /// where it is. A determinization can stop one world's game alone; a search that plays one
    /// world's line for all of a root's worlds reads this of every root slot. Nothing moves.
    fn pool_stopped<'py>(
        &self,
        py: Python<'py>,
        slots: PyReadonlyArray1<'_, u32>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let s = slots
            .as_slice()
            .map_err(|_| PyValueError::new_err("slots must be a contiguous uint32 array"))?;
        let mut out = vec![0u8; s.len()];
        with_core!(&self.core, c => c.pool_stopped(s, &mut out)).map_err(core_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// The names of `pool_world_sig`'s detail columns (empty for a game with no signature).
    fn world_sig_fields(&self) -> Vec<&'static str> {
        with_core!(&self.core, c => c.world_detail_names())
    }

    /// A `PreviewDiff` over this env's content (the static card table's types): the Rust diff of
    /// the preview's children into the `preview` array (`sts_env::preview`).
    fn preview_differ(&self) -> PyPreviewDiff {
        let tables = with_core!(&self.core, c => c.static_tables());
        PyPreviewDiff {
            differ: sts_env::preview::Differ::from_static(&tables),
        }
    }

    /// Releases the pool slots `ids` (uint32 [K], distinct live slots of any waves) while every
    /// other id stays valid: their allocations go back to the pool for later waves and their ids
    /// are refused from then on. On an error (an id that does not exist, was released, or is
    /// named twice) nothing is released.
    fn pool_release(&mut self, ids: PyReadonlyArray1<'_, u32>) -> PyResult<()> {
        let s = ids
            .as_slice()
            .map_err(|_| PyValueError::new_err("ids must be a contiguous uint32 array"))?;
        with_core!(&mut self.core, c => c.pool_release(s)).map_err(core_err)
    }

    /// Releases every pool slot (allocations kept); every slot id is invalid afterwards.
    fn pool_clear(&mut self) {
        with_core!(&mut self.core, c => c.pool_clear());
    }

    /// Releases every pool slot and frees all but `keep` of them (GIL released: a pool of
    /// 100k slots holds tens of GB, and freeing it takes a second): their memory is returned to
    /// the allocator for reuse in this process (not to the OS), so an env kept for reuse stops
    /// holding it, or one about to be dropped drops cheaply.
    #[pyo3(signature = (keep=0))]
    fn pool_shrink(&mut self, py: Python<'_>, keep: usize) {
        let core = &mut self.core;
        py.detach(|| with_core!(core, c => c.pool_shrink(keep)));
    }

    /// Slot ids handed out since the last `pool_clear` (the next id), released ones included.
    #[getter]
    fn pool_len(&self) -> usize {
        with_core!(&self.core, c => c.pool_len())
    }

    /// Live search pool slots: made since the last `pool_clear` and not released.
    #[getter]
    fn pool_live(&self) -> usize {
        with_core!(&self.core, c => c.pool_live())
    }

    /// Search pool slots that exist, live or spare (their allocations kept): it settles at the
    /// largest live total, the pool's memory.
    #[getter]
    fn pool_capacity(&self) -> usize {
        with_core!(&self.core, c => c.pool_capacity())
    }
}

impl PyVecEnv {
    /// Binds a pool output block for one call: every obs and ring table shaped `[k, ...]`,
    /// disjoint from the ring, the final pool, each other and the call's input arrays
    /// (`inputs`: the slices the call reads, by name; a view of a bound table would alias it).
    fn bind_block(
        &self,
        py: Python<'_>,
        d: &Bound<'_, PyDict>,
        k: usize,
        inputs: &[(usize, usize, &str)],
    ) -> PyResult<RingBufs> {
        if k == 0 {
            return Err(PyValueError::new_err("an empty batch"));
        }
        let mut bufs = Vec::new();
        for spec in OBS_TABLES.iter().chain(RING_ONLY.iter()) {
            bufs.push(bind_one(py, d, spec.name, &[k], spec)?);
        }
        let blk = RingBufs { t: 1, n: k, bufs };
        let mut ranges = all_ranges(self.ring.as_ref(), self.fin.as_ref());
        let names = OBS_TABLES.iter().chain(RING_ONLY.iter()).map(|t| t.name);
        for (b, name) in blk.bufs.iter().zip(names) {
            ranges.push((b.addr, b.bytes, format!("out.{name}")));
        }
        check_disjoint(ranges.clone())?;
        for &(i0, len, name) in inputs {
            let i1 = i0 + len;
            for (addr, bytes, what) in &ranges {
                if i0 < addr + bytes && *addr < i1 {
                    return Err(PyValueError::new_err(format!(
                        "{name} overlap bound buffer {what:?}"
                    )));
                }
            }
        }
        Ok(blk)
    }
}

/// `splitmix64(master ^ splitmix64(env) ^ k)` with bit 63 cleared.
#[pyfunction]
fn train_seed(master: u64, env: u64, k: u64) -> u64 {
    seed::train_seed(master, env, k)
}

/// The `j`-th evaluation seed for `master` (bit 63 set).
#[pyfunction]
fn eval_seed(master: u64, j: u64) -> u64 {
    seed::eval_seed(master, j)
}

/// `n` evaluation seeds starting at index `start`, as uint64.
#[pyfunction]
#[pyo3(signature = (master, n, start=0))]
fn eval_seeds<'py>(
    py: Python<'py>,
    master: u64,
    n: usize,
    start: u64,
) -> Bound<'py, PyArray1<u64>> {
    let v: Vec<u64> = (0..n as u64)
        .map(|j| seed::eval_seed(master, start + j))
        .collect();
    PyArray1::from_vec(py, v)
}

#[pyfunction]
fn splitmix64(x: u64) -> u64 {
    seed::splitmix64(x)
}

/// The export line v1 (docs/contracts/export_line.md, `origin: "env"`) of the episode that
/// `seed` plays when the agent takes `actions` (one flat action per agent decision) under
/// `config` (the `VecEnv` config; the real game only). Its `inputs` are every engine input,
/// auto-applied ENDs included, so `sts-diff --inputs-file` replays it against the jar. An episode
/// that entered the Act-2 exam (`sts.exam`, schema 1.12) is two lines joined by a newline: the
/// act's, ending `ACT_END`, then the exam's scenario line.
#[pyfunction]
#[pyo3(signature = (config, seed, actions))]
fn export_episode(
    config: Option<&Bound<'_, PyDict>>,
    seed: u64,
    actions: Vec<i32>,
) -> PyResult<String> {
    let (env, game) = parse_config(config)?;
    let GameConfig::Sts(sts) = game else {
        return Err(PyValueError::new_err(
            "export_episode needs the real game (game='sts')",
        ));
    };
    sts_env::sts::export::export_episode(&env, &sts, seed, &actions).map_err(PyValueError::new_err)
}

/// Replays recorded games in parallel and writes their decisions' observation tables into
/// caller-owned rows (`sts_env::sts::replay`; the Python wrapper `sts_env.replay_games` documents
/// the arguments, the row order, the worlds and the statuses). `out` maps observation table names
/// to arrays `[R, ...]` (the env's dtypes, C order), `R` the wanted decisions in all; `scalars`
/// and `mask` are required. `want` is uint8 (nonzero = wanted; a numpy bool holding another byte
/// would not be a valid Rust `bool`). The worlds' inputs (`sts_env::sts::replay::Worlds`):
/// `prefix` int32 with `prefix_offsets` int64 `[G + 1]` (both or neither), `edits` a list of `G`
/// JSON strings or `None`s, `det_seeds` a list of `G` ints or `None`s. Validated once; the replay
/// runs with the GIL released.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    config, seeds, actions, offsets, want, out, num_threads=None, prefix=None, prefix_offsets=None,
    edits=None, det_seeds=None,
))]
fn replay_games<'py>(
    py: Python<'py>,
    config: Option<&Bound<'py, PyDict>>,
    seeds: PyReadonlyArray1<'py, u64>,
    actions: PyReadonlyArray1<'py, i32>,
    offsets: PyReadonlyArray1<'py, i64>,
    want: Option<PyReadonlyArray1<'py, u8>>,
    out: &Bound<'py, PyDict>,
    num_threads: Option<usize>,
    prefix: Option<PyReadonlyArray1<'py, i32>>,
    prefix_offsets: Option<PyReadonlyArray1<'py, i64>>,
    edits: Option<Vec<Option<String>>>,
    det_seeds: Option<Vec<Option<u64>>>,
) -> PyResult<Bound<'py, PyDict>> {
    use sts_env::sts::replay;
    let (env, game) = parse_config(config)?;
    let GameConfig::Sts(sts) = game else {
        return Err(PyValueError::new_err(
            "replay_games needs the real game (game='sts')",
        ));
    };
    let contiguous = |name: &str| PyValueError::new_err(format!("{name} must be contiguous"));
    let s = seeds.as_slice().map_err(|_| contiguous("seeds"))?;
    let a = actions.as_slice().map_err(|_| contiguous("actions"))?;
    let o = offsets.as_slice().map_err(|_| contiguous("offsets"))?;
    let w = match &want {
        Some(w) => Some(w.as_slice().map_err(|_| contiguous("want"))?),
        None => None,
    };
    let pre = match (&prefix, &prefix_offsets) {
        (Some(p), Some(po)) => Some((
            p.as_slice().map_err(|_| contiguous("prefix"))?,
            po.as_slice().map_err(|_| contiguous("prefix_offsets"))?,
        )),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "prefix and prefix_offsets go together (both or neither)",
            ));
        }
    };
    for (name, n) in [
        ("edits", edits.as_ref().map(Vec::len)),
        ("det_seeds", det_seeds.as_ref().map(Vec::len)),
    ] {
        if let Some(n) = n
            && n != s.len()
        {
            return Err(PyValueError::new_err(format!(
                "{name} has {n} entries for {} games (one per game expected)",
                s.len()
            )));
        }
    }
    let edit_strs: Option<Vec<Option<&str>>> = edits
        .as_ref()
        .map(|e| e.iter().map(|x| x.as_deref()).collect());
    if o.len() != s.len() + 1 {
        return Err(PyValueError::new_err(format!(
            "offsets has {} entries for {} games (G + 1 expected)",
            o.len(),
            s.len()
        )));
    }
    let rows = replay::first_rows(o, a.len(), w).map_err(PyValueError::new_err)?;
    let total = *rows.last().unwrap() as usize;
    for key in out.keys() {
        let name: String = key.extract()?;
        if !OBS_TABLES.iter().any(|t| t.name == name) {
            return Err(PyValueError::new_err(format!(
                "out[{name:?}] is not an observation table"
            )));
        }
    }
    for name in ["scalars", "mask"] {
        if !out.contains(name)? {
            return Err(PyKeyError::new_err(format!("out needs {name:?}")));
        }
    }
    // No row wanted: nothing is written, and the arrays are not read.
    let mut bufs: Vec<Option<Buf>> = Vec::with_capacity(OBS_TABLES.len());
    for spec in OBS_TABLES.iter() {
        bufs.push(if total > 0 && out.contains(spec.name)? {
            Some(bind_one(py, out, spec.name, &[total], spec)?)
        } else {
            None
        });
    }
    let ranges: Vec<(usize, usize, String)> = OBS_TABLES
        .iter()
        .zip(&bufs)
        .filter_map(|(t, b)| {
            b.as_ref()
                .map(|b| (b.addr, b.bytes, format!("out.{}", t.name)))
        })
        .collect();
    check_disjoint(ranges.clone())?;
    let inputs = [span(s, "seeds"), span(a, "actions"), span(o, "offsets")];
    let world_inputs = pre
        .map(|(p, po)| [span(p, "prefix"), span(po, "prefix_offsets")])
        .into_iter()
        .flatten();
    for (i0, len, name) in inputs
        .into_iter()
        .chain(w.map(|w| span(w, "want")))
        .chain(world_inputs)
    {
        for (addr, bytes, what) in &ranges {
            if len > 0 && i0 < addr + bytes && *addr < i0 + len {
                return Err(PyValueError::new_err(format!(
                    "{name} overlaps the output {what:?}"
                )));
            }
        }
    }
    let games = py
        .detach(|| {
            // SAFETY: the bound arrays are alive (held by `bufs`), validated as `[total, ...]`,
            // disjoint from each other and from the inputs, and by contract untouched by Python
            // during the call.
            let block = unsafe { obs_block_held(|i| bufs[i].as_ref()) };
            let worlds = replay::Worlds {
                prefix: pre,
                edits: edit_strs.as_deref(),
                det_seeds: det_seeds.as_deref(),
            };
            replay::replay_games(&env, &sts, s, a, o, w, &worlds, block, num_threads)
        })
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    let status: Vec<i8> = games.iter().map(|g| g.status as i8).collect();
    let t: Vec<i32> = games.iter().map(|g| g.t).collect();
    let first_row: Vec<i64> = games.iter().map(|g| g.first_row).collect();
    let outcome: Vec<i8> = games.iter().map(|g| g.outcome as i8).collect();
    let terminated: Vec<bool> = games.iter().map(|g| g.terminated).collect();
    let truncated: Vec<bool> = games.iter().map(|g| g.truncated).collect();
    d.set_item("status", PyArray1::from_vec(py, status))?;
    d.set_item("t", PyArray1::from_vec(py, t))?;
    d.set_item("first_row", PyArray1::from_vec(py, first_row))?;
    d.set_item("outcome", PyArray1::from_vec(py, outcome))?;
    d.set_item("terminated", PyArray1::from_vec(py, terminated))?;
    d.set_item("truncated", PyArray1::from_vec(py, truncated))?;
    Ok(d)
}

/// Replays recorded games in parallel to a stop each and returns their live episodes
/// (`sts_env::sts::replay::replay_episodes`; the Python wrapper `sts_env.replay_episodes`
/// documents the arguments): `(episodes, result)`, `episodes` a list of `G` `EnvEpisode`s (`None`
/// where the game is not live at its stop), `result` the per-game `status`, `t`, `outcome`,
/// `terminated`, `truncated` as `replay_games` gives them. The replay runs with the GIL released;
/// the `EnvEpisode` objects are made on the calling thread (they are unsendable: use them there).
#[pyfunction]
#[pyo3(signature = (config, seeds, actions, offsets, stops=None, num_threads=None))]
fn replay_episodes<'py>(
    py: Python<'py>,
    config: Option<&Bound<'py, PyDict>>,
    seeds: PyReadonlyArray1<'py, u64>,
    actions: PyReadonlyArray1<'py, i32>,
    offsets: PyReadonlyArray1<'py, i64>,
    stops: Option<PyReadonlyArray1<'py, i64>>,
    num_threads: Option<usize>,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyDict>)> {
    use sts_env::sts::replay;
    let (env, game) = parse_config(config)?;
    let GameConfig::Sts(sts) = game else {
        return Err(PyValueError::new_err(
            "replay_episodes needs the real game (game='sts')",
        ));
    };
    let contiguous = |name: &str| PyValueError::new_err(format!("{name} must be contiguous"));
    let s = seeds.as_slice().map_err(|_| contiguous("seeds"))?;
    let a = actions.as_slice().map_err(|_| contiguous("actions"))?;
    let o = offsets.as_slice().map_err(|_| contiguous("offsets"))?;
    let st = match &stops {
        Some(x) => Some(x.as_slice().map_err(|_| contiguous("stops"))?),
        None => None,
    };
    let games = py
        .detach(|| replay::replay_episodes(&env, &sts, s, a, o, st, num_threads))
        .map_err(PyValueError::new_err)?;
    // As `EnvEpisode::new` plays (and the replay played).
    let cfg = env.episode();
    let d = PyDict::new(py);
    let status: Vec<i8> = games.iter().map(|g| g.game.status as i8).collect();
    let t: Vec<i32> = games.iter().map(|g| g.game.t).collect();
    let outcome: Vec<i8> = games.iter().map(|g| g.game.outcome as i8).collect();
    let terminated: Vec<bool> = games.iter().map(|g| g.game.terminated).collect();
    let truncated: Vec<bool> = games.iter().map(|g| g.game.truncated).collect();
    d.set_item("status", PyArray1::from_vec(py, status))?;
    d.set_item("t", PyArray1::from_vec(py, t))?;
    d.set_item("outcome", PyArray1::from_vec(py, outcome))?;
    d.set_item("terminated", PyArray1::from_vec(py, terminated))?;
    d.set_item("truncated", PyArray1::from_vec(py, truncated))?;
    let eps = PyList::empty(py);
    for g in games {
        match g.episode {
            Some((slot, ring)) => eps.append(Py::new(
                py,
                env_episode::PyEnvEpisode::from_replay(slot, ring, sts.clone(), cfg.clone()),
            )?)?,
            None => eps.append(py.None())?,
        }
    }
    Ok((eps, d))
}

/// The real game's vocabularies: `{vocab: [name, ...]}` with `name[i]` the content whose id
/// column holds `i + 1` (Java string ids; moves are `"<monster id>:<constant>"`).
#[pyfunction]
fn vocab_names<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (vocab, names) in sts_env::sts::meta::vocab_names() {
        d.set_item(vocab, names)?;
    }
    Ok(d)
}

/// A leaf chunk's pass sizes and identical-row groups from its rows' derived tables in one call
/// (`sts_env::sizes`, schema 1.23; the trainer's ``--search-sizes env``): ``counts [B, 32] int16``,
/// ``hashes [B, 24, 2] int32``, ``scalars [B, 80] int32`` (the chunk's rows, C-contiguous),
/// ``verify`` one ``[B, bytes] uint8`` view per table of ``tables`` (the rows' bytes, the groups'
/// check; empty with ``groups`` False), ``tables`` the agent's tables as ``hashes`` rows,
/// ``token_cols`` the counts columns that are tokens, ``fixed`` the fixed tokens, ``kinds`` the
/// block's decision codes (empty: off), ``max_enc``/``per_enc`` its Y tokens' factors, ``routed``
/// the combat rows wanted, ``groups`` the groups wanted, ``check`` the groups' byte check (0
/// none, 1 serial, 2 over rayon's global pool). Returns a dict: ``lengths [B]``, ``sums
/// [4, 32]``, ``maxes [4, 32]``, ``rows [4]``, ``tokens [4]`` (int64; the row sets: all,
/// distinct, combat, distinct combat), ``rep``, ``order``, ``inv`` (int64 ``[B]``), ``is_rep``
/// (bool ``[B]``; the four empty without ``groups``), ``on`` (bool ``[B]``, empty without
/// ``routed``), ``distinct`` (int), ``ok`` (bool).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (counts, hashes, scalars, verify, tables, token_cols, fixed, kinds, max_enc, per_enc, routed, groups, check=2))]
fn row_sizes<'py>(
    py: Python<'py>,
    counts: numpy::PyReadonlyArray2<'py, i16>,
    hashes: numpy::PyReadonlyArray3<'py, i32>,
    scalars: numpy::PyReadonlyArray2<'py, i32>,
    verify: Vec<numpy::PyReadonlyArray2<'py, u8>>,
    tables: Vec<usize>,
    token_cols: Vec<usize>,
    fixed: i64,
    kinds: Vec<i32>,
    max_enc: i64,
    per_enc: i64,
    routed: bool,
    groups: bool,
    check: u8,
) -> PyResult<Bound<'py, PyDict>> {
    use sts_env::schema::{COUNTS, HASH_COLS, HASH_ROWS, HASHED_TABLES, SCALARS};
    let b = counts.shape()[0];
    let bad = |what: &str| PyValueError::new_err(format!("row_sizes: {what}"));
    if counts.shape() != [b, COUNTS] {
        return Err(bad("counts is not [B, 32]"));
    }
    if hashes.shape() != [b, HASH_ROWS, HASH_COLS] {
        return Err(bad("hashes is not [B, 24, 2]"));
    }
    if scalars.shape() != [b, SCALARS] {
        return Err(bad("scalars is not [B, 80]"));
    }
    if tables.iter().any(|&t| t >= HASHED_TABLES) {
        return Err(bad("a table index past the hashed tables"));
    }
    if token_cols.iter().any(|&c| c >= COUNTS) {
        return Err(bad("a token column past the counts table"));
    }
    if groups && check != sts_env::sizes::VERIFY_NONE && verify.len() != tables.len() {
        return Err(bad("one verify slice per table"));
    }
    if check > sts_env::sizes::VERIFY_PARALLEL {
        return Err(bad("check is 0, 1 or 2"));
    }
    let contiguous = |e: numpy::AsSliceError| bad(&format!("a chunk is not C-contiguous: {e}"));
    let c = counts.as_slice().map_err(contiguous)?;
    let h = hashes.as_slice().map_err(contiguous)?;
    let s = scalars.as_slice().map_err(contiguous)?;
    let mut v: Vec<&[u8]> = Vec::with_capacity(verify.len());
    for (a, &t) in verify.iter().zip(&tables) {
        if a.shape()[0] != b {
            return Err(bad("a verify slice's rows are not B"));
        }
        if a.shape()[1] != OBS_TABLES[t].bytes() {
            return Err(bad(&format!(
                "verify slice of {} is {} bytes a row, not {}",
                OBS_TABLES[t].name,
                a.shape()[1],
                OBS_TABLES[t].bytes()
            )));
        }
        v.push(a.as_slice().map_err(contiguous)?);
    }
    let p = sts_env::sizes::Params {
        tables: &tables,
        token_cols: &token_cols,
        fixed,
        kinds: &kinds,
        max_enc,
        per_enc,
        routed,
        groups,
        verify: check,
    };
    let out = py.detach(|| sts_env::sizes::sizes(c, h, s, &v, &p));
    let d = PyDict::new(py);
    d.set_item("lengths", PyArray1::from_vec(py, out.lengths))?;
    d.set_item(
        "sums",
        PyArray1::from_vec(py, out.sums).reshape([sts_env::sizes::SETS, COUNTS])?,
    )?;
    d.set_item(
        "maxes",
        PyArray1::from_vec(py, out.maxes).reshape([sts_env::sizes::SETS, COUNTS])?,
    )?;
    d.set_item("rows", PyArray1::from_slice(py, &out.rows))?;
    d.set_item("tokens", PyArray1::from_slice(py, &out.tokens))?;
    d.set_item("rep", PyArray1::from_vec(py, out.rep))?;
    d.set_item("order", PyArray1::from_vec(py, out.order))?;
    d.set_item("inv", PyArray1::from_vec(py, out.inv))?;
    d.set_item(
        "is_rep",
        PyArray1::from_vec(py, out.is_rep.into_iter().map(|x| x != 0).collect()),
    )?;
    d.set_item(
        "on",
        PyArray1::from_vec(py, out.on.into_iter().map(|x| x != 0).collect()),
    )?;
    d.set_item("distinct", out.distinct)?;
    d.set_item("ok", out.ok)?;
    Ok(d)
}

/// The derived tables of one observation row (`sts_env::derive::write`, schema 1.23; tests): ``obs``
/// maps every observation table's name to its array for one row (any shape with the table's
/// elements; ``counts`` and ``hashes`` ignored if given); returns ``{"counts": int16 [32],
/// "hashes": int32 [24, 2]}``.
#[pyfunction]
fn derive_row<'py>(py: Python<'py>, obs: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    use sts_env::buffers::ObsStore;
    let mut store = ObsStore::new(1);
    fn fill<'py, T: Element + Copy>(
        obs: &Bound<'py, PyDict>,
        name: &str,
        dst: &mut [T],
    ) -> PyResult<()> {
        let item = obs
            .get_item(name)?
            .ok_or_else(|| PyKeyError::new_err(format!("derive_row: no table {name:?}")))?;
        let a: numpy::PyReadonlyArrayDyn<'py, T> = item.extract()?;
        let v: Vec<T> = a.as_array().iter().copied().collect();
        if v.len() != dst.len() {
            return Err(PyValueError::new_err(format!(
                "derive_row: {name} has {} elements, not {}",
                v.len(),
                dst.len()
            )));
        }
        dst.copy_from_slice(&v);
        Ok(())
    }
    fill(obs, "scalars", &mut store.scalars)?;
    fill(obs, "cards", &mut store.cards)?;
    fill(obs, "cards_b", &mut store.cards_b)?;
    fill(obs, "hand_dmg", &mut store.hand_dmg)?;
    fill(obs, "monsters", &mut store.monsters)?;
    fill(obs, "powers", &mut store.powers)?;
    fill(obs, "potions", &mut store.potions)?;
    fill(obs, "options", &mut store.options)?;
    fill(obs, "relics", &mut store.relics)?;
    fill(obs, "map", &mut store.map)?;
    fill(obs, "mask", &mut store.mask)?;
    fill(obs, "paths", &mut store.paths)?;
    fill(obs, "bags", &mut store.bags)?;
    fill(obs, "cards_draw", &mut store.cards_draw)?;
    fill(obs, "next_hand", &mut store.next_hand)?;
    fill(obs, "act_deck", &mut store.act_deck)?;
    fill(obs, "orbs", &mut store.orbs)?;
    sts_env::derive::write(&mut store.block().row(0));
    let d = PyDict::new(py);
    d.set_item("counts", PyArray1::from_vec(py, store.counts))?;
    d.set_item(
        "hashes",
        PyArray1::from_vec(py, store.hashes)
            .reshape([sts_env::schema::HASH_ROWS, sts_env::schema::HASH_COLS])?,
    )?;
    Ok(d)
}

/// The preview's diff (`sts_env::preview`; the S tokens' contract,
/// docs/research/2026-10-31-s-build-brief.md §A), made by `VecEnvCore.preview_differ()`. Its
/// scratch is reused across calls: one per thread of use.
#[pyclass(module = "sts_env._native", name = "PreviewDiff")]
struct PyPreviewDiff {
    differ: sts_env::preview::Differ,
}

/// A contiguous array of the dict `d` under `name`, as a flat slice.
fn flat<'py, T: Element + Copy>(
    d: &Bound<'py, PyDict>,
    name: &str,
    what: &str,
) -> PyResult<numpy::PyReadonlyArrayDyn<'py, T>> {
    let item = d
        .get_item(name)?
        .ok_or_else(|| PyKeyError::new_err(format!("{what}: no table {name:?}")))?;
    let a: numpy::PyReadonlyArrayDyn<'py, T> = item.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "{what}: table {name:?} must be a {} array",
            std::any::type_name::<T>()
        ))
    })?;
    if a.as_slice().is_err() {
        return Err(PyValueError::new_err(format!(
            "{what}: table {name:?} must be C-contiguous"
        )));
    }
    Ok(a)
}

#[pymethods]
impl PyPreviewDiff {
    /// Fills `out` (int16 `[B, P_MAX, PCOLS]`, the `preview` array) from the children of a batch
    /// of roots: `roots` the roots' tables (`[B, ...]`: scalars, cards, cards_b, hand_dmg,
    /// monsters, powers, relics, potions, mask), `root_tally` their counters (int32 `[B,
    /// TALLY_COLS]`, `pool_tally`), `children` the children's tables (`[M, ...]`, the same names
    /// plus events, terminated, outcome: a pool block's), `child_tally` (int32 `[M,
    /// TALLY_COLS]`), `child_select` (int32 `[M, SELECT_META]`: the first selection screen each
    /// child's resolution met, purpose −1 for none, with its pile, n_min, n_max, skippable and
    /// the assumed pick's card id, −1 skip, −2 none), `child_root` and `child_action` (int32
    /// `[M]`): the children in runs of `k` rows per (root, action), roots in order. Refuses
    /// mismatched shapes and broken runs (ValueError). The padding rows get `action` −1.
    #[allow(clippy::too_many_arguments)]
    fn diff(
        &mut self,
        roots: &Bound<'_, PyDict>,
        root_tally: PyReadonlyArray1<'_, i32>,
        children: &Bound<'_, PyDict>,
        child_tally: PyReadonlyArray1<'_, i32>,
        child_select: PyReadonlyArray1<'_, i32>,
        child_root: PyReadonlyArray1<'_, i32>,
        child_action: PyReadonlyArray1<'_, i32>,
        k: usize,
        mut out: numpy::PyReadwriteArrayDyn<'_, i16>,
    ) -> PyResult<()> {
        use sts_env::preview::{ChildTables, Tables, diff_batch};
        let n_roots = roots
            .get_item("scalars")?
            .ok_or_else(|| PyKeyError::new_err("roots: no table 'scalars'"))?
            .extract::<numpy::PyReadonlyArrayDyn<'_, i32>>()?
            .shape()[0];
        let n_children = children
            .get_item("scalars")?
            .ok_or_else(|| PyKeyError::new_err("children: no table 'scalars'"))?
            .extract::<numpy::PyReadonlyArrayDyn<'_, i32>>()?
            .shape()[0];
        macro_rules! tables {
            ($d:expr, $n:expr, $what:literal) => {{
                let scalars = flat::<i32>($d, "scalars", $what)?;
                let cards = flat::<i16>($d, "cards", $what)?;
                let cards_b = flat::<u8>($d, "cards_b", $what)?;
                let hand_dmg = flat::<i16>($d, "hand_dmg", $what)?;
                let monsters = flat::<i16>($d, "monsters", $what)?;
                let powers = flat::<i16>($d, "powers", $what)?;
                let relics = flat::<i16>($d, "relics", $what)?;
                let potions = flat::<i16>($d, "potions", $what)?;
                let mask = flat::<u8>($d, "mask", $what)?;
                (
                    scalars, cards, cards_b, hand_dmg, monsters, powers, relics, potions, mask,
                )
            }};
        }
        let r = tables!(roots, n_roots, "roots");
        let c = tables!(children, n_children, "children");
        let events = flat::<i32>(children, "events", "children")?;
        let terminated = flat::<u8>(children, "terminated", "children")?;
        let outcome = flat::<u8>(children, "outcome", "children")?;
        let sl = |e: numpy::AsSliceError| PyValueError::new_err(format!("preview: {e}"));
        let root_tables = Tables {
            n: n_roots,
            scalars: r.0.as_slice().map_err(sl)?,
            cards: r.1.as_slice().map_err(sl)?,
            cards_b: r.2.as_slice().map_err(sl)?,
            hand_dmg: r.3.as_slice().map_err(sl)?,
            monsters: r.4.as_slice().map_err(sl)?,
            powers: r.5.as_slice().map_err(sl)?,
            relics: r.6.as_slice().map_err(sl)?,
            potions: r.7.as_slice().map_err(sl)?,
            mask: r.8.as_slice().map_err(sl)?,
        };
        let child_tables = ChildTables {
            rows: Tables {
                n: n_children,
                scalars: c.0.as_slice().map_err(sl)?,
                cards: c.1.as_slice().map_err(sl)?,
                cards_b: c.2.as_slice().map_err(sl)?,
                hand_dmg: c.3.as_slice().map_err(sl)?,
                monsters: c.4.as_slice().map_err(sl)?,
                powers: c.5.as_slice().map_err(sl)?,
                relics: c.6.as_slice().map_err(sl)?,
                potions: c.7.as_slice().map_err(sl)?,
                mask: c.8.as_slice().map_err(sl)?,
            },
            events: events.as_slice().map_err(sl)?,
            terminated: terminated.as_slice().map_err(sl)?,
            outcome: outcome.as_slice().map_err(sl)?,
            tally: child_tally.as_slice().map_err(sl)?,
            select: child_select.as_slice().map_err(sl)?,
            root: child_root.as_slice().map_err(sl)?,
            action: child_action.as_slice().map_err(sl)?,
        };
        let out_slice = out.as_slice_mut().map_err(sl)?;
        diff_batch(
            &mut self.differ,
            &root_tables,
            root_tally.as_slice().map_err(sl)?,
            &child_tables,
            k,
            out_slice,
        )
        .map_err(PyValueError::new_err)
    }

    /// The entries the last `diff` call's last action collected before the agreement rule (a
    /// diagnostic).
    #[getter]
    fn last_entries(&self) -> usize {
        self.differ.last_entries
    }
}

/// The preview's spec (`sts_env::preview::spec_value`) as a JSON string: the columns, the kinds,
/// the priorities, the subject types, the flags, the sub-enums, the tally columns and the
/// selection facts' layout (`sts_env.PREVIEW` parses it).
#[pyfunction]
fn preview_spec() -> String {
    sts_env::preview::spec_value().to_string()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVecEnv>()?;
    m.add_class::<PyPreviewDiff>()?;
    m.add_function(wrap_pyfunction!(preview_spec, m)?)?;
    m.add_class::<engine_episode::PyEngineEpisode>()?;
    m.add_class::<env_episode::PyEnvEpisode>()?;
    m.add(
        "IllegalActionError",
        m.py().get_type::<IllegalActionError>(),
    )?;
    m.add_function(wrap_pyfunction!(train_seed, m)?)?;
    m.add_function(wrap_pyfunction!(eval_seed, m)?)?;
    m.add_function(wrap_pyfunction!(eval_seeds, m)?)?;
    m.add_function(wrap_pyfunction!(splitmix64, m)?)?;
    m.add_function(wrap_pyfunction!(vocab_names, m)?)?;
    m.add_function(wrap_pyfunction!(export_episode, m)?)?;
    m.add_function(wrap_pyfunction!(replay_games, m)?)?;
    m.add_function(wrap_pyfunction!(replay_episodes, m)?)?;
    m.add_function(wrap_pyfunction!(row_sizes, m)?)?;
    m.add_function(wrap_pyfunction!(derive_row, m)?)?;
    m.add("CHUNK", sts_env::CHUNK)?;
    m.add("EVAL_BIT", seed::EVAL_BIT)?;
    m.add("RUN_DECISION_CAP", sts_env::sts::RUN_DECISION_CAP)?;
    m.add("RUN_TURN_CAP", sts_env::sts::RUN_TURN_CAP)?;
    m.add("MAX_SPEC_DECK", sts_env::sts::MAX_SPEC_DECK)?;
    m.add("MAX_SPEC_RELICS", sts_env::sts::MAX_SPEC_RELICS)?;
    Ok(())
}
