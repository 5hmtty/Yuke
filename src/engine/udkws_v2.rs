//! UDKWS v2 decision pipeline: streaming features -> activity gate and burst segmentation -> syllable-nucleus counting -> identity matching -> emission.

//! Template marker: `embed_proto_v2.json` ({cmd:{}}) only records which commands have a template;
//! the acoustic templates are built by nuclei_cache from command_recordings (80 ms row grid).

use crate::features::{MEL_BINS, TARGET_SAMPLE_RATE, resample_linear};
use anyhow::Context;
use ndarray::{Array, Array1, Array2, IxDyn};
use std::collections::HashMap;

mod align;
mod counter;
mod hold;
mod identity;
mod kernels;
mod live;
mod offline;
#[cfg(test)]
mod test_support;
mod types;

use align::St8Accum;
use counter::{LIVE_Q_WINDOW_FRAMES, LiveCounter, RollingQuantile, SosForward};
use hold::HoldState;
use identity::{
    Accepted, EmitCtx, NucJudged, emit_word_instance, flush_stage_run, pooled_cos, stage_append,
    window_embedding,
};
use kernels::{
    act_flags_10ms_adaptive, act_flags_10ms_rel, act_gate_step, active_range_secs, count_nuclei,
    energy_db_env, l2_normalize, median_of, percentile_sorted, round_half_even, sos_filt_filt,
};
#[cfg(test)]
use kernels::percentile_linear;
use live::{LiveNuclei, trim_act_head};
#[cfg(test)]
use live::push_diag_capped;
pub use types::{HoldEvent, Route, Trigger};

/// Curve-invalid sentinel (energy-gate position)
pub const INVALID: f64 = -9.0e9;

/// Decision parameters (calibrated for the int8 encoder).
#[derive(Clone, Debug)]
pub struct EngineParams {
    /// Legacy cache layout key (fixed at 2 so old cache invalidation keys stay compatible); rows are no longer split into slots.
    pub k: usize,
    pub min_conf: f64,
    /// Repeat guard (emission-level refractory period, seconds)
    pub refr_s: f64,
    pub act_db: f64,
    pub act_gate_floor: f64, // Gate lower clamp (default −70)
    pub act_gate_ceiling: f64,
    pub act_gate_margin: f64, // Gate = noise-floor estimate + margin (default 6.0)
    pub act_floor_alpha: f64, // Noise-floor EMA coefficient per update (default 0.05)
    pub act_gate_up_alpha: f64, // Grey-band upward-chase EMA per frame (default 0.001; 0 = disabled,
    pub act_gate_up_guard_db: f64, // Speech guard band: frames at or above gate + this never raise the gate (default 12 dB;
    pub act_gate_fixed: bool,
}

fn min_conf_default() -> f64 {
    std::env::var("VIQ_UDKWS_V2_MINCONF")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(0.6)
}

impl Default for EngineParams {
    fn default() -> Self {
        EngineParams {
            k: 2,
            min_conf: min_conf_default(),
            // Same source as NucleiParams.refr_pf: the env value is in 10 ms grid units (÷100 gives seconds)
            refr_s: std::env::var("VIQ_UDKWS_V2_NUCLEI_REFR")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|pf| pf as f64 / 100.0)
                .filter(|&s| (0.0..=2.0).contains(&s))
                .unwrap_or(0.57),
            act_db: std::env::var("VIQ_ACT_GATE_DB")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|&v| (-75.0..=-15.0).contains(&v))
                .unwrap_or(-50.0),
            act_gate_floor: -70.0,
            act_gate_ceiling: -30.0,
            act_gate_margin: 6.0,
            act_floor_alpha: 0.05,
            act_gate_up_alpha: 0.001,
            act_gate_up_guard_db: 12.0,
            act_gate_fixed: true,
        }
    }
}

/// Below-gate hysteresis margin: a frame counts as a noise-floor sample only below (gate − this), so speech and transition frames never pollute the floor estimate
const ACT_GATE_HYST_DB: f64 = 6.0;

use std::sync::OnceLock;

fn v2_window() -> &'static Vec<f32> {
    static W: OnceLock<Vec<f32>> = OnceLock::new();
    W.get_or_init(|| crate::features::hamming_window(400)) // 25 ms at 16 kHz; symmetric Hamming window
}

fn v2_fbank() -> &'static ndarray::Array2<f32> {
    static F: OnceLock<ndarray::Array2<f32>> = OnceLock::new();
    F.get_or_init(|| {
        // Triangular filterbank (linear mel, no slaney norm)
        crate::features::mel_filterbank(16000, 512, MEL_BINS)
    })
}

/// One frame (400 samples) -> 80-bin log-magnitude mel spectrum
fn v2_amp_frame(frame: &[f32]) -> Vec<f32> {
    static FFT: OnceLock<std::sync::Arc<dyn rustfft::Fft<f32>>> = OnceLock::new();
    let fft = FFT.get_or_init(|| rustfft::FftPlanner::<f32>::new().plan_fft_forward(512));
    let win = v2_window();
    let mut spec = vec![rustfft::num_complex::Complex::new(0.0f32, 0.0f32); 512];
    for k in 0..frame.len() {
        spec[k] = rustfft::num_complex::Complex::new(frame[k] * win[k], 0.0);
    }
    fft.process(&mut spec);
    let fbank = v2_fbank();
    let mut out = Vec::with_capacity(MEL_BINS);
    for m in 0..MEL_BINS {
        let mut mel = 0.0f32;
        for d in 0..fbank.ncols() {
            mel += spec[d].norm() * fbank[[m, d]];
        }
        out.push(mel.max(1e-10).ln());
    }
    if frame_mean_norm() {
        let mean = out.iter().sum::<f32>() / out.len() as f32;
        for v in out.iter_mut() {
            *v -= mean;
        }
    }
    out
}

/// Current identity-window right lookahead (env; template, cache and runtime share one source).
pub(crate) fn ident_fwd_sec_env() -> f64 {
    std::env::var("VIQ_IDENT_FWD_SEC")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&v| (0.0..=0.40).contains(&v))
        .unwrap_or(0.04)
}

/// Identity-window fingerprint: part of the template cache invalidation key (changing the window changes the per-character centroid cropping).
/// 0 for the default 0.04 (current caches stay valid); a stable non-zero value once response speed is adjusted in the UI.
pub(crate) fn ident_win_fingerprint() -> u32 {
    let fwd = ident_fwd_sec_env();
    if (fwd - 0.04).abs() < 1e-9 {
        0
    } else {
        1 + (fwd * 1000.0).round() as u32
    }
}

/// "Optimise recognition" switch (env `VIQ_V2_FRAME_MEAN_NORM`, bridged from settings.frame_mean_norm).
/// Called on every hot path, so it caches in a OnceLock and reads once per process (**changing it requires restarting Yuke**).
pub(crate) fn frame_mean_norm() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("VIQ_V2_FRAME_MEAN_NORM")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Whole signal -> log-magnitude mel frame sequence (offline enrolment and comparison; 400-sample frames, 160-sample hop)
pub fn log_mel_amp_fbank(samples: &[f32]) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    if samples.len() < 400 {
        return out;
    }
    let n = (samples.len() - 400) / 160 + 1;
    for i in 0..n {
        out.push(v2_amp_frame(&samples[i * 160..i * 160 + 400]));
    }
    out
}

// -- 256-dim encoder session (v2 only) --

/// "Noise-robust model" switch (env `VIQ_ENCODER_NOISE`, bridged from settings): selects the encoder whose name contains `noise`.
pub(crate) fn noise_encoder_on() -> bool {
    std::env::var("VIQ_ENCODER_NOISE")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Locate the v2 encoder in the model directory: `encoder-v2*.onnx`, int8 preferred.
/// Standard and noise-robust models are told apart by whether the name contains `noise`.
/// Falls back to `<exe>/model/` when `model_dir` (UserData) has none -- the loose-file distribution without a pak.
fn resolve_encoder_onnx(model_dir: &str) -> Option<std::path::PathBuf> {
    resolve_encoder_in(model_dir).or_else(|| {
        let exe_model = crate::exe_dir().map(|d| d.join("model"))?;
        resolve_encoder_in(exe_model.to_str()?)
    })
}

fn resolve_encoder_in(model_dir: &str) -> Option<std::path::PathBuf> {
    let want_noise = noise_encoder_on();
    let entries = std::fs::read_dir(model_dir).ok()?;
    // (path, int8)
    let mut best: Option<(std::path::PathBuf, bool)> = None;
    for e in entries.flatten() {
        let p = e.path();
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let ok = fname.starts_with("encoder-v2") && fname.ends_with(".onnx");
        if !ok || fname.contains("noise") != want_noise {
            continue;
        }
        let is_int8 = fname.contains(".int8.");
        if best.as_ref().is_none_or(|(_, b8)| is_int8 && !*b8) {
            best = Some((p, is_int8));
        }
    }
    best.map(|(p, _)| p)
}

/// v2 encoder (256-dim per-frame pronunciation templates). Session options: graph optimisation All, intra 1, inter 1.
/// Cache-chain protocol x/processed_lens/cached_* -> encoder_out/new_cached_*, output [1,4,256].
pub struct Encoder256 {
    sess: ort::session::Session,
    cache_inputs: Vec<(String, Vec<usize>, bool)>,
    proc_lens: Option<Array1<i64>>,
    cache: HashMap<String, Array<f32, IxDyn>>,
    pub chunk_frames: usize,
    pub out_dim: usize,
    /// Identity path (for logs): loose = model file; pack = the pack file
    pub src_path: std::path::PathBuf,
    pub src_md5: String,
}

impl Encoder256 {
    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        let raw = std::fs::read(path)
            .with_context(|| format!("failed to read the v2 encoder: {}", path.display()))?;
        Self::load_bytes(&raw, path)
    }

    pub fn load_bytes(raw: &[u8], src: &std::path::Path) -> anyhow::Result<Self> {
        use ort::session::builder::GraphOptimizationLevel;
        let label = src.display().to_string();
        let mut b = ort::session::Session::builder()
            .map_err(|e| anyhow::anyhow!("failed to create the session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| anyhow::anyhow!("failed to set the optimisation level: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("failed to set the thread count: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("failed to set the inter-op thread count: {e}"))?;
        let sess = b
            .commit_from_memory(raw)
            .with_context(|| format!("failed to load the v2 encoder (in memory): {label}"))?;
        let mut cache_inputs = Vec::new();
        let mut chunk_frames = 29usize;
        for inp in sess.inputs() {
            if let ort::value::ValueType::Tensor { ty, shape, .. } = inp.dtype() {
                let dims: Vec<usize> = shape
                    .iter()
                    .map(|&d| if d > 0 { d as usize } else { 1 })
                    .collect();
                if inp.name() == "x" {
                    chunk_frames = dims.get(1).copied().unwrap_or(29);
                } else {
                    cache_inputs.push((
                        inp.name().to_string(),
                        dims,
                        ty.eq(&ort::value::TensorElementType::Int64),
                    ));
                }
            }
        }
        let mut enc = Encoder256 {
            sess,
            cache_inputs,
            proc_lens: None,
            cache: HashMap::new(),
            chunk_frames,
            out_dim: 0,
            src_path: src.to_path_buf(),
            // Structural key = the decrypted content (not the file bytes of src) -- see the field comment
            src_md5: crate::nuclei_cache::md5_hex(raw),
        };
        // Self-check with one all-zero feature block to determine the output shape [1, rows, out_dim]
        // and clear the cache chain afterwards, so a real stream starts from a fresh cache state
        let probe = enc.run_chunk(
            &Array2::<f32>::zeros((enc.chunk_frames, MEL_BINS)),
            enc.chunk_frames as i64,
        )?;
        enc.out_dim = probe.first().map(|r| r.len()).unwrap_or(0);
        enc.reset_state();
        if enc.out_dim == 0 {
            anyhow::bail!("the v2 encoder produced no output: {label}");
        }
        Ok(enc)
    }

    pub fn load_best(model_dir: &str) -> anyhow::Result<Self> {
        let want_noise = noise_encoder_on();
        if let Some((entry, raw)) = crate::pak::find_model_raw_pref("encoder-v2", want_noise) {
            let pp = crate::pak::path().unwrap_or_default();
            eprintln!("[engine] encoder (VIQPAK: {entry})");
            return Self::load_bytes(&raw, &pp);
        }
        let Some(p) = resolve_encoder_onnx(model_dir) else {
            if want_noise {
                anyhow::bail!(
                    "noise-robust encoder onnx not found (model_dir={model_dir}, expected encoder-v2-noise-*.onnx)"
                );
            }
            anyhow::bail!("v2 encoder onnx not found (model_dir={model_dir})");
        };
        eprintln!(
            "[engine] encoder (model directory {model_dir}): {}",
            p.display()
        );
        Self::load(&p)
    }

    /// Clear the cache-chain state (called before encoding each independent audio stream so results are reproducible)
    pub fn reset_state(&mut self) {
        self.cache.clear();
        self.proc_lens = None;
    }

    /// One block of inference: x [chunk,80] + processed_lens -> output rows (256-dim).
    fn run_chunk(&mut self, x: &Array2<f32>, proc_len: i64) -> anyhow::Result<Vec<Vec<f32>>> {
        let mut inputs: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
        let x3 = x.view().insert_axis(ndarray::Axis(0)).to_owned();
        inputs.push(("x".into(), ort::value::Value::from_array(x3)?.into()));
        for (name, shape, is_i64) in &self.cache_inputs {
            if name == "processed_lens" {
                inputs.push((
                    "processed_lens".into(),
                    ort::value::Value::from_array(Array1::from_elem([1], proc_len))?.into(),
                ));
                continue;
            }
            // Borrows directly from ort (TensorRef::from_array_view, a zero-copy view) -- the previous .cloned() deep-copied every
            // cache tensor per chunk (36 of them for c8 v2), which was pure waste, since new_cached_* overwrite
            // self.cache wholesale after run. Error handling also leaves the cache in place (run_chunk_store's
            // `let Ok(..) else return`), so retry semantics match the copying version bit for bit (mem::take could lose the cache on failure, hence borrowing).
            match self.cache.get(name) {
                Some(v) => inputs.push((
                    name.clone(),
                    ort::value::TensorRef::from_array_view(v)?.into(),
                )),
                None => {
                    let dims = IxDyn(shape.as_slice());
                    if *is_i64 {
                        inputs.push((
                            name.clone(),
                            ort::value::Value::from_array(Array::<i64, _>::zeros(dims))?.into(),
                        ));
                    } else {
                        inputs.push((
                            name.clone(),
                            ort::value::Value::from_array(Array::<f32, _>::zeros(dims))?.into(),
                        ));
                    }
                }
            }
        }
        let outputs = self
            .sess
            .run(inputs)
            .with_context(|| "v2 encoder inference failed")?;
        // Cache write-back (new_cached_* -> cached_*; new_processed_lens -> proc_lens)
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for (name, val) in outputs.iter() {
            if name.starts_with("new_cached_") {
                let mapped = name.replacen("new_cached_", "cached_", 1);
                let v = val
                    .try_extract_array::<f32>()
                    .with_context(|| format!("failed to extract v2 cache {name}"))?
                    .into_owned();
                self.cache.insert(mapped, v);
            } else if name == "new_processed_lens" {
                let pl = val
                    .try_extract_array::<i64>()
                    .with_context(|| "failed to extract v2 processed_lens")?
                    .into_owned();
                self.proc_lens = Some(Array1::from_iter(pl.iter().copied()));
            } else {
                // Main output (encoder_out) [1, T, D] -> T rows
                let v = val
                    .try_extract_array::<f32>()
                    .with_context(|| "failed to extract v2 encoder_out")?
                    .into_owned();
                let shape = v.shape().to_vec();
                if shape.len() == 3 {
                    for t in 0..shape[1] {
                        let row: Vec<f32> = (0..shape[2]).map(|d| v[[0, t, d]]).collect();
                        rows.push(row);
                    }
                }
            }
        }
        Ok(rows)
    }
}

fn phrase_syllable_upper(model_dir: &str, cmd: &str) -> usize {
    let p = std::path::Path::new(model_dir).join("commands.json");
    let n = std::fs::read_to_string(&p)
        .ok()
        .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok())
        .and_then(|v| v.get("commands").and_then(|c| c.get(cmd)).cloned())
        .and_then(|c| c.get("phrase").and_then(|x| x.as_str()).map(String::from))
        .map(|s| {
            s.split_whitespace()
                .map(|w| w.chars().count())
                .sum::<usize>()
        })
        .unwrap_or(0);
    n.max(1)
}

// -- v2 streaming/offline engine --

pub struct Engine {
    enc: Encoder256,
    p: EngineParams,
    cmds: Vec<String>,

    // -- mel frame stream (encoder input) --
    mel: Vec<Vec<f32>>, // Unconsumed mel frames (80-dim); origin = mel_base
    mel_base: usize,    // Absolute frame number of mel[0]
    mel_total: usize,   // Total absolute frames fed in
    next_chunk: usize,  // Absolute frame where the next block starts (step hop=8)

    // -- energy activity (10 ms frame grid) --
    act_frames: Vec<bool>,
    /// Absolute frame number of act_frames[0] (re-based after head trimming on the nuclei live path).
    act_base: usize,
    /// Raw sample buffer (shared by the magnitude-spectrum front end and activity detection; origin = sample_base)
    sample_buf: Vec<f32>,
    sample_base: usize,
    act_fed: usize, // Frames whose activity flag is computed
    mel_fed: usize, // mel frames extracted (= mel_total)
    act_noise_floor: Option<f64>,

    accepted: Vec<Accepted>,
    emitted: usize, // Number of accepted entries already emitted
    /// Nuclei rejected by the identity layer for min_conf (consumed by the home-page summary row)
    rejected: u64,

    /// Syllable-nucleus counter state (None for a zero-command engine)
    nuc: Option<NucleiState>,

    auto_gate_on: bool,
    /// Frame number of the next tick (10 ms grid, driven by the audio clock; replay-live reproduces it offline).
    auto_next_frame: usize,
    auto_adjusted: bool,
}

/// Which path owns the engine. Derived from `nuc` -- there is no separate mode flag to keep in sync:
/// no nuclei state means no commands, otherwise the nuclei mode decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunMode {
    /// No commands: audio is still consumed (activity frames are trimmed) but nothing is decided.
    Idle,
    /// Replay / offline: accumulate, decide once at finish.
    Replay,
    /// Live causal path.
    Live,
}

fn nuclei_diag_on() -> bool {
    debug_log_on()
}

/// Diagnostics: `VIQ_DIAG_IDENT=1` enables per-nucleus identity logging on the live path ([nlive-ident] best/second
/// against min_conf), which demonstrates the "nucleus counted but identity rejects it" class of misses. Off by default.
fn diag_ident_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VIQ_DIAG_IDENT")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

static DEBUG_LOG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_debug_log(on: bool) {
    DEBUG_LOG.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn debug_log_on() -> bool {
    DEBUG_LOG.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var("VIQ_DEBUG_LOG")
            .map(|v| v == "1")
            .unwrap_or(false)
}

/// Start-up parameter override: the four settings-page values are passed explicitly into the engine instead of relying on process env.
/// `None` = keep the env / built-in default (internal construction paths).
#[derive(Clone, Copy, Default, Debug)]
pub struct EngineOverrides {
    pub refr_s: Option<f64>,
    pub min_conf: Option<f64>,
    pub act_db: Option<f64>,
    pub auto_gate: Option<bool>,
}

impl EngineOverrides {
    /// Write into an already constructed EngineParams (out-of-range values are clamped the same way as the settings page).
    pub(crate) fn apply_to(&self, p: &mut EngineParams) {
        if let Some(v) = self.refr_s {
            p.refr_s = v.clamp(0.0, 2.0);
        }
        if let Some(v) = self.min_conf {
            p.min_conf = v.clamp(0.0, 0.9);
        }
        if let Some(v) = self.act_db {
            p.act_db = v.clamp(-75.0, -15.0);
        }
    }
}

impl Engine {
    /// Build from the model directory: read the embed_proto_v2.json template marker and load the encoder.
    /// `cmd_names`: enabled command names from commands.json (intersected with the marker keys);
    /// an empty slice means all marker keys (used by internal construction).
    pub fn from_model_dir(model_dir: &str, cmd_names: &[String]) -> anyhow::Result<Self> {
        Self::from_model_dir_with(model_dir, cmd_names, &EngineOverrides::default())
    }

    /// Production entry: overrides the settings-page parameters explicitly, so rebuilding the engine applies them.
    pub fn from_model_dir_with(
        model_dir: &str,
        cmd_names: &[String],
        ov: &EngineOverrides,
    ) -> anyhow::Result<Self> {
        let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
        let raw: HashMap<String, HashMap<String, Vec<f32>>> = if !path.exists() {
            eprintln!(
                "[engine] no pronunciation templates yet; recognition starts once pronunciations are registered"
            );
            HashMap::new()
        } else {
            let content = crate::crypto::read_text_auto(&path).with_context(|| {
                format!(
                    "failed to read embed_proto_v2.json: {} (run gen-embed-proto-v2 first)",
                    path.display()
                )
            })?;
            serde_json::from_str(&content).with_context(|| "failed to parse embed_proto_v2.json")?
        };
        let mut enc = Encoder256::load_best(model_dir)
            .with_context(|| format!("failed to load the v2 encoder (model_dir={model_dir})"))?;
        // Template commands = file keys ∩ enabled commands (empty = whole file, name-sorted for determinism)
        let wanted: Vec<String> = if cmd_names.is_empty() {
            let mut all: Vec<String> = raw.keys().cloned().collect();
            all.sort();
            all
        } else {
            cmd_names.to_vec()
        };
        let mut cmds: Vec<String> = Vec::new();
        for name in &wanted {
            if raw.contains_key(name) {
                cmds.push(name.clone());
            }
        }
        if cmds.is_empty() && raw.is_empty() {
            // v2-only first run with no commands: a missing template file or an empty object {} still constructs a 0-command engine
            // safely (gate and UI handle zero commands naturally); registering pronunciations (gen_embed_proto*) applies on reload.
        } else if cmds.is_empty() {
            let mut have: Vec<String> = raw.keys().cloned().collect();
            have.sort();
            anyhow::bail!(
                "embed_proto_v2.json has no usable command template (none of the enabled commands {wanted:?} appears in the covered set {have:?};\
                 usually the recordings are not classified per command or the templates were never generated -- regenerate that command's template on the Commands tab,\
                 or run gen-embed-proto-v2 for a full rebuild)"
            );
        }
        let mut p = EngineParams::default();
        ov.apply_to(&mut p);
        let nuc = if cmds.is_empty() {
            None
        } else {
            let cr_dir = std::path::Path::new(model_dir).join("command_recordings");
            // Expected nucleus count for sequence templates: with n >= 2 use the
            // median nucleus count per recording (closer to real segmentation); n == 1 or no sequence -> fall back to the phrase syllable count
            // (phrase_syllable_upper, missing -> 1 = no merging, the conservative direction).
            let phrase_cap: Vec<usize> = cmds
                .iter()
                .map(|c| phrase_syllable_upper(model_dir, c))
                .collect();
            // "Multi-pronunciation" explicit override: None = derive from templates, Some(false) = force a single nucleus
            let multi_ov: Vec<Option<bool>> = cmds
                .iter()
                .map(|c| crate::config::multi_override(model_dir, c))
                .collect();
            let built = crate::nuclei_cache::load_or_build(
                &mut enc, &cr_dir, &cmds, model_dir, p.k, p.act_db,
            )
            .map(|(cents, prior, _med_rows, seqs, exps, _stats)| {
                let exp_nuclei = cmds
                    .iter()
                    .enumerate()
                    .map(|(i, _)| {
                        let ph = phrase_cap[i];
                        let auto = if exps[i] >= 2 && !seqs[i].recs.is_empty() {
                            ph.max(exps[i])
                        } else if exps[i] >= 1 {
                            exps[i]
                        } else {
                            ph.max(1)
                        };
                        crate::config::apply_multi_override(auto, multi_ov[i])
                    })
                    .collect();
                let seq_tmpl = seqs
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| {
                        (multi_ov[i] != Some(false)
                            && phrase_cap[i] >= 2
                            && s.n >= 2
                            && !s.recs.is_empty())
                        .then(|| s)
                    })
                    .collect();
                NucleiState {
                    p: NucleiParams::from_v2(&p),
                    templates: NucleiTemplates {
                        cents,
                        char_dur_prior: prior,
                        exp_nuclei,
                        seq_tmpl,
                    },
                    st8: St8Accum::new(),
                    single_durs: Vec::new(),
                    refr_until_pf: 0,
                    mode: NucleiMode::Live(LiveNuclei::new(cmds.len())),
                }
            });
            enc.reset_state();
            let n = built.with_context(|| {
                format!("failed to build the syllable-nucleus templates (model_dir={model_dir})")
            })?;
            eprintln!(
                "[engine] syllable-nucleus counting enabled: commands {:?} syllable-length prior {:.2}s (offline finish is a full pass; live is causal)",
                cmds, n.templates.char_dur_prior
            );
            Some(n)
        };
        eprintln!(
            "[engine] engine enabled: encoder={} out_dim={} K={} min_conf={} refr={}s gate>={} commands {:?}",
            enc.src_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("?"),
            enc.out_dim,
            p.k,
            p.min_conf,
            p.refr_s,
            p.act_db,
            cmds
        );
        let auto_gate_on = ov.auto_gate.unwrap_or_else(|| {
            std::env::var("VIQ_ACT_GATE_AUTO")
                .map(|v| v == "1")
                .unwrap_or(false)
        });
        let auto_adjusted = false;
        Ok(Engine {
            enc,
            p,
            cmds,
            mel: Vec::new(),
            mel_base: 0,
            mel_total: 0,
            next_chunk: 0,
            act_frames: Vec::new(),
            act_base: 0,
            act_noise_floor: None,
            sample_buf: Vec::new(),
            sample_base: 0,
            act_fed: 0,
            mel_fed: 0,
            accepted: Vec::new(),
            emitted: 0,
            rejected: 0,
            nuc,
            auto_gate_on,
            auto_next_frame: 0,
            auto_adjusted,
        })
    }

    /// Hot-update settings-page parameters at runtime: written straight into the running engine, no rebuild, no interrupted keypresses.
    pub fn apply_live_tuning(&mut self, ov: &EngineOverrides) {
        ov.apply_to(&mut self.p);
        if let Some(nuc) = self.nuc.as_mut() {
            if let Some(v) = ov.min_conf {
                nuc.p.min_conf = v.clamp(0.0, 0.9);
            }
            if let Some(v) = ov.act_db {
                nuc.p.act_db = v.clamp(-75.0, -15.0);
            }
            if let Some(v) = ov.refr_s {
                nuc.p.refr_pf = refr_pf_from_secs(v);
            }
        }
        if let Some(b) = ov.auto_gate {
            self.auto_gate_on = b;
        }
    }

    /// live (true) / offline (false) mode; tests set offline mode via set_replay_mode.
    /// The mode lives in the nuclei state (see `RunMode`); a zero-command engine has nowhere to put it.
    pub fn set_streaming(&mut self, v: bool) {
        if let Some(nuc) = self.nuc.as_mut() {
            nuc.set_mode(v);
        }
    }

    /// The path this engine currently runs (single source of truth for `poll` / `finish`).
    fn run_mode(&self) -> RunMode {
        match &self.nuc {
            None => RunMode::Idle,
            Some(nuc) => match &nuc.mode {
                NucleiMode::Offline(_) => RunMode::Replay,
                NucleiMode::Live(_) => RunMode::Live,
            },
        }
    }

    pub fn grid(&self) -> (usize, usize) {
        (self.enc.chunk_frames, 8)
    }
    pub fn is_streaming(&self) -> bool {
        self.run_mode() == RunMode::Live
    }
    pub fn cmds(&self) -> &[String] {
        &self.cmds
    }

    /// Route flags by command name; called once after construction.
    pub fn set_routes(&mut self, routes: &[(String, Route)]) {
        let map: HashMap<&str, Route> = routes
            .iter()
            .map(|(name, route)| (name.as_str(), *route))
            .collect();
        let flags: Vec<Route> = self
            .cmds
            .iter()
            .map(|name| map.get(name.as_str()).copied().unwrap_or(Route::Nuclei))
            .collect();
        if let Some(nuc) = self.nuc.as_mut() {
            if let NucleiMode::Live(live) = &mut nuc.mode {
                live.set_routes(&flags);
            }
        }
    }

    /// Drain hold edges emitted by the last `poll`/`finish`.
    pub fn take_hold_events(&mut self) -> Vec<HoldEvent> {
        let Some(nuc) = self.nuc.as_mut() else {
            return Vec::new();
        };
        let raw = match &mut nuc.mode {
            NucleiMode::Live(live) => live.hold.take_events(),
            NucleiMode::Offline(_) => return Vec::new(),
        };
        if raw.is_empty() {
            return Vec::new();
        }
        let cmds = self.cmds.clone();
        raw.into_iter()
            .filter_map(|e| {
                cmds.get(e.cmd).map(|cmd| HoldEvent {
                    cmd: cmd.clone(),
                    down: e.down,
                    score: e.score,
                    t: e.t,
                    reason: e.reason,
                })
            })
            .collect()
    }

    /// Nuclei rejected by the identity layer (consumed by the home-page summary row).
    pub fn rejected_nuclei(&self) -> u64 {
        self.rejected
    }

    /// Current activity gate (consumed by the settings page).
    pub fn gate(&self) -> f64 {
        self.p.act_db
    }

    pub fn diag_summary(&self) -> String {
        let Some(nuc) = &self.nuc else {
            return "no nuclei".into();
        };
        let live = match &nuc.mode {
            NucleiMode::Live(live) => live,
            NucleiMode::Offline(_) => return "offline".into(),
        };
        let nf = live
            .noise_floor
            .map(|v| format!("{:.1}", v))
            .unwrap_or("uninitialised".into());
        let burst = live
            .burst
            .as_ref()
            .map(|b| {
                format!(
                    "open(a10={} n={} counted={})",
                    b.a10, b.n_nuclei, b.counted_upto
                )
            })
            .unwrap_or("none".into());
        let gate_val = live
            .noise_floor
            .map(|v| format!("{:.1}", v + 6.0))
            .unwrap_or_else(|| format!("{:.1}", self.p.act_db)); // Fixed or automatic gate: show the gate currently in force
        format!(
            "frame={} gate={} nf={} burst={} nuclei={} last_active={}",
            live.st8_seen, gate_val, nf, burst, live.burst_seq, live.last_act_frame
        )
    }

    pub fn push_samples(&mut self, samples: &[f32]) {
        self.feed_nuclei_envelope(samples);
        self.sample_buf.extend_from_slice(samples);
        self.feed_activity_frames();
        self.feed_mel_frames();
        self.mel_total = self.mel_fed;
        self.trim_sample_buf();
        self.pump(false);
    }

    /// Nuclei path: offline accumulates all samples (filtfilt is non-causal);
    /// live runs a forward causal SOS filter into the 10 ms dB envelope ring.
    fn feed_nuclei_envelope(&mut self, samples: &[f32]) {
        let Some(nuc) = self.nuc.as_mut() else { return };
        let live = match &mut nuc.mode {
            NucleiMode::Offline(offline) => {
                offline.samples.extend_from_slice(samples);
                return;
            }
            NucleiMode::Live(live) => live,
        };
        for &s in samples {
            let y = live.sos.push(s as f64) as f32;
            live.acc += y * y;
            live.acc_n += 1;
            if live.acc_n != 160 {
                continue;
            }
            let rms = (live.acc / 160.0f32).sqrt() + 1e-9;
            let db = 20.0 * (rms as f64).log10();
            live.env.push(db);
            let f = live.env_base + live.env.len() - 1;
            let gate = act_gate_step(&mut live.noise_floor, db, &self.p);
            let active = db > gate;
            if active {
                live.last_act_frame = f;
            }
            live.acc = 0.0;
            live.acc_n = 0;
            // Ring trimming: only the part the counter has consumed is trimmed
            // (keeping 4 frames of smoothing lookback), capped at ~32 s.
            if live.env.len() > 3200 {
                let consumed = live
                    .burst
                    .as_ref()
                    .map(|b| b.counted_upto)
                    .unwrap_or(live.env_base + live.env.len());
                let drop = live.env.len() - 3000;
                let drop = drop.min(consumed.saturating_sub(live.env_base + 4));
                if drop > 0 {
                    live.env.drain(..drop);
                    live.env_base += drop;
                }
            }
        }
        if !self.auto_gate_on {
            return;
        }
        let end = live.env_base + live.env.len();
        if end < self.auto_next_frame {
            return;
        }
        self.auto_next_frame = end + crate::auto_gate::CHUNK;
        let aggressive = !self.auto_adjusted;
        let tail_len = live.env.len().min(crate::auto_gate::LOOKBACK_MAX);
        let tail = &live.env[live.env.len() - tail_len..];
        let d = crate::auto_gate::tick(tail, self.p.act_db, aggressive);
        if debug_log_on() {
            eprintln!(
                "[auto-gate] end={end} gate={:.1} -> {:?} nf={:?} reason={}",
                self.p.act_db, d.new_gate, d.nf_est, d.reason
            );
        }
        if let Some(g) = d.new_gate {
            self.p.act_db = g;
            self.auto_adjusted = true;
        }
    }

    fn feed_activity_frames(&mut self) {
        let total = self.sample_base + self.sample_buf.len();
        while (self.act_fed + 1) * 160 <= total {
            let off = self.act_fed * 160 - self.sample_base;
            let seg = &self.sample_buf[off..off + 160];
            let rms = (seg.iter().map(|s| s * s).sum::<f32>() / 160.0).sqrt() + 1e-9;
            let db = 20.0 * (rms as f64).log10();
            let gate = act_gate_step(&mut self.act_noise_floor, db, &self.p);
            self.act_frames.push(db > gate);
            self.act_fed += 1;
        }
    }

    fn feed_mel_frames(&mut self) {
        let total = self.sample_base + self.sample_buf.len();
        while self.mel_fed * 160 + 400 <= total {
            let off = self.mel_fed * 160 - self.sample_base;
            let frame = self.sample_buf[off..off + 400].to_vec();
            self.mel.push(v2_amp_frame(&frame));
            self.mel_fed += 1;
        }
    }

    fn trim_sample_buf(&mut self) {
        let keep = self.act_fed.min(self.mel_fed) * 160 - self.sample_base;
        if keep > 48000 {
            self.sample_buf.drain(..keep);
            self.sample_base += keep;
        }
    }

    /// Encoder pump: push one block once a full 29-frame chunk is available (step 8); at final, zero-pad the tail (processed_lens).
    fn pump(&mut self, final_flush: bool) {
        loop {
            let avail = self.mel_total;
            if self.next_chunk + self.enc.chunk_frames <= avail {
                let s = self.next_chunk - self.mel_base;
                let mut chunk = Array2::<f32>::zeros((self.enc.chunk_frames, MEL_BINS));
                for i in 0..self.enc.chunk_frames {
                    let row = &self.mel[s + i];
                    for b in 0..MEL_BINS {
                        chunk[[i, b]] = row[b];
                    }
                }
                let start = self.next_chunk;
                self.run_chunk_store(&chunk, self.enc.chunk_frames as i64, start);
                self.next_chunk += 8; // fixed hop = 8
            } else if final_flush && self.next_chunk < avail && avail >= 10 {
                while self.next_chunk < avail {
                    let n = (avail - self.next_chunk).min(self.enc.chunk_frames);
                    let s = self.next_chunk - self.mel_base;
                    let mut chunk = Array2::<f32>::zeros((self.enc.chunk_frames, MEL_BINS));
                    for i in 0..n {
                        let row = &self.mel[s + i];
                        for b in 0..MEL_BINS {
                            chunk[[i, b]] = row[b];
                        }
                    }
                    let start = self.next_chunk;
                    self.run_chunk_store(&chunk, n as i64, start);
                    self.next_chunk += 8; // fixed hop = 8
                }
            } else {
                break;
            }
            // mel trimming: the step (8) exceeds the in-block coverage (4), so consumed frames are never needed again
            let drop = self.next_chunk - self.mel_base;
            if drop > 4096 {
                self.mel.drain(..drop.min(self.mel.len()));
                self.mel_base += drop;
            }
        }
    }

    /// One block of inference plus row storage (rows whose idx exceeds the fed frame count are dropped)
    fn run_chunk_store(&mut self, chunk: &Array2<f32>, proc_len: i64, chunk_start: usize) {
        let rows = match self.enc.run_chunk(chunk, proc_len) {
            Ok(rows) => rows,
            Err(e) => {
                static RUN_CHUNK_FAILS: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                let n = RUN_CHUNK_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n == 1 || n % 100 == 0 {
                    eprintln!(
                        "[engine] encoder inference failed (attempt {n}): {e:#} -- this block's rows are missing, affecting syllable-nucleus counting"
                    );
                }
                return;
            }
        };
        if let Some(nuc) = self.nuc.as_mut()
            && chunk_start % 8 == 0
        {
            let end = chunk_start + (proc_len.max(0) as usize);
            nuc.st8.feed_chunk(chunk_start / 8, rows, end);
        }
    }

    fn housekeeping_nuclei_live(&mut self) {
        const DROP_ST8_ROWS: usize = 4000; // 80 ms rows ≈ 320 s (trimmed roughly every 3 min)
        const KEEP_ACT_FRAMES: usize = 3000; // 30 s at 100 Hz (60x headroom over the gating window and the burst walk-back)
        // 1) st8 (80 ms rows)
        if let Some(nuc) = self.nuc.as_mut() {
            if let NucleiMode::Live(live) = &nuc.mode {
                let w = nuc.p.curve_win_rows;
                // Left edge of the curve window for the next unconsumed row g = st8_seen (absolute row)
                let curve_need = (live.st8_seen + 1).saturating_sub(w);
                // Left edge of the window for the oldest unjudged nucleus (absolute row; the queue head is oldest, preserving order)
                let ident_need = live.pending_ident.first().map(|&(pf, _, _)| {
                    round_half_even((pf as f64 - nuc.p.ident_back_sec - 0.04) / 0.08).max(0)
                        as usize
                });
                let keep_abs = ident_need.unwrap_or(curve_need).min(curve_need);
                let drop = keep_abs.saturating_sub(nuc.st8.head_base);
                if drop > DROP_ST8_ROWS {
                    nuc.st8.trim_head(drop);
                }
            }
        }
        // 2) act_frames head trimming
        trim_act_head(&mut self.act_frames, &mut self.act_base, KEEP_ACT_FRAMES);
    }

    pub fn finish(&mut self) {
        self.pump(true);
        match self.run_mode() {
            RunMode::Idle => {}
            RunMode::Live => self.advance_nuclei_live(true),
            RunMode::Replay => {
                if let Err(e) = self.finish_nuclei() {
                    eprintln!("[engine] syllable-nucleus counting finalisation failed: {e:#}");
                }
            }
        }
    }

    pub fn poll(&mut self) -> Vec<Trigger> {
        match self.run_mode() {
            // A zero-command engine still receives audio, so act_frames must still be trimmed to avoid unbounded growth.
            RunMode::Idle => {
                self.housekeeping_nuclei_live();
                Vec::new()
            }
            // Replay decides once at finish(); polling has nothing to advance.
            RunMode::Replay => Vec::new(),
            RunMode::Live => {
                self.advance_nuclei_live(false);
                self.housekeeping_nuclei_live();
                self.take_ready()
            }
        }
    }

    /// Drain ready triggers (ascending by t)
    pub fn take_ready(&mut self) -> Vec<Trigger> {
        let mut out = Vec::new();
        for &(s, t, c, st, en) in &self.accepted[self.emitted..] {
            out.push(Trigger {
                start_sec: st,
                end_sec: en,
                cmd: self.cmds[c].clone(),
                score: s,
                t,
            });
        }
        self.emitted = self.accepted.len();
        // accepted is only used for incremental output; on long sessions with many triggers, fully drained old entries are cleared.
        if self.accepted.len() > 1024 {
            self.accepted.clear();
            self.emitted = 0;
        }
        out
    }
}

// -- Syllable-nucleus counting (nuclei path) --

/// SOS coefficients of the 4th-order Butterworth F1 band-pass (300-900 Hz at 16 kHz), matching scipy
/// `butter(4,[300,900],btype='band',fs=16000,output='sos')` ([b0,b1,b2,a0,a1,a2], generated once and embedded verbatim).
const F1_SOS_300_900_16K: [[f64; 6]; 4] = [
    [
        1.4412022408e-04,
        2.8824044815e-04,
        1.4412022408e-04,
        1.0,
        -1.6994300445,
        0.76051891682,
    ],
    [1.0, 2.0, 1.0, 1.0, -1.8252606306, 0.84833657789],
    [1.0, -2.0, 1.0, 1.0, -1.7669374379, 0.87649371345],
    [1.0, -2.0, 1.0, 1.0, -1.9394195491, 0.95377908112],
];

/// Nuclei-path parameters (calibrated values plus two env-adjustable ones)
#[derive(Clone, Debug)]
pub struct NucleiParams {
    pub delta_plateau: f64,      // Plateau opening threshold Δ=0.09
    pub curve_win_rows: usize,   // Curve sliding window, 4 rows (0.32 s)
    pub gate_frac: f64,          // Required activity fraction inside the window >= 0.50
    pub floor_p: f64,            // Floor percentile p=0.20
    pub tau_rows: f64,           // τ=3 s / 0.08 s row pitch = 37.5 rows
    pub sil_drop: f64,           // Floor drop target during silence 0.15
    pub a_sil: f64,              // Silence decay coefficient 1−exp(−0.08/0.4)
    pub merge_gap_sec: f64,      // Plateau fragment merge 0.30 s
    pub min_plateau_sec: f64,    // Minimum plateau 0.12 s
    pub burst_gap_frames: usize, // Burst boundary energy hole 0.30 s = 30 frames
    pub smooth_win: usize,       // Envelope smoothing 50 ms = 5 frames
    pub thr_q: f64,              // Q99
    pub rel_db: f64,             // −25dB
    pub valley_db: f64,          // Valley depth 6 dB (slow lever)
    pub min_dist_frames: usize,  // Peak distance 0.12 s = 12 frames
    pub refr_pf: usize,
    pub hold_frames: usize,  // Hold window length (frames)
    pub sup_db: f64,         // Superseding peak height difference
    pub hold_max_depth: f64, // Only shallow-valley confirmed nuclei are held (a deep valley is a real boundary and emits immediately)
    /// Absolute cosine floor (same as EngineParams.min_conf; the hit criterion on the production nuclei path)
    pub min_conf: f64,
    pub ident_back_sec: f64, // Identity window [τ − ident_back_sec, τ + ident_fwd_sec]
    pub ident_fwd_sec: f64,
    pub act_db: f64,
    pub absorb_max_frames: usize,
    /// Maximum burst duration in frames (default 800 = 8 s; 0 = off).
    /// While a run lingers open (the cosine plateau never closes) the quiet-close condition is never met, and a single
    /// counter's rolling Q99 gets pinned by the early loud speech; forcing a close rebuilds the counter and advances the floor, giving later weak speech a local threshold.
    pub burst_max_frames: usize,
}

/// Seconds -> 10 ms frames (refr_pf); shared by `from_v2` and `apply_live_tuning`.
pub(crate) fn refr_pf_from_secs(s: f64) -> usize {
    (s.clamp(0.0, 2.0) * 100.0).round().max(0.0) as usize
}

impl NucleiParams {
    /// Derives the settings-affected fields from `EngineParams` (single source of truth).
    fn from_v2(v: &EngineParams) -> Self {
        let mut np = NucleiParams::default();
        np.refr_pf = refr_pf_from_secs(v.refr_s);
        np.min_conf = v.min_conf;
        np.act_db = v.act_db;
        np
    }
}

impl Default for NucleiParams {
    fn default() -> Self {
        NucleiParams {
            delta_plateau: 0.09,
            gate_frac: 0.50,
            floor_p: 0.20,
            tau_rows: 3.0 / 0.08,
            sil_drop: 0.15,
            a_sil: 1.0 - (-0.08f64 / 0.4).exp(),
            merge_gap_sec: 0.30,
            min_plateau_sec: 0.12,
            // Curve sliding-window rows (= the length of identity evidence, 4 rows = 0.32 s)
            curve_win_rows: 4,
            burst_gap_frames: 30,
            smooth_win: 5,
            thr_q: 99.0,
            rel_db: 25.0,
            valley_db: 6.0,
            min_dist_frames: 12,
            refr_pf: std::env::var("VIQ_UDKWS_V2_NUCLEI_REFR")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(57), // = refr_s 0.57 s / 0.01 s pf grid
            hold_frames: 25,
            absorb_max_frames: 150,
            burst_max_frames: 800,
            sup_db: 8.0,
            hold_max_depth: 16.0,
            ident_back_sec: 0.12,
            ident_fwd_sec: ident_fwd_sec_env(),
            act_db: -40.0,
            min_conf: min_conf_default(),
        }
    }
}


/// 80 ms grid row accumulator for run_stream8: dedupe by frame group of 8 and keep the row from the latest chunk (fullest context).
/// Equivalent to v1's "audio queue + model output queue": model rows are keyed by **audio group number g**, not by
/// production time; audio frames [8g, 8g+8) correspond to that row, and the consumer takes rows and activity frames by the same g.
/// Offline run_stream8 (used for enrolment and template encoding): feats -> (rows8, secs8); secs = 0.08·g + 0.04.
fn encode_rows8_offline(
    enc: &mut Encoder256,
    feats: &[Vec<f32>],
) -> anyhow::Result<(Vec<Vec<f32>>, Vec<f64>)> {
    let t = feats.len();
    let mut best: std::collections::BTreeMap<usize, Vec<f32>> = Default::default();
    if t >= 8 {
        let mut start = 0usize;
        while start < t {
            let end = (start + enc.chunk_frames).min(t);
            let n = end - start;
            let mut chunk = Array2::<f32>::zeros((enc.chunk_frames, MEL_BINS));
            for i in 0..n {
                let row = &feats[start + i];
                for b in 0..MEL_BINS {
                    chunk[[i, b]] = row[b];
                }
            }
            let rows = enc.run_chunk(&chunk, n as i64)?;
            let k = start / 8;
            for (j, r) in rows.into_iter().enumerate() {
                let g = k + j;
                if 8 * (g + 1) <= end {
                    best.insert(g, r); // Later blocks overwrite
                }
            }
            start += 8;
        }
    }
    let rows: Vec<Vec<f32>> = best.values().cloned().collect();
    let secs: Vec<f64> = best.keys().map(|&g| 0.08 * g as f64 + 0.04).collect();
    Ok((rows, secs))
}

const TPL_REL_FLOOR_DB: f64 = 5.0;

fn tpl_act_flags(samples: &[f32]) -> Vec<bool> {
    act_flags_10ms_rel(samples)
}

pub(crate) fn build_nuclei_templates(
    enc: &mut Encoder256,
    cr_dir: &std::path::Path,
    cmds: &[String],
    gate: f64,
) -> anyhow::Result<(
    Vec<Vec<f32>>,
    f64,
    Vec<f64>,
    Vec<CmdSeqTemplate>,
    Vec<usize>,
)> {
    let mut cents = Vec::with_capacity(cmds.len());
    let mut med_rows_all: Vec<f64> = Vec::with_capacity(cmds.len());
    let mut seq_all: Vec<CmdSeqTemplate> = Vec::with_capacity(cmds.len());
    let mut exp_all: Vec<usize> = Vec::with_capacity(cmds.len());
    for cmd in cmds {
        let t = build_nuclei_template_for_cmd(enc, cr_dir, cmd, cmds, gate)?;
        cents.push(t.centroid);
        med_rows_all.push(t.med_rows);
        seq_all.push(t.seq);
        exp_all.push(t.exp_nuclei);
    }
    let prior = med_rows_all.iter().sum::<f64>() / med_rows_all.len().max(1) as f64 * 0.08;
    Ok((cents, prior, med_rows_all, seq_all, exp_all))
}

/// Complete single-command syllable-nucleus template (returned by build_nuclei_template_for_cmd):
/// whole-word mean centroid (the current identity template) + duration prior + sequence templates.
#[derive(Debug, Clone)]
pub(crate) struct CmdNucleiTemplate {
    pub centroid: Vec<f32>,
    pub med_rows: f64,
    pub seq: CmdSeqTemplate,
    pub exp_nuclei: usize,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CmdSeqTemplate {
    /// Per recording -> per character -> centroid (each L2-normalized, dim=256). Only recordings with >= 2 nuclei and a complete character split qualify.
    pub recs: Vec<Vec<Vec<f32>>>,
    /// Expected nucleus count = median nucleus count per recording (rounded, >= 1)
    pub n: usize,
}

pub(crate) fn build_nuclei_template_for_cmd(
    enc: &mut Encoder256,
    cr_dir: &std::path::Path,
    cmd: &str,
    cand: &[String],
    gate: f64,
) -> anyhow::Result<CmdNucleiTemplate> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(cr_dir)
        .with_context(|| format!("failed to read command_recordings: {}", cr_dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("wav")
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map_or(false, |n| classify_recording(n, cand) == cmd)
        })
        .collect();
    files.sort();
    anyhow::ensure!(
        !files.is_empty(),
        "command {cmd} has no template recordings in command_recordings"
    );
    let p = NucleiParams::default();
    let dim = enc.out_dim;
    let vp = EngineParams {
        act_db: gate,
        ..EngineParams::default()
    };
    let mut all_rows: Vec<Vec<f32>> = Vec::new();
    let mut rec_cnt: Vec<f64> = Vec::new();
    let mut seq_recs: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut nuclei_counts: Vec<f64> = Vec::new();
    for f in &files {
        // L1 dual-compatible read: recordings are ciphertext in the release form (recordings::read_wav_auto detects the magic)
        let (sr, samples) = crate::recordings::read_wav_auto(f)
            .map_err(|e| anyhow::anyhow!("failed to read {f:?}: {e}"))?;
        let samples = resample_linear(&samples, sr, TARGET_SAMPLE_RATE);
        let feats = log_mel_amp_fbank(&samples);
        let (a_s, b_s) = active_range_secs(&tpl_act_flags(&samples));
        enc.reset_state();
        let (rows8, secs8) = encode_rows8_offline(enc, &feats)?;
        let keep8: Vec<Vec<f32>> = rows8
            .iter()
            .zip(secs8.iter())
            .filter(|p| a_s <= *p.1 && *p.1 <= b_s)
            .map(|(r, _)| r.clone())
            .collect();
        let keep8_n = keep8.len();
        if keep8_n > 0 {
            all_rows.extend(keep8);
        }
        let act = act_flags_10ms_adaptive(&samples, &vp);
        let n_i = if let (Some(a10), Some(b10)) =
            (act.iter().position(|&x| x), act.iter().rposition(|&x| x))
        {
            let f1: Vec<f32> = sos_filt_filt(&samples).iter().map(|&v| v as f32).collect();
            let env_db = energy_db_env(&f1);
            let (_, peaks) = count_nuclei(
                &env_db,
                a10,
                b10,
                p.thr_q,
                p.rel_db,
                p.valley_db,
                p.min_dist_frames,
                p.smooth_win,
            );
            let mut chars: Vec<Vec<f32>> = Vec::with_capacity(peaks.len());
            for &pf in &peaks {
                let tau = pf as f64 * 0.01;
                let (w0, w1) = (tau - p.ident_back_sec, tau + p.ident_fwd_sec);
                let mut mean = vec![0.0f32; dim];
                let mut cnt = 0usize;
                for (r, s) in rows8.iter().zip(secs8.iter()) {
                    if w0 <= *s && *s <= w1 && a_s <= *s && *s <= b_s {
                        for (m, x) in mean.iter_mut().zip(r.iter()) {
                            *m += x;
                        }
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    for m in mean.iter_mut() {
                        *m /= cnt as f32;
                    }
                    l2_normalize(&mut mean);
                    chars.push(mean);
                }
            }
            let n_i = peaks.len();
            // Incomplete character split (empty window) -> that recording stays out of the sequence templates (its count still feeds the median, reflecting the real split)
            if n_i >= 2 && chars.len() == n_i {
                seq_recs.push(chars);
            }
            n_i
        } else {
            0
        };
        nuclei_counts.push(n_i as f64);
        if keep8_n > 0 {
            rec_cnt.push(keep8_n as f64);
        }
    }
    anyhow::ensure!(
        !all_rows.is_empty(),
        "the template recordings of command {cmd} have no active rows"
    );
    let d = all_rows[0].len();
    let mut mean = vec![0.0f32; d];
    for r in &all_rows {
        for (m, x) in mean.iter_mut().zip(r.iter()) {
            *m += x;
        }
    }
    for m in mean.iter_mut() {
        *m /= all_rows.len() as f32;
    }
    l2_normalize(&mut mean);
    // Expected nucleus count = median nucleus count per recording (rounded, >= 1). n == 1 -> clear the sequence (single-character commands use
    // the current path entirely); n >= 2 but every character split failed (empty sequence) -> the runtime falls back to grouping as if there were no template.
    let exp_nuclei = (median_of(&nuclei_counts).unwrap_or(1.0).round() as usize).max(1);
    if exp_nuclei < 2 {
        seq_recs.clear();
    }
    eprintln!(
        "[seq] {cmd}: expected nuclei {exp_nuclei}, {} sequence templates (per-recording nucleus counts {:?})",
        seq_recs.len(),
        nuclei_counts
            .iter()
            .map(|&x| x as usize)
            .collect::<Vec<_>>()
    );
    Ok(CmdNucleiTemplate {
        centroid: mean,
        med_rows: median_of(&rec_cnt).unwrap_or(4.0).max(3.0),
        seq: CmdSeqTemplate {
            recs: seq_recs,
            n: exp_nuclei,
        },
        exp_nuclei,
    })
}

/// Offline-only nucleus state (raw samples for the non-causal finish pass).
struct OfflineNuclei {
    samples: Vec<f32>,
}

/// Per-command acoustic templates and identity priors (shared by offline and live).
struct NucleiTemplates {
    cents: Vec<Vec<f32>>, // Aligned with self.cmds
    char_dur_prior: f64,  // Template syllable-length prior
    exp_nuclei: Vec<usize>,
    // Command sequence template (None = not a sequence command: n == 1 builds none / every character split failed -> grouping).
    seq_tmpl: Vec<Option<CmdSeqTemplate>>,
}

/// nuclei path state (replay: streaming=false accumulates all samples and computes once at finish; live: streaming=true
/// runs the live causal path -- forward-filtered rolling envelope + rolling Q99 + serial counter, see LiveNuclei)
enum NucleiMode {
    Offline(OfflineNuclei),
    Live(LiveNuclei),
}

impl NucleiState {
    fn set_mode(&mut self, streaming: bool) {
        match (streaming, &self.mode) {
            (true, NucleiMode::Live(_)) | (false, NucleiMode::Offline(_)) => {}
            (true, _) => self.mode = NucleiMode::Live(LiveNuclei::new(self.templates.cents.len())),
            (false, _) => {
                self.mode = NucleiMode::Offline(OfflineNuclei {
                    samples: Vec::new(),
                })
            }
        }
    }
}

struct NucleiState {
    p: NucleiParams,
    templates: NucleiTemplates,
    st8: St8Accum,
    single_durs: Vec<f64>, // Online single-character plateau durations (rolling-median evidence)
    refr_until_pf: usize,  // Shared emission refractory watermark (offline finish and live staging)
    mode: NucleiMode,
}

pub(crate) fn classify_recording(fname: &str, ids: &[String]) -> String {
    let mut best: Option<&str> = None;
    for id in ids {
        let pref = format!("{id}_");
        if fname.starts_with(&pref) && best.is_none_or(|b| id.len() > b.len()) {
            best = Some(id);
        }
    }
    match best {
        Some(id) => id.to_string(),
        None => fname.split('_').next().unwrap_or("").to_string(),
    }
}

/// Candidate command ids for classification: every command id in the model directory's commands.json ∪ the existing
/// embed_proto_v2.json keys (neither has any -> empty set and classify_recording falls back to the first segment).
/// A full regeneration therefore self-heals: a corrected classification writes the right id back, and the old wrong key
/// (e.g. "new") disappears during the rewrite because it has no recordings of its own.
fn load_candidate_cmd_ids(model_dir: &str) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    let cj = std::path::Path::new(model_dir).join("commands.json");
    if let Ok(t) = std::fs::read_to_string(&cj) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
            let obj = v.get("commands").and_then(|x| x.as_object());
            ids.extend(obj.into_iter().flat_map(|o| o.keys().cloned()));
        }
    }
    let pj = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // L1 dual-compatible read (plaintext/ciphertext magic detection; unreadable -> no keys, so classification falls back to commands.json)
    if let Ok(t) = crate::crypto::read_text_auto(&pj) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
            ids.extend(v.as_object().into_iter().flat_map(|o| o.keys().cloned()));
        }
    }
    ids.sort();
    ids.dedup();
    ids
}

pub fn gen_embed_proto(model_dir: &str, encoder: Option<&str>, gate: f64) -> anyhow::Result<()> {
    let mut enc = match encoder {
        Some(e) => Encoder256::load(std::path::Path::new(e))?,
        None => Encoder256::load_best(model_dir)?,
    };
    let cr_dir = std::path::Path::new(model_dir).join("command_recordings");
    let mut per_cmd: HashMap<String, usize> = HashMap::new();
    // Classification candidates = commands.json ∪ existing template keys (supports command ids containing '_', see classify_recording)
    let cand = load_candidate_cmd_ids(model_dir);
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&cr_dir)
        .with_context(|| format!("failed to read {}", cr_dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
        .collect();
    files.sort();
    for f in &files {
        let name = f.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let cmd = classify_recording(name, &cand);
        if !cmd.is_empty() {
            *per_cmd.entry(cmd).or_insert(0) += 1;
        }
    }
    // embed_proto_v2.json only records which commands have a template key; the acoustic templates come from nuclei_cache.
    let mut doc: HashMap<String, HashMap<String, Vec<f32>>> = HashMap::new();
    let mut cmd_names: Vec<&String> = per_cmd.keys().collect();
    cmd_names.sort();
    for cmd in cmd_names {
        doc.insert(cmd.clone(), HashMap::new());
        println!("  {cmd}: {} recordings", per_cmd[cmd]);
    }
    let out_path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // L1: the same encrypted atomic write path as single-command updates
    write_json_atomic_v2(&out_path, &serde_json::to_string_pretty(&doc)?)?;
    // Record the input fingerprint of this template build; startup uses it to decide whether to rebuild automatically
    crate::engine::proto_meta::write_meta(model_dir, &cand);
    println!(
        "saved {} commands -> {} (encoder {})",
        doc.len(),
        out_path.display(),
        enc.src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
    );
    // At the end of the same flow: write or update the syllable-nucleus template cache (nuclei_templates_v2.json.enc) --
    // recording and encoder changes are regenerated here, and startup's from_model_dir hits the templates to avoid ~4.5 s of re-encoding.
    // Centroids and priors are computed in the same encoder session (the build resets state per recording);
    // a failure only logs a WARN and does not affect the embed_proto_v2.json result.
    let k = EngineParams::default().k;
    let cmds_all: Vec<String> = per_cmd.keys().cloned().collect();
    match build_nuclei_templates(&mut enc, &cr_dir, &cmds_all, gate) {
        Ok((cents, _prior, med_rows, seqs, exps)) => {
            crate::nuclei_cache::store_full(
                model_dir,
                &enc.src_md5,
                k,
                &cr_dir,
                &cmds_all,
                &cents,
                &med_rows,
                &seqs,
                &exps,
            );
        }
        Err(e) => eprintln!(
            "[engine][WARN] syllable-nucleus template cache skipped (on-the-fly build failed): {e:#}"
        ),
    }
    Ok(())
}

/// Regenerate the v2 template for a single command (the UI's "regenerate pronunciation template" entry):
/// update that command's marker in embed_proto_v2.json and recompute the nuclei template cache;
/// other commands' entries are preserved byte for byte (text-level entry replacement plus atomic write-back).
pub fn gen_embed_proto_single(
    model_dir: &str,
    encoder: Option<&str>,
    command: &str,
    gate: f64,
) -> anyhow::Result<()> {
    anyhow::ensure!(!command.is_empty(), "empty command name");
    let mut enc = match encoder {
        Some(e) => Encoder256::load(std::path::Path::new(e))?,
        None => Encoder256::load_best(model_dir)?,
    };
    let cr_dir = std::path::Path::new(model_dir).join("command_recordings");
    let mut cand = load_candidate_cmd_ids(model_dir);
    if !cand.iter().any(|c| c == command) {
        cand.push(command.to_string());
        cand.sort();
    }
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&cr_dir)
        .with_context(|| {
            format!(
                "failed to read {} (record some takes first)",
                cr_dir.display()
            )
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("wav")
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map_or(false, |n| classify_recording(n, &cand) == command)
        })
        .collect();
    files.sort();
    anyhow::ensure!(
        !files.is_empty(),
        "command {command} has no recordings in command_recordings"
    );
    update_proto_entry(model_dir, command, "{}")
        .with_context(|| format!("failed to write the template marker for {command}"))?;
    crate::engine::proto_meta::update_command_meta(model_dir, command);
    println!(
        "  {command}: {} recordings -> template marker updated (other entries untouched)",
        files.len()
    );
    let k = EngineParams::default().k;
    {
        crate::nuclei_cache::store_single(model_dir, k, &cr_dir, &cand, command, &mut enc, gate);
    }
    Ok(())
}

/// Replace `command`'s entry with `entry_pretty` (an already serialized entry json) and write it back to
/// embed_proto_v2.json (atomic replacement). If the file exists, replace the entry at text level (other bytes unchanged);
/// otherwise create a document containing only that command.
fn update_proto_entry(model_dir: &str, command: &str, entry_pretty: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    // L1 dual-compatible read (ciphertext or plaintext both serve as the base for a text-level entry replacement)
    let text = crate::crypto::read_text_auto(&path).ok();
    let new_text = splice_proto_entry_text(text.as_deref(), command, entry_pretty)?;
    write_json_atomic_v2(&path, &new_text)
}

pub fn remove_embed_proto_entry(model_dir: &str, command: &str) -> anyhow::Result<()> {
    let path = std::path::Path::new(model_dir).join("embed_proto_v2.json");
    let Ok(text) = crate::crypto::read_text_auto(&path) else {
        return Ok(());
    };
    let new_text = splice_remove_entry_text(&text, command)?;
    if new_text == text {
        return Ok(());
    }
    write_json_atomic_v2(&path, &new_text)
}

/// Deletion variant of splice_proto_entry_text (pure function, unit-testable): remove `command`'s whole entry line
/// (from the start of the entry's line through the end of its value) and fix the seam -- a non-final entry also drops its trailing comma;
/// a final entry drops the trailing comma left by the previous one. A missing entry -> the input comes back unchanged (idempotent).
fn splice_remove_entry_text(text: &str, command: &str) -> anyhow::Result<String> {
    anyhow::ensure!(
        !command.is_empty() && !command.contains('"') && !command.contains('\\'),
        "invalid character in the command name: {command:?}"
    );
    let Some((key_start, _val_start, val_end)) = find_top_level_entry(text, command) else {
        return Ok(text.to_string());
    };
    let line_start = text[..key_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let rest = &text[val_end..];
    if let Some(p) = rest.find(',') {
        if rest[..p].chars().all(|c| c.is_ascii_whitespace()) {
            // Non-final entry: drop the trailing comma together with the entry, leaving every other byte as it was
            return Ok(format!("{}{}", &text[..line_start], &rest[p + 1..]));
        }
    }
    // Final entry (value followed directly by the closing '}'): drop the previous entry's trailing comma and re-attach the closing brace
    let close_in_rest = rest
        .find('}')
        .ok_or_else(|| anyhow::anyhow!("embed_proto_v2.json has no closing root brace"))?;
    let before = text[..line_start].trim_end();
    let before = before.strip_suffix(',').unwrap_or(before);
    Ok(format!("{}\n{}", before, &rest[close_in_rest..]))
}

/// Core of entry-level text replacement in embed_proto_v2.json (pure function, unit-testable):
/// `doc_text` = the existing file content (None = create); `entry_pretty` = the serialized text of the new entry
/// (indent base 0). Returns the whole document after replacing or inserting `command`'s entry, **with every byte
/// outside the target entry preserved**.
fn splice_proto_entry_text(
    doc_text: Option<&str>,
    command: &str,
    entry_pretty: &str,
) -> anyhow::Result<String> {
    anyhow::ensure!(
        !command.is_empty() && !command.contains('"') && !command.contains('\\'),
        "invalid character in the command name: {command:?}"
    );
    let Some(text) = doc_text else {
        // New file: only that command (the value gains one level of indentation)
        return Ok(format!(
            "{{\n  \"{command}\": {}\n}}",
            reindent_pretty(entry_pretty, "  ")
        ));
    };
    // The existing document must be a valid json object
    let parsed: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        anyhow::anyhow!("failed to parse the existing embed_proto_v2.json (run a full generation to repair it): {e}")
    })?;
    anyhow::ensure!(
        parsed.is_object(),
        "the top level of embed_proto_v2.json is not an object"
    );
    // Find the span of the target key's entry (a text-level scan, avoiding a full re-serialization)
    if let Some((key_start, val_start, val_end)) = find_top_level_entry(text, command) {
        // Indentation of the line holding the target entry (the value starts on the same line as the key)
        let line_start = text[..key_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let indent: String = text[line_start..]
            .chars()
            .take_while(|c| c.is_whitespace())
            .collect();
        return Ok(format!(
            "{}{}{}",
            &text[..val_start],
            reindent_pretty(entry_pretty, &indent),
            &text[val_end..]
        ));
    }
    // Missing -> insert at the end of the root object (keeping other bytes; matches the existing trailing newline and indent style)
    let close = text
        .rfind('}')
        .with_context(|| "embed_proto_v2.json: trailing bytes after the root object")?;
    let before = &text[..close];
    let trim_len = before.trim_end().len();
    anyhow::ensure!(trim_len > 0, "embed_proto_v2.json is an empty document");
    let last_line_start = before[..trim_len].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let indent: String = before[last_line_start..trim_len]
        .chars()
        .take_while(|c| c.is_whitespace())
        .collect();
    if before.as_bytes()[trim_len - 1] == b'{' {
        // Empty object {} or a single newline between the braces
        return Ok(format!(
            "{{\n  \"{command}\": {}{}",
            reindent_pretty(entry_pretty, "  "),
            &text[close..]
        ));
    }
    Ok(format!(
        "{},\n{}\"{}\": {}{}",
        &before[..trim_len],
        indent,
        command,
        reindent_pretty(entry_pretty, &indent),
        &text[close..]
    ))
}

/// Deepen the whole to_string_pretty output (indent base 0) by `indent` (not the first line -- the value shares the key's line)
fn reindent_pretty(val_pretty: &str, indent: &str) -> String {
    let mut out = String::with_capacity(val_pretty.len() + indent.len() * 4);
    for (n, line) in val_pretty.split('\n').enumerate() {
        if n > 0 {
            out.push('\n');
            out.push_str(indent);
        }
        out.push_str(line);
    }
    out
}

/// Top-level key scan: returns (key start, value start, value end) -- the value span excludes the trailing comma and whitespace.
/// Only recognizes `"k": v` top-level keys (the embed_proto_v2.json shape; a minimal scanner, no json-span library needed).
fn find_top_level_entry(text: &str, key: &str) -> Option<(usize, usize, usize)> {
    let b = text.as_bytes();
    let mut i = 0usize;
    macro_rules! skip_ws {
        () => {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
        };
    }
    skip_ws!();
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i += 1;
    loop {
        skip_ws!();
        if i >= b.len() || b[i] == b'}' {
            return None; // Key missing / early end
        }
        if b[i] != b'"' {
            return None; // Invalid structure
        }
        let key_start = i;
        i += 1;
        let ks = i;
        while i < b.len() && b[i] != b'"' {
            if b[i] == b'\\' {
                i += 1;
            }
            i += 1;
        }
        if i >= b.len() {
            return None;
        }
        let k = &text[ks..i];
        i += 1; // Skip past the key's closing quote
        skip_ws!();
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i += 1;
        skip_ws!();
        let val_start = i;
        // Value span: bracket-depth counting plus string awareness
        let mut depth = 0i32;
        let mut in_str = false;
        while i < b.len() {
            let c = b[i];
            if in_str {
                if c == b'\\' {
                    i += 2;
                    continue;
                }
                if c == b'"' {
                    in_str = false;
                }
            } else {
                match c {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            if k == key {
                                return Some((key_start, val_start, i));
                            }
                            break;
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        if i >= b.len() {
            return None;
        }
        skip_ws!();
        if i < b.len() && b[i] == b',' {
            i += 1;
            continue;
        }
        if i < b.len() && b[i] == b'}' {
            return None; // Key missing (closing root object)
        }
        return None; // Invalid structure
    }
}

pub(crate) fn write_json_atomic_v2(path: &std::path::Path, content: &str) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let tmp = path.with_extension("tmp");
    let payload = crate::crypto::protect(content.as_bytes())
        .map_err(|e| anyhow::anyhow!("failed to encrypt {}: {e}", path.display()))?;
    std::fs::write(&tmp, &payload)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e).with_context(|| format!("atomic replace of {} failed", path.display()))
        }
    }
}

// -- Unit tests --

/// The repository's v2 encoder (tests only; release binaries never embed local paths).
#[cfg(test)]
fn repo_encoder() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/model/encoder-v2-chunk-8.int8.onnx")
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn from_model_dir_empty_proto_builds_empty_engine_zero_trigger() {
        if !repo_encoder().exists() {
            println!("skipped (the repository has no encoder under assets/model)");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "viq_v2_empty_proto_{}_{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(repo_encoder(), dir.join("encoder-v2-chunk-8.int8.onnx")).unwrap();

        // 1) The proto file is entirely missing -> construction succeeds with 0 commands
        let mut eng = Engine::from_model_dir(dir.to_str().unwrap(), &[] as &[String]).unwrap();
        assert!(eng.cmds().is_empty());
        assert!(eng.nuc.is_none());
        synthetic_session_zero_trigger(&mut eng);
        drop(eng);

        // 2) proto = empty object {} -> likewise 0 commands; and a non-empty enabled-command set (commands enabled before registering)
        // must not bail either (the common first-run order: enable commands, then register pronunciations)
        std::fs::write(dir.join("embed_proto_v2.json"), "{}").unwrap();
        let names = vec!["one".to_string(), "two".to_string()];
        let mut eng = Engine::from_model_dir(dir.to_str().unwrap(), &names).unwrap();
        assert!(eng.cmds().is_empty());
        assert!(eng.nuc.is_none());
        synthetic_session_zero_trigger(&mut eng);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Synthetic "session": 0.5 s silence + 3× (0.5 s 440 Hz sine) + 0.5 s silence, streamed in 10 ms steps;
    /// with an empty command set, poll/finish/take_ready all yield zero triggers.
    fn synthetic_session_zero_trigger(eng: &mut Engine) {
        eng.set_streaming(true);
        let mut samples: Vec<f32> = Vec::new();
        for _ in 0..3 {
            samples.extend(std::iter::repeat(0.0f32).take(8000));
            for i in 0..8000 {
                samples.push(0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin());
            }
        }
        samples.extend(std::iter::repeat(0.0f32).take(8000));
        let mut pos = 0usize;
        while pos < samples.len() {
            let end = (pos + 160).min(samples.len());
            eng.push_samples(&samples[pos..end]);
            pos = end;
            assert!(
                eng.poll().is_empty(),
                "an empty command set must not trigger"
            );
        }
        eng.finish();
        assert!(
            eng.take_ready().is_empty(),
            "finishing with an empty command set must not emit triggers"
        );
    }

    #[test]
    fn p2_memory_caps_diag_and_act_frames() {
        // 1) diag cap
        let mut diag = Vec::new();
        for i in 0..25000usize {
            push_diag_capped(&mut diag, (i, i, 0, i as f64));
        }
        assert!(
            diag.len() <= 22000,
            "diag must stay bounded, got {}",
            diag.len()
        );
        assert_eq!(
            diag.first().unwrap().0,
            25000 - diag.len(),
            "the head must be dropped (the first entry equals the dropped count)"
        );
        assert_eq!(
            diag.last().unwrap().0,
            24999,
            "the most recent entries in the tail are kept"
        );

        // 2) act_frames head trimming and rebasing (pure functions)
        let mut act = vec![false; 5000];
        let mut base = 0usize;
        trim_act_head(&mut act, &mut base, 3000);
        assert_eq!(
            act.len(),
            3000,
            "act_frames must be trimmed to the 30 s retention window"
        );
        assert_eq!(
            base, 2000,
            "the trimmed head count must be reflected in act_base"
        );
        assert_eq!(base + act.len(), 5000, "base+len identity");
        trim_act_head(&mut act, &mut base, 3000);
        assert_eq!(
            (act.len(), base),
            (3000, 2000),
            "no trimming below the limit (idempotent)"
        );
    }

    /// Explicit setting override: takes effect, clamps out-of-range values and leaves None fields alone (the "no restart needed after changing settings" contract).
    #[test]
    fn engine_overrides_apply_and_clamp() {
        let mut p = EngineParams::default();
        let base_refr = p.refr_s;
        let base_min = p.min_conf;
        let base_gate = p.act_db;
        EngineOverrides {
            refr_s: Some(0.15),
            min_conf: Some(0.8),
            act_db: Some(-58.0),
            auto_gate: Some(true),
            ..Default::default()
        }
        .apply_to(&mut p);
        assert_eq!(p.refr_s, 0.15);
        assert_eq!(p.min_conf, 0.8);
        assert_eq!(p.act_db, -58.0);
        // Out-of-range clamping (the same rule as the settings-page input validation)
        EngineOverrides {
            refr_s: Some(9.0),
            min_conf: Some(5.0),
            act_db: Some(-200.0),
            auto_gate: None,
            ..Default::default()
        }
        .apply_to(&mut p);
        assert_eq!(p.refr_s, 2.0, "refractory cap is 2 s");
        assert_eq!(p.min_conf, 0.9, "min_conf cap is 0.9");
        assert_eq!(p.act_db, -75.0, "act gate floor is -75 dB");
        // None fields do not overwrite existing values
        let mut q = EngineParams::default();
        EngineOverrides::default().apply_to(&mut q);
        assert_eq!(q.refr_s, base_refr);
        assert_eq!(q.min_conf, base_min);
        assert_eq!(q.act_db, base_gate);
    }

    // -- Unit tests for the nucleus-counting pure functions (synthetic envelopes with known counts) --

    // -- Live causal counting (LiveCounter fed frame by frame vs full count_nuclei) --

    // -- M0b gold standard: lock the live causal path (`advance_nuclei_live`) on synthetic state --
    //
    // Once the state is seeded, no encoder, template file or audio is involved, so these tests pin the exact
    // accepted output of the current live implementation by writing `Engine::{cmds, nuc, act_frames}` directly:
    //   80 ms rows        -> st8.feed_chunk (cosine against the single command centroid at e0)
    //   10 ms activity    -> act_frames (active frames 32..=184, so a burst starts at a10 = 32)
    //   10 ms dB envelope -> LiveNuclei::env (the counter is fed from env, smoothed over +-2 frames)
    // Row layout (cosine, min_conf = 0.6): 0-5 silence (0.00), 6-9 ramp (0.40/0.45/0.50/0.55),
    // 10-22 plateau (0.85), 23-27 silence. The plateau therefore opens a run at row 10 (burst at row 11)
    // and closes after the 4th hole row (26). Nuclei are counted from the envelope, then identified on rows
    // [g0, g1) derived from the peak frame.
    //
    // These assertions are the safety net for the M1-M8 extraction of `advance_nuclei_live`: they must stay green.

    /// One synthetic 80 ms row with cosine `cos` against the e0 centroid.
    fn live_golden_row(cos: f32) -> Vec<f32> {
        let mut r = vec![0.0f32; 256];
        r[0] = cos;
        r[1] = (1.0 - cos * cos).max(0.0).sqrt();
        r
    }

    /// Build the envelope from (frames, dB) segments (the caller guarantees 260 frames in total).
    fn live_golden_env(segments: &[(usize, f64)]) -> Vec<f64> {
        let mut v = Vec::new();
        for &(n, db) in segments {
            v.extend(std::iter::repeat(db).take(n));
        }
        v
    }

    fn live_ref(eng: &Engine) -> &LiveNuclei {
        match &eng.nuc.as_ref().expect("nuclei state").mode {
            NucleiMode::Live(l) => l,
            NucleiMode::Offline(_) => panic!("expected live mode"),
        }
    }

    /// Engine with a hand-written live nuclei state: one command ("tap", centroid = e0), `exp_nuclei`
    /// expected nuclei, no sequence template. All env-adjustable params are pinned so `VIQ_*` variables
    /// cannot change the golden output.
    fn live_golden_engine(exp_nuclei: usize, hold_frames: usize) -> Engine {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "viq_v2_live_golden_{}_{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(repo_encoder(), dir.join("encoder-v2-chunk-8.int8.onnx")).unwrap();
        // No embed_proto_v2.json -> a 0-command engine (nuc = None); the seeded state below replaces it.
        let mut eng = Engine::from_model_dir(dir.to_str().unwrap(), &[] as &[String]).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            eng.nuc.is_none(),
            "the empty model dir must not build nuclei state"
        );
        let mut centroid = vec![0.0f32; 256];
        centroid[0] = 1.0;
        eng.cmds = vec!["tap".to_string()];
        eng.nuc = Some(NucleiState {
            p: NucleiParams {
                // Pinned: NucleiParams::default() reads VIQ_* for these three.
                refr_pf: 57,
                ident_back_sec: 0.12,
                ident_fwd_sec: 0.12,
                min_conf: 0.6,
                act_db: -40.0,
                hold_frames,
                ..NucleiParams::default()
            },
            templates: NucleiTemplates {
                cents: vec![centroid],
                char_dur_prior: 0.32,
                exp_nuclei: vec![exp_nuclei],
                seq_tmpl: vec![None],
            },
            st8: St8Accum::new(),
            single_durs: Vec::new(),
            refr_until_pf: 0,
            mode: NucleiMode::Live(LiveNuclei::new(1)),
        });
        eng
    }

    /// Seed 28 rows (rows 0-15 flushed, 16-27 pending), 260 activity frames and the envelope.
    fn live_golden_seed(eng: &mut Engine, env: &[f64]) {
        const FRAMES: usize = 260;
        assert_eq!(env.len(), FRAMES, "the fixture expects 260 envelope frames");
        let rows: Vec<Vec<f32>> = (0..28usize)
            .map(|g| {
                let c = match g {
                    0..=5 | 23..=27 => 0.0,
                    6 => 0.40,
                    7 => 0.45,
                    8 => 0.50,
                    9 => 0.55,
                    _ => 0.85,
                };
                live_golden_row(c)
            })
            .collect();
        eng.act_frames = (0..FRAMES).map(|f| (32..=184).contains(&f)).collect();
        eng.act_base = 0;
        let nuc = eng.nuc.as_mut().expect("nuclei state");
        nuc.st8.feed_chunk(0, rows[..16].to_vec(), FRAMES);
        // Feeding block 16 flushes rows 0-15 (block k only makes groups < k final).
        nuc.st8.feed_chunk(16, rows[16..].to_vec(), FRAMES);
        let live = match &mut nuc.mode {
            NucleiMode::Live(l) => l,
            NucleiMode::Offline(_) => unreachable!("seeded live mode"),
        };
        live.env.extend_from_slice(env);
        live.last_act_frame = 184;
    }

    /// Flush rows 16-27 (block 28 makes them final) as the next incoming chunk would.
    fn live_golden_flush_rows(eng: &mut Engine) {
        eng.nuc
            .as_mut()
            .expect("nuclei state")
            .st8
            .feed_chunk(28, Vec::new(), 260);
    }

    /// Entry-point dispatch: `poll` is a no-op outside live mode, and a zero-command engine still trims
    /// act_frames (it receives audio but never decides).
    #[test]
    fn poll_dispatch_follows_run_mode() {
        let mut eng = live_golden_engine(1, 25);
        assert!(
            eng.is_streaming(),
            "a freshly built engine runs the live path"
        );
        eng.set_streaming(false);
        assert!(!eng.is_streaming(), "replay mode must report not streaming");
        assert!(
            eng.poll().is_empty(),
            "replay mode must not advance the live path"
        );
        eng.set_streaming(true);
        assert!(
            eng.is_streaming(),
            "switching back must restore the live path"
        );

        eng.nuc = None; // 0-command engine
        eng.act_frames = vec![true; 5000];
        assert!(
            eng.poll().is_empty(),
            "an engine without commands never emits triggers"
        );
        assert_eq!(
            eng.act_frames.len(),
            3000,
            "act_frames must still be trimmed without commands"
        );
    }

    /// Single nucleus: plateau rows + envelope peak -> one counter emission (held, then released) ->
    /// identity argmax -> immediate emission (exp_nuclei = 1) -> refractory watermark.
    #[test]
    fn live_golden_single_nucleus_exact_accepted() {
        if !repo_encoder().exists() {
            println!("skipped (the repository has no encoder under assets/model)");
            return;
        }
        let mut eng = live_golden_engine(1, 25);
        // Smoothed counter values: rise at ~0.35 s, peak plateau -29 dB at 1.45-1.60 s,
        // fall at 1.61 s. With hold_frames = 25 the early confirmation (2.4 dB deep) is held
        // for 25 frames and released at frame 185 -> peak frame 147 is emitted.
        let env = live_golden_env(&[
            (35, -62.0),
            (110, -35.0),
            (16, -29.0),
            (20, -35.0),
            (79, -62.0),
        ]);
        live_golden_seed(&mut eng, &env);

        // First advance: rows 0-15 only. The burst opens (a10 = 32) and the counter emits the nucleus,
        // but its identity window tail (rows 16-19) is not flushed yet -> queued in pending_ident.
        eng.advance_nuclei_live(false);
        assert!(
            eng.accepted.is_empty(),
            "the identity window tail is not flushed yet"
        );
        assert_eq!(
            live_ref(&eng).pending_ident,
            vec![(147usize, -29.0f64, 1u64)]
        );
        assert!(live_ref(&eng).burst.is_some(), "the burst is still open");

        // Second advance: rows 16-27 flush -> the run closes (row 26), the burst closes (quiet), the
        // identity window [16, 20) is judged and exp_nuclei = 1 emits immediately.
        live_golden_flush_rows(&mut eng);
        eng.advance_nuclei_live(false);
        assert!(live_ref(&eng).pending_ident.is_empty());
        assert!(live_ref(&eng).burst.is_none(), "the burst must be closed");
        assert_eq!(eng.accepted.len(), 1, "accepted={:?}", eng.accepted);
        let (score, pf, cmd, start, end) = eng.accepted[0];
        assert_eq!((pf, cmd), (147, 0), "peak frame and command index");
        assert!((score - 0.85).abs() < 1e-4, "identity score={score}");
        assert!((start - 1.43f32).abs() < 1e-5, "start={start}");
        assert!((end - 1.51f32).abs() < 1e-5, "end={end}");
        assert_eq!(eng.rejected, 0);
        {
            let nuc = eng.nuc.as_ref().expect("nuclei state");
            assert_eq!(nuc.refr_until_pf, 147 + 57, "refractory watermark");
            assert_eq!(nuc.single_durs.len(), 1, "single-nucleus duration evidence");
            assert!((nuc.single_durs[0] - 1.52).abs() < 1e-9);
        }

        // Final flush appends nothing (no rows left, burst already closed).
        eng.advance_nuclei_live(true);
        assert_eq!(eng.accepted.len(), 1);

        // accepted -> Trigger mapping (command name, peak frame, score)
        let ready = eng.take_ready();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].cmd, "tap");
        assert_eq!(ready[0].t, 147);
        assert!((ready[0].score - 0.85).abs() < 1e-4);
    }

    /// Two nuclei in one burst with exp_nuclei = 2 (hold off): both are judged, staged and merged into
    /// one grouped Accepted (score = max, start = first, end = last).
    #[test]
    fn live_golden_two_nuclei_grouped_into_one_accepted() {
        if !repo_encoder().exists() {
            println!("skipped (the repository has no encoder under assets/model)");
            return;
        }
        let mut eng = live_golden_engine(2, 0);
        // Peak plateaus at 0.92-1.10 s (-30 dB) and 1.42-1.59 s (-28 dB), valley -58 dB in between.
        let env = live_golden_env(&[
            (35, -62.0),
            (57, -35.0),
            (19, -30.0),
            (18, -58.0),
            (13, -35.0),
            (18, -28.0),
            (21, -35.0),
            (79, -62.0),
        ]);
        live_golden_seed(&mut eng, &env);

        // First advance: both nuclei are counted (frames 94, 144). The first identity window [10, 14) is
        // available and staged; the second ([16, 20)) waits for its rows.
        eng.advance_nuclei_live(false);
        assert!(eng.accepted.is_empty());
        assert_eq!(
            live_ref(&eng).pending_ident,
            vec![(144usize, -28.0f64, 1u64)]
        );
        assert!(live_ref(&eng).burst.is_some());

        // Second advance: rows flush, the burst closes, the second nucleus is judged and the two-nucleus
        // staging run reaches exp_nuclei = 2 -> merged into one Accepted.
        live_golden_flush_rows(&mut eng);
        eng.advance_nuclei_live(false);
        assert_eq!(eng.accepted.len(), 1, "accepted={:?}", eng.accepted);
        let (score, pf, cmd, start, end) = eng.accepted[0];
        assert_eq!((pf, cmd), (94, 0));
        assert!((score - 0.85).abs() < 1e-4, "identity score={score}");
        assert!((start - 0.90f32).abs() < 1e-5, "start={start}");
        assert!((end - 1.48f32).abs() < 1e-5, "end={end}");
        assert_eq!(eng.rejected, 0);
        {
            let nuc = eng.nuc.as_ref().expect("nuclei state");
            assert_eq!(nuc.refr_until_pf, 94 + 57);
            assert!(
                nuc.single_durs.is_empty(),
                "two nuclei are not a single-character duration sample"
            );
        }

        eng.advance_nuclei_live(true);
        assert_eq!(eng.accepted.len(), 1);
    }
}

#[cfg(test)]
mod encoder_resolve_tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "kws_v2_enc_{}_{tag}_{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn touch(p: &std::path::Path) {
        std::fs::write(p, b"stub").unwrap();
    }

    #[test]
    fn model_dir_hit_prefers_int8() {
        let d = temp_dir("hit");
        touch(&d.join("encoder-v2-latest.onnx")); // fp32 (distractor)
        touch(&d.join("encoder-v2-latest.int8.onnx")); // int8 (expected)
        touch(&d.join("encoder-other-chunk-8-left-64.int8.onnx")); // non-v2 distractor
        let p = resolve_encoder_onnx(d.to_str().unwrap());
        assert_eq!(
            p.unwrap().file_name().unwrap().to_str().unwrap(),
            "encoder-v2-latest.int8.onnx"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn noise_encoder_selected_by_env() {
        let d = temp_dir("noise");
        touch(&d.join("encoder-v2-chunk-8.int8.onnx"));
        touch(&d.join("encoder-v2-noise.int8.onnx"));
        unsafe { std::env::set_var("VIQ_ENCODER_NOISE", "1") };
        let p = resolve_encoder_onnx(d.to_str().unwrap()).unwrap();
        assert!(
            p.file_name().unwrap().to_string_lossy().contains("noise"),
            "the noise-robust model should be selected"
        );
        unsafe { std::env::remove_var("VIQ_ENCODER_NOISE") };
        let p = resolve_encoder_onnx(d.to_str().unwrap()).unwrap();
        assert!(
            !p.file_name().unwrap().to_string_lossy().contains("noise"),
            "it should fall back to the standard model"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Noise-robust model file self-check: it loads and the output dimension and block parameters are sane (catches a misplaced file).
    #[test]
    fn noise_encoder_loads() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/model/encoder-v2-noise.int8.onnx");
        if !p.exists() {
            eprintln!("noise-robust model missing, skipping");
            return;
        }
        let enc = Encoder256::load(&p).unwrap();
        assert_eq!(enc.chunk_frames, 29);
        assert_eq!(enc.out_dim, 256);
    }

    #[test]
    fn load_candidate_cmd_ids_merges_both_sources() {
        let d = std::env::temp_dir().join(format!("kws_v2_cls_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // Both missing -> empty
        assert!(load_candidate_cmd_ids(d.to_str().unwrap()).is_empty());
        // commands.json's top-level shape is mainly {"commands":{...}}
        std::fs::write(
            d.join("commands.json"),
            r#"{"commands": {"new_cmd_1": {}, "s": {}}, "decoder": {}}"#,
        )
        .unwrap();
        std::fs::write(
            d.join("embed_proto_v2.json"),
            r#"{"s": {"0": []}, "jump": {"0": []}}"#,
        )
        .unwrap();
        let got = load_candidate_cmd_ids(d.to_str().unwrap());
        assert_eq!(
            got,
            vec!["jump", "new_cmd_1", "s"],
            "union, deduped and sorted; non-commands keys not collected: {got:?}"
        );
        std::fs::remove_dir_all(d).ok();
    }

}
