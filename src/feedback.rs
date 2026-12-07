//! Trigger cue tones: short synthetic WAV cues played on every real trigger.
//!
//! Playback uses WinMM's `PlaySoundW` with `SND_MEMORY | SND_ASYNC`: it returns immediately, so the
//! recognition thread never blocks, and WinMM plays one sound at a time -- a new cue cuts the
//! previous one, which matches "feedback, not music". The buffers handed to WinMM must stay alive
//! until playback ends, so plays go through a small pool of reusable buffers and a cue is skipped
//! (not queued) when every buffer is still busy.

use std::collections::HashMap;
use std::time::{Duration, Instant};

pub const SAMPLE_RATE: u32 = 44_100;

/// Peak amplitude of every rendered cue (volume scales below this).
const PEAK: f32 = 0.5;
/// Linear fade-in. Shorter attacks click; longer ones blur the onset.
const ATTACK_S: f32 = 0.008;
/// Every cue is forced to silence over its last 10 ms so the file never ends on a step.
const TAIL_S: f32 = 0.010;

/// Presets the user can pick for ordinary commands.
pub const GLOBAL_PRESETS: [&str; 6] = ["chime", "ding", "blip", "toot", "lowpulse", "double"];
/// Everything a toggle row may select.
pub const ALL_PRESETS: [&str; 8] = [
    "chime", "ding", "blip", "toot", "lowpulse", "double", "rising", "falling",
];

/// Which cue a trigger asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CueKind {
    /// Ordinary command (tap / hold / macro): use the global preset.
    Default,
    /// Toggle switched on.
    On,
    /// Toggle switched off.
    Off,
}

/// Cue settings, mirrored from `settings.json` (`feedback` object).
#[derive(Clone, Debug, PartialEq)]
pub struct CueConfig {
    pub enabled: bool,
    pub volume: f32,
    pub preset: String,
    /// `""` means "follow `preset`".
    pub toggle_on: String,
    /// `""` means "follow `preset`".
    pub toggle_off: String,
    /// Commands whose cue is switched off in the trigger table (empty = every command speaks).
    pub muted: Vec<String>,
}

impl Default for CueConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            volume: 0.5,
            preset: "chime".into(),
            toggle_on: "rising".into(),
            toggle_off: "falling".into(),
            muted: Vec::new(),
        }
    }
}

impl CueConfig {
    /// Unknown ids collapse to the default preset instead of failing at play time.
    pub fn resolved_preset(&self) -> &str {
        if ALL_PRESETS.contains(&self.preset.as_str()) {
            &self.preset
        } else {
            "chime"
        }
    }

    /// Preset id for one trigger. An empty toggle row inherits the global preset.
    pub fn preset_for(&self, kind: CueKind) -> &str {
        let raw = match kind {
            CueKind::Default => return self.resolved_preset(),
            CueKind::On => &self.toggle_on,
            CueKind::Off => &self.toggle_off,
        };
        if raw.is_empty() || !ALL_PRESETS.contains(&raw.as_str()) {
            self.resolved_preset()
        } else {
            raw
        }
    }
}

// -- synthesis -------------------------------------------------------------

struct Seg {
    f0: f32,
    f1: f32,
    dur: f32,
    tau: f32,
    harmony: &'static [(i32, f32)],
    click: Option<(f32, f32, f32)>,
}

const fn tone(f: f32, dur: f32, tau: f32) -> Seg {
    Seg { f0: f, f1: f, dur, tau, harmony: &[], click: None }
}

/// One note: optional linear pitch sweep, optional harmonics, optional short click at the onset.
/// Phase is integrated so a sweep stays continuous (naive sin(2*pi*f*t) would click).
fn render(seg: &Seg) -> Vec<f32> {
    let n = ((seg.dur * SAMPLE_RATE as f32).round() as usize).max(1);
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0f64;
    for i in 0..n {
        let t = i as f32 / SAMPLE_RATE as f32;
        let f = seg.f0 + (seg.f1 - seg.f0) * (t / seg.dur);
        phase += std::f64::consts::TAU * f as f64 / SAMPLE_RATE as f64;
        let mut s = phase.sin() as f32;
        for &(k, amp) in seg.harmony {
            s += amp * (phase * k as f64).sin() as f32;
        }
        if let Some((cf, cdur, camp)) = seg.click {
            if t < cdur {
                s += camp * (std::f64::consts::TAU * cf as f64 * t as f64).sin() as f32
                    * (-t / (cdur / 3.0)).exp();
            }
        }
        let attack = (t / ATTACK_S).min(1.0);
        let decay = (-t / seg.tau).exp();
        let tail = ((n - 1 - i) as f32 / (TAIL_S * SAMPLE_RATE as f32)).min(1.0);
        out.push(s * attack * decay * tail);
    }
    out
}

/// Notes laid end to end with a 5 ms overlap so they read as one gesture.
fn sequence(segs: &[Seg]) -> Vec<f32> {
    let overlap = (0.005 * SAMPLE_RATE as f32) as usize;
    let mut out: Vec<f32> = Vec::new();
    for seg in segs {
        let p = render(seg);
        if out.is_empty() {
            out = p;
            continue;
        }
        let start = out.len().saturating_sub(overlap);
        if start + p.len() > out.len() {
            out.resize(start + p.len(), 0.0);
        }
        for (i, v) in p.iter().enumerate() {
            out[start + i] += v;
        }
    }
    out
}

/// Notes separated by silence: the gap follows each note, except after the last one.
fn stitched(segs: &[(Seg, f32)]) -> Vec<f32> {
    let mut out = Vec::new();
    for (seg, gap) in segs {
        out.extend(render(seg));
        out.resize(out.len() + (*gap * SAMPLE_RATE as f32) as usize, 0.0);
    }
    out
}

fn samples_for(id: &str) -> Vec<f32> {
    match id {
        "chime" => sequence(&[
            Seg { f0: 784.0, f1: 784.0, dur: 0.070, tau: 0.030, harmony: &[], click: None },
            Seg { f0: 1046.0, f1: 1046.0, dur: 0.070, tau: 0.030, harmony: &[], click: None },
        ]),
        "ding" => render(&Seg {
            f0: 880.0,
            f1: 880.0,
            dur: 0.120,
            tau: 0.045,
            harmony: &[(2, 0.20)],
            click: None,
        }),
        "blip" => render(&tone(1050.0, 0.070, 0.025)),
        "toot" => render(&Seg {
            f0: 520.0,
            f1: 520.0,
            dur: 0.150,
            tau: 0.060,
            harmony: &[(3, 0.10)],
            click: None,
        }),
        "lowpulse" => stitched(&[
            (Seg { f0: 300.0, f1: 300.0, dur: 0.100, tau: 0.040, harmony: &[(2, 0.10)], click: None }, 0.080),
            (Seg { f0: 300.0, f1: 300.0, dur: 0.100, tau: 0.040, harmony: &[(2, 0.10)], click: None }, 0.0),
        ]),
        "double" => stitched(&[
            (tone(880.0, 0.060, 0.035), 0.090),
            (tone(880.0, 0.060, 0.035), 0.0),
        ]),
        "rising" => sequence(&[
            tone(660.0, 0.070, 0.032),
            tone(880.0, 0.070, 0.032),
            tone(1100.0, 0.080, 0.040),
        ]),
        "falling" => sequence(&[
            tone(1100.0, 0.070, 0.032),
            tone(880.0, 0.070, 0.032),
            tone(660.0, 0.090, 0.040),
        ]),
        _ => samples_for("chime"),
    }
}

/// Normalize to [`PEAK`] and quantize once; per-play volume scaling then only multiplies.
fn pcm16(samples: &[f32]) -> Vec<i16> {
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs())).max(1e-6);
    let scale = PEAK / peak;
    samples
        .iter()
        .map(|&s| ((s * scale).clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}

fn write_header(buf: &mut Vec<u8>, data_len: usize) {
    let byte_rate = SAMPLE_RATE * 2;
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&(data_len as u32).to_le_bytes());
}

/// Minimum spacing between two cues of the same command.
const SAME_CMD_GAP: Duration = Duration::from_millis(150);
/// Minimum spacing between any two cues (one burst can repeat a hit on adjacent nuclei).
const ANY_CMD_GAP: Duration = Duration::from_millis(120);
/// Extra slack on a buffer before it is reused (WinMM reads until the sound ends).
const BUFFER_MARGIN: Duration = Duration::from_millis(60);

struct OutBuf {
    wav: Vec<u8>,
    free_at: Instant,
}

type Sink = Box<dyn FnMut(&[u8]) + Send>;

pub struct CuePlayer {
    cfg: CueConfig,
    pcm: HashMap<&'static str, Vec<i16>>,
    out: Vec<OutBuf>,
    last_cmd: HashMap<String, Instant>,
    last_any: Option<Instant>,
    sink: Sink,
}

impl Default for CuePlayer {
    fn default() -> Self {
        Self::with_sink(Box::new(play_memory))
    }
}

impl CuePlayer {
    pub fn with_sink(sink: Sink) -> Self {
        let mut pcm = HashMap::new();
        for id in ALL_PRESETS {
            pcm.insert(id, pcm16(&samples_for(id)));
        }
        Self {
            cfg: CueConfig::default(),
            pcm,
            out: Vec::new(),
            last_cmd: HashMap::new(),
            last_any: None,
            sink,
        }
    }

    /// Cheap when nothing changed: the PCM bank is volume-independent, so only the config is stored.
    pub fn set_config(&mut self, cfg: CueConfig) {
        if self.cfg != cfg {
            self.cfg = cfg;
        }
    }

    pub fn config(&self) -> &CueConfig {
        &self.cfg
    }

    /// Fire the cue for one trigger. Returns false when the cue was suppressed (disabled, debounced,
    /// or every buffer still busy).
    pub fn play(&mut self, kind: CueKind, cmd: &str) -> bool {
        if !self.cfg.enabled || self.cfg.volume <= 0.0 {
            return false;
        }
        if self.cfg.muted.iter().any(|m| m == cmd) {
            return false;
        }
        let now = Instant::now();
        if let Some(t) = self.last_any {
            if now.duration_since(t) < ANY_CMD_GAP {
                return false;
            }
        }
        if let Some(t) = self.last_cmd.get(cmd) {
            if now.duration_since(*t) < SAME_CMD_GAP {
                return false;
            }
        }
        let id = self.cfg.preset_for(kind).to_owned();
        if !self.emit(&id, now) {
            return false;
        }
        self.last_any = Some(now);
        self.last_cmd.insert(cmd.to_string(), now);
        true
    }

    /// Audition a preset regardless of `enabled` -- the user tunes the volume before turning it on.
    pub fn preview(&mut self, id: &str) -> bool {
        self.emit(id, Instant::now())
    }

    fn emit(&mut self, id: &str, now: Instant) -> bool {
        let Some(pcm) = self.pcm.get(id) else {
            return false;
        };
        let slot = match self
            .out
            .iter()
            .position(|b| b.free_at <= now)
        {
            Some(i) => i,
            None if self.out.len() < 4 => {
                self.out.push(OutBuf { wav: Vec::new(), free_at: now });
                self.out.len() - 1
            }
            // Every buffer is still being read by WinMM: drop the cue instead of corrupting one.
            None => return false,
        };
        let volume = self.cfg.volume.clamp(0.0, 1.0);
        let buf = &mut self.out[slot];
        let data_len = pcm.len() * 2;
        buf.wav.clear();
        buf.wav.reserve(44 + data_len);
        write_header(&mut buf.wav, data_len);
        for &s in pcm {
            let v = (s as f32 * volume).round().clamp(-32768.0, 32767.0) as i16;
            buf.wav.extend_from_slice(&v.to_le_bytes());
        }
        // Trailing NUL: SND_MEMORY does not need it, but a stray reader looking for a terminator
        // would otherwise walk past the WAV image.
        buf.wav.push(0);
        let busy = Duration::from_secs_f32(pcm.len() as f32 / SAMPLE_RATE as f32) + BUFFER_MARGIN;
        buf.free_at = now + busy;
        (self.sink)(&buf.wav);
        true
    }
}

#[cfg(windows)]
fn play_memory(wav: &[u8]) {
    use windows::Win32::Media::Audio::{PlaySoundW, SND_ASYNC, SND_MEMORY, SND_NODEFAULT};
    if wav.len() < 44 {
        return;
    }
    let ptr = windows::core::PCWSTR::from_raw(wav.as_ptr() as *const u16);
    unsafe {
        let _ = PlaySoundW(ptr, None, SND_ASYNC | SND_MEMORY | SND_NODEFAULT);
    }
}

#[cfg(not(windows))]
fn play_memory(_wav: &[u8]) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn ms(id: &str) -> f32 {
        samples_for(id).len() as f32 / SAMPLE_RATE as f32 * 1000.0
    }

    #[test]
    fn preset_lengths_match_the_previewed_files() {
        let want = [
            ("chime", 135.0),
            ("ding", 120.0),
            ("blip", 70.0),
            ("toot", 150.0),
            ("lowpulse", 280.0),
            ("double", 210.0),
            ("rising", 210.0),
            ("falling", 220.0),
        ];
        for (id, expected) in want {
            let got = ms(id);
            assert!(
                (got - expected).abs() < 3.0,
                "{id}: {got:.0} ms, expected about {expected} ms"
            );
        }
    }

    #[test]
    fn rendered_cues_are_soft_edged_and_not_clipped() {
        for id in ALL_PRESETS {
            let pcm = pcm16(&samples_for(id));
            let peak = pcm.iter().map(|s| s.abs()).max().unwrap_or(0);
            assert!(peak > 0, "{id}: silent");
            assert!(
                (peak as f32) <= PEAK * 32767.0 + 1.0,
                "{id}: peak {peak} exceeds {:.0}",
                PEAK * 32767.0
            );
            assert!(pcm[0].abs() < 200, "{id}: starts with a step ({})", pcm[0]);
            assert!(
                pcm[pcm.len() - 1].abs() < 200,
                "{id}: ends on a step ({})",
                pcm[pcm.len() - 1]
            );
        }
    }

    fn player() -> (CuePlayer, Arc<Mutex<Vec<usize>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        let p = CuePlayer::with_sink(Box::new(move |wav: &[u8]| {
            sink.lock().unwrap().push(wav.len());
        }));
        (p, seen)
    }

    #[test]
    fn disabled_plays_nothing_and_preview_still_works() {
        let (mut p, seen) = player();
        assert!(!p.play(CueKind::Default, "cmd1"));
        assert!(seen.lock().unwrap().is_empty());
        assert!(p.preview("chime"));
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn toggle_rows_inherit_the_global_preset_when_empty() {
        let mut cfg = CueConfig::default();
        cfg.preset = "toot".into();
        cfg.toggle_on = String::new();
        cfg.toggle_off = String::new();
        let mut p = CuePlayer::default();
        p.set_config(cfg);
        assert_eq!(p.config().preset_for(CueKind::On), "toot");
        assert_eq!(p.config().preset_for(CueKind::Off), "toot");
        assert_eq!(p.config().preset_for(CueKind::Default), "toot");
    }

    #[test]
    fn unknown_ids_fall_back_to_chime() {
        let mut cfg = CueConfig::default();
        cfg.preset = "nope".into();
        cfg.toggle_on = "also-nope".into();
        let p = CuePlayer::default();
        let mut p = p;
        p.set_config(cfg);
        assert_eq!(p.config().preset_for(CueKind::Default), "chime");
        assert_eq!(p.config().preset_for(CueKind::On), "chime");
    }

    #[test]
    fn same_command_is_debounced() {
        let (mut p, seen) = player();
        let mut cfg = CueConfig::default();
        cfg.enabled = true;
        p.set_config(cfg);
        assert!(p.play(CueKind::Default, "cmd1"));
        assert!(!p.play(CueKind::Default, "cmd1"), "within 150 ms: suppressed");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn muted_commands_stay_silent() {
        let (mut p, seen) = player();
        let mut cfg = CueConfig::default();
        cfg.enabled = true;
        cfg.muted = vec!["cmd9".to_string()];
        p.set_config(cfg);
        assert!(!p.play(CueKind::Default, "cmd9"));
        assert!(p.play(CueKind::Default, "cmd1"));
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn toggle_on_and_off_pick_their_own_preset() {
        let (mut p, seen) = player();
        let mut cfg = CueConfig::default();
        cfg.enabled = true;
        p.set_config(cfg);
        assert!(p.play(CueKind::On, "cmd2"));
        // The 120 ms global gap is shorter than one cue, so wait it out before the next probe.
        std::thread::sleep(Duration::from_millis(170));
        assert!(p.play(CueKind::Off, "cmd2"));
        let lens: Vec<usize> = seen.lock().unwrap().clone();
        assert_eq!(lens.len(), 2);
        // rising (three notes) and falling (three notes) differ in length from the 135 ms chime
        let rising = samples_for("rising").len() * 2 + 45;
        let falling = samples_for("falling").len() * 2 + 45;
        assert_eq!(lens, vec![rising, falling]);
    }
}
