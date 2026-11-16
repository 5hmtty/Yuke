use super::*;

#[derive(Clone, Debug)]
pub(super) struct HoldParams {
    /// Rolling window length in 80 ms rows.
    pub(super) win_rows: usize,
    /// Consecutive above-threshold rows required to open a hold.
    pub(super) confirm_rows: usize,
    pub(super) trigger_conf: f64,
    pub(super) release_conf: f64,
    /// Rows without a match before the key is released.
    pub(super) release_rows: usize,
    pub(super) max_hold_rows: usize,
    pub(super) gate_frac: f64,
}

fn hold_env(name: &str, default: f64, lo: f64, hi: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| (lo..=hi).contains(v))
        .unwrap_or(default)
}

fn hold_debug_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VIQ_HOLD_DEBUG")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

impl Default for HoldParams {
    fn default() -> Self {
        let win_rows = hold_env("VIQ_HOLD_WIN_ROWS", 3.0, 2.0, 6.0).round() as usize;
        let confirm_rows = hold_env("VIQ_HOLD_CONFIRM", 2.0, 1.0, 5.0).round() as usize;
        let release_ms = hold_env("VIQ_HOLD_RELEASE_MS", 400.0, 80.0, 2000.0);
        let max_s = hold_env("VIQ_HOLD_MAX_S", 15.0, 1.0, 60.0);
        Self {
            win_rows,
            confirm_rows,
            trigger_conf: hold_env("VIQ_HOLD_TRIGGER", 0.65, 0.3, 0.95),
            release_conf: hold_env("VIQ_HOLD_RELEASE", 0.45, 0.1, 0.9),
            release_rows: ((release_ms / 80.0).round() as usize).max(1),
            max_hold_rows: ((max_s / 0.08).round() as usize).max(1),
            gate_frac: 0.5,
        }
    }
}

struct HoldTrack {
    streak: usize,
}

struct ActiveHold {
    cmd: usize,
    since_row: usize,
    last_match_row: usize,
}

pub(super) struct HoldEdge {
    pub(super) cmd: usize,
    pub(super) down: bool,
    pub(super) score: f64,
    pub(super) t: usize,
    pub(super) reason: &'static str,
}

pub(super) struct HoldState {
    pub(super) p: HoldParams,
    tracks: Vec<HoldTrack>,
    active: Option<ActiveHold>,
    pending_open: Option<(usize, f64)>,
    events: Vec<HoldEdge>,
}

impl HoldState {
    pub(super) fn new(n_cmds: usize) -> Self {
        Self {
            p: HoldParams::default(),
            tracks: (0..n_cmds).map(|_| HoldTrack { streak: 0 }).collect(),
            active: None,
            pending_open: None,
            events: Vec::new(),
        }
    }

    pub(super) fn win_rows(&self) -> usize {
        self.p.win_rows
    }

    pub(super) fn reset(&mut self) {
        for t in &mut self.tracks {
            t.streak = 0;
        }
        self.active = None;
        self.pending_open = None;
        self.events.clear();
    }

    pub(super) fn begin_row(&mut self) {
        self.pending_open = None;
    }

    pub(super) fn step(&mut self, ci: usize, g: usize, cos: f64, gate: f64) {
        let valid = cos > INVALID + 1.0;
        if hold_debug_on() {
            eprintln!(
                "[hold-row] g={g} cmd={ci} cos={cos:.3} gate={gate:.2} active={:?}",
                self.active.as_ref().map(|a| a.cmd)
            );
        }
        if let Some(a) = self.active.as_mut() {
            if a.cmd != ci {
                return;
            }
            let keep = valid && gate >= self.p.gate_frac && cos >= self.p.release_conf;
            if keep {
                a.last_match_row = g;
            }
            let silent = g.saturating_sub(a.last_match_row) >= self.p.release_rows;
            let timeout = g.saturating_sub(a.since_row) >= self.p.max_hold_rows;
            if silent || timeout {
                let cmd = a.cmd;
                let reason = if timeout { "max_hold" } else { "silence" };
                self.active = None;
                self.events.push(HoldEdge {
                    cmd,
                    down: false,
                    score: cos,
                    t: g * 8,
                    reason,
                });
                self.tracks[cmd].streak = 0;
            }
            return;
        }
        let Some(track) = self.tracks.get_mut(ci) else {
            return;
        };
        if !valid || gate < self.p.gate_frac || cos < self.p.trigger_conf {
            track.streak = 0;
            return;
        }
        track.streak += 1;
        if track.streak >= self.p.confirm_rows
            && self.pending_open.map_or(true, |(_, best)| cos > best)
        {
            self.pending_open = Some((ci, cos));
        }
    }

    pub(super) fn row_end(&mut self, g: usize) {
        if self.active.is_some() {
            return;
        }
        let Some((cmd, score)) = self.pending_open.take() else {
            return;
        };
        self.active = Some(ActiveHold {
            cmd,
            since_row: g,
            last_match_row: g,
        });
        for t in &mut self.tracks {
            t.streak = 0;
        }
        self.events.push(HoldEdge {
            cmd,
            down: true,
            score,
            t: g * 8,
            reason: "trigger",
        });
        if hold_debug_on() {
            eprintln!("[hold] open cmd={cmd} g={g} score={score:.3}");
        }
    }

    pub(super) fn force_release(&mut self, reason: &'static str) {
        if let Some(a) = self.active.take() {
            self.events.push(HoldEdge {
                cmd: a.cmd,
                down: false,
                score: 0.0,
                t: a.last_match_row * 8,
                reason,
            });
            if hold_debug_on() {
                eprintln!("[hold] release cmd={} ({reason})", a.cmd);
            }
        }
        for t in &mut self.tracks {
            t.streak = 0;
        }
        self.pending_open = None;
    }

    pub(super) fn take_events(&mut self) -> Vec<HoldEdge> {
        std::mem::take(&mut self.events)
    }
}
