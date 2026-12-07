use super::align::St8Accum;
use super::counter::{
    HoldRule, LIVE_Q_WINDOW_FRAMES, LiveCounter, RollingQuantile, SosForward,
    smooth_window_bounds,
};
use super::hold::HoldState;
use super::identity::{
    Accepted, AlignScratch, CloseResult, MultiDecision, NucObs, RowDecision, RowHit, RowObs,
    RowScratch, command_ref, command_ref_count, cosine_f32, emit_with_refractory, judge_multi,
    judge_multi_close, judge_multi_close_with_lane, judge_multi_longer, judge_multi_with_lane,
    judge_rows, max_position_cos, pooled_cos, row_hopeless, window_embedding,
};
use super::kernels::{
    burst_start_causal, l2_normalize, median_of, percentile_sorted, round_half_even,
};
use super::types::Route;
use super::{
    Engine, INVALID, NucleiMode, NucleiParams, NucleiTemplates, diag_ident_on, nuclei_diag_on,
};

impl Engine {
    /// Live causal advance (streaming + nuclei only): incremental plateau rows (curves, gating, floor and mask are all
    /// computable row by row) -> burst opening (plateau start, expanded back by energy) -> envelope counter (rolling Q99 + valley
    /// confirmation, emitting as soon as the peak distance is exceeded) -> per-nucleus identity -> accepted. final_flush=true (finish) appends the tail rows and forces the burst closed.
    pub(super) fn advance_nuclei_live(&mut self, final_flush: bool) {
        let Some(nuc) = self.nuc.as_mut() else { return };
        let live = match &mut nuc.mode {
            NucleiMode::Live(live) => live,
            NucleiMode::Offline(_) => return,
        };
        let act = &self.front.act_frames; // Disjoint field borrow with respect to nuc
        live.sync_last_act(act, self.front.act_base);
        if final_flush {
            nuc.st8.finish();
        }
        let inp = LiveInputs {
            p: &nuc.p,
            templates: &nuc.templates,
            st8: &nuc.st8,
            act,
            act_base: self.front.act_base,
            cmds: &self.cmds,
        };
        live.advance_plateau_rows(&inp, &nuc.single_durs, final_flush);
        let mut new_nuclei = live.feed_burst_counter();
        // Burst close: all runs closed + activity silent for > 0.3 s (or finish / 2-stall timeout) -> emit pending candidates plus single-character duration evidence
        new_nuclei.extend(live.close_burst_if_ready(&nuc.p, &mut nuc.single_durs, final_flush));
        // -- 3) per-nucleus identity (centred-window raw cosine argmax across all commands; same as offline finish_nuclei) --
        // Nuclei whose window tail rows are not flushed are held first (judged only once g1 <= flushed rows; finish forces it),
        // keeping the identity window as long as replay's -- otherwise pooled_cos returns −1 on an empty window and argmax degenerates to cmd0.
        let mut sink = LiveSink {
            accepted: &mut self.accepted,
            rejected: &mut self.rejected,
            refr_until_pf: &mut nuc.refr_until_pf,
        };
        // Row lane runs first: a completed longer command must be able to clear a held single
        // before the nucleus lane can release it.
        live.flush_rows(&inp, &mut sink, final_flush);
        live.judge_identities(&inp, &mut sink, new_nuclei, final_flush);
        // Emit complete multi-syllable words and release held single-syllable hits; on burst
        // close this also runs the fallback.
        live.flush_multi(&inp, &mut sink, final_flush);
    }
}

/// Same-command adaptive merge hole (rows): effective once the rolling median character length has >= 2 samples
/// (same rule as the offline slow path).
fn merge_hole_rows(p: &NucleiParams, single_durs: &[f64]) -> usize {
    let gap = median_of(single_durs)
        .filter(|_| single_durs.len() >= 2)
        .map(|m| m.max(p.merge_gap_sec))
        .unwrap_or(p.merge_gap_sec);
    (gap / 0.08).floor() as usize
}

/// Activity fraction over the last `rows` plateau rows ending at g. Re-base after head trimming: absolute frame number ->
/// relative index (the trim base is always <= the gating window's left edge 8×(g+1−rows), so this cannot go out of bounds).
fn window_gate(act: &[bool], act_base: usize, g: usize, rows: usize) -> f64 {
    let mut s = 0.0f64;
    for j in (g + 1 - rows)..(g + 1) {
        for f in (8 * j)..(8 * j + 8) {
            if act.get(f.saturating_sub(act_base)).copied().unwrap_or(false) {
                s += 1.0;
            }
        }
    }
    s / (8 * rows) as f64
}

/// Whole-word gate: pooled cosine over the word span (first nucleus' window start to the last
/// nucleus' window end) against the command's whole-word centroid, i.e. global vs global.
/// `None` when the row window is no longer buffered, so a missing window never rejects a hit.
fn word_gate(inp: &LiveInputs<'_>, start_pf: usize, end_pf: usize, cmd: usize) -> Option<f64> {
    let t = inp.templates.per_cmd.get(cmd)?;
    let g0 = round_half_even((start_pf as f64 * 0.01 - inp.p.ident_back_sec - 0.04) / 0.08).max(0)
        as usize;
    let g1 = round_half_even((end_pf as f64 * 0.01 + inp.p.ident_fwd_sec - 0.04) / 0.08).max(0)
        as usize
        + 1;
    let hb = inp.st8.head_base;
    if g0 < hb || g1 > inp.st8.abs_len() {
        return None;
    }
    Some(pooled_cos(
        &inp.st8.cs,
        g0 - hb,
        g1 - hb,
        &t.centroid,
    ))
}

/// A nucleus queued for identity. The counter's peak height is dropped at this boundary because
/// identity uses encoder rows, not envelope amplitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PendingNucleus {
    /// Envelope peak frame in 10 ms units -- the identity window is centred here
    pub(super) peak_frame: usize,
    /// Burst sequence number (the grouping id: belongs to the current or the just-closed burst)
    pub(super) burst_seq: u64,
}

/// Single-command plateau runs (incremental regions_from_mask + same-command adaptive merge)
#[derive(Clone, Default)]
pub(super) struct RunState {
    pub(super) open: Option<(usize, usize)>, // (start, last_true) absolute rows
    pub(super) hole: usize,
    pub(super) prev: Option<(usize, usize)>, // Closed segment (a,b) (b half-open; short segments are dropped, merged ones take the union)
}

pub(super) fn run_update(r: &mut RunState, g: usize, mask: bool, max_hole: usize, min_rows: usize) {
    if mask {
        match r.open.as_mut() {
            Some(o) => o.1 = g,
            None => {
                let merged = matches!(r.prev, Some(p) if g.saturating_sub(p.1) <= max_hole);
                let start = if merged { r.prev.unwrap().0 } else { g };
                r.open = Some((start, g));
                if merged {
                    r.prev = None;
                }
            }
        }
        r.hole = 0;
    } else if r.open.is_some() {
        r.hole += 1;
        if r.hole > max_hole {
            let (a, b) = r.open.take().unwrap();
            if b + 1 - a >= min_rows {
                r.prev = Some((a, b + 1));
            }
        }
    }
}

/// Read-only inputs of one live advance (parameters, templates, rows, activity and command names).
/// `st8` is `&` on purpose: `finish()`/`trim_head()` only run outside this borrow.
struct LiveInputs<'a> {
    p: &'a NucleiParams,
    templates: &'a NucleiTemplates,
    st8: &'a St8Accum,
    act: &'a [bool],
    act_base: usize,
    cmds: &'a [String],
}

/// Floor update coefficients, derived once per advance.
#[derive(Clone, Copy)]
struct FloorCoef {
    a_up: f64,
    a_dn: f64,
}

impl FloorCoef {
    fn from_params(p: &NucleiParams) -> Self {
        let a_up = 1.0 - (-1.0 / p.tau_rows.max(1.0)).exp();
        FloorCoef {
            a_up,
            a_dn: (a_up * (1.0 - p.floor_p) / p.floor_p.max(1e-6)).min(1.0),
        }
    }
}

/// Mutable outputs shared by the identity and multi-lane phases (everything else is read-only or lives in LiveNuclei).
struct LiveSink<'a> {
    accepted: &'a mut Vec<Accepted>,
    rejected: &'a mut u64,
    refr_until_pf: &'a mut usize,
}

/// A single-syllable hit held while `single_wait` gives a longer command a look-ahead.
#[derive(Debug, Clone, Copy)]
struct HeldSingle {
    obs_idx: usize,
    pf: usize,
    cmd: usize,
    score: f64,
    start: f32,
    end: f32,
    /// Envelope frame when the hold started, so `single_wait_frames` counts from the decision,
    /// not from the nucleus peak (identity runs after the window tail is flushed).
    since: usize,
}

/// Per-burst multi-nucleus state. Cleared when the burst changes.
#[derive(Default)]
struct MultiState {
    burst_seq: u64,
    obs: Vec<NucObs>,
    /// First nucleus not yet consumed by an emission.
    seg_start: usize,
    held: Option<HeldSingle>,
    /// Highest 10 ms frame already consumed by the row lane; later nuclei inside it are dropped.
    consumed_until_pf: usize,
}

impl MultiState {
    fn reset(&mut self, burst_seq: u64) {
        self.burst_seq = burst_seq;
        self.obs.clear();
        self.seg_start = 0;
        self.held = None;
        self.consumed_until_pf = 0;
    }
}

/// Multi-syllable row-stream lane (design §15): every 80 ms row of the open burst.
#[derive(Default)]
struct RowLaneState {
    burst_seq: u64,
    obs: Vec<RowObs>,
    /// First row not yet consumed by an emission.
    seg_start: usize,
    /// Absolute row index the lane starts at (`LiveBurst.a10 / 8`).
    anchor_g: usize,
    /// Next absolute row to push into `obs`.
    pushed_next: usize,
    /// Observation count at the last evaluation, so an advance without new rows is free.
    eval_len: usize,
    scratch: RowScratch,
}

impl RowLaneState {
    fn reset(&mut self, burst_seq: u64, anchor_g: usize) {
        self.burst_seq = burst_seq;
        self.obs.clear();
        self.seg_start = 0;
        self.anchor_g = anchor_g;
        self.pushed_next = anchor_g;
        self.eval_len = 0;
    }

    /// Skip every row that ends at or before `sec` (a nucleus-lane emission consumed it).
    fn advance_past_time(&mut self, sec: f32) {
        while self.seg_start < self.obs.len() && self.obs[self.seg_start].end <= sec + 1e-4 {
            self.seg_start += 1;
        }
    }
}

/// Live causal path state (advances only when streaming=true; the offline full path never touches it)
pub(super) struct LiveNuclei {
    pub(super) sos: SosForward,
    pub(super) acc: f32,
    pub(super) acc_raw: f32,
    pub(super) acc_n: usize,
    pub(super) env: Vec<f64>, // 300-900 Hz dB envelope ring; absolute frame numbers start at env_base (10 ms grid, same as act_frames)
    pub(super) raw_env: Vec<f64>, // Full-band 10 ms dB envelope ring, same frame numbers as env
    pub(super) env_base: usize,
    pub(super) last_act_frame: usize,
    /// Absolute frame cursor for syncing `last_act_frame` from the gated front-end activity.
    last_act_scan: usize,
    pub(super) noise_floor: Option<f64>,
    pub(super) st8_seen: usize, // Rows already pushed through plateau handling (= the st8.rows consumption cursor)
    floor_q: Vec<Option<f64>>,  // [cmd] incremental floor state
    floor_last: Vec<Option<f64>>, // [cmd] last valid floor (the silence-decay target)
    runs: Vec<RunState>,        // [cmd] plateau runs
    pub(super) burst: Option<LiveBurst>,
    sess_q: RollingQuantile, // Session-level nucleus-count quantile (persists across bursts; moved into the counter on open, back on close)
    consumed_watermark: usize, // Highest frame consumed by a closed burst (the lower bound for a new burst's back-expansion --
    // Guards against activity-frame noise pushing the back-expansion out of bounds and re-consuming an already counted region of the previous burst)
    /// Emitted nuclei awaiting identity, judged in order once their window tail is flushed.
    pub(super) pending_ident: Vec<PendingNucleus>,
    pub(super) burst_seq: u64, // Opened-burst counter (the grouping id used by pending_ident and multi state)
    multi: MultiState,
    row_lane: RowLaneState,
    diag: Vec<(usize, usize, usize, f64)>, // (peak frame, emit frame, cmd_idx, cos)
    routes: Vec<Route>,
    pub(super) hold: HoldState,
    /// Raw-envelope frames from high-confidence accepted hits as `(absolute frame, dB)`; drives the
    /// speech-relative gate. Aged out by wall time, not by hit count: a count-only window would keep
    /// one loud session's reference for hours at a low hit rate.
    speech_q: std::collections::VecDeque<(usize, f64)>,
    /// Absolute frames of the hits that seeded `speech_q` (one entry per hit, aged out alongside it).
    speech_hits: std::collections::VecDeque<usize>,
}

/// Wall-time age limit for the speech reference (10 ms frames): 5 min. A hit older than this stops
/// contributing, so a single loud session cannot pin the gate high indefinitely.
const SPEECH_REF_MAX_AGE_FRAMES: usize = 30_000;
/// Hard cap on retained speech frames, independent of age (bounds memory for very dense speech).
const SPEECH_REF_MAX_FRAMES: usize = 6000;
/// Only hits at least this far above min_conf seed the speech reference.
const SPEECH_REF_SCORE_MARGIN: f64 = 0.05;
/// The speech reference must see at least this many hits before it can raise the gate.
const SPEECH_REF_MIN_HITS: usize = 2;

pub(super) struct LiveBurst {
    pub(super) counter: LiveCounter,
    pub(super) a10: usize,
    pub(super) counted_upto: usize,
    pub(super) n_nuclei: usize,
    pub(super) seq: u64, // Group sequence number (= LiveNuclei::burst_seq at open time)
}

impl LiveNuclei {
    pub(super) fn new(n_cmds: usize) -> Self {
        LiveNuclei {
            sos: SosForward::new(),
            acc: 0.0,
            acc_raw: 0.0,
            acc_n: 0,
            env: Vec::new(),
            raw_env: Vec::new(),
            env_base: 0,
            last_act_frame: 0,
            last_act_scan: 0,
            noise_floor: None,
            st8_seen: 0,
            floor_q: vec![None; n_cmds],
            floor_last: vec![None; n_cmds],
            runs: vec![RunState::default(); n_cmds],
            burst: None,
            sess_q: RollingQuantile::new(LIVE_Q_WINDOW_FRAMES),
            consumed_watermark: 0,
            pending_ident: Vec::new(),
            burst_seq: 0,
            multi: MultiState::default(),
            row_lane: RowLaneState::default(),
            diag: Vec::new(),
            routes: vec![Route::Nuclei; n_cmds],
            hold: HoldState::new(n_cmds),
            speech_q: std::collections::VecDeque::new(),
            speech_hits: std::collections::VecDeque::new(),
        }
    }

    pub(super) fn set_routes(&mut self, routes: &[Route]) {
        self.routes = routes.to_vec();
        self.hold.reset();
    }

    /// Sync the last active frame from the gated front-end activity, the same source burst opening uses.
    pub(super) fn sync_last_act(&mut self, act: &[bool], act_base: usize) {
        let end = act_base + act.len();
        let start = self.last_act_scan.max(act_base);
        for f in start..end {
            if act.get(f - act_base).copied().unwrap_or(false) {
                self.last_act_frame = f;
            }
        }
        self.last_act_scan = end;
    }

    /// Speech reference from recent high-confidence accepted hits (raw P95), once enough hits exist.
    /// `now` is the current absolute 10 ms frame; hits older than [`SPEECH_REF_MAX_AGE_FRAMES`] are
    /// dropped first, so the reference decays back to the noise-floor branch when the user goes quiet.
    pub(super) fn speech_ref(&mut self, now: usize) -> Option<f64> {
        self.age_speech_ref(now);
        (self.speech_hits.len() >= SPEECH_REF_MIN_HITS).then(|| {
            let mut sorted: Vec<f64> = self.speech_q.iter().map(|e| e.1).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            percentile_sorted(&sorted, 95.0)
        })
    }

    /// Drop speech-reference frames and hits that fell outside the age window or the frame cap.
    /// Entries are appended in frame order, so the expired prefix is always at the front.
    fn age_speech_ref(&mut self, now: usize) {
        while let Some(&(f, _)) = self.speech_q.front() {
            if now.saturating_sub(f) > SPEECH_REF_MAX_AGE_FRAMES {
                self.speech_q.pop_front();
            } else {
                break;
            }
        }
        while let Some(&f) = self.speech_hits.front() {
            if now.saturating_sub(f) > SPEECH_REF_MAX_AGE_FRAMES {
                self.speech_hits.pop_front();
            } else {
                break;
            }
        }
        while self.speech_q.len() > SPEECH_REF_MAX_FRAMES {
            self.speech_q.pop_front();
        }
    }

    /// Seed the speech reference with the 80 ms of raw envelope around an accepted hit's first
    /// nucleus. `peak_frame` is that nucleus' 10 ms frame, taken directly from the observation
    /// rather than re-derived from `start_sec` (whose `-0.04` offset would silently shift the span
    /// if it ever changed).
    fn feed_speech_ref(&mut self, peak_frame: usize, score: f64, min_conf: f64) {
        if score < min_conf + SPEECH_REF_SCORE_MARGIN {
            return;
        }
        if self.raw_env.is_empty() {
            return;
        }
        let lo = peak_frame.saturating_sub(4).max(self.env_base);
        let hi = (peak_frame + 4).min(self.env_base + self.raw_env.len() - 1);
        if lo > hi {
            return;
        }
        for (f, &x) in (lo..=hi).zip(&self.raw_env[lo - self.env_base..=hi - self.env_base]) {
            self.speech_q.push_back((f, x));
        }
        self.speech_hits.push_back(peak_frame);
    }

    /// Phase 1: newly available plateau rows -> curves / gating / floor / mask -> single-command runs -> burst opening;
    /// `final_flush` also releases any held hold-path row.
    fn advance_plateau_rows(
        &mut self,
        inp: &LiveInputs<'_>,
        single_durs: &[f64],
        final_flush: bool,
    ) {
        let coef = FloorCoef::from_params(inp.p);
        let min_rows = ((inp.p.min_plateau_sec / 0.08).ceil() as usize).max(2);
        // -- 1) new rows -> curves / gating / floor / mask -> runs -> burst opening --
        while self.st8_seen < inp.st8.abs_len() {
            let g = self.st8_seen;
            // Re-base after head trimming: available absolute frames = act_base + act.len()
            if inp.act_base + inp.act.len() < 8 * (g + 1) {
                break; // Activity frames not ready yet (they advance before mel, so this does not happen in practice)
            }
            self.st8_seen += 1;
            // Same-command adaptive merge hole (rows), recomputed per row because single_durs changes on burst close
            let max_hole = merge_hole_rows(inp.p, single_durs);
            self.hold.begin_row();
            for ci in 0..inp.templates.per_cmd.len() {
                if self.routes.get(ci).copied() == Some(Route::Hold) {
                    self.advance_hold_row(inp, ci, g);
                    continue;
                }
                let mask = self.advance_curve_row(inp, coef, ci, g);
                run_update(&mut self.runs[ci], g, mask, max_hole, min_rows);
            }
            self.hold.row_end(g);
            // Burst opening: any command run reaches the minimum plateau duration (opening lags by one row so short runs never form a burst)
            if self.burst.is_none() {
                self.try_open_burst(inp, min_rows);
            }
            if inp.p.row_dtw {
                self.sync_rows(inp);
            }
        }
        if final_flush {
            self.hold.force_release("finish");
        }
    }

    /// Curve-path row: cosine / gate / floor / mask for one command; returns this row's plateau mask.
    fn advance_curve_row(
        &mut self,
        inp: &LiveInputs<'_>,
        coef: FloorCoef,
        ci: usize,
        g: usize,
    ) -> bool {
        let w = inp.p.curve_win_rows;
        let (mask, _cosv) = if g + 1 < w {
            (false, INVALID)
        } else {
            let hb = inp.st8.head_base;
            // Multi-syllable commands cannot reach min_conf against their whole-word centroid
            // from one syllable; use the highest per-position reference instead. A single
            // command has exactly one reference, so this is bit-identical to the old value.
            let cosv = max_position_cos(
                &inp.st8.cs,
                (g + 1 - w).saturating_sub(hb),
                (g + 1) - hb,
                &inp.templates.per_cmd[ci],
            );
            let gate = window_gate(inp.act, inp.act_base, g, w);
            let valid = gate >= inp.p.gate_frac;
            // Floor increment (step-equivalent to floor_track_nuclei: valid-frame updates and silence decay)
            let q = self.update_floor(inp.p, coef, ci, cosv, valid);
            let fl = q.unwrap_or(0.0);
            let vmask = valid && cosv > fl + inp.p.delta_plateau && cosv >= inp.p.min_conf;
            if nuclei_diag_on() {
                eprintln!(
                    "[nlive-row] g={g} cmd={ci} cos={cosv:.4} gate={gate:.3} valid={valid} floor={fl:.4} mask={vmask}"
                );
            }
            (vmask, cosv)
        };
        mask
    }

    /// Plateau floor increment (step-equivalent to floor_track_nuclei: valid-frame updates and silence decay);
    /// returns the new floor for this command.
    fn update_floor(
        &mut self,
        p: &NucleiParams,
        coef: FloorCoef,
        ci: usize,
        x: f64,
        valid: bool,
    ) -> Option<f64> {
        let q = if valid {
            let v = match self.floor_q[ci] {
                None => x - p.delta_plateau,
                Some(qv) => {
                    let a = if x >= qv { coef.a_up } else { coef.a_dn };
                    qv + a * (x - qv)
                }
            };
            self.floor_last[ci] = Some(v);
            Some(v)
        } else {
            self.floor_q[ci].map(|qv| {
                let target = self.floor_last[ci].unwrap_or(qv) - p.sil_drop;
                qv + p.a_sil * (target - qv)
            })
        };
        self.floor_q[ci] = q;
        q
    }

    /// Hold-path row: sustained-hold matcher step for one command once its window is filled.
    fn advance_hold_row(&mut self, inp: &LiveInputs<'_>, ci: usize, g: usize) {
        let hw = self.hold.win_rows();
        if g + 1 >= hw {
            let hb = inp.st8.head_base;
            let cosv = pooled_cos(
                &inp.st8.cs,
                (g + 1 - hw).saturating_sub(hb),
                (g + 1) - hb,
                &inp.templates.per_cmd[ci].centroid,
            );
            let gate = window_gate(inp.act, inp.act_base, g, hw);
            self.hold.step(ci, g, cosv, gate);
        }
    }

    /// Burst opening: the first command run that reaches the minimum plateau duration starts a burst.
    fn try_open_burst(&mut self, inp: &LiveInputs<'_>, min_rows: usize) {
        // Copy the candidate out first (runs are in command order, so this matches the first-hit scan) before mutating the burst state.
        let Some((a, b)) = self
            .runs
            .iter()
            .find_map(|r| r.open.filter(|&(a, b)| b - a + 1 >= min_rows))
        else {
            return;
        };
        // Re-base after head trimming: convert the burst start walk-back to a relative index
        // and add the base back to restore the absolute frame number (an out-of-range walk-back is clamped to the trim base, and
        // the actual counting start is further clamped by the envelope ring's env_base, so the semantics are unchanged)
        let a10 = burst_start_causal(
            inp.act,
            (a * 8).saturating_sub(inp.act_base),
            inp.p.burst_gap_frames,
        ) + inp.act_base;
        let diag = nuclei_diag_on();
        if diag {
            eprintln!("[nlive] burst open a10={a10} (row {a}/{b})", a = a, b = b);
        }
        let mut ctr = LiveCounter::new(
            inp.p.valley_db,
            2.0,
            inp.p.min_dist_frames,
            inp.p.thr_q,
            inp.p.rel_db,
            diag,
        );
        // 2) Counter stall-release parameters (see the NucleiParams comment)
        ctr.absorb_max_frames = inp.p.absorb_max_frames;
        ctr.start();
        // Session-level quantiles move into the counter with the burst (and back out on close); nucleus peak prominence takes over the configured value
        ctr.sess_q = std::mem::take(&mut self.sess_q);
        if inp.p.hold_frames > 0 {
            ctr.hold = Some(HoldRule {
                frames: inp.p.hold_frames,
                sup_db: inp.p.sup_db,
                max_depth: inp.p.hold_max_depth,
            });
        }
        let start = a10.max(self.consumed_watermark);
        self.burst_seq = self.burst_seq.wrapping_add(1);
        let bseq = self.burst_seq;
        self.burst = Some(LiveBurst {
            counter: ctr,
            a10: start,
            counted_upto: start,
            n_nuclei: 0,
            seq: bseq,
        });
    }

    /// Earliest absolute row the live path still needs: the row lane's anchor while a burst is open
    /// (or its first unconsumed row). `housekeeping` must not trim past it.
    pub(super) fn row_keep_row(&self) -> Option<usize> {
        if self.row_lane.obs.is_empty() {
            return self.burst.as_ref().map(|b| b.a10 / 8);
        }
        let idx = self.row_lane.seg_start.min(self.row_lane.obs.len() - 1);
        Some(self.row_lane.obs[idx].g)
    }

    /// Push every newly available 80 ms row of the open burst into the row lane. The lane starts at
    /// `LiveBurst.a10 / 8` (the stored, watermark-clamped value) and rows before it are not kept.
    fn sync_rows(&mut self, inp: &LiveInputs<'_>) {
        let Some((seq, anchor)) = self.burst.as_ref().map(|b| (b.seq, b.a10 / 8)) else {
            return;
        };
        if self.row_lane.burst_seq != seq || self.row_lane.obs.is_empty() {
            self.row_lane.reset(seq, anchor);
        }
        let hb = inp.st8.head_base;
        while self.row_lane.pushed_next < self.st8_seen {
            let g = self.row_lane.pushed_next;
            self.row_lane.pushed_next += 1;
            let i = g.saturating_sub(hb);
            if i + 1 >= inp.st8.cs.len() {
                return;
            }
            let mut emb: Vec<f32> = inp.st8.cs[i + 1]
                .iter()
                .zip(&inp.st8.cs[i])
                .map(|(hi, lo)| (*hi - *lo) as f32)
                .collect();
            l2_normalize(&mut emb);
            self.row_lane.obs.push(RowObs {
                g,
                emb,
                pf: g * 8 + 4,
                start: 0.08 * g as f32,
                end: 0.08 * (g + 1) as f32,
            });
        }
    }

    /// Decide and emit the row lane for the current segment (design §15.4).
    fn flush_rows(&mut self, inp: &LiveInputs<'_>, sink: &mut LiveSink<'_>, final_flush: bool) {
        if !inp.p.row_dtw || self.row_lane.obs.is_empty() {
            return;
        }
        let open = self.burst.as_ref().map(|b| b.seq);
        let closed = final_flush || open != Some(self.row_lane.burst_seq);
        if !closed && self.row_lane.eval_len == self.row_lane.obs.len() {
            return;
        }
        self.row_lane.eval_len = self.row_lane.obs.len();
        let seg_floor = (inp.p.min_conf - 0.15).max(0.0);
        let lane_b: Vec<bool> = inp
            .templates
            .per_cmd
            .iter()
            .map(|t| !(t.phrase_len < 2 || t.force_single))
            .collect();
        let max_m = inp
            .templates
            .per_cmd
            .iter()
            .enumerate()
            .filter(|(ci, _)| lane_b[*ci])
            .flat_map(|(_, t)| t.rows.iter().map(Vec::len))
            .max()
            .unwrap_or(0);
        loop {
            if self.row_lane.seg_start >= self.row_lane.obs.len() {
                break;
            }
            match judge_rows(
                &self.row_lane.obs,
                self.row_lane.seg_start,
                &inp.templates.per_cmd,
                &lane_b,
                inp.p.min_conf,
                seg_floor,
                &mut self.row_lane.scratch,
            ) {
                RowDecision::Complete(hit) => self.emit_row_hit(hit, inp, sink),
                RowDecision::Reject(consume) => {
                    self.row_lane.seg_start = (consume + 1).max(self.row_lane.seg_start + 1);
                }
                RowDecision::Wait => {
                    if row_hopeless(self.row_lane.obs.len() - self.row_lane.seg_start, max_m) {
                        self.row_lane.seg_start += 1;
                        continue;
                    }
                    break;
                }
            }
        }
        if closed {
            self.row_lane.reset(0, 0);
        }
    }

    fn emit_row_hit(&mut self, hit: RowHit, inp: &LiveInputs<'_>, sink: &mut LiveSink<'_>) {
        // Rows absorbed before the first diagonal are still part of this word attempt; a held
        // single inside them belongs to the same span.
        let seg0_start = self.row_lane.obs[self.row_lane.seg_start].start;
        let o0 = &self.row_lane.obs[hit.start_idx];
        let o1 = &self.row_lane.obs[hit.end_idx];
        let (g0, g1) = (o0.g, o1.g);
        let (start, end, peak_frame, score) = (o0.start, o1.end, o1.pf, hit.score);
        let first_pf = o0.pf;
        if nuclei_diag_on() {
            eprintln!(
                "[nlive-rdtw] {} rows {}-{} ({:.2}-{:.2}s) diag={} score={:.4}",
                inp.cmds.get(hit.cmd).map(String::as_str).unwrap_or("?"),
                g0,
                g1,
                start,
                end,
                hit.diag,
                score
            );
        }
        let a = Accepted {
            score,
            peak_frame,
            cmd: hit.cmd,
            start_sec: start,
            end_sec: end,
        };
        let emitted = emit_with_refractory(a, sink.accepted, inp.p.refr_pf, sink.refr_until_pf);
        if emitted {
            self.feed_speech_ref(first_pf, score, inp.p.min_conf);
        }
        self.row_lane.seg_start = hit.end_idx + 1;
        self.multi.consumed_until_pf = self.multi.consumed_until_pf.max(peak_frame);
        while self.multi.seg_start < self.multi.obs.len()
            && self.multi.obs[self.multi.seg_start].pf <= self.multi.consumed_until_pf
        {
            self.multi.seg_start += 1;
        }
        if let Some(h) = self.multi.held {
            let t = h.pf as f32 * 0.01;
            if t >= seg0_start - 1e-4 && t <= end + 1e-4 {
                self.multi.held = None;
            }
        }
    }

    /// Feed every newly available envelope frame through the open burst's counter; returns nuclei
    /// tagged with their originating burst so later phases cannot confuse a closed burst with a new one.
    /// Does not trim `env`, so the caller can recompute `env_base + env.len()` after this for the same value.
    fn feed_burst_counter(&mut self) -> Vec<PendingNucleus> {
        let env_end = self.env_base + self.env.len();
        let mut new_nuclei: Vec<PendingNucleus> = Vec::new();
        if let Some(bst) = self.burst.as_mut() {
            let lo = bst.a10.max(self.env_base);
            if bst.counted_upto < lo {
                bst.counted_upto = lo;
            }
            while bst.counted_upto + 2 <= env_end.saturating_sub(1) {
                let i = bst.counted_upto;
                let (a, b) = smooth_window_bounds(i, self.env_base);
                let x = self.env[a - self.env_base..=b - self.env_base]
                    .iter()
                    .sum::<f64>()
                    / ((b - a + 1) as f64);
                bst.counted_upto += 1;
                bst.counter.feed(i, x);
                let burst_seq = bst.seq;
                new_nuclei.extend(bst.counter.emitted.drain(..).map(|n| PendingNucleus {
                    peak_frame: n.frame,
                    burst_seq,
                }));
            }
            bst.n_nuclei += new_nuclei.len();
        }
        new_nuclei
    }

    /// Close the open burst when every run is closed and activity has been silent for > 0.3 s (or finish /
    /// burst_max_frames timeout); returns the candidates flushed at close plus single-character duration evidence.
    fn close_burst_if_ready(
        &mut self,
        p: &NucleiParams,
        single_durs: &mut Vec<f64>,
        final_flush: bool,
    ) -> Vec<PendingNucleus> {
        let env_end = self.env_base + self.env.len();
        let any_open = self.runs.iter().any(|r| r.open.is_some());
        let burst_expired = self.burst.as_ref().map_or(false, |b| {
            p.burst_max_frames > 0 && env_end >= 31 && env_end - 1 >= b.a10 + p.burst_max_frames
        });
        let close_now = if self.burst.is_some() {
            if burst_expired {
                true
            } else {
                !any_open && {
                    let quiet =
                        env_end >= 31 && self.last_act_frame + p.burst_gap_frames < env_end - 1;
                    final_flush || quiet
                }
            }
        } else {
            false
        };
        if !close_now {
            return Vec::new();
        }
        let mut bst = self.burst.take().unwrap();
        if nuclei_diag_on() {
            eprintln!(
                "[nlive] burst close a10={} n={}{}",
                bst.a10,
                bst.n_nuclei,
                if burst_expired {
                    " (closed by timeout)"
                } else {
                    ""
                }
            );
        }
        self.consumed_watermark = self.consumed_watermark.max(bst.counted_upto);
        self.sess_q = std::mem::take(&mut bst.counter.sess_q); // Quantiles move back, persisting across bursts
        bst.counter.close();
        let burst_seq = bst.seq;
        let flushed = bst
            .counter
            .emitted
            .drain(..)
            .map(|n| PendingNucleus {
                peak_frame: n.frame,
                burst_seq,
            })
            .collect::<Vec<_>>();
        if bst.n_nuclei + flushed.len() == 1 && self.last_act_frame > bst.a10 {
            // Single-character plateau evidence (burst energy duration) -> rolling median (same source as the slow merge rule)
            single_durs.push((self.last_act_frame - bst.a10) as f64 * 0.01);
            if single_durs.len() > 24 {
                single_durs.remove(0);
            }
        }
        flushed
    }

    /// Per-nucleus identity observation. Every nucleus enters the multi-nucleus lane; the old
    /// whole-centroid pre-rejection is gone because a partial syllable is naturally below the
    /// whole-word centroid while still being the first character of a longer command.
    ///
    /// Nuclei are queued with the burst sequence number and judged in order; a nucleus whose
    /// window tail rows are not flushed yet is held (final_flush forces it).
    fn judge_identities(
        &mut self,
        inp: &LiveInputs<'_>,
        sink: &mut LiveSink<'_>,
        new_nuclei: Vec<PendingNucleus>,
        final_flush: bool,
    ) {
        self.pending_ident.extend(new_nuclei);
        if self.pending_ident.is_empty() {
            return;
        }
        let rows_flushed = inp.st8.abs_len();
        let hb = inp.st8.head_base;
        let mut ready_until = 0usize;
        for (k, p) in self.pending_ident.iter().enumerate() {
            let tau = p.peak_frame as f64 * 0.01;
            let g1 =
                round_half_even((tau + inp.p.ident_fwd_sec - 0.04) / 0.08).max(0) as usize + 1;
            if !final_flush && g1 > rows_flushed {
                break; // Preserve order: while the head is incomplete, everything waits
            }
            ready_until = k + 1;
        }
        let ready: Vec<PendingNucleus> = self.pending_ident.drain(..ready_until).collect();
        let emit_frame = (self.env_base + self.env.len()).saturating_sub(1);
        let dim = inp
            .templates
            .per_cmd
            .first()
            .map(|t| t.centroid.len())
            .unwrap_or(0);
        let diag_ident = diag_ident_on();
        for p in ready {
            let (pf, bseq) = (p.peak_frame, p.burst_seq);
            let tau = pf as f64 * 0.01;
            let g0 = round_half_even((tau - inp.p.ident_back_sec - 0.04) / 0.08).max(0) as usize;
            let mut g1 =
                round_half_even((tau + inp.p.ident_fwd_sec - 0.04) / 0.08).max(0) as usize + 1;
            if final_flush {
                g1 = g1.min(rows_flushed).max(g0 + 1); // Forced decision on a truncated window
            }
            let mut best = (-1.0f64, 0usize);
            let mut second = -1.0f64;
            for (ci, t) in inp.templates.per_cmd.iter().enumerate() {
                let c = pooled_cos(
                    &inp.st8.cs,
                    g0.saturating_sub(hb),
                    g1.saturating_sub(hb),
                    &t.centroid,
                );
                if c > best.0 {
                    second = best.0;
                    best = (c, ci);
                } else if c > second {
                    second = c;
                }
            }
            if diag_ident {
                eprintln!(
                    "[nlive-ident] pf={pf} bseq={bseq} nearest={cmd_i}({name}) best={best:.4} second={second:.4} (no pre-rejection)",
                    cmd_i = best.1,
                    name = inp.cmds.get(best.1).map(String::as_str).unwrap_or("?"),
                    best = best.0,
                    second = second,
                );
            }
            push_diag_capped(&mut self.diag, (pf, emit_frame, best.1, best.0));
            let emb = window_embedding(
                &inp.st8.cs,
                g0.saturating_sub(hb),
                g1.saturating_sub(hb),
                dim,
            )
            .unwrap_or_default();
            if diag_ident {
                eprintln!("[nlive-nuc] pf={pf} bseq={bseq}");
                for (ci, t) in inp.templates.per_cmd.iter().enumerate() {
                    for r in 0..command_ref_count(t) {
                        for (pos, c) in command_ref(t, r).iter().enumerate() {
                            eprintln!(
                                "[nlive-pos] pf={pf} cmd={ci}({name}) rec={r} pos={pos} cos={:.4}",
                                cosine_f32(&emb, c),
                                name = inp.cmds.get(ci).map(String::as_str).unwrap_or("?")
                            );
                        }
                    }
                }
            }
            if self.multi.burst_seq != bseq {
                self.flush_multi(inp, sink, true);
                self.multi.reset(bseq);
            }
            if self.multi.consumed_until_pf > 0 && pf <= self.multi.consumed_until_pf {
                continue; // Already covered by a row-lane emission
            }
            self.multi.obs.push(NucObs {
                pf,
                emb,
                start: (tau - 0.04) as f32,
                end: (tau + 0.04) as f32,
            });
            self.flush_multi(inp, sink, false);
        }
    }

    /// Decide and emit the multi-nucleus lane for the current burst.
    fn flush_multi(&mut self, inp: &LiveInputs<'_>, sink: &mut LiveSink<'_>, final_flush: bool) {
        if self.multi.obs.is_empty() {
            return;
        }
        let open = self.burst.as_ref().map(|b| b.seq);
        let closed = final_flush
            || (open != Some(self.multi.burst_seq)
                && !self
                    .pending_ident
                    .iter()
                    .any(|p| p.burst_seq == self.multi.burst_seq));
        if closed {
            self.close_multi(inp, sink);
            return;
        }
        let now = self.env_base + self.env.len();
        let weak_floor = (inp.p.min_conf - 0.15).max(0.0);
        let row_on = inp.p.row_dtw;
        // The row lane completes at the last template row, so the nucleus-lane early path has no
        // counterpart there; keep the switch inert instead of letting it alter lane A only.
        let early_emit = inp.p.early_emit && !row_on;
        let lane_a: Vec<bool> = inp
            .templates
            .per_cmd
            .iter()
            .map(|t| t.phrase_len < 2 || t.force_single)
            .collect();
        let gate = |s: usize, e: usize, c: usize| word_gate(inp, s, e, c);
        let mut scratch = AlignScratch::default();
        loop {
            if let Some(h) = self.multi.held {
                // The row lane runs before this each advance, so a longer command that fits the
                // hold was already evaluated and cleared it. The timer still bounds the wait.
                if now.saturating_sub(h.since) >= inp.p.single_wait_frames {
                    self.emit_held(h, inp, sink);
                    self.multi.seg_start = h.obs_idx + 1;
                    self.multi.held = None;
                    continue;
                }
                if !row_on {
                    if let MultiDecision::Complete(hit) | MultiDecision::Early(hit) =
                        judge_multi_longer(
                            &self.multi.obs,
                            self.multi.seg_start,
                            &inp.templates.per_cmd,
                            inp.p.min_conf,
                            weak_floor,
                            early_emit,
                            Some(&gate),
                            &mut scratch,
                        )
                    {
                        if hit.ref_len >= 2
                            && hit.start_idx <= h.obs_idx
                            && h.obs_idx <= hit.end_idx
                        {
                            self.emit_hit(hit, inp, sink);
                            self.multi.seg_start = hit.end_idx + 1;
                            self.multi.held = None;
                            continue;
                        }
                    }
                }
                break;
            }
            let decision = if row_on {
                judge_multi_with_lane(
                    &self.multi.obs,
                    self.multi.seg_start,
                    &inp.templates.per_cmd,
                    inp.p.min_conf,
                    weak_floor,
                    early_emit,
                    Some(&gate),
                    &lane_a,
                    &mut scratch,
                )
            } else {
                judge_multi(
                    &self.multi.obs,
                    self.multi.seg_start,
                    &inp.templates.per_cmd,
                    inp.p.min_conf,
                    weak_floor,
                    early_emit,
                    Some(&gate),
                    &mut scratch,
                )
            };
            match decision {
                MultiDecision::Complete(hit) => {
                    if hit.ref_len == 1 && hit.k == 1 && inp.p.single_wait {
                        self.multi.held = Some(HeldSingle {
                            obs_idx: hit.start_idx,
                            pf: self.multi.obs[hit.start_idx].pf,
                            cmd: hit.cmd,
                            score: hit.score,
                            start: self.multi.obs[hit.start_idx].start,
                            end: self.multi.obs[hit.start_idx].end,
                            since: now,
                        });
                        break;
                    }
                    self.emit_hit(hit, inp, sink);
                    self.multi.seg_start = hit.end_idx + 1;
                }
                MultiDecision::Early(hit) => {
                    self.emit_hit(hit, inp, sink);
                    self.multi.seg_start = hit.end_idx + 1;
                }
                MultiDecision::DropEarliest => {
                    self.multi.seg_start += 1;
                    if self.multi.seg_start >= self.multi.obs.len() {
                        break;
                    }
                }
                MultiDecision::Wait => break,
            }
        }
    }

    fn emit_hit(
        &mut self,
        hit: super::identity::WordHit,
        inp: &LiveInputs<'_>,
        sink: &mut LiveSink<'_>,
    ) {
        let o0 = &self.multi.obs[hit.start_idx];
        let o1 = &self.multi.obs[hit.end_idx];
        let anchor = &self.multi.obs[hit.match_idx];
        let (start, end, score, peak_frame) = (o0.start, o1.end, hit.score, anchor.pf);
        let first_pf = o0.pf;
        if nuclei_diag_on() {
            eprintln!(
                "[nlive-multi] {} start={:.2}s anchor={:.2}s k={} score={:.4}",
                inp.cmds.get(hit.cmd).map(String::as_str).unwrap_or("?"),
                start,
                peak_frame as f64 * 0.01,
                hit.k,
                score
            );
        }
        let a = Accepted {
            score,
            peak_frame,
            cmd: hit.cmd,
            start_sec: start,
            end_sec: end,
        };
        if emit_with_refractory(a, sink.accepted, inp.p.refr_pf, sink.refr_until_pf) {
            self.feed_speech_ref(first_pf, score, inp.p.min_conf);
        }
        if inp.p.row_dtw {
            self.row_lane.advance_past_time(end);
        }
    }

    fn emit_held(&mut self, h: HeldSingle, inp: &LiveInputs<'_>, sink: &mut LiveSink<'_>) {
        if nuclei_diag_on() {
            eprintln!(
                "[nlive-multi] held {} release pf={} score={:.4}",
                inp.cmds.get(h.cmd).map(String::as_str).unwrap_or("?"),
                h.pf,
                h.score
            );
        }
        let a = Accepted {
            score: h.score,
            peak_frame: h.pf,
            cmd: h.cmd,
            start_sec: h.start,
            end_sec: h.end,
        };
        if emit_with_refractory(a, sink.accepted, inp.p.refr_pf, sink.refr_until_pf) {
            self.feed_speech_ref(h.pf, h.score, inp.p.min_conf);
        }
        if inp.p.row_dtw {
            // The single won the hold: a row stream still tracking the same segment would emit the
            // longer command a moment later, so consume that segment instead of leaving it alive.
            let tracks_same = self.row_lane.seg_start < self.row_lane.obs.len()
                && self.row_lane.obs[self.row_lane.seg_start].start <= h.end + 1e-4;
            if tracks_same {
                self.row_lane.seg_start = self.row_lane.obs.len();
            } else {
                self.row_lane.advance_past_time(h.end);
            }
        }
    }

    fn close_multi(&mut self, inp: &LiveInputs<'_>, sink: &mut LiveSink<'_>) {
        if let Some(h) = self.multi.held.take() {
            self.emit_held(h, inp, sink);
            self.multi.seg_start = h.obs_idx + 1;
        }
        let weak_floor = (inp.p.min_conf - 0.15).max(0.0);
        let gate = |s: usize, e: usize, c: usize| word_gate(inp, s, e, c);
        let lane_a: Vec<bool> = inp
            .templates
            .per_cmd
            .iter()
            .map(|t| t.phrase_len < 2 || t.force_single)
            .collect();
        let CloseResult { hits, rejected } = if inp.p.row_dtw {
            judge_multi_close_with_lane(
                &self.multi.obs,
                self.multi.seg_start,
                &inp.templates.per_cmd,
                inp.p.min_conf,
                weak_floor,
                Some(&gate),
                &lane_a,
            )
        } else {
            judge_multi_close(
                &self.multi.obs,
                self.multi.seg_start,
                &inp.templates.per_cmd,
                inp.p.min_conf,
                weak_floor,
                Some(&gate),
            )
        };
        for hit in hits {
            self.emit_hit(hit, inp, sink);
        }
        *sink.rejected = sink.rejected.saturating_add(rejected);
        self.multi.reset(0);
    }
}

pub(super) fn trim_act_head(act_frames: &mut Vec<bool>, act_base: &mut usize, keep: usize) {
    if act_frames.len() > keep {
        let drop = act_frames.len() - keep;
        act_frames.drain(..drop);
        *act_base += drop;
    }
}

pub(super) fn push_diag_capped(
    diag: &mut Vec<(usize, usize, usize, f64)>,
    e: (usize, usize, usize, f64),
) {
    diag.push(e);
    if diag.len() > 20000 + 2000 {
        let excess = diag.len() - 20000;
        diag.drain(..excess);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::counter::Nucleus;
    use super::super::{CmdSeqTemplate, CommandTemplate, NucleiTemplates};

    #[test]
    fn counter_and_close_emissions_keep_their_burst_sequence() {
        let mut live = LiveNuclei::new(1);
        let mut counter = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        counter.start();
        counter.emitted.push(Nucleus {
            frame: 7,
            height: -10.0,
        });
        live.burst = Some(LiveBurst {
            counter,
            a10: 0,
            counted_upto: 0,
            n_nuclei: 0,
            seq: 41,
        });
        live.env = vec![-40.0; 3];
        assert_eq!(
            live.feed_burst_counter(),
            vec![PendingNucleus {
                peak_frame: 7,
                burst_seq: 41,
            }]
        );

        let mut counter = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        counter.start();
        counter.emitted.push(Nucleus {
            frame: 9,
            height: -12.0,
        });
        live.burst = Some(LiveBurst {
            counter,
            a10: 0,
            counted_upto: 0,
            n_nuclei: 0,
            seq: 42,
        });
        live.env = vec![-40.0; 50];
        live.last_act_frame = 49;
        let p = NucleiParams {
            burst_max_frames: 10,
            ..Default::default()
        };
        let mut single_durs = Vec::new();
        assert_eq!(
            live.close_burst_if_ready(&p, &mut single_durs, false),
            vec![PendingNucleus {
                peak_frame: 9,
                burst_seq: 42,
            }]
        );
        assert!(live.burst.is_none(), "timeout must close the burst");
    }

    /// run_update: opening runs, closing holes, same-command merging and dropping short runs (the incremental regions_from_mask)
    #[test]
    fn run_update_open_close_merge() {
        let mut r = RunState::default();
        // Run [10,13): 4 valid rows
        for g in 10..14 {
            run_update(&mut r, g, true, 3, 2);
        }
        assert_eq!(r.open, Some((10, 13)));
        // A 3-row hole (<= max_hole): no close
        for g in 14..17 {
            run_update(&mut r, g, false, 3, 2);
        }
        assert_eq!(r.open, Some((10, 13)));
        // The 4th hole row > max_hole -> close as prev
        run_update(&mut r, 17, false, 3, 2);
        assert_eq!(r.open, None);
        assert_eq!(r.prev, Some((10, 14)));
        // A gap <= max_hole opens again -> merge, keeping the original start; a larger gap -> a new start
        run_update(&mut r, 17, true, 3, 2);
        assert_eq!(r.open, Some((10, 17)));
        assert_eq!(r.prev, None);
        run_update(&mut r, 30, false, 3, 2);
        run_update(&mut r, 31, false, 3, 2);
        run_update(&mut r, 32, false, 3, 2);
        run_update(&mut r, 33, false, 3, 2);
        assert_eq!(r.prev, Some((10, 18)));
        run_update(&mut r, 40, true, 3, 2);
        assert_eq!(
            r.open,
            Some((40, 40)),
            "a gap > max_hole should open a new run"
        );
        // A short run (1 row) closes -> dropped (prev keeps the old segment)
        run_update(&mut r, 41, false, 3, 2);
        run_update(&mut r, 42, false, 3, 2);
        run_update(&mut r, 43, false, 3, 2);
        run_update(&mut r, 44, false, 3, 2);
        assert_eq!(r.prev, Some((10, 18)), "a 1-row run should be dropped");
    }

    #[test]
    fn multi_lane_emits_a_complete_word_and_uses_the_last_match_anchor() {
        let mut e0 = vec![0.0f32; 256];
        e0[0] = 1.0;
        let mut e1 = vec![0.0f32; 256];
        e1[1] = 1.0;
        let templates = NucleiTemplates {
            per_cmd: vec![CommandTemplate {
                centroid: vec![0.0; 256],
                med_rows: 10.0,
                exp_nuclei: 2,
                seq: Some(CmdSeqTemplate {
                    recs: vec![vec![e0.clone(), e1.clone()]],
                    n: 2,
                }),
                rows: vec![],
                phrase_len: 0,
                force_single: false,
            }],
            char_dur_prior: 0.32,
        };
        let p = NucleiParams {
            min_conf: 0.6,
            refr_pf: 0,
            ..NucleiParams::default()
        };
        let act: Vec<bool> = Vec::new();
        let cmds = vec!["seq".to_string()];
        let st8 = St8Accum::new();
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &st8,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        let mut live = LiveNuclei::new(1);
        live.multi.reset(1);
        live.multi.obs.push(NucObs {
            pf: 10,
            emb: e0,
            start: 0.06,
            end: 0.14,
        });
        live.multi.obs.push(NucObs {
            pf: 20,
            emb: e1,
            start: 0.16,
            end: 0.24,
        });
        let mut counter = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        counter.start();
        live.burst = Some(LiveBurst {
            counter,
            a10: 0,
            counted_upto: 0,
            n_nuclei: 0,
            seq: 1,
        });
        let mut accepted = Vec::new();
        let mut rejected = 0u64;
        let mut refr = 0usize;
        let mut sink = LiveSink {
            accepted: &mut accepted,
            rejected: &mut rejected,
            refr_until_pf: &mut refr,
        };
        live.flush_multi(&inp, &mut sink, false);
        assert_eq!(accepted.len(), 1, "accepted={accepted:?}");
        assert_eq!(accepted[0].cmd, 0);
        assert_eq!(accepted[0].peak_frame, 20, "anchor = last diagonal match");
        assert!(live.multi.seg_start > 1);
    }

    #[test]
    fn single_wait_holds_a_single_until_the_longer_command_claims_it() {
        let mut e0 = vec![0.0f32; 256];
        e0[0] = 1.0;
        let mut e1 = vec![0.0f32; 256];
        e1[1] = 1.0;
        let templates = NucleiTemplates {
            per_cmd: vec![
                CommandTemplate {
                    centroid: vec![0.0; 256],
                    med_rows: 10.0,
                    exp_nuclei: 2,
                    seq: Some(CmdSeqTemplate {
                        recs: vec![vec![e0.clone(), e1.clone()]],
                        n: 2,
                    }),
                    rows: vec![],
                    phrase_len: 0,
                    force_single: false,
                },
                CommandTemplate {
                    centroid: e0.clone(),
                    med_rows: 10.0,
                    exp_nuclei: 1,
                    seq: Some(CmdSeqTemplate {
                        recs: vec![vec![e0.clone()]],
                        n: 1,
                    }),
                    rows: vec![],
                    phrase_len: 0,
                    force_single: false,
                },
            ],
            char_dur_prior: 0.32,
        };
        let p = NucleiParams {
            min_conf: 0.6,
            refr_pf: 0,
            single_wait: true,
            single_wait_frames: 30,
            // Nucleus-lane unit test: the row lane has no observations here, so keep it off.
            row_dtw: false,
            ..NucleiParams::default()
        };
        let act: Vec<bool> = Vec::new();
        let cmds = vec!["two".to_string(), "one".to_string()];
        let st8 = St8Accum::new();
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &st8,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        let mut live = LiveNuclei::new(2);
        live.multi.reset(1);
        live.multi.obs.push(NucObs {
            pf: 10,
            emb: e0.clone(),
            start: 0.06,
            end: 0.14,
        });
        let mut counter = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        counter.start();
        live.burst = Some(LiveBurst {
            counter,
            a10: 0,
            counted_upto: 0,
            n_nuclei: 0,
            seq: 1,
        });
        let mut accepted = Vec::new();
        let mut rejected = 0u64;
        let mut refr = 0usize;
        let mut sink = LiveSink {
            accepted: &mut accepted,
            rejected: &mut rejected,
            refr_until_pf: &mut refr,
        };
        live.flush_multi(&inp, &mut sink, false);
        assert!(sink.accepted.is_empty(), "the single must wait");
        assert!(live.multi.held.is_some());

        live.multi.obs.push(NucObs {
            pf: 20,
            emb: e1,
            start: 0.16,
            end: 0.24,
        });
        live.flush_multi(&inp, &mut sink, false);
        assert_eq!(sink.accepted.len(), 1, "accepted={:?}", sink.accepted);
        assert_eq!(sink.accepted[0].cmd, 0, "the longer command must win");
        assert_eq!(sink.accepted[0].peak_frame, 20);
        assert!(live.multi.held.is_none());
    }

    #[test]
    fn smooth_window_bounds_no_underflow_at_session_start() {
        assert_eq!(smooth_window_bounds(0, 0), (0, 2));
        assert_eq!(smooth_window_bounds(1, 0), (0, 3));
        assert_eq!(smooth_window_bounds(2, 0), (0, 4));
        // The normal path (i >= 2) matches the original expression bit for bit; the env_base > 0 clamp is unchanged
        assert_eq!(smooth_window_bounds(105, 0), (103, 107));
        assert_eq!(smooth_window_bounds(10, 8), (8, 12));
        let env = vec![-40.0f64; 105];
        let env_base = 0usize;
        let env_end = env_base + env.len();
        let mut counted_upto = 0usize; // = a10.max(consumed_watermark) = 0
        let mut n = 0usize;
        while counted_upto + 2 <= env_end.saturating_sub(1) {
            let i = counted_upto;
            let (a, b) = smooth_window_bounds(i, env_base);
            let x = env[a - env_base..=b - env_base].iter().sum::<f64>() / ((b - a + 1) as f64);
            counted_upto += 1;
            let _ = x;
            n += 1;
        }
        assert_eq!(
            counted_upto,
            env_end - 2,
            "consumption should advance to the start of the last window"
        );
        assert_eq!(n, env_end - 2, "each frame is consumed exactly once");
        // Short-window semantics: i=0 uses a window of 3 (0..=2), i=1 uses 4, and i >= 2 uses 5
        assert_eq!(
            smooth_window_bounds(0, 0).1 - smooth_window_bounds(0, 0).0 + 1,
            3
        );
        assert_eq!(
            smooth_window_bounds(1, 0).1 - smooth_window_bounds(1, 0).0 + 1,
            4
        );
    }

    fn st8_with_rows(rows: Vec<Vec<f32>>) -> St8Accum {
        let mut st8 = St8Accum::new();
        let mut cs = vec![vec![0.0f64; rows[0].len()]];
        for r in &rows {
            let mut last = cs.last().unwrap().clone();
            for (a, b) in last.iter_mut().zip(r) {
                *a += *b as f64;
            }
            cs.push(last);
        }
        st8.rows = rows;
        st8.cs = cs;
        st8
    }

    #[test]
    fn word_gate_pools_the_whole_span_against_the_whole_word_centroid() {
        let mut e0 = vec![0.0f32; 256];
        e0[0] = 1.0;
        let mut e1 = vec![0.0f32; 256];
        e1[1] = 1.0;
        let templates = NucleiTemplates {
            per_cmd: vec![CommandTemplate {
                centroid: e0.clone(),
                med_rows: 10.0,
                exp_nuclei: 2,
                seq: Some(CmdSeqTemplate {
                    recs: vec![vec![e0.clone(), e1.clone()]],
                    n: 2,
                }),
                rows: vec![],
                phrase_len: 0,
                force_single: false,
            }],
            char_dur_prior: 0.32,
        };
        let p = NucleiParams {
            ident_back_sec: 0.12,
            ident_fwd_sec: 0.04,
            ..NucleiParams::default()
        };
        let act: Vec<bool> = Vec::new();
        let cmds = vec!["w".to_string()];
        let st8 = st8_with_rows(vec![e0.clone(); 40]);
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &st8,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        let g = word_gate(&inp, 10, 130, 0).expect("the span rows are buffered");
        assert!((g - 1.0).abs() < 1e-6, "g={g}");
        assert!(word_gate(&inp, 10, 130, 1).is_none(), "no such command");

        let short = st8_with_rows(vec![e0; 5]);
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &short,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        assert!(
            word_gate(&inp, 10, 130, 0).is_none(),
            "an unbuffered window is not a rejection"
        );
    }

    #[test]
    fn row_lane_emits_a_multi_syllable_command_from_the_row_stream() {
        let mut e0 = vec![0.0f32; 256];
        e0[0] = 1.0;
        let templates = NucleiTemplates {
            per_cmd: vec![CommandTemplate {
                centroid: e0.clone(),
                med_rows: 10.0,
                exp_nuclei: 2,
                seq: None,
                rows: vec![vec![e0.clone(); 8]],
                phrase_len: 2,
                force_single: false,
            }],
            char_dur_prior: 0.32,
        };
        let p = NucleiParams {
            row_dtw: true,
            ..NucleiParams::default()
        };
        let act = Vec::new();
        let cmds = vec!["w".to_string()];
        let st8 = st8_with_rows(vec![e0; 8]);
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &st8,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        let mut live = LiveNuclei::new(1);
        live.burst = Some(LiveBurst {
            counter: LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false),
            a10: 0,
            counted_upto: 0,
            n_nuclei: 0,
            seq: 1,
        });
        live.burst_seq = 1;
        live.st8_seen = 8;
        live.sync_rows(&inp);
        assert_eq!(live.row_lane.obs.len(), 8, "anchor row 0 is included");
        let mut accepted = Vec::new();
        let mut rejected = 0u64;
        let mut refr = 0usize;
        let mut sink = LiveSink {
            accepted: &mut accepted,
            rejected: &mut rejected,
            refr_until_pf: &mut refr,
        };
        live.flush_rows(&inp, &mut sink, true);
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].cmd, 0);
        assert!(accepted[0].score > 0.99, "score={}", accepted[0].score);
    }

    fn row_switch_fixture() -> (NucleiTemplates, NucleiParams, St8Accum, Vec<String>) {
        let mut e0 = vec![0.0f32; 256];
        e0[0] = 1.0;
        let templates = NucleiTemplates {
            per_cmd: vec![CommandTemplate {
                centroid: e0.clone(),
                med_rows: 10.0,
                exp_nuclei: 2,
                seq: None,
                rows: vec![vec![e0.clone(); 8]],
                phrase_len: 2,
                force_single: false,
            }],
            char_dur_prior: 0.32,
        };
        let p = NucleiParams {
            row_dtw: true,
            single_wait: true,
            ..NucleiParams::default()
        };
        let st8 = st8_with_rows(vec![e0; 8]);
        (templates, p, st8, vec!["w".to_string()])
    }

    #[test]
    fn row_hit_clears_a_held_single_inside_its_span() {
        let (templates, p, st8, cmds) = row_switch_fixture();
        let act = Vec::new();
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &st8,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        let mut live = LiveNuclei::new(1);
        live.row_lane.reset(1, 0);
        for g in 0..8 {
            live.row_lane.obs.push(RowObs {
                g,
                emb: vec![1.0; 256],
                pf: g * 8 + 4,
                start: 0.08 * g as f32,
                end: 0.08 * (g + 1) as f32,
            });
        }
        live.multi.held = Some(HeldSingle {
            obs_idx: 0,
            pf: 12,
            cmd: 0,
            score: 0.9,
            start: 0.08,
            end: 0.16,
            since: 0,
        });
        let mut accepted = Vec::new();
        let mut rejected = 0u64;
        let mut refr = 0usize;
        let mut sink = LiveSink {
            accepted: &mut accepted,
            rejected: &mut rejected,
            refr_until_pf: &mut refr,
        };
        live.emit_row_hit(
            RowHit {
                start_idx: 0,
                end_idx: 7,
                cmd: 0,
                score: 1.0,
                diag: 8,
                phrase_len: 2,
            },
            &inp,
            &mut sink,
        );
        assert!(live.multi.held.is_none(), "the longer command wins");
        assert_eq!(accepted.len(), 1);
    }

    #[test]
    fn held_single_wins_and_consumes_a_row_segment_tracking_it() {
        let (templates, p, st8, cmds) = row_switch_fixture();
        let act = Vec::new();
        let inp = LiveInputs {
            p: &p,
            templates: &templates,
            st8: &st8,
            act: &act,
            act_base: 0,
            cmds: &cmds,
        };
        let mut live = LiveNuclei::new(1);
        live.row_lane.reset(1, 0);
        for g in 0..8 {
            live.row_lane.obs.push(RowObs {
                g,
                emb: vec![1.0; 256],
                pf: g * 8 + 4,
                start: 0.08 * g as f32,
                end: 0.08 * (g + 1) as f32,
            });
        }
        let held = HeldSingle {
            obs_idx: 0,
            pf: 12,
            cmd: 0,
            score: 0.9,
            start: 0.08,
            end: 0.16,
            since: 0,
        };
        let mut accepted = Vec::new();
        let mut rejected = 0u64;
        let mut refr = 0usize;
        let mut sink = LiveSink {
            accepted: &mut accepted,
            rejected: &mut rejected,
            refr_until_pf: &mut refr,
        };
        live.emit_held(held, &inp, &mut sink);
        assert_eq!(accepted.len(), 1);
        assert_eq!(
            live.row_lane.seg_start,
            live.row_lane.obs.len(),
            "the losing row segment must not emit a second trigger"
        );
    }

    #[test]
    fn last_active_syncs_from_gated_activity() {
        let mut live = LiveNuclei::new(1);
        live.sync_last_act(&[false, true, false, true], 10);
        assert_eq!(live.last_act_frame, 13);
        live.sync_last_act(&[false, true], 14);
        assert_eq!(live.last_act_frame, 15);
    }

    #[test]
    fn speech_ref_needs_two_high_confidence_hits() {
        let mut live = LiveNuclei::new(1);
        live.raw_env = vec![-20.0; 32];
        live.feed_speech_ref(4, 0.8, 0.6);
        assert!(
            live.speech_ref(100).is_none(),
            "one hit must not enable the speech branch"
        );
        live.feed_speech_ref(4, 0.8, 0.6);
        assert_eq!(
            live.speech_ref(100),
            Some(-20.0),
            "two hits expose the raw P95"
        );
    }

    #[test]
    fn speech_ref_ignores_low_confidence_hits() {
        let mut live = LiveNuclei::new(1);
        live.raw_env = vec![-20.0; 32];
        live.feed_speech_ref(4, 0.60, 0.6);
        assert!(live.speech_hits.is_empty());
    }

    /// A hit must stop contributing once it is older than the age window, otherwise one loud
    /// session would pin the gate high for as long as the user stays quiet.
    #[test]
    fn speech_ref_ages_out_stale_hits() {
        let mut live = LiveNuclei::new(1);
        live.raw_env = vec![-20.0; 32];
        live.feed_speech_ref(4, 0.8, 0.6);
        live.feed_speech_ref(4, 0.8, 0.6);
        assert_eq!(live.speech_ref(100), Some(-20.0), "fresh hits still count");
        // The span covers frames 0..=8, so the newest frame (8) must also be past the window.
        let expired = 8 + SPEECH_REF_MAX_AGE_FRAMES + 1;
        assert!(
            live.speech_ref(expired).is_none(),
            "hits past the age window must drop the speech branch"
        );
        assert!(live.speech_q.is_empty(), "expired frames must be evicted");
    }

    /// The frame cap bounds memory independently of age (dense speech within the age window).
    #[test]
    fn speech_ref_frame_cap_bounds_memory() {
        let mut live = LiveNuclei::new(1);
        live.raw_env = vec![-20.0; 32];
        for _ in 0..(SPEECH_REF_MAX_FRAMES / 9 + 2) {
            live.feed_speech_ref(4, 0.8, 0.6);
        }
        live.speech_ref(100);
        assert!(
            live.speech_q.len() <= SPEECH_REF_MAX_FRAMES,
            "frame cap exceeded: {}",
            live.speech_q.len()
        );
    }

    /// The span must be the 80 ms around the passed frame, not a re-derivation from `start_sec`.
    #[test]
    fn speech_ref_span_follows_the_given_frame() {
        let mut live = LiveNuclei::new(1);
        live.raw_env = (0..64).map(|i| -60.0 + i as f64).collect();
        live.feed_speech_ref(20, 0.8, 0.6);
        let frames: Vec<usize> = live.speech_q.iter().map(|e| e.0).collect();
        assert_eq!(frames, (16..=24).collect::<Vec<_>>(), "span = frame +-4");
    }
}
