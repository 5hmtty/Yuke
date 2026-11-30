use super::align::St8Accum;
use super::counter::{HoldRule, LIVE_Q_WINDOW_FRAMES, LiveCounter, RollingQuantile, SosForward};
use super::hold::HoldState;
use super::identity::{
    Accepted, EmitCtx, NucJudged, StagedRun, flush_stage_run, pooled_cos, stage_append,
    window_embedding,
};
use super::kernels::{median_of, round_half_even};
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
        live.judge_identities(&inp, &mut sink, new_nuclei, final_flush);
        // Grouped-path moment c: the staged burst is closed and all its nuclei are judged -> emit the remainder (including the last group).
        // Checked separately (not inside the ident block): after a burst closes pending_ident may already be empty,
        // so that poll sees no identity decision and a missed check would delay the last group until the next burst.
        // (a new burst not yet open, or a different sequence number, both count as "closed"; pending_ident's ordering guarantees "judged")
        live.flush_closed_stage(&inp, &mut sink);
    }
}
pub(super) fn smooth_window_bounds(i: usize, env_base: usize) -> (usize, usize) {
    (i.saturating_sub(2).max(env_base), i + 2)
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

/// live burst start: from the plateau start frame, expand left to an activity hole wider than gap frames (the left half of burst_bounds, causal version;
/// the plateau's start and midpoint lie in the same activity connected component, so the left edge agrees).
pub(super) fn burst_start_causal(act: &[bool], from: usize, gap: usize) -> usize {
    if act.is_empty() {
        return 0;
    }
    let mut a = from.min(act.len() - 1) as i64;
    let mut silence = 0i64;
    while a > 0 && silence <= gap as i64 {
        a -= 1;
        silence = if act[a as usize] { 0 } else { silence + 1 };
    }
    (a + silence).max(0) as usize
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

/// Mutable outputs shared by the identity and stage-flush phases (everything else is read-only or lives in LiveNuclei).
struct LiveSink<'a> {
    accepted: &'a mut Vec<Accepted>,
    rejected: &'a mut u64,
    refr_until_pf: &'a mut usize,
}

/// Live causal path state (advances only when streaming=true; the offline full path never touches it)
pub(super) struct LiveNuclei {
    pub(super) sos: SosForward,
    pub(super) acc: f32,
    pub(super) acc_n: usize,
    pub(super) env: Vec<f64>, // Raw dB envelope ring; absolute frame numbers start at env_base (10 ms grid, same as act_frames)
    pub(super) env_base: usize,
    pub(super) last_act_frame: usize,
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
    pub(super) burst_seq: u64, // Opened-burst counter (the grouping id used by pending_ident and stage)
    // Live staging for the grouped path. The list is always a single same-command run; once the
    // burst is closed and judged, advance_nuclei_live checks it for emission. None = no unemitted staging.
    stage: Option<StagedRun>,
    diag: Vec<(usize, usize, usize, f64)>, // (peak frame, emit frame, cmd_idx, cos)
    routes: Vec<Route>,
    pub(super) hold: HoldState,
}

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
            acc_n: 0,
            env: Vec::new(),
            env_base: 0,
            last_act_frame: 0,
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
            stage: None,
            diag: Vec::new(),
            routes: vec![Route::Nuclei; n_cmds],
            hold: HoldState::new(n_cmds),
        }
    }

    pub(super) fn set_routes(&mut self, routes: &[Route]) {
        self.routes = routes.to_vec();
        self.hold.reset();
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
            let cosv = pooled_cos(
                &inp.st8.cs,
                (g + 1 - w).saturating_sub(hb),
                (g + 1) - hb,
                &inp.templates.per_cmd[ci].centroid,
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

    /// Per-nucleus identity: centred-window raw cosine argmax across all commands (same as offline finish_nuclei).
    /// Nuclei are queued with the burst sequence number and judged in order; a nucleus whose window tail rows are not
    /// flushed yet is held (final_flush forces it), keeping the identity window as long as replay's.
    fn judge_identities(
        &mut self,
        inp: &LiveInputs<'_>,
        sink: &mut LiveSink<'_>,
        new_nuclei: Vec<PendingNucleus>,
        final_flush: bool,
    ) {
        self.pending_ident.extend(new_nuclei);
        if !self.pending_ident.is_empty() {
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
            let emit_frame = (self.env_base + self.env.len()).saturating_sub(1);
            let emit_ctx = EmitCtx {
                templates: &inp.templates.per_cmd,
                min_conf: inp.p.min_conf,
                force_dtw: false,
                diag: nuclei_diag_on(),
                cmds: inp.cmds,
            };
            let dim = inp
                .templates
                .per_cmd
                .first()
                .map(|t| t.centroid.len())
                .unwrap_or(0);
            let diag_ident = diag_ident_on();
            for p in self.pending_ident[..ready_until].iter() {
                let (pf, bseq) = (p.peak_frame, p.burst_seq);
                let tau = pf as f64 * 0.01;
                let g0 =
                    round_half_even((tau - inp.p.ident_back_sec - 0.04) / 0.08).max(0) as usize;
                let mut g1 =
                    round_half_even((tau + inp.p.ident_fwd_sec - 0.04) / 0.08).max(0) as usize + 1;
                if final_flush {
                    g1 = g1.min(rows_flushed).max(g0 + 1); // Forced decision on a truncated window (no more rows arrive)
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
                        "[nlive-ident] pf={pf} bseq={bseq} cmd={cmd_i}({name}) best={best:.4} second={second:.4} min_conf={mc:.4} {verdict}",
                        pf = pf,
                        bseq = bseq,
                        cmd_i = best.1,
                        name = inp.cmds.get(best.1).map(String::as_str).unwrap_or("?"),
                        best = best.0,
                        second = second,
                        mc = inp.p.min_conf,
                        verdict = if best.0 < inp.p.min_conf {
                            "reject-minconf"
                        } else {
                            "full-ok"
                        },
                    );
                }
                if best.0 < inp.p.min_conf {
                    *sink.rejected = sink.rejected.saturating_add(1);
                    continue;
                }
                push_diag_capped(&mut self.diag, (pf, emit_frame, best.1, best.0));
                let nuc_j = NucJudged {
                    pf,
                    cmd: best.1,
                    score: best.0,
                    start: (tau - 0.04) as f32,
                    end: (tau + 0.04) as f32,
                    emb: window_embedding(
                        &inp.st8.cs,
                        g0.saturating_sub(hb),
                        g1.saturating_sub(hb),
                        dim,
                    )
                    .unwrap_or_default(),
                };
                stage_append(
                    &emit_ctx,
                    &mut self.stage,
                    bseq,
                    nuc_j,
                    &mut *sink.accepted,
                    inp.p.refr_pf,
                    &mut *sink.refr_until_pf,
                );
            }
            self.pending_ident.drain(..ready_until);
        }
    }

    /// Grouped-path moment c: the staged burst is closed (a new burst not yet open, or a different sequence number)
    /// and all its nuclei are judged (pending_ident preserves order) -> emit the remainder, including the last group.
    fn flush_closed_stage(&mut self, inp: &LiveInputs<'_>, sink: &mut LiveSink<'_>) {
        let stage_closed_all_judged = match &self.stage {
            Some(run) => {
                !run.nuclei.is_empty()
                    && self.burst.as_ref().map(|b| b.seq) != Some(run.burst_seq)
                    && !self
                        .pending_ident
                        .iter()
                        .any(|p| p.burst_seq == run.burst_seq)
            }
            None => false,
        };
        if !stage_closed_all_judged {
            return;
        }
        if let Some(run) = self.stage.take() {
            let emit_ctx = EmitCtx {
                templates: &inp.templates.per_cmd,
                min_conf: inp.p.min_conf,
                force_dtw: false,
                diag: nuclei_diag_on(),
                cmds: inp.cmds,
            };
            flush_stage_run(
                &emit_ctx,
                &run.nuclei,
                &mut *sink.accepted,
                inp.p.refr_pf,
                &mut *sink.refr_until_pf,
            );
        }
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
}
