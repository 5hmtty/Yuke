use super::kernels::percentile_sorted;
use super::{F1_SOS_300_900_16K, NucleiParams};

#[derive(Clone)]
pub(super) struct SosForward {
    z: [[f64; 4]; 8], // Two passes × 4 DF1 sections of state [x1, x2, y1, y2]
}

impl SosForward {
    pub(super) fn new() -> Self {
        SosForward { z: [[0.0; 4]; 8] }
    }

    /// Feed one sample, return the filter output
    pub(super) fn push(&mut self, x: f64) -> f64 {
        let mut x0 = x;
        for (s, st) in F1_SOS_300_900_16K
            .iter()
            .cycle()
            .take(8)
            .zip(self.z.iter_mut())
        {
            let (b0, b1, b2) = (s[0], s[1], s[2]);
            let (a1, a2) = (s[4] / s[3], s[5] / s[3]);
            let y = b0 * x0 + b1 * st[0] + b2 * st[1] - a1 * st[2] - a2 * st[3];
            st[1] = st[0];
            st[0] = x0;
            st[3] = st[2];
            st[2] = y;
            x0 = y;
        }
        x0
    }
}

/// Raw 16 kHz samples -> the same causal 300-900 Hz, 10 ms dB envelope the live path consumes.
pub(super) fn causal_bandpass_db_env(samples: &[f32]) -> Vec<f64> {
    let mut sos = SosForward::new();
    let mut acc = 0.0f32;
    let mut n = 0usize;
    let mut env = Vec::new();
    for &sample in samples {
        let y = sos.push(sample as f64) as f32;
        acc += y * y;
        n += 1;
        if n == 160 {
            let rms = (acc / 160.0).sqrt() + 1e-9;
            env.push(20.0 * (rms as f64).log10());
            acc = 0.0;
            n = 0;
        }
    }
    env
}

pub(super) fn smooth_window_bounds(i: usize, env_base: usize) -> (usize, usize) {
    (i.saturating_sub(2).max(env_base), i + 2)
}

/// Replay one recording through the live counter so template nucleus counts use the same
/// causal threshold, hold and absorb rules as recognition.
pub(super) fn count_causal_nuclei(env: &[f64], a10: usize, p: &NucleiParams) -> Vec<usize> {
    if env.len() < 3 {
        return Vec::new();
    }
    let mut counter = LiveCounter::new(
        p.valley_db,
        2.0,
        p.min_dist_frames,
        p.thr_q,
        p.rel_db,
        false,
    );
    counter.absorb_max_frames = p.absorb_max_frames;
    counter.start();
    if p.hold_frames > 0 {
        counter.hold = Some(HoldRule {
            frames: p.hold_frames,
            sup_db: p.sup_db,
            max_depth: p.hold_max_depth,
        });
    }
    let end = env.len();
    for i in a10.min(end)..=end.saturating_sub(3) {
        let (a, b) = smooth_window_bounds(i, 0);
        let x = env[a..=b].iter().sum::<f64>() / (b - a + 1) as f64;
        counter.feed(i, x);
    }
    counter.close();
    counter.emitted.iter().map(|n| n.frame).collect()
}

pub(super) struct RollingQuantile {
    ring: std::collections::VecDeque<f64>, // Insertion order (eviction always drops the oldest sample)
    sorted: Vec<f64>,                      // Sorted mirror of the same contents
    cap: usize,
    n_total: usize,
}

pub(super) const LIVE_Q_WINDOW_FRAMES: usize = 3000; // 30s @10ms

impl RollingQuantile {
    pub(super) fn new(cap: usize) -> Self {
        RollingQuantile {
            ring: Default::default(),
            sorted: Vec::new(),
            cap,
            n_total: 0,
        }
    }

    pub(super) fn push(&mut self, x: f64) {
        if self.ring.len() == self.cap {
            let old = self.ring.pop_front().unwrap();
            let pos = self
                .sorted
                .binary_search_by(|v| v.partial_cmp(&old).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or_else(|p| p);
            self.sorted.remove(pos);
        }
        let pos = self
            .sorted
            .binary_search_by(|v| v.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or_else(|p| p);
        self.sorted.insert(pos, x);
        self.ring.push_back(x);
        self.n_total += 1;
    }

    /// Cumulative frame count within the burst (including frames already pushed out of the window; not the current window size)
    pub(super) fn total(&self) -> usize {
        self.n_total
    }

    pub(super) fn percentile(&self, q: f64) -> f64 {
        percentile_sorted(&self.sorted, q)
    }

    fn clear(&mut self) {
        self.ring.clear();
        self.sorted.clear();
        self.n_total = 0;
    }
}

impl Default for RollingQuantile {
    fn default() -> Self {
        RollingQuantile::new(LIVE_Q_WINDOW_FRAMES)
    }
}

/// One nucleus: the envelope peak that produced it.
///
/// The height is needed here (valley depth is measured against it) but not by the identity stage,
/// which works from the encoder rows; the queue that hands nuclei over drops it explicitly
/// (`PendingNucleus` in live.rs), so "the peak height stops mattering at emission" is visible in
/// the type instead of being an unused tuple slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Nucleus {
    pub(super) frame: usize,
    pub(super) height: f64,
}

/// A peak that is not confirmed yet: the peak plus the valley snapshot taken when it opened.
/// The snapshot travels with the candidate because the tail-ripple check compares the peak against
/// the valley *at open time*, not against the current running minimum.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    peak: Nucleus,
    /// `v_since_emit` when the candidate opened (dB) -- the valley reference for this peak
    v_at_open: f64,
}

#[derive(Debug, Clone, Copy)]
enum AbsorbState {
    Idle,
    Active {
        since: usize,
        baseline: f64,
        cluster_min: f64,
    },
}

impl AbsorbState {
    fn enter(&mut self, since: usize, baseline: f64, cluster_min: f64) {
        *self = Self::Active {
            since,
            baseline,
            cluster_min,
        };
    }

    fn is_active(&self) -> bool {
        matches!(self, Self::Active { .. })
    }

    /// Update one in-band frame and report whether normal candidate processing may continue.
    fn advance(&mut self, i: usize, x: f64, valley_db: f64, max_frames: usize) -> bool {
        let Self::Active {
            since,
            baseline,
            cluster_min,
        } = self
        else {
            return true;
        };
        *cluster_min = (*cluster_min).min(x);
        if *baseline - *cluster_min >= valley_db
            || (max_frames > 0 && i - *since >= max_frames)
        {
            *self = Self::Idle;
            true
        } else {
            false
        }
    }
}

/// Stall-release rule: a held nucleus is released after `frames` frames, and is superseded by a
/// peak at least `sup_db` higher while the valley before it is shallower than `max_depth`.
/// `frames == 0` means the rule is off (the whole option is None then).
#[derive(Debug, Clone, Copy)]
pub(super) struct HoldRule {
    pub(super) frames: usize,
    pub(super) sup_db: f64,
    pub(super) max_depth: f64,
}

pub(super) struct LiveCounter {
    valley_db: f64,
    early_db: f64,
    min_dist: usize,
    thr_q: f64,
    rel_db: f64,
    diag: bool,
    hist: RollingQuantile, // Rolling high-percentile window over the burst's consumed smoothed frames (capped at 30 s, see RollingQuantile)
    pub(super) sess_q: RollingQuantile, // Session-level rolling high percentile (persists across bursts; the session side of thr = max(burst, session) - rel).
    pub(super) hold: Option<HoldRule>,
    held: Option<Nucleus>, // Confirmed nucleus held for release (shallow valley; superseded by a peak at least sup_db higher)
    hold_until: usize,
    cand: Option<Candidate>,
    vmin: f64,
    absorb: AbsorbState,
    /// Maximum duration of the absorb domain in frames (2; production overrides it from NucleiParams.absorb_max_frames, 0 = off)
    pub(super) absorb_max_frames: usize,
    last_emit: Option<Nucleus>,
    v_since_emit: f64,
    last_x: Option<f64>, // Previous smoothed value (a candidate opens only on a rising edge, suppressing falling-edge phantom peaks)
    pub(super) emitted: Vec<Nucleus>,
}

impl LiveCounter {
    pub(super) fn new(
        valley_db: f64,
        early_db: f64,
        min_dist: usize,
        thr_q: f64,
        rel_db: f64,
        diag: bool,
    ) -> Self {
        LiveCounter {
            valley_db,
            early_db,
            min_dist,
            thr_q,
            rel_db,
            diag,
            hist: RollingQuantile::new(LIVE_Q_WINDOW_FRAMES),
            sess_q: RollingQuantile::new(LIVE_Q_WINDOW_FRAMES),
            hold: None,
            held: None,
            hold_until: 0,
            cand: None,
            vmin: 0.0,
            absorb: AbsorbState::Idle,
            absorb_max_frames: 150,
            last_emit: None,
            v_since_emit: f64::INFINITY,
            last_x: None,
            emitted: Vec::new(),
        }
    }

    pub(super) fn start(&mut self) {
        self.hist.clear();
        self.cand = None;
        self.absorb = AbsorbState::Idle;
        self.last_emit = None;
        self.v_since_emit = f64::INFINITY;
        self.last_x = None;
        self.emitted.clear();
        self.held = None;
        self.hold_until = 0;
        // sess_q is not cleared (it persists across bursts); the caller mem::take's it in after start
    }

    /// A held nucleus is emitted as usual once it expires (the caller guarantees holding only while hold is on).
    /// It does not go through emit(): v_since_emit is not reset -- a held nucleus's "emission" is anchored at its confirmation frame
    /// (already reset once when held), and the valley between the held nucleus and the next one must survive in the next nucleus's valley snapshot.
    /// Resetting on release would erase that inter-nucleus valley and the next nucleus would be dropped as a tail ripple.
    fn release_held(&mut self) {
        if let Some(n) = self.held.take() {
            if self.diag {
                eprintln!("[nlive] release pf={} h={:.1}", n.frame, n.height);
            }
            self.emitted.push(n);
            self.last_emit = Some(n);
        }
    }

    /// A held nucleus is superseded by a clearly higher new peak (an intra-character pulse merging into the later peak): the hold is withdrawn and the absorb domain reset
    fn cancel_held(&mut self) {
        if self.diag {
            eprintln!(
                "[nlive] supersede-cancel pf={}",
                self.held.map_or(0, |n| n.frame)
            );
        }
        self.held = None;
        self.absorb = AbsorbState::Idle;
    }

    /// Candidate confirmation (shared by the deep-valley, early and close paths): first the valley-snapshot depth check (tail ripples merge back into the previous nucleus),
    /// then per the hold setting: a shallow valley (below hold_max_depth) is held pending supersession, a deep valley is a real boundary and emits immediately.
    /// Returns whether it was confirmed (emitted or held).
    fn confirm(&mut self, cand: Candidate, i: usize, conf_depth: f64) -> bool {
        let (ci, ch, cap) = (cand.peak.frame, cand.peak.height, cand.v_at_open);
        if ch - cap < self.valley_db {
            if self.diag {
                eprintln!("[nlive] tail-ripple drop pf={ci} h={ch:.1} v={cap:.1}");
            }
            return false;
        }
        self.release_held(); // Preserve order: release the older held nucleus first
        match self.hold {
            Some(hf) if conf_depth < hf.max_depth => {
                self.held = Some(cand.peak);
                self.hold_until = i + hf.frames;
                self.last_emit = Some(cand.peak);
                self.v_since_emit = f64::INFINITY;
                if self.diag {
                    eprintln!("[nlive] hold pf={ci} h={ch:.1} until={}", i + hf.frames);
                }
            }
            _ => self.emit(cand.peak),
        }
        true
    }

    pub(super) fn feed(&mut self, i: usize, x: f64) {
        self.hist.push(x);
        self.sess_q.push(x);
        let mut thr = if self.hist.total() >= 3 {
            self.hist.percentile(self.thr_q) - self.rel_db
        } else {
            f64::INFINITY
        };
        if self.sess_q.total() >= 3 {
            thr = thr.max(self.sess_q.percentile(self.thr_q) - self.rel_db);
        }
        let rising = self.last_x.map_or(true, |px| x > px);
        self.last_x = Some(x);
        self.v_since_emit = self.v_since_emit.min(x);
        // Hold expires -> emit as usual; a new peak more than sup_db higher within the window supersedes it (an intra-letter pulse merges into the vowel nucleus)
        if self.held.is_some() && i >= self.hold_until {
            self.release_held();
        }
        if let Some(rule) = self.hold {
            if let Some(held) = self.held {
                if x >= held.height + rule.sup_db
                    && held.height - self.v_since_emit < rule.max_depth
                {
                    self.cancel_held();
                }
            }
        }
        if x < thr {
            if let Some(cand) = self.cand {
                self.vmin = self.vmin.min(x);
                if cand.peak.height - self.vmin >= self.valley_db {
                    self.cand = None;
                    self.absorb = AbsorbState::Idle;
                    self.confirm(cand, i, cand.peak.height - self.vmin);
                }
            }
            return;
        }
        if !self
            .absorb
            .advance(i, x, self.valley_db, self.absorb_max_frames)
        {
            return; // Absorb a shallow-valley peak of the same cluster (serial equivalent of the offline merge rule)
        }
        match self.cand {
            Some(cand) => {
                let (ci, ch, cap) = (cand.peak.frame, cand.peak.height, cand.v_at_open);
                self.vmin = self.vmin.min(x);
                if ch - self.vmin >= self.valley_db {
                    // Deep-valley confirmation of the previous peak (the pre-emission valley-snapshot check happens inside confirm)
                    let conf_depth = ch - self.vmin;
                    self.cand = None;
                    self.absorb = AbsorbState::Idle;
                    if self.confirm(cand, i, conf_depth)
                        && i.abs_diff(ci) >= self.min_dist
                        && rising
                    {
                        self.cand = Some(self.open_candidate(i, x));
                        self.vmin = x;
                    }
                } else if x > ch {
                    self.cand = Some(self.open_candidate(i, x));
                    self.vmin = x;
                } else if i - ci >= self.min_dist && ch - self.vmin >= self.early_db {
                    // Shallow valley >= 2 dB with the peak distance exceeded -> early confirmation (same depth check), entering the absorb domain
                    let conf_depth = ch - self.vmin;
                    if self.diag {
                        eprintln!(
                            "[nlive] early-check i={i} ch={ch:.1} cap={cap:.1} depth={:.1}",
                            ch - cap
                        );
                    }
                    if self.confirm(cand, i, conf_depth) {
                        self.absorb.enter(i, ch, self.vmin);
                        self.cand = None;
                    } else {
                        self.cand = None;
                    }
                }
            }
            None => {
                // Open a new candidate: at least min_dist from the last emitted peak and on a rising edge (never on a falling edge --
                // that suppresses the phantom "tail" of peaks rejected by the distance rule; past 12 frames on the rising edge it is picked up, so at fast speech rates
                // the next character's onset is not swallowed by the whole run)
                let ok = match self.last_emit {
                    Some(n) => i.abs_diff(n.frame) >= self.min_dist,
                    None => true,
                };
                if ok && rising {
                    if self.diag {
                        eprintln!("[nlive] cand-open i={i} x={x:.1} thr={thr:.1}");
                    }
                    self.cand = Some(self.open_candidate(i, x));
                    self.vmin = x;
                }
            }
        }
    }

    /// A new peak at frame `i`: the valley snapshot is the current running minimum since the last emission.
    fn open_candidate(&self, i: usize, x: f64) -> Candidate {
        Candidate {
            peak: Nucleus {
                frame: i,
                height: x,
            },
            v_at_open: self.v_since_emit,
        }
    }

    fn emit(&mut self, n: Nucleus) {
        self.v_since_emit = f64::INFINITY;
        if self.diag {
            eprintln!(
                "[nlive] emit pf={} h={:.1} (cand={:?} absorbing={})",
                n.frame,
                n.height,
                self.cand.map(|c| c.peak.frame),
                self.absorb.is_active()
            );
        }
        self.emitted.push(n);
        self.last_emit = Some(n);
    }

    /// Burst close / stream end: pending candidates run the depth check before emitting (tail ripples merge back into the previous nucleus; same merge rule as the full version);
    /// a held nucleus has no future frames to be superseded by, so it is emitted too (in order: whichever was held first goes first)
    pub(super) fn close(&mut self) {
        if let Some(cand) = self.cand.take() {
            if cand.peak.height - cand.v_at_open >= self.valley_db {
                self.release_held();
                self.emit(cand.peak);
            } else if self.diag {
                eprintln!(
                    "[nlive] tail-ripple drop-close pf={} h={:.1} v={:.1}",
                    cand.peak.frame, cand.peak.height, cand.v_at_open
                );
            }
        }
        self.release_held();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::kernels::{count_nuclei, percentile_linear};
    use super::super::test_support::synthetic_env;
    #[test]
    fn live_counter_absorb_timeout_releases_cluster() {
        let piecewise = |pts: &[(f64, f64)]| -> Vec<f64> {
            let n = pts.last().map(|p| p.0).unwrap_or(0.0) as usize + 30;
            (0..n)
                .map(|i| {
                    let t = i as f64;
                    let seg = pts.windows(2).find(|w| t >= w[0].0 && t < w[1].0);
                    match seg {
                        Some(w) => w[0].1 + (w[1].1 - w[0].1) * (t - w[0].0) / (w[1].0 - w[0].0),
                        None => pts.last().map(|p| p.1).unwrap_or(-40.0),
                    }
                })
                .collect()
        };
        // Peak@40 (0 dB) -> shallow valley@65 (−4.7) confirms early and enters the absorb domain -> a long in-band plateau (−2 dB, the valley never closes)
        // -> strong peak@170 (+8 dB, 12.7 dB above the inter-cluster valley, >= 6, so it passes the tail-ripple check) (a second nucleus must be emitted after the timeout)
        let env = piecewise(&[
            (0.0, -40.0),
            (40.0, 0.0),
            (65.0, -4.7),
            (80.0, -2.0),
            (150.0, -3.0),
            (170.0, 8.0),
            (200.0, -40.0),
            (260.0, -40.0),
        ]);
        // Timeout 30 frames (confirmation lands around 62-68, so it is released before frame 100)
        let mut ctr = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        ctr.absorb_max_frames = 30;
        feed_env_causal(&mut ctr, &env);
        assert_eq!(
            ctr.emitted.len(),
            2,
            "after cluster-close timeout a strong peak should emit a second nucleus, emitted={:?}",
            ctr.emitted
        );
        // Contrast: timeout off (0 = off) -> the old behaviour holds, the absorb domain swallows the strong peak and only 1 nucleus is produced
        let mut ctr0 = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        ctr0.absorb_max_frames = 0;
        feed_env_causal(&mut ctr0, &env);
        assert_eq!(
            ctr0.emitted.len(),
            1,
            "with the timeout off the old absorb behavior should keep 1 nucleus, emitted={:?}",
            ctr0.emitted
        );
    }

    /// Synthetic envelope fed frame by frame: the nucleus count matches the full version and peak positions differ by <= 3 frames (the maximum phase shift of trailing vs centred smoothing)
    #[test]
    fn live_counter_matches_full_count_nuclei() {
        for valley in [2.0f64, 6.0] {
            // Four deep-valley bumps (valley depth >= 15 dB, spacing >= 0.30 s > the peak distance)
            let env = synthetic_env(
                &[
                    (0.20, 0.0, 0.05),
                    (0.50, -1.0, 0.05),
                    (0.80, -2.0, 0.05),
                    (1.10, -3.0, 0.05),
                ],
                1.5,
            );
            let (n_full, pk_full) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, valley, 12, 5);
            let mut ctr = LiveCounter::new(valley, 2.0, 12, 99.0, 25.0, false);
            feed_env_causal(&mut ctr, &env);
            assert_eq!(
                ctr.emitted.len(),
                n_full,
                "deep valley 4 packets, valley={valley}"
            );
            for (p, q) in ctr.emitted.iter().zip(pk_full.iter()) {
                assert!(
                    (p.frame as i64 - *q as i64).abs() <= 3,
                    "peak positions differ too much, valley={valley}: live={} full={q}",
                    p.frame
                );
            }
            // The relative threshold keeps a −20 dB weak nucleus
            let env2 = synthetic_env(
                &[(0.20, 0.0, 0.05), (0.60, -20.0, 0.05), (1.00, -30.0, 0.05)],
                1.3,
            );
            let (n2, _) = count_nuclei(&env2, 0, env2.len(), 99.0, 25.0, valley, 12, 5);
            let mut ctr2 = LiveCounter::new(valley, 2.0, 12, 99.0, 25.0, false);
            feed_env_causal(&mut ctr2, &env2);
            assert_eq!(ctr2.emitted.len(), n2, "weak nucleus, valley={valley}");
            // Two peaks close together (0.06 s < the 0.12 s peak distance): the full version's distance suppression keeps the higher one -> the serial counter also gives 1 plus the distant peak
            let env3 = synthetic_env(
                &[(0.30, 0.0, 0.02), (0.36, -1.0, 0.02), (0.80, -2.0, 0.05)],
                1.2,
            );
            let (n3, pk3) = count_nuclei(&env3, 0, env3.len(), 99.0, 25.0, valley, 12, 1);
            let mut ctr3 = LiveCounter::new(valley, 2.0, 12, 99.0, 25.0, false);
            feed_env_causal(&mut ctr3, &env3);
            assert_eq!(
                ctr3.emitted.len(),
                n3,
                "closely spaced peaks, valley={valley}"
            );
            if n3 == 2 {
                assert!(
                    (ctr3.emitted[0].frame as i64 - pk3[0] as i64).abs() <= 3,
                    "the retained one should be the higher peak @0.30 s"
                );
            }
        }
    }

    /// Two peaks with a shallow valley (2-6 dB) plus early emission (absorb domain): valley ~2.7 dB, emitting early once the peak distance is exceeded ->
    /// the following shallow-valley peak is absorbed and the final count matches the full version (valley 6 merges, keeping the higher) = 1 (the peak position
    /// is the earlier peak; differing from the full version's kept-higher position is the accepted cost of early emission); deep-valley contrast (valley 7 dB) = 2, matching
    #[test]
    fn live_counter_shallow_valley_early_emit_absorbs() {
        // Piecewise-linear envelope builder
        let piecewise = |pts: &[(f64, f64)]| -> Vec<f64> {
            let n = 220usize;
            (0..n)
                .map(|i| {
                    let t = i as f64;
                    for w in pts.windows(2) {
                        let ((ta, va), (tb, vb)) = ((w[0].0, w[0].1), (w[1].0, w[1].1));
                        if t >= ta && t <= tb {
                            return va + (vb - va) * (t - ta) / (tb - ta);
                        }
                    }
                    pts[pts.len() - 1].1
                })
                .collect()
        };
        // Shallow valley: [(0,−40),(40,0),(65,−4.7),(85,−2),(100,−40),(219,−40)]
        let env = piecewise(&[
            (0.0, -40.0),
            (40.0, 0.0),
            (65.0, -4.7),
            (85.0, -2.0),
            (100.0, -40.0),
            (219.0, -40.0),
        ]);
        let (n_full, _pk) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, 6.0, 12, 5);
        assert_eq!(
            n_full, 1,
            "batch version: valley depth 2.7 < 6 should merge into 1 nucleus"
        );
        let mut ctr = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        feed_env_causal(&mut ctr, &env);
        assert_eq!(
            ctr.emitted.len(),
            n_full,
            "streaming machine: a shallow-valley double peak should be 1 nucleus (early emit + absorb), peaks={:?}",
            ctr.emitted
        );
        assert!(
            (ctr.emitted[0].frame as i64 - 40).abs() <= 4,
            "the early-emitted nucleus should take the first peak @~40 (valley confirmation timing); got {:?}",
            ctr.emitted[0]
        );
        // Deep-valley contrast: peak 2 at −12 dB, saddle −22 dB (smoothed depth ~8 dB >= 6) -> both the full version and the serial counter give 2
        let env2 = piecewise(&[
            (0.0, -40.0),
            (40.0, 0.0),
            (65.0, -22.0),
            (85.0, -12.0),
            (100.0, -40.0),
            (219.0, -40.0),
        ]);
        let (n2, pk2) = count_nuclei(&env2, 0, env2.len(), 99.0, 25.0, 6.0, 12, 5);
        let mut ctr2 = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        feed_env_causal(&mut ctr2, &env2);
        assert_eq!(n2, 2, "batch version: a deep valley should give 2 nuclei");
        assert_eq!(
            ctr2.emitted.len(),
            2,
            "streaming machine: deep-valley control should give 2 nuclei"
        );
        for (p, q) in ctr2.emitted.iter().zip(pk2.iter()) {
            assert!(
                (p.frame as i64 - *q as i64).abs() <= 4,
                "peak positions differ too much: live={} full={q}",
                p.frame
            );
        }
    }

    #[test]
    fn live_counter_q_double_pulse_counts_one() {
        let piecewise = |pts: &[(f64, f64)]| -> Vec<f64> {
            (0..140usize)
                .map(|i| {
                    let t = i as f64;
                    for w in pts.windows(2) {
                        let ((ta, va), (tb, vb)) = ((w[0].0, w[0].1), (w[1].0, w[1].1));
                        if t >= ta && t <= tb {
                            return va + (vb - va) * (t - ta) / (tb - ta);
                        }
                    }
                    pts[pts.len() - 1].1
                })
                .collect()
        };
        // Frames: 0..30 silence at −60; a k peak (smoothed −36) around 36; the k->u valley at −46 around 45 (smoothed depth 8.7 dB);
        // the vowel peak at −14.9 around 58 (smoothed −15.4 around 60); a deep drop to −55 around 82. Matches the trial Q: peak height difference ~20 dB, valleys 6.5-15 dB.
        let env = piecewise(&[
            (0.0, -60.0),
            (30.0, -60.0),
            (34.0, -33.7),
            (40.0, -40.5),
            (45.0, -46.0),
            (50.0, -40.5),
            (58.0, -14.9),
            (64.0, -16.5),
            (82.0, -55.0),
            (139.0, -55.0),
        ]);
        let mut base = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        feed_env_causal(&mut base, &env);
        assert_eq!(
            base.emitted.len(),
            2,
            "hold off = pre-fix behavior: Q splits into 2 nuclei, {:?}",
            base.emitted
        );
        // After the fix (production config hold=25 frames, sup=8 dB, hold_max_depth=16 dB): k merges into the vowel, counting 1
        let mut ctr = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        ctr.hold = Some(HoldRule {
            frames: 25,
            sup_db: 8.0,
            max_depth: 16.0,
        });
        feed_env_causal(&mut ctr, &env);
        assert_eq!(
            ctr.emitted.len(),
            1,
            "Q double pulse should merge into 1 nucleus (vowel), {:?}",
            ctr.emitted
        );
        assert!(
            (ctr.emitted[0].frame as i64 - 60).abs() <= 4,
            "the retained nucleus should be the vowel peak @~60; got {:?}",
            ctr.emitted[0]
        );
    }

    #[test]
    fn live_counter_noise_burst_after_speech_zero_nuclei() {
        // Noise burst: three bumps on a −60 floor (−46/−48/−52, 0.3 s apart, valley depth >= 8 dB)
        let env = synthetic_env(
            &[
                (0.20, -46.0, 0.10),
                (0.50, -48.0, 0.10),
                (0.80, -52.0, 0.10),
            ],
            1.1,
        );
        let mut base = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        feed_env_causal(&mut base, &env);
        assert!(
            base.emitted.len() >= 2,
            "no session anchor = pre-fix behavior: a noise burst yields a nucleus, {:?}",
            base.emitted
        );
        let mut ctr = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        for _ in 0..350 {
            ctr.sess_q.push(-55.0);
        }
        for i in 0..50 {
            ctr.sess_q.push(if i % 2 == 0 { -17.0 } else { -40.0 });
        }
        feed_env_causal(&mut ctr, &env);
        assert_eq!(
            ctr.emitted.len(),
            0,
            "with a session anchor a noise burst should yield 0 nuclei, {:?}",
            ctr.emitted
        );
    }

    #[test]
    fn live_counter_shuo_shuo_shuo_counts_three() {
        let env = synthetic_env(
            &[(0.30, 0.0, 0.08), (0.70, -1.0, 0.08), (1.10, -0.5, 0.08)],
            1.4,
        );
        let mut ctr = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        ctr.hold = Some(HoldRule {
            frames: 25,
            sup_db: 8.0,
            max_depth: 16.0,
        });
        feed_env_causal(&mut ctr, &env);
        assert_eq!(
            ctr.emitted.len(),
            3,
            "shuo-shuo-shuo should count 3 nuclei, {:?}",
            ctr.emitted
        );
        for (got, want) in ctr.emitted.iter().zip([30usize, 70, 110]) {
            assert!(
                (got.frame as i64 - want as i64).abs() <= 4,
                "peak positions {got:?} should be ~{want}"
            );
        }
    }

    #[test]
    fn live_counter_decay_tail_ripples_not_counted() {
        let piecewise = |pts: &[(f64, f64)]| -> Vec<f64> {
            (0..320usize)
                .map(|i| {
                    let t = i as f64;
                    for w in pts.windows(2) {
                        let ((ta, va), (tb, vb)) = ((w[0].0, w[0].1), (w[1].0, w[1].1));
                        if t >= ta && t <= tb {
                            return va + (vb - va) * (t - ta) / (tb - ta);
                        }
                    }
                    pts[pts.len() - 1].1
                })
                .collect()
        };
        // Peak 0 dB@40 decaying to −30@130 (with two 1-2 dB ripple plateaus at −26@80 and −28@105),
        // a deep drop to −55@145, and a real peak at −10 dB@160
        let mut env = piecewise(&[
            (0.0, -40.0),
            (40.0, 0.0),
            (80.0, -26.0),
            (84.0, -27.5),
            (105.0, -28.0),
            (109.0, -30.0),
            (130.0, -30.0),
            (145.0, -55.0),
            (160.0, -10.0),
            (180.0, -55.0),
            (319.0, -55.0),
        ]);
        // Adds a tiny ripple (±0.8 dB, peak distance < 12 frames so it cannot form its own peak but does trigger the shallow-valley path)
        for i in 45..130 {
            env[i] += if (i / 7) % 2 == 0 { 0.8 } else { -0.8 };
        }
        let (n_full, pk_full) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, 6.0, 12, 5);
        let mut ctr = LiveCounter::new(6.0, 2.0, 12, 99.0, 25.0, false);
        feed_env_causal(&mut ctr, &env);
        assert_eq!(
            n_full, 2,
            "batch version should give 2 nuclei (main peak + the real peak after the deep valley), peaks={pk_full:?}"
        );
        assert_eq!(
            ctr.emitted.len(),
            2,
            "the streaming machine should also give 2 nuclei (trailing ripple not counted), peaks={:?}",
            ctr.emitted
        );
        for (p, q) in ctr.emitted.iter().zip(pk_full.iter()) {
            assert!(
                (p.frame as i64 - *q as i64).abs() <= 4,
                "peak positions differ too much: live={} full={q}",
                p.frame
            );
        }
    }

    #[test]
    fn rolling_quantile_long_burst_within_half_db_of_full_sort() {
        // 200 s envelope: one 8 dB short peak every 0.5 s (syllable nuclei) + a −28 dB noise floor + ±1.5 dB slow drift
        let n = 20000usize;
        let env: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64;
                let syll = if i % 50 < 8 { 8.0 } else { 0.0 };
                -28.0 + syll + 1.5 * (t * 0.7 * std::f64::consts::PI / 180.0).sin()
            })
            .collect();
        let mut h = RollingQuantile::new(LIVE_Q_WINDOW_FRAMES);
        let mut all: Vec<f64> = Vec::new();
        let mut max_diff = 0.0f64;
        // The reference (full sort) is computed every 100 frames -- computing it per frame is exactly the O(n²logn) slow path that was fixed, and the test
        // would never finish; sampled comparison is enough to verify the ±0.5 dB bound
        for (k, &x) in env.iter().enumerate() {
            h.push(x);
            all.push(x);
            if k % 100 == 99 {
                let d = (h.percentile(99.0) - percentile_linear(&all, 99.0)).abs();
                max_diff = max_diff.max(d);
            }
        }
        assert!(
            max_diff <= 0.5,
            "the percentile difference over a long burst should be <= 0.5 dB; got {max_diff:.4}"
        );
        // Eviction correctness: feed 4000 ascending frames only, and the window should hold just the most recent 3000 (min = 1001)
        let mut h2 = RollingQuantile::new(LIVE_Q_WINDOW_FRAMES);
        for i in 0..4000i64 {
            h2.push(i as f64);
        }
        assert_eq!(h2.total(), 4000);
        assert_eq!(
            h2.percentile(0.0),
            1000.0,
            "the oldest 1000 frames should be evicted"
        );
        assert_eq!(h2.percentile(100.0), 3999.0);
    }

    /// The same 5-frame centred smoothing as NucleiLive, delayed by 2 frames (causal): smoothed[i] = mean(raw[i-2..=i+2])
    fn feed_env_causal(ctr: &mut LiveCounter, env: &[f64]) {
        for i in 0..env.len() {
            if i + 2 > env.len() - 1 {
                break;
            }
            let s0 = i.saturating_sub(2);
            // 5-frame centred smoothing: 'same' semantics pad the edges with zeros and the denominator is always 5
            let x = env[s0..=i + 2].iter().sum::<f64>() / 5.0;
            ctr.feed(i, x);
        }
        ctr.close();
    }
}
