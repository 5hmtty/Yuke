use super::*;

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

pub(super) struct LiveCounter {
    valley_db: f64,
    early_db: f64,
    min_dist: usize,
    thr_q: f64,
    rel_db: f64,
    diag: bool,
    hist: RollingQuantile, // Rolling high-percentile window over the burst's consumed smoothed frames (capped at 30 s, see RollingQuantile)
    pub(super) sess_q: RollingQuantile, // Session-level rolling high percentile (persists across bursts; the session side of thr = max(burst, session) - rel).
    pub(super) hold: Option<(usize, f64, f64)>,
    held: Option<(usize, f64)>, // Confirmed nucleus held for release (shallow valley; superseded by a peak at least sup_db higher)
    hold_until: usize,
    cand: Option<(usize, f64, f64)>, // (peak frame, peak height, v_at_peak snapshot) -- the snapshot travels with the candidate:
    vmin: f64,
    absorbing: bool,
    baseline: f64, // Absorb-domain baseline = height of the last emitted nucleus
    cluster_min: f64,
    /// Absorb-cluster entry frame (used by the 2-stall collection); None = not inside the absorb domain
    absorbing_start: Option<usize>,
    /// Maximum duration of the absorb domain in frames (2; production overrides it from NucleiParams.absorb_max_frames, 0 = off)
    pub(super) absorb_max_frames: usize,
    last_emit: Option<(usize, f64)>,
    v_since_emit: f64,
    last_x: Option<f64>, // Previous smoothed value (a candidate opens only on a rising edge, suppressing falling-edge phantom peaks)
    pub(super) emitted: Vec<(usize, f64)>,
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
            absorbing: false,
            baseline: 0.0,
            cluster_min: f64::INFINITY,
            absorbing_start: None,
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
        self.absorbing = false;
        self.cluster_min = f64::INFINITY;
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
        if let Some((pf, h)) = self.held.take() {
            if self.diag {
                eprintln!("[nlive] release pf={pf} h={h:.1}");
            }
            self.emitted.push((pf, h));
            self.last_emit = Some((pf, h));
        }
    }

    /// A held nucleus is superseded by a clearly higher new peak (an intra-character pulse merging into the later peak): the hold is withdrawn and the absorb domain reset
    fn cancel_held(&mut self) {
        if self.diag {
            eprintln!(
                "[nlive] supersede-cancel pf={}",
                self.held.map(|h| h.0).unwrap_or(0)
            );
        }
        self.held = None;
        self.absorbing = false;
        self.cluster_min = f64::INFINITY;
    }

    /// Candidate confirmation (shared by the deep-valley, early and close paths): first the valley-snapshot depth check (tail ripples merge back into the previous nucleus),
    /// then per the hold setting: a shallow valley (below hold_max_depth) is held pending supersession, a deep valley is a real boundary and emits immediately.
    /// Returns whether it was confirmed (emitted or held).
    fn confirm(&mut self, ci: usize, ch: f64, i: usize, cap: f64, conf_depth: f64) -> bool {
        if ch - cap < self.valley_db {
            if self.diag {
                eprintln!("[nlive] tail-ripple drop pf={ci} h={ch:.1} v={cap:.1}");
            }
            return false;
        }
        self.release_held(); // Preserve order: release the older held nucleus first
        match self.hold {
            Some((hf, _, hmd)) if conf_depth < hmd => {
                self.held = Some((ci, ch));
                self.hold_until = i + hf;
                self.last_emit = Some((ci, ch));
                self.v_since_emit = f64::INFINITY;
                if self.diag {
                    eprintln!("[nlive] hold pf={ci} h={ch:.1} until={}", i + hf);
                }
            }
            _ => self.emit((ci, ch)),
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
        if let Some((_, sup_db, _)) = self.hold {
            if let Some((_, hh)) = self.held {
                if x >= hh + sup_db && hh - self.v_since_emit < self.hold_max_depth() {
                    self.cancel_held();
                }
            }
        }
        if x < thr {
            if let Some((ci, ch, cap)) = self.cand {
                self.vmin = self.vmin.min(x);
                if ch - self.vmin >= self.valley_db {
                    self.cand = None;
                    self.absorbing = false;
                    self.absorbing_start = None;
                    self.confirm(ci, ch, i, cap, ch - self.vmin);
                }
            }
            return;
        }
        if self.absorbing {
            self.cluster_min = self.cluster_min.min(x);
            if self.baseline - self.cluster_min >= self.valley_db {
                self.absorbing = false; // The cluster closed; fall through to the normal logic below
            } else if self.absorb_max_frames > 0
                && self
                    .absorbing_start
                    .map_or(false, |a0| i - a0 >= self.absorb_max_frames)
            {
                self.absorbing = false;
                self.absorbing_start = None;
            } else {
                return; // Absorb a shallow-valley peak of the same cluster (serial equivalent of the offline merge rule)
            }
        }
        match self.cand {
            Some((ci, ch, cap)) => {
                self.vmin = self.vmin.min(x);
                if ch - self.vmin >= self.valley_db {
                    // Deep-valley confirmation of the previous peak (the pre-emission valley-snapshot check happens inside confirm)
                    let conf_depth = ch - self.vmin;
                    self.cand = None;
                    self.absorbing = false;
                    self.absorbing_start = None;
                    if self.confirm(ci, ch, i, cap, conf_depth)
                        && i.abs_diff(ci) >= self.min_dist
                        && rising
                    {
                        self.cand = Some((i, x, self.v_since_emit));
                        self.vmin = x;
                    }
                } else if x > ch {
                    self.cand = Some((i, x, self.v_since_emit));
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
                    if self.confirm(ci, ch, i, cap, conf_depth) {
                        self.absorbing = true;
                        self.absorbing_start = Some(i);
                        self.baseline = ch;
                        self.cluster_min = self.vmin;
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
                    Some((li, _)) => i.abs_diff(li) >= self.min_dist,
                    None => true,
                };
                if ok && rising {
                    if self.diag {
                        eprintln!("[nlive] cand-open i={i} x={x:.1} thr={thr:.1}");
                    }
                    self.cand = Some((i, x, self.v_since_emit));
                    self.vmin = x;
                }
            }
        }
    }

    fn hold_max_depth(&self) -> f64 {
        self.hold.map(|(_, _, d)| d).unwrap_or(f64::INFINITY)
    }

    fn emit(&mut self, p: (usize, f64)) {
        self.v_since_emit = f64::INFINITY;
        if self.diag {
            eprintln!(
                "[nlive] emit pf={} h={:.1} (cand={:?} absorbing={})",
                p.0,
                p.1,
                self.cand.map(|c| c.0),
                self.absorbing
            );
        }
        self.emitted.push(p);
        self.last_emit = Some(p);
    }

    /// Burst close / stream end: pending candidates run the depth check before emitting (tail ripples merge back into the previous nucleus; same merge rule as the full version);
    /// a held nucleus has no future frames to be superseded by, so it is emitted too (in order: whichever was held first goes first)
    pub(super) fn close(&mut self) {
        if let Some((pf, h, cap)) = self.cand.take() {
            if h - cap >= self.valley_db {
                self.release_held();
                self.emit((pf, h));
            } else if self.diag {
                eprintln!("[nlive] tail-ripple drop-close pf={pf} h={h:.1} v={cap:.1}");
            }
        }
        self.release_held();
    }
}
