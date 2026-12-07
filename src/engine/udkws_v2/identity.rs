//! Identity matching and emission for the nuclei route.
//!
//! Two halves that always travel together:
//!
//! - **Scoring**: per-nucleus pooled cosine against the command centroid, plus word-instance
//!   sequence scoring (fast per-position cosine, banded DTW as the tolerant fallback).
//! - **Emission**: the grouped fallback and the staging protocol that lets the live path emit
//!   groups before the burst is closed (count-equivalent to replay's full grouping).

use super::kernels::l2_normalize;
use super::{CmdSeqTemplate, CommandTemplate};

/// One accepted word instance (including report-segment time; sec is snapshotted on acceptance so row trimming cannot invalidate it)
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Accepted {
    pub(super) score: f64,
    pub(super) peak_frame: usize,
    pub(super) cmd: usize,
    pub(super) start_sec: f32,
    pub(super) end_sec: f32,
}

/// The unemitted tail of one burst: always a single same-command run.
#[cfg(test)]
#[derive(Debug)]
pub(super) struct StagedRun {
    pub(super) burst_seq: u64,
    pub(super) nuclei: Vec<NucJudged>,
}

/// Judged identity of one syllable nucleus. With sequence templates there is also emb = the L2-normalized mean embedding of the
/// identity window (same row-mean as pooled_cos), used for word-instance sequence scoring (shared by replay finish_nuclei and live staging).
#[derive(Debug)]
pub(super) struct NucJudged {
    pub(super) pf: usize, // Peak frame (absolute frame number on the 10 ms grid)
    pub(super) cmd: usize, // Command chosen by identity scoring (index into cmds/templates)
    pub(super) score: f64, // Identity-window pooled_cos (already above min_conf)
    pub(super) start: f32, // Report segment start (τ−0.04)
    pub(super) end: f32,   // Report segment end (τ+0.04)
    pub(super) emb: Vec<f32>,
}

/// Emission context (shared by the old test-only staging path).
#[cfg(test)]
pub(super) struct EmitCtx<'a> {
    /// Per-command templates, aligned with `cmds`
    pub(super) templates: &'a [CommandTemplate],
    pub(super) min_conf: f64,
    pub(super) force_dtw: bool,
    pub(super) diag: bool,
    pub(super) cmds: &'a [String],
}

#[cfg(test)]
impl EmitCtx<'_> {
    /// Expected nucleus count of `cmd` (1 when the index is out of range: never merge on bad input).
    fn exp(&self, cmd: usize) -> usize {
        self.templates.get(cmd).map_or(1, |t| t.exp_nuclei).max(1)
    }

    /// Sequence template of `cmd`, if it is a sequence command.
    fn seq(&self, cmd: usize) -> Option<&CmdSeqTemplate> {
        self.templates.get(cmd).and_then(|t| t.seq.as_ref())
    }
}

// -- scoring primitives --

/// Per-nucleus identity: row mean over [g0,g1) using the prefix sums cs, raw cosine against the centroid (no gating)
pub(super) fn pooled_cos(cs: &[Vec<f64>], g0: usize, g1: usize, centroid: &[f32]) -> f64 {
    let g0 = g0.min(cs.len().saturating_sub(1));
    let g1 = g1.min(cs.len().saturating_sub(1)).max(g0);
    if g1 <= g0 {
        return -1.0;
    }
    let hi = &cs[g1];
    let lo = &cs[g0];
    let inv = 1.0 / (g1 - g0) as f64;
    let mut dot = 0.0f64;
    let mut nrm = 0.0f64;
    for d in 0..centroid.len() {
        let m = (hi[d] - lo[d]) * inv;
        dot += m * centroid[d] as f64;
        nrm += m * m;
    }
    let nrm = nrm.sqrt();
    if nrm > 0.0 { dot / nrm } else { -1.0 }
}

/// Identity-window mean embedding (the same [g0,g1) row mean as pooled_cos, L2-normalized, f32 precision).
/// Used for word-instance sequence alignment (nucleus-window embedding vs per-character centroids); sharing the window with
/// identity scoring keeps the sequence alignment window bit-identical to the "one vote per nucleus" decision window.
pub(super) fn window_embedding(cs: &[Vec<f64>], g0: usize, g1: usize, dim: usize) -> Option<Vec<f32>> {
    let g0 = g0.min(cs.len().saturating_sub(1));
    let g1 = g1.min(cs.len().saturating_sub(1)).max(g0);
    if g1 <= g0 || dim == 0 {
        return None;
    }
    let hi = &cs[g1];
    let lo = &cs[g0];
    let inv = 1.0 / (g1 - g0) as f64;
    let mut m = vec![0.0f32; dim];
    for d in 0..dim {
        m[d] = ((hi[d] - lo[d]) * inv) as f32;
    }
    l2_normalize(&mut m);
    Some(m)
}

/// Cosine of two L2-normalized f32 vectors (defensive re-normalization: embeddings come from l2_normalize, this is a backstop).
pub(super) fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    let d = na.sqrt() * nb.sqrt();
    if d > 0.0 { dot / d } else { -1.0 }
}

// -- Multi-nucleus prefix alignment --

/// One nucleus observation for the multi-nucleus path. The embedding is the same identity-window
/// row mean used by `pooled_cos`, so position templates and runtime windows stay comparable.
#[derive(Debug, Clone)]
pub(super) struct NucObs {
    pub(super) pf: usize,
    pub(super) emb: Vec<f32>,
    pub(super) start: f32,
    pub(super) end: f32,
}

/// Alignment summary for one reference sequence from one start nucleus to the current end.
#[derive(Debug, Clone, Copy)]
pub(super) struct PrefixScore {
    pub(super) mean: f64,
    pub(super) weakest: f64,
    pub(super) k: usize,
    pub(super) last_idx: usize,
    pub(super) diag: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrefixOutcome {
    /// Best complete alignment (all reference positions reached, with at least `min_diag` matches).
    pub(super) full: Option<PrefixScore>,
    /// Best prefix that still has at least `min_diag` diagonal matches (early-emission candidate).
    pub(super) matched: Option<PrefixScore>,
    /// Highest `weakest` over every reachable prefix path; the command stays alive when this
    /// clears `weak_floor`.
    pub(super) max_weakest: f64,
}

/// A word instance chosen by the multi-nucleus judge. `match_idx` is the last diagonal match
/// (the refractory anchor); `end_idx` is the last nucleus consumed by the decision.
#[derive(Debug, Clone, Copy)]
pub(super) struct WordHit {
    pub(super) start_idx: usize,
    pub(super) end_idx: usize,
    pub(super) match_idx: usize,
    pub(super) cmd: usize,
    pub(super) score: f64,
    pub(super) k: usize,
    pub(super) ref_len: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum MultiDecision {
    Complete(WordHit),
    Early(WordHit),
    Wait,
    DropEarliest,
}

#[derive(Debug, Clone)]
pub(super) struct CloseResult {
    pub(super) hits: Vec<WordHit>,
    pub(super) rejected: u64,
}

const MULTI_BAND: usize = 1;

/// One DP cell for a fixed (nucleus index, reference position, diagonal count). Absorbed and
/// skipped steps are free: they change reachability only, never `sum` or `min_cos`, so the mean
/// stays the average of diagonal matches (design §4.3.2).
#[derive(Clone, Copy)]
struct Cell {
    sum: f64,
    min_cos: f64,
    last: usize,
}

fn better_cell(a: Option<Cell>, b: Cell) -> Cell {
    let Some(a) = a else { return b };
    if b.sum > a.sum + 1e-12 {
        b
    } else if (b.sum - a.sum).abs() <= 1e-12 {
        if b.min_cos > a.min_cos + 1e-12 {
            b
        } else if (b.min_cos - a.min_cos).abs() <= 1e-12 && b.last > a.last {
            b
        } else {
            a
        }
    } else {
        a
    }
}

fn score_of(c: Cell, k: usize, diag: usize) -> PrefixScore {
    PrefixScore {
        mean: c.sum / diag as f64,
        weakest: c.min_cos,
        k,
        last_idx: c.last,
        diag,
    }
}

fn better_prefix(a: Option<PrefixScore>, b: PrefixScore) -> PrefixScore {
    let Some(a) = a else { return b };
    if b.mean > a.mean + 1e-12 {
        b
    } else if (b.mean - a.mean).abs() <= 1e-12 && (b.diag, b.k) > (a.diag, a.k) {
        b
    } else {
        a
    }
}

/// Reusable flat DP buffer for `prefix_align`. One scratch per judge call avoids allocating a
/// matrix for every command/reference/start.
#[derive(Default)]
pub(super) struct AlignScratch {
    cells: Vec<Option<Cell>>,
}

/// Band-1 prefix alignment of `obs[start..]` against one reference sequence.
///
/// The DP keeps one best cell per diagonal count: a skip can reach a cell with fewer matches and a
/// higher mean, and a single-best DP would let it hide a legal all-diagonal path. Absorb/skip steps
/// are free; `min_diag` stops a short utterance from completing a multi-syllable reference through
/// skips alone.
pub(super) fn prefix_align(
    obs: &[NucObs],
    start: usize,
    ref_seq: &[Vec<f32>],
    scratch: &mut AlignScratch,
) -> PrefixOutcome {
    let n = obs.len().saturating_sub(start);
    let l = ref_seq.len();
    if n == 0 || l == 0 {
        return PrefixOutcome {
            max_weakest: f64::NEG_INFINITY,
            ..PrefixOutcome::default()
        };
    }
    let w = l + 1;
    let stride = w * (l + 1);
    scratch.cells.clear();
    scratch.cells.resize((n + 1) * stride, None);
    let idx = |i: usize, k: usize, d: usize| i * stride + k * (l + 1) + d;
    scratch.cells[idx(0, 0, 0)] = Some(Cell {
        sum: 0.0,
        min_cos: f64::INFINITY,
        last: start,
    });
    for i in 0..=n {
        for k in 0..=l {
            if i.abs_diff(k) > MULTI_BAND || (i == 0 && k == 0) {
                continue;
            }
            for d in 0..=i.min(k) {
                let mut best: Option<Cell> = None;
                if i > 0 && k > 0 && d > 0 {
                    if let Some(prev) = scratch.cells[idx(i - 1, k - 1, d - 1)] {
                        let c = cosine_f32(&obs[start + i - 1].emb, &ref_seq[k - 1]);
                        best = Some(Cell {
                            sum: prev.sum + c,
                            min_cos: prev.min_cos.min(c),
                            last: start + i - 1,
                        });
                    }
                }
                if i > 0 {
                    if let Some(prev) = scratch.cells[idx(i - 1, k, d)] {
                        best = Some(better_cell(best, prev));
                    }
                }
                if k > 0 {
                    if let Some(prev) = scratch.cells[idx(i, k - 1, d)] {
                        best = Some(better_cell(best, prev));
                    }
                }
                scratch.cells[idx(i, k, d)] = best;
            }
        }
    }
    let min_d = min_diag(l);
    let mut full: Option<PrefixScore> = None;
    let mut matched: Option<PrefixScore> = None;
    let mut max_weakest = f64::NEG_INFINITY;
    for k in 0..=l {
        for d in 1..=k.min(n) {
            let Some(c) = scratch.cells[idx(n, k, d)] else {
                continue;
            };
            let s = score_of(c, k, d);
            max_weakest = max_weakest.max(s.weakest);
            if d >= min_d {
                matched = Some(better_prefix(matched, s));
                if k == l {
                    full = Some(better_prefix(full, s));
                }
            }
        }
    }
    PrefixOutcome {
        full,
        matched,
        max_weakest,
    }
}

fn min_diag(l: usize) -> usize {
    if l >= 2 { 2 } else { 1 }
}

pub(super) fn command_ref_count(t: &CommandTemplate) -> usize {
    t.seq
        .as_ref()
        .map(|s| s.recs.len())
        .filter(|&n| n > 0)
        .unwrap_or(1)
}

pub(super) fn command_ref(t: &CommandTemplate, idx: usize) -> &[Vec<f32>] {
    match &t.seq {
        Some(s) if !s.recs.is_empty() => &s.recs[idx],
        _ => std::slice::from_ref(&t.centroid),
    }
}

/// Highest cosine over every reference position of a command at one row window; used by the
/// burst plateau mask so a multi-syllable command can open a burst before its whole centroid fits.
pub(super) fn max_position_cos(
    cs: &[Vec<f64>],
    g0: usize,
    g1: usize,
    t: &CommandTemplate,
) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for r in 0..command_ref_count(t) {
        for c in command_ref(t, r) {
            best = best.max(pooled_cos(cs, g0, g1, c));
        }
    }
    if best.is_finite() {
        best
    } else {
        pooled_cos(cs, g0, g1, &t.centroid)
    }
}

fn max_position0_cos(emb: &[f32], t: &CommandTemplate) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for r in 0..command_ref_count(t) {
        if let Some(c) = command_ref(t, r).first() {
            best = best.max(cosine_f32(emb, c));
        }
    }
    if best.is_finite() {
        best
    } else {
        cosine_f32(emb, &t.centroid)
    }
}

fn better_full(a: Option<WordHit>, b: WordHit) -> WordHit {
    let Some(a) = a else { return b };
    if b.start_idx != a.start_idx {
        return if b.start_idx < a.start_idx { b } else { a };
    }
    if b.ref_len != a.ref_len {
        return if b.ref_len < a.ref_len { b } else { a };
    }
    if (b.score - a.score).abs() > 1e-12 {
        return if b.score > a.score { b } else { a };
    }
    if b.cmd < a.cmd { b } else { a }
}

fn better_early(a: Option<WordHit>, b: WordHit) -> WordHit {
    let Some(a) = a else { return b };
    if (b.score - a.score).abs() > 1e-12 {
        return if b.score > a.score { b } else { a };
    }
    if b.start_idx < a.start_idx {
        b
    } else {
        a
    }
}

/// Whole-word margin required between near-duplicate commands completing at the same start.
const WHOLE_MARGIN: f64 = 0.1;

/// Pick among complete hits. Single-character commands keep the shortest-reference priority;
/// multiple multi-character commands must be separated by the whole-word cosine margin, otherwise
/// no hit is returned and the caller waits or rejects instead of guessing.
fn pick_full(
    cands: &[WordHit],
    obs: &[NucObs],
    word_gate: Option<&WordGate<'_>>,
) -> Option<WordHit> {
    let earliest = cands.iter().map(|h| h.start_idx).min()?;
    let mut by_cmd: Vec<Option<WordHit>> = Vec::new();
    for &h in cands.iter().filter(|h| h.start_idx == earliest) {
        if by_cmd.len() <= h.cmd {
            by_cmd.resize(h.cmd + 1, None);
        }
        by_cmd[h.cmd] = Some(better_full(by_cmd[h.cmd], h));
    }
    let group: Vec<WordHit> = by_cmd.into_iter().flatten().collect();
    let fallback =
        |g: &[WordHit]| g.iter().fold(None, |acc, &h| Some(better_full(acc, h)));
    if group.iter().any(|h| h.ref_len == 1) {
        return fallback(
            &group
                .iter()
                .filter(|h| h.ref_len == 1)
                .copied()
                .collect::<Vec<_>>(),
        );
    }
    let mut gated = Vec::with_capacity(group.len());
    for &h in &group {
        let Some(g) = gate_value(word_gate, obs, h.start_idx, h.match_idx, h.cmd) else {
            return fallback(&group);
        };
        gated.push((h, g));
    }
    if gated.len() >= 2 {
        gated.sort_by(|a, b| b.1.total_cmp(&a.1));
        if gated[0].1 - gated[1].1 < WHOLE_MARGIN {
            return None;
        }
        return Some(gated[0].0);
    }
    fallback(&group)
}

/// Global-vs-global check: pooled cosine over the whole word span against the command's
/// whole-word centroid. Returned as a value so the caller can use it as a separate accept route;
/// `None` means the row window is unavailable and that route cannot fire.
pub(super) type WordGate<'a> = dyn Fn(usize, usize, usize) -> Option<f64> + 'a;

fn gate_value(
    word_gate: Option<&WordGate<'_>>,
    obs: &[NucObs],
    start_idx: usize,
    last_idx: usize,
    cmd: usize,
) -> Option<f64> {
    word_gate.and_then(|g| g(obs[start_idx].pf, obs[last_idx].pf, cmd))
}

#[allow(clippy::too_many_arguments)]
fn consider_ref(
    obs: &[NucObs],
    seg_start: usize,
    j: usize,
    cmd: usize,
    ref_seq: &[Vec<f32>],
    min_conf: f64,
    weak_floor: f64,
    early_emit: bool,
    word_gate: Option<&WordGate<'_>>,
    best_full: &mut Option<WordHit>,
    best_early: &mut Option<WordHit>,
    alive: &mut bool,
    max_l: &mut usize,
    scratch: &mut AlignScratch,
) {
    let l = ref_seq.len();
    if l == 0 {
        return;
    }
    *max_l = (*max_l).max(l);
    for s in seg_start..=j {
        if j - s + 1 > l + MULTI_BAND {
            continue;
        }
        let out = prefix_align(obs, s, ref_seq, scratch);
        if out.max_weakest >= weak_floor {
            *alive = true;
        }
        if early_emit && l >= 2 {
            if let Some(p) = out.matched {
                if p.mean >= min_conf && p.weakest >= weak_floor {
                    let hit = WordHit {
                        start_idx: s,
                        end_idx: j,
                        match_idx: p.last_idx,
                        cmd,
                        score: p.mean,
                        k: p.k,
                        ref_len: l,
                    };
                    *best_early = Some(better_early(best_early.take(), hit));
                }
            }
        }
        if let Some(f) = out.full {
            let local_ok = f.mean >= min_conf && f.weakest >= weak_floor;
            let whole_ok = l >= 2
                && f.weakest >= weak_floor
                && gate_value(word_gate, obs, s, f.last_idx, cmd).is_some_and(|g| g >= min_conf);
            if local_ok || whole_ok {
                let hit = WordHit {
                    start_idx: s,
                    end_idx: j,
                    match_idx: f.last_idx,
                    cmd,
                    score: f.mean,
                    k: l,
                    ref_len: l,
                };
                *best_full = Some(better_full(best_full.take(), hit));
            }
        }
    }
}

/// Decide what the multi-nucleus lane does with the current burst prefix.
pub(super) fn judge_multi(
    obs: &[NucObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    early_emit: bool,
    word_gate: Option<&WordGate<'_>>,
    scratch: &mut AlignScratch,
) -> MultiDecision {
    judge_multi_inner(
        obs,
        seg_start,
        templates,
        min_conf,
        weak_floor,
        early_emit,
        word_gate,
        1,
        None,
        scratch,
    )
}

/// Same as `judge_multi`, but only templates marked in `lane` participate. Used to split the
/// nucleus lane (single-syllable / forced-single commands) from the row lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn judge_multi_with_lane(
    obs: &[NucObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    early_emit: bool,
    word_gate: Option<&WordGate<'_>>,
    lane: &[bool],
    scratch: &mut AlignScratch,
) -> MultiDecision {
    judge_multi_inner(
        obs,
        seg_start,
        templates,
        min_conf,
        weak_floor,
        early_emit,
        word_gate,
        1,
        Some(lane),
        scratch,
    )
}

/// Judge while a single-syllable hit is held: single-character references are ignored so the held
/// syllable can still be claimed by a longer command (trailing absorbs would otherwise keep the
/// shorter command winning the "same start, shortest reference" tie).
pub(super) fn judge_multi_longer(
    obs: &[NucObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    early_emit: bool,
    word_gate: Option<&WordGate<'_>>,
    scratch: &mut AlignScratch,
) -> MultiDecision {
    judge_multi_inner(
        obs,
        seg_start,
        templates,
        min_conf,
        weak_floor,
        early_emit,
        word_gate,
        2,
        None,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn judge_multi_inner(
    obs: &[NucObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    early_emit: bool,
    word_gate: Option<&WordGate<'_>>,
    min_ref_len: usize,
    lane: Option<&[bool]>,
    scratch: &mut AlignScratch,
) -> MultiDecision {
    if obs.is_empty() || seg_start >= obs.len() {
        return MultiDecision::Wait;
    }
    let j = obs.len() - 1;
    let mut per_cmd: Vec<Option<WordHit>> = vec![None; templates.len()];
    let mut best_early: Option<WordHit> = None;
    let mut alive = vec![false; templates.len()];
    let mut max_l = 1usize;
    for (ci, t) in templates.iter().enumerate() {
        if lane.is_some_and(|l| !l[ci]) {
            continue;
        }
        for r in 0..command_ref_count(t) {
            let ref_seq = command_ref(t, r);
            if ref_seq.len() < min_ref_len {
                continue;
            }
            consider_ref(
                obs,
                seg_start,
                j,
                ci,
                ref_seq,
                min_conf,
                weak_floor,
                early_emit,
                word_gate,
                &mut per_cmd[ci],
                &mut best_early,
                &mut alive[ci],
                &mut max_l,
                scratch,
            );
        }
    }
    let cands: Vec<WordHit> = per_cmd.into_iter().flatten().collect();
    if let Some(hit) = pick_full(&cands, obs, word_gate) {
        return MultiDecision::Complete(hit);
    }
    if early_emit {
        let alive_cmds: Vec<usize> = alive
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect();
        if alive_cmds.len() == 1 {
            if let Some(hit) = best_early {
                if hit.cmd == alive_cmds[0] {
                    return MultiDecision::Early(hit);
                }
            }
        }
    }
    if !alive.iter().any(|&a| a) && j - seg_start + 1 > max_l + MULTI_BAND {
        return MultiDecision::DropEarliest;
    }
    MultiDecision::Wait
}

/// Burst-close fallback: emit the best strong prefix, then per-nucleus single evidence, then
/// reject the rest.
pub(super) fn judge_multi_close(
    obs: &[NucObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    word_gate: Option<&WordGate<'_>>,
) -> CloseResult {
    judge_multi_close_inner(
        obs, seg_start, templates, min_conf, weak_floor, word_gate, None,
    )
}

/// Same as `judge_multi_close`, but only templates marked in `lane` participate.
pub(super) fn judge_multi_close_with_lane(
    obs: &[NucObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    word_gate: Option<&WordGate<'_>>,
    lane: &[bool],
) -> CloseResult {
    judge_multi_close_inner(
        obs,
        seg_start,
        templates,
        min_conf,
        weak_floor,
        word_gate,
        Some(lane),
    )
}

fn judge_multi_close_inner(
    obs: &[NucObs],
    mut seg_start: usize,
    templates: &[CommandTemplate],
    min_conf: f64,
    weak_floor: f64,
    word_gate: Option<&WordGate<'_>>,
    lane: Option<&[bool]>,
) -> CloseResult {
    let mut hits = Vec::new();
    let mut rejected = 0u64;
    let mut scratch = AlignScratch::default();
    while seg_start < obs.len() {
        let j = obs.len() - 1;
        let mut cands: Vec<WordHit> = Vec::new();
        for (ci, t) in templates.iter().enumerate() {
            if lane.is_some_and(|l| !l[ci]) {
                continue;
            }
            for r in 0..command_ref_count(t) {
                let ref_seq = command_ref(t, r);
                let l = ref_seq.len();
                if l == 0 {
                    continue;
                }
                for s in seg_start..=j {
                    if j - s + 1 > l + MULTI_BAND {
                        continue;
                    }
                    let out = prefix_align(obs, s, ref_seq, &mut scratch);
                    if let Some(p) = out.matched {
                        let local_ok = p.mean >= min_conf && p.weakest >= weak_floor;
                        let whole_ok = l >= 2
                            && p.k == l
                            && p.weakest >= weak_floor
                            && gate_value(word_gate, obs, s, p.last_idx, ci)
                                .is_some_and(|g| g >= min_conf);
                        if local_ok || whole_ok {
                            cands.push(WordHit {
                                start_idx: s,
                                end_idx: p.last_idx,
                                match_idx: p.last_idx,
                                cmd: ci,
                                score: p.mean,
                                k: p.k,
                                ref_len: l,
                            });
                        }
                    }
                }
            }
        }
        if !cands.is_empty() {
            let earliest = cands.iter().map(|h| h.start_idx).min().unwrap();
            let group: Vec<WordHit> = cands
                .iter()
                .filter(|h| h.start_idx == earliest)
                .copied()
                .collect();
            if group.iter().all(|h| h.k == h.ref_len) {
                if let Some(hit) = pick_full(&group, obs, word_gate) {
                    let next = (hit.match_idx + 1).max(seg_start + 1);
                    hits.push(hit);
                    seg_start = next;
                    continue;
                }
                // Ambiguous near-duplicates at burst close: reject instead of guessing.
                let consume = group
                    .iter()
                    .map(|h| h.match_idx + 1)
                    .max()
                    .unwrap()
                    .max(seg_start + 1);
                rejected += (consume - seg_start) as u64;
                seg_start = consume;
                continue;
            }
            let hit = group
                .iter()
                .fold(None, |acc, &h| Some(better_full(acc, h)))
                .unwrap();
            let next = (hit.match_idx + 1).max(seg_start + 1);
            hits.push(hit);
            seg_start = next;
            continue;
        }
        let mut emitted = false;
        for i in seg_start..obs.len() {
            let mut best_single: Option<(f64, usize)> = None;
            for (ci, t) in templates.iter().enumerate() {
                if lane.is_some_and(|l| !l[ci]) {
                    continue;
                }
                let score = max_position0_cos(&obs[i].emb, t);
                if score >= min_conf
                    && best_single.is_none_or(|(best, _)| score > best)
                {
                    best_single = Some((score, ci));
                }
            }
            if let Some((score, cmd)) = best_single {
                rejected += (i - seg_start) as u64;
                hits.push(WordHit {
                    start_idx: i,
                    end_idx: i,
                    match_idx: i,
                    cmd,
                    score,
                    k: 1,
                    ref_len: 1,
                });
                seg_start = i + 1;
                emitted = true;
                break;
            }
        }
        if !emitted {
            rejected += (obs.len() - seg_start) as u64;
            break;
        }
    }
    CloseResult { hits, rejected }
}

// -- Row-stream DTW (multi-syllable lane, design §15) --

/// One 80 ms row observation. `g` is the absolute row index, independent of st8 head trimming.
#[derive(Debug, Clone)]
pub(super) struct RowObs {
    pub(super) g: usize,
    pub(super) emb: Vec<f32>,
    pub(super) pf: usize,
    pub(super) start: f32,
    pub(super) end: f32,
}

/// A complete row-stream alignment. Indices are absolute row indices into the observation vector.
#[derive(Debug, Clone, Copy)]
pub(super) struct RowHit {
    pub(super) start_idx: usize,
    pub(super) end_idx: usize,
    pub(super) cmd: usize,
    pub(super) score: f64,
    pub(super) diag: usize,
    pub(super) phrase_len: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum RowDecision {
    Complete(RowHit),
    /// The earliest candidate group is ambiguous; consume through this absolute row.
    Reject(usize),
    Wait,
}

/// Prefix rows absorbed before matching starts (covers the burst-start walk-back).
const ROW_LEAD_CAP: usize = 8;
/// Weakest-window width on the template axis (about one syllable).
const ROW_SEG: usize = 3;
/// Contribution of a skipped template row (design §15.4.3; 0 = skips only lower the mean).
const ROW_SKIP_COS: f64 = 0.0;
const FROM_NONE: u8 = 0;
const FROM_DIAG: u8 = 1;
const FROM_ABSORB: u8 = 2;
const FROM_SKIP: u8 = 3;
const NO_ROW: usize = usize::MAX;

/// One cell of the row DP. `from` serves backtracking only; completion is decided by the forced
/// final diagonal, so a better absorb/skip arrival can never hide a complete path.
#[derive(Clone, Copy)]
struct RCell {
    sum: f64,
    min_cos: f64,
    diag: usize,
    from: u8,
    first_diag: usize,
}

#[derive(Default)]
pub(super) struct RowScratch {
    cells: Vec<Option<RCell>>,
    vals: Vec<f64>,
}

fn row_band(m: usize) -> usize {
    (m / 4).max(2)
}

fn row_min_diag(m: usize) -> usize {
    ((m as f64 * 0.6).ceil() as usize).max(2)
}

/// True when the remaining segment is longer than any completion could still start from within
/// the prefix budget; the caller can drop the earliest row and re-anchor.
pub(super) fn row_hopeless(seg_len: usize, max_m: usize) -> bool {
    max_m > 0 && seg_len > ROW_LEAD_CAP + max_m + row_band(max_m)
}

/// The band is relative to the first diagonal step, not to (0,0): prefix absorption moves the
/// start and must not eat the whole budget.
fn in_row_band(i: usize, k: usize, first_diag: usize, band: usize) -> bool {
    if first_diag == NO_ROW {
        return true;
    }
    (i - first_diag).abs_diff(k) <= band
}

fn better_rcell(a: Option<RCell>, b: RCell) -> RCell {
    let Some(a) = a else { return b };
    if b.sum > a.sum + 1e-12 {
        return b;
    }
    if (b.sum - a.sum).abs() > 1e-12 {
        return a;
    }
    if b.min_cos > a.min_cos + 1e-12 {
        return b;
    }
    if (b.min_cos - a.min_cos).abs() > 1e-12 {
        return a;
    }
    let (a_diag, b_diag) = (a.from == FROM_DIAG, b.from == FROM_DIAG);
    if a_diag != b_diag {
        return if b_diag { b } else { a };
    }
    if b.first_diag < a.first_diag {
        b
    } else {
        a
    }
}

fn better_row_hit(a: Option<RowHit>, b: RowHit) -> RowHit {
    let Some(a) = a else { return b };
    if b.start_idx != a.start_idx {
        return if b.start_idx < a.start_idx { b } else { a };
    }
    if b.phrase_len != a.phrase_len {
        return if b.phrase_len < a.phrase_len { b } else { a };
    }
    if (b.score - a.score).abs() > 1e-12 {
        return if b.score > a.score { b } else { a };
    }
    if b.end_idx != a.end_idx {
        return if b.end_idx < a.end_idx { b } else { a };
    }
    if b.cmd < a.cmd {
        b
    } else {
        a
    }
}

/// Weakest `ROW_SEG` consecutive template positions along the completion path. Skipped positions
/// enter the window as `ROW_SKIP_COS`, so skipping the discriminating syllable cannot hide it.
#[allow(clippy::too_many_arguments)]
fn row_path_min_seg(
    obs: &[RowObs],
    start: usize,
    mut i: usize,
    mut k: usize,
    final_cos: f64,
    tpl: &[Vec<f32>],
    cells: &[Option<RCell>],
    w: usize,
    vals: &mut Vec<f64>,
) -> f64 {
    let m = tpl.len();
    vals.clear();
    vals.resize(m, ROW_SKIP_COS);
    vals[m - 1] = final_cos;
    while k > 0 {
        let Some(c) = cells[i * w + k] else { break };
        match c.from {
            FROM_DIAG => {
                i -= 1;
                k -= 1;
                vals[k] = cosine_f32(&obs[start + i].emb, &tpl[k]);
            }
            FROM_SKIP => {
                k -= 1;
                vals[k] = ROW_SKIP_COS;
            }
            FROM_ABSORB => i -= 1,
            _ => break,
        }
    }
    let seg = ROW_SEG.min(m).max(1);
    let mut minseg = f64::INFINITY;
    for s in 0..=m - seg {
        let mean = vals[s..s + seg].iter().sum::<f64>() / seg as f64;
        minseg = minseg.min(mean);
    }
    if minseg.is_finite() {
        minseg
    } else {
        f64::NEG_INFINITY
    }
}

/// Best complete alignment of `obs[start..]` against one reference row sequence. Completion is
/// scanned over every consumed row `i` and requires a diagonal step into the last template row;
/// trailing silence therefore neither blocks nor enters the span. Returns absolute row indices.
#[allow(clippy::too_many_arguments)]
fn row_align(
    obs: &[RowObs],
    start: usize,
    tpl: &[Vec<f32>],
    cmd: usize,
    phrase_len: usize,
    min_conf: f64,
    seg_floor: f64,
    scratch: &mut RowScratch,
) -> Option<RowHit> {
    let m = tpl.len();
    let n = obs.len().saturating_sub(start);
    if m < 2 || n == 0 {
        return None;
    }
    let band = row_band(m);
    let lead = ROW_LEAD_CAP.min(n);
    let w = m + 1;
    scratch.cells.clear();
    scratch.cells.resize((n + 1) * w, None);
    for i in 0..=lead {
        scratch.cells[i * w] = Some(RCell {
            sum: 0.0,
            min_cos: f64::INFINITY,
            diag: 0,
            from: FROM_NONE,
            first_diag: NO_ROW,
        });
    }
    for i in 1..=n {
        let emb = &obs[start + i - 1].emb;
        for k in 1..=m {
            let mut best: Option<RCell> = None;
            if let Some(p) = scratch.cells[(i - 1) * w + (k - 1)] {
                let fd = if p.first_diag == NO_ROW {
                    i - 1
                } else {
                    p.first_diag
                };
                if in_row_band(i, k, fd, band) {
                    let c = cosine_f32(emb, &tpl[k - 1]);
                    best = Some(better_rcell(
                        best,
                        RCell {
                            sum: p.sum + c - ROW_SKIP_COS,
                            min_cos: p.min_cos.min(c),
                            diag: p.diag + 1,
                            from: FROM_DIAG,
                            first_diag: fd,
                        },
                    ));
                }
            }
            if let Some(p) = scratch.cells[(i - 1) * w + k] {
                // Before the first diagonal the only allowed movement is the lead_cap column,
                // otherwise a k >= 1 skip would grant an unbounded prefix for free.
                if p.first_diag != NO_ROW && in_row_band(i, k, p.first_diag, band) {
                    best = Some(better_rcell(
                        best,
                        RCell {
                            from: FROM_ABSORB,
                            ..p
                        },
                    ));
                }
            }
            if let Some(p) = scratch.cells[i * w + (k - 1)] {
                if in_row_band(i, k, p.first_diag, band) {
                    best = Some(better_rcell(
                        best,
                        RCell {
                            from: FROM_SKIP,
                            ..p
                        },
                    ));
                }
            }
            scratch.cells[i * w + k] = best;
        }
    }
    let min_diag = row_min_diag(m);
    let RowScratch { cells, vals } = scratch;
    let mut best_hit: Option<RowHit> = None;
    for i in 1..=n {
        let Some(p) = cells[(i - 1) * w + (m - 1)] else {
            continue;
        };
        let fd = if p.first_diag == NO_ROW {
            i - 1
        } else {
            p.first_diag
        };
        if !in_row_band(i, m, fd, band) {
            continue;
        }
        let c = cosine_f32(&obs[start + i - 1].emb, &tpl[m - 1]);
        let sum = p.sum + c - ROW_SKIP_COS;
        let diag = p.diag + 1;
        if diag < min_diag {
            continue;
        }
        let mean = (sum + ROW_SKIP_COS * m as f64) / m as f64;
        if mean < min_conf {
            continue;
        }
        let min_seg = row_path_min_seg(obs, start, i - 1, m - 1, c, tpl, cells, w, vals);
        if min_seg < seg_floor {
            continue;
        }
        best_hit = Some(better_row_hit(
            best_hit,
            RowHit {
                start_idx: start + fd,
                end_idx: start + i - 1,
                cmd,
                score: mean,
                diag,
                phrase_len,
            },
        ));
    }
    best_hit
}

/// Whole-word cosine over the aligned row span (the same-start margin input for `judge_rows`).
fn row_gate_cos(obs: &[RowObs], first: usize, last: usize, t: &CommandTemplate) -> Option<f64> {
    if first > last || last >= obs.len() || t.centroid.is_empty() {
        return None;
    }
    let mut mean = vec![0.0f32; t.centroid.len()];
    for o in &obs[first..=last] {
        for (a, b) in mean.iter_mut().zip(o.emb.iter()) {
            *a += *b;
        }
    }
    l2_normalize(&mut mean);
    Some(cosine_f32(&mean, &t.centroid))
}

/// Decide the row lane for the current segment. `lane_b[i]` selects the commands that use rows.
pub(super) fn judge_rows(
    obs: &[RowObs],
    seg_start: usize,
    templates: &[CommandTemplate],
    lane_b: &[bool],
    min_conf: f64,
    seg_floor: f64,
    scratch: &mut RowScratch,
) -> RowDecision {
    if seg_start >= obs.len() {
        return RowDecision::Wait;
    }
    let mut per_cmd: Vec<Option<RowHit>> = vec![None; templates.len()];
    for (ci, t) in templates.iter().enumerate() {
        if !lane_b[ci] {
            continue;
        }
        for r in &t.rows {
            if let Some(h) = row_align(
                obs,
                seg_start,
                r,
                ci,
                t.phrase_len,
                min_conf,
                seg_floor,
                scratch,
            ) {
                per_cmd[ci] = Some(better_row_hit(per_cmd[ci], h));
            }
        }
    }
    let cands: Vec<RowHit> = per_cmd.into_iter().flatten().collect();
    if cands.is_empty() {
        return RowDecision::Wait;
    }
    let earliest = cands.iter().map(|h| h.start_idx).min().unwrap();
    let group: Vec<RowHit> = cands
        .into_iter()
        .filter(|h| h.start_idx == earliest)
        .collect();
    if group.len() >= 2 {
        let mut gated: Vec<(RowHit, f64)> = group
            .iter()
            .filter_map(|h| {
                row_gate_cos(obs, h.start_idx, h.end_idx, &templates[h.cmd])
                    .map(|g| (*h, g))
            })
            .collect();
        if gated.len() >= 2 {
            gated.sort_by(|a, b| b.1.total_cmp(&a.1));
            if gated[0].1 - gated[1].1 < WHOLE_MARGIN {
                let consume = group.iter().map(|h| h.end_idx).max().unwrap();
                return RowDecision::Reject(consume);
            }
            return RowDecision::Complete(gated[0].0);
        }
    }
    let best = group
        .into_iter()
        .fold(None, |acc, h| Some(better_row_hit(acc, h)))
        .unwrap();
    RowDecision::Complete(best)
}

/// band-DTW (Sakoe-Chiba |i−j| ≤ band) alignment score: mean cosine along the optimal path (per-frame cosine of f32 embeddings,
/// 2-6 rows per nucleus or character, negligible cost). No feasible path (length gap exceeds the band) -> None.
pub(super) fn dtw_align_score(a: &[Vec<f32>], b: &[Vec<f32>], band: usize) -> Option<f64> {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 || n.max(m).saturating_sub(n.min(m)) > band {
        return None;
    }
    // dp[i][j] = (path cosine sum, path length), NEGINF = unreachable; the optimal mean compares sum/length
    let mut sum = vec![vec![f64::NEG_INFINITY; m]; n];
    let mut len = vec![vec![0usize; m]; n];
    for i in 0..n {
        for j in 0..m {
            if i.abs_diff(j) > band {
                continue;
            }
            let c = cosine_f32(&a[i], &b[j]);
            if i == 0 && j == 0 {
                sum[i][j] = c;
                len[i][j] = 1;
                continue;
            }
            let mut bs = 0.0f64;
            let mut bl = 0usize;
            for (pi, pj) in [
                (i.checked_sub(1), j.checked_sub(1)),
                (i.checked_sub(1), Some(j)),
                (Some(i), j.checked_sub(1)),
            ] {
                let (Some(pi), Some(pj)) = (pi, pj) else {
                    continue;
                };
                if sum[pi][pj] == f64::NEG_INFINITY {
                    continue;
                }
                if bl == 0 || sum[pi][pj] / len[pi][pj] as f64 > bs / bl as f64 {
                    bs = sum[pi][pj];
                    bl = len[pi][pj];
                }
            }
            if bl > 0 {
                sum[i][j] = bs + c;
                len[i][j] = bl + 1;
            }
        }
    }
    let (s, l) = (sum[n - 1][m - 1], len[n - 1][m - 1]);
    (l > 0).then_some(s / l as f64)
}

/// Word-instance sequence score against one template: returns (best score, mode, fast, dtw).
/// fast = mean cosine over equal-length per-position matches (only when every position clears min_conf);
/// dtw = band-1 alignment mean. force_dtw skips the fast path so live and replay agree on the mode.
/// How a sequence instance was scored. The two paths are not interchangeable: `Fast` requires an
/// equal-length alignment with every position above `min_conf`, `Dtw` tolerates extra nuclei.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SeqMode {
    Fast,
    Dtw,
}

impl SeqMode {
    fn as_str(self) -> &'static str {
        match self {
            SeqMode::Fast => "fast",
            SeqMode::Dtw => "dtw",
        }
    }
}

/// Score of one sequence-template instance, with the per-path scores the diagnostic line prints.
/// `score` is the one that decides; `fast`/`dtw` are `None` when that path found no feasible
/// alignment, which is exactly what the `[v2-seq]` line reports.
#[derive(Debug, Clone, Copy)]
pub(super) struct SeqScore {
    pub(super) score: f64,
    pub(super) mode: SeqMode,
    pub(super) fast: Option<f64>,
    pub(super) dtw: Option<f64>,
}

pub(super) fn seq_score_instance(
    emb: &[Vec<f32>],
    seq: &CmdSeqTemplate,
    min_conf: f64,
    force_dtw: bool,
) -> Option<SeqScore> {
    let mut fast: Option<f64> = None;
    let mut dtw: Option<f64> = None;
    for r in &seq.recs {
        if r.len() == emb.len() && emb.len() >= 2 {
            let mut sum = 0.0f64;
            let mut ok = true;
            for (e, t) in emb.iter().zip(r.iter()) {
                let c = cosine_f32(e, t);
                if c < min_conf {
                    ok = false;
                    break;
                }
                sum += c;
            }
            if ok {
                let s = sum / emb.len() as f64;
                if fast.map_or(true, |x| s > x) {
                    fast = Some(s);
                }
            }
        }
        if let Some(s) = dtw_align_score(emb, r, 1) {
            if dtw.map_or(true, |x| s > x) {
                dtw = Some(s);
            }
        }
    }
    let chosen = if force_dtw {
        dtw.map(|s| (s, SeqMode::Dtw))
    } else {
        fast.map(|s| (s, SeqMode::Fast))
            .or_else(|| dtw.map(|s| (s, SeqMode::Dtw)))
    };
    chosen.map(|(score, mode)| SeqScore {
        score,
        mode,
        fast,
        dtw,
    })
}

// -- grouping --

/// Grouping of a single-command run within the cap bound (the per-run body of merge_burst_groups; the emit_word_instance
/// fallback passes the cap straight in -- **never pass `&[cap]` as the per-cmd table**: indexing by cmd would pick the wrong entry).
/// Run precondition: non-empty and all the same command. Group score = max, start/t = first nucleus, end = last nucleus.
pub(super) fn merge_run_groups(run: &[NucJudged], cap: usize) -> Vec<Accepted> {
    let mut out = Vec::new();
    let cmd = run[0].cmd;
    let mut start = 0usize;
    while start < run.len() {
        // Greedy grouping: each group takes exactly min(remaining, cap) consecutive nuclei (same semantics as element-wise advancement)
        let end = (start + cap).min(run.len());
        // Group score = max (fold form; equivalent to element-wise comparison)
        let best = run[start..end]
            .iter()
            .fold(f64::NEG_INFINITY, |acc, n| acc.max(n.score));
        out.push(Accepted {
            score: best,
            peak_frame: run[start].pf,
            cmd,
            start_sec: run[start].start,
            end_sec: run[end - 1].end,
        });
        start = end;
    }
    out
}

/// Merged entry score = max within the group, start/t = first nucleus, end = last nucleus (a single-nucleus group passes through unchanged).
/// Non-streaming reference implementation, used only by tests to check the streaming `merge_run_groups`.
#[cfg(test)]
pub(super) fn merge_burst_groups(nucs: &[NucJudged], exp: &[usize]) -> Vec<Accepted> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < nucs.len() {
        let cmd = nucs[i].cmd;
        let cap = exp.get(cmd).copied().unwrap_or(1).max(1);
        let mut j = i;
        while j + 1 < nucs.len() && nucs[j + 1].cmd == cmd {
            j += 1;
        }
        out.extend(merge_run_groups(&nucs[i..=j], cap));
        i = j + 1;
    }
    out
}

// -- emission --

/// Evaluate one judged run: a sequence template that clears min_conf wins as a single group, otherwise fall back to
/// capped grouping.
pub(super) fn emit_word_instance(
    run: &[NucJudged],
    seq: Option<&CmdSeqTemplate>,
    exp: usize,
    min_conf: f64,
    force_dtw: bool,
    diag: bool,
    cmd_name: &str,
) -> Vec<Accepted> {
    if let Some(seq) = seq {
        let emb: Vec<Vec<f32>> = run.iter().map(|n| n.emb.clone()).collect();
        if let Some(sc) = seq_score_instance(&emb, seq, min_conf, force_dtw) {
            if diag {
                eprintln!(
                    "[v2-seq] {cmd_name} k={} n={} fast={:?} dtw={:?} → {} {:.4}",
                    run.len(),
                    seq.n,
                    sc.fast,
                    sc.dtw,
                    sc.mode.as_str(),
                    sc.score
                );
            }
            if sc.score >= min_conf {
                return vec![Accepted {
                    score: sc.score,
                    peak_frame: run[0].pf,
                    cmd: run[0].cmd,
                    start_sec: run[0].start,
                    end_sec: run[run.len() - 1].end,
                }];
            }
            if diag {
                eprintln!(
                    "[v2-seq] {cmd_name} k={} n={} below threshold -> falling back to grouping",
                    run.len(),
                    seq.n
                );
            }
        } else if diag {
            eprintln!(
                "[v2-seq] {cmd_name} k={} n={} no feasible alignment -> falling back to grouping",
                run.len(),
                seq.n
            );
        }
    }
    merge_run_groups(run, exp)
}

/// Emission-level refractory: emit when the peak clears the watermark, otherwise extend it.
/// Returns whether the entry was emitted (false = swallowed as an echo).
pub(super) fn emit_with_refractory(
    a: Accepted,
    accepted: &mut Vec<Accepted>,
    refr_pf: usize,
    refr_until_pf: &mut usize,
) -> bool {
    if a.peak_frame >= *refr_until_pf {
        *refr_until_pf = a.peak_frame + refr_pf;
        accepted.push(a);
        true
    } else {
        *refr_until_pf = (*refr_until_pf).max(a.peak_frame + refr_pf);
        false
    }
}

/// Emit a run through the refractory watermark (test-only; live uses `judge_multi`).
#[cfg(test)]
pub(super) fn flush_stage_run(
    ctx: &EmitCtx,
    run: &[NucJudged],
    accepted: &mut Vec<Accepted>,
    refr_pf: usize,
    refr_until_pf: &mut usize,
) {
    if run.is_empty() {
        return;
    }
    let cmd = run[0].cmd;
    for a in emit_word_instance(
        run,
        ctx.seq(cmd),
        ctx.exp(cmd),
        ctx.min_conf,
        ctx.force_dtw,
        ctx.diag,
        ctx.cmds.get(cmd).map(String::as_str).unwrap_or("?"),
    ) {
        let pf = a.peak_frame;
        let cmd_name = ctx.cmds.get(a.cmd).map(String::as_str).unwrap_or("?");
        if !emit_with_refractory(a, accepted, refr_pf, refr_until_pf) && ctx.diag {
            eprintln!(
                "[nlive-refr] pf={pf} cmd={cmd_name} swallowed within watermark {}",
                *refr_until_pf
            );
        }
    }
}

/// Staging append for the old grouped path (test-only after the multi-nucleus rewrite).
#[cfg(test)]
pub(super) fn stage_append(
    ctx: &EmitCtx,
    stage: &mut Option<StagedRun>,
    bseq: u64,
    n: NucJudged,
    accepted: &mut Vec<Accepted>,
    refr_pf: usize,
    refr_until_pf: &mut usize,
) {
    let run = stage.get_or_insert_with(|| StagedRun {
        burst_seq: bseq,
        nuclei: Vec::new(),
    });
    if run.burst_seq != bseq {
        // The old burst's leftovers are already judged because pending_ident preserves order.
        flush_stage_run(ctx, &run.nuclei, accepted, refr_pf, refr_until_pf);
        run.burst_seq = bseq;
        run.nuclei.clear();
    }
    let list = &mut run.nuclei;
    if !list.is_empty() && list.last().map(|x| x.cmd) != Some(n.cmd) {
        // a) command switch: the previous run is cut off -> evaluate and emit immediately
        let taken = std::mem::take(list);
        flush_stage_run(ctx, &taken, accepted, refr_pf, refr_until_pf);
    }
    list.push(n);
    let cmd = list.last().unwrap().cmd;
    let exp = ctx.exp(cmd);
    if list.len() >= exp {
        // b) the expected nucleus count is reached -> evaluate and emit
        let taken = std::mem::take(list);
        flush_stage_run(ctx, &taken, accepted, refr_pf, refr_until_pf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merge_burst_groups_adjacent_same_cmd_merges() {
        // Adjacent same-command [c,c] with cap=2 -> one entry: score = max, t/start = first nucleus, end = last nucleus
        let out = merge_burst_groups(&[nuc(30, 0, 0.51), nuc(62, 0, 0.72)], &[2]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], accepted(0.72, 30, 0, 0.26, 0.66));
    }

    #[test]
    fn merge_burst_groups_different_cmd_never_merges() {
        let nucs = [nuc(30, 0, 0.7), nuc(90, 1, 0.6), nuc(150, 0, 0.5)];
        let out = merge_burst_groups(&nucs, &[4, 4]);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].cmd, 0);
        assert_eq!(out[1].cmd, 1);
        assert_eq!(out[2].cmd, 0);
    }

    #[test]
    fn merge_burst_groups_per_cmd_caps_independent() {
        // Per-command cap: cmd0=2, cmd1=4 -- [c1×4] merges into one, [c0×3] splits into two
        let nucs = [
            nuc(10, 1, 0.5),
            nuc(30, 1, 0.6),
            nuc(50, 1, 0.55),
            nuc(70, 1, 0.65),
            nuc(200, 0, 0.5),
            nuc(220, 0, 0.6),
            nuc(240, 0, 0.7),
        ];
        let out = merge_burst_groups(&nucs, &[2, 4]);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], accepted(0.65, 10, 1, 0.06, 0.74));
        assert_eq!(out[1].peak_frame, 200);
        assert_eq!(out[2].peak_frame, 240);
    }

    #[test]
    fn stage_append_matches_offline_grouping() {
        // Live staging grouping is count-equivalent to offline full grouping: [c0,c0,c1,c1,c0] with cap=[2,4] -> 3 triggers
        let mut stage: Option<StagedRun> = None;
        let mut acc: Vec<Accepted> = Vec::new();
        let mut refr = 0usize;
        let tpls = [tpl(2, None), tpl(4, None)];
        let c = ctx(&tpls, 0.45);
        let seq = 7u64;
        for n in [
            nuc(30, 0, 0.5),
            nuc(60, 0, 0.7),
            nuc(90, 1, 0.6),
            nuc(120, 1, 0.65),
            nuc(150, 0, 0.55),
        ] {
            stage_append(&c, &mut stage, seq, n, &mut acc, 0, &mut refr);
        }
        // The last group [c0] has not reached its cap and the burst is still open -> staging is kept
        assert_eq!(acc.len(), 2);
        assert_eq!(acc[0], accepted(0.7, 30, 0, 0.26, 0.64));
        assert_eq!(acc[1], accepted(0.65, 90, 1, 0.86, 1.24));
        // Burst closed and everything judged -> the last group emits
        if let Some(run) = &mut stage {
            let l = std::mem::take(&mut run.nuclei);
            flush_stage_run(&c, &l, &mut acc, 0, &mut refr);
        }
        assert_eq!(acc.len(), 3);
        assert_eq!(acc[2], accepted(0.55, 150, 0, 1.46, 1.54));
    }

    #[test]
    fn stage_append_new_burst_flushes_residual() {
        // First nucleus of a new burst arrives: every leftover of the old burst (closed, last group under cap) emits
        let mut stage: Option<StagedRun> = None;
        let mut acc: Vec<Accepted> = Vec::new();
        let mut refr = 0usize;
        let tpls = [tpl(2, None)];
        let c = ctx(&tpls, 0.45);
        stage_append(&c, &mut stage, 1, nuc(30, 0, 0.6), &mut acc, 0, &mut refr);
        assert_eq!(acc.len(), 0); // Under the cap, keep it staged
        stage_append(&c, &mut stage, 2, nuc(200, 0, 0.7), &mut acc, 0, &mut refr);
        assert_eq!(acc.len(), 1); // The old burst's leftover emits one entry; the new burst stays staged under the cap
        assert_eq!(acc[0], accepted(0.6, 30, 0, 0.26, 0.34));
        // The new burst closes -> the held single-nucleus group emits
        if let Some(run) = &mut stage {
            let l = std::mem::take(&mut run.nuclei);
            flush_stage_run(&c, &l, &mut acc, 0, &mut refr);
        }
        assert_eq!(acc.len(), 2);
        assert_eq!(acc[1], accepted(0.7, 200, 0, 1.96, 2.04));
    }

    #[test]
    fn refr_chain_swallows_burst_echo_and_extends_window() {
        // Echo chain within a burst: pf100 really fires -> watermark 157; echo pf150 < 157 -> swallowed, watermark extends to 207
        // (the suppression chain -- a swallowed echo also extends the window); echo pf160 < 207 -> swallowed, extends to 217;
        // a legitimate follow-up at pf300 >= 217 -> fires.
        let mut stage: Option<StagedRun> = None;
        let mut acc: Vec<Accepted> = Vec::new();
        let mut refr = 0usize;
        let tpls = [tpl(1, None)];
        let c = ctx(&tpls, 0.45);
        for n in [
            nuc(100, 0, 0.7),
            nuc(150, 0, 0.8),
            nuc(160, 0, 0.6),
            nuc(300, 0, 0.7),
        ] {
            stage_append(&c, &mut stage, 1, n, &mut acc, 57, &mut refr);
        }
        assert_eq!(acc.len(), 2, "both echo nuclei must be swallowed: {acc:?}");
        assert_eq!(acc[0].peak_frame, 100);
        assert_eq!(acc[1].peak_frame, 300);
        assert_eq!(refr, 357);
    }

    #[test]
    fn refr_persists_across_bursts() {
        // Across bursts: burst1 really fires at pf100 (watermark 157); burst2's first nucleus pf150 is an echo ->
        // the leftovers flush but must still clear the watermark -> swallowed (reopening a burst is not a back door); burst3 pf400 -> fires.
        let mut stage: Option<StagedRun> = None;
        let mut acc: Vec<Accepted> = Vec::new();
        let mut refr = 0usize;
        let tpls = [tpl(1, None)];
        let c = ctx(&tpls, 0.45);
        stage_append(&c, &mut stage, 1, nuc(100, 0, 0.7), &mut acc, 57, &mut refr);
        assert_eq!(acc.len(), 1);
        stage_append(&c, &mut stage, 2, nuc(150, 0, 0.8), &mut acc, 57, &mut refr);
        assert_eq!(
            acc.len(),
            1,
            "the cross-burst echo must be swallowed: {acc:?}"
        );
        stage_append(&c, &mut stage, 3, nuc(400, 0, 0.7), &mut acc, 57, &mut refr);
        assert_eq!(acc.len(), 2);
        assert_eq!(acc[1].peak_frame, 400);
    }

    #[test]
    fn refr_does_not_clip_exp2_word_instances() {
        // exp=2 command: a legitimate sequence with a 0.30 s nucleus gap merges into a single emission at the word-instance layer (recording the first nucleus's pf);
        // two utterances whose first nuclei are 1.7 s apart (> 0.57 s) -> both fire -- the case nucleus-level suppression would kill.
        let mut stage: Option<StagedRun> = None;
        let mut acc: Vec<Accepted> = Vec::new();
        let mut refr = 0usize;
        let tpls = [tpl(2, None)];
        let c = ctx(&tpls, 0.45);
        for n in [
            nuc(100, 0, 0.7),
            nuc(130, 0, 0.8),
            nuc(270, 0, 0.6),
            nuc(300, 0, 0.7),
        ] {
            stage_append(&c, &mut stage, 1, n, &mut acc, 57, &mut refr);
        }
        assert_eq!(
            acc.len(),
            2,
            "both word instances of the exp=2 command must emit: {acc:?}"
        );
        assert_eq!((acc[0].peak_frame, acc[1].peak_frame), (100, 270));
    }

    #[test]
    fn dtw_align_score_known_small_cases() {
        // Identical sequences (k=n=3) -> the diagonal path, mean 1.0
        let a = vec![dirv(0), dirv(1), dirv(2)];
        let b = vec![dirv(0), dirv(1), dirv(2)];
        assert_eq!(dtw_align_score(&a, &b, 1), Some(1.0));
        // One extra nucleus (fragmented, k=4 vs n=3): absorbable within ±1 -> still at or above some high value
        let a4 = vec![dirv(0), dirv(0), dirv(1), dirv(2)];
        let s = dtw_align_score(&a4, &b, 1).unwrap();
        assert!(
            s > 0.8,
            "the mean must stay high after absorbing the fragmented nucleus (got {s})"
        );
        // Length gap beyond the band (k=1, n=3) -> no feasible path
        let a1 = vec![dirv(0)];
        assert_eq!(dtw_align_score(&a1, &b, 1), None);
        // Orthogonal sequences -> mean 0
        let orth = vec![dirv(3), dirv(3), dirv(3)];
        let s0 = dtw_align_score(&a, &orth, 1).unwrap();
        assert!(
            s0.abs() < 1e-6,
            "the mean cosine of orthogonal sequences must be 0 (got {s0})"
        );
    }

    #[test]
    fn seq_score_positional_gates_per_position() {
        // Template: a 2-character sequence [direction 0, direction 1]
        let seq = CmdSeqTemplate {
            recs: vec![vec![dirv(0), dirv(1)]],
            n: 2,
        };
        // Embeddings identical to the template -> fast path Some(1.0)
        let emb = vec![dirv(0), dirv(1)];
        let sc = seq_score_instance(&emb, &seq, 0.45, false).unwrap();
        assert_eq!(sc.mode, SeqMode::Fast);
        assert_eq!(sc.score, 1.0);
        assert_eq!(sc.fast, Some(1.0));
        assert!(
            sc.dtw.is_some(),
            "control criterion: the DTW score is always computed"
        );
        // Second position swapped to a mixed direction (cos 0.8 < the 0.85 threshold) -> the fast path fails and DTW takes over
        let mut weak = vec![0.6f32, 0.8, 0.0, 0.0]; // Cosine against dirv(1) = 0.8
        let n = (weak.iter().map(|x| *x as f64 * *x as f64).sum::<f64>()).sqrt();
        for x in weak.iter_mut() {
            *x = (*x as f64 / n) as f32;
        }
        let emb2 = vec![dirv(0), weak];
        let sc2 = seq_score_instance(&emb2, &seq, 0.85, false).unwrap();
        assert_eq!(
            sc2.fast, None,
            "per-position threshold: any position below min_conf disables the fast path"
        );
        assert_eq!(sc2.mode, SeqMode::Dtw);
        assert!(
            sc2.score >= 0.85,
            "the DTW fallback score must pass the threshold (got {})",
            sc2.score
        );
    }

    #[test]
    fn emit_word_instance_one_vote_and_fallback() {
        // 2-character template; a run of two nuclei matching it exactly -> one-vote emission (start/t = first nucleus, end = last nucleus)
        let seq = CmdSeqTemplate {
            recs: vec![vec![dirv(0), dirv(1)]],
            n: 2,
        };
        let run = vec![emb_nuc(30, 0, 0.5, &[0]), emb_nuc(62, 0, 0.7, &[1])];
        let out = emit_word_instance(&run, Some(&seq), 2, 0.45, false, false, "cmdX");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], accepted(1.0, 30, 0, 0.26, 0.66));
        // The run is orthogonal to the template -> below threshold -> falls back to grouping (cap=2 merges into one entry, score = group max)
        let run_bad = vec![emb_nuc(30, 0, 0.5, &[2]), emb_nuc(62, 0, 0.7, &[3])];
        let out2 = emit_word_instance(&run_bad, Some(&seq), 2, 0.45, false, false, "cmdX");
        assert_eq!(out2.len(), 1);
        assert_eq!(out2[0], accepted(0.7, 30, 0, 0.26, 0.66));
        // No template -> pure A-grouping (single-character semantics)
        let out3 = emit_word_instance(&run, None, 2, 0.45, false, false, "cmdX");
        assert_eq!(out3.len(), 1);
        assert_eq!(out3[0], accepted(0.7, 30, 0, 0.26, 0.66));
    }

    #[test]
    fn emit_word_instance_dtw_tolerates_extra_nucleus() {
        // Fragmented case: a 3-nucleus run (double nucleus in the first character) against a 2-character template -> DTW aligns above threshold -> one vote
        let seq = CmdSeqTemplate {
            recs: vec![vec![dirv(0), dirv(1)]],
            n: 2,
        };
        let run = vec![
            emb_nuc(30, 0, 0.5, &[0]),
            emb_nuc(50, 0, 0.5, &[0]),
            emb_nuc(90, 0, 0.6, &[1]),
        ];
        let out = emit_word_instance(&run, Some(&seq), 2, 0.45, false, false, "cmdX");
        assert_eq!(
            out.len(),
            1,
            "a fragmented nucleus aligned by DTW must emit on one vote"
        );
        assert!(out[0].score >= 0.45);
        assert_eq!(out[0].peak_frame, 30);
        assert_eq!(out[0].cmd, 0);
        assert_eq!(out[0].start_sec, 0.26);
        assert_eq!(out[0].end_sec, 0.94);
    }

    /// pooled_cos: a parallel centroid gives 1, an orthogonal one gives 0 (cs holds row prefix sums)
    #[test]
    fn pooled_cos_identity() {
        // rows: r0=[1,0], r1=[0,1], r2=[0,1], r3=[0,1] -> cs prefix sums
        let cs = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
            vec![1.0, 2.0],
            vec![1.0, 3.0],
        ];
        assert!(
            (pooled_cos(&cs, 0, 1, &[1.0, 0.0]) - 1.0).abs() < 1e-12,
            "window=r0, same direction -> 1"
        );
        assert!(
            pooled_cos(&cs, 0, 1, &[0.0, 1.0]).abs() < 1e-12,
            "window=r0, orthogonal -> 0"
        );
        assert!(
            (pooled_cos(&cs, 1, 3, &[0.0, 1.0]) - 1.0).abs() < 1e-12,
            "window=r1,r2, same direction -> 1"
        );
        assert!(pooled_cos(&cs, 1, 3, &[1.0, 0.0]).abs() < 1e-12);
        assert!(
            (pooled_cos(&cs, 99, 100, &[1.0, 0.0]) + 1.0).abs() < 1e-12,
            "empty window -> -1"
        );
    }

    fn obs(pf: usize, dir: usize) -> NucObs {
        NucObs {
            pf,
            emb: dirv(dir),
            start: (pf as f64 * 0.01 - 0.04) as f32,
            end: (pf as f64 * 0.01 + 0.04) as f32,
        }
    }

    fn seq_tpl(recs: &[&[usize]]) -> CommandTemplate {
        let n = recs.first().map_or(1, |r| r.len()).max(1);
        CommandTemplate {
            centroid: vec![0.0; 4],
            med_rows: 10.0,
            exp_nuclei: n,
            seq: Some(CmdSeqTemplate {
                recs: recs
                    .iter()
                    .map(|r| r.iter().map(|&d| dirv(d)).collect())
                    .collect(),
                n,
            }),
            rows: vec![],
            phrase_len: 0,
            force_single: false,
        }
    }

    #[test]
    fn max_position_cos_uses_the_best_reference_and_keeps_single_commands_identical() {
        let cs = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ];
        let single = CommandTemplate {
            centroid: vec![1.0, 0.0],
            med_rows: 10.0,
            exp_nuclei: 1,
            seq: None,
            rows: vec![],
            phrase_len: 0,
            force_single: false,
        };
        assert!(
            (max_position_cos(&cs, 0, 1, &single) - pooled_cos(&cs, 0, 1, &single.centroid))
                .abs()
                < 1e-12
        );
        let multi = CommandTemplate {
            centroid: vec![0.0, 0.0],
            med_rows: 10.0,
            exp_nuclei: 2,
            seq: Some(CmdSeqTemplate {
                recs: vec![vec![vec![1.0, 0.0]], vec![vec![0.0, 1.0]]],
                n: 1,
            }),
            rows: vec![],
            phrase_len: 0,
            force_single: false,
        };
        // Window row 1 is [0,1], so the second reference position is the winner.
        assert!((max_position_cos(&cs, 1, 2, &multi) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn prefix_align_full_match_and_missing_syllable_guard() {
        let full = [obs(10, 0), obs(20, 1)];
        let mut scratch = AlignScratch::default();
        let out = prefix_align(&full, 0, &[dirv(0), dirv(1)], &mut scratch);
        let f = out.full.expect("two matching nuclei are a full hit");
        assert!((f.mean - 1.0).abs() < 1e-12);
        assert_eq!(f.diag, 2);
        assert_eq!(f.last_idx, 1);

        // A single nucleus can reach the second reference position by skipping, but the
        // `diag >= min(L, 2)` gate keeps it from completing a 2-character word.
        let one = [obs(10, 0)];
        let out = prefix_align(&one, 0, &[dirv(0), dirv(1)], &mut scratch);
        assert!(
            out.full.is_none(),
            "one nucleus must not complete a 2-character reference"
        );
        assert!(out.matched.is_none());
        let t = seq_tpl(&[&[0, 1]]);
        assert!(matches!(
            judge_multi(&one, 0, &[t], 0.6, 0.45, false, None, &mut AlignScratch::default()),
            MultiDecision::Wait
        ));
    }

    #[test]
    fn prefix_align_three_char_tolerates_one_skipped_position() {
        // The middle reference position is skipped; the two heard syllables still match 0 and 2.
        let out = prefix_align(
            &[obs(10, 0), obs(20, 2)],
            0,
            &[dirv(0), dirv(1), dirv(2)],
            &mut AlignScratch::default(),
        );
        let f = out
            .full
            .expect("a 3-character reference tolerates one skipped position");
        assert_eq!(f.diag, 2);
        assert!((f.mean - 1.0).abs() < 1e-12);
        assert!((f.weakest - 1.0).abs() < 1e-12);
    }

    #[test]
    fn judge_multi_uses_the_last_diagonal_match_as_the_anchor() {
        let nuclei = [obs(10, 0), obs(20, 1), obs(30, 2)];
        let t = seq_tpl(&[&[0, 1]]);
        let MultiDecision::Complete(hit) = judge_multi(&nuclei, 0, &[t], 0.6, 0.45, false, None, &mut AlignScratch::default()) else {
            panic!("three nuclei must complete the 2-character template by absorbing the extra");
        };
        assert_eq!((hit.start_idx, hit.end_idx, hit.match_idx), (0, 2, 1));
        assert!(
            (hit.score - 1.0).abs() < 1e-12,
            "the absorbed third nucleus must not dilute the mean"
        );
    }

    #[test]
    fn judge_multi_shortest_command_wins_at_the_same_start() {
        let two = seq_tpl(&[&[0, 1]]);
        let three = seq_tpl(&[&[0, 1, 2]]);
        let nuclei = [obs(10, 0), obs(20, 1), obs(30, 2)];
        let MultiDecision::Complete(hit) = judge_multi(&nuclei, 0, &[three, two], 0.6, 0.45, false, None, &mut AlignScratch::default())
        else {
            panic!("a full hit is expected");
        };
        assert_eq!(hit.cmd, 1, "the shorter L=2 command must win the tie");
    }

    #[test]
    fn judge_multi_early_emit_requires_a_unique_live_candidate() {
        // A 3-character template with two matches is already a full hit through the band-1 skip;
        // use a longer reference to exercise the "unique candidate" early path itself. The prefix
        // can also reach k = 3 by skipping, which is why `k` is reported above the nucleus count.
        let long = seq_tpl(&[&[0, 1, 2, 3]]);
        let other = seq_tpl(&[&[3, 3]]);
        let nuclei = [obs(10, 0), obs(20, 1)];
        let MultiDecision::Early(hit) = judge_multi(&nuclei, 0, &[long, other], 0.6, 0.45, true, None, &mut AlignScratch::default())
        else {
            panic!("the prefix must be emitted early");
        };
        assert_eq!(hit.cmd, 0);
        assert_eq!(hit.k, 3);
    }

    #[test]
    fn judge_multi_accepts_a_weak_local_hit_when_the_whole_word_matches() {
        // Each nucleus matches its reference position at 0.5, so the local mean misses min_conf;
        // the whole-word gate is a separate route and can still accept the word on its own.
        let nuclei = [
            NucObs {
                pf: 10,
                emb: vec![0.5, 0.0, 0.866_025_4, 0.0],
                start: 0.06,
                end: 0.14,
            },
            NucObs {
                pf: 20,
                emb: vec![0.0, 0.5, 0.0, 0.866_025_4],
                start: 0.16,
                end: 0.24,
            },
        ];
        let two = seq_tpl(&[&[0, 1]]);
        assert!(matches!(
            judge_multi(&nuclei, 0, &[two.clone()], 0.6, 0.45, false, None, &mut AlignScratch::default()),
            MultiDecision::Wait
        ));
        let strong = |_: usize, _: usize, _: usize| Some(0.9);
        assert!(matches!(
            judge_multi(&nuclei, 0, &[two.clone()], 0.6, 0.45, false, Some(&strong), &mut AlignScratch::default()),
            MultiDecision::Complete(_)
        ));
        let weak = |_: usize, _: usize, _: usize| Some(0.3);
        assert!(matches!(
            judge_multi(&nuclei, 0, &[two], 0.6, 0.45, false, Some(&weak), &mut AlignScratch::default()),
            MultiDecision::Wait
        ));

        // One completely wrong position must block the whole-word route even with a high global
        // cosine; this is the 切左手 / 切右手 failure mode (mean 0.25, weakest 0.1).
        let mixed = [
            NucObs {
                pf: 10,
                emb: vec![0.4, 0.0, 0.916_515_15, 0.0],
                start: 0.06,
                end: 0.14,
            },
            NucObs {
                pf: 20,
                emb: vec![0.0, 0.1, 0.0, 0.994_987_44],
                start: 0.16,
                end: 0.24,
            },
        ];
        assert!(matches!(
            judge_multi(
                &mixed,
                0,
                &[seq_tpl(&[&[0, 1]])],
                0.6,
                0.45,
                false,
                Some(&strong),
                &mut AlignScratch::default()
            ),
            MultiDecision::Wait
        ));
    }

    #[test]
    fn judge_multi_requires_a_whole_word_margin_between_near_duplicates() {
        let a = seq_tpl(&[&[0, 1]]);
        let b = seq_tpl(&[&[0, 1]]);
        let nuclei = [obs(10, 0), obs(20, 1)];
        let tie = |_: usize, _: usize, _: usize| Some(0.80);
        assert!(matches!(
            judge_multi(
                &nuclei,
                0,
                &[a.clone(), b.clone()],
                0.6,
                0.45,
                false,
                Some(&tie),
                &mut AlignScratch::default()
            ),
            MultiDecision::Wait
        ));
        let split = |_: usize, _: usize, c: usize| Some(if c == 0 { 0.90 } else { 0.75 });
        let MultiDecision::Complete(hit) = judge_multi(
            &nuclei,
            0,
            &[a, b],
            0.6,
            0.45,
            false,
            Some(&split),
            &mut AlignScratch::default(),
        ) else {
            panic!("the clearer whole-word command must win");
        };
        assert_eq!(hit.cmd, 0);
    }

    #[test]
    fn judge_multi_single_char_still_wins_at_the_same_start() {
        let one = seq_tpl(&[&[0]]);
        let two = seq_tpl(&[&[0, 1]]);
        let nuclei = [obs(10, 0), obs(20, 1)];
        let gate = |_: usize, _: usize, c: usize| Some(if c == 1 { 0.65 } else { 0.95 });
        let MultiDecision::Complete(hit) = judge_multi(
            &nuclei,
            0,
            &[two, one],
            0.6,
            0.45,
            false,
            Some(&gate),
            &mut AlignScratch::default(),
        ) else {
            panic!("a full hit is expected");
        };
        assert_eq!(hit.cmd, 1, "the single-character command keeps priority");
    }

    #[test]
    fn judge_multi_close_rejects_an_ambiguous_near_duplicate_pair() {
        let a = seq_tpl(&[&[0, 1]]);
        let b = seq_tpl(&[&[0, 1]]);
        let tie = |_: usize, _: usize, _: usize| Some(0.80);
        let res = judge_multi_close(
            &[obs(10, 0), obs(20, 1)],
            0,
            &[a.clone(), b.clone()],
            0.6,
            0.45,
            Some(&tie),
        );
        assert!(res.hits.is_empty(), "an ambiguous pair must not be guessed");
        assert_eq!(res.rejected, 2);

        let split = |_: usize, _: usize, c: usize| Some(if c == 0 { 0.90 } else { 0.75 });
        let res = judge_multi_close(
            &[obs(10, 0), obs(20, 1)],
            0,
            &[a, b],
            0.6,
            0.45,
            Some(&split),
        );
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].cmd, 0);
        assert_eq!(res.rejected, 0);
    }

    #[test]
    fn judge_multi_close_emits_single_and_prefix_evidence() {
        let two = seq_tpl(&[&[0, 1]]);
        let one = seq_tpl(&[&[2]]);
        let hits = judge_multi_close(
            &[obs(10, 0), obs(20, 1)],
            0,
            &[two, one.clone()],
            0.6,
            0.45,
            None,
        );
        assert_eq!(hits.hits.len(), 1);
        assert_eq!(hits.hits[0].cmd, 0, "the full 2-character prefix wins");
        assert_eq!(hits.rejected, 0);

        let only_single = judge_multi_close(&[obs(10, 2)], 0, &[one], 0.6, 0.45, None);
        assert_eq!(only_single.hits.len(), 1);
        assert_eq!(only_single.hits[0].cmd, 0);
    }

    fn accepted(score: f64, peak_frame: usize, cmd: usize, start_sec: f32, end_sec: f32) -> Accepted {
        Accepted {
            score,
            peak_frame,
            cmd,
            start_sec,
            end_sec,
        }
    }

    /// Convenience constructor: (peak frame, cmd, score); start/end are synthesised as peak ±0.04; emb = a zero vector
    /// (merge and staging semantics do not depend on the embedding; sequence-template tests build nuclei with emb_nuc)
    fn nuc(pf: usize, cmd: usize, score: f64) -> NucJudged {
        NucJudged {
            pf,
            cmd,
            score,
            start: (pf as f64 * 0.01 - 0.04) as f32,
            end: (pf as f64 * 0.01 + 0.04) as f32,
            emb: Vec::new(),
        }
    }

    /// Sequence-template test constructor: with embeddings (dim=4 one-hot directions, the index picks the direction, for exact cosine assertions)
    fn emb_nuc(pf: usize, cmd: usize, score: f64, dirs: &[usize]) -> NucJudged {
        assert_eq!(dirs.len(), 1);
        let mut e = vec![0.0f32; 4];
        e[dirs[0] % 4] = 1.0;
        NucJudged {
            pf,
            cmd,
            score,
            start: (pf as f64 * 0.01 - 0.04) as f32,
            end: (pf as f64 * 0.01 + 0.04) as f32,
            emb: e,
        }
    }

    /// 4-dim one-hot direction embeddings and centroids (for exact cosine assertions)
    fn dirv(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; 4];
        v[idx % 4] = 1.0;
        v
    }

    /// One template with `exp` expected nuclei and an optional sequence (centroid unused by these tests)
    fn tpl(exp: usize, seq: Option<CmdSeqTemplate>) -> CommandTemplate {
        CommandTemplate {
            centroid: vec![0.0; 4],
            med_rows: 10.0,
            exp_nuclei: exp,
            seq,
            rows: vec![],
            phrase_len: 0,
            force_single: false,
        }
    }

    /// Build an emission context (per-command templates + min_conf; no diag output)
    fn ctx(templates: &[CommandTemplate], min_conf: f64) -> EmitCtx<'_> {
        EmitCtx {
            templates,
            min_conf,
            force_dtw: false,
            diag: false,
            cmds: &[],
        }
    }

    // -- Row-stream DTW --

    fn row_obs(g: usize, emb: Vec<f32>) -> RowObs {
        RowObs {
            g,
            emb,
            pf: g * 8 + 4,
            start: 0.08 * g as f32,
            end: 0.08 * (g + 1) as f32,
        }
    }

    fn row_tpl(m: usize, f: impl Fn(usize) -> Vec<f32>) -> Vec<Vec<f32>> {
        (0..m).map(f).collect()
    }

    #[test]
    fn row_align_completes_a_full_alignment_and_reports_its_span() {
        let tpl = row_tpl(8, |_| dirv(0));
        let obs: Vec<RowObs> = (0..8).map(|g| row_obs(g, dirv(0))).collect();
        let hit = row_align(&obs, 0, &tpl, 0, 2, 0.6, 0.45, &mut RowScratch::default())
            .expect("a clean eight-row utterance");
        assert_eq!((hit.start_idx, hit.end_idx), (0, 7));
        assert!((hit.score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn row_align_skips_lower_the_mean_below_the_conf_floor() {
        // 8 observed rows against a 14-row template: six skipped positions must drag 8/14 < 0.6
        let tpl = row_tpl(14, |_| dirv(0));
        let obs: Vec<RowObs> = (0..8).map(|g| row_obs(g, dirv(0))).collect();
        assert!(
            row_align(&obs, 0, &tpl, 0, 3, 0.6, -1.0, &mut RowScratch::default()).is_none(),
            "skipped template rows must not be averaged away"
        );
    }

    #[test]
    fn row_align_trailing_silence_neither_blocks_nor_extends_the_span() {
        let tpl = row_tpl(8, |_| dirv(0));
        let mut obs: Vec<RowObs> = (0..8).map(|g| row_obs(g, dirv(0))).collect();
        obs.extend((8..11).map(|g| row_obs(g, dirv(3))));
        let hit = row_align(&obs, 0, &tpl, 0, 2, 0.6, 0.45, &mut RowScratch::default())
            .expect("trailing silence must not hide the completion");
        assert_eq!((hit.start_idx, hit.end_idx), (0, 7), "span stops at the last match");
        assert!((hit.score - 1.0).abs() < 1e-9, "silence must not enter the mean");
    }

    #[test]
    fn row_align_absorbs_leading_noise_within_the_lead_cap() {
        let tpl = row_tpl(8, |_| dirv(0));
        let mut obs: Vec<RowObs> = (0..4).map(|g| row_obs(g, dirv(3))).collect();
        obs.extend((4..12).map(|g| row_obs(g, dirv(0))));
        let hit = row_align(&obs, 0, &tpl, 0, 2, 0.6, 0.45, &mut RowScratch::default())
            .expect("four prefix rows are inside the lead budget");
        assert_eq!((hit.start_idx, hit.end_idx), (4, 11));
    }

    #[test]
    fn row_align_rejects_a_start_beyond_the_lead_cap() {
        let tpl = row_tpl(8, |_| dirv(0));
        let mut obs: Vec<RowObs> = (0..12).map(|g| row_obs(g, dirv(3))).collect();
        obs.extend((12..20).map(|g| row_obs(g, dirv(0))));
        assert!(
            row_align(&obs, 0, &tpl, 0, 2, 0.6, 0.45, &mut RowScratch::default()).is_none(),
            "matching must not start after the prefix budget"
        );
    }

    #[test]
    fn row_align_min_seg_sees_skipped_discriminating_rows() {
        // The middle three template rows are dissimilar; skipping them keeps the mean high, but
        // the weakest window must still reject the completion.
        let tpl = row_tpl(9, |_| dirv(0));
        let obs: Vec<RowObs> = (0..9)
            .map(|g| row_obs(g, if (3..6).contains(&g) { dirv(3) } else { dirv(0) }))
            .collect();
        assert!(
            row_align(&obs, 0, &tpl, 0, 3, 0.6, 0.45, &mut RowScratch::default()).is_none(),
            "the weakest window must include skipped positions"
        );
        let permissive = row_align(&obs, 0, &tpl, 0, 3, 0.6, -1.0, &mut RowScratch::default())
            .expect("without the weakest-window floor the mean alone passes");
        assert!((permissive.score - 6.0 / 9.0).abs() < 1e-9);
    }

    fn row_tpl_cmd(centroid: Vec<f32>, rows: Vec<Vec<f32>>, phrase_len: usize) -> CommandTemplate {
        CommandTemplate {
            centroid,
            med_rows: 10.0,
            exp_nuclei: 2,
            seq: None,
            rows: vec![rows],
            phrase_len,
            force_single: false,
        }
    }

    #[test]
    fn judge_rows_rejects_an_ambiguous_same_start_pair() {
        let obs: Vec<RowObs> = (0..8).map(|g| row_obs(g, dirv(0))).collect();
        let templates = vec![
            row_tpl_cmd(dirv(0), row_tpl(8, |_| dirv(0)), 2),
            row_tpl_cmd(dirv(0), row_tpl(8, |_| dirv(0)), 2),
        ];
        assert!(matches!(
            judge_rows(&obs, 0, &templates, &[true, true], 0.6, 0.45, &mut RowScratch::default()),
            RowDecision::Reject(7)
        ));
    }

    #[test]
    fn judge_rows_uses_the_whole_word_margin_to_pick_the_winner() {
        let obs: Vec<RowObs> = (0..8).map(|g| row_obs(g, dirv(0))).collect();
        // Both references match locally; the whole-word centroids separate them by a full margin.
        let templates = vec![
            row_tpl_cmd(dirv(0), row_tpl(8, |_| dirv(0)), 2),
            row_tpl_cmd(dirv(3), row_tpl(8, |_| dirv(0)), 2),
        ];
        match judge_rows(&obs, 0, &templates, &[true, true], 0.6, 0.45, &mut RowScratch::default()) {
            RowDecision::Complete(h) => assert_eq!(h.cmd, 0),
            other => panic!("expected a complete hit, got {other:?}"),
        }
    }

    #[test]
    fn judge_rows_skips_commands_outside_the_row_lane() {
        let obs: Vec<RowObs> = (0..8).map(|g| row_obs(g, dirv(0))).collect();
        let templates = vec![row_tpl_cmd(dirv(0), row_tpl(8, |_| dirv(0)), 2)];
        assert!(matches!(
            judge_rows(&obs, 0, &templates, &[false], 0.6, 0.45, &mut RowScratch::default()),
            RowDecision::Wait
        ));
    }
}
