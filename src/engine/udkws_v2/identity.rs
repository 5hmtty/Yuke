//! Identity matching and emission for the nuclei route.
//!
//! Two halves that always travel together:
//!
//! - **Scoring**: per-nucleus pooled cosine against the command centroid, plus word-instance
//!   sequence scoring (fast per-position cosine, banded DTW as the tolerant fallback).
//! - **Emission**: the grouped fallback and the staging protocol that lets the live path emit
//!   groups before the burst is closed (count-equivalent to replay's full grouping).

use super::*;

/// Accepted candidates (including report-segment time; sec is snapshotted on acceptance so row trimming cannot invalidate it)
pub(super) type Accepted = (f64, usize, usize, f32, f32);

/// Judged identity of one syllable nucleus. With sequence templates there is also emb = the L2-normalized mean embedding of the
/// identity window (same row-mean as pooled_cos), used for word-instance sequence scoring (shared by replay finish_nuclei and live staging).
pub(super) struct NucJudged {
    pub(super) pf: usize, // Peak frame (absolute frame number on the 10 ms grid)
    pub(super) cmd: usize, // Command chosen by identity scoring (index into cents/cmds)
    pub(super) score: f64, // Identity-window pooled_cos (already above min_conf)
    pub(super) start: f32, // Report segment start (τ−0.04)
    pub(super) end: f32,   // Report segment end (τ+0.04)
    pub(super) emb: Vec<f32>,
}

/// Emission context (shared by live staging and close-flush; replay calls emit_word_instance directly).
pub(super) struct EmitCtx<'a> {
    pub(super) exp: &'a [usize],
    pub(super) seq: &'a [Option<CmdSeqTemplate>],
    pub(super) min_conf: f64,
    pub(super) force_dtw: bool,
    pub(super) diag: bool,
    pub(super) cmds: &'a [String],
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
pub(super) fn seq_score_instance(
    emb: &[Vec<f32>],
    seq: &CmdSeqTemplate,
    min_conf: f64,
    force_dtw: bool,
) -> Option<(f64, &'static str, Option<f64>, Option<f64>)> {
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
        dtw.map(|s| (s, "dtw"))
    } else {
        fast.map(|s| (s, "fast"))
            .or_else(|| dtw.map(|s| (s, "dtw")))
    };
    chosen.map(|(s, mode)| (s, mode, fast, dtw))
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
        out.push((best, run[start].pf, cmd, run[start].start, run[end - 1].end));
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
        if let Some((s, mode, f, d)) = seq_score_instance(&emb, seq, min_conf, force_dtw) {
            if diag {
                eprintln!(
                    "[v2-seq] {cmd_name} k={} n={} fast={:?} dtw={:?} → {} {s:.4}",
                    run.len(),
                    seq.n,
                    f,
                    d,
                    mode
                );
            }
            if s >= min_conf {
                return vec![(
                    s,
                    run[0].pf,
                    run[0].cmd,
                    run[0].start,
                    run[run.len() - 1].end,
                )];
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

/// Emit a run through the refractory watermark (emission-level refractory period, shared by live staging and replay).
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
        ctx.seq.get(cmd).and_then(|s| s.as_ref()),
        ctx.exp.get(cmd).copied().unwrap_or(1),
        ctx.min_conf,
        ctx.force_dtw,
        ctx.diag,
        ctx.cmds.get(cmd).map(String::as_str).unwrap_or("?"),
    ) {
        let pf = a.1;
        if pf >= *refr_until_pf {
            *refr_until_pf = pf + refr_pf;
            accepted.push(a);
        } else {
            *refr_until_pf = (*refr_until_pf).max(pf + refr_pf);
            if ctx.diag {
                eprintln!(
                    "[nlive-refr] pf={pf} cmd={} swallowed within watermark {}",
                    ctx.cmds.get(a.2).map(String::as_str).unwrap_or("?"),
                    *refr_until_pf
                );
            }
        }
    }
}

/// Staging append for the grouped path: merge a judged nucleus into the (burst_seq, nucleus list) staging buffer and evaluate
/// emission in place at three moments (**count-equivalent** to replay's full grouping, but emitted earlier thanks to causality):
/// a) the new nucleus has a different command than the trailing run -> the earlier segment cannot grow -> evaluate and emit;
/// b) the trailing run reaches the expected nucleus count (the evaluation point) -> evaluate and emit (later nuclei open a new group);
/// c) the burst is closed and all its nuclei are judged -> the caller emits (end of advance_nuclei_live).
/// Invariant: the staging list is always a single same-command run (moments a and b guarantee it).
/// Evaluation = emit_word_instance (a sequence template passing its threshold wins; otherwise the grouped fallback) -- for a
/// single-nucleus or single-character command with exp=1 every nucleus fires immediately, matching the old per-nucleus behaviour.
pub(super) fn stage_append(
    ctx: &EmitCtx,
    stage: &mut Option<(u64, Vec<NucJudged>)>,
    bseq: u64,
    n: NucJudged,
    accepted: &mut Vec<Accepted>,
    refr_pf: usize,
    refr_until_pf: &mut usize,
) {
    let list = match stage {
        Some((sid, list)) if *sid == bseq => list,
        Some((sid, list)) => {
            // First nucleus of a new burst arrives: the old burst's leftovers must already be judged (pending_ident preserves order) -> evaluate and emit
            flush_stage_run(ctx, list, accepted, refr_pf, refr_until_pf);
            *sid = bseq;
            list.clear();
            list
        }
        None => {
            *stage = Some((bseq, Vec::new()));
            &mut stage.as_mut().unwrap().1
        }
    };
    if !list.is_empty() && list.last().map(|x| x.cmd) != Some(n.cmd) {
        // a) command switch: the previous run is cut off -> evaluate and emit immediately
        let taken = std::mem::take(list);
        flush_stage_run(ctx, &taken, accepted, refr_pf, refr_until_pf);
    }
    list.push(n);
    let cmd = list.last().unwrap().cmd;
    let exp = ctx.exp.get(cmd).copied().unwrap_or(1).max(1);
    if list.len() >= exp {
        // b) the expected nucleus count is reached -> evaluate and emit
        let taken = std::mem::take(list);
        flush_stage_run(ctx, &taken, accepted, refr_pf, refr_until_pf);
    }
}
