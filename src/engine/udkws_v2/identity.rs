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

/// Emission context (shared by live staging and close-flush; replay calls emit_word_instance directly).
pub(super) struct EmitCtx<'a> {
    /// Per-command templates, aligned with `cmds`
    pub(super) templates: &'a [CommandTemplate],
    pub(super) min_conf: f64,
    pub(super) force_dtw: bool,
    pub(super) diag: bool,
    pub(super) cmds: &'a [String],
}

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
        ctx.seq(cmd),
        ctx.exp(cmd),
        ctx.min_conf,
        ctx.force_dtw,
        ctx.diag,
        ctx.cmds.get(cmd).map(String::as_str).unwrap_or("?"),
    ) {
        let pf = a.peak_frame;
        if pf >= *refr_until_pf {
            *refr_until_pf = pf + refr_pf;
            accepted.push(a);
        } else {
            *refr_until_pf = (*refr_until_pf).max(pf + refr_pf);
            if ctx.diag {
                eprintln!(
                    "[nlive-refr] pf={pf} cmd={} swallowed within watermark {}",
                    ctx.cmds.get(a.cmd).map(String::as_str).unwrap_or("?"),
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
}
