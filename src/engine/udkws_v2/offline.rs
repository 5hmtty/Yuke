use super::identity::{Accepted, NucJudged, emit_word_instance, pooled_cos, window_embedding};
use super::kernels::{
    count_nuclei, energy_db_env, median_of, round_half_even, sos_filt_filt,
};
use super::{Engine, INVALID, NucleiMode, nuclei_diag_on};
use anyhow::Context;

impl Engine {
    /// Syllable-nucleus counting, final form: 80 ms plateau -> energy burst -> per-nucleus F1 envelope counting + per-nucleus identity -> trigger.
    pub(super) fn finish_nuclei(&mut self) -> anyhow::Result<()> {
        // Snapshot the read-only self data first (avoiding a conflict with the mutable borrow of nuc)
        let act_frames: Vec<bool> = self.front.act_frames.clone();
        let cmds: Vec<String> = self.cmds.clone();
        let nuc = self.nuc.as_mut().context("nuclei state not initialised")?;
        let offline = match &nuc.mode {
            NucleiMode::Offline(offline) => offline,
            NucleiMode::Live(_) => anyhow::bail!("finish_nuclei called in live mode"),
        };
        nuc.st8.finish();
        let n = nuc.st8.rows.len();
        let w = nuc.p.curve_win_rows;
        anyhow::ensure!(
            n >= w && !offline.samples.is_empty(),
            "not enough rows8/samples (n={n})"
        );
        anyhow::ensure!(
            nuc.templates.per_cmd.len() == cmds.len(),
            "centroid count does not match the command count"
        );
        // Activity fraction per group (an 80 ms group = mean of 8 ten-millisecond activity frames)
        let act_row: Vec<f64> = (0..n)
            .map(|g| {
                let f0 = g * 8;
                let mut s = 0.0;
                for j in 0..8 {
                    let f = f0 + j;
                    if f < act_frames.len() && act_frames[f] {
                        s += 1.0;
                    }
                }
                s / 8.0
            })
            .collect();
        // Per-command curves plus floors (floor_track_init: first segment −Δ plus silence decay)
        let mut curves: Vec<Vec<f64>> = Vec::with_capacity(nuc.templates.per_cmd.len());
        let mut floors: Vec<Vec<f64>> = Vec::with_capacity(nuc.templates.per_cmd.len());
        for t in nuc.templates.per_cmd.iter() {
            let curve = plateau_curve(&nuc.st8.cs, &act_row, w, nuc.p.gate_frac, &t.centroid);
            let valid: Vec<bool> = curve.iter().map(|&v| v > -9.0e8).collect();
            floors.push(floor_track_nuclei(
                &curve,
                &valid,
                nuc.p.floor_p,
                nuc.p.tau_rows,
                nuc.p.delta_plateau,
                nuc.p.sil_drop,
                nuc.p.a_sil,
            ));
            curves.push(curve);
        }
        // F1 envelope (zero-phase band-pass -> RMS dB -> smoothing)
        let f1: Vec<f32> = sos_filt_filt(&offline.samples)
            .iter()
            .map(|&v| v as f32)
            .collect();
        let env_db = energy_db_env(&f1);
        // Speaking-rate adaptation: rolling median duration of confirmed single-character plateaus (1-nucleus bursts),
        // effective from >= 2 samples; a same-command plateau gap below 1× the median character length counts as the same
        // plateau continuing. Cold start or too little evidence -> keep the validated 0.30 s.
        // Two passes: pass A merges the baseline and counts nuclei -> estimate the character length -> pass B recomputes
        // the bursts with the same-command merge rule (skipped when the threshold is unchanged).
        let mut single_durs: Vec<f64> = nuc.single_durs.clone();
        let compute_bursts = |gap_same_cmd: f64| -> Vec<(usize, usize)> {
            let mut union = vec![false; n];
            for ci in 0..cmds.len() {
                let mask: Vec<bool> = (0..n)
                    .map(|t| {
                        curves[ci][t] > floors[ci][t] + nuc.p.delta_plateau
                            && curves[ci][t] >= nuc.p.min_conf
                    })
                    .collect();
                let regs =
                    regions_from_mask(&mask, 0.08, nuc.p.merge_gap_sec, nuc.p.min_plateau_sec);
                // Same-command continuation merge (in rows: gap_sec / 0.08 s per row)
                let max_hole_rows = (gap_same_cmd / 0.08).floor() as usize;
                let mut merged: Vec<(usize, usize)> = Vec::new();
                for (a, b) in regs {
                    if let Some(last) = merged.last_mut() {
                        if a - last.1 <= max_hole_rows {
                            last.1 = b;
                            continue;
                        }
                    }
                    merged.push((a, b));
                }
                for (a, b) in merged {
                    for m in union.iter_mut().skip(a).take(b - a) {
                        *m = true;
                    }
                }
            }
            let regs = regions_from_mask(&union, 0.08, nuc.p.merge_gap_sec, nuc.p.min_plateau_sec);
            // Plateau midpoint -> energy burst bounds (the sliding-window curve lags ~0.3 s, so using plateau bounds directly would cut off the first nucleus) -> merge overlaps
            let mut bursts: Vec<(usize, usize)> = Vec::new();
            for (a, b) in regs {
                let mid_frame = (a + b) * 4; // (a+b)/2 rows ×0.08 s ÷ 0.01 s per frame
                let (a10, b10) = burst_bounds(&act_frames, mid_frame, nuc.p.burst_gap_frames);
                if let Some(last) = bursts.last_mut() {
                    if a10 <= last.1 {
                        last.1 = last.1.max(b10);
                        continue;
                    }
                }
                bursts.push((a10, b10));
            }
            bursts
        };
        let count_peaks = |bursts: &[(usize, usize)], sds: &mut Vec<f64>| -> Vec<Vec<usize>> {
            let mut all = Vec::with_capacity(bursts.len());
            for &(a10, b10) in bursts {
                let (_, peaks) = count_nuclei(
                    &env_db,
                    a10,
                    b10,
                    nuc.p.thr_q,
                    nuc.p.rel_db,
                    nuc.p.valley_db,
                    nuc.p.min_dist_frames,
                    nuc.p.smooth_win,
                );
                if peaks.len() == 1 {
                    sds.push((b10 - a10) as f64 * 0.01);
                }
                all.push(peaks);
            }
            all
        };
        let gap0 = nuc.p.merge_gap_sec;
        let mut bursts = compute_bursts(gap0);
        let mut peaks_all = count_peaks(&bursts, &mut single_durs);
        let gap1 = median_of(&single_durs)
            .filter(|_| single_durs.len() >= 2)
            .map(|m| m.max(nuc.p.merge_gap_sec))
            .unwrap_or(gap0);
        if (gap1 - gap0).abs() > 1e-9 {
            // Speaking-rate adaptation active: same-command plateaus are merged by 1× the median character length and recomputed
            bursts = compute_bursts(gap1);
            peaks_all = count_peaks(&bursts, &mut single_durs);
            eprintln!(
                "[nuclei] speaking-rate adaptation: median character length {gap1:.2}s -> recomputing with same-command plateau merging"
            );
        }
        let diag = nuclei_diag_on();
        let force_dtw = false;
        let dim = nuc
            .templates
            .per_cmd
            .first()
            .map(|t| t.centroid.len())
            .unwrap_or(0);
        let mut accepted: Vec<Accepted> = Vec::new();
        let mut seq_dbg = String::new();
        let mut n_nuc_pre = 0usize;
        for (bi, &(a10, b10)) in bursts.iter().enumerate() {
            let mut judged: Vec<NucJudged> = Vec::new();
            for &pf in &peaks_all[bi] {
                let tau = pf as f64 * 0.01;
                let g0 =
                    round_half_even((tau - nuc.p.ident_back_sec - 0.04) / 0.08).max(0) as usize;
                let g1 =
                    round_half_even((tau + nuc.p.ident_fwd_sec - 0.04) / 0.08).max(0) as usize + 1;
                let mut best = (-1.0f64, 0usize);
                let mut second = -1.0f64; // L0-b: second-best score (same form as the live path)
                for (ci, t) in nuc.templates.per_cmd.iter().enumerate() {
                    let c = pooled_cos(&nuc.st8.cs, g0, g1, &t.centroid);
                    if c > best.0 {
                        second = best.0;
                        best = (c, ci);
                    } else if c > second {
                        second = c;
                    }
                }
                if best.0 < nuc.p.min_conf {
                    continue;
                }
                let emb = window_embedding(&nuc.st8.cs, g0, g1, dim).unwrap_or_default();
                judged.push(NucJudged {
                    pf,
                    cmd: best.1,
                    score: best.0,
                    start: (tau - 0.04) as f32,
                    end: (tau + 0.04) as f32,
                    emb,
                });
                if diag {
                    eprintln!(
                        "[v2-nuclei-diag] burst {bi} {:.2}~{:.2} peak {:.2}s id {} cos {:.4} second {:.4} margin {:.4}",
                        a10 as f64 * 0.01,
                        b10 as f64 * 0.01,
                        tau,
                        cmds[best.1],
                        best.0,
                        second,
                        best.0 - second
                    );
                }
            }
            n_nuc_pre += judged.len();
            // Within a burst, adjacent same-command nuclei are cut into runs -> per-run word-instance decision (sequence template first, grouped fallback)
            let mut k = 0usize;
            while k < judged.len() {
                let cmd = judged[k].cmd;
                let mut j = k;
                while j + 1 < judged.len() && judged[j + 1].cmd == cmd {
                    j += 1;
                }
                let before = accepted.len();
                // Emission-level refractory watermark (same rule as flush_stage_run): live and replay-live agree bit for bit
                for a in emit_word_instance(
                    &judged[k..=j],
                    nuc.templates.per_cmd.get(cmd).and_then(|t| t.seq.as_ref()),
                    nuc.templates.per_cmd.get(cmd).map_or(1, |t| t.exp_nuclei),
                    nuc.p.min_conf,
                    force_dtw,
                    diag,
                    &cmds[cmd],
                ) {
                    let pf = a.peak_frame;
                    if pf >= nuc.refr_until_pf {
                        nuc.refr_until_pf = pf + nuc.p.refr_pf;
                        accepted.push(a);
                    } else {
                        nuc.refr_until_pf = nuc.refr_until_pf.max(pf + nuc.p.refr_pf);
                    }
                }
                for a in &accepted[before..] {
                    seq_dbg.push(cmds[a.cmd].as_str().chars().next().unwrap_or('?'));
                }
                k = j + 1;
            }
        }
        if diag {
            for (bi, &(a10, b10)) in bursts.iter().enumerate() {
                eprintln!(
                    "[v2-nuclei-diag] burst {bi} {:.2}~{:.2} n={}",
                    a10 as f64 * 0.01,
                    b10 as f64 * 0.01,
                    peaks_all[bi].len()
                );
            }
        }
        eprintln!(
            "[nuclei] bursts {} -> nuclei {} ({} triggers after group merging) sequence {}",
            bursts.len(),
            n_nuc_pre,
            accepted.len(),
            seq_dbg
        );
        // Rolling single-character duration evidence (online rolling median)
        nuc.single_durs = single_durs;
        self.accepted = accepted;
        self.emitted = 0;
        Ok(())
    }
}
pub(super) fn burst_bounds(act: &[bool], mid: usize, gap: usize) -> (usize, usize) {
    if act.is_empty() {
        return (0, 0);
    }
    let mut i = mid.min(act.len() - 1);
    if !act[i] {
        match (0..act.len())
            .filter(|&j| act[j])
            .min_by_key(|&j| (j.abs_diff(i), j))
        {
            Some(j) => i = j,
            None => return (i, i),
        }
    }
    let mut a = i as i64;
    let mut silence: i64 = 0;
    while a > 0 && silence <= gap as i64 {
        a -= 1;
        silence = if act[a as usize] { 0 } else { silence + 1 };
    }
    a += silence;
    let mut b = i as i64;
    silence = 0;
    while (b as usize) < act.len() - 1 && silence <= gap as i64 {
        b += 1;
        silence = if act[b as usize] { 0 } else { silence + 1 };
    }
    b += 1 - silence;
    (a.max(0) as usize, (b.max(0) as usize).min(act.len()))
}

/// Boolean mask -> contiguous intervals [(a,b)] (half-open row indices);
/// gaps longer than merge_gap/period split, intervals shorter than min_dur are dropped.
pub(super) fn regions_from_mask(
    mask: &[bool],
    period: f64,
    merge_gap: f64,
    min_dur: f64,
) -> Vec<(usize, usize)> {
    let idx: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter(|p| *p.1)
        .map(|p| p.0)
        .collect();
    if idx.is_empty() {
        return Vec::new();
    }
    let max_hole = (merge_gap / period).floor() as usize;
    let mut regs: Vec<(usize, usize)> = Vec::new();
    let mut a = idx[0];
    let mut p = idx[0];
    for &i in &idx[1..] {
        if i - p > max_hole {
            regs.push((a, p + 1));
            a = i;
        }
        p = i;
    }
    regs.push((a, p + 1));
    regs.into_iter()
        .filter(|(a, b)| (b - a) as f64 * period >= min_dur)
        .collect()
}

/// floor_track's first-segment −Δ correction plus silence decay
/// (the first valid value starts at q = x−Δ; invalid rows decay towards q_last − sil_drop at rate a_sil).
pub(super) fn floor_track_nuclei(
    curve: &[f64],
    valid: &[bool],
    p: f64,
    tau_rows: f64,
    delta: f64,
    sil_drop: f64,
    a_sil: f64,
) -> Vec<f64> {
    let a_up = 1.0 - (-1.0 / tau_rows.max(1.0)).exp();
    let a_dn = (a_up * (1.0 - p) / p.max(1e-6)).min(1.0);
    let mut q: Option<f64> = None;
    let mut q_last: Option<f64> = None;
    let mut out = Vec::with_capacity(curve.len());
    for i in 0..curve.len() {
        if valid[i] {
            let x = curve[i];
            let nq = match q {
                None => x - delta,
                Some(qv) => {
                    let a = if x >= qv { a_up } else { a_dn };
                    qv + a * (x - qv)
                }
            };
            q = Some(nq);
            q_last = Some(nq);
        } else if let Some(qv) = q {
            let target = q_last.unwrap_or(qv) - sil_drop;
            q = Some(qv + a_sil * (target - qv));
        }
        out.push(q.unwrap_or(0.0));
    }
    out
}

/// Single-command cosine curve core: slide the window [t−W+1, t], mean-pool the template rows and take the cosine against the centroid;
/// an activity fraction below gate_frac -> INVALID. Returns an N-length curve (the first W−1 entries are INVALID).
pub(super) fn plateau_curve(
    cs: &[Vec<f64>],
    act_row: &[f64],
    w: usize,
    gate_frac: f64,
    centroid: &[f32],
) -> Vec<f64> {
    let n = act_row.len();
    let mut out = vec![INVALID; n];
    if n < w || cs.len() < n + 1 {
        return out;
    }
    for t in w - 1..n {
        let hi = &cs[t + 1];
        let lo = &cs[t + 1 - w];
        let inv = 1.0 / w as f64;
        let mut dot = 0.0f64;
        let mut nrm = 0.0f64;
        for d in 0..centroid.len() {
            let m = (hi[d] - lo[d]) * inv;
            dot += m * centroid[d] as f64;
            nrm += m * m;
        }
        let gate: f64 = act_row[t + 1 - w..t + 1].iter().sum::<f64>() / w as f64;
        if gate >= gate_frac {
            let nrm = nrm.sqrt();
            out[t] = if nrm > 0.0 { dot / nrm } else { 0.0 };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    /// regions_from_mask: gap splitting and merging plus minimum-duration rejection
    #[test]
    fn regions_merge_and_min_dur() {
        // 10 rows at 0.08 s each: segment 1 = [0,3) (3 rows = 0.24 s); the 2-row hole (0.16 s) < 0.30 s -> merged with segment 2;
        // segment 2 = [5,8); then a large hole -> segment 3 = [20,21) (1 row = 0.08 s < 0.12 s) is dropped
        let mut mask = vec![false; 30];
        for i in 0..3 {
            mask[i] = true;
        }
        for i in 5..8 {
            mask[i] = true;
        }
        mask[20] = true;
        let regs = regions_from_mask(&mask, 0.08, 0.30, 0.12);
        assert_eq!(
            regs,
            vec![(0, 8)],
            "a 0.16 s hole (< 0.30 s) should merge, short segment dropped"
        );
    }

    /// burst_bounds: a 0.4 s activity hole splits bursts; a hole midpoint snaps to the nearest active frame
    #[test]
    fn burst_bounds_split_at_hole() {
        let mut act = vec![false; 200];
        for i in 10..30 {
            act[i] = true;
        } // 0.10~0.30s
        for i in 70..90 {
            act[i] = true;
        } // 0.70-0.90 s (hole 0.40 s > 0.30 s)
        let (a, b) = burst_bounds(&act, 20, 30);
        assert_eq!((a, b), (10, 30), "a 0.4 s hole must split the burst");
        let (a2, b2) = burst_bounds(&act, 80, 30);
        assert_eq!((a2, b2), (70, 90));
        let (a3, b3) = burst_bounds(&act, 50, 30);
        assert_eq!(
            (a3, b3),
            (70, 90),
            "the midpoint of a hole should snap to the burst containing the nearest active frame"
        );
    }

    /// floor_track_nuclei: the first valid value starts at −Δ; during silence it decays towards q_last − sil_drop
    #[test]
    fn floor_nuclei_first_segment_and_silence() {
        let mut curve = vec![INVALID; 10];
        curve.extend(vec![0.5; 40]);
        curve.extend(vec![INVALID; 100]);
        let mut valid = vec![false; 10];
        valid.extend(vec![true; 40]);
        valid.extend(vec![false; 100]);
        let q = floor_track_nuclei(
            &curve,
            &valid,
            0.20,
            37.5,
            0.09,
            0.15,
            1.0 - (-0.2f64).exp(),
        );
        assert!(
            (q[10] - (0.5 - 0.09)).abs() < 1e-12,
            "at the first valid frame the floor should be x - delta"
        );
        // On a constant valid segment the floor creeps towards x at rate a_up (asymmetric): 40 rows -> 0.41+0.09·0.645 ≈ 0.468
        assert!(
            (q[49] - 0.4682).abs() < 5e-3,
            "during a constant segment the floor climbs slowly, q[49]={}",
            q[49]
        );
        // During silence it decays towards q_last−0.15 = 0.468−0.15 ≈ 0.318 (essentially there after 100 rows)
        assert!(
            q[149] < q[49] - 0.14,
            "during silence the floor should decay toward q_last - 0.15, q[149]={}",
            q[149]
        );
        assert!(q[149] > q[49] - 0.16);
    }

    /// Speaking-rate adaptive group merging: a same-command plateau gap below 1× the median character length merges, above it stays separate
    #[test]
    fn adaptive_same_cmd_merge_rule() {
        let mut mask = vec![false; 100];
        for i in 10..14 {
            mask[i] = true;
        }
        for i in 20..24 {
            mask[i] = true;
        } // gap of 6 rows = 0.48 s
        let regs = regions_from_mask(&mask, 0.08, 0.30, 0.12);
        assert_eq!(regs.len(), 2, "baseline 0.30 s: no merge");
        let mut merged: Vec<(usize, usize)> = Vec::new();
        let max_hole = (0.50f64 / 0.08).floor() as usize; // median char length 0.50 s -> 1x rule
        for (a, b) in regs {
            if let Some(last) = merged.last_mut() {
                if a - last.1 <= max_hole {
                    last.1 = b;
                    continue;
                }
            }
            merged.push((a, b));
        }
        assert_eq!(
            merged,
            vec![(10, 24)],
            "a 0.48 s gap < 1x char length 0.50 s -> merge as the same command continuing"
        );
    }
}
