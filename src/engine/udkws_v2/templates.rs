//! Template construction: recordings -> per-command acoustic template.
//!
//! This is the write side of "template": `command_recordings/*.wav` are encoded on the 80 ms row grid,
//! the active span is taken from the relative activity criterion, and one centroid (plus, for
//! multi-nucleus commands, per-recording character centroids) is averaged out of the rows.
//!
//! The read side (identity matching against those centroids) lives in `identity.rs`; the runtime
//! container is `NucleiTemplates` in the parent module; persistence is `nuclei_cache` / `proto_io`.

use super::kernels::{
    act_flags_10ms_adaptive, act_flags_10ms_rel, active_range_secs, count_nuclei, energy_db_env,
    l2_normalize, median_of, sos_filt_filt,
};
use super::{Encoder256, EngineParams, NucleiParams, log_mel_amp_fbank};
use crate::features::{MEL_BINS, TARGET_SAMPLE_RATE, resample_linear};
use anyhow::Context;
use ndarray::Array2;

pub(crate) fn classify_recording(fname: &str, ids: &[String]) -> String {
    let mut best: Option<&str> = None;
    for id in ids {
        let pref = format!("{id}_");
        if fname.starts_with(&pref) && best.is_none_or(|b| id.len() > b.len()) {
            best = Some(id);
        }
    }
    match best {
        Some(id) => id.to_string(),
        None => fname.split('_').next().unwrap_or("").to_string(),
    }
}

/// 80 ms grid row accumulator for run_stream8: dedupe by frame group of 8 and keep the row from the latest chunk (fullest context).
/// Equivalent to v1's "audio queue + model output queue": model rows are keyed by **audio group number g**, not by
/// production time; audio frames [8g, 8g+8) correspond to that row, and the consumer takes rows and activity frames by the same g.
/// Offline run_stream8 (used for enrolment and template encoding): feats -> (rows8, secs8); secs = 0.08·g + 0.04.
fn encode_rows8_offline(
    enc: &mut Encoder256,
    feats: &[Vec<f32>],
) -> anyhow::Result<(Vec<Vec<f32>>, Vec<f64>)> {
    let t = feats.len();
    let mut best: std::collections::BTreeMap<usize, Vec<f32>> = Default::default();
    if t >= 8 {
        let mut start = 0usize;
        while start < t {
            let end = (start + enc.chunk_frames).min(t);
            let n = end - start;
            let mut chunk = Array2::<f32>::zeros((enc.chunk_frames, MEL_BINS));
            for i in 0..n {
                let row = &feats[start + i];
                for b in 0..MEL_BINS {
                    chunk[[i, b]] = row[b];
                }
            }
            let rows = enc.run_chunk(&chunk, n as i64)?;
            let k = start / 8;
            for (j, r) in rows.into_iter().enumerate() {
                let g = k + j;
                if 8 * (g + 1) <= end {
                    best.insert(g, r); // Later blocks overwrite
                }
            }
            start += 8;
        }
    }
    let rows: Vec<Vec<f32>> = best.values().cloned().collect();
    let secs: Vec<f64> = best.keys().map(|&g| 0.08 * g as f64 + 0.04).collect();
    Ok((rows, secs))
}

/// Build every command's template plus the syllable-length prior (whole-directory regeneration).
pub(crate) fn build_nuclei_templates(
    enc: &mut Encoder256,
    cr_dir: &std::path::Path,
    cmds: &[String],
    gate: f64,
) -> anyhow::Result<(Vec<CommandTemplate>, f64)> {
    let mut per_cmd: Vec<CommandTemplate> = Vec::with_capacity(cmds.len());
    for cmd in cmds {
        per_cmd.push(build_nuclei_template_for_cmd(enc, cr_dir, cmd, cmds, gate)?);
    }
    // sum/len*0.08 -- floating point is not associative, so keep the order (and the expression) identical
    // to prior_from_med_rows: startup's cached prior must match this one bit for bit.
    let prior =
        per_cmd.iter().map(|t| t.med_rows).sum::<f64>() / per_cmd.len().max(1) as f64 * 0.08;
    Ok((per_cmd, prior))
}

/// One command's acoustic template -- the single per-command shape of the whole pipeline.
///
/// `build_nuclei_template_for_cmd` and `nuclei_cache` produce it; `construct::plan_templates` then rewrites
/// `exp_nuclei` (phrase cap + multi-nuclei override) and may drop `seq` before it lands in `NucleiTemplates`.
/// The on-disk `CmdEntry` keeps the pre-policy numbers, so nothing downstream may assume `exp_nuclei` is the
/// median from the recordings once construction has run.
#[derive(Debug, Clone)]
pub(crate) struct CommandTemplate {
    /// Whole-word mean centroid (the identity template)
    pub centroid: Vec<f32>,
    /// Median row count of the recordings (input to the syllable-length prior)
    pub med_rows: f64,
    /// Expected nucleus count for this command
    pub exp_nuclei: usize,
    /// Per-recording character centroids; `None` = not a sequence command (one nucleus, or every split failed)
    pub seq: Option<CmdSeqTemplate>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CmdSeqTemplate {
    /// Per recording -> per character -> centroid (each L2-normalized, dim=256). Only recordings with >= 2 nuclei and a complete character split qualify.
    pub recs: Vec<Vec<Vec<f32>>>,
    /// Expected nucleus count = median nucleus count per recording (rounded, >= 1)
    pub n: usize,
}

pub(crate) fn build_nuclei_template_for_cmd(
    enc: &mut Encoder256,
    cr_dir: &std::path::Path,
    cmd: &str,
    cand: &[String],
    gate: f64,
) -> anyhow::Result<CommandTemplate> {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(cr_dir)
        .with_context(|| format!("failed to read command_recordings: {}", cr_dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("wav")
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map_or(false, |n| classify_recording(n, cand) == cmd)
        })
        .collect();
    files.sort();
    anyhow::ensure!(
        !files.is_empty(),
        "command {cmd} has no template recordings in command_recordings"
    );
    let p = NucleiParams::default();
    let dim = enc.out_dim;
    let vp = EngineParams {
        act_db: gate,
        ..EngineParams::default()
    };
    let mut all_rows: Vec<Vec<f32>> = Vec::new();
    let mut rec_cnt: Vec<f64> = Vec::new();
    let mut seq_recs: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut nuclei_counts: Vec<f64> = Vec::new();
    for f in &files {
        // L1 dual-compatible read: recordings are ciphertext in the release form (recordings::read_wav_auto detects the magic)
        let (sr, samples) = crate::recordings::read_wav_auto(f)
            .map_err(|e| anyhow::anyhow!("failed to read {f:?}: {e}"))?;
        let samples = resample_linear(&samples, sr, TARGET_SAMPLE_RATE);
        let feats = log_mel_amp_fbank(&samples);
        // Template-side activity range: the same relative criterion the live path uses (kernel `act_flags_10ms_rel`)
        let (a_s, b_s) = active_range_secs(&act_flags_10ms_rel(&samples));
        enc.reset_state();
        let (rows8, secs8) = encode_rows8_offline(enc, &feats)?;
        let keep8: Vec<Vec<f32>> = rows8
            .iter()
            .zip(secs8.iter())
            .filter(|p| a_s <= *p.1 && *p.1 <= b_s)
            .map(|(r, _)| r.clone())
            .collect();
        let keep8_n = keep8.len();
        if keep8_n > 0 {
            all_rows.extend(keep8);
        }
        let act = act_flags_10ms_adaptive(&samples, &vp);
        let n_i = if let (Some(a10), Some(b10)) =
            (act.iter().position(|&x| x), act.iter().rposition(|&x| x))
        {
            let f1: Vec<f32> = sos_filt_filt(&samples).iter().map(|&v| v as f32).collect();
            let env_db = energy_db_env(&f1);
            let (_, peaks) = count_nuclei(
                &env_db,
                a10,
                b10,
                p.thr_q,
                p.rel_db,
                p.valley_db,
                p.min_dist_frames,
                p.smooth_win,
            );
            let mut chars: Vec<Vec<f32>> = Vec::with_capacity(peaks.len());
            for &pf in &peaks {
                let tau = pf as f64 * 0.01;
                let (w0, w1) = (tau - p.ident_back_sec, tau + p.ident_fwd_sec);
                let mut mean = vec![0.0f32; dim];
                let mut cnt = 0usize;
                for (r, s) in rows8.iter().zip(secs8.iter()) {
                    if w0 <= *s && *s <= w1 && a_s <= *s && *s <= b_s {
                        for (m, x) in mean.iter_mut().zip(r.iter()) {
                            *m += x;
                        }
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    for m in mean.iter_mut() {
                        *m /= cnt as f32;
                    }
                    l2_normalize(&mut mean);
                    chars.push(mean);
                }
            }
            let n_i = peaks.len();
            // Incomplete character split (empty window) -> that recording stays out of the sequence templates (its count still feeds the median, reflecting the real split)
            if n_i >= 2 && chars.len() == n_i {
                seq_recs.push(chars);
            }
            n_i
        } else {
            0
        };
        nuclei_counts.push(n_i as f64);
        if keep8_n > 0 {
            rec_cnt.push(keep8_n as f64);
        }
    }
    anyhow::ensure!(
        !all_rows.is_empty(),
        "the template recordings of command {cmd} have no active rows"
    );
    let d = all_rows[0].len();
    let mut mean = vec![0.0f32; d];
    for r in &all_rows {
        for (m, x) in mean.iter_mut().zip(r.iter()) {
            *m += x;
        }
    }
    for m in mean.iter_mut() {
        *m /= all_rows.len() as f32;
    }
    l2_normalize(&mut mean);
    // Expected nucleus count = median nucleus count per recording (rounded, >= 1). n == 1 -> clear the sequence (single-character commands use
    // the current path entirely); n >= 2 but every character split failed (empty sequence) -> the runtime falls back to grouping as if there were no template.
    let exp_nuclei = (median_of(&nuclei_counts).unwrap_or(1.0).round() as usize).max(1);
    if exp_nuclei < 2 {
        seq_recs.clear();
    }
    eprintln!(
        "[seq] {cmd}: expected nuclei {exp_nuclei}, {} sequence templates (per-recording nucleus counts {:?})",
        seq_recs.len(),
        nuclei_counts
            .iter()
            .map(|&x| x as usize)
            .collect::<Vec<_>>()
    );
    Ok(CommandTemplate {
        centroid: mean,
        med_rows: median_of(&rec_cnt).unwrap_or(4.0).max(3.0),
        seq: (!seq_recs.is_empty()).then(|| CmdSeqTemplate {
            recs: seq_recs,
            n: exp_nuclei,
        }),
        exp_nuclei,
    })
}
