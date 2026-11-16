use super::*;

pub(super) fn act_gate_step(nf: &mut Option<f64>, db: f64, p: &EngineParams) -> f64 {
    if p.act_gate_fixed {
        return p.act_db;
    }
    let gate = match *nf {
        None => p.act_db,
        Some(v) => (v + p.act_gate_margin).clamp(p.act_gate_floor, p.act_gate_ceiling),
    };
    if db < gate - ACT_GATE_HYST_DB {
        *nf = Some(match *nf {
            None => db,
            Some(v) => v + p.act_floor_alpha * (db - v),
        });
    } else if let Some(v) = *nf {
        if db < gate + p.act_gate_up_guard_db && p.act_gate_up_alpha > 0.0 {
            *nf = Some(v + p.act_gate_up_alpha * (db - v));
        }
    }
    gate
}

/// Banker's rounding (round half to even) -- refr_rows = round(refr/period)
pub(super) fn round_half_even(x: f64) -> i64 {
    let f = x.floor();
    let diff = x - f;
    if diff > 0.5 {
        f as i64 + 1
    } else if diff < 0.5 {
        f as i64
    } else if (f as i64) % 2 == 0 {
        f as i64
    } else {
        f as i64 + 1
    }
}

pub(super) fn l2_normalize(v: &mut [f32]) {
    let nrm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if nrm > 0.0 {
        for x in v.iter_mut() {
            *x /= nrm;
        }
    }
}

pub(super) fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let rank = (n as f64 - 1.0) * q / 100.0;
    let lo = rank.floor().max(0.0) as usize;
    let hi = (rank.ceil() as usize).min(n - 1);
    let frac = rank - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub(super) fn percentile_linear(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile_sorted(&s, q)
}

/// Direct-form I biquad forward filtering (one SOS section), zero initial state
pub(super) fn biquad_forward(x: &[f64], s: &[f64; 6]) -> Vec<f64> {
    let (b0, b1, b2) = (s[0], s[1], s[2]);
    let (a1, a2) = (s[4] / s[3], s[5] / s[3]);
    let mut y = vec![0.0f64; x.len()];
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, &xi) in x.iter().enumerate() {
        let yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        y[i] = yi;
        x2 = x1;
        x1 = xi;
        y2 = y1;
        y1 = yi;
    }
    y
}

/// Zero-phase filtfilt (SOS cascade forward -> backward -> forward; odd-reflection padding of 64 samples ≈ 4 ms at both ends).
/// Known difference: scipy's sosfiltfilt initializes with the lfilter_zi steady state while this starts from zero -- interior
/// segments (further than ~64 samples from the edge) match to 1e-5 (see the unit test), and the difference is confined to the ~4 ms transient at each end;
/// counted bursts always sit inside the session (earliest at 0.9 s), so it does not matter.
pub(super) fn sos_filt_filt(x: &[f32]) -> Vec<f64> {
    const PAD: usize = 64;
    let n = x.len();
    if n < 2 * PAD + 8 {
        return vec![0.0; n];
    }
    let mut v = vec![0.0f64; n + 2 * PAD];
    for i in 0..n {
        v[PAD + i] = x[i] as f64;
    }
    for i in 0..PAD {
        v[PAD - 1 - i] = 2.0 * x[0] as f64 - x[i + 1] as f64;
        v[PAD + n + i] = 2.0 * x[n - 1] as f64 - x[n - 2 - i] as f64;
    }
    let mut y = v;
    for s in F1_SOS_300_900_16K.iter() {
        y = biquad_forward(&y, s);
    }
    y.reverse();
    for s in F1_SOS_300_900_16K.iter() {
        y = biquad_forward(&y, s);
    }
    y.reverse();
    y[PAD..PAD + n].to_vec()
}

/// 10 ms-grid RMS dB envelope
pub(super) fn energy_db_env(samples: &[f32]) -> Vec<f64> {
    let hop = 160usize;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + hop <= samples.len() {
        let rms =
            (samples[i..i + hop].iter().map(|s| s * s).sum::<f32>() / hop as f32).sqrt() + 1e-9;
        out.push(20.0 * (rms as f64).log10());
        i += hop;
    }
    if out.is_empty() {
        out.push(0.0);
    }
    out
}

/// Moving average in the dB domain (mode='same' semantics: out-of-window counts as 0, denominator = window length)
pub(super) fn smooth_env(env: &[f64], win: usize) -> Vec<f64> {
    if win <= 1 || env.is_empty() {
        return env.to_vec();
    }
    let half = win / 2;
    let mut out = Vec::with_capacity(env.len());
    for i in 0..env.len() {
        let a = i.saturating_sub(half);
        let b = (i + half).min(env.len() - 1);
        let s: f64 = env[a..=b].iter().sum();
        out.push(s / win as f64);
    }
    out
}

pub(super) fn find_peaks_height_distance(seg: &[f64], thr: f64, dist: usize) -> Vec<usize> {
    let mut cands: Vec<(usize, f64)> = Vec::new();
    for i in 1..seg.len().saturating_sub(1) {
        if seg[i] >= seg[i - 1] && seg[i] > seg[i + 1] && seg[i] >= thr {
            cands.push((i, seg[i]));
        }
    }
    cands.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let mut pk: Vec<usize> = Vec::new();
    for &(i, _) in &cands {
        if pk.iter().all(|&j| i.abs_diff(j) >= dist) {
            pk.push(i);
        }
    }
    pk.sort_unstable();
    pk
}

/// Syllable-nucleus counting: Q{thr_q} − rel_db relative threshold + minimum peak distance + valley-depth merging (iterated to a fixed point, keeping the higher peak).
/// Returns (nucleus count, list of absolute peak frames).
pub(super) fn count_nuclei(
    env: &[f64],
    a: usize,
    b: usize,
    thr_q: f64,
    rel_db: f64,
    valley_db: f64,
    dist_frames: usize,
    smooth_win: usize,
) -> (usize, Vec<usize>) {
    let smoothed = smooth_env(env, smooth_win);
    let ai = a.min(smoothed.len());
    let bi = b.min(smoothed.len());
    if bi <= ai {
        return (0, Vec::new());
    }
    let seg = &smoothed[ai..bi];
    if seg.len() < 3 {
        return (0, Vec::new());
    }
    let thr = percentile_linear(seg, thr_q) - rel_db;
    let mut pk = find_peaks_height_distance(seg, thr, dist_frames);
    loop {
        if pk.len() <= 1 {
            break;
        }
        let mut changed = false;
        for i in 0..pk.len() - 1 {
            let (p1, p2) = (pk[i], pk[i + 1]);
            let val = seg[p1..=p2].iter().cloned().fold(f64::INFINITY, f64::min);
            if seg[p1].min(seg[p2]) - val < valley_db {
                pk.remove(if seg[p1] <= seg[p2] { i } else { i + 1 });
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    (pk.len(), pk.iter().map(|&p| p + ai).collect())
}

/// Rolling median (for adaptive group merging)
pub(super) fn median_of(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    Some(if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    })
}

/// 10 ms activity frame flag (RMS dB > thr)
#[cfg(test)]
pub(super) fn act_flags_10ms(samples: &[f32], thr_db: f64) -> Vec<bool> {
    energy_db_env(samples).iter().map(|&d| d > thr_db).collect()
}

/// The relative criterion itself (pure function, unit-testable): midpoint gate plus a relative floor.
pub(super) fn act_flags_10ms_rel(samples: &[f32]) -> Vec<bool> {
    let env = energy_db_env(samples);
    let p20 = percentile_linear(&env, 20.0);
    let p99 = percentile_linear(&env, 99.0);
    let thr = (p20 + 0.5 * (p99 - p20)).max(p20 + TPL_REL_FLOOR_DB);
    env.iter().map(|&d| d > thr).collect()
}

pub(super) fn act_flags_10ms_adaptive(samples: &[f32], p: &EngineParams) -> Vec<bool> {
    let mut nf: Option<f64> = None;
    energy_db_env(samples)
        .iter()
        .map(|&d| {
            let gate = act_gate_step(&mut nf, d, p);
            d > gate
        })
        .collect()
}

pub(super) fn active_range_secs(act: &[bool]) -> (f64, f64) {
    let idx: Vec<usize> = act
        .iter()
        .enumerate()
        .filter(|p| *p.1)
        .map(|p| p.0)
        .collect();
    if idx.is_empty() {
        return (0.0, 0.0);
    }
    let a = idx[0].saturating_sub(3);
    let b = (idx[idx.len() - 1] + 3).min(act.len() - 1);
    (a as f64 * 0.01, b as f64 * 0.01)
}
