use super::{ACT_GATE_HYST_DB, EngineParams, F1_SOS_300_900_16K};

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

/// 10 ms activity frame flag (RMS dB > thr)
#[cfg(test)]
pub(super) fn act_flags_10ms(samples: &[f32], thr_db: f64) -> Vec<bool> {
    energy_db_env(samples).iter().map(|&d| d > thr_db).collect()
}

/// Relative floor of the template-side activity criterion (dB above the 20th percentile). The live path
/// uses the adaptive noise floor instead; templates keep this fixed floor so a recording's own loudness
/// does not move the boundary.
pub(super) const TPL_REL_FLOOR_DB: f64 = 5.0;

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

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::test_support::synthetic_env;
    #[test]
    fn tpl_act_rel_is_gain_invariant_and_lands_on_speech() {
        // 1 s: 0.30-0.60 s is "speech" (amplitude 0.20) and the rest is "silence" (amplitude 0.002) -- roughly 40 dB apart
        let synth = |scale: f32| -> Vec<f32> {
            (0..16000)
                .map(|i| {
                    let t = i as f32 / 16000.0;
                    let amp = if (0.30..0.60).contains(&t) {
                        0.20
                    } else {
                        0.002
                    };
                    amp * (i as f32 * 0.3).sin() * scale
                })
                .collect()
        };
        let a = act_flags_10ms_rel(&synth(1.0));
        let b = act_flags_10ms_rel(&synth(0.1)); // Overall −20 dB
        assert_eq!(
            a, b,
            "the relative gate must be invariant to overall gain (per-frame flags identical)"
        );
        let (a_s, b_s) = active_range_secs(&a);
        assert!(
            (0.20..0.40).contains(&a_s),
            "the window start must land in the speech region: a_s={a_s}"
        );
        assert!(
            (0.50..0.70).contains(&b_s),
            "the window end must land in the speech region: b_s={b_s}"
        );
        // Contrast: the old hard-coded −40 dB gate necessarily fails at an overall −30 dB level -- speech peaks drop to about −47 dB and are all cut.
        // (−20 dB speech is still −37 dB and barely clears −40, which is why −30 dB is used to reproduce the collapse explicitly.)
        let (a_s_abs, b_s_abs) = active_range_secs(&act_flags_10ms(&synth(0.03), -40.0));
        assert!(
            (b_s_abs - a_s_abs) + 0.10 < (b_s - a_s),
            "the old absolute gate must collapse clearly: abs={a_s_abs}..{b_s_abs} rel={a_s}..{b_s}"
        );
    }

    /// Relative floor: an almost constant low-level noise (range → 0) must not be judged as a large activity region.
    #[test]
    fn tpl_act_rel_floor_rejects_flat_noise() {
        let s: Vec<f32> = (0..16000).map(|i| 0.001 * (i as f32 * 0.7).sin()).collect();
        let act = act_flags_10ms_rel(&s);
        let n = act.iter().filter(|&&x| x).count();
        assert!(
            n < act.len() / 5,
            "pure noise must not produce a large active region: {n}/{}",
            act.len()
        );
    }

    /// Noise-floor EMA convergence: nf converges exponentially from −50 towards −60, closed form nf_n = −60 + 10·0.95^n
    /// (α=0.05; the gate follows towards nf+6). Checked against the analytic form, in the same style as floor_track_asymmetric_rates.
    #[test]
    fn act_gate_noise_floor_ema_converges() {
        let p = e2_gate_params_adaptive();
        let mut nf: Option<f64> = Some(-50.0);
        for n in 1..=100usize {
            let g = act_gate_step(&mut nf, -60.0, &p);
            let expect_nf = -60.0 + 10.0 * 0.95f64.powi(n as i32);
            assert!(
                (nf.unwrap() - expect_nf).abs() < 1e-9,
                "the floor at step {n} must equal the closed form {expect_nf:.4}, got {}",
                nf.unwrap()
            );
            // A −60 dB frame stays below gate−6 (true throughout while the gate <= −44) -> updated every frame
            // The gate uses the pre-update floor: g_n = nf_{n−1} + margin
            let expect_prev = -60.0 + 10.0 * 0.95f64.powi(n as i32 - 1);
            assert!(
                (g - (expect_prev + 6.0)).abs() < 1e-9,
                "gate = previous floor + margin"
            );
        }
        assert!(
            (nf.unwrap() + 60.0).abs() < 0.1,
            "the floor must converge within ±0.1 dB after 100 steps"
        );
    }

    /// Gate clamping: the floor (very low noise) and ceiling (very high noise) bounds take effect,
    /// and loud frames fail the floor-sample test, so the estimate is never polluted by speech.
    #[test]
    fn act_gate_clamped_to_floor_and_ceiling() {
        let p = e2_gate_params_adaptive();
        // floor: a −120 dB noise floor (digital silence) -> the gate clamps at −70
        let mut nf = Some(-120.0);
        assert_eq!(act_gate_step(&mut nf, -120.0, &p), p.act_gate_floor);
        let mut nf = Some(-20.0);
        assert_eq!(act_gate_step(&mut nf, -15.0, &p), p.act_gate_ceiling);
        assert_eq!(
            nf,
            Some(-20.0),
            "speech-level frames must not update the floor"
        );
        // Grey-band frames at the ceiling (db=−19, between gate−30 and gate+12=−18) do creep upward (for comparison)
        let mut nf2 = Some(-20.0);
        let _ = act_gate_step(&mut nf2, -19.0, &p);
        assert!(
            nf2.unwrap() > -20.0,
            "grey-band frames still creep the floor up while clamped by the ceiling"
        );
    }

    #[test]
    fn act_gate_gray_band_lifts_toward_ambient() {
        let p = e2_gate_params_adaptive();
        let mut nf: Option<f64> = Some(-64.6);
        for n in 1..=2000usize {
            let g = act_gate_step(&mut nf, -50.0, &p);
            let expect_nf = -50.0 - 14.6 * 0.999f64.powi(n as i32);
            if matches!(n, 1 | 100 | 1000) {
                assert!(
                    (nf.unwrap() - expect_nf).abs() < 1e-9,
                    "the floor at step {n} must equal the closed form {expect_nf:.4}, got {}",
                    nf.unwrap()
                );
            }
            let _ = g;
        }
        assert!(
            nf.unwrap() >= -56.0,
            "after 2000 frames (20 s) the noise floor should rise to >= -56 (gate >= -50: ambient counts as silence)"
        );
        // The last frame's gate uses the previous floor: gate = nf_1999 + 6 >= −50 -> that frame at −50 is no longer active
        let g = act_gate_step(&mut nf, -50.0, &p);
        assert!(
            g >= -50.0,
            "after convergence an ambient frame must be judged silent (gate {g} >= -50)"
        );
    }

    #[test]
    fn act_gate_low_amplitude_attenuation_adaptive_detects() {
        let sr = 16000usize;
        let mut samples: Vec<f32> = Vec::new();
        // 100 Hz noise floor (whole cycles per frame -> no frame-RMS ripple): A=8e−4 -> RMS −64.9 dB
        let (noise_a, tone_a) = (8e-4f64, 0.1f64);
        let seg = |samples: &mut Vec<f32>, secs: f64, amp: f64, freq: f64| {
            for i in 0..(secs * sr as f64) as usize {
                let t = i as f64 / sr as f64;
                samples.push((amp * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32);
            }
        };
        seg(&mut samples, 0.5, noise_a, 100.0);
        for _ in 0..3 {
            seg(&mut samples, 0.3, tone_a, 400.0);
            seg(&mut samples, 0.3, noise_a, 100.0);
        }
        let frame_n = samples.len() / 160;

        // Contrast: |att| × gate mode -> (active frame count, number of active runs, final gate)
        let run = |fixed: bool, att_db: f64| -> (usize, usize, f64) {
            let scale = 10f64.powf(att_db / 20.0);
            let scaled: Vec<f32> = samples.iter().map(|&s| (s as f64 * scale) as f32).collect();
            let env = energy_db_env(&scaled);
            assert_eq!(env.len(), frame_n);
            let p = EngineParams {
                act_gate_fixed: fixed,
                act_db: -40.0,
                ..EngineParams::default()
            };
            let mut nf: Option<f64> = None;
            let mut act = 0usize;
            let mut runs = 0usize;
            let mut prev = false;
            let mut last_gate = f64::NAN;
            for &db in &env {
                let gate = act_gate_step(&mut nf, db, &p);
                let a = db > gate;
                if a {
                    act += 1;
                }
                if a && !prev {
                    runs += 1;
                }
                prev = a;
                last_gate = gate;
            }
            (act, runs, last_gate)
        };

        // Expected values (analytic): a syllable region is 3×0.30 s = 90 frames; the adaptive gate is floor+6, and once the floor decays below
        // −71 dB the gate hits the floor clamp (−20/−30 dB levels give a −84.9/−94.9 floor -> gate = −70)
        let tone_frames = 90usize;
        let pd = e2_gate_params_adaptive();
        let noise_db0 = 20.0 * (noise_a / 2f64.sqrt()).log10();
        for &att in &[0.0, -20.0, -30.0] {
            let (fa, fr, _) = run(true, att);
            let (aa, ar, ag) = run(false, att);
            if att == 0.0 {
                assert_eq!(
                    fa, tone_frames,
                    "fixed gate 0 dB: the syllable segment is active as usual"
                );
            } else {
                assert_eq!(
                    fa, 0,
                    "fixed gate @{att} dB: all frames blocked (reproduces the zero-recognition root cause)"
                );
                assert_eq!(fr, 0);
            }
            assert_eq!(
                aa, tone_frames,
                "adaptive gate @{att} dB: the syllable segment is fully detected"
            );
            assert_eq!(
                ar, 3,
                "adaptive gate @{att} dB: 3 contiguous active segments"
            );
            let expect_gate = ((noise_db0 + att) + pd.act_gate_margin)
                .clamp(pd.act_gate_floor, pd.act_gate_ceiling);
            assert!(
                (ag - expect_gate).abs() < 0.1,
                "adaptive gate @{att} dB should be {expect_gate:.2} (noise floor + 6, floor clamp in effect); got {ag:.2}"
            );
        }
    }

    #[test]
    fn template_act_flags_adaptive_includes_weak_second_syllable() {
        let sr = 16000usize;
        let seg = |samples: &mut Vec<f32>, secs: f64, amp: f64, freq: f64| {
            for i in 0..(secs * sr as f64) as usize {
                let t = i as f64 / sr as f64;
                samples.push((amp * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32);
            }
        };
        let mut samples = Vec::new();
        // Layout: strong 0.4 s (−13 dB) -> gap 0.2 s (pure floor) -> weak 0.4 s (−53 dB) -> floor 0.2 s
        // A 50 Hz @ −70 dB noise floor runs throughout (RMS = a/√2 -> a = 10^(−70/20)·√2 ≈ 4.47e−4)
        let bed = 4.47e-4f32;
        let n = (1.2 * sr as f64) as usize;
        for i in 0..n {
            let t = i as f64 / sr as f64;
            samples.push(bed * (2.0 * std::f64::consts::PI * 50.0 * t).sin() as f32);
        }
        for (off, secs, amp, freq) in [
            (0.0, 0.4, 0.2236, 300.0), // strong syllable
            (0.6, 0.4, 0.0022, 300.0), // weak syllable (below -40, above the adaptive gate)
        ] {
            let s0 = (off * sr as f64) as usize;
            let mut syl = Vec::new();
            seg(&mut syl, secs, amp, freq);
            for (k, x) in syl.into_iter().enumerate() {
                samples[s0 + k] += x;
            }
        }
        let fixed = act_flags_10ms(&samples, -40.0);
        assert!(
            EngineParams::default().act_gate_fixed,
            "the default must be a fixed gate"
        );
        let n = |v: &[bool]| v.iter().filter(|&&x| x).count();
        assert_eq!(n(&fixed), 40, "fixed -40: only the strong syllable is seen");
        assert_eq!(
            n(&act_flags_10ms_adaptive(&samples, &EngineParams::default())),
            40,
            "default fixed gate: template side uses the same rule; the weak syllable (-53 < -40) is not counted"
        );
        assert_eq!(
            n(&act_flags_10ms_adaptive(
                &samples,
                &EngineParams {
                    act_gate_fixed: false,
                    ..EngineParams::default()
                }
            )),
            80,
            "explicit adaptive gate (opt-in): both syllables counted (template exp=2 after symmetry)"
        );
    }

    /// count_nuclei: four deep-valley bumps -> 4 nuclei (identical at valley depths 2 and 6 dB)
    #[test]
    fn count_nuclei_deep_valleys() {
        let env = synthetic_env(
            &[
                (0.20, 0.0, 0.05),
                (0.50, -1.0, 0.05),
                (0.80, -2.0, 0.05),
                (1.10, -3.0, 0.05),
            ],
            1.5,
        );
        for valley in [2.0f64, 6.0] {
            let (n, peaks) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, valley, 12, 5);
            assert_eq!(
                n, 4,
                "valley depth {valley} should yield 4 nuclei, peaks={peaks:?}"
            );
            // Peak positions should land within ±30 ms of each bump centre
            for (p, c) in peaks.iter().zip([0.20, 0.50, 0.80, 1.10]) {
                assert!((*p as f64 * 0.01 - c).abs() < 0.03);
            }
        }
    }

    /// count_nuclei: a shallow saddle (0.2 dB valley) merges two peaks into 1 nucleus under a 2 dB valley rule; a deep valley keeps them apart
    #[test]
    fn count_nuclei_shallow_saddle_merges() {
        // Hand-built envelope: peak 0 dB@40, peak −0.3 dB@50, saddle −0.5 dB@45 (valley depth 0.2 dB)
        let mut env = vec![-40.0f64; 100];
        env[39] = -2.0;
        env[40] = 0.0;
        env[41] = -2.0;
        for (i, e) in env.iter_mut().enumerate().skip(42).take(8) {
            *e = -0.5 + (i as f64 - 45.0).abs() * 0.06; // 42..50 linear saddle (45 is lowest at −0.5)
        }
        env[45] = -0.5;
        env[50] = -0.3;
        env[51] = -0.4;
        let (n, peaks) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, 2.0, 1, 1);
        assert_eq!(
            n, 1,
            "a shallow-saddle double peak should merge into 1 nucleus (keep the higher one @40), peaks={peaks:?}"
        );
        // Deep-valley contrast: saddle −10 dB (depth 9.7 dB >= 6) -> separate
        let mut env2 = env.clone();
        env2[45] = -10.0;
        let (n2, _) = count_nuclei(&env2, 0, env2.len(), 99.0, 25.0, 6.0, 1, 1);
        assert_eq!(n2, 2, "a deep-valley double peak must stay split");
    }

    /// count_nuclei: the relative threshold (Q99−25 dB) keeps a −20 dB weak nucleus (an absolute threshold would miss it) and rejects −30 dB
    #[test]
    fn count_nuclei_relative_threshold_keeps_weak() {
        let env = synthetic_env(
            &[(0.20, 0.0, 0.05), (0.60, -20.0, 0.05), (1.00, -30.0, 0.05)],
            1.3,
        );
        let (n, peaks) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, 2.0, 12, 5);
        assert_eq!(
            n, 2,
            "a strong nucleus plus a -20 dB weak nucleus should both count (-30 dB is below the threshold), peaks={peaks:?}"
        );
    }

    /// count_nuclei: peak distance 0.12 s (12 frames) -- two spikes 0.06 s apart merge, keeping the higher one
    #[test]
    fn count_nuclei_min_distance_merges_close_peaks() {
        let env = synthetic_env(
            &[(0.30, 0.0, 0.02), (0.36, -1.0, 0.02), (0.80, -2.0, 0.05)],
            1.2,
        );
        let (n, peaks) = count_nuclei(&env, 0, env.len(), 99.0, 25.0, 2.0, 12, 1);
        assert_eq!(
            n, 2,
            "closely spaced peaks should merge (keep the higher) plus the far peak, peaks={peaks:?}"
        );
        assert!(
            (peaks[0] as f64 * 0.01 - 0.30).abs() < 0.011,
            "the retained one should be the higher peak @0.30 s"
        );
    }

    /// sos_filt_filt: verified against fixed scipy sosfiltfilt values (same input signal, interior points and tail)
    #[test]
    fn sos_filt_filt_matches_scipy_reference() {
        let n = 1600usize;
        let mut x = vec![0.0f32; n];
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f64 / 16000.0;
            *v = (0.5 * (2.0 * std::f64::consts::PI * 600.0 * t).sin()
                + 0.3 * (2.0 * std::f64::consts::PI * 3000.0 * t).sin()
                + 0.4 * (2.0 * std::f64::consts::PI * 80.0 * t).sin()) as f32;
        }
        x[800] += 1.0;
        let y = sos_filt_filt(&x);
        let ref_inner = [
            0.35357478f64,
            0.42635375,
            0.47557500,
            0.49851867,
            0.49391699,
            0.46202486,
            0.40460560,
            0.32483291,
            0.22711513,
            0.11685200,
        ];
        for (k, &r) in ref_inner.iter().enumerate() {
            assert!(
                (y[590 + k] - r).abs() < 1e-5,
                "interior point y[{}]={} vs scipy {r}",
                590 + k,
                y[590 + k]
            );
        }
        // Known boundary: the tail transient differs from scipy by ~0.05 (scipy's sosfiltfilt initializes with the lfilter_zi steady state
        // while this starts from zero; see the sos_filt_filt comment). Counted bursts always sit inside the session, so only boundedness of the tail is asserted.
        for (k, &v) in y[1595..].iter().enumerate() {
            assert!(v.abs() < 1.0, "tail |y[{}]|={v} out of range", 1595 + k);
        }
    }

    /// F1 band-pass selectivity: the 600 Hz passband is ≈1, while 80 Hz and 3 kHz are suppressed by >= 30 dB
    #[test]
    fn f1_bandpass_selectivity() {
        let n = 8000usize;
        let gain_at = |f: f64| -> f64 {
            let mut x = vec![0.0f32; n];
            for (i, v) in x.iter_mut().enumerate() {
                let t = i as f64 / 16000.0;
                *v = (2.0 * std::f64::consts::PI * f * t).sin() as f32;
            }
            let y = sos_filt_filt(&x);
            let start = n / 4; // skip the edge transient
            let rms: f64 =
                y[start..].iter().map(|v| v * v).sum::<f64>().sqrt() / ((n - start) as f64).sqrt();
            rms / (std::f64::consts::FRAC_1_SQRT_2)
        };
        let g600 = gain_at(600.0);
        assert!(
            (g600 - 1.0).abs() < 0.05,
            "600 Hz passband gain should be ~1; got {g600}"
        );
        let g80 = gain_at(80.0);
        assert!(
            g80 < 0.03,
            "80 Hz should be attenuated by >= 30 dB; got {g80}"
        );
        let g3000 = gain_at(3000.0);
        assert!(
            g3000 < 0.03,
            "3 kHz should be attenuated by >= 30 dB; got {g3000}"
        );
    }

    fn e2_gate_params_adaptive() -> EngineParams {
        EngineParams {
            act_gate_fixed: false,
            ..EngineParams::default()
        }
    }
}
