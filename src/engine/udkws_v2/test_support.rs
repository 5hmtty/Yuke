    /// Synthetic dB envelope: bumps = (centre seconds, peak dB, half-width seconds); a parabolic envelope in the dB domain over a −60 dB floor
pub(super) fn synthetic_env(bumps: &[(f64, f64, f64)], dur_sec: f64) -> Vec<f64> {
        let n = (dur_sec / 0.01) as usize;
        let mut env = vec![-60.0f64; n];
        for &(c, amp, w) in bumps {
            for (i, e) in env.iter_mut().enumerate() {
                let t = i as f64 * 0.01;
                let v = amp - 60.0 * (t - c) * (t - c) / (w * w);
                if v > *e {
                    *e = v;
                }
            }
        }
        env
    }
