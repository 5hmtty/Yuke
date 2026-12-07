//! Engine-level tests: construction, mode dispatch, golden live traces and encoder resolution.

use super::live::{PendingNucleus, trim_act_head};
use super::*;

/// The repository's v2 encoder (tests only; release binaries never embed local paths).
fn repo_encoder() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/model/encoder-v2-chunk-8.int8.onnx")
}

#[test]
fn from_model_dir_empty_proto_builds_empty_engine_zero_trigger() {
    if !repo_encoder().exists() {
        println!("skipped (the repository has no encoder under assets/model)");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "viq_v2_empty_proto_{}_{}",
        std::process::id(),
        line!()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(repo_encoder(), dir.join("encoder-v2-chunk-8.int8.onnx")).unwrap();

    // 1) The proto file is entirely missing -> construction succeeds with 0 commands
    let mut eng = Engine::from_model_dir(dir.to_str().unwrap(), &[] as &[String]).unwrap();
    assert!(eng.cmds().is_empty());
    assert!(eng.nuc.is_none());
    synthetic_session_zero_trigger(&mut eng);
    drop(eng);

    // 2) proto = empty object {} -> likewise 0 commands; and a non-empty enabled-command set (commands enabled before registering)
    // must not bail either (the common first-run order: enable commands, then register pronunciations)
    std::fs::write(dir.join("embed_proto_v2.json"), "{}").unwrap();
    let names = vec!["one".to_string(), "two".to_string()];
    let mut eng = Engine::from_model_dir(dir.to_str().unwrap(), &names).unwrap();
    assert!(eng.cmds().is_empty());
    assert!(eng.nuc.is_none());
    synthetic_session_zero_trigger(&mut eng);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// Synthetic "session": 0.5 s silence + 3× (0.5 s 440 Hz sine) + 0.5 s silence, streamed in 10 ms steps;
/// with an empty command set, poll/finish/take_ready all yield zero triggers.
fn synthetic_session_zero_trigger(eng: &mut Engine) {
    eng.set_streaming(true);
    let mut samples: Vec<f32> = Vec::new();
    for _ in 0..3 {
        samples.extend(std::iter::repeat(0.0f32).take(8000));
        for i in 0..8000 {
            samples.push(0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin());
        }
    }
    samples.extend(std::iter::repeat(0.0f32).take(8000));
    let mut pos = 0usize;
    while pos < samples.len() {
        let end = (pos + 160).min(samples.len());
        eng.push_samples(&samples[pos..end]);
        pos = end;
        assert!(
            eng.poll().is_empty(),
            "an empty command set must not trigger"
        );
    }
    eng.finish();
    assert!(
        eng.take_ready().is_empty(),
        "finishing with an empty command set must not emit triggers"
    );
}

#[test]
fn p2_memory_caps_diag_and_act_frames() {
    // 1) diag cap
    let mut diag = Vec::new();
    for i in 0..25000usize {
        push_diag_capped(&mut diag, (i, i, 0, i as f64));
    }
    assert!(
        diag.len() <= 22000,
        "diag must stay bounded, got {}",
        diag.len()
    );
    assert_eq!(
        diag.first().unwrap().0,
        25000 - diag.len(),
        "the head must be dropped (the first entry equals the dropped count)"
    );
    assert_eq!(
        diag.last().unwrap().0,
        24999,
        "the most recent entries in the tail are kept"
    );

    // 2) act_frames head trimming and rebasing (pure functions)
    let mut act = vec![false; 5000];
    let mut base = 0usize;
    trim_act_head(&mut act, &mut base, 3000);
    assert_eq!(
        act.len(),
        3000,
        "act_frames must be trimmed to the 30 s retention window"
    );
    assert_eq!(
        base, 2000,
        "the trimmed head count must be reflected in act_base"
    );
    assert_eq!(base + act.len(), 5000, "base+len identity");
    trim_act_head(&mut act, &mut base, 3000);
    assert_eq!(
        (act.len(), base),
        (3000, 2000),
        "no trimming below the limit (idempotent)"
    );
}

#[test]
fn housekeeping_trims_rows_only_up_to_the_oldest_pending_identity() {
    let mut eng = live_golden_engine(1, 0);
    let row_count = 5000usize;
    {
        let nuc = eng.nuc.as_mut().expect("nuclei state");
        let live = match &mut nuc.mode {
            NucleiMode::Live(live) => live,
            NucleiMode::Offline(_) => unreachable!("seeded live mode"),
        };
        let mut prefix = vec![0.0f64; 256];
        for _ in 0..row_count {
            prefix[0] += 1.0;
            nuc.st8.cs.push(prefix.clone());
            nuc.st8.rows.push(live_golden_row(0.0));
        }
        live.st8_seen = row_count;
        live.pending_ident.push(PendingNucleus {
            peak_frame: 4995 * 8,
            burst_seq: 1,
        });
    }

    eng.housekeeping_nuclei_live();
    let nuc = eng.nuc.as_ref().expect("nuclei state");
    assert_eq!(nuc.st8.head_base, 4993, "keep the pending identity window");
    assert_eq!(nuc.st8.abs_len(), row_count, "absolute row numbers stay stable");
    assert_eq!(nuc.st8.rows.len(), row_count - 4993);
}

/// Explicit setting override: takes effect, clamps out-of-range values and leaves None fields alone (the "no restart needed after changing settings" contract).
#[test]
fn engine_overrides_apply_and_clamp() {
    let mut p = EngineParams::default();
    let base_refr = p.refr_s;
    let base_min = p.min_conf;
    let base_gate = p.act_db;
    EngineOverrides {
        refr_s: Some(0.15),
        min_conf: Some(0.8),
        act_db: Some(-58.0),
        auto_gate: Some(true),
        single_wait: Some(true),
        early_emit: Some(true),
        ..Default::default()
    }
    .apply_to(&mut p);
    assert_eq!(p.refr_s, 0.15);
    assert_eq!(p.min_conf, 0.8);
    assert_eq!(p.act_db, -58.0);
    assert!(p.single_wait);
    assert!(p.early_emit);
    // Out-of-range clamping (the same rule as the settings-page input validation)
    EngineOverrides {
        refr_s: Some(9.0),
        min_conf: Some(5.0),
        act_db: Some(-200.0),
        auto_gate: None,
        ..Default::default()
    }
    .apply_to(&mut p);
    assert_eq!(p.refr_s, 2.0, "refractory cap is 2 s");
    assert_eq!(p.min_conf, 0.9, "min_conf cap is 0.9");
    assert_eq!(p.act_db, -75.0, "act gate floor is -75 dB");
    // None fields do not overwrite existing values
    let mut q = EngineParams::default();
    EngineOverrides::default().apply_to(&mut q);
    assert_eq!(q.refr_s, base_refr);
    assert_eq!(q.min_conf, base_min);
    assert_eq!(q.act_db, base_gate);
}

/// Runtime auto-gate toggle: on starts from the conservative floor (and may jump on the next tick);
/// off returns to the manual value instead of keeping whatever the auto gate last chose.
#[test]
fn auto_gate_toggle_resets_gate() {
    let mut eng = live_golden_engine(1, 3);
    eng.p.act_db = -50.0;
    eng.nuc.as_mut().unwrap().p.act_db = -50.0;
    eng.auto_adjusted = true;
    eng.apply_live_tuning(&EngineOverrides {
        auto_gate: Some(true),
        ..Default::default()
    });
    assert!(eng.auto_gate_on);
    assert_eq!(eng.p.act_db, crate::auto_gate::START_GATE);
    assert_eq!(
        eng.nuc.as_ref().unwrap().p.act_db,
        crate::auto_gate::START_GATE
    );
    assert!(!eng.auto_adjusted, "the next tick may take the aggressive path");

    eng.apply_live_tuning(&EngineOverrides {
        auto_gate: Some(false),
        act_db: Some(-50.0),
        ..Default::default()
    });
    assert!(!eng.auto_gate_on);
    assert_eq!(eng.p.act_db, -50.0);
    assert_eq!(eng.nuc.as_ref().unwrap().p.act_db, -50.0);
}

// -- Unit tests for the nucleus-counting pure functions (synthetic envelopes with known counts) --

// -- Live causal counting (LiveCounter fed frame by frame vs full count_nuclei) --

// -- M0b gold standard: lock the live causal path (`advance_nuclei_live`) on synthetic state --
//
// Once the state is seeded, no encoder, template file or audio is involved, so these tests pin the exact
// accepted output of the current live implementation by writing `Engine::{cmds, nuc, act_frames}` directly:
//   80 ms rows        -> st8.feed_chunk (cosine against the single command centroid at e0)
//   10 ms activity    -> act_frames (active frames 32..=184, so a burst starts at a10 = 32)
//   10 ms dB envelope -> LiveNuclei::env (the counter is fed from env, smoothed over +-2 frames)
// Row layout (cosine, min_conf = 0.6): 0-5 silence (0.00), 6-9 ramp (0.40/0.45/0.50/0.55),
// 10-22 plateau (0.85), 23-27 silence. The plateau therefore opens a run at row 10 (burst at row 11)
// and closes after the 4th hole row (26). Nuclei are counted from the envelope, then identified on rows
// [g0, g1) derived from the peak frame.
//
// These assertions are the safety net for the M1-M8 extraction of `advance_nuclei_live`: they must stay green.

/// One synthetic 80 ms row with cosine `cos` against the e0 centroid.
fn live_golden_row(cos: f32) -> Vec<f32> {
    let mut r = vec![0.0f32; 256];
    r[0] = cos;
    r[1] = (1.0 - cos * cos).max(0.0).sqrt();
    r
}

/// Build the envelope from (frames, dB) segments (the caller guarantees 260 frames in total).
fn live_golden_env(segments: &[(usize, f64)]) -> Vec<f64> {
    let mut v = Vec::new();
    for &(n, db) in segments {
        v.extend(std::iter::repeat(db).take(n));
    }
    v
}

fn live_golden_single_env() -> Vec<f64> {
    live_golden_env(&[
        (35, -62.0),
        (110, -35.0),
        (16, -29.0),
        (20, -35.0),
        (79, -62.0),
    ])
}

fn live_ref(eng: &Engine) -> &LiveNuclei {
    match &eng.nuc.as_ref().expect("nuclei state").mode {
        NucleiMode::Live(l) => l,
        NucleiMode::Offline(_) => panic!("expected live mode"),
    }
}

/// Engine with a hand-written live nuclei state: one command ("tap", centroid = e0), `exp_nuclei`
/// expected nuclei, no sequence template. All env-adjustable params are pinned so `VIQ_*` variables
/// cannot change the golden output.
fn live_golden_engine(exp_nuclei: usize, hold_frames: usize) -> Engine {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "viq_v2_live_golden_{}_{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(repo_encoder(), dir.join("encoder-v2-chunk-8.int8.onnx")).unwrap();
    // No embed_proto_v2.json -> a 0-command engine (nuc = None); the seeded state below replaces it.
    let mut eng = Engine::from_model_dir(dir.to_str().unwrap(), &[] as &[String]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        eng.nuc.is_none(),
        "the empty model dir must not build nuclei state"
    );
    let mut centroid = vec![0.0f32; 256];
    centroid[0] = 1.0;
    eng.cmds = vec!["tap".to_string()];
    eng.nuc = Some(NucleiState {
        p: NucleiParams {
            // Pinned: NucleiParams::default() reads VIQ_* for these three.
            refr_pf: 57,
            ident_back_sec: 0.12,
            ident_fwd_sec: 0.12,
            min_conf: 0.6,
            act_db: -40.0,
            hold_frames,
            ..NucleiParams::default()
        },
        templates: NucleiTemplates {
            per_cmd: vec![CommandTemplate {
                centroid,
                med_rows: 10.0,
                exp_nuclei,
                seq: None,
                rows: vec![],
                phrase_len: 0,
                force_single: false,
            }],
            char_dur_prior: 0.32,
        },
        st8: St8Accum::new(),
        single_durs: Vec::new(),
        refr_until_pf: 0,
        mode: NucleiMode::Live(LiveNuclei::new(1)),
    });
    eng
}

/// Seed 28 rows (rows 0-15 flushed, 16-27 pending), 260 activity frames and the envelope.
fn live_golden_seed(eng: &mut Engine, env: &[f64]) {
    const FRAMES: usize = 260;
    assert_eq!(env.len(), FRAMES, "the fixture expects 260 envelope frames");
    let rows: Vec<Vec<f32>> = (0..28usize)
        .map(|g| {
            let c = match g {
                0..=5 | 23..=27 => 0.0,
                6 => 0.40,
                7 => 0.45,
                8 => 0.50,
                9 => 0.55,
                _ => 0.85,
            };
            live_golden_row(c)
        })
        .collect();
    eng.front.act_frames = (0..FRAMES).map(|f| (32..=184).contains(&f)).collect();
    eng.front.act_base = 0;
    let nuc = eng.nuc.as_mut().expect("nuclei state");
    nuc.st8.feed_chunk(0, rows[..16].to_vec(), FRAMES);
    // Feeding block 16 flushes rows 0-15 (block k only makes groups < k final).
    nuc.st8.feed_chunk(16, rows[16..].to_vec(), FRAMES);
    let live = match &mut nuc.mode {
        NucleiMode::Live(l) => l,
        NucleiMode::Offline(_) => unreachable!("seeded live mode"),
    };
    live.env.extend_from_slice(env);
    live.last_act_frame = 184;
}

/// Flush rows 16-27 (block 28 makes them final) as the next incoming chunk would.
fn live_golden_flush_rows(eng: &mut Engine) {
    eng.nuc
        .as_mut()
        .expect("nuclei state")
        .st8
        .feed_chunk(28, Vec::new(), 260);
}

/// Entry-point dispatch: `poll` is a no-op outside live mode, and a zero-command engine still trims
/// act_frames (it receives audio but never decides).
#[test]
fn poll_dispatch_follows_run_mode() {
    let mut eng = live_golden_engine(1, 25);
    assert!(
        eng.is_streaming(),
        "a freshly built engine runs the live path"
    );
    eng.set_streaming(false);
    assert!(!eng.is_streaming(), "replay mode must report not streaming");
    assert!(
        eng.poll().is_empty(),
        "replay mode must not advance the live path"
    );
    eng.set_streaming(true);
    assert!(
        eng.is_streaming(),
        "switching back must restore the live path"
    );

    eng.nuc = None; // 0-command engine
    eng.front.act_frames = vec![true; 5000];
    assert!(
        eng.poll().is_empty(),
        "an engine without commands never emits triggers"
    );
    assert_eq!(
        eng.front.act_frames.len(),
        3000,
        "act_frames must still be trimmed without commands"
    );
}

/// Single nucleus: plateau rows + envelope peak -> one counter emission (held, then released) ->
/// identity argmax -> immediate emission (exp_nuclei = 1) -> refractory watermark.
#[test]
fn live_golden_single_nucleus_exact_accepted() {
    if !repo_encoder().exists() {
        println!("skipped (the repository has no encoder under assets/model)");
        return;
    }
    let mut eng = live_golden_engine(1, 25);
    // Smoothed counter values: rise at ~0.35 s, peak plateau -29 dB at 1.45-1.60 s,
    // fall at 1.61 s. With hold_frames = 25 the early confirmation (2.4 dB deep) is held
    // for 25 frames and released at frame 185 -> peak frame 147 is emitted.
    let env = live_golden_single_env();
    live_golden_seed(&mut eng, &env);

    // First advance: rows 0-15 only. The burst opens (a10 = 32) and the counter emits the nucleus,
    // but its identity window tail (rows 16-19) is not flushed yet -> queued in pending_ident.
    eng.advance_nuclei_live(false);
    assert!(
        eng.accepted.is_empty(),
        "the identity window tail is not flushed yet"
    );
    // The queue keeps the peak frame and the burst id; the peak height is dropped at this seam.
    assert_eq!(
        live_ref(&eng).pending_ident,
        vec![PendingNucleus {
            peak_frame: 147,
            burst_seq: 1
        }]
    );
    assert!(live_ref(&eng).burst.is_some(), "the burst is still open");

    // Second advance: rows 16-27 flush -> the run closes (row 26), the burst closes (quiet), the
    // identity window [16, 20) is judged and exp_nuclei = 1 emits immediately.
    live_golden_flush_rows(&mut eng);
    eng.advance_nuclei_live(false);
    assert!(live_ref(&eng).pending_ident.is_empty());
    assert!(live_ref(&eng).burst.is_none(), "the burst must be closed");
    assert_eq!(eng.accepted.len(), 1, "accepted={:?}", eng.accepted);
    let a = &eng.accepted[0];
    assert_eq!((a.peak_frame, a.cmd), (147, 0), "peak frame and command index");
    assert!((a.score - 0.85).abs() < 1e-4, "identity score={}", a.score);
    assert!((a.start_sec - 1.43f32).abs() < 1e-5, "start={}", a.start_sec);
    assert!((a.end_sec - 1.51f32).abs() < 1e-5, "end={}", a.end_sec);
    assert_eq!(eng.rejected, 0);
    {
        let nuc = eng.nuc.as_ref().expect("nuclei state");
        assert_eq!(nuc.refr_until_pf, 147 + 57, "refractory watermark");
        assert_eq!(nuc.single_durs.len(), 1, "single-nucleus duration evidence");
        assert!((nuc.single_durs[0] - 1.52).abs() < 1e-9);
    }

    // Final flush appends nothing (no rows left, burst already closed).
    eng.advance_nuclei_live(true);
    assert_eq!(eng.accepted.len(), 1);

    // accepted -> Trigger mapping (command name, peak frame, score)
    let ready = eng.take_ready();
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].cmd, "tap");
    assert_eq!(ready[0].t, 147);
    assert!((ready[0].score - 0.85).abs() < 1e-4);
}

#[test]
fn live_under_cap_burst_close_flushes_last_group() {
    let mut eng = live_golden_engine(3, 0);
    live_golden_seed(&mut eng, &live_golden_single_env());
    eng.advance_nuclei_live(false);
    assert!(eng.accepted.is_empty(), "one nucleus is still below the cap");
    assert!(live_ref(&eng).burst.is_some());

    live_golden_flush_rows(&mut eng);
    eng.advance_nuclei_live(false);
    assert!(live_ref(&eng).burst.is_none(), "quiet close must finish the burst");
    assert!(live_ref(&eng).pending_ident.is_empty());
    assert_eq!(eng.accepted.len(), 1, "accepted={:?}", eng.accepted);
    assert_eq!(eng.accepted[0].peak_frame, 147);
}

#[test]
fn live_identity_rejection_releases_the_queue_without_stalling_stage() {
    let mut eng = live_golden_engine(1, 0);
    live_golden_seed(&mut eng, &live_golden_single_env());
    eng.advance_nuclei_live(false);
    assert_eq!(live_ref(&eng).pending_ident.len(), 1);

    eng.nuc.as_mut().expect("nuclei state").p.min_conf = 0.99;
    live_golden_flush_rows(&mut eng);
    eng.advance_nuclei_live(false);
    assert!(live_ref(&eng).pending_ident.is_empty());
    assert!(eng.accepted.is_empty());
    assert_eq!(eng.rejected, 1);
}

/// A command without a sequence template is an L=1 reference: the first nucleus fires, and the
/// second nucleus inside the refractory watermark is swallowed (the old exp>1 grouping is gone).
#[test]
fn live_golden_two_nuclei_without_sequence_fire_once() {
    if !repo_encoder().exists() {
        println!("skipped (the repository has no encoder under assets/model)");
        return;
    }
    let mut eng = live_golden_engine(2, 0);
    // Peak plateaus at 0.92-1.10 s (-30 dB) and 1.42-1.59 s (-28 dB), valley -58 dB in between.
    let env = live_golden_env(&[
        (35, -62.0),
        (57, -35.0),
        (19, -30.0),
        (18, -58.0),
        (13, -35.0),
        (18, -28.0),
        (21, -35.0),
        (79, -62.0),
    ]);
    live_golden_seed(&mut eng, &env);

    // First advance: the first identity window is available and the L=1 command fires.
    eng.advance_nuclei_live(false);
    assert_eq!(eng.accepted.len(), 1, "accepted={:?}", eng.accepted);
    let a = &eng.accepted[0];
    assert_eq!((a.peak_frame, a.cmd), (94, 0));
    assert!((a.score - 0.85).abs() < 1e-4, "identity score={}", a.score);
    assert!((a.start_sec - 0.90f32).abs() < 1e-5, "start={}", a.start_sec);
    assert!((a.end_sec - 0.98f32).abs() < 1e-5, "end={}", a.end_sec);
    assert_eq!(
        live_ref(&eng).pending_ident,
        vec![PendingNucleus {
            peak_frame: 144,
            burst_seq: 1
        }]
    );

    // Second advance: the second nucleus is inside the refractory watermark and is swallowed.
    live_golden_flush_rows(&mut eng);
    eng.advance_nuclei_live(false);
    assert_eq!(eng.accepted.len(), 1, "accepted={:?}", eng.accepted);
    assert_eq!(eng.rejected, 0);
    {
        let nuc = eng.nuc.as_ref().expect("nuclei state");
        assert_eq!(nuc.refr_until_pf, 144 + 57);
        assert!(
            nuc.single_durs.is_empty(),
            "two nuclei are not a single-character duration sample"
        );
    }

    eng.advance_nuclei_live(true);
    assert_eq!(eng.accepted.len(), 1);
}


fn temp_dir(tag: &str) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!(
        "kws_v2_enc_{}_{tag}_{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn touch(p: &std::path::Path) {
    std::fs::write(p, b"stub").unwrap();
}

#[test]
fn model_dir_hit_prefers_int8() {
    let d = temp_dir("hit");
    touch(&d.join("encoder-v2-latest.onnx")); // fp32 (distractor)
    touch(&d.join("encoder-v2-latest.int8.onnx")); // int8 (expected)
    touch(&d.join("encoder-other-chunk-8-left-64.int8.onnx")); // non-v2 distractor
    let p = resolve_encoder_onnx(d.to_str().unwrap());
    assert_eq!(
        p.unwrap().file_name().unwrap().to_str().unwrap(),
        "encoder-v2-latest.int8.onnx"
    );
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn noise_encoder_selected_by_env() {
    let d = temp_dir("noise");
    touch(&d.join("encoder-v2-chunk-8.int8.onnx"));
    touch(&d.join("encoder-v2-noise.int8.onnx"));
    unsafe { std::env::set_var("VIQ_ENCODER_NOISE", "1") };
    let p = resolve_encoder_onnx(d.to_str().unwrap()).unwrap();
    assert!(
        p.file_name().unwrap().to_string_lossy().contains("noise"),
        "the noise-robust model should be selected"
    );
    unsafe { std::env::remove_var("VIQ_ENCODER_NOISE") };
    let p = resolve_encoder_onnx(d.to_str().unwrap()).unwrap();
    assert!(
        !p.file_name().unwrap().to_string_lossy().contains("noise"),
        "it should fall back to the standard model"
    );
    std::fs::remove_dir_all(&d).unwrap();
}

/// Noise-robust model file self-check: it loads and the output dimension and block parameters are sane (catches a misplaced file).
#[test]
fn noise_encoder_loads() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/model/encoder-v2-noise.int8.onnx");
    if !p.exists() {
        eprintln!("noise-robust model missing, skipping");
        return;
    }
    let enc = Encoder256::load(&p).unwrap();
    assert_eq!(enc.chunk_frames, 29);
    assert_eq!(enc.out_dim, 256);
}

#[test]
fn load_candidate_cmd_ids_merges_both_sources() {
    let d = std::env::temp_dir().join(format!("kws_v2_cls_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    // Both missing -> empty
    assert!(super::proto_io::load_candidate_cmd_ids(d.to_str().unwrap()).is_empty());
    // commands.json's top-level shape is mainly {"commands":{...}}
    std::fs::write(
        d.join("commands.json"),
        r#"{"commands": {"new_cmd_1": {}, "s": {}}, "decoder": {}}"#,
    )
    .unwrap();
    std::fs::write(
        d.join("embed_proto_v2.json"),
        r#"{"s": {"0": []}, "jump": {"0": []}}"#,
    )
    .unwrap();
    let got = super::proto_io::load_candidate_cmd_ids(d.to_str().unwrap());
    assert_eq!(
        got,
        vec!["jump", "new_cmd_1", "s"],
        "union, deduped and sorted; non-commands keys not collected: {got:?}"
    );
    std::fs::remove_dir_all(d).ok();
}

/// Front-end frame accounting: one 10 ms activity frame per 160 samples, one 25 ms mel frame per
/// 160 samples, the 48 k-sample tail trim and the final tail flush. These are the numbers the
/// streaming path depends on (`act_frames[n]` = activity of absolute frame n, `mel_fed` = encoder
/// pump position), so they are pinned here before the front end is moved into its own type.
#[test]
fn front_end_frame_accounting_and_trim() {
    let mut eng = live_golden_engine(1, 25);
    eng.nuc = None; // pure front end: no nuclei state, nothing consumes the rows
    let block = vec![0.01f32; 160];
    for _ in 0..400 {
        eng.push_samples(&block); // 4 s = 64000 samples
    }
    assert_eq!(
        eng.front.act_frames.len(),
        400,
        "one 10 ms activity frame per 160 samples"
    );
    assert_eq!(
        eng.front.act_base, 0,
        "no head trimming below the 30 s window"
    );
    assert_eq!(
        eng.front.mel_fed, 398,
        "a 400-sample mel frame starts every 160 samples"
    );
    assert!(
        eng.front.sample_base > 0,
        "the head must be trimmed once the consumed prefix exceeds 48 k samples"
    );
    assert!(
        eng.front.sample_buf.len() <= 48_000 + 160,
        "the raw sample buffer stays bounded (got {})",
        eng.front.sample_buf.len()
    );
    assert_eq!(
        eng.front.sample_base + eng.front.sample_buf.len(),
        64000,
        "base+len identity after trimming"
    );
    assert_eq!(eng.front.next_chunk % 8, 0, "the pump advances on hop 8");
    assert!(
        eng.front.next_chunk + eng.enc.chunk_frames > eng.front.mel_fed,
        "no full 29-frame chunk is pending (next_chunk={} mel_fed={})",
        eng.front.next_chunk,
        eng.front.mel_fed
    );

    // Final flush: a short session (0.25 s) has no full chunk while streaming, but finish() zero-pads
    // the tail and pushes it, so the pump runs past mel_fed. Same engine, fresh front end
    // (one fewer ONNX session to tear down when the test process exits).
    let mut tail = eng;
    tail.front = FrontEnd::new();
    for _ in 0..25 {
        tail.push_samples(&block); // 4000 samples -> 23 mel frames
    }
    assert_eq!(tail.front.mel_fed, 23);
    assert_eq!(
        tail.front.next_chunk, 0,
        "23 < 29 frames: nothing is pushed yet"
    );
    tail.finish();
    assert!(
        tail.front.next_chunk > tail.front.mel_fed,
        "finish() must flush the tail (next_chunk={} mel_fed={})",
        tail.front.next_chunk,
        tail.front.mel_fed
    );
}

/// Construction from a real (synthetic) recording, end to end: marker -> command set -> cache miss ->
/// template build -> `NucleiState`. Pins the invariants the UI relies on:
/// * `exp_nuclei[i] >= 1`;
/// * a sequence template exists exactly when the command is multi-nucleus (a half-stale state cannot be built);
/// * the second construction (cache path) reproduces the first (build path) bit for bit.
#[test]
fn construction_builds_nuclei_state_and_the_cache_reproduces_it() {
    if !repo_encoder().exists() {
        println!("skipped (the repository has no encoder under assets/model)");
        return;
    }
    let dir = std::env::temp_dir().join(format!("viq_v2_construct_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("command_recordings")).unwrap();
    std::fs::copy(repo_encoder(), dir.join("encoder-v2-chunk-8.int8.onnx")).unwrap();
    std::fs::write(dir.join("embed_proto_v2.json"), r#"{"tap": {}}"#).unwrap();
    // Two-character phrase: the upper bound on expected nuclei comes from here (no commands.json -> 1).
    std::fs::write(
        dir.join("commands.json"),
        r#"{"commands":{"tap":{"phrase":"打开"}}}"#,
    )
    .unwrap();
    write_test_wav(
        &dir.join("command_recordings")
            .join("tap_act_20261116_120000.wav"),
    );

    let md = dir.to_str().unwrap();
    let built = Engine::from_model_dir(md, &[] as &[String]).unwrap();
    assert_eq!(built.cmds(), ["tap"], "the marker key is the command set");
    let nuc = built.nuc.as_ref().expect("one command => nuclei state");
    assert_eq!(nuc.templates.per_cmd.len(), 1);
    let t = &nuc.templates.per_cmd[0];
    assert_eq!(
        t.centroid.len(),
        built.enc.out_dim,
        "each centroid is one encoder embedding"
    );
    let e = t.exp_nuclei;
    assert_eq!(
        e, 2,
        "the two-burst fixture must be counted by the same causal counter the live path uses"
    );
    assert_eq!(
        t.seq.is_some(),
        e >= 2,
        "a sequence template exists exactly when the command is multi-nucleus (exp_nuclei={e})"
    );
    assert!(
        dir.join("nuclei_templates_v2.json.enc").exists(),
        "a cache miss must write the cache back"
    );

    // Cache path: same construction again, templates must be reproduced bit for bit.
    let cached = Engine::from_model_dir(md, &[] as &[String]).unwrap();
    let cn = cached.nuc.as_ref().expect("nuclei state");
    let ct = &cn.templates.per_cmd[0];
    assert_eq!(ct.exp_nuclei, t.exp_nuclei);
    assert_eq!(
        ct.seq.is_some(),
        t.seq.is_some(),
        "the cache must reproduce the sequence decision"
    );
    assert_eq!(
        cn.templates.char_dur_prior.to_bits(),
        nuc.templates.char_dur_prior.to_bits(),
        "the cached prior must match the on-the-fly value bit for bit"
    );
    assert_eq!(
        ct.centroid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        t.centroid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "the cached centroid must match the on-the-fly value bit for bit"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Mono 16 kHz PCM16 two-burst "word" (0.1 s silence, 0.18 s tone, 0.06 s pause, 0.18 s tone,
/// 0.08 s silence). The template builder needs an energy contrast: a flat tone has no active rows.
fn write_test_wav(path: &std::path::Path) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).expect("create test wav");
    let mut i = 0usize;
    for (secs, amp) in [
        (0.10f32, 0.0f32),
        (0.18, 0.3),
        (0.06, 0.0),
        (0.18, 0.3),
        (0.08, 0.0),
    ] {
        let n = (16000.0 * secs) as usize;
        for _ in 0..n {
            let v = amp * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin();
            w.write_sample((v * 32767.0) as i16).expect("write sample");
            i += 1;
        }
    }
    w.finalize().expect("finalize test wav");
}
