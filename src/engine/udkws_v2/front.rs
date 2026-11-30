//! Streaming front end: raw 16 kHz samples -> 10 ms activity flags and 25 ms mel frames -> encoder blocks.
//!
//! This is the only place that owns the sample buffer. Two grids are derived from it, both keyed by
//! absolute frame numbers so that head trimming never renumbers anything:
//!
//! * `act_frames` — 10 ms activity flags (100 Hz), consumed by the plateau gating in `live.rs`;
//! * `mel` — 25 ms / 10 ms hop amplitude frames, consumed by the encoder pump (one block per hop 8).

use super::align::St8Accum;
use super::kernels::act_gate_step;
use super::live::trim_act_head;
use super::{Encoder256, EngineParams, MEL_BINS, v2_amp_frame};
use ndarray::Array2;

/// Sample -> activity/mel -> encoder pipeline.
///
/// The nuclei state is passed in as a sink instead of being owned here: rows are the encoder's output,
/// the front end only decides when a block is complete.
pub(super) struct FrontEnd {
    // -- raw samples (shared by activity detection and the mel front end; origin = sample_base) --
    pub(super) sample_buf: Vec<f32>,
    pub(super) sample_base: usize,
    /// 10 ms frames whose activity flag has been computed
    pub(super) act_fed: usize,
    // -- energy activity (10 ms frame grid) --
    pub(super) act_frames: Vec<bool>,
    /// Absolute frame number of `act_frames[0]` (re-based after head trimming on the live path)
    pub(super) act_base: usize,
    pub(super) act_noise_floor: Option<f64>,
    // -- mel frame stream (encoder input) --
    /// Unconsumed mel frames (80-dim); origin = `mel_base`
    pub(super) mel: Vec<Vec<f32>>,
    /// Absolute frame number of `mel[0]`
    pub(super) mel_base: usize,
    /// Mel frames extracted so far (absolute count; the encoder pump position is `next_chunk`)
    pub(super) mel_fed: usize,
    /// Absolute frame where the next encoder block starts (step hop = 8)
    pub(super) next_chunk: usize,
}

impl FrontEnd {
    pub(super) fn new() -> Self {
        Self {
            sample_buf: Vec::new(),
            sample_base: 0,
            act_fed: 0,
            act_frames: Vec::new(),
            act_base: 0,
            act_noise_floor: None,
            mel: Vec::new(),
            mel_base: 0,
            mel_fed: 0,
            next_chunk: 0,
        }
    }

    /// Append samples and push every frame/block they complete.
    pub(super) fn push_samples(
        &mut self,
        samples: &[f32],
        p: &EngineParams,
        enc: &mut Encoder256,
        sink: Option<&mut St8Accum>,
    ) {
        self.sample_buf.extend_from_slice(samples);
        self.feed_activity_frames(p);
        self.feed_mel_frames();
        self.trim_sample_buf();
        self.pump(enc, sink, false);
    }

    fn feed_activity_frames(&mut self, p: &EngineParams) {
        let total = self.sample_base + self.sample_buf.len();
        while (self.act_fed + 1) * 160 <= total {
            let off = self.act_fed * 160 - self.sample_base;
            let seg = &self.sample_buf[off..off + 160];
            let rms = (seg.iter().map(|s| s * s).sum::<f32>() / 160.0).sqrt() + 1e-9;
            let db = 20.0 * (rms as f64).log10();
            let gate = act_gate_step(&mut self.act_noise_floor, db, p);
            self.act_frames.push(db > gate);
            self.act_fed += 1;
        }
    }

    fn feed_mel_frames(&mut self) {
        let total = self.sample_base + self.sample_buf.len();
        while self.mel_fed * 160 + 400 <= total {
            let off = self.mel_fed * 160 - self.sample_base;
            let frame = self.sample_buf[off..off + 400].to_vec();
            self.mel.push(v2_amp_frame(&frame));
            self.mel_fed += 1;
        }
    }

    fn trim_sample_buf(&mut self) {
        let keep = self.act_fed.min(self.mel_fed) * 160 - self.sample_base;
        if keep > 48000 {
            self.sample_buf.drain(..keep);
            self.sample_base += keep;
        }
    }

    /// Encoder pump: push one block once a full 29-frame chunk is available (step 8); at final, zero-pad the
    /// tail and hand the real length to the encoder (processed_lens), dropping anything shorter than 10 frames.
    pub(super) fn pump(
        &mut self,
        enc: &mut Encoder256,
        mut sink: Option<&mut St8Accum>,
        final_flush: bool,
    ) {
        let chunk_frames = enc.chunk_frames;
        loop {
            let avail = self.mel_fed; // absolute frame count fed in so far
            let start = self.next_chunk;
            let n = if start + chunk_frames <= avail {
                chunk_frames
            } else if final_flush && start < avail && avail >= 10 {
                (avail - start).min(chunk_frames)
            } else {
                break;
            };
            let chunk = self.fill_chunk(start, n, chunk_frames);
            run_chunk_store(enc, sink.as_deref_mut(), &chunk, n as i64, start);
            self.next_chunk += 8; // fixed hop = 8
            // mel trimming: the step (8) exceeds the in-block coverage (4), so consumed frames are never needed again
            let drop = self.next_chunk - self.mel_base;
            if drop > 4096 {
                self.mel.drain(..drop.min(self.mel.len()));
                self.mel_base += drop;
            }
        }
    }

    /// Copy `n` mel frames starting at absolute frame `start` into a zero-padded encoder block.
    fn fill_chunk(&self, start: usize, n: usize, chunk_frames: usize) -> Array2<f32> {
        let s = start - self.mel_base;
        let mut chunk = Array2::<f32>::zeros((chunk_frames, MEL_BINS));
        for (i, row) in self.mel[s..s + n].iter().enumerate() {
            for (b, &v) in row.iter().enumerate() {
                chunk[[i, b]] = v;
            }
        }
        chunk
    }

    /// Trim the activity grid to its retention window (absolute numbering is preserved in `act_base`).
    pub(super) fn retain_act_frames(&mut self, keep: usize) {
        trim_act_head(&mut self.act_frames, &mut self.act_base, keep);
    }
}

/// One block of inference plus row storage (rows whose idx exceeds the fed frame count are dropped)
fn run_chunk_store(
    enc: &mut Encoder256,
    sink: Option<&mut St8Accum>,
    chunk: &Array2<f32>,
    proc_len: i64,
    chunk_start: usize,
) {
    let rows = match enc.run_chunk(chunk, proc_len) {
        Ok(rows) => rows,
        Err(e) => {
            static RUN_CHUNK_FAILS: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            let n = RUN_CHUNK_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n % 100 == 0 {
                eprintln!(
                    "[engine] encoder inference failed (attempt {n}): {e:#} -- this block's rows are missing, affecting syllable-nucleus counting"
                );
            }
            return;
        }
    };
    if let Some(st8) = sink
        && chunk_start % 8 == 0
    {
        let end = chunk_start + (proc_len.max(0) as usize);
        st8.feed_chunk(chunk_start / 8, rows, end);
    }
}
