/// Group g can only be updated by blocks k <= g, so once block k is processed,
/// every g < k is final and can be flushed.
#[derive(Default)]
pub(super) struct St8Accum {
    pub(super) pending: std::collections::BTreeMap<usize, Vec<f32>>, // g -> row (later blocks overwrite)
    next_flush: usize,
    pub(super) rows: Vec<Vec<f32>>,
    pub(super) cs: Vec<Vec<f64>>, // Row prefix sums; cs[0] = zeros
    pub(super) head_base: usize,
}

impl St8Accum {
    pub(super) fn new() -> Self {
        St8Accum {
            pending: Default::default(),
            next_flush: 0,
            rows: Vec::new(),
            cs: vec![vec![0.0; 256]],
            head_base: 0,
        }
    }

    /// Absolute row count (including the trimmed head) -- every live consumer cursor
    /// (st8_seen, pending g1) works in absolute row numbers.
    pub(super) fn abs_len(&self) -> usize {
        self.head_base + self.rows.len()
    }

    /// Trim the head by dropping rows: rows and cs shift forward and cs is rebased by
    /// subtracting the new base (absolute row numbers are unchanged, and pooled_cos
    /// reads absolute row − head_base). Callers guarantee only consumed ranges are trimmed.
    pub(super) fn trim_head(&mut self, drop: usize) {
        let drop = drop.min(self.rows.len());
        if drop == 0 {
            return;
        }
        let base = self.cs[drop].clone();
        self.cs = self.cs[drop..]
            .iter()
            .map(|v| v.iter().zip(&base).map(|(a, b)| a - b).collect())
            .collect();
        self.rows.drain(..drop);
        self.head_base += drop;
    }

    /// One block of output: k = chunk_start/8 (chunk_start is a multiple of 8),
    /// rows holds every output row of the block, end = the last valid mel frame in
    /// the block. Output row j belongs to audio group k+j; later chunks overwrite.
    pub(super) fn feed_chunk(&mut self, k: usize, rows: Vec<Vec<f32>>, end: usize) {
        for (j, row) in rows.into_iter().enumerate() {
            let g = k + j;
            if 8 * (g + 1) > end {
                continue;
            }
            self.pending.insert(g, row); // A later block has a larger k, so it overwrites.
        }
        while self.next_flush < k {
            let g = self.next_flush;
            if let Some(row) = self.pending.remove(&g) {
                let mut last = self.cs.last().unwrap().clone();
                for (n, x) in last.iter_mut().zip(row.iter()) {
                    *n += *x as f64;
                }
                self.cs.push(last);
                self.rows.push(row);
            }
            self.next_flush += 1;
        }
    }

    pub(super) fn finish(&mut self) {
        while let Some(row) = self.pending.remove(&self.next_flush) {
            let mut last = self.cs.last().unwrap().clone();
            for (n, x) in last.iter_mut().zip(row.iter()) {
                *n += *x as f64;
            }
            self.cs.push(last);
            self.rows.push(row);
            self.next_flush += 1;
        }
    }
}
