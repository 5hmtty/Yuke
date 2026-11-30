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

#[cfg(test)]
mod tests {
    use super::super::identity::pooled_cos;
    use super::*;
    /// St8Accum: later blocks overwrite the same group (higher k wins), groups with 8(g+1) > end are dropped, and flushing goes in ascending g
    #[test]
    fn st8_accum_dedup_keeps_latest_chunk() {
        let mut st = St8Accum::new();
        // Block k=0 (start=0), end=29: g0,g1,g2 accepted (8*3=24 <= 29), g3 rejected (8*4=32 > 29)
        st.feed_chunk(
            0,
            vec![
                vec![0.0; 256],
                vec![1.0; 256],
                vec![2.0; 256],
                vec![9.0; 256],
            ],
            29,
        );
        assert_eq!(st.rows.len(), 0);
        // Block k=1 (start=8), end=37: g1,g2,g3 accepted (8*4=32 <= 37, g4 rejected) -> g1/g2 are overwritten;
        // after block k=1, every g < 1 is final -> g0 flushes
        st.feed_chunk(
            1,
            vec![vec![11.0; 256], vec![12.0; 256], vec![13.0; 256]],
            37,
        );
        assert_eq!(st.rows.len(), 1);
        assert_eq!(st.rows[0][0], 0.0, "g0 only has rows from block 0");
        // Block k=2: g2 is overwritten by the later block; g1 flushes
        st.feed_chunk(2, vec![vec![22.0; 256]], 45);
        assert_eq!(st.rows.len(), 2);
        assert_eq!(
            st.rows[1][0], 11.0,
            "g1 should be overwritten by the later block k=1"
        );
        st.finish();
        assert_eq!(st.rows.len(), 4, "g0..g3 all produced");
        assert_eq!(
            st.rows[2][0], 22.0,
            "g2 should hold rows from the last covering block k=2"
        );
        assert_eq!(st.rows[3][0], 13.0);
        // Prefix-sum consistency
        let sum: f64 = st.rows.iter().map(|r| r[0] as f64).sum();
        assert!((st.cs[4][0] - sum).abs() < 1e-9);
    }

    #[test]
    fn st8_trim_head_keeps_prefix_semantics() {
        let mut st = St8Accum::new();
        // Row g = [g, g+1, g+2, g+3] (the direction varies with g, since pooled_cos is sensitive to rebasing)
        let rows: Vec<Vec<f32>> = (0..10u32)
            .map(|i| (i..i + 4).map(|v| v as f32).collect())
            .collect();
        for (g, r) in rows.iter().enumerate() {
            st.pending.insert(g, r.clone());
        }
        st.finish();
        assert_eq!(st.abs_len(), 10);
        assert_eq!(st.head_base, 0);
        let cent = [1.0f32; 4];
        // Untrimmed: absolute window [5, 9)
        let c0 = pooled_cos(&st.cs, 5, 9, &cent);
        st.trim_head(4);
        assert_eq!(st.head_base, 4);
        assert_eq!(st.abs_len(), 10, "the absolute row count is unchanged");
        assert_eq!(st.rows.len(), 6);
        assert_eq!(st.cs.len(), 7, "cs = rows+1");
        // After trimming, the same absolute window (relative [1, 5)) matches bit for bit
        let c1 = pooled_cos(&st.cs, 1, 5, &cent);
        assert!(
            (c0 - c1).abs() < 1e-12,
            "the same window must give the same cosine after rebasing: {c0} vs {c1}"
        );
        // Trim down to 1 remaining row, and an over-trim is truncated by min
        st.trim_head(5);
        assert_eq!(st.abs_len(), 10);
        st.trim_head(3);
        assert_eq!(st.rows.len(), 0, "over-trim is clamped by min(rows.len())");
        assert_eq!(st.head_base, 10);
    }
}
