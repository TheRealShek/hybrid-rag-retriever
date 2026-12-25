use std::collections::HashMap;

use crate::ChunkLocation;

/// Default reciprocal rank fusion constant (from `docs/SPEC.md`).
pub const DEFAULT_RRF_K: f64 = 60.0;

/// A chunk in the fused ranking with one-based ranks from the contributing lists.
#[derive(Clone, Debug, PartialEq)]
pub struct FusedHit<Text = String> {
    pub location: ChunkLocation<Text>,
    pub score: f64,
    pub bm25_rank: Option<usize>,
    pub vector_rank: Option<usize>,
}

/// Weights must be finite and nonnegative, with at least one positive value.
#[derive(Debug, thiserror::Error)]
#[error("RRF weights must be finite and nonnegative, with at least one positive weight")]
pub struct InvalidRrfWeights;

/// Rank constant must be a positive finite number.
#[derive(Debug, thiserror::Error)]
#[error("RRF rank constant must be positive and finite")]
pub struct InvalidRrfRankConstant;

/// Weighted reciprocal rank fusion with a configurable rank constant (default 60).
#[derive(Clone, Copy, Debug)]
pub struct WeightedRrf {
    bm25: f32,
    vector: f32,
    rank_constant: f64,
}

impl Default for WeightedRrf {
    fn default() -> Self {
        Self {
            bm25: 1.0,
            vector: 1.0,
            rank_constant: DEFAULT_RRF_K,
        }
    }
}

impl WeightedRrf {
    /// Set the independent weights of BM25 and vector search.
    ///
    /// # Errors
    ///
    /// Returns an error for negative or nonfinite weights, or if both are zero.
    pub fn new(bm25: f32, vector: f32) -> Result<Self, InvalidRrfWeights> {
        if !bm25.is_finite()
            || !vector.is_finite()
            || bm25 < 0.0
            || vector < 0.0
            || (bm25 == 0.0 && vector == 0.0)
        {
            return Err(InvalidRrfWeights);
        }
        Ok(Self {
            bm25,
            vector,
            rank_constant: DEFAULT_RRF_K,
        })
    }

    /// Override the RRF rank constant `k` (default [`DEFAULT_RRF_K`]).
    ///
    /// # Errors
    ///
    /// Returns an error if `k` is not finite and strictly positive.
    pub fn with_rank_constant(mut self, k: f64) -> Result<Self, InvalidRrfRankConstant> {
        if !k.is_finite() || k <= 0.0 {
            return Err(InvalidRrfRankConstant);
        }
        self.rank_constant = k;
        Ok(self)
    }

    /// Return the configured RRF rank constant `k`.
    pub fn rank_constant(self) -> f64 {
        self.rank_constant
    }

    /// Return the weights in BM25, vector order.
    pub fn weights(self) -> (f32, f32) {
        (self.bm25, self.vector)
    }

    /// Merge ranked lists by full chunk identity, keeping the first rank in each
    /// list. A zero-weight list contributes no candidates or ranks.
    pub fn fuse<'a>(
        self,
        bm25: impl IntoIterator<Item = ChunkLocation<&'a str>>,
        vector: impl IntoIterator<Item = ChunkLocation<&'a str>>,
    ) -> Vec<FusedHit<&'a str>> {
        let mut ranks = HashMap::<_, (Option<usize>, Option<usize>)>::new();
        if self.bm25 > 0.0 {
            for (position, location) in bm25
                .into_iter()
                .enumerate()
            {
                ranks
                    .entry(location)
                    .or_default()
                    .0
                    .get_or_insert(position + 1);
            }
        }
        if self.vector > 0.0 {
            for (position, location) in vector
                .into_iter()
                .enumerate()
            {
                ranks
                    .entry(location)
                    .or_default()
                    .1
                    .get_or_insert(position + 1);
            }
        }

        let mut hits: Vec<_> = ranks
            .into_iter()
            .map(|(location, (bm25_rank, vector_rank))| {
                let contribution = |weight: f32, rank: Option<usize>| {
                    rank.map_or(0.0, |rank| {
                        f64::from(weight) / (self.rank_constant + rank as f64)
                    })
                };
                FusedHit {
                    location,
                    score: contribution(self.bm25, bm25_rank)
                        + contribution(self.vector, vector_rank),
                    bm25_rank,
                    vector_rank,
                }
            })
            .collect();
        hits.sort_unstable_by(|left, right| {
            let key = |location: &ChunkLocation<&'a str>| {
                (
                    location.source_id,
                    location.relative_path,
                    location.start_byte,
                    location.end_byte,
                    location.tenant_id,
                    location.revision,
                )
            };
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| key(&left.location).cmp(&key(&right.location)))
        });
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(path: &str) -> ChunkLocation<&str> {
        ChunkLocation {
            tenant_id: "project",
            source_id: "docs",
            relative_path: path,
            revision: [0; 32],
            start_byte: 0,
            end_byte: 10,
        }
    }

    #[test]
    fn equal_weights_merge_overlap_and_keep_first_rank() {
        let shared = chunk("shared");
        let hits = WeightedRrf::default().fuse(
            [shared.clone(), shared.clone(), chunk("bm25")],
            [shared, chunk("vector")],
        );
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].score, 2.0 / 61.0);
        assert_eq!(hits[0].bm25_rank, Some(1));
        assert_eq!(hits[0].vector_rank, Some(1));
        assert_eq!(hits[2].bm25_rank, Some(3));
    }

    #[test]
    fn weights_change_order_and_zero_excludes_its_list() {
        let bm25 = [chunk("a")];
        let vector = [chunk("z")];
        let tied = WeightedRrf::default().fuse(bm25.clone(), vector.clone());
        assert_eq!(
            tied[0]
                .location
                .relative_path,
            "a"
        );
        let weighted = WeightedRrf::new(1.0, 2.0)
            .unwrap()
            .fuse(bm25.clone(), vector.clone());
        assert_eq!(
            weighted[0]
                .location
                .relative_path,
            "z"
        );
        assert_eq!(weighted[0].score, 2.0 / 61.0);
        let disabled = WeightedRrf::new(1.0, 0.0)
            .unwrap()
            .fuse(bm25, vector);
        assert_eq!(disabled.len(), 1);
        assert_eq!(
            disabled[0]
                .location
                .relative_path,
            "a"
        );
        for (bm25, vector) in [
            (0.0, 0.0),
            (-1.0, 1.0),
            (f32::NAN, 1.0),
            (1.0, f32::INFINITY),
        ] {
            assert!(WeightedRrf::new(bm25, vector).is_err());
        }
    }

    #[test]
    fn rank_constant_changes_scores_and_rejects_nonpositive_or_nonfinite() {
        let hits = WeightedRrf::default()
            .with_rank_constant(20.0)
            .unwrap()
            .fuse([chunk("a")], [chunk("a")]);
        assert_eq!(hits[0].score, 2.0 / 21.0);
        for invalid in [0.0, -5.0, f64::NAN, f64::INFINITY] {
            assert!(
                WeightedRrf::default()
                    .with_rank_constant(invalid)
                    .is_err()
            );
        }
    }
}
