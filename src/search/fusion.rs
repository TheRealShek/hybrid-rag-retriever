use std::collections::HashMap;

use crate::ChunkLocation;

/// Default reciprocal rank fusion constant (from `docs/SPEC.md`).
pub const DEFAULT_RRF_K: f64 = 60.0;

/// Default BM25 weight for min-max convex combination.
pub const DEFAULT_CONVEX_ALPHA: f64 = 0.5;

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

/// Convex combination weight `alpha` must be finite and in `0.0..=1.0`.
#[derive(Debug, thiserror::Error)]
#[error("convex alpha must be finite and between 0 and 1")]
pub struct InvalidConvexAlpha;

/// Fusion strategy used to combine BM25 and vector candidate lists.
#[derive(Clone, Copy, Debug)]
pub enum Fusion {
    Rrf(WeightedRrf),
    MinMax(MinMaxConvex),
}

impl Default for Fusion {
    fn default() -> Self {
        Self::MinMax(MinMaxConvex::default())
    }
}

impl Fusion {
    /// Return the stable method name reported by CLI and evaluation outputs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Rrf(_) => "rrf",
            Self::MinMax(_) => "minmax",
        }
    }

    /// Return the effective weights in `(bm25, vector)` order.
    pub fn weights(self) -> (f64, f64) {
        match self {
            Self::Rrf(rrf) => {
                let (bm25, vector) = rrf.weights();
                (f64::from(bm25), f64::from(vector))
            }
            Self::MinMax(convex) => convex.weights(),
        }
    }

    /// Return the convex `alpha` weight when using [`Fusion::MinMax`].
    pub fn alpha(self) -> Option<f64> {
        match self {
            Self::Rrf(_) => None,
            Self::MinMax(convex) => Some(convex.alpha()),
        }
    }

    /// Fuse scored BM25 and vector candidate lists using the configured strategy.
    pub fn fuse_scored<'a>(
        self,
        bm25: impl IntoIterator<Item = (ChunkLocation<&'a str>, f64)>,
        vector: impl IntoIterator<Item = (ChunkLocation<&'a str>, f64)>,
    ) -> Vec<FusedHit<&'a str>> {
        match self {
            Self::Rrf(rrf) => rrf.fuse(
                bm25.into_iter()
                    .map(|(location, _)| location),
                vector
                    .into_iter()
                    .map(|(location, _)| location),
            ),
            Self::MinMax(convex) => convex.fuse(bm25, vector),
        }
    }
}

/// Min-max score normalization followed by convex combination:
/// `alpha * norm(bm25) + (1 - alpha) * norm(vector)`.
#[derive(Clone, Copy, Debug)]
pub struct MinMaxConvex {
    alpha: f64,
}

impl Default for MinMaxConvex {
    fn default() -> Self {
        Self {
            alpha: DEFAULT_CONVEX_ALPHA,
        }
    }
}

impl MinMaxConvex {
    /// Set the BM25 weight `alpha` in `0.0..=1.0` (vector gets `1.0 - alpha`).
    ///
    /// # Errors
    ///
    /// Returns an error if `alpha` is nonfinite or outside `0.0..=1.0`.
    pub fn new(alpha: f64) -> Result<Self, InvalidConvexAlpha> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(InvalidConvexAlpha);
        }
        Ok(Self { alpha })
    }

    /// Return the BM25 weight `alpha`.
    pub fn alpha(self) -> f64 {
        self.alpha
    }

    /// Return the weights in `(bm25, vector)` order.
    pub fn weights(self) -> (f64, f64) {
        (self.alpha, 1.0 - self.alpha)
    }

    /// Merge scored lists by full chunk identity, keeping the first occurrence in each
    /// list. A zero-weight list contributes no candidates or ranks.
    ///
    /// Scores inside each list are normalized to `[0.0, 1.0]` using that list's own
    /// min and max. Single-item and constant-score lists map every hit to `1.0`;
    /// hits absent from a list contribute `0.0`. Nonfinite raw scores are treated as `0.0`.
    pub fn fuse<'a>(
        self,
        bm25: impl IntoIterator<Item = (ChunkLocation<&'a str>, f64)>,
        vector: impl IntoIterator<Item = (ChunkLocation<&'a str>, f64)>,
    ) -> Vec<FusedHit<&'a str>> {
        let (bm25_weight, vector_weight) = self.weights();
        let mut entries = HashMap::<_, (Option<(usize, f64)>, Option<(usize, f64)>)>::new();
        let mut bm25_bounds = None;
        let mut vector_bounds = None;

        if bm25_weight > 0.0 {
            for (position, (location, raw_score)) in bm25
                .into_iter()
                .enumerate()
            {
                let score = finite_or_zero(raw_score);
                let slot = entries
                    .entry(location)
                    .or_default();
                if slot
                    .0
                    .is_none()
                {
                    slot.0 = Some((position + 1, score));
                    update_bounds(&mut bm25_bounds, score);
                }
            }
        }
        if vector_weight > 0.0 {
            for (position, (location, raw_score)) in vector
                .into_iter()
                .enumerate()
            {
                let score = finite_or_zero(raw_score);
                let slot = entries
                    .entry(location)
                    .or_default();
                if slot
                    .1
                    .is_none()
                {
                    slot.1 = Some((position + 1, score));
                    update_bounds(&mut vector_bounds, score);
                }
            }
        }

        let mut hits: Vec<_> = entries
            .into_iter()
            .map(|(location, (bm25_entry, vector_entry))| {
                let bm25_score = normalize_hit(bm25_entry, bm25_bounds);
                let vector_score = normalize_hit(vector_entry, vector_bounds);
                FusedHit {
                    location,
                    score: bm25_weight * bm25_score + vector_weight * vector_score,
                    bm25_rank: bm25_entry.map(|(rank, _)| rank),
                    vector_rank: vector_entry.map(|(rank, _)| rank),
                }
            })
            .collect();
        sort_fused_hits(&mut hits);
        hits
    }
}

fn finite_or_zero(score: f64) -> f64 {
    if score.is_finite() { score } else { 0.0 }
}

fn update_bounds(bounds: &mut Option<(f64, f64)>, score: f64) {
    match bounds {
        Some((min, max)) => {
            *min = min.min(score);
            *max = max.max(score);
        }
        None => *bounds = Some((score, score)),
    }
}

fn normalize_hit(entry: Option<(usize, f64)>, bounds: Option<(f64, f64)>) -> f64 {
    let (Some((_, score)), Some((min, max))) = (entry, bounds) else {
        return 0.0;
    };
    let span = max - min;
    if span > 0.0 {
        (score - min) / span
    } else {
        1.0
    }
}

fn sort_fused_hits<'a>(hits: &mut [FusedHit<&'a str>]) {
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
}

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
        sort_fused_hits(&mut hits);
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

    #[test]
    fn minmax_normalizes_lists_and_combines_with_alpha() {
        let shared = chunk("shared");
        let bm25_only = chunk("bm25_only");
        let vector_only = chunk("vector_only");
        let hits = MinMaxConvex::new(0.6)
            .unwrap()
            .fuse(
                [(shared.clone(), 10.0), (bm25_only, 2.0)],
                [(shared, 0.9), (vector_only, 0.5)],
            );
        assert_eq!(hits.len(), 3);
        assert_eq!(
            hits[0]
                .location
                .relative_path,
            "shared"
        );
        assert!((hits[0].score - 1.0).abs() < 1e-12);
        assert_eq!(hits[0].bm25_rank, Some(1));
        assert_eq!(hits[0].vector_rank, Some(1));
        assert!((hits[1].score - 0.0).abs() < 1e-12);
        assert_eq!(
            hits[1]
                .location
                .relative_path,
            "bm25_only"
        );
        assert_eq!(hits[2].bm25_rank, None);
        assert_eq!(hits[2].vector_rank, Some(2));
    }

    #[test]
    fn minmax_handles_single_constant_empty_and_duplicate_entries() {
        assert!(
            MinMaxConvex::default()
                .fuse([], [])
                .is_empty()
        );

        let single = MinMaxConvex::new(0.5)
            .unwrap()
            .fuse([(chunk("only"), 42.0)], []);
        assert_eq!(single.len(), 1);
        assert!((single[0].score - 0.5).abs() < 1e-12);
        assert_eq!(single[0].bm25_rank, Some(1));
        assert_eq!(single[0].vector_rank, None);

        let constant = MinMaxConvex::new(0.5)
            .unwrap()
            .fuse(
                [(chunk("b"), 5.0), (chunk("a"), 5.0), (chunk("b"), 100.0)],
                [(chunk("a"), 0.8), (chunk("c"), 0.8)],
            );
        assert_eq!(constant.len(), 3);
        assert_eq!(
            constant[0]
                .location
                .relative_path,
            "a"
        );
        assert!((constant[0].score - 1.0).abs() < 1e-12);
        assert!((constant[1].score - 0.5).abs() < 1e-12);
        assert_eq!(
            constant[1]
                .location
                .relative_path,
            "b"
        );
        assert_eq!(constant[1].bm25_rank, Some(1));
        assert_eq!(
            constant[2]
                .location
                .relative_path,
            "c"
        );
        assert!((constant[2].score - 0.5).abs() < 1e-12);
    }

    #[test]
    fn minmax_alpha_bounds_and_zero_weight_exclusion() {
        let bm25_only = MinMaxConvex::new(1.0)
            .unwrap()
            .fuse([(chunk("b"), 10.0)], [(chunk("v"), 0.9)]);
        assert_eq!(bm25_only.len(), 1);
        assert_eq!(
            bm25_only[0]
                .location
                .relative_path,
            "b"
        );
        assert!((bm25_only[0].score - 1.0).abs() < 1e-12);

        let vector_only = MinMaxConvex::new(0.0)
            .unwrap()
            .fuse([(chunk("b"), 10.0)], [(chunk("v"), 0.9)]);
        assert_eq!(vector_only.len(), 1);
        assert_eq!(
            vector_only[0]
                .location
                .relative_path,
            "v"
        );

        for invalid in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(MinMaxConvex::new(invalid).is_err());
        }
    }
}
