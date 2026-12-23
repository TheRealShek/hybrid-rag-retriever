/// Default candidate depth per retrieval method (from `docs/SPEC.md`).
pub const DEFAULT_CANDIDATE_LIMIT: usize = 50;

/// Shared deterministic ranking order from `docs/SPEC.md`: descending score, then
/// ascending source ID, relative path, start byte, and end byte.
pub(crate) fn compare_ranked_hits(
    left: (f32, &str, &str, usize, usize),
    right: (f32, &str, &str, usize, usize),
) -> std::cmp::Ordering {
    right
        .0
        .total_cmp(&left.0)
        .then_with(|| {
            left.1
                .cmp(right.1)
        })
        .then_with(|| {
            left.2
                .cmp(right.2)
        })
        .then_with(|| {
            left.3
                .cmp(&right.3)
        })
        .then_with(|| {
            left.4
                .cmp(&right.4)
        })
}
