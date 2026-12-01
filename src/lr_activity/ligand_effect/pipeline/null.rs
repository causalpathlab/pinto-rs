//! `--null-permutations K`: every pair estimated again under `K` permutation
//! draws of its ligand ([`super::super::null_draws`]). A draw is estimated as
//! the real run is ([`super::estimate_in_chunks`]): each ligand's
//! propensities on its draw's counts fitted with the other ligands', then
//! its pairs. A draw runs none of the sensitivity fits: it reports the
//! headline and the outcome regression alone, which they leave as they are.

use super::super::effects::Sensitivity;
use super::super::null_draws::{draw_seed, null_rows, permuted_within_strata, NullRow};
use super::{estimate_in_chunks, ligand_groups, Prepared, Progress};

/// Each pair's null rows over `draws` draws under the run's `seed`, in pair
/// order.
pub(super) fn estimate_null_draws(
    prep: &Prepared,
    draws: u32,
    seed: u64,
) -> anyhow::Result<Vec<Vec<NullRow>>> {
    // largest first, as the real run
    let mut groups = ligand_groups(&prep.pairs);
    groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let pb = Progress::new(prep.pairs.len() * draws as usize, "null draws of pairs");
    let mut rows: Vec<Vec<NullRow>> = vec![Vec::new(); prep.pairs.len()];
    for draw in 0..draws {
        let permuted = |group: &[usize]| {
            let first = &prep.pairs[group[0]];
            let seed_of_draw = draw_seed(seed, &first.ligand, draw);
            permuted_within_strata(&prep.tissue, &prep.ligand_counts(first), seed_of_draw)
        };
        for (k, effect) in estimate_in_chunks(prep, &groups, permuted, Sensitivity::NONE, &pb)? {
            rows[k].extend(null_rows(&effect, draw));
        }
    }
    pb.finish();
    Ok(rows)
}
