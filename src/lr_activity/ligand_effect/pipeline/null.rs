//! `--null-permutations K`: every pair estimated again under `K` permutation
//! draws of its ligand ([`super::super::null_draws`]). A draw is estimated as
//! the real run is ([`super::estimate_in_chunks`]): each ligand's
//! propensities on its draw's counts fitted with the other ligands', then
//! its pairs, lra's estimators each with its delete-one-tile jackknife SE.
//! A draw's lines carry lra's estimators alone
//! ([`LinesFor::NullDraw`]): the null table holds the doubly robust effect
//! and the outcome regression ([`super::super::null_draws::NULL_ESTIMATORS`]),
//! which the sensitivity fits, the field methods, `marginal_cor` and the
//! threshold–response curve leave as they are, so none of those is read on
//! a draw.

use super::super::estimate::LinesFor;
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
        for (k, effect) in
            estimate_in_chunks(prep, &groups, permuted, LinesFor::NullDraw, &pb, |_| Ok(()))?
        {
            rows[k].extend(null_rows(&effect, draw));
        }
    }
    pb.finish();
    Ok(rows)
}
