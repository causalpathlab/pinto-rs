//! `--causal-link-communities M`: each planted pair acts through a few
//! stage-1 link communities of its own, and each run is read on the whole
//! tissue and on every link community as `--link-community` reads them.
//!
//! Ligand-receptor contact is sparse: a pair acts through some kinds of
//! contact, not all. So each planted pair draws between 1 and M causal
//! communities (per run, among those with `--min-receivers` receivers). For
//! each causal community k, a receiver's true dose sums only the producers it
//! reaches through k's links, and of those links only a share
//! (`--planted-link-share`, drawn once per call) carries the ligand; only
//! the causal communities' receivers respond. The estimator never sees which
//! links carry it.
//!
//! The effect is calibrated within each community: community k's exposure
//! term is standardized among its own responding receivers, within identity
//! bins, so a large community does not swamp a small one; one coefficient
//! then scales their sum (a receiver exposed through two adds both, on the log
//! scale) to explain `effect_pve` among the responders, so effect, field and
//! noise share the unit variance as they do without communities
//! ([`super::draw`]).
//!
//! Each run is read on the whole tissue and on every community (the
//! `--read-link-communities` largest, with the causal ones always), each
//! against the truth of its own arms ([`super::draw::effect_truths`]): power
//! where the effect was planted, and type I error or what reaches a community
//! through receivers it shares with a causal one everywhere else.

use crate::lr_activity::ligand_effect::contacts::Contacts;
use crate::lr_activity::ligand_effect::link_community_scope::{
    community_inputs, community_scope, community_sizes, fitted_or_left_out,
};
use crate::lr_activity::ligand_effect::receivers::contacts_between_rows;
use crate::lr_activity::ligand_effect::tissue::{CommunityView, Tissue};
use legume_numeric::matrix::rand_util::mix_seed;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// `--causal-link-communities`, `--planted-link-share` and
/// `--read-link-communities`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantLinkCommunities {
    /// The most causal communities a planted pair draws (at least 1).
    pub max_causal: usize,
    /// The share of a causal community's links that carry the ligand, in
    /// (0, 1].
    pub link_share: f64,
    /// Read only the largest this many communities (beside the causal ones);
    /// `None` reads every one.
    pub read_cap: Option<usize>,
}

impl PlantLinkCommunities {
    /// As a single scenario's sidecar records it (and an MCP call is checked
    /// against): what was asked, with `min_receivers`; null without one.
    pub fn asked(plant: Option<Self>, min_receivers: usize) -> serde_json::Value {
        plant.map_or(serde_json::Value::Null, |p| {
            serde_json::json!({
                "max_causal": p.max_causal,
                "link_share": p.link_share,
                "read_cap": p.read_cap,
                "min_receivers": min_receivers,
            })
        })
    }
}

/// One link community a call can plant through and read.
pub struct SimCommunity {
    /// Its receivers, folds, design and scopes, as `--link-community` reads
    /// them on the tissue.
    pub view: CommunityView,
    /// The links the ligand travels through when it is causal: a share of
    /// its own, between the tissue's rows.
    pub carrying: Contacts,
}

/// What every run of a call shares: the communities that can be fitted,
/// largest first.
pub struct SimCommunities {
    pub communities: Vec<SimCommunity>,
    pub plant: PlantLinkCommunities,
}

impl SimCommunities {
    /// A planted run's causal communities (indices into `communities`):
    /// between 1 and [`PlantLinkCommunities::max_causal`] of them, drawn from
    /// `seed`; none for a run without an effect.
    pub fn causal(&self, planted: bool, seed: u64) -> Vec<usize> {
        let n = self.communities.len();
        if !planted || n == 0 {
            return Vec::new();
        }
        let mut rng = SmallRng::seed_from_u64(mix_seed(seed, 43));
        let m = 1 + rng.random_range(0..self.plant.max_causal.min(n));
        // the first m of a shuffle, ascending
        let mut order: Vec<usize> = (0..n).collect();
        for i in 0..m {
            let j = rng.random_range(i..n);
            order.swap(i, j);
        }
        let mut causal = order[..m].to_vec();
        causal.sort_unstable();
        causal
    }

    /// The communities a run reads (indices, largest first): the
    /// `read_cap` largest, and every causal one.
    pub fn read(&self, causal: &[usize]) -> Vec<usize> {
        let cap = self.plant.read_cap.unwrap_or(usize::MAX);
        (0..self.communities.len())
            .filter(|&k| k < cap || causal.contains(&k))
            .collect()
    }
}

/// Every link community among `pairs` (data columns, each pair's community in
/// `community_of_pair`, each column's row of `tissue` in `row_of`,
/// [`crate::lr_activity::ligand_effect::receivers::receiver_rows`]) that
/// `--link-community` would fit with `min_receivers` receivers, largest
/// first, each with its carrying links drawn from `seed`.
pub fn plant_link_communities(
    tissue: &Tissue,
    (pairs, row_of): (&[(usize, usize)], &[usize]),
    community_of_pair: &[i64],
    plant: PlantLinkCommunities,
    min_receivers: usize,
    seed: u64,
) -> anyhow::Result<SimCommunities> {
    anyhow::ensure!(
        plant.max_causal >= 1,
        "--causal-link-communities {}: at least 1",
        plant.max_causal
    );
    anyhow::ensure!(
        plant.link_share > 0.0 && plant.link_share <= 1.0,
        "--planted-link-share {}: a share of the community's links, in (0, 1]",
        plant.link_share
    );
    let n = tissue.n();
    // a share of each community's links, drawn once for every run of the
    // call: once per link, whichever way round the contacts list it
    let carries = |(i, j): (usize, usize)| {
        let link = (i.min(j) as u64) << 32 | i.max(j) as u64;
        SmallRng::seed_from_u64(mix_seed(mix_seed(seed, 41), link)).random::<f64>()
            < plant.link_share
    };
    let mut communities = Vec::new();
    for size in community_sizes(pairs, community_of_pair) {
        let k = size.link_community;
        let inputs = community_inputs(pairs, community_of_pair, k, min_receivers)?;
        let view = community_scope(&inputs, row_of, n).and_then(|s| tissue.community_view(s));
        let Some(view) = fitted_or_left_out(view)? else {
            continue;
        };
        let carried: Vec<(usize, usize)> =
            inputs.pairs.into_iter().filter(|&p| carries(p)).collect();
        communities.push(SimCommunity {
            view,
            carrying: contacts_between_rows(&carried, row_of, n),
        });
    }
    anyhow::ensure!(
        !communities.is_empty(),
        "--causal-link-communities: no link community has --min-receivers {min_receivers} \
         receivers and folds that each hold some"
    );
    communities.sort_by_key(|c| std::cmp::Reverse(c.view.community.receiver_rows.len()));
    Ok(SimCommunities { communities, plant })
}
