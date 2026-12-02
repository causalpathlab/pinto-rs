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
//! against the truth of its own arms ([`super::draw::effect_truths`]).
//!
//! Whichever kind of group the effect is planted in (`--causal-cell-types`
//! plants it in receiver cell types, [`SimCellTypes`]), every run is read on
//! both kinds the input has, each group fitted on its own as stratified
//! `lra` fits it, so the check scores what `lra` reports either way. Each
//! read has its role ([`super::GroupRole`]): causal where the effect was
//! planted, reached where some of its receivers respond (a cell type
//! overlapping a causal community, a community sharing receivers with a
//! causal one), untouched where none do.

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
    /// its own, between the tissue's rows; none when the call only reads it.
    pub carrying: Contacts,
}

impl SimCommunity {
    /// Its id among the run's link communities.
    pub fn link_community(&self) -> Option<i64> {
        self.view.community.link_community()
    }
}

/// What every run of a call shares: the communities that can be fitted,
/// largest first.
pub struct SimCommunities {
    pub communities: Vec<SimCommunity>,
    /// How the effect is planted through them (`--causal-link-communities`);
    /// `None` when they are only read (under `--causal-cell-types`).
    pub plant: Option<PlantLinkCommunities>,
}

impl SimCommunities {
    /// A planted run's causal communities (indices into `communities`):
    /// between 1 and [`PlantLinkCommunities::max_causal`] of them, drawn from
    /// `seed`; none for a run without an effect, or when they are only read.
    pub fn causal(&self, planted: bool, seed: u64) -> Vec<usize> {
        self.plant.map_or_else(Vec::new, |p| {
            causal_groups(self.communities.len(), p.max_causal, planted, seed)
        })
    }

    /// The communities a run reads (indices, largest first): the
    /// `read_cap` largest, and every causal one; every one when only read,
    /// as stratified `lra` fits every one.
    pub fn read(&self, causal: &[usize]) -> Vec<usize> {
        let cap = self.plant.and_then(|p| p.read_cap).unwrap_or(usize::MAX);
        (0..self.communities.len())
            .filter(|&k| k < cap || causal.contains(&k))
            .collect()
    }
}

/// A planted run's causal groups among `n` (indices, ascending): between 1
/// and `max_causal` of them, drawn from `seed`; none for a run without an
/// effect.
pub fn causal_groups(n: usize, max_causal: usize, planted: bool, seed: u64) -> Vec<usize> {
    if !planted || n == 0 {
        return Vec::new();
    }
    let mut rng = SmallRng::seed_from_u64(mix_seed(seed, 43));
    let m = 1 + rng.random_range(0..max_causal.clamp(1, n));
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

/// The planted effect's sign in each of `n` causal groups: −1 with
/// probability `negative_share` (`--effect-sign-mix`), else +1, drawn from
/// `seed`.
pub fn group_signs(n: usize, negative_share: f64, seed: u64) -> Vec<f64> {
    let mut rng = SmallRng::seed_from_u64(mix_seed(seed, 44));
    (0..n)
        .map(|_| {
            if rng.random::<f64>() < negative_share {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

/// The receiver cell types a call reads every run on, each as `lra` fits
/// it within the type ([`crate::lr_activity::ligand_effect::cell_type_strata`],
/// sender any), and, under `--causal-cell-types M`, plants its effect in:
/// 1 to M of them per run. A causal type's receivers respond to their dose
/// through every contact, its effect term standardized among them.
pub struct SimCellTypes {
    pub types: Vec<SimCellType>,
    /// The most causal types a planted pair draws (`--causal-cell-types`);
    /// `None` when they are only read (under `--causal-link-communities`).
    pub max_causal: Option<usize>,
}

/// One receiver cell type an effect can be planted in and is read on.
pub struct SimCellType {
    pub code: i64,
    pub name: Box<str>,
    /// Its receivers (its cells with a contact), folds, design and scopes,
    /// as `lra` fits the type's stratum on the tissue.
    pub view: CommunityView,
}

impl SimCellType {
    /// Whether each row is one of its receivers.
    pub fn inside(&self) -> &[bool] {
        &self.view.community.in_community
    }
}

impl SimCellTypes {
    /// The tissue's named receiver cell types that `lra` would fit, each
    /// with `min_receivers` receivers and folds that each hold some
    /// (`unassigned` never one), for runs drawing 1 to `max_causal` when
    /// planting in them; `None` without any.
    pub fn new(
        tissue: &Tissue,
        max_causal: Option<usize>,
        min_receivers: usize,
    ) -> anyhow::Result<Option<Self>> {
        use crate::lr_activity::ligand_effect::cell_type_strata::{
            cell_type_scope, cell_type_strata,
        };
        if let Some(m) = max_causal {
            anyhow::ensure!(m >= 1, "--causal-cell-types {m}: at least 1");
        }
        let mut types = Vec::new();
        // the receiving types' strata, any sender
        for s in cell_type_strata(tissue)
            .into_iter()
            .filter(|s| s.sender.is_none())
        {
            let code = i64::from(s.receiver);
            let view = cell_type_scope(tissue, s, min_receivers)
                .and_then(|scope| tissue.community_view(scope));
            let Some(view) = fitted_or_left_out(view)? else {
                continue;
            };
            let name = s.names(&tissue.cell_type_names).receiver_type;
            types.push(SimCellType {
                code,
                name: name.into(),
                view,
            });
        }
        Ok((!types.is_empty()).then_some(Self { types, max_causal }))
    }

    /// Each type's code and name, as the call's tables name them; none
    /// without cell types.
    pub fn names(c: Option<&Self>) -> Vec<(i64, String)> {
        c.map_or_else(Vec::new, |c| {
            c.types
                .iter()
                .map(|t| (t.code, t.name.to_string()))
                .collect()
        })
    }

    /// A planted run's causal types (indices into `types`); none when they
    /// are only read.
    pub fn causal(&self, planted: bool, seed: u64) -> Vec<usize> {
        self.max_causal.map_or_else(Vec::new, |m| {
            causal_groups(self.types.len(), m, planted, seed)
        })
    }
}

/// Every link community among `pairs` (data columns, each pair's community in
/// `community_of_pair`, each column's row of `tissue` in `row_of`,
/// [`crate::lr_activity::ligand_effect::receivers::receiver_rows`]) that
/// `--link-community` would fit with `min_receivers` receivers, largest
/// first; under `plant`, each with its carrying links drawn from `seed`.
pub fn plant_link_communities(
    tissue: &Tissue,
    (pairs, row_of): (&[(usize, usize)], &[usize]),
    community_of_pair: &[i64],
    plant: Option<PlantLinkCommunities>,
    min_receivers: usize,
    seed: u64,
) -> anyhow::Result<SimCommunities> {
    let n = tissue.n();
    let mut communities = Vec::new();
    for size in community_sizes(pairs, community_of_pair) {
        let k = size.link_community;
        let inputs = community_inputs(pairs, community_of_pair, k, min_receivers)?;
        let view = community_scope(&inputs, row_of, &tissue.contacts)
            .and_then(|s| tissue.community_view(s));
        let Some(view) = fitted_or_left_out(view)? else {
            continue;
        };
        let carried = match plant {
            Some(plant) => carried_links(&inputs.pairs, plant, seed)?,
            None => Vec::new(),
        };
        communities.push(SimCommunity {
            view,
            carrying: contacts_between_rows(&carried, row_of, n),
        });
    }
    anyhow::ensure!(
        !communities.is_empty(),
        "no link community has --min-receivers {min_receivers} receivers and folds that each \
         hold some"
    );
    communities.sort_by_key(|c| std::cmp::Reverse(c.view.community.receiver_rows.len()));
    Ok(SimCommunities { communities, plant })
}

/// The share of a causal community's links `pairs` that carry the ligand
/// (`--planted-link-share`), drawn once for every run of the call: once per
/// link, whichever way round the contacts list it.
fn carried_links(
    pairs: &[(usize, usize)],
    plant: PlantLinkCommunities,
    seed: u64,
) -> anyhow::Result<Vec<(usize, usize)>> {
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
    let carries = |&(i, j): &(usize, usize)| {
        let link = (i.min(j) as u64) << 32 | i.max(j) as u64;
        SmallRng::seed_from_u64(mix_seed(mix_seed(seed, 41), link)).random::<f64>()
            < plant.link_share
    };
    Ok(pairs.iter().copied().filter(|p| carries(p)).collect())
}
