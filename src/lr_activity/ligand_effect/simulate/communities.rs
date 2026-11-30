//! `--plant-link-community K`: the planted effect carried through link
//! community K's links alone, and each run read on K and on another
//! community as `--link-community` reads them.
//!
//! Ligand-receptor contact is sparse: a pair acts through some kinds of
//! contact, not all. So the true dose a receiver responds to sums only the
//! producers it reaches through K's links, and of those links only a share
//! (`--planted-link-share`, drawn once per call) carries the ligand; only
//! K's receivers respond. The estimator never sees which links carry it.
//! Each run is then read three ways, on the same drawn counts:
//!
//! - the whole tissue, as `pinto lra` reads it: the effect diluted over
//!   every contact;
//! - community K, as `pinto lra --link-community K` reads it (its exposure
//!   through K's links, its receivers alone fitted): where the effect is;
//! - another community K', likewise: nothing is planted through its links,
//!   so its truth is the effect only on receivers that touch K's links too.
//!
//! Each reading's truth is computed on its own arms
//! ([`super::draw::effect_truths`]), so coverage stays honest where the
//! communities share receivers.

use crate::lr_activity::ligand_effect::contacts::Contacts;
use crate::lr_activity::ligand_effect::link_community_scope::{
    community_inputs, community_scope, community_sizes, CommunityNotFitted,
};
use crate::lr_activity::ligand_effect::receivers::contacts_between_rows;
use crate::lr_activity::ligand_effect::tissue::{CommunityView, Tissue};
use legume_numeric::matrix::rand_util::mix_seed;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// `--plant-link-community`, `--null-link-community` and
/// `--planted-link-share`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantLinkCommunity {
    /// The community whose links carry the effect.
    pub planted: i64,
    /// The community read beside it, where nothing is planted; `None` takes
    /// the largest other one that can be fitted.
    pub other: Option<i64>,
    /// The share of the planted community's links that carry the ligand, in
    /// (0, 1].
    pub link_share: f64,
}

impl PlantLinkCommunity {
    /// As a single scenario's sidecar records it (and an MCP call is checked
    /// against): what was asked, with `min_receivers`; null without one.
    pub fn asked(plant: Option<Self>, min_receivers: usize) -> serde_json::Value {
        plant.map_or(serde_json::Value::Null, |p| {
            serde_json::json!({
                "planted": p.planted,
                "null_link_community": p.other,
                "link_share": p.link_share,
                "min_receivers": min_receivers,
            })
        })
    }
}

/// What every run of a call shares under a planted community.
pub struct SimCommunities {
    /// The links the effect travels through: a share of the planted
    /// community's, between the tissue's rows.
    pub planted_links: Contacts,
    /// The planted community and the other one, as `--link-community` reads
    /// them on the tissue.
    pub planted: CommunityView,
    pub other: Option<CommunityView>,
}

impl SimCommunities {
    /// How many link-community reads each run makes: the planted community's,
    /// and the other one's when there is one.
    pub fn reads(&self) -> usize {
        1 + usize::from(self.other.is_some())
    }
}

/// The communities `plant` names among `pairs` (data columns, each pair's
/// community in `community_of_pair`) on `tissue`'s rows, each fitted only
/// with `min_receivers` receivers or more; the planted links drawn from
/// `seed`.
pub fn plant_link_community(
    tissue: &Tissue,
    pairs: &[(usize, usize)],
    community_of_pair: &[i64],
    plant: PlantLinkCommunity,
    min_receivers: usize,
    seed: u64,
) -> anyhow::Result<SimCommunities> {
    anyhow::ensure!(
        plant.link_share > 0.0 && plant.link_share <= 1.0,
        "--planted-link-share {}: a share of the community's links, in (0, 1]",
        plant.link_share
    );
    anyhow::ensure!(
        plant.other != Some(plant.planted),
        "--null-link-community {}: the planted community itself",
        plant.planted
    );
    let mut row_of = vec![usize::MAX; pairs.iter().map(|&(i, j)| i.max(j) + 1).max().unwrap_or(0)];
    for (row, &cell) in tissue.cell.iter().enumerate() {
        if cell < row_of.len() {
            row_of[cell] = row;
        }
    }
    let n = tissue.n();
    let view = |k: i64| -> anyhow::Result<CommunityView> {
        let inputs = community_inputs(pairs, community_of_pair, k, min_receivers)?;
        tissue.community_view(community_scope(&inputs, &row_of, n)?)
    };
    let planted = view(plant.planted)
        .map_err(|e| e.context(format!("--plant-link-community {}", plant.planted)))?;
    // a share of its links, drawn once for every run of the call: once per
    // link, whichever way round the contacts list it
    let carries = |(i, j): (usize, usize)| {
        let link = (i.min(j) as u64) << 32 | i.max(j) as u64;
        SmallRng::seed_from_u64(mix_seed(mix_seed(seed, 41), link)).random::<f64>()
            < plant.link_share
    };
    let carrying: Vec<(usize, usize)> = pairs
        .iter()
        .zip(community_of_pair)
        .filter(|&(&pair, &c)| c == plant.planted && carries(pair))
        .map(|(&pair, _)| pair)
        .collect();
    let planted_links = contacts_between_rows(&carrying, &row_of, n);
    let other = match plant.other {
        Some(k) => Some(view(k).map_err(|e| e.context(format!("--null-link-community {k}")))?),
        // the largest other community that can be fitted
        None => {
            let mut sizes = community_sizes(pairs, community_of_pair);
            sizes.retain(|s| s.link_community != plant.planted);
            sizes.sort_by_key(|s| std::cmp::Reverse(s.receivers));
            let mut found = None;
            for size in sizes {
                match view(size.link_community) {
                    Ok(v) => {
                        found = Some(v);
                        break;
                    }
                    Err(e) if e.downcast_ref::<CommunityNotFitted>().is_some() => continue,
                    Err(e) => return Err(e),
                }
            }
            found
        }
    };
    Ok(SimCommunities {
        planted_links,
        planted,
        other,
    })
}
