//! Genes ranked by how far they depart, at each donor's mean state in each
//! stage-1 community. A gain is linear in the state, so a donor's mean gain
//! over its pairs in a community is its gain at their mean state. Every row
//! carries both its log gain and its jackknife z and the pairs it stands
//! on; which one orders the list is the reader's choice ([`RankBy`]), and
//! no state is left out for being small.

use super::tables::{DonorDeviation, Gain};
use rayon::prelude::*;

/// What orders the genes: the largest `|log gain|` or the largest `|z|`
/// over the donor-community states.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    clap::ValueEnum,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum RankBy {
    /// The largest `|log gain|`.
    #[default]
    LogGain,
    /// The largest section-jackknife `|z|` (NaN where there are no refits).
    Z,
}

impl RankBy {
    /// Its name as `--rank-by` takes it.
    pub fn name(self) -> String {
        crate::util::cli::value_name(&self)
    }

    /// The score of `gain`: NaN sorts last.
    fn score(self, gain: &Gain) -> f32 {
        match self {
            RankBy::LogGain => gain.log_gain.abs(),
            RankBy::Z => gain.z.abs(),
        }
    }
}

/// A donor's pairs in one stage-1 community: their mean state coordinates.
pub struct DonorState {
    pub donor: usize,
    pub community: usize,
    /// The donor's pairs in the community.
    pub pairs: usize,
    pub mean: Vec<f32>,
}

/// The mean state coordinates of each donor's pairs in each stage-1
/// community it has pairs in.
pub fn donor_community_states(s: &DonorDeviation) -> Vec<DonorState> {
    let (w, d_n, pairs) = (s.width(), s.donors.len(), &s.pairs);
    let slots = pairs.community_names.len() * d_n;
    let mut counts = vec![0usize; slots];
    let mut sums = vec![0f64; slots * w];
    for p in 0..pairs.len() {
        let slot = pairs.community[p] as usize * d_n + pairs.donor[p] as usize;
        counts[slot] += 1;
        for (acc, &x) in sums[slot * w..(slot + 1) * w]
            .iter_mut()
            .zip(pairs.coordinates_of(p))
        {
            *acc += f64::from(x);
        }
    }
    (0..slots)
        .filter(|&slot| counts[slot] > 0)
        .map(|slot| DonorState {
            donor: slot % d_n,
            community: slot / d_n,
            pairs: counts[slot],
            mean: sums[slot * w..(slot + 1) * w]
                .iter()
                .map(|x| (x / counts[slot] as f64) as f32)
                .collect(),
        })
        .collect()
}

/// A ranked gene and where it departs most by the score ranked by: that
/// donor's gain at its mean state in that community, and the pairs it is.
pub struct Ranked {
    pub gene: usize,
    pub donor: usize,
    pub community: usize,
    pub pairs: usize,
    pub gain: Gain,
}

/// Genes by their largest score (`by`) over the donor-community states
/// (`donor`'s only, when given), the largest first, the first `top`; ties
/// and NaN scores last, in gene order.
pub fn rank_genes(
    s: &DonorDeviation,
    states: &[DonorState],
    donor: Option<usize>,
    by: RankBy,
    top: usize,
) -> Vec<Ranked> {
    let states: Vec<&DonorState> = states
        .iter()
        .filter(|st| donor.is_none_or(|want| st.donor == want))
        .collect();
    let key = |r: &Ranked| {
        let v = by.score(&r.gain);
        if v.is_nan() {
            f32::NEG_INFINITY
        } else {
            v
        }
    };
    let mut ranked: Vec<Ranked> = (0..s.genes.len())
        .into_par_iter()
        .filter_map(|g| {
            states
                .iter()
                .map(|st| Ranked {
                    gene: g,
                    donor: st.donor,
                    community: st.community,
                    pairs: st.pairs,
                    gain: s.gain(g, st.donor, &st.mean),
                })
                .max_by(|a, b| key(a).total_cmp(&key(b)))
        })
        .collect();
    ranked.sort_by(|a, b| key(b).total_cmp(&key(a)).then(a.gene.cmp(&b.gene)));
    ranked.truncate(top);
    ranked
}
