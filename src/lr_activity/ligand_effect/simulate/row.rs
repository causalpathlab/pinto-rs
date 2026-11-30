//! One simulated run's result, and the methods compared across runs.

use super::scenario::Scenario;
use crate::lr_activity::ligand_effect::baselines::{self, Baselines};
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::jackknife::Jackknife;

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct SimRow {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    pub scenario: Scenario,
    /// What the estimate targets: the realized effect contrasted between the
    /// arms the estimator sees, under its arm weights, at each threshold, and
    /// averaged over thresholds by the estimate's own weights.
    pub truth: f64,
    /// Mean effect among the truly exposed competent receivers, without the
    /// estimator. Below `truth`, it shows what misclassified exposure costs;
    /// above it, what leaning to high thresholds adds.
    pub truth_exposed: f64,
    pub estimate: Estimate,
    pub marginal_cor: Estimate,
    pub unadj: Estimate,
    pub ipw: Estimate,
    /// The outcome regression alone, its SE from the tile jackknife
    /// ([`crate::lr_activity::ligand_effect::jackknife::EstimatorJackknife`]).
    pub outcome: Estimate,
    pub incompetent: Estimate,
    /// The competent-receiver estimate under the partial adjustments:
    /// section only, plus the spatial smooth, plus cell identity.
    pub steps: [Estimate; 3],
    /// The competent effect minus the receptor-negative one.
    pub contrast: Estimate,
    /// Share of competent receivers whose seen exposure is not their true
    /// exposure.
    pub misclassified: f64,
    /// The co-expression baselines on the seen ligand and the receptor.
    pub baselines: Baselines,
    /// Wall time of the whole run and of its baselines, in seconds.
    pub seconds: f64,
    pub baseline_seconds: f64,
    /// The estimate read on the planted region's row, when the effect was
    /// planted in one ([`Scenario::region`]).
    pub region: Option<RegionRead>,
    /// The run read on each link community, as `--link-community` reads
    /// them, under causal link communities ([`super::PlantLinkCommunities`]);
    /// empty otherwise.
    #[serde(default)]
    pub link_communities: Vec<CommunityRead>,
    /// The run's causal link communities, ascending; empty without them or
    /// under no effect.
    #[serde(default)]
    pub causal_link_communities: Vec<i64>,
    /// The hidden field the run drew under ([`super::field_sha256`]), when
    /// it was handed one ([`super::SimShared::field`]): a single-scenario
    /// call's sidecar shows by it that every pair faced the call's field.
    pub field_sha256: Option<Box<str>>,
}

/// The estimate and its truths on one region's row: the same
/// fit as the pooled row, summed over the region's receivers.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct RegionRead {
    pub truth: f64,
    pub truth_exposed: f64,
    pub estimate: Estimate,
    /// The region's effect minus the rest's
    /// ([`crate::lr_activity::ligand_effect::effects::ScopeEffects::versus_rest`]);
    /// with the effect planted in the region alone, its truth is the region's.
    pub versus_rest: Estimate,
    /// The jackknife ratios the region row's SEs were widened by.
    pub jackknife: Jackknife,
}

/// A run read on one link community as `--link-community K` reads it: its
/// exposure through K's links, its receivers alone fitted, against the truths
/// of its own arms.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct CommunityRead {
    pub link_community: i64,
    /// Whether the effect was planted through its links: one of the run's
    /// causal communities.
    pub causal: bool,
    pub truth: f64,
    pub truth_exposed: f64,
    /// The doubly robust estimate and the outcome regression alone, each
    /// with its tile-jackknife SE, as on the whole tissue's row.
    pub estimate: Estimate,
    pub outcome: Estimate,
}

impl SimRow {
    pub fn estimable(&self) -> bool {
        self.estimate.theta.is_finite() && self.estimate.se.is_finite()
    }
    /// The estimate rejects at 5%; a run without one does not.
    pub fn rejected(&self) -> bool {
        self.estimable() && self.estimate.rejects()
    }
    /// Whether each method of [`COMPARED`] rejects at 5%.
    pub fn rejections(&self) -> [bool; COMPARED.len()] {
        let b = |k: usize| baselines::rejects((baselines::METHODS[k].1)(&self.baselines));
        [
            self.marginal_cor.rejects(),
            self.unadj.rejects(),
            self.ipw.rejects(),
            self.outcome.rejects(),
            b(0),
            b(1),
            b(2),
            b(3),
            self.rejected(),
        ]
    }
}

/// The methods `lra-simulate` compares at 5%: the marginal correlation, the
/// unadjusted difference, overlap weights alone, the outcome regression alone,
/// the co-expression baselines
/// ([`super::super::baselines::METHODS`]) and the estimator.
pub const COMPARED: [&str; 9] = [
    "marginal", "unadj", "ipw", "outcome", "celltype", "moran", "contact", "coexpr", "dr",
];
