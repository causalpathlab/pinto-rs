//! One simulated run's result, and the methods compared across runs.

use super::scenario::Scenario;
use crate::lr_activity::ligand_effect::baselines::{self, Baselines};
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::jackknife::Jackknife;
use crate::lr_activity::ligand_effect::rows::EffectRow;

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
    /// The run read on the whole tissue as a stratum: the pooled row as
    /// regular `lra` writes it, with its truths.
    pub whole: GroupRead,
    /// Under an effect planted in groups (link communities or cell types),
    /// the run read on each link community the run has, as stratified `lra`
    /// fits them ([`super::SimCommunities`]); empty otherwise.
    #[serde(default)]
    pub link_communities: Vec<GroupRead>,
    /// Under an effect planted in groups, the run read on every receiver
    /// cell type the run names, each within its stratum
    /// ([`super::SimCellTypes`]); empty otherwise.
    #[serde(default)]
    pub cell_types: Vec<GroupRead>,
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

/// A run read on one stratum, against the truths of its own arms, as
/// stratified `lra` fits it: the whole tissue, a link community as `--link-community K` reads
/// it (its exposure through K's links, its receivers alone fitted), or a
/// receiver cell type within its stratum (its cells with a contact alone
/// fitted, their exposure through every contact). Every run with an effect
/// planted in groups is read on both kinds the input has, whichever kind
/// the effect was planted in.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct GroupRead {
    /// The link community, or the cell type's code; unused for the whole
    /// tissue ([`SimRow::whole`]).
    pub group: i64,
    /// The planted effect's sign in it: +1 or −1 where the effect was
    /// planted in it (`--effect-sign-mix`), 0 where not, among the groups of
    /// the kind it was planted in; 0 for every group of the other kind. On
    /// the whole tissue, 1 for a planted pair and 0 for a null one.
    pub sign: f64,
    pub truth: f64,
    pub truth_exposed: f64,
    /// The share of its competent receivers that truly respond to the
    /// planted effect, whichever kind of group it was planted in: 0 for a
    /// group the effect never reaches, where a rejection is a type I error.
    pub reached_share: f64,
    /// The row regular stratified `lra` writes for the stratum
    /// ([`crate::lr_activity::ligand_effect::estimate::stratum_row`]): every
    /// estimator and baseline it reports, its p-values filled when the
    /// table is written.
    pub row: EffectRow,
}

/// What a group read measures, by where the planted effect truly went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRole {
    /// Planted in it, reached, and identifiable ([`GroupRead::causal`]): its
    /// rejections are power.
    Causal,
    /// Not planted in it, but some of its receivers respond (a cell type
    /// overlapping a causal community, or a community sharing receivers
    /// with a causal one): its rejections are what reaches it.
    Reached,
    /// None of its receivers respond, planted in it or not: its rejections
    /// are type I errors. (A group planted in and reached whose effect is not
    /// identifiable reads as reached.)
    Untouched,
}

impl GroupRole {
    pub const ALL: [Self; 3] = [Self::Causal, Self::Reached, Self::Untouched];

    /// What its rejections rate: `power`, `reach` or `type I`.
    pub fn rate(self) -> &'static str {
        match self {
            Self::Causal => "power",
            Self::Reached => "reach",
            Self::Untouched => "type I",
        }
    }

    /// As the summary and the tables name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Causal => "causal",
            Self::Reached => "reached",
            Self::Untouched => "untouched",
        }
    }
}

/// A kind of group a run is read on, each with its table of reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    CellType,
    LinkCommunity,
}

impl GroupKind {
    pub const ALL: [Self; 2] = [Self::CellType, Self::LinkCommunity];

    /// Its key column in the table of stratum reads, and what that column
    /// reads on a stratum not of this kind (the whole tissue, or the other
    /// kind): the keys regular stratified lra's long tables use.
    pub fn stratum_column(self) -> (&'static str, &'static str) {
        match self {
            Self::CellType => ("receiver_type", super::super::cell_type_strata::ANY_TYPE),
            Self::LinkCommunity => (
                "link_community",
                super::super::output::collect::MARGINAL_LINK_COMMUNITY,
            ),
        }
    }

    /// Its name in the run_lra_simulate reply (`by_cell_type`, ...).
    #[cfg(feature = "view")]
    pub fn reply_key(self) -> &'static str {
        match self {
            Self::CellType => "cell_type",
            Self::LinkCommunity => "link_community",
        }
    }

    /// As the viewer names it.
    #[cfg(feature = "view")]
    pub fn label(self) -> &'static str {
        match self {
            Self::CellType => "cell type",
            Self::LinkCommunity => "link community",
        }
    }

    /// Its lines' prefix in the summary.
    pub fn prefix(self) -> &'static str {
        match self {
            Self::CellType => "type",
            Self::LinkCommunity => "lc",
        }
    }

    /// A run's reads on groups of this kind.
    pub fn reads(self, r: &SimRow) -> &[GroupRead] {
        match self {
            Self::CellType => &r.cell_types,
            Self::LinkCommunity => &r.link_communities,
        }
    }
}

impl GroupRead {
    /// The doubly robust estimate, with its tile-jackknife SE.
    pub fn estimate(&self) -> Estimate {
        self.row.effects.competent
    }

    /// The outcome regression alone, with its tile-jackknife SE.
    pub fn outcome(&self) -> Estimate {
        self.row.effects.outcome
    }

    /// Whether the group is causal for the run: the effect was planted in it
    /// (it has the planted effect's sign), at least one of its competent
    /// receivers truly responds (`reached_share` > 0), and the effect is
    /// identifiable there: its `truth`, the realized effect contrasted between
    /// the arms the estimator sees in the group, is defined and nonzero, so an
    /// unbiased estimator centres away from zero. A group planted in but not
    /// so reads as reached or untouched ([`GroupRole`]).
    pub fn causal(&self) -> bool {
        self.sign != 0.0 && self.reached_share > 0.0 && self.truth.is_finite() && self.truth != 0.0
    }

    pub fn role(&self) -> GroupRole {
        if self.causal() {
            GroupRole::Causal
        } else if self.reached_share > 0.0 {
            GroupRole::Reached
        } else {
            GroupRole::Untouched
        }
    }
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
