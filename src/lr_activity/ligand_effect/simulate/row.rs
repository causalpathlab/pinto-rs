//! One simulated run's result, and the methods compared across runs.

use super::scenario::Scenario;
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::rows::EffectRow;

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct SimRow {
    pub ligand: Box<str>,
    pub receptor: Box<str>,
    pub scenario: Scenario,
    /// Share of competent receivers whose seen exposure is not their true
    /// exposure.
    pub misclassified: f64,
    /// Wall time of the whole run, in seconds.
    pub seconds: f64,
    /// The run read on each stratum, as stratified `lra` reads it: the whole
    /// tissue first (the pooled row as regular `lra` writes it, with its
    /// truths; every pooled estimate is read from it), then the planted
    /// region's row when the effect was planted in one ([`Scenario::region`];
    /// its `region:<name>` row as regular `lra --region` writes it, with the
    /// region's truths), then each link community the run reads
    /// ([`super::SimCommunities`]) and each receiver cell type it names
    /// ([`super::SimCellTypes`]).
    pub strata: Vec<StratumRead>,
    /// The link communities the run's effects are planted in, the
    /// program's or the receptor's alone, ascending; empty without them or
    /// under neither effect. A stratum's sign and role are lra's: the
    /// program's effect only.
    #[serde(default)]
    pub causal_link_communities: Vec<i64>,
    /// The hidden field the run drew under ([`super::field_sha256`]), when
    /// it was handed one ([`super::SimShared::field`]): a single-scenario
    /// call's sidecar shows by it that every pair faced the call's field.
    pub field_sha256: Option<Box<str>>,
}

/// A run read on one stratum, against the truths of its own arms, as
/// stratified `lra` fits it: the whole tissue; the planted region, its row
/// of the pooled fit summed over the region's receivers, as `lra --region`
/// reads a region; a link community as `--link-community K` reads it (its
/// exposure through K's links, its receivers alone fitted); or a receiver
/// cell type within its stratum (its cells with a contact alone fitted,
/// their exposure through every contact). Every run with an effect planted
/// in groups is read on both kinds the input has, whichever kind the effect
/// was planted in.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct StratumRead {
    /// Which stratum: the whole tissue, the planted region, a link
    /// community or a cell type.
    pub stratum: StratumKey,
    /// The planted effect's sign in it: +1 or −1 where the effect was
    /// planted in it (`--effect-sign-mix`), 0 where not, among the groups of
    /// the kind it was planted in; 0 for every group of the other kind. On
    /// the whole tissue, a planted pair's pooled truth's sign (1 where that
    /// truth is 0 or undefined); on the planted region, +1 (a region's
    /// effect is planted raising the response); 0 on both for a null pair.
    pub sign: f64,
    pub truth: f64,
    pub truth_exposed: f64,
    /// The share of its competent receivers that truly respond to the
    /// planted effect, whichever kind of group it was planted in: 0 for a
    /// stratum the effect never reaches, and for every stratum of a null
    /// run (no effect drawn, so no receiver responds to one).
    pub reached_share: f64,
    /// The row regular stratified `lra` writes for the stratum
    /// ([`crate::lr_activity::ligand_effect::estimate::stratum_row`]): every
    /// method it reports (lra's estimators, the sensitivity fits on the
    /// whole tissue, the field methods) and its tile-jackknife record, its
    /// local fdr filled when the table is written.
    pub row: EffectRow,
}

/// A stratum a run is read on, as stratified `lra` keys it.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum StratumKey {
    Whole,
    /// The region the effect was planted in, by its code
    /// ([`Scenario::region`]).
    PlantedRegion(u32),
    LinkCommunity(i64),
    /// A receiver cell type, by its code.
    CellType(i64),
}

impl StratumKey {
    /// The kind of group it is; `None` for the whole tissue and the planted
    /// region, which are read on their own lines, not pooled by role.
    pub fn kind(self) -> Option<GroupKind> {
        match self {
            Self::Whole | Self::PlantedRegion(_) => None,
            Self::LinkCommunity(_) => Some(GroupKind::LinkCommunity),
            Self::CellType(_) => Some(GroupKind::CellType),
        }
    }
}

/// What a group read measures, by where the planted effect truly went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupRole {
    /// Planted in it, reached, and identifiable ([`StratumRead::causal`]).
    Causal,
    /// Not causal, but some of its receivers respond: a cell type
    /// overlapping a causal community, a community sharing receivers with a
    /// causal one, or a group planted in and reached whose truth is not
    /// identifiable (zero, undefined, or flipped from the planted sign).
    Reached,
    /// None of its receivers respond, planted in it or not.
    Untouched,
}

impl GroupRole {
    pub const ALL: [Self; 3] = [Self::Causal, Self::Reached, Self::Untouched];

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

    /// A run's reads on groups of this kind, in the run's order.
    pub fn reads(self, r: &SimRow) -> impl Iterator<Item = &StratumRead> {
        (r.strata.iter()).filter(move |s| s.stratum.kind() == Some(self))
    }
}

impl StratumRead {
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
    /// the arms the estimator sees in the group, is defined, nonzero and of
    /// the planted sign, so an unbiased estimator centres away from zero on
    /// the side planted (heavy misclassification can flip a group's truth). A group planted in but not
    /// so reads as reached or untouched ([`GroupRole`]).
    pub fn causal(&self) -> bool {
        self.sign != 0.0
            && self.reached_share > 0.0
            && self.truth.is_finite()
            && self.truth != 0.0
            && self.truth.signum() == self.sign.signum()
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
        let e = self.estimate();
        e.theta.is_finite() && e.se.is_finite()
    }

    /// The run read on the whole tissue: the pooled row and its truths.
    pub fn whole(&self) -> &StratumRead {
        self.strata
            .iter()
            .find(|s| s.stratum == StratumKey::Whole)
            .expect("a simulate row holds its whole-tissue read")
    }

    /// The run read on the planted region's row, with that region's truths;
    /// `None` when the effect was not planted in a region.
    pub fn planted_region(&self) -> Option<&StratumRead> {
        self.strata
            .iter()
            .find(|s| matches!(s.stratum, StratumKey::PlantedRegion(_)))
    }

    /// What the estimate targets: the realized effect contrasted between the
    /// arms the estimator sees, under its arm weights, at each threshold, and
    /// averaged over thresholds by the estimate's own weights.
    pub fn truth(&self) -> f64 {
        self.whole().truth
    }

    /// Mean effect among the truly exposed competent receivers, without the
    /// estimator. Below `truth`, it shows what misclassified exposure costs;
    /// above it, what leaning to high thresholds adds.
    pub fn truth_exposed(&self) -> f64 {
        self.whole().truth_exposed
    }

    /// The doubly robust competent effect (`effect_dr`) on the whole
    /// tissue's line.
    pub fn estimate(&self) -> Estimate {
        self.whole().row.effects.competent
    }

    pub fn marginal_cor(&self) -> Estimate {
        self.whole().row.marginal_cor
    }

    pub fn unadj(&self) -> Estimate {
        self.whole().row.effects.unadj
    }

    pub fn ipw(&self) -> Estimate {
        self.whole().row.effects.ipw
    }

    /// The outcome regression alone, its SE from the tile jackknife
    /// ([`crate::lr_activity::ligand_effect::jackknife::EstimatorJackknife`]).
    pub fn outcome(&self) -> Estimate {
        self.whole().row.effects.outcome
    }

    pub fn incompetent(&self) -> Estimate {
        self.whole().row.effects.incompetent
    }

    /// The competent-receiver estimate under the partial adjustments:
    /// section only, plus the spatial smooth, plus cell identity.
    pub fn steps(&self) -> [Estimate; 3] {
        self.whole().row.effects.steps
    }

    /// The competent effect minus the receptor-negative one.
    pub fn contrast(&self) -> Estimate {
        self.whole().row.effects.effect
    }
}
