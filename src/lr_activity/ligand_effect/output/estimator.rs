//! Which estimate of a pair's competent effect a reader reads: the one
//! choice the run summary, `run_lra` and the viewer share.

use crate::lr_activity::ligand_effect::effects::ScopeEffects;
use crate::lr_activity::ligand_effect::inference::Estimate;

/// Which estimate of a pair's competent effect is read: doubly robust
/// (`effect_dr`) or one of its two parts. lra reports them side by side,
/// none above another, and the reader chooses. [`Estimator::default`] is
/// only what a list shows and sorts by, and the run summary and `run_lra`
/// rank by, when the reader has chosen none; each says which it reads.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    clap::ValueEnum,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Estimator {
    /// Doubly robust (augmented overlap weighting): consistent if either
    /// the outcome model or the propensity is right.
    Dr,
    /// The outcome regression alone, averaged under the overlap weights:
    /// consistent if the outcome model is right. What a reader who chooses
    /// none sees first.
    #[default]
    Outcome,
    /// Overlap weights alone, no outcome model (`effect_ipw`, despite its
    /// name the Hájek overlap-weighted contrast, not inverse-probability
    /// weighting): consistent if the propensity is right.
    Ipw,
}

impl Estimator {
    /// How a plot names this estimate.
    #[cfg(feature = "view")]
    pub fn name(self) -> &'static str {
        match self {
            Estimator::Dr => "doubly robust",
            Estimator::Outcome => "outcome model",
            Estimator::Ipw => "weighted (IPW)",
        }
    }

    /// The table's column of this estimate (`effect_dr`, ...).
    pub fn column(self) -> &'static str {
        match self {
            Estimator::Dr => "effect_dr",
            Estimator::Outcome => "effect_outcome",
            Estimator::Ipw => "effect_ipw",
        }
    }

    /// This estimate of a line's competent effect.
    pub fn of(self, effects: &ScopeEffects) -> Estimate {
        match self {
            Estimator::Dr => effects.competent,
            Estimator::Outcome => effects.outcome,
            Estimator::Ipw => effects.ipw,
        }
    }
}
