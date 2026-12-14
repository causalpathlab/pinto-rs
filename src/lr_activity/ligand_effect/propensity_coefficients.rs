//! `--propensity-coefficients`: the coefficients of every ligand's
//! propensity of exposure on the full design, written beside the table
//! (`{table}.propensity.parquet`, [`super::output::write_propensity`]) so
//! a reader can see how much each confounder group enters it.
//!
//! A ligand's propensity is fitted at each exposure threshold its pairs read
//! ([`super::ligand_propensities`]), once per fold on the other folds'
//! receivers, a logistic ridge on the design (its columns standardized over
//! the tissue's receivers, the intercept left as is) and the ligand's own
//! columns (standardized over the same rows, [`super::fits::ligand_cols`]).
//! Its coefficients are on that standardized scale, so each is the change in
//! log-odds of exposure per standard deviation of its column, given the
//! others; the ridge shrinks every one but the intercept. Only the full
//! design's fits are kept, not an adjustment step's.

use super::confounders::Group;
use super::fits::LigandShare;
use serde::{Deserialize, Serialize};

/// Each column of a propensity fit on a design of `groups` and the
/// ligand's `own` columns ([`super::fits::ligand_col_names`]): its group's
/// name and its index within the group.
pub fn columns(groups: &[Group], own: &[(&str, usize)]) -> Vec<(Box<str>, usize)> {
    let design = groups
        .iter()
        .flat_map(|g| (0..g.cols.len()).map(|i| (g.name.as_str().into(), i)));
    let own = own.iter().map(|&(name, i)| (name.into(), i));
    design.chain(own).collect()
}

/// One fold's propensity fit of a ligand at an exposure threshold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PropensityFit {
    pub ligand: Box<str>,
    pub tau: f64,
    /// Whether `tau` is the threshold one of the ligand's pairs reads its
    /// effect at, rather than only a point of its threshold-response curve.
    pub own_threshold: bool,
    pub fold: usize,
    /// In the order of [`PropensityCoefficients::columns`].
    pub coef: Vec<f64>,
}

/// A run's propensity fits, and what each coefficient is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PropensityCoefficients {
    /// Each coefficient's group and index within it ([`columns`]).
    pub columns: Vec<(Box<str>, usize)>,
    pub fits: Vec<PropensityFit>,
}

impl PropensityCoefficients {
    pub fn new(columns: Vec<(Box<str>, usize)>) -> Self {
        Self {
            columns,
            fits: Vec::new(),
        }
    }

    /// Add `share`'s fits on the full design, of the ligand `ligand`: every
    /// fold that holds receivers out, at every threshold.
    pub fn add(&mut self, ligand: &str, share: &LigandShare) -> anyhow::Result<()> {
        for (tau, own_threshold, p) in share.full_design_fits() {
            for (fold, coef) in p.coef.iter().enumerate() {
                let Some(coef) = coef else { continue };
                anyhow::ensure!(
                    coef.len() == self.columns.len(),
                    "{ligand}: a propensity of {} coefficients, its columns {}",
                    coef.len(),
                    self.columns.len()
                );
                self.fits.push(PropensityFit {
                    ligand: ligand.into(),
                    tau,
                    own_threshold,
                    fold,
                    coef: coef.as_slice().to_vec(),
                });
            }
        }
        Ok(())
    }

    /// The fits sorted by ligand, threshold and fold, a fit made more than
    /// once (a ligand whose pairs went to two shards) kept once, at one of
    /// its pairs' own thresholds where either made it so.
    pub fn settled(mut self) -> Self {
        self.fits.sort_by(|a, b| {
            (a.ligand.cmp(&b.ligand))
                .then(a.tau.total_cmp(&b.tau))
                .then(a.fold.cmp(&b.fold))
        });
        self.fits.dedup_by(|later, kept| {
            let same = (&later.ligand, later.tau.to_bits(), later.fold)
                == (&kept.ligand, kept.tau.to_bits(), kept.fold);
            if same {
                kept.own_threshold |= later.own_threshold;
            }
            same
        });
        self
    }

    /// The shards' fits as one run's, in order ([`Self::settled`]); refused
    /// when there are none, or the shards name their columns otherwise.
    pub fn merge(parts: Vec<Self>) -> anyhow::Result<Self> {
        let mut parts = parts.into_iter();
        let mut out = parts
            .next()
            .ok_or_else(|| anyhow::anyhow!("no shard kept its propensity coefficients"))?;
        for p in parts {
            anyhow::ensure!(
                p.columns == out.columns,
                "the shards' propensities have other columns"
            );
            out.fits.extend(p.fits);
        }
        Ok(out.settled())
    }
}
