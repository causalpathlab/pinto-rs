//! The nuisance fits at one exposure threshold, shared by every estimand read there.

use super::crossfit::{CrossFit, DesignView};
use super::dose::Exposure;
use super::inference::Estimate;
use super::options::EffectOpts;
use super::overlap::{overlap_terms_with, propensity, OverlapTerms, PairInputs, Propensity};
use super::propensity_influence::PropensityInfluence;
use super::regression::standardize;
use super::response::Response;
use super::timing;
use super::tissue::Tissue;
use crate::util::common::HashMap;
use std::sync::{Arc, Mutex};

/// The rows an effect is estimated on: the tissue's receivers, with the rows
/// inside each scope, pooled first ([`Tissue::scopes`]).
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub design: &'a super::crossfit::Design,
    pub steps: &'a [super::tissue::AdjustmentStep],
    pub cf: &'a super::crossfit::CrossFit,
    pub scope_rows: &'a [Vec<u32>],
    /// The ligand's shared base propensities on these rows, when its pairs
    /// share them ([`LigandShare`]).
    pub share: Option<&'a LigandShare>,
    /// Per scope, the tiles its jackknife replicates delete
    /// ([`super::jackknife::scope_tiles`]); `None` reads no replicates.
    pub jackknife: Option<&'a [Vec<u32>]>,
    /// The outcome model's per-type effect modifiers
    /// ([`super::tissue::Tissue::type_modifiers`]); empty for none.
    pub type_modifiers: &'a [Vec<f64>],
}

impl<'a> Rows<'a> {
    pub fn cells(tissue: &'a Tissue) -> Self {
        Self {
            design: &tissue.design,
            steps: &tissue.steps,
            cf: &tissue.cf,
            scope_rows: &tissue.scope_rows,
            share: None,
            jackknife: None,
            type_modifiers: &tissue.type_modifiers,
        }
    }

    /// The same rows with the pooled scope alone.
    #[cfg(test)]
    pub fn pooled(self) -> Self {
        Self {
            scope_rows: &self.scope_rows[..1],
            ..self
        }
    }

    /// The same rows, the propensities taken from the ligand's `share`.
    pub fn shared(self, share: &'a LigandShare) -> Self {
        Self {
            share: Some(share),
            ..self
        }
    }
}

/// Which fit of a pair: the main one, or the main one without the
/// response-side bleed columns (spillover, bleed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Main,
    NoSpill,
    /// The main fit with its outcome model's tile influence
    /// ([`super::overlap::OutcomeInfluence`]), for the jackknife.
    Jackknifed,
}

/// Whether the competent ones (`level`) among the rows `inside` leave both arms
/// of `t` at `min_arm`: the counts the arm guard reads of the subset
/// ([`super::overlap::subset_estimate`]). Every other scope is a subset of the
/// pooled one, so neither of its arms is larger.
pub(super) fn arms_open(inside: &[u32], t: &[bool], level: &[bool], opts: &EffectOpts) -> bool {
    let competent = inside.iter().filter(|&&i| level[i as usize]);
    let (n, treated) = competent.fold((0, 0), |(n, x), &i| (n + 1, x + t[i as usize] as usize));
    !opts.thin_arm(n, treated)
}

/// What the guard reports of a subset it rejects for a thin arm, without
/// the fit: not estimable with the subset's counts, and zero cluster sums.
pub(super) fn thin_subset(t: &[bool], rows: &[u32], cf: &CrossFit) -> (Estimate, Vec<f64>) {
    let treated = rows.iter().filter(|&&i| t[i as usize]).count();
    (
        Estimate::nan(rows.len(), treated),
        vec![0.0; cf.n_clusters()],
    )
}

/// Which of a threshold's fits serve a subset with both arms at `min_arm`
/// ([`super::options::thin_arm`]) on the pooled rows. The main fit is read for
/// the effect in competent receivers, at the middle competence threshold: a
/// pair resting on a looser threshold alone has no estimate, whatever those
/// thresholds show. The no-spill, step and curve fits read the same
/// subset.
///
/// A fit not read is skipped, propensity and all, and its estimands are what
/// the guard would make of them, not estimable with their counts
/// ([`thin_subset`]): the skip is the guard read before the fit, not a second
/// rule.
#[derive(Clone, Copy, Debug)]
pub struct Reads {
    pub competent: bool,
}

impl Reads {
    pub fn of(rows: Rows<'_>, x: &Exposure, levels: &[Vec<bool>], opts: &EffectOpts) -> Self {
        let pooled = &rows.scope_rows[0];
        let competent = levels
            .get(levels.len() / 2)
            .is_some_and(|c| arms_open(pooled, &x.t, c, opts));
        Self { competent }
    }

    /// Whether the fits serving the competent subsets run: they serve one,
    /// or [`super::options::EffectOpts::fit_thin`] runs them anyway.
    pub(super) fn runs(self, fit_thin: bool) -> bool {
        self.competent || fit_thin
    }
}

/// One threshold's exposure side as its fits read it, built once and shared by
/// every fit at it: the competence indicators (raw, the outcome
/// model's effect modifiers), the pair columns both models carry
/// (standardized: own ligand, niche, every competence indicator), which fits
/// serve a subset ([`Reads`]), and the cross-fitted propensities
/// ([`propensity`]) of the main fit and, with [`ThresholdFits::with_steps`],
/// of each adjustment step: the ligand's, which serve every program
/// weighting and the no-spill fit ([`fit_main`]).
pub struct ThresholdFits<'a> {
    pub exposure: &'a Exposure,
    /// Competence at each threshold, per row.
    pub levels: &'a [Vec<bool>],
    pub reads: Reads,
    /// [`super::options::EffectOpts::fit_thin`]: run the fits [`Reads`] would skip.
    force: bool,
    modifiers: Vec<Vec<f64>>,
    /// The pair columns of both models that depend on the ligand alone
    /// (own ligand, niche), standardized: what a shared base carries.
    ligand_cols: Vec<Vec<f64>>,
    /// The receptor's pair columns (every competence indicator),
    /// standardized: outcome-model columns.
    receptor_cols: Vec<Vec<f64>>,
    main: Option<Arc<Propensity>>,
    /// Each adjustment step's propensity, when asked for and the competent
    /// effect is read.
    steps: Option<Vec<Arc<Propensity>>>,
}

/// A base fit's key: its exposure threshold (as bits) and its adjustment
/// step, `None` for the main fit.
type BaseKey = (u64, Option<usize>);

/// One ligand's propensities on the design and its own columns (own ligand,
/// niche), per exposure threshold and adjustment step: the propensity of
/// every pair of the ligand, which reads the ligand's exposure side alone.
/// They are fitted together with the other ligands' of the stratum before
/// the pairs run ([`LigandShare::insert`], [`super::batched_propensity`]),
/// and a threshold none asked for is fitted on first use.
///
///
/// Valid for one ligand on one set of rows (design and folds) and one
/// [`EffectOpts`]: a share is made per ligand and dropped with it. A
/// ligand's pairs run one after another, so a share has one writer and
/// holds its lock through a fit.
#[derive(Default)]
pub struct LigandShare {
    fits: Mutex<HashMap<BaseKey, Arc<Propensity>>>,
    /// The thresholds the ligand's pairs read their effects at, as bits.
    own_thresholds: Vec<u64>,
    /// Base propensities fitted, reuses not counted: the map alone would not
    /// show a base fitted twice.
    #[cfg(test)]
    fitted: std::sync::atomic::AtomicUsize,
}

impl LigandShare {
    /// How many base propensities have been fitted.
    #[cfg(test)]
    pub fn fits(&self) -> usize {
        self.fitted.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A share whose pairs read their effects at `taus`.
    pub fn with_own_thresholds(taus: impl IntoIterator<Item = f64>) -> Self {
        Self {
            own_thresholds: taus.into_iter().map(f64::to_bits).collect(),
            ..Self::default()
        }
    }

    /// Every propensity on the full design so far: its threshold, whether
    /// a pair reads its effect there, and the fit.
    pub fn full_design_fits(&self) -> Vec<(f64, bool, Arc<Propensity>)> {
        let fits = self.fits.lock().expect("a share is not poisoned");
        fits.iter()
            .filter(|((_, step), _)| step.is_none())
            .map(|(&(tau, _), p)| {
                (
                    f64::from_bits(tau),
                    self.own_thresholds.contains(&tau),
                    p.clone(),
                )
            })
            .collect()
    }

    /// Give the share its propensity at threshold `tau` of `step`, fitted
    /// beforehand.
    pub fn insert(&self, tau: f64, step: Option<usize>, p: Propensity) {
        let mut fits = self.fits.lock().expect("a share is not poisoned");
        fits.insert((tau.to_bits(), step), Arc::new(p));
    }

    /// The base propensity at threshold `tau` of `step` (the main fit when
    /// `None`), fitted by `fit` on first use when the ligand's pre-fit did
    /// not cover it.
    fn base(
        &self,
        tau: f64,
        step: Option<usize>,
        fit: impl FnOnce() -> anyhow::Result<Propensity>,
    ) -> anyhow::Result<Arc<Propensity>> {
        let mut fits = self.fits.lock().expect("a share is not poisoned");
        if let Some(p) = fits.get(&(tau.to_bits(), step)) {
            return Ok(p.clone());
        }
        super::timing::first_use();
        let p = Arc::new(fit()?);
        #[cfg(test)]
        self.fitted
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        fits.insert((tau.to_bits(), step), p.clone());
        Ok(p)
    }
}

/// The pair's propensity on `design`: its ligand's, on the design and the
/// `ligand` columns, from the `share` at `tau` when there is one, else fitted
/// here.
fn pair_propensity(
    design: DesignView<'_>,
    cf: &CrossFit,
    t: &[bool],
    ligand: &[&[f64]],
    opts: &EffectOpts,
    share: Option<(&LigandShare, f64, Option<usize>)>,
) -> anyhow::Result<Arc<Propensity>> {
    let fit = || propensity(design, cf, t, ligand, &opts.nuisance);
    match share {
        Some((share, tau, step)) => share.base(tau, step, fit),
        None => Ok(Arc::new(fit()?)),
    }
}

/// How many own columns a ligand has on `tissue` ([`ligand_cols`]): own
/// ligand and niche, and, under a stratum whose exposure contacts' count
/// differs from the design's, that count, log and linear.
pub(super) fn ligand_col_count(tissue: &Tissue) -> usize {
    ligand_col_names(tissue).len()
}

/// Each of a ligand's own propensity columns on `tissue`, in
/// [`ligand_cols`]' order: its name and its index under that name.
pub(super) fn ligand_col_names(tissue: &Tissue) -> Vec<(&'static str, usize)> {
    let mut names = vec![("own ligand", 0), ("ligand niche", 0)];
    if super::dose::counts_stratum_contacts(tissue.community.as_ref()) {
        names.extend(
            (0..super::confounders::CONTACT_COUNT_COLS).map(|i| ("stratum contact count", i)),
        );
    }
    names
}

/// A ligand's own propensity columns at `exposure`: own ligand and niche,
/// and the stratum's contact count where it differs from the design's
/// ([`Exposure::stratum_contact_count`]: a link community, or a sender →
/// receiver type stratum; log and linear, as the design counts the
/// tissue's), standardized. Being own columns, such a count enters every
/// adjustment step's propensity, where the design's, a group after depth,
/// enters the full fit's alone: the `section`, `spatial` and `identity`
/// steps of those strata adjust for their contact count, the tissue's and
/// a receiving type's over every sender do not. What its share's
/// propensities are fitted on ([`super::ligand_propensities`]), and what a
/// pair reads them with.
pub(super) fn ligand_cols(exposure: &Exposure) -> Vec<Vec<f64>> {
    let mut cols = vec![standardize(&exposure.own), standardize(&exposure.niche)];
    if let Some(basis) = &exposure.stratum_contact_count {
        cols.extend(basis.iter().map(|c| standardize(c)));
    }
    cols
}

/// Columns as slices.
fn slices(cols: &[Vec<f64>]) -> Vec<&[f64]> {
    cols.iter().map(|c| c.as_slice()).collect()
}

pub(super) fn indicator(v: &[bool]) -> Vec<f64> {
    v.iter().map(|&b| b as u8 as f64).collect()
}

impl<'a> ThresholdFits<'a> {
    /// The columns and the main fit's propensity on `rows`: the ligand's,
    /// from its share when `rows` carries one.
    pub fn new(
        rows: Rows<'a>,
        exposure: &'a Exposure,
        levels: &'a [Vec<bool>],
        opts: &EffectOpts,
    ) -> anyhow::Result<Self> {
        let mut modifiers: Vec<Vec<f64>> = levels.iter().map(|c| indicator(c)).collect();
        let ligand_cols = ligand_cols(exposure);
        let receptor_cols = modifiers.iter().map(|c| standardize(c)).collect();
        // each receiver type's own effect beside competence's
        modifiers.extend(rows.type_modifiers.iter().cloned());
        let mut fits = Self {
            exposure,
            levels,
            reads: Reads::of(rows, exposure, levels, opts),
            force: opts.fit_thin,
            modifiers,
            ligand_cols,
            receptor_cols,
            main: None,
            steps: None,
        };
        if fits.runs_competent() {
            let main = pair_propensity(
                rows.design.view(),
                rows.cf,
                &exposure.t,
                &slices(&fits.ligand_cols),
                opts,
                rows.share.map(|s| (s, exposure.tau, None)),
            )?;
            fits.main = Some(main);
        }
        Ok(fits)
    }

    /// Also, when `steps`, each adjustment step's propensity: what
    /// [`super::effects::effects_on`] needs.
    pub fn with_steps(
        mut self,
        rows: Rows<'_>,
        steps: bool,
        opts: &EffectOpts,
    ) -> anyhow::Result<Self> {
        let x = self.exposure;
        self.steps = if steps && self.runs_competent() {
            let ligand = slices(&self.ligand_cols);
            let share = rows.share;
            Some(timing::time(timing::STEPS, || {
                rows.steps
                    .iter()
                    .enumerate()
                    .map(|(k, s)| {
                        let view = s.design.view(rows.design);
                        let share = share.map(|sh| (sh, x.tau, Some(k)));
                        pair_propensity(view, rows.cf, &x.t, &ligand, opts, share)
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })?)
        } else {
            None
        };
        Ok(self)
    }

    /// Whether the fits serving the competent subsets run.
    pub(super) fn runs_competent(&self) -> bool {
        self.reads.runs(self.force)
    }

    /// The main fit's propensity, or adjustment step `step`'s when given;
    /// an error when it was not fitted: a step's before
    /// [`ThresholdFits::with_steps`], or a fit skipped as hopeless.
    fn propensity(&self, step: Option<usize>) -> anyhow::Result<&Propensity> {
        let e = match step {
            Some(s) => self.steps.as_ref().and_then(|v| v.get(s)).map(|p| &**p),
            None => self.main.as_deref(),
        };
        e.ok_or_else(|| anyhow::anyhow!("the propensity (step {step:?}) is not fitted"))
    }

    /// The main propensity's infinitesimal jackknife on `design` and `cf`
    /// (those it was fitted on, ridge `lambda`), built the first time a pair
    /// asks and then shared by every pair of the ligand; it reads the
    /// ligand's own columns ([`Self::ligand_columns`]).
    pub(super) fn propensity_influence(
        &self,
        design: DesignView<'_>,
        cf: &CrossFit,
        lambda: f64,
    ) -> anyhow::Result<&PropensityInfluence> {
        let prop = self.propensity(None)?;
        let built = prop.influence.get_or_init(|| {
            timing::time(timing::INFLUENCE, || {
                let cols = self.ligand_columns();
                let inputs = (&self.exposure.t[..], &cols[..]);
                PropensityInfluence::new(design, cf, inputs, &prop.coef, lambda)
                    .map_err(|e| format!("{e:#}"))
            })
        });
        built.as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// The ligand's own propensity columns ([`ligand_cols`]).
    pub(super) fn ligand_columns(&self) -> Vec<&[f64]> {
        slices(&self.ligand_cols)
    }
}

/// The pair's own columns the outcome model carries beside the design:
/// its ligand's and its receptor's ([`fit_main`]'s `extra` but spillover
/// and bleed).
#[cfg(feature = "view")]
pub(super) fn pair_columns<'f>(fits: &'f ThresholdFits<'_>) -> Vec<&'f [f64]> {
    slices(&fits.ligand_cols)
        .into_iter()
        .chain(slices(&fits.receptor_cols))
        .collect()
}

/// One cross-fitted fit of a pair on `design`, every competence threshold
/// at once, with its propensity from `fits` ([`ThresholdFits`]): the main one,
/// or adjustment step `step`'s; an error when that one is not fitted.
///
/// The thresholds give nested indicators `C_c`. One outcome model carries
/// every `C_c` and every `T · C_c`. The competent effect at threshold `c` is then the subset estimate over the receivers
/// competent at `c`. Each single-threshold model is nested in this one, so
/// each `m_t` stays correctly specified wherever its own was; what changes
/// is one fit instead of one per competence threshold.
///
/// The propensity is the ligand's, on the design, own ligand and niche
/// ([`LigandShare`]). The outcome model carries those and the pair's own
/// columns: every competence indicator, and spillover and bleed (not under
/// [`Fit::NoSpill`]), read off the response.
pub fn fit_main(
    design: DesignView<'_>,
    cf: &CrossFit,
    fits: &ThresholdFits<'_>,
    r: &Response,
    kind: Fit,
    step: Option<usize>,
    opts: &EffectOpts,
) -> anyhow::Result<OverlapTerms> {
    let x = fits.exposure;
    let t = &x.t;
    let (ligand, receptor) = (slices(&fits.ligand_cols), slices(&fits.receptor_cols));
    let modifiers = slices(&fits.modifiers);
    // Spillover and bleed in the outcome model.
    let added: Vec<&[f64]> = match kind {
        Fit::NoSpill => Vec::new(),
        Fit::Main | Fit::Jackknifed => vec![&r.spill, &r.bleed],
    };
    let e = &fits.propensity(step)?.e;
    let extra: Vec<&[f64]> = ligand.into_iter().chain(receptor).chain(added).collect();
    let inputs = PairInputs {
        t,
        y: &r.y,
        extra: &extra,
        modifiers: &modifiers,
    };
    let influence = kind == Fit::Jackknifed;
    overlap_terms_with(design, cf, &inputs, e, &opts.nuisance, influence)
}
