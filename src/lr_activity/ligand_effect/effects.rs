//! Every estimand read from the fits at one threshold, and their combination
//! across competence and weightings.

use super::association::arm_contrast;
use super::averaging::AbfSummary;
use super::crossfit::{CrossFit, DesignView};
use super::fits::{arms_open, fit_main, thin_subset, Fit, Rows, ThresholdFits};
use super::inference::jackknife_sd;
use super::inference::Estimate;
use super::jackknife::{slot, Replicates};
use super::options::EffectOpts;
use super::overlap::{difference, outcome_estimate, subset_estimate, OverlapTerms};
use super::propensity_influence::PropensityInfluence;
use super::response::Response;
use super::timing;
use nalgebra::DMatrix;

/// Every estimand in one scope.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct ScopeEffects {
    /// The contrast (`effect_dr_contrast`): doubly robust competent effect
    /// − incompetent effect, between cell types as much as receptor states
    /// (see [`super::estimate`]).
    pub effect: Estimate,
    /// The competent effect, doubly robust (`effect_dr`, augmented overlap
    /// weighting): consistent if either the outcome model or the propensity
    /// is right. The estimate the other fitted ones are read beside: the
    /// guard decides on it, and `ipw` and `outcome` are read only where it
    /// passes.
    pub competent: Estimate,
    /// The unadjusted difference: over the competent receivers `C`, the mean
    /// response of the exposed minus the mean response of the unexposed,
    ///
    /// `Σ_{i∈C, T_i=1} y_i / n_1 − Σ_{i∈C, T_i=0} y_i / n_0`,
    ///
    /// every receiver weighted 1 ([`arm_contrast`] with unit weights). Nothing
    /// is adjusted for: no cell type, space, depth or bleed covariates, no
    /// weights and no outcome model. Its SE is its delete-one-tile jackknife
    /// SE ([`super::jackknife::EstimatorJackknife`]), read whether or not the
    /// fits ran, and like every estimator it is averaged over exposure
    /// thresholds. An analysis (one threshold, competence level and
    /// weighting) with an arm inside a single tile has no SE and enters no
    /// average ([`super::inference::usable`]); a line where every analysis
    /// has one reports no estimate, and says so in `warnings`. It is the
    /// answer a comparison without adjustment would give, the reference the
    /// adjusted estimates are read against.
    pub unadj: Estimate,
    /// The competent effect by overlap weights alone, no outcome model
    /// (`effect_ipw`, [`arm_contrast`] with each receiver's own arm's
    /// overlap weight, `1 − e` exposed and `e` unexposed): the Hájek
    /// (arm-normalized) overlap-weighted contrast of Li, Morgan &
    /// Zaslavsky (2018, JASA 113:390), which targets the overlap population
    /// (ATO) as `effect_dr` does; despite its name not inverse-probability
    /// weighting (`1/e`, `1/(1 − e)`, the whole population). Consistent if
    /// the propensity is right. With its delete-one-tile jackknife SE; an
    /// analysis with an arm inside a single tile enters no average, and a
    /// line where every analysis has one reports no estimate, as for
    /// `effect_unadj`.
    pub ipw: Estimate,
    /// The competent effect by the outcome regression alone
    /// (`effect_outcome`, [`outcome_estimate`]): `m₁ − m₀` averaged under
    /// the overlap weights, no residual correction; consistent if the
    /// outcome model is right.
    pub outcome: Estimate,
    pub incompetent: Estimate,
    /// The competent effect in this scope minus that on every other
    /// competent receiver, from the same fit: whether the effect is the
    /// scope's own (a section's, a region's) rather than the tissue's. NaN
    /// on the pooled scope, which has no rest. Tiles never cross sections,
    /// so for a section the two parts share no cluster; a region's rows
    /// may share tiles with the rest, which the clustered variance of the
    /// difference counts.
    pub versus_rest: Estimate,
    /// The competent effect under the section, spatial and identity steps
    /// (pooled only; NaN elsewhere).
    pub steps: [Estimate; 3],
    /// The competent effect without the neighbour-response and bleed covariates (pooled
    /// only; NaN elsewhere).
    pub nospill: Estimate,
    /// The evidence behind the average of `competent` over thresholds
    /// ([`super::averaging::abf_average`]).
    pub abf: AbfSummary,
}

impl ScopeEffects {
    /// No estimate of anything: a scope whose fit failed, as `lra` reports a
    /// pair it cannot fit.
    pub fn none() -> Self {
        let nan = Estimate::nan(0, 0);
        Self {
            effect: nan,
            competent: nan,
            unadj: nan,
            ipw: nan,
            outcome: nan,
            incompetent: nan,
            versus_rest: nan,
            steps: [nan; 3],
            nospill: nan,
            abf: AbfSummary::NONE,
        }
    }

    /// Several analyzes of one scope combined estimand by estimand with
    /// `f`.
    pub fn zip_with(parts: &[ScopeEffects], f: impl Fn(&[Estimate]) -> Estimate) -> Self {
        let pick = |g: &dyn Fn(&ScopeEffects) -> Estimate| -> Estimate {
            f(&parts.iter().map(g).collect::<Vec<_>>())
        };
        Self {
            effect: pick(&|e| e.effect),
            competent: pick(&|e| e.competent),
            unadj: pick(&|e| e.unadj),
            ipw: pick(&|e| e.ipw),
            outcome: pick(&|e| e.outcome),
            incompetent: pick(&|e| e.incompetent),
            versus_rest: pick(&|e| e.versus_rest),
            steps: [
                pick(&|e| e.steps[0]),
                pick(&|e| e.steps[1]),
                pick(&|e| e.steps[2]),
            ],
            nospill: pick(&|e| e.nospill),
            abf: AbfSummary::NONE,
        }
    }
}

/// One competence threshold's estimands per scope, and the cluster sums of
/// its pooled competent effect's linearization ψ (zeros when not estimable).
pub struct LevelEffects {
    pub scopes: Vec<ScopeEffects>,
    pub pooled_sums: Vec<f64>,
    /// Each scope's tile-jackknife replicates; empty without
    /// [`Rows::jackknife`].
    pub replicates: Vec<Replicates>,
}

/// [`effects_on`]'s result: per competence threshold, and the main fit's
/// weight of each row's own arm (empty when the main fit was skipped).
pub struct Effects {
    pub levels: Vec<LevelEffects>,
    pub arm_weight: Vec<f64>,
}

/// Which sensitivity fits [`effects_on`] runs beside the main fit; each
/// serves the pooled scope alone, and an estimand left out is NaN, which the
/// average then leaves out.
#[derive(Clone, Copy, Debug)]
pub struct Sensitivity {
    /// The fit without the response-side bleed covariates.
    pub nospill: bool,
    /// The nested adjustment-step fits (section, spatial, identity).
    pub steps: bool,
}

impl Sensitivity {
    pub const ALL: Self = Self {
        nospill: true,
        steps: true,
    };
    pub const NONE: Self = Self {
        nospill: false,
        steps: false,
    };
}

/// The estimands on `rows` for each competence threshold
/// ([`super::fits::ThresholdFits::levels`]) and each scope of `rows`, from one
/// fit per adjustment set ([`super::fits::fit_main`]) of the response `r`;
/// `fits` carries the adjustment steps' propensities
/// ([`super::fits::ThresholdFits::with_steps`]). The sensitivity fits `sens`
/// asks for serve the pooled scope (the first). A fit none of whose subsets has
/// both arms at `min_arm` is skipped ([`super::fits::Reads`]); without the main
/// fit, only the unadjusted difference is read.
pub fn effects_on(
    rows: Rows<'_>,
    fits: &ThresholdFits<'_>,
    r: &Response,
    sens: Sensitivity,
    opts: &EffectOpts,
) -> anyhow::Result<Effects> {
    let terms = ResponseFits::run(rows, fits, r, sens, opts)?;
    let t = &fits.exposure.t;
    // Per scope, whether its competent receivers fill both arms at the
    // middle competence threshold, which decides whether the competent
    // effect is read ([`super::fits::Reads`]).
    let middle = &fits.levels[fits.levels.len() / 2];
    let competent_arms_open: Vec<bool> = rows
        .scope_rows
        .iter()
        .map(|inside| arms_open(inside, t, middle, opts))
        .collect();
    // the propensity's infinitesimal jackknife, where the replicates run
    let influence = match (rows.jackknife, &terms.main) {
        (Some(_), Some(_)) => {
            Some(fits.propensity_influence(rows.design.view(), rows.cf, opts.nuisance.ridge)?)
        }
        _ => None,
    };
    let ligand_columns = fits.ligand_columns();
    let reader = ScopeReader {
        tiles: rows.jackknife,
        propensity: influence.map(|inf| (inf, rows.design.view(), ligand_columns.as_slice())),
        cf: rows.cf,
        t,
        y: &r.y,
        terms: &terms,
        sens,
        opts,
    };
    let levels = fits
        .levels
        .iter()
        .map(|competent| reader.level(rows.scope_rows, competent, &competent_arms_open))
        .collect();
    let arm_weight = match terms.main {
        Some(m) if fits.reads.competent => m.arm_weight,
        _ => Vec::new(),
    };
    Ok(Effects { levels, arm_weight })
}

/// The per-row terms of each fit of one response at one threshold; a fit
/// that was skipped is absent.
struct ResponseFits {
    main: Option<OverlapTerms>,
    nospill: Option<OverlapTerms>,
    steps: Vec<OverlapTerms>,
}

impl ResponseFits {
    /// The main fit where its subset is open, and the sensitivity fits
    /// `sens` asks for where it is.
    fn run(
        rows: Rows<'_>,
        fits: &ThresholdFits<'_>,
        r: &Response,
        sens: Sensitivity,
        opts: &EffectOpts,
    ) -> anyhow::Result<Self> {
        use timing::{time, MAIN, NOSPILL, STEPS};
        let (design, cf) = (rows.design.view(), rows.cf);
        let fit = |run: bool, kind: Fit, d: DesignView<'_>| {
            run.then(|| fit_main(d, cf, fits, r, kind, None, opts))
                .transpose()
        };
        let runs_competent = fits.runs_competent();
        // The outcome model's tile influence, for the jackknife.
        let main_kind = if rows.jackknife.is_some() {
            Fit::Jackknifed
        } else {
            Fit::Main
        };
        let main = time(MAIN, || fit(runs_competent, main_kind, design))?;
        let nospill = time(NOSPILL, || {
            fit(sens.nospill && runs_competent, Fit::NoSpill, design)
        })?;
        let steps = if sens.steps && runs_competent {
            time(STEPS, || {
                rows.steps
                    .iter()
                    .enumerate()
                    .map(|(k, s)| {
                        fit_main(
                            s.design.view(rows.design),
                            cf,
                            fits,
                            r,
                            Fit::Main,
                            Some(k),
                            opts,
                        )
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })?
        } else {
            Vec::new()
        };
        Ok(Self {
            main,
            nospill,
            steps,
        })
    }
}

/// Reads the estimands of one response at one threshold off its fits.
struct ScopeReader<'a> {
    /// Per scope, the tiles its jackknife replicates delete
    /// ([`Rows::jackknife`]).
    tiles: Option<&'a [Vec<u32>]>,
    /// The main propensity's infinitesimal jackknife, the design it was
    /// fitted on and the ligand's own columns, where the replicates run.
    propensity: Option<(&'a PropensityInfluence, DesignView<'a>, &'a [&'a [f64]])>,
    cf: &'a CrossFit,
    t: &'a [bool],
    y: &'a [f64],
    terms: &'a ResponseFits,
    sens: Sensitivity,
    opts: &'a EffectOpts,
}

impl ScopeReader<'_> {
    /// Every scope at the competence level `competent`, each read where
    /// `competent_arms_open` says its competent receivers fill both arms at
    /// the middle competence threshold; the pooled scope is the first, and
    /// its competent effect's cluster sums are kept.
    fn level(
        &self,
        scope_rows: &[Vec<u32>],
        competent: &[bool],
        competent_arms_open: &[bool],
    ) -> LevelEffects {
        let mut pooled_sums = Vec::new();
        let mut replicates = Vec::new();
        let moved = self.propensity_moves(scope_rows, competent);
        let scopes = scope_rows
            .iter()
            .enumerate()
            .map(|(k, inside)| {
                let rest = (k > 0).then(|| Rest {
                    rows: complement(&scope_rows[0], inside),
                    open: competent_arms_open[0],
                });
                let jackknife = self.tiles.map(|t| ScopeJackknife {
                    tiles: t[k].as_slice(),
                    moved: moved.as_ref().map(|m| &m[k]),
                });
                let (effects, sums, reps) = self.scope(
                    inside,
                    competent,
                    competent_arms_open[k],
                    k == 0,
                    rest.as_ref(),
                    jackknife,
                );
                if k == 0 {
                    pooled_sums = sums;
                }
                if let Some(r) = reps {
                    replicates.push(r);
                }
                effects
            })
            .collect();
        LevelEffects {
            scopes,
            pooled_sums,
            replicates,
        }
    }

    /// Every estimand on the rows `inside`, with the cluster sums of the
    /// competent effect and, deleting each of `jackknife`'s tiles, the estimators'
    /// jackknife replicates; `open` says the scope's competent receivers
    /// fill both arms at the middle competence threshold, and the
    /// sensitivity estimands are read on the `pooled` scope alone.
    fn scope(
        &self,
        inside: &[u32],
        competent: &[bool],
        open: bool,
        pooled: bool,
        rest: Option<&Rest>,
        jackknife: Option<ScopeJackknife<'_>>,
    ) -> (ScopeEffects, Vec<f64>, Option<Replicates>) {
        let (comp, incomp): (Vec<u32>, Vec<u32>) =
            inside.iter().partition(|&&i| competent[i as usize]);
        let main = self.terms.main.as_ref();
        let (on_competent, sums) = self.subset(main, open, &comp);
        let (on_incompetent, incompetent_sums) = self.subset(main, open, &incomp);
        let contrast = difference(&on_competent, &sums, &on_incompetent, &incompetent_sums);
        let nan = Estimate::nan(on_competent.n, on_competent.n_treated);
        let others: Option<Vec<u32>> = rest.map(|rest| {
            rest.rows
                .iter()
                .copied()
                .filter(|&i| competent[i as usize])
                .collect()
        });
        let versus_rest = match (rest, &others) {
            (Some(rest), Some(others)) => {
                let (on_rest, rest_sums) = self.subset(main, rest.open, others);
                difference(&on_competent, &sums, &on_rest, &rest_sums)
            }
            _ => nan,
        };
        let unadj = arm_contrast(self.y, self.t, &comp, self.cf, |_| 1.0);
        let (ipw, outcome) = match main {
            Some(m) if on_competent.theta.is_finite() => (
                arm_contrast(self.y, self.t, &comp, self.cf, |i| m.arm_weight[i]),
                outcome_estimate(m, self.t, &comp, self.cf),
            ),
            _ => (nan, nan),
        };
        let (steps, nospill) = if pooled {
            self.sensitivity(open, &comp, nan)
        } else {
            ([nan; 3], nan)
        };
        let mut effects = ScopeEffects {
            effect: contrast,
            competent: on_competent,
            unadj,
            ipw,
            outcome,
            incompetent: on_incompetent,
            versus_rest,
            steps,
            nospill,
            abf: AbfSummary::NONE,
        };
        let reps = jackknife.map(|ScopeJackknife { tiles, moved }| {
            let mut r = self.replicates(&effects, &comp, tiles, moved);
            (r.values[slot::CONTRAST], r.carrying[slot::CONTRAST]) = self.contrast_replicates(
                &effects.effect,
                (&comp, &incomp),
                tiles,
                moved.map(|m| &m[3]),
            );
            if let Some(others) = &others {
                (r.values[slot::VS_REST], r.carrying[slot::VS_REST]) = self.contrast_replicates(
                    &effects.versus_rest,
                    (&comp, others),
                    self.tiles.map_or(&[][..], |t| &t[0]),
                    moved.map(|m| &m[4]),
                );
            }
            r
        });
        if let Some(r) = &reps {
            // The outcome regression's SE at this threshold, which weighs its
            // thresholds, is its own jackknife's: with the fits taken as known
            // it leaves out the coefficients' error.
            (effects.outcome.se, effects.outcome.df) = jackknife_sd(
                &r.values[slot::OUTCOME],
                effects.outcome.theta,
                &r.carrying[slot::OUTCOME],
            );
        }
        (effects, sums, reps)
    }

    /// [`Replicates`] of `e`, the estimates on the competent rows `comp`,
    /// each tile of `tiles` deleted: every estimator a ratio of per-tile
    /// sums, the full sum less the tile's, the fits held; a tile carries
    /// them where it holds a row of `comp`. The outcome regression's
    /// coefficients move by the tile's leave-out solve
    /// ([`super::overlap::OutcomeInfluence`]), and the fitted estimators by
    /// the propensity's (`moved`). The unadjusted difference needs no fit
    /// and is read whether or not the fits ran; the fitted ones are NaN
    /// where the doubly robust effect has no estimate. NaN where a deletion
    /// leaves a
    /// denominator empty.
    fn replicates(
        &self,
        e: &ScopeEffects,
        comp: &[u32],
        tiles: &[u32],
        moved: Option<&[Vec<f64>; 5]>,
    ) -> Replicates {
        let g = tiles.len();
        let fitted = self
            .terms
            .main
            .as_ref()
            .filter(|_| e.competent.theta.is_finite());
        let at = tile_positions(tiles, self.cf);
        // Per tile: Σh, Σnum, Σh(m₁ − m₀), and each arm's weight and
        // weighted response under the overlap weights (the fitted
        // estimators', 0 without the fits) and under weight 1.
        let mut sums = vec![[0.0f64; 11]; g];
        let mut carrying = vec![false; g];
        for &i in comp {
            let i = i as usize;
            let j = at[self.cf.cluster[i] as usize];
            let Some(s) = sums.get_mut(j) else {
                continue;
            };
            carrying[j] = true;
            let y = self.y[i];
            let arm = if self.t[i] { 3 } else { 5 };
            s[arm + 4] += 1.0;
            s[arm + 5] += y;
            if let Some(m) = fitted {
                let w = m.arm_weight[i];
                s[0] += m.h[i];
                s[1] += m.num[i];
                s[2] += m.outcome[i];
                s[arm] += w;
                s[arm + 1] += w * y;
            }
        }
        let total: [f64; 11] = std::array::from_fn(|k| sums.iter().map(|s| s[k]).sum());
        let contrast = |r: &[f64; 11], a: usize| {
            let (w1, w0) = (r[a], r[a + 2]);
            if w1 > 1e-12 && w0 > 1e-12 {
                r[a + 1] / w1 - r[a + 3] / w0
            } else {
                f64::NAN
            }
        };
        let mut values: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(g));
        for s in &sums {
            let r: [f64; 11] = std::array::from_fn(|k| total[k] - s[k]);
            values[slot::UNADJ].push(contrast(&r, 7));
        }
        match fitted {
            Some(m) => {
                let weights = m
                    .influence
                    .as_ref()
                    .map(|inf| inf.weights(&m.h, comp, self.cf));
                let moved_by = |k: usize, j: usize| moved.map_or(0.0, |s| s[k][tiles[j] as usize]);
                for (j, s) in sums.iter().enumerate() {
                    let r: [f64; 11] = std::array::from_fn(|k| total[k] - s[k]);
                    let shift = match (&m.influence, &weights) {
                        (Some(inf), Some(w)) => inf.shift(w, tiles[j]),
                        _ => 0.0,
                    };
                    let ratio = |x: f64| if r[0] > 1e-12 { x / r[0] } else { f64::NAN };
                    values[slot::DR].push(ratio(r[1]) + moved_by(0, j));
                    values[slot::IPW].push(contrast(&r, 3) + moved_by(1, j));
                    values[slot::OUTCOME].push(ratio(r[2] + shift) + moved_by(2, j));
                }
            }
            None => {
                for v in &mut values[slot::DR..slot::UNADJ] {
                    *v = vec![f64::NAN; g];
                }
            }
        }
        Replicates {
            values,
            carrying: std::array::from_fn(|j| match slot::COMPETENT_EFFECT.contains(&j) {
                true => carrying.clone(),
                false => Vec::new(),
            }),
        }
    }

    /// Each scope's tile shifts through the propensity's coefficients
    /// ([`PropensityInfluence`]), all scopes' in one batched read: of its
    /// augmented, overlap-weight and outcome-regression estimates on its
    /// competent rows, and of its contrasts, competent less receptor-negative
    /// and less the rest of the tissue (the pooled scope has none). Each
    /// estimate reads `e` through its rows' terms, so its sensitivity to a
    /// row's linear predictor is `∂θ/∂e · e(1 − e)` ([`Self::ratio_sensitivity`],
    /// [`Self::overlap_weight_sensitivity`]).
    /// `None` without the influence, which comes with the jackknife.
    fn propensity_moves(
        &self,
        scope_rows: &[Vec<u32>],
        competent: &[bool],
    ) -> Option<Vec<[Vec<f64>; 5]>> {
        let (inf, design, cols) = self.propensity?;
        let m = self.terms.main.as_ref()?;
        let n = self.t.len();
        // the scopes in chunks whose sensitivities stay within
        // [`SENSITIVITY_BYTES`], each chunk one read
        let per_chunk = (SENSITIVITY_BYTES / (n * 5 * 4).max(1)).max(1);
        let mut moved = Vec::with_capacity(scope_rows.len());
        for first in (0..scope_rows.len()).step_by(per_chunk) {
            let chunk = per_chunk.min(scope_rows.len() - first);
            let mut a = DMatrix::<f32>::zeros(n, 5 * chunk);
            for (c, inside) in scope_rows[first..first + chunk].iter().enumerate() {
                let k = first + c;
                let (comp, incomp): (Vec<u32>, Vec<u32>) =
                    inside.iter().partition(|&&i| competent[i as usize]);
                let mut dr = vec![0.0; n];
                self.ratio_sensitivity(m, &comp, 1.0, true, &mut dr);
                let (mut ow, mut outcome) = (vec![0.0; n], vec![0.0; n]);
                self.overlap_weight_sensitivity(m, &comp, &mut ow);
                self.ratio_sensitivity(m, &comp, 1.0, false, &mut outcome);
                // the contrasts: the competent estimate's, less the other side's
                let mut vs_incompetent = dr.clone();
                self.ratio_sensitivity(m, &incomp, -1.0, true, &mut vs_incompetent);
                let mut vs_rest = vec![0.0; n];
                if k > 0 {
                    let others: Vec<u32> = complement(&scope_rows[0], inside)
                        .into_iter()
                        .filter(|&i| competent[i as usize])
                        .collect();
                    vs_rest.clone_from(&dr);
                    self.ratio_sensitivity(m, &others, -1.0, true, &mut vs_rest);
                }
                let sens = [dr, ow, outcome, vs_incompetent, vs_rest];
                for (j, s) in sens.iter().enumerate() {
                    let mut col = a.column_mut(5 * c + j);
                    for (v, &x) in col.iter_mut().zip(s) {
                        *v = x as f32;
                    }
                }
            }
            let shifts = super::timing::time(super::timing::SHIFTS, || {
                inf.tile_shifts(design, cols, self.cf, &a)
            });
            moved.extend((0..chunk).map(|c| {
                std::array::from_fn(|j| shifts.column(5 * c + j).iter().copied().collect())
            }));
        }
        Some(moved)
    }

    /// Adds each row of `rows`' sensitivity of the overlap-weight contrast
    /// over them to its linear predictor: `−(Y − ȳ_arm) h / W_arm`, `ȳ_arm` and
    /// `W_arm` its arm's weighted mean and weight.
    fn overlap_weight_sensitivity(&self, m: &OverlapTerms, rows: &[u32], a: &mut [f64]) {
        let (mut w, mut wy) = ([0.0; 2], [0.0; 2]);
        for &i in rows {
            let (i, arm) = (i as usize, usize::from(self.t[i as usize]));
            w[arm] += m.arm_weight[i];
            wy[arm] += m.arm_weight[i] * self.y[i];
        }
        if w[0] <= 1e-12 || w[1] <= 1e-12 {
            return;
        }
        for &i in rows {
            let (i, arm) = (i as usize, usize::from(self.t[i as usize]));
            a[i] += -(self.y[i] - wy[arm] / w[arm]) * m.h[i] / w[arm];
        }
    }

    /// Row `i`'s propensity, from its own arm's overlap weight (`1 − e` if
    /// exposed, `e` if not).
    fn propensity_of(&self, m: &OverlapTerms, i: usize) -> f64 {
        if self.t[i] {
            1.0 - m.arm_weight[i]
        } else {
            m.arm_weight[i]
        }
    }

    /// Adds `sign` times each row of `rows`' sensitivity to its linear
    /// predictor of a ratio over them, `θ = Σ num / Σ h`: the augmented
    /// estimate (`augmented`, `num` its terms) or the outcome regression
    /// (`num = h(m₁ − m₀)`). With `∂h/∂η = h(1 − 2e)` it is
    /// `((1 − 2e)(m₁ − m₀ − θ) − (Y − m_T)) h / Σ h` for the augmented one,
    /// `Y − m_T` read off `num − h(m₁ − m₀)` (the arm's weighted residual),
    /// and the same without the residual for the outcome regression.
    fn ratio_sensitivity(
        &self,
        m: &OverlapTerms,
        rows: &[u32],
        sign: f64,
        augmented: bool,
        a: &mut [f64],
    ) {
        let num = if augmented { &m.num } else { &m.outcome };
        let (mut sn, mut sh) = (0.0, 0.0);
        for &i in rows {
            sn += num[i as usize];
            sh += m.h[i as usize];
        }
        if sh <= 1e-12 {
            return;
        }
        let theta = sn / sh;
        for &i in rows {
            let i = i as usize;
            let h = m.h[i];
            if h <= 0.0 {
                continue;
            }
            let e = self.propensity_of(m, i);
            let residual = match augmented {
                false => 0.0,
                true if self.t[i] => (m.num[i] - m.outcome[i]) / (1.0 - e),
                true => -(m.num[i] - m.outcome[i]) / e,
            };
            let effect = m.outcome[i] / h;
            a[i] += sign * ((1.0 - 2.0 * e) * (effect - theta) - residual) * h / sh;
        }
    }

    /// The replicates of `e`, the augmented estimate on `a` less that on `b`
    /// ([`difference`]), each tile of `tiles` deleted, and whether each tile
    /// holds a row of either side; NaN without `e`.
    fn contrast_replicates(
        &self,
        e: &Estimate,
        (a, b): (&[u32], &[u32]),
        tiles: &[u32],
        moved: Option<&Vec<f64>>,
    ) -> (Vec<f64>, Vec<bool>) {
        let at = tile_positions(tiles, self.cf);
        let mut carrying = vec![false; tiles.len()];
        for &i in a.iter().chain(b) {
            if let Some(c) = carrying.get_mut(at[self.cf.cluster[i as usize] as usize]) {
                *c = true;
            }
        }
        let Some(m) = self.terms.main.as_ref().filter(|_| e.theta.is_finite()) else {
            return (vec![f64::NAN; tiles.len()], carrying);
        };
        let ra = ratio_replicates(&m.num, &m.h, a, tiles, self.cf);
        let rb = ratio_replicates(&m.num, &m.h, b, tiles, self.cf);
        // the propensity moves both sides: one shift of their difference
        let values = (ra.iter().zip(&rb).zip(tiles))
            .map(|((x, y), &c)| x - y + moved.map_or(0.0, |s| s[c as usize]))
            .collect();
        (values, carrying)
    }

    /// A subset's estimate from `terms`, or the guard's verdict on it when the
    /// fit was skipped or the scope's competent receivers leave an arm
    /// thin at the middle competence threshold.
    fn subset(
        &self,
        terms: Option<&OverlapTerms>,
        open: bool,
        sub: &[u32],
    ) -> (Estimate, Vec<f64>) {
        match terms {
            Some(terms) if open => self
                .opts
                .guard(subset_estimate(terms, self.t, sub, self.cf)),
            _ => thin_subset(self.t, sub, self.cf),
        }
    }

    /// The step and no-spill estimands on the competent rows `comp`; an estimand
    /// not asked for is `nan`.
    fn sensitivity(&self, open: bool, comp: &[u32], nan: Estimate) -> ([Estimate; 3], Estimate) {
        let mut steps = [nan; 3];
        let mut nospill = nan;
        if self.sens.nospill {
            nospill = self.subset(self.terms.nospill.as_ref(), open, comp).0;
        }
        if self.sens.steps {
            for (j, e) in steps.iter_mut().enumerate() {
                *e = self.subset(self.terms.steps.get(j), open, comp).0;
            }
        }
        (steps, nospill)
    }
}

/// `Σ num / Σ h` over `rows`, each tile of `tiles` deleted; NaN where a
/// deletion leaves no weight.
fn ratio_replicates(
    num: &[f64],
    h: &[f64],
    rows: &[u32],
    tiles: &[u32],
    cf: &CrossFit,
) -> Vec<f64> {
    let at = tile_positions(tiles, cf);
    let mut sums = vec![[0.0f64; 2]; tiles.len()];
    let (mut sn, mut sh) = (0.0, 0.0);
    for &i in rows {
        let i = i as usize;
        sn += num[i];
        sh += h[i];
        if let Some(s) = sums.get_mut(at[cf.cluster[i] as usize]) {
            s[0] += num[i];
            s[1] += h[i];
        }
    }
    sums.iter()
        .map(|s| {
            let w = sh - s[1];
            if w > 1e-12 {
                (sn - s[0]) / w
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Each tile's position in `tiles`, `usize::MAX` for a tile not in it.
fn tile_positions(tiles: &[u32], cf: &CrossFit) -> Vec<usize> {
    let mut at = vec![usize::MAX; cf.n_clusters()];
    for (j, &c) in tiles.iter().enumerate() {
        at[c as usize] = j;
    }
    at
}

/// The most a chunk of scopes' propensity sensitivities holds
/// ([`ScopeReader::propensity_moves`]).
const SENSITIVITY_BYTES: usize = 64 << 20;

/// A scope's jackknife: the tiles its replicates delete and, with the
/// propensity's influence, each estimate's tile shifts through the
/// propensity ([`ScopeReader::propensity_moves`]).
#[derive(Clone, Copy)]
struct ScopeJackknife<'a> {
    tiles: &'a [u32],
    moved: Option<&'a [Vec<f64>; 5]>,
}

/// The pooled rows outside a scope, and whether the pooled scope's
/// competent receivers fill both arms at the middle competence threshold,
/// which decides whether their estimate is read.
struct Rest {
    rows: Vec<u32>,
    open: bool,
}

/// The rows of `all` not in `inside`, both ascending.
pub(super) fn complement(all: &[u32], inside: &[u32]) -> Vec<u32> {
    let mut j = 0;
    all.iter()
        .copied()
        .filter(|&i| {
            while j < inside.len() && inside[j] < i {
                j += 1;
            }
            !(j < inside.len() && inside[j] == i)
        })
        .collect()
}

/// Each analysis combined into one by Rubin's rules,
/// estimand by estimand, scope by scope.
pub fn combine_scopes(per: &[Vec<ScopeEffects>]) -> Vec<ScopeEffects> {
    let Some(first) = per.first() else {
        return Vec::new();
    };
    (0..first.len())
        .map(|s| {
            let parts: Vec<ScopeEffects> = per.iter().map(|d| d[s]).collect();
            ScopeEffects::zip_with(&parts, super::averaging::combine)
        })
        .collect()
}
