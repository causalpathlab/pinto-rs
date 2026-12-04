//! Augmented overlap-weighted effect of a binary neighbourhood exposure.
//!
//! The estimand for a treatment `T` (here: a receiver's contact neighbours
//! carry ligand above a threshold), confounders `X` and outcome `Y` is the
//! overlap-weighted average treatment effect
//!
//! ```text
//! θ = E[h(X) (Y(1) − Y(0))] / E[h(X)],   h(x) = e(x)(1 − e(x)),  e(x) = P(T=1 | X=x)
//! ```
//!
//! (Li, Morgan & Zaslavsky 2018, JASA 113:390). It is the numerically
//! stable member of the weighted-ATE family: the weight is bounded by 1/4
//! and nothing is divided by a propensity, so a receiver whose exposure was
//! almost certain, or almost impossible, contributes little instead of
//! exploding the estimate. Its target population is the receivers whose
//! exposure could plausibly have gone either way.
//!
//! It is estimated in the augmented, doubly robust form (Mao, Li & Greene
//! 2019, Stat Methods Med Res 28:3221):
//!
//! ```text
//! θ̂ = Σ [h(m₁ − m₀) + T(1 − e)(Y − m₁) − (1 − T)e(Y − m₀)] / Σ h
//! ```
//!
//! with `m_t(x) = E[Y | X=x, T=t]`, and every nuisance cross-fitted: each
//! receiver's `e`, `m₀`, `m₁` come from models fitted on the other folds.
//! Folds are spatial tiles, so a receiver is never predicted by a model that
//! saw its own neighbourhood (the viewer's pooled predictions, for drawing
//! alone, average every fold's model and are partly in-sample). Standard errors come from the influence
//! function summed within clusters (tiles), since receivers sharing a tile
//! share senders and are not independent. With a few dozen tiles the
//! cluster-robust variance is itself noisy, so tests and intervals use a
//! t reference (the usual small-cluster reference for a cluster-robust
//! mean; Cameron & Miller 2015, J Hum Resour 50:317), rather than the
//! normal, with `C_eff − 1` degrees of freedom: `C_eff` counts the clusters
//! the variance rests on, at most the `C` that carry the subgroup
//! ([`super::inference::effective_clusters`]), so a region inside a few
//! tiles is read on few.
//!
//! The nuisance models are deliberately plain: a logistic ridge for `e` and
//! a linear ridge for `m`, both on a shared confounder matrix; plainness is
//! what lets one Gram matrix per fold serve every ligand-receptor pair.
//! Double robustness (either model right is enough for consistency) needs
//! each to adjust for every common cause of exposure and response. The
//! propensity reads the ligand's exposure side alone (the design, own
//! ligand, niche, and over a stratum's own contacts their count), so one
//! fit serves every pair of a ligand and a stratum's ligands are fitted
//! together ([`super::batched_propensity`]). The pair's receptor competence,
//! spillover and bleed enter the outcome model alone: bleed is a function
//! of the contact count, the neighbours' depth and their identity, which
//! the design carries ([`super::confounders`]), so the propensity adjusts
//! for what bleed shares with exposure without seeing bleed, to the
//! linear approximation the design gives its nonlinear form. With the
//! outcome model right and the propensity not, the estimate targets the
//! overlap population of the propensity fitted, which differs from the
//! true one's only where the effect varies.
//!
//! Spillover and bleed are a technical limitation, not something the
//! estimator can remove: transcripts of neighbouring cells assigned to the
//! receiver by segmentation. Cell-level counts cannot tell them from the
//! receiver's own; the outcome model's spillover (the neighbours' mean
//! response) and bleed (their expected counts on the receiver's scale)
//! columns absorb what they can, and only the raw data (transcript
//! positions, segmented again) would separate them.

use super::batched_propensity::{fit_tasks, Task};
use super::crossfit::{gather_rows, CrossFit, DesignView, DEFAULT_RIDGE, ROW_BLOCK};
use super::fits::indicator;
use super::inference::{deletion_shift, tile_deletion_sd, Estimate};
use super::regression::{fold_products, ridge_bordered};
use nalgebra::DVector;
use rayon::prelude::*;

/// Options for the nuisance fits.
#[derive(Clone, Copy, Debug)]
pub struct NuisanceOpts {
    /// The ridge penalty of both nuisance models.
    pub ridge: f64,
    /// Also predict every row held out by any fold with every fold's
    /// outcome model, averaged ([`RowPredictions::pooled_m0`]): what the
    /// viewer draws per receiver. Off in lra's own fits.
    #[cfg(feature = "view")]
    pub pooled_predictions: bool,
}

impl Default for NuisanceOpts {
    fn default() -> Self {
        Self {
            ridge: DEFAULT_RIDGE,
            #[cfg(feature = "view")]
            pooled_predictions: false,
        }
    }
}

/// Per-row pieces of the augmented overlap estimator, all cross-fitted.
pub struct OverlapTerms {
    /// `h = e(1 − e)`.
    pub h: Vec<f64>,
    /// `h(m₁ − m₀) + T(1 − e)(Y − m₁) − (1 − T)e(Y − m₀)`.
    pub num: Vec<f64>,
    /// `h(m₁ − m₀)`, the outcome regression without the augmentation.
    pub outcome: Vec<f64>,
    /// The overlap weight of the row's own arm: `1 − e` if exposed, `e` if not.
    pub arm_weight: Vec<f64>,
    /// Each row's cross-fitted predictions (what the viewer draws of a
    /// pair, [`super::potential_outcomes`]).
    #[cfg(feature = "view")]
    pub predicted: RowPredictions,
    /// What deleting a tile moves the outcome model by, when asked for
    /// ([`overlap_terms_with`]'s `influence`).
    pub influence: Option<OutcomeInfluence>,
}

/// The outcome model's leave-one-tile-out coefficients: deleting tile `c`
/// moves fold `k`'s ridge coefficients by the exact
/// `Δβ_kc = −(A_k − X̃_cᵀX̃_c)⁻¹ X̃_cᵀ(y_c − X̃_c β_k)`, `A_k` the fold's
/// penalized Gram, solved from the full fit rather than refitted (as the
/// region jackknife's [`super::crossfit::Design::leaving_out`] solves on the
/// Grams less a tile's). The outcome regression's sampling error lives in
/// those coefficients, which a jackknife holding the fits fixed would leave
/// out; the augmented estimate is first-order insensitive to them and does
/// not read this. Only the effect coefficients' shifts are kept.
pub struct OutcomeInfluence {
    /// Per fold, the shift of its effect coefficients (`T`, then
    /// `T · modifier`) when each tile is deleted, `w` numbers a tile; zero
    /// for the tiles the fold holds out.
    shifts: Vec<Vec<f64>>,
    /// `1 +` the modifiers: the effect coefficients.
    w: usize,
    /// Per row, `(1, modifier…)`: what multiplies the effect coefficients.
    z: Vec<f64>,
    /// Each tile's fold.
    tile_fold: Vec<u8>,
}

impl OutcomeInfluence {
    /// Per fold, `M_k = Σ h_i z_i` over the rows of `rows` it holds out:
    /// `M_k · Δβ_k` is the change of `Σ h(m₁ − m₀)` over those rows.
    pub fn weights(&self, h: &[f64], rows: &[u32], cf: &CrossFit) -> Vec<Vec<f64>> {
        let w = self.w;
        let mut m = vec![vec![0.0; w]; self.shifts.len()];
        for &i in rows {
            let i = i as usize;
            let Some(mk) = m.get_mut(cf.fold[i] as usize) else {
                continue;
            };
            for (j, x) in mk.iter_mut().enumerate() {
                *x += h[i] * self.z[i * w + j];
            }
        }
        m
    }

    /// The change of `Σ h(m₁ − m₀)` over the rows of `m`
    /// ([`OutcomeInfluence::weights`]) when tile `c` is deleted:
    /// `Σ_{k ≠ fold(c)} Δβ_kc · M_k`.
    pub fn shift(&self, m: &[Vec<f64>], c: u32) -> f64 {
        let (c, w) = (c as usize, self.w);
        let own = self.tile_fold[c] as usize;
        m.iter()
            .enumerate()
            .filter(|&(k, _)| k != own)
            .map(|(k, mk)| {
                let s = &self.shifts[k][c * w..(c + 1) * w];
                s.iter().zip(mk).map(|(a, b)| a * b).sum::<f64>()
            })
            .sum()
    }
}

/// Per-pair inputs to [`overlap_terms_with`].
#[derive(Clone, Copy)]
pub struct PairInputs<'a> {
    pub t: &'a [bool],
    pub y: &'a [f64],
    /// Extra confounders specific to this pair, standardized
    /// ([`super::regression::standardize`]). They enter the outcome model;
    /// the propensity is the ligand's, fitted on its own columns alone.
    pub extra: &'a [&'a [f64]],
    /// Effect modifiers: the outcome model carries `T · m` for each, so
    /// `m₁ − m₀` can differ between subgroups estimated from these terms.
    pub modifiers: &'a [&'a [f64]],
}

/// `x_i·β₀ + Σ_c cols[c][i]·β_c` for each row `i` of `rows`, handed to `f`
/// with the row: `β₀` is the first `p` coefficients of `beta`, `β_c` the
/// ones after.
fn linear_predictor(
    design: DesignView<'_>,
    rows: &[usize],
    beta: &[f64],
    cols: &[&[f64]],
    mut f: impl FnMut(usize, f64),
) {
    let p = design.p;
    let mut buf = Vec::new();
    for block in rows.chunks(ROW_BLOCK) {
        gather_rows(design.x, p, block, &mut buf);
        for (xi, &i) in buf.chunks_exact(p.max(1)).zip(block) {
            let mut eta: f64 = (0..p).map(|j| xi[j] * beta[j]).sum();
            for (c, col) in cols.iter().enumerate() {
                eta += col[i] * beta[p + c];
            }
            f(i, eta);
        }
    }
}

/// Per dose group, each row's held-out and pooled predictions.
#[cfg(feature = "view")]
pub type GroupPredictions = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The outcome model by dose group, for the viewer: a linear ridge of `y`
/// on the design, `extra` and the nested dose indicators `steps` (`steps[j]`
/// is 1 above the `j`-th cutoff), cross-fitted as the main outcome model is.
/// Group `k` (0 the lowest dose) is predicted with the first `k` indicators
/// set: each row's from the fold that holds it out, and from the folds'
/// coefficients averaged (pooled, what is drawn of the model). The steps
/// carry no effect modifiers: one shift per group.
#[cfg(feature = "view")]
pub fn group_outcomes(
    design: DesignView<'_>,
    cf: &CrossFit,
    y: &[f64],
    extra: &[&[f64]],
    steps: &[&[f64]],
    ridge: f64,
) -> anyhow::Result<GroupPredictions> {
    let n = design.x.nrows();
    anyhow::ensure!(
        y.len() == n && extra.iter().chain(steps).all(|c| c.len() == n),
        "row count mismatch"
    );
    let groups = steps.len() + 1;
    let mut cols: Vec<&[f64]> = extra.to_vec();
    cols.extend_from_slice(steps);
    let products = fold_products(design.x, design.p, &cols, y, &cf.fold, cf.k);
    let at = design.p + extra.len();
    let shifts = |beta: &[f64]| -> Vec<f64> {
        (0..groups)
            .map(|k| beta[at..at + k].iter().sum::<f64>())
            .collect()
    };
    let mut held = vec![vec![f64::NAN; n]; groups];
    let mut sum: Vec<f64> = Vec::new();
    let mut fitted = 0.0;
    for (k, fold) in products.iter().enumerate() {
        let (train, test) = (&cf.train[k], &cf.test[k]);
        if test.is_empty() {
            continue;
        }
        anyhow::ensure!(!train.is_empty(), "fold {k} leaves no training rows");
        let (beta, _) = ridge_bordered(&design.gram[k], fold, train.len(), ridge)?;
        let beta = beta.as_slice();
        sum.resize(beta.len(), 0.0);
        sum.iter_mut().zip(beta).for_each(|(s, b)| *s += b);
        fitted += 1.0;
        let shift = shifts(beta);
        linear_predictor(design, test, beta, extra, |i, base| {
            for g in 0..groups {
                held[g][i] = base + shift[g];
            }
        });
    }
    anyhow::ensure!(fitted > 0.0, "no fold holds rows out");
    let mean: Vec<f64> = sum.iter().map(|s| s / fitted).collect();
    let shift = shifts(&mean);
    let mut pooled = vec![vec![f64::NAN; n]; groups];
    let all: Vec<usize> = (0..n).collect();
    linear_predictor(design, &all, &mean, extra, |i, base| {
        for g in 0..groups {
            pooled[g][i] = base + shift[g];
        }
    });
    Ok((held, pooled))
}

/// Each row's held-out prediction without the dose's basis, and each
/// fold's basis coefficients ([`dose_outcomes`]).
#[cfg(feature = "view")]
pub type DoseFit = (Vec<f64>, Vec<Option<Vec<f64>>>);

/// The outcome model in dose, for the viewer: a linear ridge of `y` on the
/// design, `extra` and the dose's `basis` columns, cross-fitted as the main
/// outcome model is. Returns each row's held-out prediction without the
/// basis (NaN for a row no fold holds out) and each fold's basis
/// coefficients (`None` for a fold holding no rows out), so the model at
/// any dose is the row's prediction plus its fold's coefficients times the
/// dose's basis.
#[cfg(feature = "view")]
pub fn dose_outcomes(
    design: DesignView<'_>,
    cf: &CrossFit,
    y: &[f64],
    extra: &[&[f64]],
    basis: &[&[f64]],
    ridge: f64,
) -> anyhow::Result<DoseFit> {
    let n = design.x.nrows();
    anyhow::ensure!(
        y.len() == n && extra.iter().chain(basis).all(|c| c.len() == n),
        "row count mismatch"
    );
    let mut cols: Vec<&[f64]> = extra.to_vec();
    cols.extend_from_slice(basis);
    let products = fold_products(design.x, design.p, &cols, y, &cf.fold, cf.k);
    let at = design.p + extra.len();
    let mut base = vec![f64::NAN; n];
    let mut coef = vec![None; cf.k];
    for (k, fold) in products.iter().enumerate() {
        let (train, test) = (&cf.train[k], &cf.test[k]);
        if test.is_empty() {
            continue;
        }
        anyhow::ensure!(!train.is_empty(), "fold {k} leaves no training rows");
        let (beta, _) = ridge_bordered(&design.gram[k], fold, train.len(), ridge)?;
        let beta = beta.as_slice();
        linear_predictor(design, test, beta, extra, |i, eta| base[i] = eta);
        coef[k] = Some(beta[at..].to_vec());
    }
    anyhow::ensure!(coef.iter().any(Option::is_some), "no fold holds rows out");
    Ok((base, coef))
}

/// Multiples of the nuisance ridge the dose's density chooses among.
#[cfg(feature = "view")]
const DENSITY_RIDGES: [f64; 5] = [1.0, 10.0, 100.0, 1_000.0, 10_000.0];

/// The dose's density among dosed rows, for the viewer: a linear ridge of
/// `x` on the design over the `dosed` training rows of each fold, its
/// penalty (a multiple of `ridge`, [`DENSITY_RIDGES`]) the one whose
/// held-out residuals over the dosed rows are least, and the Gaussian's sd
/// theirs: a small link community's folds fit about as many columns as
/// rows, so the lightest penalty predicts held-out rows poorly and the
/// training residuals understate the spread. Returns each row's held-out
/// mean and that sd (NaN for a row no fold holds out).
#[cfg(feature = "view")]
pub fn dose_density(
    design: DesignView<'_>,
    cf: &CrossFit,
    dosed: &[bool],
    x: &[f64],
    ridge: f64,
) -> anyhow::Result<(Vec<f64>, Vec<f64>)> {
    use super::regression::{factor_spd, penalize_diagonal, weighted_gram};
    let n = design.x.nrows();
    let p = design.p;
    anyhow::ensure!(dosed.len() == n && x.len() == n, "row count mismatch");
    // each fold's dosed cross-products, once
    let mut buf = Vec::new();
    let mut folds = Vec::with_capacity(cf.k);
    for k in 0..cf.k {
        if cf.test[k].is_empty() {
            folds.push(None);
            continue;
        }
        let train: Vec<usize> = cf.train[k].iter().copied().filter(|&i| dosed[i]).collect();
        anyhow::ensure!(
            train.len() >= 2,
            "fold {k}: {} dosed training rows",
            train.len()
        );
        let mut xtx = nalgebra::DMatrix::<f64>::zeros(p, p);
        let mut xty = DVector::<f64>::zeros(p);
        let ones = vec![1.0; ROW_BLOCK];
        for block in train.chunks(ROW_BLOCK) {
            gather_rows(design.x, p, block, &mut buf);
            xtx += weighted_gram(&buf, p, &ones[..block.len()]);
            for (zi, &i) in buf.chunks_exact(p.max(1)).zip(block) {
                for (t, &z) in xty.iter_mut().zip(zi) {
                    *t += z * x[i];
                }
            }
        }
        folds.push(Some((xtx, xty, train.len())));
    }
    let held_out = |penalty: f64| -> anyhow::Result<Vec<f64>> {
        let mut mean = vec![f64::NAN; n];
        for (k, fold) in folds.iter().enumerate() {
            let Some((xtx, xty, rows)) = fold else {
                continue;
            };
            let mut g = xtx.clone();
            penalize_diagonal(&mut g, 1, penalty, *rows as f64);
            let beta = factor_spd(g)?.solve(xty);
            let test = &cf.test[k];
            for (&i, m) in test
                .iter()
                .zip(design_predictions(design, test, beta.as_slice()))
            {
                mean[i] = m;
            }
        }
        Ok(mean)
    };
    // the held-out residuals' sum of squares over the dosed rows, and how many
    let residuals = |mean: &[f64]| {
        (0..n)
            .filter(|&i| dosed[i] && mean[i].is_finite())
            .fold((0.0, 0usize), |(ss, c), i| {
                (ss + (x[i] - mean[i]).powi(2), c + 1)
            })
    };
    let mut best: Option<(f64, Vec<f64>, usize)> = None;
    for m in DENSITY_RIDGES {
        let mean = held_out(ridge * m)?;
        let (ss, held) = residuals(&mean);
        if best.as_ref().is_none_or(|(b, _, _)| ss < *b) {
            best = Some((ss, mean, held));
        }
    }
    let (ss, mean, held) = best.expect("a penalty tried");
    anyhow::ensure!(held > 1, "{held} dosed rows held out");
    let s = (ss / held as f64).sqrt();
    let sd = mean
        .iter()
        .map(|m| if m.is_finite() { s } else { f64::NAN })
        .collect();
    Ok((mean, sd))
}

/// lra's summaries of each receiver, for [`summary_nuisances`].
#[cfg(feature = "view")]
#[derive(Clone, Copy)]
pub struct Summaries<'a> {
    /// The no-dose prediction.
    pub m0: &'a [f64],
    /// lra's chance of any dose.
    pub p_dosed: &'a [f64],
    pub cell_type: Option<&'a [u32]>,
    pub competent: &'a [bool],
}

/// The chance of any dose, and the dose's density among dosed receivers
/// ([`dose_density`]), each cross-fitted on `cf` on lra's summaries of a
/// receiver rather than its whole design: its no-dose prediction `m0`, the
/// logit of lra's chance of a dose, whether its receptor is competent, and
/// its cell type (one indicator per type but the most common). The
/// summaries already carry what the design says of a receiver; refit on
/// them within a scope (a link community, say), the chance is calibrated
/// to the scope's own receivers, and a few columns keep a small scope's
/// density from blurring.
#[cfg(feature = "view")]
pub fn summary_nuisances(
    s: &Summaries<'_>,
    cf: &CrossFit,
    dosed: &[bool],
    x: &[f64],
    ridge: f64,
) -> anyhow::Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let Summaries {
        m0,
        p_dosed,
        cell_type,
        competent,
    } = *s;
    let n = x.len();
    anyhow::ensure!(
        m0.len() == n && p_dosed.len() == n && competent.len() == n,
        "row count mismatch"
    );
    let finite = |v: f64| if v.is_finite() { v } else { 0.0 };
    let logit = |p: f64| {
        let p = p.clamp(1e-6, 1.0 - 1e-6);
        (p / (1.0 - p)).ln()
    };
    let mut cols: Vec<Vec<f64>> = vec![
        m0.iter().map(|&v| finite(v)).collect(),
        p_dosed.iter().map(|&p| finite(logit(p))).collect(),
        indicator(competent),
    ];
    if let Some(ct) = cell_type {
        anyhow::ensure!(ct.len() == n, "row count mismatch");
        // the outcome model's own modifiers, its reference type the same
        let rows: Vec<u32> = (0..n as u32).collect();
        cols.extend(super::tissue::cell_type_modifiers(ct, &rows));
    }
    let z = nalgebra::DMatrix::<f32>::from_fn(n, cols.len() + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            cols[j - 1][i] as f32
        }
    });
    let design = super::crossfit::Design::new(z, cf);
    let chance = fit_tasks(
        design.view(),
        cf,
        &[Task {
            t: dosed,
            cols: Vec::new(),
        }],
        ridge,
        None,
    )?;
    let (mean, sd) = dose_density(design.view(), cf, dosed, x, ridge)?;
    let p = chance.into_iter().next().expect("one task").e;
    Ok((p, mean, sd))
}

/// `x_i·β` for each row `i` of `rows`, over the design's `p` columns.
#[cfg(feature = "view")]
fn design_predictions(design: DesignView<'_>, rows: &[usize], beta: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len());
    linear_predictor(design, rows, beta, &[], |_, eta| out.push(eta));
    out
}

/// The cross-fitted propensity `e` of each row: a logistic ridge of `t` on
/// the design and `extra` (standardized, [`super::regression::standardize`]),
/// fitted per fold on the other folds' rows ([`super::batched_propensity`],
/// a batch of one). Every fit starts from the marginal log-odds: its
/// tolerance is a propensity's, so a warm start would leave the fit nearer
/// the start than another path to the same model would, and a fit's
/// propensity would depend on what was fitted before it.
pub fn propensity(
    design: DesignView<'_>,
    cf: &CrossFit,
    t: &[bool],
    extra: &[&[f64]],
    opts: &NuisanceOpts,
) -> anyhow::Result<Propensity> {
    let task = Task {
        t,
        cols: extra.to_vec(),
    };
    let mut fitted = super::timing::time(super::timing::LOGISTIC, || {
        fit_tasks(design, cf, std::slice::from_ref(&task), opts.ridge, None)
    })?;
    Ok(fitted.pop().expect("one task, one fit"))
}

/// A cross-fitted propensity: each row's probability, from the fold that
/// holds it out.
pub struct Propensity {
    pub e: Vec<f64>,
    /// Each fold's coefficients (design, then the task's own columns);
    /// `None` for a fold that holds no rows out.
    pub coef: Vec<Option<DVector<f64>>>,
    /// Its infinitesimal jackknife, built when first asked for
    /// ([`super::propensity_influence`]); a second asker waits for the first's
    /// build rather than build its own. A build that failed keeps its error.
    pub influence:
        std::sync::OnceLock<Result<super::propensity_influence::PropensityInfluence, String>>,
}

/// The per-row estimator pieces with the cross-fitted propensity `e` given
/// ([`propensity`] on the same design, folds, `t` and `extra`): only the
/// outcome model is fitted.
pub fn overlap_terms_with(
    design: DesignView<'_>,
    cf: &CrossFit,
    pair: &PairInputs<'_>,
    e: &[f64],
    opts: &NuisanceOpts,
    influence: bool,
) -> anyhow::Result<OverlapTerms> {
    let n = design.x.nrows();
    anyhow::ensure!(
        pair.t.len() == n && pair.y.len() == n && e.len() == n,
        "row count mismatch"
    );
    let modifiers = pair.modifiers;
    let tf = indicator(pair.t);
    let products: Vec<Vec<f64>> = modifiers
        .iter()
        .map(|m| m.iter().zip(&tf).map(|(a, b)| a * b).collect())
        .collect();

    // Outcome model columns beyond X: extra, T, T·modifier.
    let n_extra = pair.extra.len();
    let mut o_cols: Vec<&[f64]> = pair.extra.to_vec();
    o_cols.push(&tf);
    o_cols.extend(products.iter().map(|c| c.as_slice()));

    use super::timing;
    let products = timing::time(timing::RIDGE, || {
        fold_products(design.x, design.p, &o_cols, pair.y, &cf.fold, cf.k)
    });
    let mut h = vec![0.0; n];
    let mut num = vec![0.0; n];
    let mut outcome = vec![0.0; n];
    let mut arm_weight = vec![0.0; n];
    #[cfg(feature = "view")]
    let mut predicted = RowPredictions::none(n);
    // the folds' outcome coefficients summed, and how many, when the viewer
    // asks for pooled predictions: the model is linear, so predicting with
    // their mean is every fold model's prediction averaged, in one pass
    #[cfg(feature = "view")]
    let mut pooled_beta: Option<(Vec<f64>, f64)> =
        opts.pooled_predictions.then(|| (Vec::new(), 0.));
    let mut fits = Vec::with_capacity(cf.k);
    for (k, fold) in products.iter().enumerate() {
        let (train, test) = (&cf.train[k], &cf.test[k]);
        if test.is_empty() {
            fits.push(None);
            continue;
        }
        anyhow::ensure!(!train.is_empty(), "fold {k} leaves no training rows");

        let (beta_o, gram) = timing::time(timing::RIDGE, || {
            ridge_bordered(&design.gram[k], fold, train.len(), opts.ridge)
        })?;
        fits.push(influence.then(|| (beta_o.clone(), gram)));

        let p = design.p;
        let beta_o = beta_o.as_slice();
        #[cfg(feature = "view")]
        if let Some((sum, k)) = pooled_beta.as_mut() {
            sum.resize(beta_o.len(), 0.);
            sum.iter_mut().zip(beta_o).for_each(|(s, b)| *s += b);
            *k += 1.;
        }
        linear_predictor(design, test, beta_o, &o_cols[..n_extra], |i, base| {
            let effect = exposure_effect(beta_o, p + n_extra, modifiers, i);
            let m0 = base;
            let m1 = base + effect;
            let ei = e[i];
            #[cfg(feature = "view")]
            predicted.set(i, (m0, m1, ei));
            let w = ei * (1.0 - ei);
            let yi = pair.y[i];
            h[i] = w;
            outcome[i] = w * (m1 - m0);
            if pair.t[i] {
                arm_weight[i] = 1.0 - ei;
                num[i] = outcome[i] + (1.0 - ei) * (yi - m1);
            } else {
                arm_weight[i] = ei;
                num[i] = outcome[i] - ei * (yi - m0);
            }
        });
    }
    // every row some fold holds out, predicted by the folds' mean
    // coefficients; NaN for a row none holds out
    #[cfg(feature = "view")]
    if let Some((sum, k)) = pooled_beta.filter(|(_, k)| *k > 0.) {
        let beta: Vec<f64> = sum.iter().map(|s| s / k).collect();
        let effect = design.p + n_extra;
        let mut held_out = cf.test.concat();
        held_out.sort_unstable();
        let (mut m0, mut m1) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        linear_predictor(design, &held_out, &beta, &o_cols[..n_extra], |i, base| {
            (m0[i], m1[i]) = (base, base + exposure_effect(&beta, effect, modifiers, i));
        });
        (predicted.pooled_m0, predicted.pooled_m1) = (m0, m1);
    }
    let influence = influence.then(|| {
        let effect = design.p + n_extra;
        outcome_influence(design, cf, &o_cols, pair, fits, effect)
    });
    Ok(OverlapTerms {
        h,
        num,
        outcome,
        arm_weight,
        #[cfg(feature = "view")]
        predicted,
        influence,
    })
}

/// A fold's ridge coefficients and its penalized Gram.
type RidgeFit = (DVector<f64>, nalgebra::DMatrix<f64>);

/// [`OutcomeInfluence`] of the folds' ridge `fits` of `pair.y` on the design
/// and `o_cols`, the coefficient of `T` at `effect`. Each tile is gathered
/// once, and each fold that trains on it solves on its Gram less the tile's.
fn outcome_influence(
    design: DesignView<'_>,
    cf: &CrossFit,
    o_cols: &[&[f64]],
    pair: &PairInputs<'_>,
    fits: Vec<Option<RidgeFit>>,
    effect: usize,
) -> OutcomeInfluence {
    use super::regression::{factor_spd, gather_design_rows};
    let d = design.p + o_cols.len();
    let w = 1 + pair.modifiers.len();
    let n_tiles = cf.n_clusters();
    let mut tiles: Vec<Vec<usize>> = vec![Vec::new(); n_tiles];
    for (i, &c) in cf.cluster.iter().enumerate() {
        if cf.fold[i] != super::crossfit::LEFT_OUT {
            tiles[c as usize].push(i);
        }
    }
    let mut tile_fold = vec![0u8; n_tiles];
    for (c, rows) in tiles.iter().enumerate() {
        if let Some(&i) = rows.first() {
            tile_fold[c] = cf.fold[i];
        }
    }
    // Per tile, its effect shift in each fold.
    let per_tile: Vec<Vec<Vec<f64>>> = tiles
        .par_iter()
        .zip(&tile_fold)
        .map(|(rows, &own)| {
            let mut out = vec![vec![0.0; w]; fits.len()];
            if rows.is_empty() {
                return out;
            }
            let mut buf: Vec<f64> = Vec::new();
            gather_design_rows(design.x, design.p, o_cols, rows, &mut buf);
            let xc = nalgebra::DMatrix::from_row_slice(rows.len(), d, &buf);
            let gram = xc.transpose() * &xc;
            let y = DVector::from_iterator(rows.len(), rows.iter().map(|&i| pair.y[i]));
            for (k, fit) in fits.iter().enumerate() {
                let Some((beta, a)) = fit.as_ref().filter(|_| k != own as usize) else {
                    continue;
                };
                let g = xc.transpose() * (&y - &xc * beta);
                match factor_spd(a - &gram) {
                    Ok(f) => {
                        let delta = f.solve(&g);
                        for (j, x) in out[k].iter_mut().enumerate() {
                            *x = -delta[effect + j];
                        }
                    }
                    // No shift to take: the replicates, and the outcome
                    // regression's SE, are NaN rather than missing the tile.
                    Err(e) => {
                        log::warn!("outcome model without a tile: {e}; its jackknife SE is NaN");
                        out[k].fill(f64::NAN);
                    }
                }
            }
            out
        })
        .collect();
    let mut shifts = vec![vec![0.0; n_tiles * w]; fits.len()];
    for (c, per_fold) in per_tile.into_iter().enumerate() {
        for (k, s) in per_fold.into_iter().enumerate() {
            shifts[k][c * w..(c + 1) * w].copy_from_slice(&s);
        }
    }
    let n = pair.y.len();
    let mut z = vec![1.0; n * w];
    for (j, m) in pair.modifiers.iter().enumerate() {
        for i in 0..n {
            z[i * w + 1 + j] = m[i];
        }
    }
    OutcomeInfluence {
        shifts,
        w,
        z,
        tile_fold,
    }
}

/// `θ̂` over `rows` (ascending row indices), with the cluster sums of its
/// linearization `ψ_i = (num_i − h_i θ̂) / Σ h` (zero outside `rows`),
/// which give the variance and the simultaneous band.
///
/// The counts (`n`, `n_treated`) and the overlap summaries (`mean_h`,
/// `ess = (Σh)² / Σh²`) are over the rows, so the guards
/// on them ([`super::options::EffectOpts::guard`]) read the information
/// the estimate rests on.
pub fn subset_estimate(
    terms: &OverlapTerms,
    t: &[bool],
    rows: &[u32],
    cf: &CrossFit,
) -> (Estimate, Vec<f64>) {
    ratio_estimate(&terms.num, &terms.h, t, rows, cf)
}

/// The outcome regression alone over `rows`, `Σ h(m₁ − m₀) / Σ h`, read as
/// [`subset_estimate`] reads the augmented one, the fits taken as known,
/// which leaves the coefficients' error out: where the tile jackknife runs,
/// its SE replaces this one ([`super::jackknife::Replicates`]).
pub fn outcome_estimate(terms: &OverlapTerms, t: &[bool], rows: &[u32], cf: &CrossFit) -> Estimate {
    ratio_estimate(&terms.outcome, &terms.h, t, rows, cf).0
}

/// `Σ num / Σ h` over `rows`, with each tile's delete-one shift of it
/// ([`deletion_shift`]: its linearization's sum over one less its share of
/// `Σ h`), which [`difference`] subtracts.
fn ratio_estimate(
    num: &[f64],
    h: &[f64],
    t: &[bool],
    rows: &[u32],
    cf: &CrossFit,
) -> (Estimate, Vec<f64>) {
    let (mut sh, mut sh2, mut snum) = (0.0, 0.0, 0.0);
    let mut treated = 0usize;
    for &i in rows {
        let i = i as usize;
        sh += h[i];
        sh2 += h[i] * h[i];
        snum += num[i];
        treated += t[i] as usize;
    }
    let cnt = rows.len();
    let mut sums = vec![0.0; cf.n_clusters()];
    if cnt == 0 || treated == 0 || treated == cnt || sh <= 1e-12 {
        return (Estimate::nan(cnt, treated), sums);
    }
    let theta = snum / sh;
    let mut share = vec![0.0; cf.n_clusters()];
    for &i in rows {
        let i = i as usize;
        let c = cf.cluster[i] as usize;
        sums[c] += (num[i] - h[i] * theta) / sh;
        share[c] += h[i] / sh;
    }
    for (s, &w) in sums.iter_mut().zip(&share) {
        *s = deletion_shift(*s, w);
    }
    let (se, df) = tile_deletion_sd(&sums);
    (
        Estimate {
            theta,
            se,
            n: cnt,
            n_treated: treated,
            mean_h: sh / cnt as f64,
            ess: sh * sh / sh2,
            df,
        },
        sums,
    )
}

/// `a − b` for two subgroup estimates from the same fit, with the
/// variance of the difference from their tiles' delete-one shifts; NaN
/// when either side lies in a single tile ([`deletion_shift`]), whose
/// deletion leaves that side undefined.
pub fn difference(a: &Estimate, sums_a: &[f64], b: &Estimate, sums_b: &[f64]) -> Estimate {
    if !a.theta.is_finite() || !b.theta.is_finite() {
        return Estimate::nan(a.n + b.n, a.n_treated + b.n_treated);
    }
    let diff: Vec<f64> = sums_a.iter().zip(sums_b).map(|(x, y)| x - y).collect();
    let (se, df) = tile_deletion_sd(&diff);
    Estimate {
        theta: a.theta - b.theta,
        se,
        n: a.n + b.n,
        n_treated: a.n_treated + b.n_treated,
        mean_h: f64::NAN,
        ess: f64::NAN,
        df,
    }
}

/// The outcome model's cross-fitted predictions without and with the
/// exposure, `m₀` and `m₁`, and the propensity `e`, per row; NaN for a row
/// no fold holds out. With [`NuisanceOpts::pooled_predictions`], also each
/// row's `m₀` and `m₁` averaged over every fold's model (else empty): the
/// same for a receiver whichever fold holds it out, so a map of them shows
/// no folds. The folds that trained on the row are among them, so pooled
/// predictions are partly in-sample: for drawing, never for an estimate.
#[cfg(feature = "view")]
#[derive(Clone, Debug, PartialEq)]
pub struct RowPredictions {
    pub m0: Vec<f64>,
    pub m1: Vec<f64>,
    pub propensity: Vec<f64>,
    pub pooled_m0: Vec<f64>,
    pub pooled_m1: Vec<f64>,
}

#[cfg(feature = "view")]
impl RowPredictions {
    /// `n` rows, none predicted, and no pooled predictions.
    pub fn none(n: usize) -> Self {
        RowPredictions {
            m0: vec![f64::NAN; n],
            m1: vec![f64::NAN; n],
            propensity: vec![f64::NAN; n],
            pooled_m0: Vec::new(),
            pooled_m1: Vec::new(),
        }
    }

    fn set(&mut self, i: usize, (m0, m1, e): (f64, f64, f64)) {
        (self.m0[i], self.m1[i], self.propensity[i]) = (m0, m1, e);
    }
}

/// The exposure's effect on row `i` under the outcome coefficients `beta`:
/// T's coefficient, at `at`, and its modifiers' `T · m`, which follow it.
fn exposure_effect(beta: &[f64], at: usize, modifiers: &[&[f64]], i: usize) -> f64 {
    // added in turn from T's own, as the fits always have
    modifiers
        .iter()
        .enumerate()
        .fold(beta[at], |e, (c, m)| e + m[i] * beta[at + 1 + c])
}
