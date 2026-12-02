//! The propensity's infinitesimal jackknife: what deleting a tile moves an
//! estimate by through the propensity's coefficients, without refitting.
//!
//! Fold `k`'s propensity solves the penalized logistic score equations on
//! its training rows. Deleting tile `c` removes its score
//! `s_kc = Σ_{j∈c} x̃_j (t_j − e_k(x̃_j))` from them, which moves the
//! coefficients by `Δβ_kc ≈ −H_k⁻¹ s_kc` (one Newton step from the fit),
//! `H_k = X̃ᵀ W X̃ + λD` the penalized Hessian at the fit over the training
//! rows (`W = e(1 − e)`, `D` every coefficient but the intercept, as the fit
//! penalizes them; `x̃` the design row and the task's own columns). An
//! estimate `θ` reading the held-out probabilities moves by `g_kᵀ Δβ_kc`,
//! `g_k = Σ_i ∂θ/∂η_i x̃_i` over the rows fold `k` holds out.
//!
//! The fit itself never forms a Hessian ([`super::batched_propensity`]);
//! this forms one per fold, once, after it: `H_k` is factored and
//! `U_k = H_k⁻¹ S_k` (`S_k` the tiles' scores, one column each) kept, so a
//! shift is `−Σ_k g_kᵀ U_k`, shared by every pair, scope and choice that
//! reads the propensity.

use super::batched_propensity::{probability, product, transposed_product_by_row_blocks, Task};
use super::crossfit::{CrossFit, DesignView};
use super::regression::factor_spd;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Per fold, `U_k = H_k⁻¹ S_k`, `d × tiles` (`d` the design's columns and
/// the task's own); `None` for a fold without a fit.
pub struct PropensityInfluence {
    solved: Vec<Option<DMatrix<f64>>>,
    /// The design's columns, before the task's own.
    p: usize,
}

impl PropensityInfluence {
    /// The influence of the propensity fitted with coefficients `coef` (per
    /// fold) to `task` on `design`'s first `p` columns over `cf`, ridge
    /// `lambda` as fitted.
    pub fn new(
        design: DesignView<'_>,
        cf: &CrossFit,
        task: &Task<'_>,
        coef: &[Option<DVector<f64>>],
        lambda: f64,
    ) -> anyhow::Result<Self> {
        let (p, q) = (design.p, task.cols.len());
        let d = p + q;
        let tiles = cf.n_clusters();
        // the folds are independent: each in parallel, as are the row blocks
        // of its Gram
        let solved = (0..cf.k)
            .into_par_iter()
            .map(|k| {
                let Some(beta) = coef.get(k).and_then(Option::as_ref) else {
                    return Ok(None);
                };
                let train = &cf.train[k];
                // the fold's training rows of [X S], gathered once
                let rows = DMatrix::<f32>::from_fn(train.len(), d, |r, j| {
                    let i = train[r];
                    if j < p {
                        design.x[(i, j)]
                    } else {
                        task.cols[j - p][i] as f32
                    }
                });
                // the fit's probability on each, from one product
                let b = DMatrix::<f32>::from_fn(d, 1, |j, _| beta[j] as f32);
                let eta = product(&rows, &b, false);
                let pr: Vec<f64> = eta.iter().map(|&v| probability(v as f64)).collect();
                // each tile's score `Σ x̃ (t − e)`, before the rows are scaled
                let mut scores = DMatrix::<f64>::zeros(d, tiles);
                for (r, &i) in train.iter().enumerate() {
                    let resid = task.t[i] as u8 as f64 - pr[r];
                    let mut col = scores.column_mut(cf.cluster[i] as usize);
                    for (s, &v) in col.iter_mut().zip(rows.row(r).iter()) {
                        *s += v as f64 * resid;
                    }
                }
                // H = Ãᵀ Ã + λD, Ã the rows scaled by √(e(1 − e))
                let mut rows = rows;
                for (r, &e) in pr.iter().enumerate() {
                    let w = (e * (1.0 - e)).sqrt() as f32;
                    rows.row_mut(r).iter_mut().for_each(|v| *v *= w);
                }
                let mut h = transposed_product_by_row_blocks(&rows, &rows);
                drop(rows);
                for j in 1..d {
                    h[(j, j)] += lambda;
                }
                Ok(Some(factor_spd(h)?.solve(&scores)))
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Self { solved, p })
    }

    /// Each tile's shift of every estimate whose sensitivity to each
    /// held-out row's linear predictor is a column of `a` (`n × m`,
    /// `∂θ/∂η_i`, zero off the estimate's rows): `−Σ_k U_kᵀ G_k`, `tiles × m`,
    /// `G_k = X̃ᵀ A` over the rows fold `k` holds out, by one product per fold
    /// over every estimate at once. `cols` are the task's own columns.
    pub fn tile_shifts(
        &self,
        design: DesignView<'_>,
        cols: &[&[f64]],
        cf: &CrossFit,
        a: &DMatrix<f32>,
    ) -> DMatrix<f64> {
        let (p, m) = (self.p, a.ncols());
        let d = p + cols.len();
        let per_fold: Vec<DMatrix<f64>> = (0..cf.k)
            .into_par_iter()
            .filter_map(|k| {
                let u = self.solved[k].as_ref()?;
                let held = &cf.test[k];
                // the fold's held-out rows of [X S] and of the sensitivities
                let rows = DMatrix::<f32>::from_fn(held.len(), d, |r, j| {
                    let i = held[r];
                    if j < p {
                        design.x[(i, j)]
                    } else {
                        cols[j - p][i] as f32
                    }
                });
                let sens = DMatrix::<f32>::from_fn(held.len(), m, |r, c| a[(held[r], c)]);
                let g = transposed_product_by_row_blocks(&rows, &sens);
                Some(u.transpose() * g)
            })
            .collect();
        let mut shift = DMatrix::<f64>::zeros(cf.n_clusters(), m);
        for moved in per_fold {
            shift -= moved;
        }
        shift
    }
}
