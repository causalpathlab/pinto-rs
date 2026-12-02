//! Many propensities on one design and one set of folds, fitted together:
//! every ligand's exposure at every threshold of a stratum, in one solve.
//!
//! Each task is a ridge logistic regression of its exposure `t` on the
//! design `X` and a few columns of its own `S` (own ligand, niche, and over
//! a stratum's own contacts their count), cross-fitted over the folds. The tasks differ in `t` and `S`; they share `X`,
//! its folds and its training Grams. Each is fitted by glmnet's bound steps
//! (`type.logistic = "modified.Newton"`; Friedman, Hastie & Tibshirani 2010,
//! *J. Stat. Softw.* 33(1), §3, the weights `p(1 − p)` set to their bound
//! 1/4; Krishnapuram & Hartemink 2005): at the current coefficients the
//! penalized negative log-likelihood is bounded above by a quadratic with
//! curvature `¼ [X S]ᵀ[X S] + λD`, and the step minimizing it never raises
//! the objective. That curvature does not move with the coefficients, and its
//! design block `¼ G + λD` (`G` the fold's training Gram, computed once per
//! design, [`super::crossfit::Design`]) is the same for every task: it is
//! factored once per fold and serves every task's every step. A task's own
//! columns border it through a `q × q` Schur complement.
//!
//! A step for a block of tasks is two matrix products over the rows in f32,
//! `η = X B` and `g = Xᵀ (t − p)`, and one solve with the shared factor: the
//! rows are never held per task, only per block ([`BLOCK`] tasks), and a task
//! that has converged leaves the block. Convergence is glmnet's criterion:
//! the largest change of a coefficient's weighted contribution,
//! `¼ G_jj Δβ_j²`, below [`THRESH`] times the null model's negative
//! log-likelihood (half the null deviance); [`THRESH`] says how far from
//! the optimum that leaves the coefficients and probabilities.

use super::crossfit::{CrossFit, DesignView};
use super::memory::pair_memory_budget;
use super::overlap::Propensity;
use super::regression::{factor_spd, penalize_diagonal};
use nalgebra::{DMatrix, DVector, Dyn, Matrix, RawStorage};
use rayon::prelude::*;

/// Tasks stepped together: the rows of a block are `n × BLOCK` floats.
const BLOCK: usize = 16;

/// Bytes a block holds per receiver: its tasks' own columns (`own` each),
/// linear predictors, residuals and held-out predictors, in f32.
fn block_bytes_per_row(own: usize) -> usize {
    BLOCK * (own + 1 + 1 + 1) * 4
}

/// Convergence: a task stops once its last step's largest weighted change
/// `¼ G_jj Δβ_j²` ([`TaskSystem::weighted_change`]) is below `THRESH` times
/// the null model's negative log-likelihood on the fold's training rows,
/// `m H(q₀)` (`m` rows, `H` the binary entropy in nats of their exposure
/// share `q₀`; half the null deviance). glmnet's `thresh` has this form,
/// its default 1e-7, 1000 times tighter.
///
/// What that leaves. For a column of unit variance `G_jj ≈ m`, so the last
/// step moved each coefficient by less than `2 √(THRESH H(q₀))`, that is
/// `0.02 √H(q₀)`, at most 0.017 on the logit scale per SD. The bound's
/// curvature ¼ exceeds the likelihood's, `e(1 − e)`, so a step covers only
/// about `4 w̄` of the distance left (`w̄` the training rows' mean
/// `e(1 − e)`, at most `q₀(1 − q₀)`), and the coefficients stop about
/// `(1 − 4 w̄) / (4 w̄)` last steps short of the optimum: about 0.04 logit
/// per SD at a 5% exposure share, more for rarer exposures. On the
/// probability scale that is about `w̄` times as much,
/// `0.005 √H(q₀) (1 − 4 w̄)`, at most about 0.004 per coefficient, and a
/// receiver's linear predictor adds up every coefficient's shortfall times
/// its column value. The fitted probabilities are settled to about the
/// second or third decimal, not the fourth. These figures take every
/// direction at the mean weight `w̄`: a direction carried by receivers of
/// smaller `e(1 − e)` contracts more slowly and stops further short. A fold
/// fit that reaches [`MAX_STEPS`] stops unconverged; the run log's timing
/// summary counts those fits.
const THRESH: f64 = 1e-4;

/// Bound steps a task may take at most.
const MAX_STEPS: usize = 100;

/// A linear predictor beyond this is clipped, so the probability stays
/// strictly inside (0, 1) and coefficients do not wander off toward it.
const ETA_MAX: f64 = 30.0;

/// One propensity to fit: the exposure of each row and the task's own
/// columns (standardized), beside the design.
pub struct Task<'a> {
    pub t: &'a [bool],
    pub cols: Vec<&'a [f64]>,
}

/// Every task of `tasks` on `design`, cross-fitted over `cf`, with ridge
/// `lambda` on every coefficient but the intercept (column 0), each fold's
/// fit started from the marginal log-odds. `budget` is the memory budget
/// variable's bytes, if set ([`super::memory::pair_memory_budget`]), which
/// bounds how many blocks are solved at once.
pub fn fit_tasks(
    design: DesignView<'_>,
    cf: &CrossFit,
    tasks: &[Task<'_>],
    lambda: f64,
    budget: Option<usize>,
) -> anyhow::Result<Vec<Propensity>> {
    let n = design.x.nrows();
    for task in tasks {
        anyhow::ensure!(task.t.len() == n, "row count mismatch");
        anyhow::ensure!(task.cols.iter().all(|c| c.len() == n), "row count mismatch");
    }
    let folds: Vec<Option<FoldSystem<'_>>> = (0..cf.k)
        .map(|k| match cf.test[k].is_empty() {
            true => Ok(None),
            false => FoldSystem::new(design, cf, k, lambda).map(Some),
        })
        .collect::<anyhow::Result<_>>()?;
    // Every fold's blocks, solved side by side as far as memory allows: a
    // block holds a few receiver-length columns per task.
    let ids: Vec<usize> = (0..tasks.len()).collect();
    let units: Vec<(usize, &[usize])> = (0..cf.k)
        .filter(|&k| folds[k].is_some())
        .flat_map(|k| ids.chunks(BLOCK).map(move |b| (k, b)))
        .collect();
    let own = tasks.iter().map(|t| t.cols.len()).max().unwrap_or(0);
    let at_once = (pair_memory_budget(budget) / (block_bytes_per_row(own) * n).max(1)).max(1);
    let mut fitted: Vec<Propensity> = tasks
        .iter()
        .map(|_| Propensity {
            e: vec![0.0; n],
            coef: vec![None; cf.k],
            influence: std::sync::OnceLock::new(),
        })
        .collect();
    for wave in units.chunks(at_once) {
        let solved: Vec<Vec<(Vec<f64>, DVector<f64>)>> = wave
            .par_iter()
            .map(|&(k, block_ids)| {
                let block: Vec<&Task<'_>> = block_ids.iter().map(|&i| &tasks[i]).collect();
                folds[k]
                    .as_ref()
                    .expect("a fold with rows")
                    .fit_block(&block)
            })
            .collect::<anyhow::Result<_>>()?;
        for (&(k, block_ids), held_out) in wave.iter().zip(solved) {
            for (&i, (e, coef)) in block_ids.iter().zip(held_out) {
                for (&row, v) in cf.test[k].iter().zip(e) {
                    fitted[i].e[row] = v;
                }
                fitted[i].coef[k] = Some(coef);
            }
        }
    }
    Ok(fitted)
}

/// A probability from a linear predictor, the predictor clipped to
/// ±[`ETA_MAX`] so it stays strictly inside (0, 1).
pub(super) fn probability(eta: f64) -> f64 {
    let eta = eta.clamp(-ETA_MAX, ETA_MAX);
    1.0 / (1.0 + (-eta).exp())
}

/// What every task of one fold shares: the design, the training rows (as a
/// 0/1 mask), and the factor of the bound's design block `¼ G + λD`.
struct FoldSystem<'a> {
    design: DesignView<'a>,
    train: Vec<f32>,
    /// The rows the fold holds out, whose probabilities it gives.
    test: &'a [usize],
    m: f64,
    factor: nalgebra::Cholesky<f64, nalgebra::Dyn>,
    /// `¼ G_jj`, the bound's curvature per design column.
    curvature: Vec<f64>,
    lambda: f64,
}

impl<'a> FoldSystem<'a> {
    fn new(
        design: DesignView<'a>,
        cf: &'a CrossFit,
        k: usize,
        lambda: f64,
    ) -> anyhow::Result<Self> {
        let (n, p) = (design.x.nrows(), design.p);
        let g = &design.gram[k];
        anyhow::ensure!(g.nrows() == p, "a fold's Gram of another design");
        let mut train = vec![0f32; n];
        for &i in &cf.train[k] {
            train[i] = 1.0;
        }
        let m = cf.train[k].len() as f64;
        let mut a = g * 0.25;
        penalize_diagonal(&mut a, 1, lambda, m);
        Ok(Self {
            design,
            train,
            test: &cf.test[k],
            m,
            factor: factor_spd(a)?,
            curvature: (0..p).map(|j| 0.25 * g[(j, j)]).collect(),
            lambda,
        })
    }

    /// The tasks `block` fitted on this fold from the marginal log-odds: each
    /// one's probabilities on the rows the fold holds out, in the fold's
    /// order, and its coefficients.
    fn fit_block(&self, block: &[&Task<'_>]) -> anyhow::Result<Vec<(Vec<f64>, DVector<f64>)>> {
        let x = self.design.x.columns(0, self.design.p);
        let (n, p) = (x.nrows(), self.design.p);
        // `¼ Xᵀ S` of every task's own columns over the training rows, in
        // one product.
        let widths: Vec<usize> = block.iter().map(|t| t.cols.len()).collect();
        let mut s = DMatrix::<f32>::zeros(n, widths.iter().sum());
        for (c, col) in block.iter().flat_map(|t| t.cols.iter()).enumerate() {
            for ((v, &sv), &w) in s.column_mut(c).iter_mut().zip(col.iter()).zip(&self.train) {
                *v = w * sv as f32;
            }
        }
        let xs_all = transposed_product_by_row_blocks(&x, &s);
        drop(s);
        let mut offset = 0;
        let tasks: Vec<TaskSystem> = block
            .iter()
            .zip(&widths)
            .map(|(task, &q)| {
                let xs = DMatrix::<f64>::from_fn(p, q, |j, a| 0.25 * xs_all[(j, offset + a)]);
                offset += q;
                TaskSystem::new(self, task, xs)
            })
            .collect::<anyhow::Result<_>>()?;
        let mut beta: Vec<DVector<f64>> = tasks.iter().map(|s| s.start.clone()).collect();
        let mut active: Vec<usize> = (0..block.len()).collect();
        for step in 1..=MAX_STEPS {
            let a = active.len();
            // η = X B over the active tasks, then each task's own columns;
            // then, in place, the residual t − p on the training rows.
            let b = DMatrix::<f32>::from_fn(p, a, |j, c| beta[active[c]][j] as f32);
            let mut r = product(&x, &b, false);
            for (c, &i) in active.iter().enumerate() {
                let mut e = r.column_mut(c);
                for (q, col) in block[i].cols.iter().enumerate() {
                    let w = beta[i][p + q] as f32;
                    if w != 0.0 {
                        for (v, &s) in e.iter_mut().zip(col.iter()) {
                            *v += w * s as f32;
                        }
                    }
                }
                for ((v, &t), &w) in e.iter_mut().zip(block[i].t).zip(&self.train) {
                    *v = w * (t as u8 as f32 - probability(*v as f64) as f32);
                }
            }
            // g = Xᵀ (t − p) on the training rows, less the ridge's pull.
            let gx32 = product(&x, &r, true);
            let mut gx = DMatrix::<f64>::from_fn(p, a, |j, c| gx32[(j, c)] as f64);
            for (c, &i) in active.iter().enumerate() {
                for j in 1..p {
                    gx[(j, c)] -= self.lambda * beta[i][j];
                }
            }
            let u = self.factor.solve(&gx);
            let mut still = Vec::with_capacity(a);
            for (c, &i) in active.iter().enumerate() {
                let s = &tasks[i];
                let delta = s.step(
                    self,
                    &block[i].cols,
                    r.column(c).as_slice(),
                    &beta[i],
                    u.column(c),
                );
                let moved = s.weighted_change(self, &delta);
                beta[i] += delta;
                if moved >= s.thr {
                    still.push(i);
                } else {
                    super::timing::logistic(step, true);
                }
            }
            active = still;
            if active.is_empty() {
                break;
            }
        }
        for _ in &active {
            super::timing::logistic(MAX_STEPS, false);
        }
        anyhow::ensure!(
            beta.iter().all(|b| b.iter().all(|v| v.is_finite())),
            "a propensity fit diverged"
        );
        // The held-out rows' probabilities, from one product over the block.
        let b = DMatrix::<f32>::from_fn(p, block.len(), |j, c| beta[c][j] as f32);
        let eta = product(&x, &b, false);
        Ok(beta
            .into_iter()
            .enumerate()
            .map(|(c, coef)| {
                let e = self
                    .test
                    .iter()
                    .map(|&i| {
                        let own: f64 = (block[c].cols.iter().enumerate())
                            .map(|(q, col)| col[i] * coef[p + q])
                            .sum();
                        probability(eta[(i, c)] as f64 + own)
                    })
                    .collect();
                (e, coef)
            })
            .collect())
    }
}

/// One task's part of a fold's system: its own columns' border of the
/// shared factor, its start and its convergence threshold.
struct TaskSystem {
    /// `¼ Xᵀ S` over the training rows, `p × q`.
    xs: DMatrix<f64>,
    /// `(¼ G + λD)⁻¹ ¼ Xᵀ S`.
    a_inv_b: DMatrix<f64>,
    /// The Schur complement `¼ SᵀS + λI − (¼ XᵀS)ᵀ (¼ G + λD)⁻¹ ¼ XᵀS`.
    schur: nalgebra::Cholesky<f64, nalgebra::Dyn>,
    /// `¼ S_jᵀ S_j`, the bound's curvature per own column.
    curvature: Vec<f64>,
    start: DVector<f64>,
    thr: f64,
}

impl TaskSystem {
    /// `xs` is the task's `¼ Xᵀ S` over the training rows.
    fn new(fold: &FoldSystem<'_>, task: &Task<'_>, xs: DMatrix<f64>) -> anyhow::Result<Self> {
        let (p, q) = (fold.design.p, task.cols.len());
        let train = &fold.train;
        let mut ss = DMatrix::<f64>::zeros(q, q);
        for (a, ca) in task.cols.iter().enumerate() {
            for (b, cb) in task.cols.iter().enumerate().take(a + 1) {
                let s: f64 = ca
                    .iter()
                    .zip(cb.iter())
                    .zip(train)
                    .map(|((&u, &v), &w)| w as f64 * u * v)
                    .sum();
                ss[(a, b)] = 0.25 * s;
                ss[(b, a)] = 0.25 * s;
            }
        }
        let a_inv_b = fold.factor.solve(&xs);
        let mut c = ss.clone() - xs.transpose() * &a_inv_b;
        penalize_diagonal(&mut c, 0, fold.lambda, fold.m);
        let schur = factor_spd(c)?;
        let curvature = (0..q).map(|j| ss[(j, j)]).collect();
        // The null model's negative log-likelihood on the training rows (half
        // its deviance), and the marginal log-odds.
        let treated: f64 = task
            .t
            .iter()
            .zip(train)
            .map(|(&t, &w)| (t as u8 as f32 * w) as f64)
            .sum();
        let q0 = (treated / fold.m.max(1.0)).clamp(1e-9, 1.0 - 1e-9);
        let null_negative_log_likelihood = -fold.m * (q0 * q0.ln() + (1.0 - q0) * (1.0 - q0).ln());
        let mut start = DVector::<f64>::zeros(p + q);
        start[0] = (q0 / (1.0 - q0)).ln();
        Ok(Self {
            xs,
            a_inv_b,
            schur,
            curvature,
            start,
            thr: THRESH * null_negative_log_likelihood.max(f64::MIN_POSITIVE),
        })
    }

    /// The bound step `[δx; δs]` for gradient `[g_x; g_s]`, `g_s` read from
    /// the residual `r` and `u = (¼ G + λD)⁻¹ g_x` given, by the Schur
    /// complement of the own columns.
    fn step(
        &self,
        fold: &FoldSystem<'_>,
        cols: &[&[f64]],
        r: &[f32],
        beta: &DVector<f64>,
        u: nalgebra::DVectorView<'_, f64>,
    ) -> DVector<f64> {
        let (p, q) = (fold.design.p, cols.len());
        let mut delta = DVector::<f64>::zeros(p + q);
        if q == 0 {
            delta.rows_mut(0, p).copy_from(&u);
            return delta;
        }
        let gs = DVector::<f64>::from_fn(q, |a, _| {
            let g: f64 = cols[a].iter().zip(r).map(|(&s, &rv)| s * rv as f64).sum();
            g - fold.lambda * beta[p + a]
        });
        let lower = self.schur.solve(&(gs - self.xs.transpose() * u));
        let upper = u - &self.a_inv_b * &lower;
        delta.rows_mut(0, p).copy_from(&upper);
        delta.rows_mut(p, q).copy_from(&lower);
        delta
    }

    /// glmnet's convergence measure of a step: the largest `¼ G_jj Δβ_j²`.
    fn weighted_change(&self, fold: &FoldSystem<'_>, delta: &DVector<f64>) -> f64 {
        fold.curvature
            .iter()
            .chain(&self.curvature)
            .zip(delta.iter())
            .map(|(h, d)| h * d * d)
            .fold(0.0, f64::max)
    }
}

/// `A B`, or `Aᵀ B` with `transposed`, by one `sgemm` whatever the shapes:
/// nalgebra's product switches to a loop of its own below a small width,
/// whose rounding differs, and a task's columns must come out the same in
/// any block (a shard batches other ligands beside it than the whole run
/// does). `Aᵀ` is read through `A`'s strides, never copied.
pub(super) fn product<SA, SB>(
    a: &Matrix<f32, Dyn, Dyn, SA>,
    b: &Matrix<f32, Dyn, Dyn, SB>,
    transposed: bool,
) -> DMatrix<f32>
where
    SA: RawStorage<f32, Dyn, Dyn>,
    SB: RawStorage<f32, Dyn, Dyn>,
{
    let (rsa, csa) = a.strides();
    let (m, k, rsa, csa) = match transposed {
        false => (a.nrows(), a.ncols(), rsa, csa),
        true => (a.ncols(), a.nrows(), csa, rsa),
    };
    let n = b.ncols();
    assert_eq!(k, b.nrows(), "product: inner dimensions differ");
    let mut c = DMatrix::<f32>::zeros(m, n);
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    let (rsb, csb) = b.strides();
    // SAFETY: the pointers and strides describe `a` (or its transpose),
    // `b` and `c` as stored, and `c` is not aliased.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            rsa as isize,
            csa as isize,
            b.as_ptr(),
            rsb as isize,
            csb as isize,
            0.0,
            c.as_mut_ptr(),
            1,
            m as isize,
        );
    }
    c
}

/// Rows summed per block of [`transposed_product_by_row_blocks`].
const ROWS_PER_BLOCK: usize = 8192;

/// `Aᵀ B` over the shared row index (`a` is `n × p`, `b` `n × w`): each
/// block of rows by one f32 [`product`], the blocks run in parallel and
/// summed in f64 in block order (the same sum however they ran), so the
/// sum over many rows keeps f64 precision (the bound's border `¼ Xᵀ S`
/// enters a Schur complement, where cancellation would magnify f32
/// rounding).
pub(super) fn transposed_product_by_row_blocks<SA>(
    a: &Matrix<f32, Dyn, Dyn, SA>,
    b: &DMatrix<f32>,
) -> DMatrix<f64>
where
    SA: RawStorage<f32, Dyn, Dyn> + Sync,
{
    let (n, p, w) = (a.nrows(), a.ncols(), b.ncols());
    let starts: Vec<usize> = (0..n).step_by(ROWS_PER_BLOCK).collect();
    let parts: Vec<DMatrix<f32>> = starts
        .par_iter()
        .map(|&start| {
            let rows = ROWS_PER_BLOCK.min(n - start);
            product(&a.rows(start, rows), &b.rows(start, rows), true)
        })
        .collect();
    let mut sum = DMatrix::<f64>::zeros(p, w);
    for part in parts {
        for (s, &v) in sum.iter_mut().zip(part.iter()) {
            *s += v as f64;
        }
    }
    sum
}
