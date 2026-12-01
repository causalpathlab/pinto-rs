//! Many propensities on one design and one set of folds, fitted together:
//! every ligand's exposure at every threshold of a stratum, in one solve.
//!
//! Each task is a ridge logistic regression of its exposure `t` on the
//! design `X` and a few columns of its own `S` (own ligand, niche), cross-
//! fitted over the folds. The tasks differ in `t` and `S`; they share `X`,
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
//! that has converged leaves the block. Convergence is glmnet's criterion at
//! a propensity's tolerance: the largest change of a coefficient's weighted
//! contribution, `¼ G_jj Δβ_j²`, below [`THRESH`] of the null deviance.

use super::crossfit::{CrossFit, DesignView, LEFT_OUT};
use super::memory::pair_memory_budget;
use super::regression::factor_spd;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Tasks stepped together: the rows of a block are `n × BLOCK` floats.
const BLOCK: usize = 16;

/// Bytes a block holds per receiver: its tasks' own columns (two each),
/// linear predictors, residuals and held-out predictors, in f32.
const BLOCK_BYTES_PER_ROW: usize = BLOCK * (2 + 1 + 1 + 1) * 4;

/// Convergence, as a fraction of the null deviance (glmnet's `thresh`, whose
/// default is 1e-7): a propensity is read for its fitted probabilities,
/// which this leaves settled to about the fourth decimal.
const THRESH: f64 = 1e-4;

/// Bound steps a task may take at most.
const MAX_STEPS: usize = 100;

/// A linear predictor beyond this is clipped, so the probability stays
/// strictly inside (0, 1) and coefficients do not wander off toward it.
const ETA_MAX: f32 = 30.0;

/// One propensity to fit: the exposure of each row and the task's own
/// columns (standardized), beside the design.
pub struct Task<'a> {
    pub t: &'a [bool],
    pub cols: Vec<&'a [f64]>,
}

/// A fitted propensity: each row's cross-fitted probability, from the fold
/// that holds it out.
pub struct Fitted {
    pub e: Vec<f64>,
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
) -> anyhow::Result<Vec<Fitted>> {
    let n = design.x.nrows();
    for task in tasks {
        anyhow::ensure!(task.t.len() == n, "row count mismatch");
        anyhow::ensure!(task.cols.iter().all(|c| c.len() == n), "row count mismatch");
    }
    // `Xᵀ` held once, contiguous, so `Xᵀ R` is one matrix product (a product
    // against a transposed view would be column dot products).
    let xt = design.x.columns(0, design.p).transpose();
    let folds: Vec<Option<FoldSystem<'_>>> = (0..cf.k)
        .map(|k| match cf.test[k].is_empty() {
            true => Ok(None),
            false => FoldSystem::new(design, &xt, cf, k, lambda).map(Some),
        })
        .collect::<anyhow::Result<_>>()?;
    // Every fold's blocks, solved side by side as far as memory allows: a
    // block holds a few receiver-length columns per task.
    let ids: Vec<usize> = (0..tasks.len()).collect();
    let units: Vec<(usize, &[usize])> = (0..cf.k)
        .filter(|&k| folds[k].is_some())
        .flat_map(|k| ids.chunks(BLOCK).map(move |b| (k, b)))
        .collect();
    let at_once = (pair_memory_budget(budget) / (BLOCK_BYTES_PER_ROW * n).max(1)).max(1);
    let mut held_out: Vec<Vec<Option<Solved>>> = vec![vec![None; tasks.len()]; cf.k];
    for wave in units.chunks(at_once) {
        let solved: Vec<Vec<Solved>> = wave
            .par_iter()
            .map(|&(k, block_ids)| {
                let block: Vec<&Task<'_>> = block_ids.iter().map(|&i| &tasks[i]).collect();
                folds[k]
                    .as_ref()
                    .expect("a fold with rows")
                    .fit_block(&block)
            })
            .collect::<anyhow::Result<_>>()?;
        for (&(k, block_ids), s) in wave.iter().zip(solved) {
            for (&i, e) in block_ids.iter().zip(s) {
                held_out[k][i] = Some(e);
            }
        }
    }
    let per_fold = held_out;
    let mut fitted: Vec<Fitted> = tasks.iter().map(|_| Fitted { e: vec![0.0; n] }).collect();
    for (k, solved) in per_fold.into_iter().enumerate() {
        for (f, s) in fitted.iter_mut().zip(solved) {
            let Some(held_out) = s else { continue };
            for (&i, e) in cf.test[k].iter().zip(held_out) {
                f.e[i] = e;
            }
        }
    }
    Ok(fitted)
}

/// A task fitted on one fold: the probability of each row the fold holds
/// out, in the fold's order.
type Solved = Vec<f64>;

/// What every task of one fold shares: the design, the training rows (as a
/// 0/1 mask), and the factor of the bound's design block `¼ G + λD`.
struct FoldSystem<'a> {
    design: DesignView<'a>,
    /// The design's first `p` columns, transposed: `p × n`.
    xt: &'a DMatrix<f32>,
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
        xt: &'a DMatrix<f32>,
        cf: &'a CrossFit,
        k: usize,
        lambda: f64,
    ) -> anyhow::Result<Self> {
        let p = design.p;
        let g = &design.gram[k];
        anyhow::ensure!(g.nrows() == p, "a fold's Gram of another design");
        let train: Vec<f32> = cf
            .fold
            .iter()
            .map(|&f| (f != LEFT_OUT && f as usize != k) as u8 as f32)
            .collect();
        let m = cf.train[k].len() as f64;
        let mut a = g * 0.25;
        for j in 1..p {
            a[(j, j)] += lambda;
        }
        for j in 0..p {
            a[(j, j)] += 1e-9 * m;
        }
        Ok(Self {
            design,
            xt,
            train,
            test: &cf.test[k],
            m,
            factor: factor_spd(a)?,
            curvature: (0..p).map(|j| 0.25 * g[(j, j)]).collect(),
            lambda,
        })
    }

    /// The tasks `block` fitted on this fold from the marginal log-odds: each
    /// one's probabilities on the rows the fold holds out.
    fn fit_block(&self, block: &[&Task<'_>]) -> anyhow::Result<Vec<Solved>> {
        let x = self.design.x.columns(0, self.design.p);
        let (n, p) = (x.nrows(), self.design.p);
        // `¼ Xᵀ S` of every task's own columns over the training rows, in
        // one product.
        let widths: Vec<usize> = block.iter().map(|t| t.cols.len()).collect();
        let width: usize = widths.iter().sum();
        let mut s = DMatrix::<f32>::zeros(n, width);
        for (c, col) in block.iter().flat_map(|t| t.cols.iter()).enumerate() {
            for ((v, &sv), &w) in s.column_mut(c).iter_mut().zip(col.iter()).zip(&self.train) {
                *v = w * sv as f32;
            }
        }
        let xs_all = product_by_row_blocks(self.xt, &s);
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
        let mut steps = vec![0usize; block.len()];
        for _ in 0..MAX_STEPS {
            if active.is_empty() {
                break;
            }
            let a = active.len();
            // η = X B over the active tasks, then each task's own columns.
            let b = DMatrix::<f32>::from_fn(p, a, |j, c| beta[active[c]][j] as f32);
            let mut eta = product(&x, &b);
            let mut r = DMatrix::<f32>::zeros(n, a);
            for (c, &i) in active.iter().enumerate() {
                let cols = &block[i].cols;
                let mut e = eta.column_mut(c);
                for (q, col) in cols.iter().enumerate() {
                    let w = beta[i][p + q] as f32;
                    if w != 0.0 {
                        for (v, &s) in e.iter_mut().zip(col.iter()) {
                            *v += w * s as f32;
                        }
                    }
                }
                let t = block[i].t;
                for (row, ((rv, &ev), &tr)) in
                    r.column_mut(c).iter_mut().zip(e.iter()).zip(t).enumerate()
                {
                    let eta = ev.clamp(-ETA_MAX, ETA_MAX);
                    let prob = 1.0 / (1.0 + (-eta).exp());
                    *rv = self.train[row] * (tr as u8 as f32 - prob);
                }
            }
            // g = Xᵀ (t − p) on the training rows, less the ridge's pull.
            let gx32 = product(self.xt, &r);
            let mut gx = DMatrix::<f64>::from_fn(p, a, |j, c| gx32[(j, c)] as f64);
            for (c, &i) in active.iter().enumerate() {
                for j in 1..p {
                    gx[(j, c)] -= self.lambda * beta[i][j];
                }
            }
            let u = self.factor.solve(&gx);
            let mut still = Vec::with_capacity(a);
            for (c, &i) in active.iter().enumerate() {
                steps[i] += 1;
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
                    super::timing::logistic(steps[i], true);
                }
            }
            active = still;
        }
        for &i in &active {
            super::timing::logistic(steps[i], false);
        }
        anyhow::ensure!(
            beta.iter().all(|b| b.iter().all(|v| v.is_finite())),
            "a propensity fit diverged"
        );
        // The held-out rows' probabilities, from one product over the block.
        let b = DMatrix::<f32>::from_fn(p, block.len(), |j, c| beta[c][j] as f32);
        let eta = product(&x, &b);
        Ok(beta
            .into_iter()
            .enumerate()
            .map(|(c, coef)| {
                self.test
                    .iter()
                    .map(|&i| {
                        let own: f64 = block[c]
                            .cols
                            .iter()
                            .enumerate()
                            .map(|(q, col)| col[i] * coef[p + q])
                            .sum();
                        let v = (eta[(i, c)] as f64 + own).clamp(-ETA_MAX as f64, ETA_MAX as f64);
                        1.0 / (1.0 + (-v).exp())
                    })
                    .collect()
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
        for j in 0..q {
            c[(j, j)] += fold.lambda + 1e-9 * fold.m;
        }
        let schur = factor_spd(c)?;
        let curvature = (0..q).map(|j| ss[(j, j)]).collect();
        // The null deviance of the training rows, and the marginal log-odds.
        let treated: f64 = task
            .t
            .iter()
            .zip(train)
            .map(|(&t, &w)| (t as u8 as f32 * w) as f64)
            .sum();
        let q0 = (treated / fold.m.max(1.0)).clamp(1e-9, 1.0 - 1e-9);
        let null_deviance = -fold.m * (q0 * q0.ln() + (1.0 - q0) * (1.0 - q0).ln());
        let mut start = DVector::<f64>::zeros(p + q);
        start[0] = (q0 / (1.0 - q0)).ln();
        Ok(Self {
            xs,
            a_inv_b,
            schur,
            curvature,
            start,
            thr: THRESH * null_deviance.max(f64::MIN_POSITIVE),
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

/// `A B` by one `sgemm`, whatever the shapes: nalgebra's product switches
/// to a loop of its own below a small width, whose rounding differs, and a
/// task's columns must come out the same in any block (a shard batches
/// other ligands beside it than the whole run does).
fn product<S: nalgebra::RawStorage<f32, nalgebra::Dyn, nalgebra::Dyn>>(
    a: &nalgebra::Matrix<f32, nalgebra::Dyn, nalgebra::Dyn, S>,
    b: &DMatrix<f32>,
) -> DMatrix<f32> {
    let (m, k, n) = (a.nrows(), a.ncols(), b.ncols());
    assert_eq!(k, b.nrows(), "product: inner dimensions differ");
    let mut c = DMatrix::<f32>::zeros(m, n);
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    let (rsa, csa) = a.strides();
    let (rsb, csb) = b.strides();
    // SAFETY: the pointers and strides describe `a`, `b` and `c` as stored,
    // and `c` is not aliased.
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

/// Rows summed per block of [`product_by_row_blocks`].
const ROWS_PER_BLOCK: usize = 8192;

/// `Aᵀ`'s product with `B` over the shared row index, `a_t` being `A`
/// transposed (`p × n`) and `b` `n × w`: each block of rows by one f32
/// [`product`], the blocks summed in f64, so the sum over many rows keeps
/// f64 precision (the bound's border `¼ Xᵀ S` enters a Schur complement,
/// where cancellation would magnify f32 rounding).
fn product_by_row_blocks(a_t: &DMatrix<f32>, b: &DMatrix<f32>) -> DMatrix<f64> {
    let (p, n, w) = (a_t.nrows(), a_t.ncols(), b.ncols());
    let mut sum = DMatrix::<f64>::zeros(p, w);
    for start in (0..n).step_by(ROWS_PER_BLOCK) {
        let rows = ROWS_PER_BLOCK.min(n - start);
        let part = product(
            &a_t.columns(start, rows),
            &b.rows(start, rows).clone_owned(),
        );
        for (s, &v) in sum.iter_mut().zip(part.iter()) {
            *s += v as f64;
        }
    }
    sum
}
