//! Nuisance regressions for the overlap estimator: a ridge regression that
//! borders a precomputed Gram matrix, with the intercept (column 0)
//! unpenalized, and the row kernels the nuisance fits share. The propensity's
//! logistic ridge is fitted in [`super::batched_propensity`].

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

pub(super) fn standardize(c: &[f64]) -> Vec<f64> {
    let n = c.len().max(1) as f64;
    let mean = c.iter().sum::<f64>() / n;
    let sd = (c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    if sd > 1e-12 {
        c.iter().map(|v| (v - mean) / sd).collect()
    } else {
        vec![0.0; c.len()]
    }
}

/// The cross-products a fold's outcome ridge needs beyond its Gram:
/// `[X | cols]ᵀ cols` and `[X | cols]ᵀ y` over the fold's training rows.
pub(super) struct FoldProducts {
    a: DMatrix<f64>,
    b: DVector<f64>,
}

/// [`FoldProducts`] of every fold in one pass over the rows: each row adds to
/// its own fold's sums, and a fold's training sums are the total less its
/// own, as for the Grams. `X` is the first `p` columns of `x`.
pub(super) fn fold_products(
    x: &DMatrix<f32>,
    p: usize,
    cols: &[&[f64]],
    y: &[f64],
    fold: &[u8],
    k: usize,
) -> Vec<FoldProducts> {
    use super::crossfit::ROW_BLOCK;
    debug_assert!(p <= x.ncols());
    let q = cols.len();
    let d = p + q;
    let rows: Vec<usize> = (0..x.nrows()).collect();
    let empty = || -> Vec<(DMatrix<f64>, DVector<f64>)> {
        vec![(DMatrix::zeros(d, q), DVector::zeros(d)); k]
    };
    let partial: Vec<Vec<(DMatrix<f64>, DVector<f64>)>> = rows
        .par_chunks(8192)
        .map(|rows| {
            let mut sums = empty();
            let mut buf: Vec<f64> = Vec::new();
            for block in rows.chunks(ROW_BLOCK) {
                gather_design_rows(x, p, cols, block, &mut buf);
                for (zi, &i) in buf.chunks_exact(d.max(1)).zip(block) {
                    if fold[i] == super::crossfit::LEFT_OUT {
                        continue;
                    }
                    let (a, b) = &mut sums[fold[i] as usize];
                    let yi = y[i];
                    for r in 0..d {
                        b[r] += zi[r] * yi;
                    }
                    for c in 0..q {
                        let zc = zi[p + c];
                        let out = a.column_mut(c);
                        for (o, &z) in out.into_iter().zip(zi) {
                            *o += z * zc;
                        }
                    }
                }
            }
            sums
        })
        .collect();
    let mut per_fold = empty();
    for sums in partial {
        for ((a, b), (pa, pb)) in per_fold.iter_mut().zip(sums) {
            *a += pa;
            *b += pb;
        }
    }
    let mut total = (DMatrix::<f64>::zeros(d, q), DVector::<f64>::zeros(d));
    for (a, b) in &per_fold {
        total.0 += a;
        total.1 += b;
    }
    per_fold
        .into_iter()
        .map(|(a, b)| FoldProducts {
            a: &total.0 - a,
            b: &total.1 - b,
        })
        .collect()
}

/// Ridge regression of `y` on `[X | cols]` over `n_train` training rows,
/// bordering their precomputed `XᵀX` with the extra columns' cross-products
/// ([`fold_products`]). The intercept (column 0) is unpenalized. Returns
/// the `p + q` coefficients and the penalized Gram, from which a tile's
/// leave-out solve takes its rows' block.
pub(super) fn ridge_bordered(
    xtx: &DMatrix<f64>,
    products: &FoldProducts,
    n_train: usize,
    ridge: f64,
) -> anyhow::Result<(DVector<f64>, DMatrix<f64>)> {
    let p = xtx.nrows();
    let FoldProducts { a, b } = products;
    let d = a.nrows();
    let q = a.ncols();
    debug_assert_eq!(d, p + q);
    let mut g = DMatrix::<f64>::zeros(d, d);
    g.view_mut((0, 0), (p, p)).copy_from(xtx);
    for c in 0..q {
        for r in 0..d {
            g[(r, p + c)] = a[(r, c)];
            g[(p + c, r)] = a[(r, c)];
        }
    }
    penalize_diagonal(&mut g, 1, ridge, n_train as f64);
    let beta = factor_spd(g.clone())?.solve(b);
    Ok((beta, g))
}

/// Rows `rows` of `[X | cols]`, row-major in f64, gathered a cache-sized
/// block at a time: `x` is column-major.
pub(super) fn gather_design_rows(
    x: &DMatrix<f32>,
    p: usize,
    cols: &[&[f64]],
    rows: &[usize],
    z: &mut Vec<f64>,
) {
    use super::crossfit::ROW_BLOCK;
    let d = p + cols.len();
    z.clear();
    z.resize(rows.len() * d, 0.0);
    if d == 0 {
        return;
    }
    let columns: Vec<&[f32]> = (0..p)
        .map(|j| {
            let start = j * x.nrows();
            &x.as_slice()[start..start + x.nrows()]
        })
        .collect();
    for (out, block) in z.chunks_mut(ROW_BLOCK * d).zip(rows.chunks(ROW_BLOCK)) {
        for (j, col) in columns.iter().enumerate() {
            for (zr, &i) in out.chunks_exact_mut(d).zip(block) {
                zr[j] = col[i] as f64;
            }
        }
        for (c, col) in cols.iter().enumerate() {
            for (zr, &i) in out.chunks_exact_mut(d).zip(block) {
                zr[p + c] = col[i];
            }
        }
    }
}

/// `Σ_r w_r z_r z_rᵀ`, the `z_r` contiguous in `rows`, a tile of rows at a
/// time as one matrix product `Z_tᵀ (W_t Z_t)` (a blocked kernel instead of
/// one outer product per row): the Grams of the design's rows
/// ([`super::crossfit::Design::leaving_out`]).
pub(super) fn weighted_gram(rows: &[f64], d: usize, w: &[f64]) -> DMatrix<f64> {
    let mut h = DMatrix::<f64>::zeros(d, d);
    if d == 0 {
        return h;
    }
    let mut scaled = vec![0.0; GRAM_TILE * d];
    for (tile, wt) in rows.chunks(GRAM_TILE * d).zip(w.chunks(GRAM_TILE)) {
        let r = wt.len();
        for ((s, z), &wr) in scaled.chunks_exact_mut(d).zip(tile.chunks_exact(d)).zip(wt) {
            for (a, &b) in s.iter_mut().zip(z) {
                *a = wr * b;
            }
        }
        // Column-major views: `zt` is `d × r` (row r of the tile is its
        // column r), `zw` the `r × d` weighted rows.
        let zt = nalgebra::DMatrixView::from_slice(tile, d, r);
        let zw = nalgebra::DMatrixView::from_slice_with_strides(&scaled[..r * d], r, d, d, 1);
        h.gemm(1.0, &zt, &zw, 1.0);
    }
    h
}

/// Rows of a [`weighted_gram`] tile: the tile and its weighted copy stay in
/// cache while one matrix product adds them in.
const GRAM_TILE: usize = 256;

/// The ridge `ridge` on the diagonal of `a` from index `from` on (an
/// intercept before it is left free), and on all of it a jitter relative to
/// the `rows` summed: a column absent from the training rows (a modifier
/// no training row has) would otherwise make the system singular. What
/// every nuisance system carries.
pub(super) fn penalize_diagonal(a: &mut DMatrix<f64>, from: usize, ridge: f64, rows: f64) {
    for j in 0..a.nrows() {
        let penalty = if j >= from { ridge } else { 0.0 };
        a[(j, j)] += penalty + 1e-9 * rows.max(1.0);
    }
}

pub(super) fn factor_spd(
    a: DMatrix<f64>,
) -> anyhow::Result<nalgebra::Cholesky<f64, nalgebra::Dyn>> {
    let d = a.nrows();
    match a.clone().cholesky() {
        Some(ch) => Ok(ch),
        None => {
            let mut a = a;
            let bump = 1e-6 * (0..d).map(|j| a[(j, j)].abs()).fold(1.0, f64::max);
            for j in 0..d {
                a[(j, j)] += bump;
            }
            a.cholesky()
                .ok_or_else(|| anyhow::anyhow!("nuisance system is not positive definite"))
        }
    }
}
