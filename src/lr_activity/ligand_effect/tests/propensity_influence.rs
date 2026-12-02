//! The propensity's infinitesimal jackknife: its tile shifts are the
//! one-step Newton shifts of the penalized logistic fit, and they track a
//! refit without the tile.

use crate::lr_activity::ligand_effect::batched_propensity::{fit_tasks, probability, Task};
use crate::lr_activity::ligand_effect::crossfit::{CrossFit, Design};
use crate::lr_activity::ligand_effect::propensity_influence::PropensityInfluence;
use nalgebra::{DMatrix, DVector};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// `n` rows of an intercept and three confounders in five folds of 40
/// tiles, an exposure on the first two, and an own column.
fn world(n: usize, seed: u64) -> (DMatrix<f32>, CrossFit, Vec<bool>, Vec<f64>) {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };
    let x = DMatrix::<f32>::from_fn(n, 4, |_, j| if j == 0 { 1.0 } else { normal() as f32 });
    let own: Vec<f64> = (0..n).map(|_| normal()).collect();
    let cf = CrossFit::new(
        (0..n).map(|i| ((i / 10) % 5) as u8).collect(),
        5,
        (0..n as u32).map(|i| i / 10).collect(),
    );
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xabc);
    let t = (0..n)
        .map(|i| {
            let eta = -0.3 + 0.8 * x[(i, 1)] as f64 - 0.5 * x[(i, 2)] as f64 + 0.4 * own[i];
            rng.random::<f64>() < 1.0 / (1.0 + (-eta).exp())
        })
        .collect();
    (x, cf, t, own)
}

/// The shift `−Σ_k g_kᵀ H_k⁻¹ s_kc` against the same algebra done densely
/// from the fitted coefficients, for a held-out sensitivity `a`.
#[test]
fn the_tile_shifts_are_the_one_step_newton_shifts() {
    let (x, cf, t, own) = world(1200, 1);
    let design = Design::new(x, &cf);
    let task = Task {
        t: &t,
        cols: vec![&own],
    };
    let lambda = 1.0;
    let fit = fit_tasks(
        design.view(),
        &cf,
        std::slice::from_ref(&task),
        lambda,
        None,
    )
    .unwrap()
    .pop()
    .unwrap();
    let inf =
        PropensityInfluence::new(design.view(), &cf, (&t, &[&own]), &fit.coef, lambda).unwrap();
    let n = t.len();
    let a: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) / 100.0).collect();
    let column = DMatrix::<f32>::from_fn(n, 1, |i, _| a[i] as f32);
    let got: Vec<f64> = inf
        .tile_shifts(design.view(), &[&own], &cf, &column)
        .iter()
        .copied()
        .collect();
    // dense: per fold, H, the tiles' scores and g
    let xd = |i: usize| -> DVector<f64> {
        DVector::from_iterator(5, (0..4).map(|j| design.x[(i, j)] as f64).chain([own[i]]))
    };
    let mut want = vec![0.0; cf.n_clusters()];
    for k in 0..cf.k {
        let beta = fit.coef[k].as_ref().unwrap();
        let mut h = DMatrix::<f64>::zeros(5, 5);
        let mut s = DMatrix::<f64>::zeros(5, cf.n_clusters());
        for &i in &cf.train[k] {
            let v = xd(i);
            let e = probability(v.dot(beta));
            h += &v * v.transpose() * (e * (1.0 - e));
            let r = t[i] as u8 as f64 - e;
            let mut col = s.column_mut(cf.cluster[i] as usize);
            col += &v * r;
        }
        for j in 1..5 {
            h[(j, j)] += lambda;
        }
        let g: DVector<f64> = cf.test[k].iter().map(|&i| xd(i) * a[i]).sum();
        let u = h.cholesky().unwrap().solve(&s);
        for (c, m) in (u.transpose() * g).iter().enumerate() {
            want[c] -= m;
        }
    }
    for (c, (g, w)) in got.iter().zip(&want).enumerate() {
        // the sensitivities and rows enter in f32
        assert!((g - w).abs() < 1e-4 * (1.0 + w.abs()), "tile {c}: {g} {w}");
    }
}

/// Deleting a tile and refitting moves a held-out sum of linear predictors
/// about as the infinitesimal jackknife says, to first order.
#[test]
fn a_tile_shift_tracks_a_refit_without_the_tile() {
    let (x, cf, t, own) = world(3000, 2);
    let design = Design::new(x, &cf);
    let task = Task {
        t: &t,
        cols: vec![&own],
    };
    let lambda = 1.0;
    let fit = fit_tasks(
        design.view(),
        &cf,
        std::slice::from_ref(&task),
        lambda,
        None,
    )
    .unwrap()
    .pop()
    .unwrap();
    let inf =
        PropensityInfluence::new(design.view(), &cf, (&t, &[&own]), &fit.coef, lambda).unwrap();
    // the held-out rows of fold 0, each a sensitivity of 1 / n₀
    let n = t.len();
    let held: Vec<usize> = cf.test[0].clone();
    let mut a = vec![0.0; n];
    for &i in &held {
        a[i] = 1.0 / held.len() as f64;
    }
    let column = DMatrix::<f32>::from_fn(n, 1, |i, _| a[i] as f32);
    let shifts: Vec<f64> = inf
        .tile_shifts(design.view(), &[&own], &cf, &column)
        .iter()
        .copied()
        .collect();
    let eta = |beta: &DVector<f64>, i: usize| -> f64 {
        (0..4)
            .map(|j| design.x[(i, j)] as f64 * beta[j])
            .sum::<f64>()
            + own[i] * beta[4]
    };
    let mean_eta =
        |beta: &DVector<f64>| held.iter().map(|&i| eta(beta, i)).sum::<f64>() / held.len() as f64;
    let full = mean_eta(fit.coef[0].as_ref().unwrap());
    // a tile fold 0 trains on: its rows out of every fold, refitted
    let tile = cf.cluster[cf.train[0][0]];
    let out: Vec<usize> = (0..n).filter(|&i| cf.cluster[i] == tile).collect();
    let cf_less = cf.leaving_out(&out);
    let design_less = design.leaving_out(&cf, &out);
    let refit = fit_tasks(
        design_less.view(),
        &cf_less,
        std::slice::from_ref(&task),
        lambda,
        None,
    )
    .unwrap()
    .pop()
    .unwrap();
    let moved = mean_eta(refit.coef[0].as_ref().unwrap()) - full;
    let predicted = shifts[tile as usize];
    assert!(moved.abs() > 1e-4, "the tile moves the fit: {moved}");
    assert!(
        (predicted - moved).abs() < 0.3 * moved.abs(),
        "predicted {predicted}, refit {moved}"
    );
}
