//! The batched propensity solve: a batch fits each task as it would be fitted
//! alone, a task's own columns are fitted as design columns would be, and a
//! planted propensity is recovered.

use crate::lr_activity::ligand_effect::batched_propensity::{fit_tasks, Task};
use crate::lr_activity::ligand_effect::crossfit::{CrossFit, Design};
use crate::lr_activity::ligand_effect::overlap::Propensity;
use nalgebra::DMatrix;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// A test world: its design rows, folds, and each exposure with its true
/// propensity.
type World = (DMatrix<f32>, CrossFit, Vec<Vec<bool>>, Vec<Vec<f64>>);

/// `n` rows of an intercept and three confounders, five folds, and an
/// exposure per `slopes` entry on the first confounder.
fn world(n: usize, slopes: &[f64], seed: u64) -> World {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };
    let x = DMatrix::<f32>::from_fn(n, 4, |_, j| if j == 0 { 1.0 } else { normal() as f32 });
    let cf = CrossFit::new(
        (0..n).map(|i| (i % 5) as u8).collect(),
        5,
        (0..n as u32).map(|i| i % 40).collect(),
    );
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x5eed);
    let (mut ts, mut truths) = (Vec::new(), Vec::new());
    for &b in slopes {
        let truth: Vec<f64> = (0..n)
            .map(|i| 1.0 / (1.0 + (-(-0.4 + b * x[(i, 1)] as f64 - 0.5 * x[(i, 2)] as f64)).exp()))
            .collect();
        ts.push(truth.iter().map(|&p| rng.random::<f64>() < p).collect());
        truths.push(truth);
    }
    (x, cf, ts, truths)
}

fn largest_gap(a: &Propensity, b: &Propensity) -> f64 {
    a.e.iter()
        .zip(&b.e)
        .map(|(u, v)| (u - v).abs())
        .fold(0.0, f64::max)
}

/// Fitted together or one at a time, each task gets the same propensity, to
/// the bit: a shard batches other ligands beside a ligand than the whole run.
/// The batch has more tasks than nalgebra's small-product width.
#[test]
fn a_batch_fits_each_task_as_alone() {
    let (x, cf, ts, _) = world(1500, &[0.5, 1.0, -1.5, 2.0, 0.0], 1);
    let design = Design::new(x, &cf);
    let tasks: Vec<Task<'_>> = ts
        .iter()
        .map(|t| Task {
            t,
            cols: Vec::new(),
        })
        .collect();
    let together = fit_tasks(design.view(), &cf, &tasks, 1.0, None).unwrap();
    for (task, joint) in tasks.iter().zip(&together) {
        let alone = fit_tasks(design.view(), &cf, std::slice::from_ref(task), 1.0, None).unwrap();
        assert_eq!(alone[0].e, joint.e);
    }
}

/// A task's own column, bordered onto the shared design, fits as it would
/// as a column of the design.
#[test]
fn own_columns_fit_as_design_columns() {
    let (x, cf, ts, _) = world(1500, &[1.0], 2);
    let own: Vec<f64> = (0..x.nrows()).map(|i| x[(i, 3)] as f64).collect();
    let with_own = Design::new(x.clone(), &cf);
    let without = Design::new(x.columns(0, 3).clone_owned(), &cf);
    let in_design = fit_tasks(
        with_own.view(),
        &cf,
        &[Task {
            t: &ts[0],
            cols: Vec::new(),
        }],
        1.0,
        None,
    )
    .unwrap();
    let bordered = fit_tasks(
        without.view(),
        &cf,
        &[Task {
            t: &ts[0],
            cols: vec![&own],
        }],
        1.0,
        None,
    )
    .unwrap();
    let gap = largest_gap(&in_design[0], &bordered[0]);
    assert!(gap < 1e-2, "{gap}");
}

/// The cross-fitted probabilities track a planted propensity, and stay
/// strictly inside (0, 1).
#[test]
fn a_planted_propensity_is_recovered() {
    let (x, cf, ts, truths) = world(6000, &[1.2], 3);
    let design = Design::new(x, &cf);
    let fitted = fit_tasks(
        design.view(),
        &cf,
        &[Task {
            t: &ts[0],
            cols: Vec::new(),
        }],
        1.0,
        None,
    )
    .unwrap();
    let e = &fitted[0].e;
    let mean_gap = e
        .iter()
        .zip(&truths[0])
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / e.len() as f64;
    assert!(mean_gap < 0.03, "{mean_gap}");
    assert!(e.iter().all(|&p| p > 0.0 && p < 1.0));
}
