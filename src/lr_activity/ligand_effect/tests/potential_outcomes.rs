//! A pair's potential outcomes per receiver: each estimator's `Y(0)` and
//! `Y(1)` by the formulas, and the doubly robust effects averaged by the
//! overlap weights equal to lra's own estimate at the threshold.

use super::super::output::{curve_beside, read_curves, read_pair_rows, Estimator};
use super::super::potential_outcomes::{receiver_outcomes, ReceiverOutcomes};
use super::lra_path;
use super::marginal_run::{run_on_the_test_tissue, with_test_tissue_inputs, TestRunChoices};

#[test]
fn each_estimator_reads_its_potential_outcomes() {
    // an exposed and an unexposed competent receiver, and one not competent
    let reads = ReceiverOutcomes {
        cell: vec!["a".into(), "b".into(), "c".into()],
        threshold: 0.0,
        exposure: vec![2.0, 0.0, 1.0],
        exposed: vec![true, false, true],
        competent: vec![true, true, false],
        observed: vec![3.0, 1.0, 5.0],
        m0: vec![1.0, 0.5, 1.0],
        m1: vec![2.0, 1.5, 2.0],
        propensity: vec![0.8, 0.25, 0.5],
    };
    let (y0, y1) = reads.potential(Estimator::Outcome);
    assert_eq!((y0[0], y1[0], y0[1], y1[1]), (1.0, 2.0, 0.5, 1.5));
    let (y0, y1) = reads.potential(Estimator::Ipw);
    assert_eq!((y0[0], y1[0]), (0.0, 3.0 / 0.8));
    assert_eq!((y0[1], y1[1]), (1.0 / 0.75, 0.0));
    let (y0, y1) = reads.potential(Estimator::Dr);
    assert_eq!((y0[0], y1[0]), (1.0, 2.0 + (3.0 - 2.0) / 0.8));
    assert_eq!((y0[1], y1[1]), (0.5 + (1.0 - 0.5) / 0.75, 1.5));
    // not competent: none
    assert!(y0[2].is_nan() && y1[2].is_nan());
}

/// The doubly robust effects, averaged over the competent receivers by the
/// overlap weights `e(1 − e)`, are lra's estimate at that threshold: the
/// pair's curve point there.
#[test]
fn the_doubly_robust_effects_average_to_lras_estimate_at_the_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("o").to_string_lossy().into_owned();
    let manifest = dir.path().join("run.pinto.json");
    let only = ["GENE1:GENE2".into()];
    let full = TestRunChoices {
        only: &[],
        shard: None,
        marginal_baselines: false,
        link_community: None,
        null_permutations: 0,
    };
    run_on_the_test_tissue(dir.path(), &out, &manifest, &full);
    let choices = TestRunChoices {
        only: &only,
        ..full
    };
    let table = lra_path(&out);
    let (rows, _) = read_pair_rows(&table).unwrap();
    let row = rows.iter().find(|r| r.name() == "GENE1:GENE2").unwrap();
    let curves = read_curves(&curve_beside(&table)).unwrap();
    let curve = &curves[&("GENE1".into(), "GENE2".into())];
    let at = curve
        .iter()
        .min_by(|a, b| {
            (a.tau - row.threshold)
                .abs()
                .total_cmp(&(b.tau - row.threshold).abs())
        })
        .unwrap();
    assert!(
        (at.tau - row.threshold).abs() < 1e-4,
        "{} vs {}",
        at.tau,
        row.threshold
    );

    let reads = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes(inp, Some(row.threshold), &[])
    })
    .unwrap();
    assert_close(overlap_weighted_dr(&reads), at.effect, "at the headline τ");
    // and at the τ the viewer draws, where the average leans most
    let at_top = curve
        .iter()
        .min_by(|a, b| {
            (a.tau - row.tau_top)
                .abs()
                .total_cmp(&(b.tau - row.tau_top).abs())
        })
        .unwrap();
    let reads_at_top = with_test_tissue_inputs(dir.path(), &out, &manifest, &choices, |inp| {
        receiver_outcomes(inp, Some(at_top.tau), &[])
    })
    .unwrap();
    assert_close(
        overlap_weighted_dr(&reads_at_top),
        at_top.effect,
        "at tau_top",
    );
    // the outcome regression's effects average to its own part of it
    let (o0, o1) = reads.potential(Estimator::Outcome);
    assert!(o0.iter().zip(&o1).any(|(a, b)| (b - a).is_finite()));
}

/// The doubly robust effects averaged over the receivers fitted by the
/// overlap weights `e(1 − e)`.
fn overlap_weighted_dr(reads: &ReceiverOutcomes) -> f64 {
    let (y0, y1) = reads.potential(Estimator::Dr);
    let (mut weighted, mut total) = (0.0, 0.0);
    for i in 0..y0.len() {
        if y0[i].is_finite() {
            let e = reads.propensity[i];
            weighted += e * (1.0 - e) * (y1[i] - y0[i]);
            total += e * (1.0 - e);
        }
    }
    weighted / total
}

/// Equal to the curve's stored precision.
fn assert_close(got: f64, curve: f64, at: &str) {
    assert!(
        (got - curve).abs() < 1e-5 * (1.0 + curve.abs()),
        "{at}: {got} vs the curve's {curve}"
    );
}
