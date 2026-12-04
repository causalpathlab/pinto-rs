//! view_lra's estimate and its potential-outcome shows: the estimate asked
//! for is the list's, and a pair whose fits cannot be made again leaves the
//! view as it was.

use super::lra::{lra_run, receivers};
use crate::view::color::Theme;
use crate::view::lra::PairShow;
use crate::view::mcp::{LraArgs, Open};
use crate::view::Base;
use serde_json::json;

#[test]
fn an_outcome_show_that_cannot_be_fitted_leaves_the_view_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let (prefix, contacts) = lra_run(dir.path());
    let mut open = Open::new(&prefix, None).unwrap();
    let lra = |open: &mut Open, a: serde_json::Value| {
        let a: LraArgs = serde_json::from_value(a).unwrap();
        open.lra_with(a, &|_| {})
    };
    lra(&mut open, json!({})).unwrap();
    let base = Base::load(&prefix, "auto", Theme::Dark).unwrap();
    open.lra.as_mut().unwrap().receivers = Some(receivers(&base, contacts));

    let r = lra(&mut open, json!({"pair": "L1:R1", "estimate": "outcome"})).unwrap();
    assert_eq!(r["filter"]["estimate"], "outcome");
    assert_eq!(r["selected"]["pair"], "L1:R1");

    // the fixture's run has no lra inputs to fit again: refused, and the
    // pair, the show and the estimate stay as they were
    let e = lra(
        &mut open,
        json!({"pair": "G1:R1", "show": "effect", "estimate": "ipw"}),
    )
    .unwrap_err();
    assert!(!format!("{e:#}").is_empty());
    let v = open.lra.as_ref().unwrap();
    assert_eq!(v.show, PairShow::Classes);
    assert_eq!(v.table().rows[v.selected.unwrap()].name(), "L1:R1");
    let r = lra(&mut open, json!({})).unwrap();
    assert_eq!(r["filter"]["estimate"], "outcome");

    // classes asked for while an outcome show is not on: nothing fitted
    lra(&mut open, json!({"pair": "G1:R1", "show": "classes"})).unwrap();
}

/// A thresholds table holds both estimates; an older run's curve table the
/// doubly robust one alone, under its older column names.
#[test]
fn the_thresholds_table_reads_each_estimate_and_an_older_curve_reads_too() {
    use crate::lr_activity::ligand_effect::output::{curve_by, read_curves, Estimator};
    use legume_numeric::matrix::parquet::{write_named_table, Column};
    let dir = tempfile::tempdir().unwrap();
    let names: Vec<Box<str>> = vec!["0".into(), "1".into()];
    let (ligand, receptor): (Vec<Box<str>>, Vec<Box<str>>) =
        (vec!["L".into(), "L".into()], vec!["R".into(), "R".into()]);
    let col = |v: [f32; 2]| v.to_vec();
    let (tau, q) = (col([1.0, 2.0]), col([0.25, 0.5]));
    let (dr, dr_lo, dr_hi) = (col([0.1, 0.2]), col([0.0, 0.1]), col([0.2, 0.3]));
    let (or, or_lo, or_hi) = (col([0.05, 0.06]), col([0.01, 0.02]), col([0.09, 0.1]));
    let (band_lo, band_hi) = (col([-0.1, 0.0]), col([0.3, 0.4]));
    let new = dir.path().join("t.lra.thresholds.parquet");
    write_named_table(
        &new.to_string_lossy(),
        "row",
        &names,
        &[
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("tau".into(), Column::F32(&tau)),
            ("quantile".into(), Column::F32(&q)),
            ("effect_outcome".into(), Column::F32(&or)),
            ("effect_outcome_lo".into(), Column::F32(&or_lo)),
            ("effect_outcome_hi".into(), Column::F32(&or_hi)),
            ("effect_dr".into(), Column::F32(&dr)),
            ("effect_dr_lo".into(), Column::F32(&dr_lo)),
            ("effect_dr_hi".into(), Column::F32(&dr_hi)),
            ("band_lo".into(), Column::F32(&band_lo)),
            ("band_hi".into(), Column::F32(&band_hi)),
        ],
    )
    .unwrap();
    let curves = read_curves(&new.to_string_lossy()).unwrap();
    let p = curves[&("L".into(), "R".into())][1];
    let close = |a: f64, b: f32| (a - f64::from(b)).abs() < 1e-6;
    let outcome = p.by(Estimator::Outcome);
    assert!(close(outcome.effect, 0.06) && close(outcome.lo, 0.02) && close(outcome.hi, 0.1));
    // no simultaneous band but the doubly robust one's
    assert!(outcome.band_lo.is_nan() && outcome.band_hi.is_nan());
    let doubly = p.by(Estimator::Dr);
    assert!(close(doubly.effect, 0.2) && close(doubly.band_lo, 0.0) && close(doubly.band_hi, 0.4));
    assert!(p.by(Estimator::Ipw).effect.is_nan());

    // an older run's curve table: the doubly robust effect, no outcome
    let old = dir.path().join("t.lra.curve.parquet");
    write_named_table(
        &old.to_string_lossy(),
        "row",
        &names,
        &[
            ("ligand".into(), Column::Str(&ligand)),
            ("receptor".into(), Column::Str(&receptor)),
            ("tau".into(), Column::F32(&tau)),
            ("quantile".into(), Column::F32(&q)),
            ("effect".into(), Column::F32(&dr)),
            ("lo".into(), Column::F32(&dr_lo)),
            ("hi".into(), Column::F32(&dr_hi)),
            ("band_lo".into(), Column::F32(&band_lo)),
            ("band_hi".into(), Column::F32(&band_hi)),
        ],
    )
    .unwrap();
    let curves = read_curves(&old.to_string_lossy()).unwrap();
    let p = curves[&("L".into(), "R".into())][1];
    assert!(close(p.by(Estimator::Dr).effect, 0.2));
    assert!(p.by(Estimator::Outcome).effect.is_nan());
    // its curve by the outcome regression falls back to the doubly robust one
    let (drawn, points) = curve_by(&curves[&("L".into(), "R".into())], Estimator::Outcome);
    assert_eq!(drawn, Estimator::Dr);
    assert!(close(points[1].effect, 0.2) && close(points[1].band_hi, 0.4));
    // the thresholds table's is its own
    let curves = read_curves(&new.to_string_lossy()).unwrap();
    let (drawn, points) = curve_by(&curves[&("L".into(), "R".into())], Estimator::Outcome);
    assert_eq!(drawn, Estimator::Outcome);
    assert!(close(points[1].effect, 0.06) && points[1].band_lo.is_nan());
}

#[test]
fn the_pair_outcomes_table_is_refused_beside_a_plot_that_would_not_write_it() {
    for plot in ["propensity", "dose", "curve"] {
        let args = super::view_args(
            "no-run",
            &[
                "--pair",
                "L1:R1",
                "--plot",
                plot,
                "--pair-outcomes",
                "o.tsv",
                "--png",
                "o.png",
            ],
        );
        let e = crate::view::write_still(&args).expect_err("refused");
        assert!(e.to_string().contains("--pair-outcomes"), "{plot}: {e}");
    }
}
