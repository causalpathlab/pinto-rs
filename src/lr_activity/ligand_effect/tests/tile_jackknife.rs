//! The delete-one-tile jackknife's variance and degrees of freedom: which
//! tiles count as clusters, how a threshold average's replicates are read,
//! and what is reported where a deletion leaves an estimate undefined.

use super::est;
use crate::lr_activity::ligand_effect::association::arm_contrast;
use crate::lr_activity::ligand_effect::crossfit::CrossFit;
use crate::lr_activity::ligand_effect::effects::ScopeEffects;
use crate::lr_activity::ligand_effect::inference::{jackknife_sd, tile_deletion_sd, Estimate};
use crate::lr_activity::ligand_effect::jackknife::{EstimatorJackknife, LineJackknife};

/// A stratum in two tiles of a section of forty: the 38 tiles without its
/// rows move it only through the nuisance fits, and are no clusters of it.
/// Two equal halves rest on two clusters, df 1, whatever the empty tiles
/// number; counting them (C = 40) gave df 3.
#[test]
fn tiles_without_the_stratum_s_rows_are_no_clusters() {
    let full = 0.5;
    let mut replicates = vec![full + 1e-3; 40];
    let mut carrying = vec![false; 40];
    (replicates[3], replicates[17]) = (full + 1.0, full - 1.0);
    (carrying[3], carrying[17]) = (true, true);
    let (se, df) = jackknife_sd(&replicates, full, &carrying);
    assert_eq!(df, 1.0);
    // (C − 1)/C over the two carrying tiles, the fits' moves added as they are
    let want = (0.5 * 2.0 + 38.0 * 1e-6f64).sqrt();
    assert!((se - want).abs() < 1e-12, "{se} vs {want}");
}

/// Without nuisance moves the estimator jackknife is the clustered SD of the
/// same shifts: the `(C − 1)/C` scale is over the tiles holding the stratum,
/// not every tile of its sections (C = 2 of 50 here, not 49/50).
#[test]
fn the_jackknife_scale_counts_the_tiles_holding_the_stratum() {
    let full = 1.0;
    let shifts = [0.4, -0.7];
    let mut replicates = vec![full; 50];
    let mut carrying = vec![false; 50];
    for (k, (&d, at)) in shifts.iter().zip([5, 30]).enumerate() {
        replicates[at] = full + d;
        carrying[at] = true;
        assert!(k < 2);
    }
    let (se, df) = jackknife_sd(&replicates, full, &carrying);
    let (clustered, clustered_df) = tile_deletion_sd(&shifts);
    assert!((se - clustered).abs() < 1e-12, "{se} vs {clustered}");
    assert_eq!(df, clustered_df);
    // One carrying tile: no variance, however many tiles moved.
    carrying[30] = false;
    let (se, df) = jackknife_sd(&replicates, full, &carrying);
    assert!(se.is_nan() && df.is_nan());
}

/// All exposed receivers in one tile: deleting it empties the exposed arm,
/// so the arm contrast has no delete-one-tile variance, though the
/// unexposed span many tiles; the estimate is kept.
#[test]
fn an_arm_inside_one_tile_has_no_variance() {
    let n = 40;
    let cluster: Vec<u32> = (0..n).map(|i| (i / 5) as u32).collect();
    let cf = CrossFit::new(vec![0; n], 1, cluster);
    let y: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 / 10.0).collect();
    let rows: Vec<u32> = (0..n as u32).collect();
    // exposed: rows 0..5, all of tile 0
    let t: Vec<bool> = (0..n).map(|i| i < 5).collect();
    let e = arm_contrast(&y, &t, &rows, &cf, |_| 1.0);
    assert!(e.theta.is_finite(), "{e:?}");
    assert!(e.se.is_nan() && e.df.is_nan(), "{e:?}");
    // exposed over two tiles: a variance again
    let t: Vec<bool> = (0..n).map(|i| i < 3 || (5..8).contains(&i)).collect();
    let e = arm_contrast(&y, &t, &rows, &cf, |_| 1.0);
    assert!(e.se.is_finite() && e.se > 0.0 && e.df > 0.0, "{e:?}");
}

/// A replicate missing at a threshold the average weighs voids the
/// jackknife: the replicate would otherwise average the other thresholds
/// alone, a jump made by the reweighting.
#[test]
fn a_replicate_missing_at_a_weighted_threshold_voids_the_jackknife() {
    let parts = [est(0.30, 0.1, 9.0), est(0.25, 0.1, 9.0)];
    let carrying = [true; 4];
    let a = [0.31, 0.29, 0.30, 0.30];
    let b = [0.26, 0.24, 0.25, 0.25];
    let reps = [(&a[..], &carrying[..]), (&b[..], &carrying[..])];
    let (se, df) = EstimatorJackknife::of_average(&parts, &reps, 1.0);
    assert!(se.is_finite() && se > 0.0 && df > 0.0, "{se} {df}");
    let b_missing = [0.26, f64::NAN, 0.25, 0.25];
    let reps = [(&a[..], &carrying[..]), (&b_missing[..], &carrying[..])];
    let (se, df) = EstimatorJackknife::of_average(&parts, &reps, 1.0);
    assert!(se.is_nan() && df.is_nan(), "{se} {df}");
    // a threshold the full average gives no weight (no estimate) is not read
    let parts = [est(0.30, 0.1, 9.0), Estimate::nan(100, 40)];
    let (se, _) = EstimatorJackknife::of_average(&parts, &reps, 1.0);
    assert!(se.is_finite(), "{se}");
    // nor are its replicates when it has none, as a threshold where no
    // choice is estimable reads them (empty), first or not
    let none: [f64; 0] = [];
    let reps = [(&a[..], &carrying[..]), (&none[..], &[][..])];
    let (se_last, _) = EstimatorJackknife::of_average(&parts, &reps, 1.0);
    assert!(se_last.is_finite() && se_last == se, "{se_last} {se}");
    let parts = [Estimate::nan(100, 40), est(0.30, 0.1, 9.0)];
    let reps = [(&none[..], &[][..]), (&a[..], &carrying[..])];
    let (se_first, _) = EstimatorJackknife::of_average(&parts, &reps, 1.0);
    assert!(se_first.is_finite() && se_first == se, "{se_first} {se}");
}

/// An estimate whose jackknife has no SE reports none, and says so; a region
/// line's effect and contrasts keep their clustered SE where it is larger,
/// while its other estimators take the jackknife's up or down.
#[test]
fn the_jackknife_replaces_floors_or_voids_each_se() {
    let base = ScopeEffects {
        competent: est(0.3, 0.10, 20.0),
        ipw: est(0.3, 0.10, 20.0),
        outcome: est(0.3, 0.10, 20.0),
        unadj: est(0.3, 0.10, 20.0),
        effect: est(0.1, 0.10, 20.0),
        versus_rest: est(0.1, 0.10, 20.0),
        ..ScopeEffects::none()
    };
    let narrower = EstimatorJackknife {
        se_df: [(0.05, 6.0); 6],
        replicates: 8,
    };
    let mut e = base;
    let record = narrower.apply(&mut e, LineJackknife::RegionFloor);
    assert_eq!(
        (e.competent.se, e.competent.df),
        (0.10, 6.0),
        "region floor"
    );
    assert_eq!((e.versus_rest.se, e.effect.se), (0.10, 0.10));
    assert_eq!((e.ipw.se, e.ipw.df), (0.05, 6.0), "replaced, down");
    assert_eq!((record.competent, record.versus_rest), (1.0, 1.0));
    let mut e = base;
    let record = narrower.apply(&mut e, LineJackknife::Replace);
    assert_eq!((e.competent.se, e.competent.df), (0.05, 6.0));
    assert!((record.competent - 0.5).abs() < 1e-12);

    let mut voided = narrower;
    voided.se_df[3] = (f64::NAN, f64::NAN);
    let mut e = base;
    let record = voided.apply(&mut e, LineJackknife::Replace);
    assert!(e.unadj.se.is_nan() && e.unadj.theta.is_finite());
    assert_eq!(record.without_se, [false, false, false, true, false, false]);
}
