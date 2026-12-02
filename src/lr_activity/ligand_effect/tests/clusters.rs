//! The effective number of variance clusters a t reference is read on.

use crate::lr_activity::ligand_effect::inference::{effective_clusters, tile_deletion_sd};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// Clusters alike count as about their number; a subgroup whose variance
/// sits in a few of them counts as few, whatever the rest number.
#[test]
fn effective_clusters_count_the_clusters_the_variance_rests_on() {
    let mut rng = SmallRng::seed_from_u64(1);
    let alike: Vec<f64> = (0..60).map(|_| StandardNormal.sample(&mut rng)).collect();
    let c = effective_clusters(&alike);
    assert!((40.0..=60.0).contains(&c), "{c}");
    // Three tiles carry it, fifty more hold a trace.
    let few: Vec<f64> = [1.0, -0.8, 0.9]
        .into_iter()
        .chain(std::iter::repeat_n(1e-3, 50))
        .collect();
    let c = effective_clusters(&few);
    assert!((2.0..=9.0).contains(&c), "{c}");
    let (_, df) = tile_deletion_sd(&few);
    assert!(df < 9.0, "df {df}, not the 52 of C - 1");
    // Never above the clusters that carry any, never below two.
    assert_eq!(effective_clusters(&[1.0, 1.0, 0.0]), 2.0);
    assert_eq!(effective_clusters(&[5.0, 1e-9]), 2.0);
    assert!(effective_clusters(&[1.0, 0.0]).is_nan());
    assert!(tile_deletion_sd(&[1.0]).1.is_nan());
}

/// A tile left out is in no fold, and the design's Grams are those of the
/// design built on the same columns without it.
#[test]
fn a_left_out_tile_leaves_every_fold_and_gram() {
    use crate::lr_activity::ligand_effect::crossfit::{CrossFit, Design, LEFT_OUT};
    let mut rng = SmallRng::seed_from_u64(3);
    let n = 120;
    let x = nalgebra::DMatrix::<f32>::from_fn(n, 4, |_, j| {
        if j == 0 {
            1.0
        } else {
            let e: f64 = StandardNormal.sample(&mut rng);
            e as f32
        }
    });
    let fold: Vec<u8> = (0..n).map(|i| (i % 3) as u8).collect();
    let cluster: Vec<u32> = (0..n).map(|i| (i / 10) as u32).collect();
    let cf = CrossFit::new(fold, 3, cluster);
    let design = Design::new(x, &cf);
    let out: Vec<usize> = (40..50).collect();
    let left = cf.leaving_out(&out);
    assert!(out.iter().all(|&i| left.fold[i] == LEFT_OUT));
    for k in 0..3 {
        assert!(left.train[k]
            .iter()
            .chain(&left.test[k])
            .all(|i| !out.contains(i)));
        assert_eq!(left.train[k].len() + left.test[k].len(), n - out.len());
    }
    let by_subtraction = design.leaving_out(&cf, &out);
    let rebuilt = Design::new((*design.x).clone(), &left);
    for (a, b) in by_subtraction.view().gram.iter().zip(rebuilt.view().gram) {
        assert!((a - b).abs().max() < 1e-6, "{}", (a - b).abs().max());
    }
}

#[test]
fn jackknife_se_by_hand() {
    use crate::util::common::jackknife_se;
    // Replicates 1, 2, 3: mean 2, (G - 1)/G * 2 = 4/3.
    assert!((jackknife_se(&[1.0, 2.0, 3.0]) - (4.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!(jackknife_se(&[1.0]).is_nan());
    assert!(jackknife_se(&[1.0, f64::NAN]).is_nan());
}

/// Worked by hand. Ten tiles with sums 4, 1, 1, 1, 1, 1, 1, 1, 1, 1:
/// Σ s² = 16 + 9 = 25, Σ s⁴ = 256 + 9 = 265, so C_eff = 3 · 625 / 265 − 2
/// = 5.0755 and the t reference has 4.0755 degrees of freedom, where the
/// old rule, every carrying tile less one, gave 9. Taken as shifts, the
/// SD is the jackknife's sqrt(9 / 10 · 25) = 4.7434. Three equal sums give 3 · 81 / 27 − 2 = 7,
/// clamped to the 3 tiles: df 2, as before. One tile carrying nearly all
/// gives 3 − 2 = 1, held at 2: df 1, Satterthwaite's, not the 2 of the
/// rule without the − 2.
#[test]
fn effective_clusters_by_hand() {
    let sums = [4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let c = effective_clusters(&sums);
    assert!((c - (1875.0 / 265.0 - 2.0)).abs() < 1e-12, "{c}");
    let (sd, df) = tile_deletion_sd(&sums);
    assert!((df - (1875.0 / 265.0 - 3.0)).abs() < 1e-12, "{df}");
    assert!((sd - (9.0f64 / 10.0 * 25.0).sqrt()).abs() < 1e-12, "{sd}");
    let (_, df3) = tile_deletion_sd(&[3.0, 3.0, 3.0]);
    assert_eq!(df3, 2.0);
    let (_, df1) = tile_deletion_sd(&[10.0, 1e-3, 1e-3, 1e-3]);
    assert_eq!(df1, 1.0);
}

/// The refits' widening scales `effect_dr`, the negative-control contrast
/// and the contrast with the rest, each by its own ratio, never down, and
/// Under `--region-jackknife refit` a region row's effect and its two
/// contrasts take the largest of the clustered SE, the estimator
/// jackknife's and the clustered SE times the refit's own ratio: a ratio
/// below 1 never narrows, and the refit widens the clustered SE, not one
/// the estimator jackknife already widened; a ratio the refit could not
/// give leaves no SE. The line's record follows.
#[test]
fn refit_widening_covers_each_contrast_by_its_own_ratio() {
    use crate::lr_activity::ligand_effect::effects::ScopeEffects;
    use crate::lr_activity::ligand_effect::inference::Estimate;
    use crate::lr_activity::ligand_effect::jackknife::{
        EstimatorJackknife, LineJackknife, RefitJackknife,
    };
    let est = |se: f64| Estimate {
        theta: 0.1,
        se,
        n: 100,
        n_treated: 40,
        mean_h: 0.2,
        ess: 80.0,
        df: 8.0,
    };
    let base = ScopeEffects {
        competent: est(1.0),
        effect: est(2.0),
        versus_rest: est(3.0),
        ..ScopeEffects::zip_with(&[], |_| Estimate::nan(0, 0))
    };
    let refit = RefitJackknife {
        competent: 1.5,
        contrast: 1.2,
        versus_rest: 0.5,
        replicates: 10,
    };
    let jackknife = |se: f64| EstimatorJackknife {
        se_df: [(se, 6.0); 6],
        replicates: 10,
    };
    // the estimator jackknife below every clustered SE: the refit decides
    let mut e = base;
    let record = jackknife(0.5).apply(&mut e, LineJackknife::RegionRefit(refit));
    assert_eq!(
        (e.competent.se, e.effect.se, e.versus_rest.se),
        (1.5, 2.4, 3.0)
    );
    assert_eq!((e.competent.df, e.effect.df), (6.0, 6.0));
    assert_eq!((record.competent, record.versus_rest), (1.5, 1.0));
    // the estimator jackknife above them: it decides, the refit's ratio is
    // not applied on top of it
    let mut e = base;
    let record = jackknife(2.2).apply(&mut e, LineJackknife::RegionRefit(refit));
    assert_eq!(
        (e.competent.se, e.effect.se, e.versus_rest.se),
        (2.2, 2.4, 3.0)
    );
    assert!((record.competent - 2.2).abs() < 1e-12);
    // a region line without the refits: the larger of the two
    let mut e = base;
    jackknife(2.2).apply(&mut e, LineJackknife::RegionFloor);
    assert_eq!(
        (e.competent.se, e.effect.se, e.versus_rest.se),
        (2.2, 2.2, 3.0)
    );
    // a refit asked for that could not give the contrast's ratio leaves
    // the contrast without an SE, and says so; the others as before
    let failed = RefitJackknife {
        contrast: f64::NAN,
        ..refit
    };
    let mut e = base;
    let record = jackknife(0.5).apply(&mut e, LineJackknife::RegionRefit(failed));
    assert!(e.effect.se.is_nan() && e.effect.theta.is_finite());
    assert_eq!((e.competent.se, e.versus_rest.se), (1.5, 3.0));
    assert_eq!(record.without_se, [false, false, false, false, true, false]);
}

/// A design's Grams are summed in a fixed order over its row chunks, so a
/// tissue of many chunks gets the same bits on one thread or several: every
/// pair's outcome regression starts from them.
#[test]
fn a_design_s_grams_are_the_same_bits_on_any_number_of_threads() {
    use crate::lr_activity::ligand_effect::crossfit::{CrossFit, Design};
    let mut rng = SmallRng::seed_from_u64(11);
    // Well past two row chunks, so the sum order could follow the pool.
    let (n, p, k) = (60_000, 12, 5);
    let x = nalgebra::DMatrix::<f32>::from_fn(n, p, |_, j| {
        if j == 0 {
            1.0
        } else {
            let e: f64 = StandardNormal.sample(&mut rng);
            e as f32
        }
    });
    let fold: Vec<u8> = (0..n).map(|i| (i % k) as u8).collect();
    let cluster: Vec<u32> = (0..n).map(|i| (i / 100) as u32).collect();
    let cf = CrossFit::new(fold, k, cluster);
    let grams = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let design = pool.install(|| Design::new(x.clone(), &cf));
        let bits: Vec<u64> = design
            .view()
            .gram
            .iter()
            .flat_map(|g| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            .collect();
        bits
    };
    let one = grams(1);
    for threads in [2, 4, 8] {
        let other = grams(threads);
        let differ = one.iter().zip(&other).filter(|(a, b)| a != b).count();
        assert_eq!(
            differ, 0,
            "{differ} Gram entries differ on {threads} threads"
        );
    }
}

/// A tile's delete-one shift: its linearization's sum over one less its
/// share. A dominant tile, whose sum is small against an estimate it
/// largely made, moves the estimate most when deleted; one alone keeps its
/// sum. Over tiles alike, the shifts' SD is the clustered (CR1) SD. One tile
/// holding everything leaves no estimate when deleted: no shift.
#[test]
fn a_dominant_tile_shifts_the_estimate_most() {
    use crate::lr_activity::ligand_effect::inference::deletion_shift;
    assert!((deletion_shift(0.1, 0.9) - 1.0).abs() < 1e-12);
    assert!(deletion_shift(0.3, 1.0).is_nan());
    assert!(
        deletion_shift(1e-17, 1.0 - 1e-16).is_nan(),
        "one tile, to rounding"
    );
    // ten alike tiles of share 1/10: CR1's C/(C−1) Σ s² either way
    let sums = [0.5, -0.3, 0.2, -0.1, 0.4, -0.6, 0.1, 0.2, -0.2, -0.2];
    let shifts: Vec<f64> = sums.iter().map(|&s| deletion_shift(s, 0.1)).collect();
    let cr1 = (10.0 / 9.0 * sums.iter().map(|s| s * s).sum::<f64>()).sqrt();
    assert!((tile_deletion_sd(&shifts).0 - cr1).abs() < 1e-12);
}
