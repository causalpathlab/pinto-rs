//! Choices averaged rather than asked for, and what each pair reports
//! beside its own threshold's: the competence grid combined by Rubin's rules, the
//! average over exposure thresholds, the threshold–response curve with
//! its simultaneous band, the two-scale
//! moments and the per-cell-type rows.

use super::est;
use super::{estimate_pair, fitted_effects, lattice};
use crate::lr_activity::ligand_effect::averaging::{abf_average, abf_weights, combine};
use crate::lr_activity::ligand_effect::curve::{curve_taus, sup_t_crit};
use crate::lr_activity::ligand_effect::dose::Exposure;
use crate::lr_activity::ligand_effect::effects::{effects_on, Sensitivity};
use crate::lr_activity::ligand_effect::estimate::*;
use crate::lr_activity::ligand_effect::fits::{fit_main, Fit, Rows, ThresholdFits};
use crate::lr_activity::ligand_effect::inference::{Estimate, Z_975};
use crate::lr_activity::ligand_effect::options::{EffectOpts, CURVE_QUANTILES};
use crate::lr_activity::ligand_effect::report::report;
use crate::lr_activity::ligand_effect::response::Response;
use crate::lr_activity::ligand_effect::rows::EffectRow;
use crate::lr_activity::ligand_effect::rows::Moments;
use crate::lr_activity::ligand_effect::tissue::{Tissue, TissueInputs, TissueOpts};
use crate::util::common::Mat;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Poisson, StandardNormal};

const SIDE: usize = 40;

struct World {
    tissue: Tissue,
    ligand: Vec<f64>,
    receptor: Vec<f64>,
    response: Vec<(u32, f32)>,
}

fn poisson(rng: &mut SmallRng, rate: f64) -> f32 {
    Poisson::new(rate.max(1e-9)).unwrap().sample(rng) as f32
}

/// A grid whose cells touch their four neighbours, one section, three
/// identity bins: bin 0 detects the receptor in every cell, bin 1 in about
/// 15% (competent at the grid's 0.05 and 0.1, not at 0.2), bin 2 never.
/// A random 30% of cells carry ligand. Competent receivers' program rate
/// rises with dose, `2 exp(dose · a)`, `a` the number of ligand-carrying
/// contacts. Two cell types in 8×8 patches, named when `named`.
fn world(seed: u64, dose: f64, named: bool) -> World {
    world_in(seed, dose, named, false)
}

/// [`world`], with regions when `regions`: the left half `a`, the right
/// half `b`, the first row unassigned.
fn world_in(seed: u64, dose: f64, named: bool, regions: bool) -> World {
    let mut rng = SmallRng::seed_from_u64(seed);
    let n = SIDE * SIDE;
    let (coords, pairs) = lattice(SIDE);
    let section: Vec<Box<str>> = vec!["s".into(); n];
    let identity_bin: Vec<usize> = (0..n).map(|i| (i * 7 + i / SIDE) % 3).collect();
    let ty: Vec<u32> = (0..n)
        .map(|i| (((i % SIDE) / 8 + (i / SIDE) / 8) % 2) as u32)
        .collect();
    let identity = Mat::from_fn(4, n, |_, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e as f32
    });
    let log1p_depth = vec![(500.0f32).ln_1p(); n];
    let region: Vec<u32> = (0..n)
        .map(|i| match (i / SIDE, i % SIDE < SIDE / 2) {
            (0, _) => 2,
            (_, true) => 0,
            _ => 1,
        })
        .collect();
    let region_names: Vec<Box<str>> = vec!["a".into(), "b".into(), "unassigned".into()];
    let mut tissue = Tissue::build(
        &TissueInputs {
            coords: &coords,
            section: &section,
            pairs: &pairs,
            identity: &identity,
            identity_bin: &identity_bin,
            log1p_depth: &log1p_depth,
            cell_type: Some(&ty),
            region: regions.then_some((region.as_slice(), region_names.as_slice())),
            link_community: None,
        },
        &TissueOpts {
            folds: 4,
            tile: 6.0,
            ..TissueOpts::default()
        },
    )
    .unwrap();
    if named {
        tissue = tissue.with_cell_type_names(vec!["epi".into(), "fib".into()]);
    }
    let receptor: Vec<f64> = identity_bin
        .iter()
        .map(|&b| match b {
            0 => 1.0,
            1 => (rng.random::<f64>() < 0.15) as u8 as f64,
            _ => 0.0,
        })
        .collect();
    let ligand: Vec<f64> = (0..n)
        .map(|_| if rng.random::<f64>() < 0.3 { 3.0 } else { 0.0 })
        .collect();
    let response: Vec<(u32, f32)> = (0..n)
        .filter_map(|i| {
            let a = tissue.contacts.adj[i]
                .iter()
                .filter(|&&j| ligand[j as usize] > 0.0)
                .count() as f64;
            let competent = identity_bin[i] < 2;
            let rate = 2.0 * if competent { (dose * a).exp() } else { 1.0 };
            let x = poisson(&mut rng, rate);
            (x > 0.0).then_some((i as u32, x))
        })
        .collect();
    World {
        tissue,
        ligand,
        receptor,
        response,
    }
}

/// [`world`] at seed 5 and dose 0.15, unnamed: built once, shared.
fn plain_world() -> &'static World {
    static W: std::sync::OnceLock<World> = std::sync::OnceLock::new();
    W.get_or_init(|| world(5, 0.15, false))
}

/// [`plain_world`] with regions, and its rows at a competence of 0.1:
/// built and estimated once, shared by the tests on regions.
fn regions_world() -> &'static (World, Vec<EffectRow>) {
    static W: std::sync::OnceLock<(World, Vec<EffectRow>)> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let w = world_in(5, 0.15, false, true);
        let targets = [(1.0, w.response.as_slice())];
        let rows = estimate_pair(&w.tissue, &data(&w, &targets), &opts(&[0.1], false)).unwrap();
        (w, rows)
    })
}

fn data<'a>(w: &'a World, targets: &'a [(f64, &'a [(u32, f32)])]) -> PairData<'a> {
    PairData {
        ligand: "L",
        receptor: "R",
        ligand_counts: &w.ligand,
        receptor_counts: &w.receptor,
        subunits: Default::default(),
        shuffle_seed: 7,
        targets,
        reweighted: None,
        n_removed: 0,
    }
}

fn opts(competences: &'static [f64], curve: bool) -> EffectOpts {
    EffectOpts {
        threshold: None,
        competences,
        curve,
        ..EffectOpts::default()
    }
}

// * Competence grid

/// Averaging over the grid is Rubin's rules over the single-threshold
/// estimates, so the spread between thresholds widens the interval.
#[test]
fn competence_grid_combines_the_single_estimates() {
    use crate::lr_activity::ligand_effect::contacts::competence;
    let w = world(1, 0.15, false);
    let targets = [(1.0, w.response.as_slice())];
    let pick =
        |o: EffectOpts| estimate_pair(&w.tissue, &data(&w, &targets), &o).unwrap()[0].clone();
    static GRID: [f64; 2] = [0.05, 0.2];
    let both = pick(opts(&GRID, false));
    // The grid is one joint fit; its per-threshold estimates, combined by
    // Rubin's rules, are the reported one.
    let detected: Vec<bool> = w.receptor.iter().map(|&r| r > 0.0).collect();
    let levels: Vec<Vec<bool>> = GRID
        .iter()
        .map(|&c| competence(&w.tissue.identity_bin, &detected, c))
        .collect();
    let x = Exposure::build(&w.tissue, &w.ligand, &opts(&[0.1], false));
    let r = Response::build(&w.tissue, &targets);
    let per = fitted_effects(
        Rows::cells(&w.tissue).pooled(),
        &x,
        &r,
        &levels,
        Sensitivity::ALL,
        &opts(&GRID, false),
    )
    .unwrap();
    let (ja, jb) = (
        per.levels[0].scopes[0].competent,
        per.levels[1].scopes[0].competent,
    );
    let want = combine(&[ja, jb]);
    let got = both.effects.competent;
    assert!((got.theta - want.theta).abs() < 1e-9, "{got:?} vs {want:?}");
    // Its SE is the tile jackknife's of the combined estimate, not Rubin's.
    assert!(got.se.is_finite() && got.se > 0.0, "{got:?}");
    // Competence differs across the grid: bin 1 is in at 0.05, out at 0.2.
    assert_ne!(ja.n, jb.n);
    // Each threshold's estimate from the joint fit stays close to its own
    // single-threshold fit: the joint models nest the single ones.
    let a = pick(opts(&[0.05], false)).effects.competent;
    let b = pick(opts(&[0.2], false)).effects.competent;
    for (j, s) in [(ja, a), (jb, b)] {
        assert_eq!(j.n, s.n);
        assert!(
            (j.theta - s.theta).abs() < 0.25 * s.se,
            "joint {j:?} single {s:?}"
        );
    }
}

// * The average over exposure thresholds

/// `effect_dr` is the average of the curve's estimates, each with its own
/// fits, by their evidence; a fixed threshold is its own estimate.
#[test]
fn effect_dr_averages_over_the_exposure_thresholds() {
    let w = world(2, 0.3, false);
    let targets = [(1.0, w.response.as_slice())];
    let o = opts(&[0.1], true);
    let r = &estimate_pair(&w.tissue, &data(&w, &targets), &o).unwrap()[0];
    assert!(r.curve.len() >= 2, "{} thresholds", r.curve.len());
    let points: Vec<Estimate> = r.curve.iter().map(|p| p.effect).collect();
    let want = abf_average(&points, o.abf_prior_scale);
    let got = r.effects.competent;
    assert!((got.theta - want.theta).abs() < 1e-12, "{got:?} {want:?}");
    // Its SE is the tile jackknife's of the average, not the mixture's.
    assert!(got.se.is_finite() && got.se > 0.0, "{got:?}");
    assert!(r.curve.iter().any(|p| p.tau == r.effects.abf.top_tau));
    assert!(r.effects.abf.top_weight > 0.0 && r.effects.abf.top_weight <= 1.0);
    // The sensitivity fits read the pair's own threshold alone.
    assert!(r.effects.steps[0].theta.is_finite());

    let fixed = EffectOpts {
        threshold: Some(r.curve[0].tau),
        ..o
    };
    let r = &estimate_pair(&w.tissue, &data(&w, &targets), &fixed).unwrap()[0];
    let point = r
        .curve
        .iter()
        .find(|p| Some(p.tau) == fixed.threshold)
        .expect("the fixed threshold is on the curve");
    assert_eq!(r.effects.competent.theta, point.effect.theta);
}

// * Threshold–response curve

#[test]
fn curve_thresholds_are_increasing_and_leave_both_arms() {
    let a: Vec<f64> = (0..400)
        .map(|i| if i < 100 { 0.0 } else { (i % 10) as f64 + 1.0 })
        .collect();
    let all = vec![true; a.len()];
    let taus = curve_taus(&a, 0.0, &all, 20, &CURVE_QUANTILES);
    assert_eq!(taus[0], (0.0, 0.0), "τ = 0 first");
    assert!(taus.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1));
    assert!(taus.len() >= 3, "{taus:?}");
    for &(tau, q) in &taus {
        let above = a.iter().filter(|&&v| v > tau).count();
        assert!(above >= 20 && a.len() - above >= 20);
        assert!((0.0..=1.0).contains(&q));
    }
    // An own threshold outside the quartiles joins the grid.
    let taus = curve_taus(&a, 9.0, &all, 20, &CURVE_QUANTILES);
    assert!(taus.iter().any(|&(t, _)| t == 9.0));
    // A strict arm minimum drops the high thresholds.
    let few = curve_taus(&a, 0.0, &all, 250, &CURVE_QUANTILES);
    assert!(few
        .iter()
        .all(|&(t, _)| a.iter().filter(|&&v| v > t).count() >= 250));
}

#[test]
fn sup_t_critical_value_lies_between_pointwise_and_bonferroni() {
    let mut rng = SmallRng::seed_from_u64(9);
    let rows = 200;
    let indep: Vec<Vec<f64>> = (0..rows)
        .map(|_| {
            (0..4)
                .map(|_| {
                    let e: f64 = StandardNormal.sample(&mut rng);
                    e
                })
                .collect()
        })
        .collect();
    let c4 = sup_t_crit(&indep, 4, 1);
    // Šidák for four independent: 2.49.
    assert!((c4 - 2.49).abs() < 0.12, "independent {c4}");
    let same: Vec<Vec<f64>> = indep.iter().map(|r| vec![r[0]; 4]).collect();
    let c1 = sup_t_crit(&same, 4, 1);
    assert!((c1 - Z_975).abs() < 0.12, "identical columns {c1}");
    assert!(sup_t_crit(&[vec![0.0, 0.0]], 2, 1).is_nan());
}

/// On a planted dose response the curve rises with τ, every band holds
/// its pointwise interval, and the pair's own threshold is one of its points.
#[test]
fn curve_rises_with_dose_and_band_covers_pointwise() {
    let w = world(3, 0.25, false);
    let targets = [(1.0, w.response.as_slice())];
    let r = &estimate_pair(&w.tissue, &data(&w, &targets), &opts(&[0.1], true)).unwrap()[0];
    let c = &r.curve;
    assert!(c.len() >= 3, "{c:?}");
    assert!(c.windows(2).all(|w| w[0].tau < w[1].tau));
    for p in c {
        assert!(p.effect.theta.is_finite(), "{p:?}");
        assert!(p.band_lo <= p.lo && p.band_hi >= p.hi, "{p:?}");
        assert!(
            p.band_hi > p.hi,
            "a band over several points is wider: {p:?}"
        );
    }
    assert!(c.iter().any(|p| p.tau == r.threshold), "own threshold");
    for w in c.windows(2) {
        assert!(
            w[1].effect.theta > w[0].effect.theta - w[0].effect.se,
            "not rising: {c:?}"
        );
    }
    assert!(c.last().unwrap().effect.theta > c[0].effect.theta);
}

// * Moments

#[test]
fn moments_on_both_scales() {
    let e = est(0.2, 0.05, f64::INFINITY);
    let m = Moments::of(&e);
    let (lo, hi) = (0.2 - Z_975 * 0.05, 0.2 + Z_975 * 0.05);
    assert!((m.pct - 100.0 * (0.2f64.exp() - 1.0)).abs() < 1e-9);
    assert!((m.pct_lo - 100.0 * lo.exp_m1()).abs() < 1e-9);
    assert!((m.pct_hi - 100.0 * hi.exp_m1()).abs() < 1e-9);
    assert!(m.pct_lo < m.pct && m.pct < m.pct_hi);
    // Few clusters: the t reference widens the interval.
    let t = Moments::of(&est(0.2, 0.05, 5.0));
    assert!(t.pct_hi - t.pct_lo > m.pct_hi - m.pct_lo);
    assert!(Moments::of(&Estimate::nan(0, 0)).pct.is_nan());
}

// * By receiver cell type

#[test]
fn named_cell_types_add_one_row_each() {
    let w = world(5, 0.15, true);
    let targets = [(1.0, w.response.as_slice())];
    let rows = estimate_pair(&w.tissue, &data(&w, &targets), &opts(&[0.1], false)).unwrap();
    let labels: Vec<&str> = rows.iter().map(|r| &*r.section).collect();
    assert_eq!(labels, ["all", "type:epi", "type:fib"]);
    let n: usize = rows[1..].iter().map(|r| r.n_receivers).sum();
    assert_eq!(n, rows[0].n_receivers, "types partition the receivers");
    for r in &rows[1..] {
        assert!(r.effects.competent.theta.is_finite(), "{}", r.section);
        assert!(r.effects.steps[0].theta.is_nan(), "steps pooled only");
        assert!(r.curve.is_empty());
    }
    // Without names, no type rows.
    let w = plain_world();
    let targets = [(1.0, w.response.as_slice())];
    let rows = estimate_pair(&w.tissue, &data(w, &targets), &opts(&[0.1], false)).unwrap();
    assert_eq!(rows.len(), 1);
}

/// Regions add a row each, and an unassigned region none; the adjustment
/// gains a region group that the identity step admits.
#[test]
fn regions_add_one_row_each_but_unassigned() {
    let (w, rows) = regions_world();
    let labels: Vec<&str> = rows.iter().map(|r| &*r.section).collect();
    assert_eq!(labels, ["all", "region:a", "region:b"]);
    let n: usize = rows[1..].iter().map(|r| r.n_receivers).sum();
    assert_eq!(n + SIDE, rows[0].n_receivers, "the first row is unassigned");
    for r in &rows[1..] {
        assert!(r.effects.competent.theta.is_finite(), "{}", r.section);
        // Against the rest of the tissue, from the same fit.
        let v = r.effects.versus_rest;
        assert!(v.theta.is_finite() && v.se > 0.0, "{}", r.section);
    }
    assert!(
        rows[0].effects.versus_rest.theta.is_nan(),
        "the pooled row has no rest"
    );
    // The same effect everywhere: a region differs from the rest by noise.
    let v = rows[1].effects.versus_rest;
    assert!(v.theta.abs() < 4.0 * v.se, "{} ± {}", v.theta, v.se);
    let plain = plain_world();
    let p = w.tissue.design.p() - plain.tissue.design.p();
    // One section: a column for region b and one for unassigned, a the
    // reference.
    assert_eq!(p, 2);
    assert_eq!(
        w.tissue.steps[2].design.p() - plain.tissue.steps[2].design.p(),
        p,
        "the identity step admits the region group"
    );
}

/// The refitting jackknife of a region row runs once per tile of the
/// region's section and gives finite ratios; it only ever widens the
/// region row's effect and contrasts, and leaves its other estimators.
#[test]
fn a_region_row_is_refitted_over_its_sections_tiles() {
    use crate::lr_activity::args::RegionJackknife;
    use crate::lr_activity::ligand_effect::contacts::competence;
    use crate::lr_activity::ligand_effect::jackknife::{region_refit_jackknife, PairFit};
    let (w, rows) = regions_world();
    let targets = [(1.0, w.response.as_slice())];
    let o = EffectOpts {
        region_jackknife: RegionJackknife::Refit,
        ..opts(&[0.1], false)
    };
    let detected: Vec<bool> = w.receptor.iter().map(|&r| r > 0.0).collect();
    let levels = vec![competence(&w.tissue.identity_bin, &detected, 0.1)];
    let x = Exposure::build(&w.tissue, &w.ligand, &o);
    let r = Response::build(&w.tissue, &targets);
    let fit = PairFit {
        ex: &x,
        responses: std::slice::from_ref(&r),
        levels: &levels,
        opts: &o,
    };
    let region = &w.tissue.scope_rows[1];
    let j = region_refit_jackknife(Rows::cells(&w.tissue), &w.tissue, region, &fit).unwrap();
    assert_eq!(
        j.replicates,
        w.tissue.cf.n_clusters(),
        "one section: every tile"
    );
    assert!(j.competent.is_finite() && j.competent > 0.0, "{j:?}");
    assert!(j.contrast.is_finite() && j.contrast > 0.0, "{j:?}");
    assert!(j.versus_rest.is_finite(), "{j:?}");
    // the region row under refit: the effect and its contrasts never
    // narrower than without it, every other estimator as it was
    let refitted = estimate_pair(&w.tissue, &data(w, &targets), &o).unwrap();
    let (a, b) = (&rows[1].effects, &refitted[1].effects);
    for (x, y) in [
        (a.competent, b.competent),
        (a.effect, b.effect),
        (a.versus_rest, b.versus_rest),
    ] {
        assert!(y.se >= x.se && y.theta == x.theta, "{x:?} {y:?}");
    }
    for (x, y) in [(a.ipw, b.ipw), (a.outcome, b.outcome), (a.unadj, b.unadj)] {
        assert_eq!(x.se.to_bits(), y.se.to_bits());
    }
    assert!(refitted[1].jackknife.competent >= rows[1].jackknife.competent);
}

// * Skipped fits

/// A pair whose competent receivers leave an arm thin at every threshold
/// skips the fits, and reports the counts the fitted guard would have.
#[test]
fn hopeless_pairs_skip_the_fits_with_the_guards_counts() {
    let mut w = world(7, 0.3, false);
    // Ligand on three cells: a dozen exposed receivers at most.
    w.ligand = (0..w.ligand.len())
        .map(|i| if i % 500 == 7 { 3.0 } else { 0.0 })
        .collect();
    let targets = [(1.0, w.response.as_slice())];
    static GRID: [f64; 2] = [0.05, 0.2];
    let o = opts(&GRID, true);
    let mut rows = estimate_pair(&w.tissue, &data(&w, &targets), &o).unwrap();
    let head = rows[0].effects.competent;
    assert!(head.theta.is_nan());
    assert!(rows[0].effects.incompetent.theta.is_nan(), "no fit ran");
    assert!(rows[0].curve.iter().all(|c| c.effect.theta.is_nan()));
    // The unadjusted difference needs no fit: its jackknife runs anyway.
    let unadj = rows[0].effects.unadj;
    assert!(unadj.theta.is_finite() && unadj.se.is_finite(), "{unadj:?}");
    assert!(!rows[0].jackknife.without_se[3], "{:?}", rows[0].jackknife);

    // The fitted guard's counts at the middle threshold, which decides.
    use crate::lr_activity::ligand_effect::contacts::competence;
    let detected: Vec<bool> = w.receptor.iter().map(|&r| r > 0.0).collect();
    let levels: Vec<Vec<bool>> = GRID
        .iter()
        .map(|&c| competence(&w.tissue.identity_bin, &detected, c))
        .collect();
    let x = Exposure::build(&w.tissue, &w.ligand, &o);
    let r = Response::build(&w.tissue, &targets);
    let fitted = fitted_effects(
        Rows::cells(&w.tissue),
        &x,
        &r,
        &levels,
        Sensitivity::NONE,
        &EffectOpts {
            fit_thin: true,
            ..o
        },
    )
    .unwrap();
    let want = fitted.levels[levels.len() / 2].scopes[0].competent;
    assert!(want.theta.is_nan());
    assert_eq!((head.n, head.n_treated), (want.n, want.n_treated));
    report(
        &mut rows,
        crate::lr_activity::ligand_effect::INTERNALS.min_arm,
    );
    assert!(rows[0].effects.competent.p().is_nan());
    assert!(
        rows[0]
            .warnings
            .starts_with("effect_dr, effect_ipw, effect_outcome not estimable: thin arm"),
        "{}",
        rows[0].warnings
    );
    assert!(rows[0].warnings.contains("competent receivers;"));
}

/// Every row (every column of the contact-effect table, the curve rows
/// included) of a pair with its hopeless fits skipped, beside the same pair
/// with every fit run
/// ([`crate::lr_activity::ligand_effect::options::EffectOpts::fit_thin`]),
/// but the overlap diagnostics: a fit the guard refuses keeps its own
/// (`mean_h`, `ess`), which a skipped fit never had.
fn skipped_and_fitted(w: &World, o: &EffectOpts) -> (String, String) {
    let targets = [(1.0, w.response.as_slice())];
    let run = |fit_thin: bool| {
        let o = EffectOpts { fit_thin, ..*o };
        let mut rows = estimate_pair(&w.tissue, &data(w, &targets), &o).unwrap();
        report(
            &mut rows,
            crate::lr_activity::ligand_effect::INTERNALS.min_arm,
        );
        let diagnostic = |line: &str| {
            let field = line.trim_start();
            field.starts_with("mean_h:") || field.starts_with("ess:")
        };
        let text = format!("{rows:#?}");
        let kept: Vec<&str> = text.lines().filter(|l| !diagnostic(l)).collect();
        kept.join("\n")
    };
    (run(false), run(true))
}

/// Skipping a fit whose every subset leaves an arm thin changes nothing in the
/// output: for a hopeless pair, and for a pair whose controls alone would be
/// estimable (no competent effect, so the incompetent effect is not read
/// either); every fit is skipped for both.
#[test]
fn skipped_fits_change_no_output() {
    let mut hopeless = world(7, 0.3, true);
    hopeless.ligand = (0..hopeless.ligand.len())
        .map(|i| if i % 500 == 7 { 3.0 } else { 0.0 })
        .collect();
    let mut controls_only = world(8, 0.3, false);
    // Only bin 1 detects the receptor, in about 15% of its cells: nobody
    // is competent at 0.2.
    controls_only.receptor = controls_only
        .receptor
        .iter()
        .zip(&controls_only.tissue.identity_bin)
        .map(|(&r, &b)| if b == 1 { r } else { 0.0 })
        .collect();
    static ONLY: [f64; 1] = [0.2];
    static GRID: [f64; 2] = [0.05, 0.2];
    for (w, grid) in [(&hopeless, &GRID[..]), (&controls_only, &ONLY[..])] {
        let (skipped, fitted) = skipped_and_fitted(w, &opts(grid, true));
        assert_eq!(skipped, fitted);
    }
}

/// A thin competent arm skips the fits: the receptor-negative control checks
/// an estimate the pair does not have.
#[test]
fn a_thin_competent_arm_drops_its_controls() {
    let mut w = world(8, 0.3, false);
    w.receptor = w
        .receptor
        .iter()
        .zip(&w.tissue.identity_bin)
        .map(|(&r, &b)| if b == 1 { r } else { 0.0 })
        .collect();
    let targets = [(1.0, w.response.as_slice())];
    static ONLY: [f64; 1] = [0.2];
    let o = opts(&ONLY, false);
    let row = &estimate_pair(&w.tissue, &data(&w, &targets), &o).unwrap()[0];
    assert_eq!(row.n_competent, 0);
    assert!(row.effects.competent.theta.is_nan());
    assert!(row.effects.incompetent.theta.is_nan());
    assert!(
        row.effects.incompetent.n > 0,
        "its counts are still reported"
    );
}

/// Competent only at a threshold looser than the middle one: no estimate, on
/// any threshold, with every fit skipped.
#[test]
fn a_pair_empty_at_the_middle_threshold_has_no_estimate() {
    let mut w = world(8, 0.3, false);
    w.receptor = w
        .receptor
        .iter()
        .zip(&w.tissue.identity_bin)
        .map(|(&r, &b)| if b == 1 { r } else { 0.0 })
        .collect();
    let targets = [(1.0, w.response.as_slice())];
    static GRID: [f64; 2] = [0.05, 0.2];
    let o = opts(&GRID, false);
    let row = &estimate_pair(&w.tissue, &data(&w, &targets), &o).unwrap()[0];
    assert_eq!(row.n_competent, 0);
    assert!(row.effects.competent.theta.is_nan());
    assert!(row.effects.incompetent.theta.is_nan());
    // The looser threshold alone does estimate this pair.
    static LOOSE: [f64; 1] = [0.05];
    let row = &estimate_pair(&w.tissue, &data(&w, &targets), &opts(&LOOSE, false)).unwrap()[0];
    assert!(row.effects.competent.theta.is_finite());
}

/// The step fits need the steps' propensities: asked for on threshold
/// fits built without them, they are an error, not a panic.
#[test]
fn step_fits_without_their_propensities_are_an_error() {
    let w = world(1, 0.3, false);
    let targets = [(1.0, w.response.as_slice())];
    let o = opts(&[0.1], false);
    let x = Exposure::build(&w.tissue, &w.ligand, &o);
    let r = Response::build(&w.tissue, &targets);
    let detected: Vec<bool> = w.receptor.iter().map(|&r| r > 0.0).collect();
    let levels = vec![crate::lr_activity::ligand_effect::contacts::competence(
        &w.tissue.identity_bin,
        &detected,
        0.1,
    )];
    let rows = Rows::cells(&w.tissue);
    let fits = ThresholdFits::new(rows, &x, &levels, &o).unwrap();
    let (design, cf) = (rows.design.view(), rows.cf);
    assert!(fit_main(design, cf, &fits, &r, Fit::Main, None, &o).is_ok());
    assert!(fit_main(design, cf, &fits, &r, Fit::Main, Some(0), &o).is_err());
    assert!(effects_on(rows, &fits, &r, Sensitivity::NONE, &o).is_ok());
    assert!(effects_on(rows, &fits, &r, Sensitivity::ALL, &o).is_err());
}

/// The prior is set in multiples of the estimand's own standard error, so the
/// weights over thresholds do not depend on the response's units: the same
/// estimates on a scale a thousand times larger weigh the same.
#[test]
fn threshold_weights_do_not_depend_on_the_response_units() {
    let parts = [
        est(0.004, 0.002, 30.0),
        est(0.006, 0.0025, 30.0),
        est(0.001, 0.0015, 30.0),
    ];
    let scaled = parts.map(|e| est(1000.0 * e.theta, 1000.0 * e.se, e.df));
    let scale = EffectOpts::default().abf_prior_scale;
    let a = abf_weights(&parts, scale);
    let b = abf_weights(&scaled, scale);
    assert_eq!((a.len(), b.len()), (parts.len(), parts.len()));
    for ((ka, wa), (kb, wb)) in a.iter().zip(&b) {
        assert_eq!(ka, kb);
        assert!((wa - wb).abs() < 1e-12, "{wa} vs {wb}");
    }
}

/// With the prior a multiple `c` of the median standard error, each threshold's
/// log Bayes factor is `½ ln(1 − s) + ½ z² s` with `s = c² m / (se² + c² m)`,
/// `m` the median squared standard error: the weights are those factors,
/// normalized.
#[test]
fn threshold_weights_follow_the_relative_prior() {
    let parts = [
        est(0.004, 0.002, 30.0),
        est(0.009, 0.003, 30.0),
        est(-0.001, 0.001, 30.0),
    ];
    let c: f64 = 10.0;
    let m = 0.002f64.powi(2);
    let log_bf: Vec<f64> = parts
        .iter()
        .map(|e| {
            let s = c * c * m / (e.se * e.se + c * c * m);
            0.5 * (1.0 - s).ln() + 0.5 * e.z() * e.z() * s
        })
        .collect();
    let top = log_bf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = log_bf.iter().map(|l| (l - top).exp()).sum();
    let w = abf_weights(&parts, c);
    assert_eq!(w.len(), parts.len());
    for ((k, got), l) in w.iter().zip(&log_bf) {
        let want = (l - top).exp() / total;
        assert!((got - want).abs() < 1e-12, "threshold {k}: {got} vs {want}");
    }
}

/// Thresholds whose standard error is zero cannot set the prior's scale: the
/// scale comes from the positive ones, and the weights stay finite.
#[test]
fn a_zero_standard_error_leaves_the_weights_finite() {
    let parts = [
        est(0.0, 0.0, 30.0),
        est(0.0, 0.0, 30.0),
        est(0.3, 0.1, 30.0),
    ];
    let w = abf_weights(&parts, 10.0);
    assert!(
        !w.is_empty() && w.iter().all(|&(_, x)| x.is_finite()),
        "{w:?}"
    );
    assert!(abf_average(&parts, 10.0).theta.is_finite());
}

// * Sharing a ligand's propensity

/// Every estimand of `a` and `b`, theta and se, equal up to the solver's
/// tolerance (NaN only where the other is NaN too).
fn assert_same_effects(what: &str, a: &EffectRow, b: &EffectRow) {
    let pick = |r: &EffectRow| -> Vec<(&'static str, Estimate)> {
        use crate::lr_activity::ligand_effect::tissue::STEP_NAMES;
        let e = &r.effects;
        let mut all = vec![
            ("effect", e.effect),
            ("competent", e.competent),
            ("effect_unadj", e.unadj),
            ("ipw", e.ipw),
            ("outcome", e.outcome),
            ("incompetent", e.incompetent),
            ("nospill", e.nospill),
        ];
        all.extend(STEP_NAMES.into_iter().zip(e.steps));
        all
    };
    for ((name, x), (_, y)) in pick(a).into_iter().zip(pick(b)) {
        for (part, u, v) in [("theta", x.theta, y.theta), ("se", x.se, y.se)] {
            let same = (u.is_nan() && v.is_nan()) || (u - v).abs() <= 1e-6 * (1.0 + u.abs());
            assert!(same, "{what} {name}.{part}: alone {u} vs shared {v}");
        }
    }
}

/// Pairs that share a ligand share its propensity: one fit per threshold on
/// the design and the ligand's own columns, the same as each pair fitted
/// alone, so every estimand agrees with it. Every fit starts cold, so a
/// pair's estimates are the same bits whichever of the ligand's pairs ran
/// first; and a later pair whose thresholds the first already fitted adds no
/// fit of its own.
#[test]
fn a_ligands_shared_propensity_is_each_pairs_own() {
    use crate::lr_activity::ligand_effect::estimate::estimate_pair_shared;
    use crate::lr_activity::ligand_effect::fits::LigandShare;
    let w = world(31, 0.3, false);
    let targets = [(1.0, w.response.as_slice())];
    // A second receptor of the same ligand, detected in other bins.
    let other: Vec<f64> = w
        .tissue
        .identity_bin
        .iter()
        .map(|&b| (b != 1) as u8 as f64)
        .collect();
    let pairs = [
        data(&w, &targets),
        PairData {
            receptor: "R2",
            receptor_counts: &other,
            subunits: Default::default(),
            shuffle_seed: 7,
            ..data(&w, &targets)
        },
    ];
    let o = opts(&[0.05, 0.1, 0.2], true);
    let alone: Vec<Vec<EffectRow>> = pairs
        .iter()
        .map(|p| estimate_pair(&w.tissue, p, &o).unwrap())
        .collect();
    // Each pair's shared rows, the pairs run in `order`.
    let shared_in = |order: [usize; 2]| -> Vec<Vec<EffectRow>> {
        let share = LigandShare::default();
        let mut out: Vec<Vec<EffectRow>> = vec![Vec::new(), Vec::new()];
        for (i, &k) in order.iter().enumerate() {
            let before = share.fits();
            out[k] = estimate_pair_shared(
                &w.tissue,
                &pairs[k],
                &o,
                &share,
                LinesFor::ContactEffectTable,
            )
            .unwrap();
            if i == 0 {
                assert!(share.fits() > 0, "the first pair fits the ligand's bases");
            } else {
                assert_eq!(share.fits(), before, "pair {k} reuses every base");
            }
        }
        out
    };
    let (forward, backward) = (shared_in([0, 1]), shared_in([1, 0]));
    for k in 0..2 {
        assert_eq!(alone[k].len(), forward[k].len());
        for (a, b) in alone[k].iter().zip(&forward[k]) {
            assert_same_effects(&format!("pair {k} {}", a.section), a, b);
        }
        for (f, b) in forward[k].iter().zip(&backward[k]) {
            let bits = |r: &EffectRow| {
                (
                    r.effects.competent.theta.to_bits(),
                    r.effects.competent.se.to_bits(),
                )
            };
            assert_eq!(
                bits(f),
                bits(b),
                "pair {k} {} depends on the order",
                f.section
            );
        }
    }
}

/// A null draw's lines carry lra's estimators exactly as the table's lines
/// do, each with its jackknife SE and df, and nothing the null table does
/// not hold: no field method, `marginal_cor`, sensitivity fit or
/// threshold–response curve is read.
#[test]
fn a_null_draws_lines_carry_lras_estimators_alone() {
    use crate::lr_activity::ligand_effect::field_methods::FieldMethodResults;
    use crate::lr_activity::ligand_effect::fits::LigandShare;
    use crate::lr_activity::ligand_effect::null_draws::NULL_ESTIMATORS;
    let w = plain_world();
    let targets = [(1.0, w.response.as_slice())];
    let o = opts(&[0.1], true);
    let pair = data(w, &targets);
    let estimate = |lines: LinesFor| {
        estimate_pair_shared(&w.tissue, &pair, &o, &LigandShare::default(), lines).unwrap()
    };
    let table = estimate(LinesFor::ContactEffectTable);
    let draw = estimate(LinesFor::NullDraw);
    assert_eq!(table.len(), draw.len());
    let pooled = &table[0];
    assert!(pooled.effects.competent.theta.is_finite() && !pooled.curve.is_empty());
    assert!(pooled
        .field_methods
        .coexpression_log_odds
        .statistic
        .is_finite());
    assert!(pooled.marginal_cor.theta.is_finite());
    let none = format!("{:?}", FieldMethodResults::NONE);
    for (t, d) in table.iter().zip(&draw) {
        for (name, of) in NULL_ESTIMATORS {
            let bits = |r: &EffectRow| {
                let e = of(r);
                [e.theta, e.se, e.df].map(f64::to_bits)
            };
            assert_eq!(bits(t), bits(d), "{name} on {}", t.section);
        }
        assert_eq!(format!("{:?}", d.field_methods), none, "{}", d.section);
        assert!(d.curve.is_empty() && d.marginal_cor.theta.is_nan());
        let sensitivity = d.effects.steps.iter().chain([&d.effects.nospill]);
        assert!(sensitivity.into_iter().all(|e| e.theta.is_nan()));
    }
}

/// Every line reads the estimator jackknife and records it alike: the
/// pooled line's ratio is finite, and a region line's effect and contrasts
/// take it as a floor under their clustered SE under `--region-jackknife
/// no-refit`, never narrowed, over every tile of its section.
#[test]
fn every_line_records_its_jackknife_and_region_lines_are_never_narrowed() {
    let (w, rows) = regions_world();
    assert!(
        rows[0].jackknife.competent.is_finite(),
        "{:?}",
        rows[0].jackknife
    );
    assert!(rows[0].jackknife.replicates > 0);
    for r in &rows[1..] {
        let j = r.jackknife;
        assert_eq!(j.replicates, w.tissue.cf.n_clusters(), "{}", r.section);
        assert!(j.competent >= 1.0, "{}: {j:?}", r.section);
        assert!(j.versus_rest >= 1.0, "{}: {j:?}", r.section);
        assert!(!j.without_se.iter().any(|&x| x), "{}: {j:?}", r.section);
    }
}
