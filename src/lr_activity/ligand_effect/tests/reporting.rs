//! Across pairs: the t and normal references, the p-values and warnings,
//! and co-expression's local fdr over a family of pairs.

use crate::lr_activity::ligand_effect::averaging::AbfSummary;
use crate::lr_activity::ligand_effect::effects::ScopeEffects;
use crate::lr_activity::ligand_effect::field_methods::{FieldMethodResults, MethodResult};
use crate::lr_activity::ligand_effect::inference::{
    t_crit_975, t_two_sided_p, upper_normal_p, Estimate, Z_975,
};
use crate::lr_activity::ligand_effect::report::report;
use crate::lr_activity::ligand_effect::rows::EffectRow;
use crate::lr_activity::ligand_effect::INTERNALS;

// * p-values and normal scores

#[test]
fn normal_tails() {
    let inf = f64::INFINITY;
    assert!((t_two_sided_p(1.959_964, inf) - 0.05).abs() < 1e-6);
    assert!((t_two_sided_p(-1.959_964, inf) - 0.05).abs() < 1e-6);
    assert!((upper_normal_p(1.644_854) - 0.05).abs() < 1e-6);
    assert!((upper_normal_p(-1.644_854) - 0.95).abs() < 1e-6);
    assert!(t_two_sided_p(f64::NAN, inf).is_nan());
}

/// Tabulated t: the upper 2.5% points at 1, 10 and 70 degrees of freedom,
/// and the p they give back.
#[test]
fn t_reference_matches_tables() {
    for (df, q) in [(1.0, 12.706_2), (10.0, 2.228_14), (70.0, 1.994_44)] {
        assert!(
            (t_crit_975(df) - q).abs() < 1e-3,
            "df {df}: {}",
            t_crit_975(df)
        );
        assert!((t_two_sided_p(q, df) - 0.05).abs() < 1e-4);
    }
    assert!((t_crit_975(f64::INFINITY) - Z_975).abs() < 1e-14);
    assert!(t_crit_975(0.0).is_nan() && t_crit_975(f64::NAN).is_nan());
    assert!(t_crit_975(0.5) > t_crit_975(1.0));
    // Heavier tails than the normal at the same statistic.
    assert!(t_two_sided_p(2.0, 20.0) > t_two_sided_p(2.0, f64::INFINITY));
}

fn est(theta: f64, se: f64) -> Estimate {
    Estimate {
        theta,
        se,
        n: 400,
        n_treated: 150,
        mean_h: 0.2,
        ess: 300.0,
        // The normal reference, so p-values read as the z's below.
        df: f64::INFINITY,
    }
}

/// The co-expression log odds read at z `z` on the normal reference: its
/// statistic, SE 0.1 and one-sided p.
fn coexpression_at(z: f64) -> MethodResult {
    MethodResult {
        statistic: z * 0.1,
        standard_error: 0.1,
        degrees_of_freedom: f64::INFINITY,
        p_value: upper_normal_p(z),
    }
}

/// A row of the whole tissue, its pooled line (`all`) or a section's,
/// with an `effect_dr` z (the other estimators of the competent effect
/// alike) and a co-expression z.
fn row(section: &str, ligand: &str, z: f64, zc: f64) -> EffectRow {
    use crate::lr_activity::ligand_effect::rows::stratum_kind;
    use crate::lr_activity::ligand_effect::tissue::{Scope, ALL_SECTIONS};
    let nan = Estimate::nan(0, 0);
    let scope = match section {
        ALL_SECTIONS => Scope::All,
        _ => Scope::Section(0),
    };
    EffectRow {
        section: section.into(),
        stratum_kind: stratum_kind(None, scope),
        ligand: ligand.into(),
        receptor: "R".into(),
        n_targets: 10,
        n_removed: 0,
        n_receivers: 1000,
        n_competent: 400,
        n_exposed: 300,
        threshold: 0.0,
        marginal_cor: nan,
        effects: ScopeEffects {
            effect: est(z * 0.05, 0.05),
            competent: est(z * 0.05, 0.05),
            unadj: est(z * 0.05, 0.05),
            ipw: est(z * 0.05, 0.05),
            outcome: est(z * 0.05, 0.05),
            incompetent: est(0.0, 0.05),
            versus_rest: nan,
            steps: [nan; 3],
            nospill: nan,
            abf: AbfSummary::NONE,
        },
        curve: Vec::new(),
        field_methods: FieldMethodResults {
            coexpression_log_odds: coexpression_at(zc),
            ..FieldMethodResults::NONE
        },
        field_methods_response: FieldMethodResults::NONE,
        jackknife: crate::lr_activity::ligand_effect::jackknife::Jackknife::NONE,
        coexpression_lfdr: f64::NAN,
        coexpression_resp_lfdr: f64::NAN,
        warnings: String::new(),
    }
}

/// Null pairs in section `all`, enough for co-expression's local fdr.
const NULL_PAIRS: usize = 150;

/// The normal's quantile at `u`.
fn normal_quantile(u: f64) -> f64 {
    use legume_numeric::continuous_distribution::{
        ContinuousDistributionSymmetricAboutZero, StandardNormalDistribution,
    };
    StandardNormalDistribution.quantile(u)
}

/// `rows`, then [`NULL_PAIRS`] null pairs after them, every statistic at the
/// normal's quantiles.
fn among_nulls(mut rows: Vec<EffectRow>) -> Vec<EffectRow> {
    let q = |k: usize| normal_quantile((k as f64 + 0.5) / NULL_PAIRS as f64);
    rows.extend((0..NULL_PAIRS).map(|k| row("all", &format!("N{k}"), q(k), q(NULL_PAIRS - 1 - k))));
    rows
}

/// Every row gets its local fdrs, the not estimable say why, and nothing is
/// judged.
#[test]
fn report_gives_p_values_and_says_why_a_pair_has_no_estimate() {
    let mut rows = among_nulls(vec![
        row("all", "L1", 10.0, 10.0),
        row("all", "L1", 0.0, -3.0),
        row("all", "L3", f64::NAN, 10.0),
        // Alone in its section: too few for a local fdr.
        row("s1", "L1", 10.0, 10.0),
    ]);
    rows[2].effects.competent = Estimate::nan(400, 3);
    report(&mut rows, INTERNALS.min_arm);
    assert!(rows[0].warnings.is_empty(), "{}", rows[0].warnings);
    assert!(
        rows[2].warnings.contains("thin arm"),
        "{}",
        rows[2].warnings
    );
    // A section too small has no local fdr.
    assert!(rows[3].coexpression_lfdr.is_nan());
    // Far out the null is gone, at its centre it is all there is.
    assert!(rows[0].coexpression_lfdr < 1e-6);
    // One-sided: a negative co-expression score is null.
    assert_eq!(rows[1].coexpression_lfdr, 1.0);
}

/// Each form's co-expression gets its own local fdr, fitted to its own
/// scores: the response form's, moved into its place, reads as the
/// receptor's did, and a form the run did not read has none.
#[test]
fn each_form_s_coexpression_has_its_own_local_fdr() {
    let mut rows = among_nulls(vec![
        row("all", "L1", 10.0, 10.0),
        row("all", "L2", 0.0, -3.0),
    ]);
    report(&mut rows, INTERNALS.min_arm);
    let receptor: Vec<f64> = rows.iter().map(|r| r.coexpression_lfdr).collect();
    assert!(rows.iter().all(|r| r.coexpression_resp_lfdr.is_nan()));
    for r in rows.iter_mut() {
        r.field_methods_response = r.field_methods;
        r.field_methods = FieldMethodResults::NONE;
    }
    report(&mut rows, INTERNALS.min_arm);
    let response: Vec<f64> = rows.iter().map(|r| r.coexpression_resp_lfdr).collect();
    assert_eq!(format!("{response:?}"), format!("{receptor:?}"));
    assert!(rows.iter().all(|r| r.coexpression_lfdr.is_nan()));
    assert!(response[0] < 1e-6, "{response:?}");
}

/// Each warning names the estimators it is about. The guard's refusal of
/// `effect_dr` leaves `effect_ipw` and `effect_outcome` without an
/// estimate too, but not `effect_unadj`, which needs no fit; an estimator
/// that passed the guard and still has none is named alone; the tile
/// jackknife's lost SEs are named by estimator, `effect_dr` among them.
#[test]
fn warnings_name_each_estimator_without_an_estimate() {
    let nan = Estimate::nan(400, 3);
    let mut refused = row("all", "L1", f64::NAN, 0.0);
    refused.effects.unadj = est(0.1, 0.05);
    refused.effects.competent = nan;
    let mut without_ipw = row("all", "L2", 3.0, 0.0);
    without_ipw.effects.ipw = Estimate::nan(400, 150);
    let mut dr_without_se = row("all", "L3", 3.0, 0.0);
    dr_without_se.effects.competent.se = f64::NAN;
    dr_without_se.jackknife.without_se[0] = true;
    // no usable SE for the unadjusted difference (both arms filled) beside
    // the guard's refusal of the fitted ones: two reasons, each named
    let mut unadj_without_se = row("all", "L4", f64::NAN, 0.0);
    unadj_without_se.effects.competent = nan;
    unadj_without_se.effects.unadj = Estimate::nan(400, 3);
    let mut rows = vec![refused, without_ipw, dr_without_se, unadj_without_se];
    report(&mut rows, INTERNALS.min_arm);
    assert!(
        rows[0].warnings.starts_with(
            "effect_dr, effect_ipw, effect_outcome not estimable: thin arm (3 exposed"
        ),
        "{}",
        rows[0].warnings
    );
    assert!(!rows[0].warnings.contains("effect_unadj"));
    assert!(
        rows[1]
            .warnings
            .starts_with("effect_ipw not estimable: at no exposure threshold"),
        "{}",
        rows[1].warnings
    );
    assert_eq!(
        rows[2].warnings,
        "no standard error for effect_dr: deleting a tile leaves the estimate undefined, so \
         its tile jackknife (on a region line under --region-jackknife refit, the refitting \
         one) has none"
    );
    let w = &rows[3].warnings;
    assert!(
        w.starts_with("effect_dr, effect_ipw, effect_outcome not estimable: thin arm"),
        "{w}"
    );
    assert!(
        w.contains("; effect_unadj not estimable: at no exposure threshold"),
        "{w}"
    );
}

/// The run summary counts and ranks by the estimator it names, so a line
/// whose `effect_dr` has no SE but whose `effect_outcome` has an estimate
/// counts as having one, and its warnings speak of `effect_dr` alone.
#[test]
fn the_run_summary_names_the_estimator_it_counts() {
    use crate::lr_activity::ligand_effect::output::{console_summary, Estimator};
    let mut dr_without_se = row("all", "L1", 3.0, 0.0);
    dr_without_se.effects.competent.se = f64::NAN;
    dr_without_se.jackknife.without_se[0] = true;
    let mut rows = vec![dr_without_se, row("all", "L2", f64::NAN, 0.0)];
    report(&mut rows, INTERNALS.min_arm);
    assert_eq!(Estimator::default().column(), "effect_outcome");
    let text = console_summary(&rows, "o.lra.parquet", Some("checked"));
    assert!(
        text.starts_with("lra: 2 pairs, 1 with an effect_outcome estimate\n"),
        "{text}"
    );
    assert!(text.contains("smallest effect_outcome p: L1-R"), "{text}");
    assert!(
        !rows[0].warnings.contains("effect_outcome"),
        "{}",
        rows[0].warnings
    );
}

/// Spatial autocorrelation moves every co-expression score alike: the null
/// fitted to the bulk widens with it, where `N(0, 1)` would not.
#[test]
fn an_inflated_coexpression_family_is_read_against_its_own_null() {
    use crate::lr_activity::ligand_effect::inference::normal_score_of_upper_p;
    use crate::util::local_fdr::{two_groups, NormalNull};
    let mut rows = among_nulls(vec![row("all", "L1", 0.0, 4.5)]);
    for r in rows.iter_mut() {
        let z = r.field_methods.coexpression_log_odds.statistic / 0.1;
        r.field_methods.coexpression_log_odds = coexpression_at(1.6 * z);
    }
    report(&mut rows, INTERNALS.min_arm);
    let z: Vec<f64> = rows
        .iter()
        .map(|r| normal_score_of_upper_p(r.field_methods.coexpression_log_odds.p_value))
        .collect();
    let theoretical = two_groups(&z, NormalNull::THEORETICAL).lfdr[0];
    let r = &rows[0];
    assert!(
        r.coexpression_lfdr > theoretical,
        "{} {theoretical}",
        r.coexpression_lfdr
    );
}

/// A co-expression score whose p is 0 (an SE of 0) stays in the fit as
/// signal rather than dropping out.
#[test]
fn the_strongest_coexpression_stays_in_the_local_fdr() {
    let mut rows = among_nulls(vec![row("all", "L1", 10.0, 10.0)]);
    rows[0].field_methods.coexpression_log_odds = MethodResult {
        standard_error: 0.0,
        p_value: 0.0,
        ..coexpression_at(10.0)
    };
    report(&mut rows, INTERNALS.min_arm);
    assert_eq!(rows[0].coexpression_lfdr, 0.0);
}

// * One lra run's family in `lra-simulate`'s by-stratum table

/// A single-scenario call's planted and null pairs are one `lra` run: the
/// null pairs' scenario (effect withheld, the planted pairs' noise) reads
/// as their planted pairs', so each stratum's family holds both labels;
/// each replicate is a run of its own, and a grid's null scenario is its
/// own.
#[test]
fn a_call_s_planted_and_null_pairs_are_one_lra_run() {
    use crate::lr_activity::ligand_effect::output::{lra_run_of, LraRun};
    use crate::lr_activity::ligand_effect::simulate::{Scenario, SimRow};
    let planted = Scenario {
        effect_pve: 0.1,
        ..Scenario::default()
    };
    let null = Scenario {
        effect_pve: 0.0,
        noise_effect_pve: Some(0.1),
        ..planted
    };
    for s in [planted, null] {
        let p = s.planted_pairs_scenario();
        assert_eq!((p.effect_pve, p.noise_effect_pve), (0.1, None));
    }
    let grid_null = Scenario::default().planted_pairs_scenario();
    assert_eq!(
        (grid_null.effect_pve, grid_null.noise_effect_pve),
        (0.0, None)
    );
    let run = |scenario: Scenario, rep: usize| SimRow {
        scenario: Scenario { rep, ..scenario },
        ..super::regions::planted_run(0)
    };
    let runs = |rows: &[SimRow]| -> Vec<LraRun> { rows.iter().map(lra_run_of).collect() };
    let one_rep = runs(&[run(planted, 0), run(null, 0), run(planted, 0), run(null, 0)]);
    assert!(one_rep.iter().all(|r| *r == one_rep[0]), "{one_rep:?}");
    let two_reps = runs(&[run(planted, 0), run(null, 0), run(planted, 1), run(null, 1)]);
    assert_eq!(two_reps[0], two_reps[1]);
    assert_eq!(two_reps[2], two_reps[3]);
    assert_ne!(two_reps[0], two_reps[2]);
    let grid = runs(&[run(Scenario::default(), 0), run(planted, 0)]);
    assert_ne!(grid[0], grid[1], "a grid's null scenario is its own run");
}
