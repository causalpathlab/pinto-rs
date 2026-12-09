//! Across pairs: each row's p-values, co-expression's local fdr, and why a
//! row has no estimate. Nothing is judged: the statistics are reported and
//! the reader decides.
//!
//! The causal statistics (the competent effect, the effect in
//! receptor-negative receivers, their contrast) are reported as estimate,
//! SE, df and two-sided p against the theoretical null: the effect's and
//! the contrast's SE from the tile jackknife, the receptor-negative
//! effect's the clustered one, which no jackknife widens. Co-expression, a
//! baseline that spatial autocorrelation shifts and widens alike in every
//! pair, also gets Efron's local fdr within its section, under the null
//! fitted to the bulk of the section's pairs.

use super::field_methods::FieldMethodsForm;
use super::inference::{normal_score_of_upper_p, ONE_CLUSTER_DF};
use super::jackknife::{slot, ESTIMATORS};
use super::options::thin_arm;
use super::rows::EffectRow;
use crate::util::local_fdr::{two_groups, NormalNull};

/// Fewest finite co-expression scores in a section for their local fdr: the
/// two-group model's null and mixture density are fitted to the section
/// itself, and a handful of scores fit neither. A smaller section (a short
/// `--only` list, a small community) reports co-expression's p alone.
pub const MIN_STATISTICS_FOR_LOCAL_FDR: usize = 100;

/// p-values, co-expression's local fdr and warnings for every row, within
/// each section (the pooled rows, `all`, form their own family). `min_arm`
/// is [`super::options::EffectOpts::min_arm`], to say why a pair is not
/// estimable.
pub fn report(rows: &mut [EffectRow], min_arm: usize) {
    let mut by_section: std::collections::HashMap<Box<str>, Vec<usize>> = Default::default();
    for (i, r) in rows.iter().enumerate() {
        by_section.entry(r.section.clone()).or_default().push(i);
    }
    for (section, idx) in &by_section {
        for form in FieldMethodsForm::ALL {
            let lfdr = form_local_fdr(section, idx, rows, form);
            for (&i, x) in idx.iter().zip(lfdr) {
                rows[i].set_coexpression_lfdr(form, x);
            }
        }
        for &i in idx {
            rows[i].warnings = warnings(&rows[i], min_arm);
        }
    }
}

/// Co-expression's local fdr over the section's rows `idx` in one `form`
/// of the field methods: NaN throughout for a form the run did not read
/// (no p at all), without fitting.
fn form_local_fdr(
    section: &str,
    idx: &[usize],
    rows: &[EffectRow],
    form: FieldMethodsForm,
) -> Vec<f64> {
    // each log odds' p (on t with its df) put on the normal's scale for the
    // two-group model
    let z: Vec<f64> = (idx.iter())
        .map(|&i| {
            let p = rows[i].field_methods_in(form).coexpression_log_odds.p_value;
            normal_score_of_upper_p(p)
        })
        .collect();
    if z.iter().all(|x| x.is_nan()) {
        return z;
    }
    coexpression_local_fdr(section, &z)
}

/// Co-expression's local fdr over one section's scores `z` (one-sided,
/// positive), under the null fitted to their bulk; NaN in a section too
/// small to fit, or where the bulk has no spread.
fn coexpression_local_fdr(section: &str, z: &[f64]) -> Vec<f64> {
    let finite = z.iter().filter(|x| x.is_finite()).count();
    if finite < MIN_STATISTICS_FOR_LOCAL_FDR {
        log::info!(
            "co-expression, section {section}: {finite} scores, too few for a local fdr \
             ({MIN_STATISTICS_FOR_LOCAL_FDR} needed)"
        );
        return vec![f64::NAN; z.len()];
    }
    match NormalNull::empirical(z) {
        Some(null) => {
            let fit = two_groups(z, null);
            log::info!(
                "co-expression, section {section}: null N({:.2}, {:.2}²), null share {:.2}, \
                 over {finite} scores",
                null.mean,
                null.sd,
                fit.null_share
            );
            fit.lfdr
        }
        None => {
            log::info!("co-expression, section {section}: no spread in the bulk, no fitted null");
            vec![f64::NAN; z.len()]
        }
    }
}

/// Why the doubly robust competent effect (`effect_dr`) was refused by the
/// guard ([`super::options::EffectOpts::guard`]), or has nothing to read.
fn not_estimable_reason(row: &EffectRow, min_arm: usize) -> String {
    let head = row.effects.competent;
    if row.n_competent == 0 {
        "no receptor-competent receivers".into()
    } else if thin_arm(min_arm, head.n, head.n_treated) {
        format!(
            "thin arm ({} exposed, {} unexposed competent receivers; \
             internal guard min_arm {min_arm}, see outputs.lra.settings in the manifest)",
            head.n_treated,
            head.n.saturating_sub(head.n_treated),
        )
    } else if head.df == ONE_CLUSTER_DF {
        "the competent receivers lie in one variance cluster (spatial tile), so the \
         standard error has no degrees of freedom"
            .into()
    } else {
        format!(
            "low overlap (mean overlap weight {:.3}, effective sample size {:.0}, of the \
             refused fits; internal guards min_overlap / min_ess, see outputs.lra.settings \
             in the manifest)",
            head.mean_h, head.ess
        )
    }
}

/// The row's warnings, each naming the estimators (by their columns) it
/// is about, so an estimator with an estimate is never read as without
/// one: which of the competent effect's estimators have no estimate and
/// why, and which estimators the tile jackknife left without an SE.
///
/// `effect_ipw` and `effect_outcome` are read only where `effect_dr` passes
/// the guard ([`super::effects`]), so a refusal of `effect_dr` leaves them
/// without an estimate for the same reason. `effect_unadj` needs no fit: it
/// shares that reason only where an arm of its own is empty (no competent
/// receiver, or none exposed or unexposed), which the reason's counts show.
/// Any other estimator without an estimate, `effect_unadj` among them, had
/// no usable standard error at any exposure threshold and competence level
/// ([`NO_TILE_VARIANCE`]).
fn warnings(row: &EffectRow, min_arm: usize) -> String {
    let e = &row.effects;
    let lost = row.jackknife.without_se;
    let estimate = |j: usize| ESTIMATORS[j].1(e);
    let missing = |j: usize| {
        let x = estimate(j);
        !(x.theta.is_finite() && x.se.is_finite()) && !lost[j]
    };
    // the guard's reason: for the fitted estimators wherever it refused
    // `effect_dr`; for `effect_unadj` where an arm of its own is empty,
    // which is that reason's thin arm (or no competent receiver) too
    let refused = |j: usize| {
        if j == slot::UNADJ {
            let x = estimate(j);
            x.n_treated == 0 || x.n_treated == x.n
        } else {
            !e.competent.theta.is_finite()
        }
    };
    let named = |js: &[usize]| -> String {
        let names: Vec<&str> = js.iter().map(|&j| ESTIMATORS[j].0).collect();
        names.join(", ")
    };
    let (by_guard, by_tiles): (Vec<usize>, Vec<usize>) = slot::COMPETENT_EFFECT
        .filter(|&j| missing(j))
        .partition(|&j| refused(j));
    let mut out = Vec::new();
    if !by_guard.is_empty() {
        out.push(format!(
            "{} not estimable: {}",
            named(&by_guard),
            not_estimable_reason(row, min_arm)
        ));
    }
    if !by_tiles.is_empty() {
        out.push(format!(
            "{} not estimable: {NO_TILE_VARIANCE}",
            named(&by_tiles)
        ));
    }
    let lost: Vec<usize> = (0..ESTIMATORS.len()).filter(|&j| lost[j]).collect();
    if !lost.is_empty() {
        out.push(format!(
            "no standard error for {}: deleting a tile leaves the estimate undefined, so \
             its tile jackknife (on a region line under --region-jackknife refit, the \
             refitting one) has none",
            named(&lost)
        ));
    }
    out.join("; ")
}

/// Why an estimator that passed every guard has no estimate: no analysis
/// (exposure threshold, competence level, weighting) gave it a usable
/// standard error ([`super::inference::usable`]), so neither Rubin's rules
/// nor the average over thresholds has one to read.
const NO_TILE_VARIANCE: &str = "at no exposure threshold and competence level does it have a \
     standard error: deleting a tile leaves it undefined there (an arm within a single tile), \
     or fewer than two tiles carry it";
