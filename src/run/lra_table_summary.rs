//! How `run_lra`'s and `run_lra_merge`'s replies summarize a finished
//! contact-effect table: its pooled pairs read by one estimator, which the
//! reply names, those with that estimator's smallest p first.

use crate::lr_activity::ligand_effect::output::{
    self, percent_text, rank_pooled, read_pooled_effects, Estimator,
};
use serde_json::{json, Value};
use std::path::Path;

/// Pairs the reply lists, of those with an estimate by the estimator it
/// names, smallest p first (as the run summary).
const TOP_PAIRS: usize = 5;

/// A contact-effect table's pooled pairs in a few lines
/// ([`effects_summary`]), and how to read it.
pub(super) fn table_summary(table: &Path) -> anyhow::Result<Value> {
    let estimator = Estimator::default();
    let rows = read_pooled_effects(&table.to_string_lossy(), estimator)
        .map_err(|e| anyhow::anyhow!("{}: {e}", table.display()))?;
    let mut r = effects_summary(&rows, estimator);
    r["reading"] = "one row per pair and section (`all` pooled); estimable and top read the \
         estimator `estimate` names (effect_dr, effect_outcome and effect_ipw stand side by \
         side in the table, none above another); warnings names each estimator without an \
         estimate and why"
        .into();
    Ok(r)
}

/// The pooled pairs `rows`, read by `estimator`, in a few lines that name
/// it (`estimate`): how many, how many have an estimate by it, and those
/// with its smallest p (percent change with its 95% interval, and p).
pub(super) fn effects_summary(rows: &[output::PooledEffect], estimator: Estimator) -> Value {
    debug_assert!(rows.iter().all(|r| r.estimator == estimator));
    let estimate = estimator.column();
    let ranked = rank_pooled(rows);
    let top: Vec<Value> = ranked
        .iter()
        .take(TOP_PAIRS)
        .map(|r| {
            json!({
                "ligand": r.ligand,
                "receptor": r.receptor,
                "change": percent_text(r.pct, r.pct_lo, r.pct_hi),
                "p": sig(r.p),
            })
        })
        .collect();
    json!({ "pairs": rows.len(), "estimate": estimate, "estimable": ranked.len(), "top": top })
}

/// A probability (a p) to three significant digits; null when there is none.
fn sig(x: f64) -> Value {
    format!("{x:.2e}")
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .map_or(Value::Null, Value::from)
}
