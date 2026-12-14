//! Where the tables are written.

/// The effects at each exposure threshold written beside the
/// contact-effect table `table`, the full one or a subset's:
/// `{table without .parquet}.thresholds.parquet`.
pub fn thresholds_beside(table: &str) -> String {
    beside(table, THRESHOLDS)
}

/// [`thresholds_beside`] as runs before 0.17.31 named it,
/// `{table without .parquet}.curve.parquet`: read, never written (and
/// removed when its table is written again).
pub fn curve_beside(table: &str) -> String {
    beside(table, CURVE)
}

/// The tables older runs wrote beside `table` and this one does not: the
/// curve table ([`curve_beside`]) and the per-type-pair table of
/// `--marginal-baselines` (before 0.17.44), removed when `table` is written
/// again so none is read as its.
pub fn retired_beside(table: &str) -> [String; 2] {
    [curve_beside(table), beside(table, CELL_TYPE)]
}

/// The thresholds table beside `table` as it is on disk: [`thresholds_beside`],
/// else the [`curve_beside`] of a run before 0.17.31; `None` when neither is
/// there.
#[cfg(feature = "view")]
pub fn existing_thresholds_beside(table: &str) -> Option<String> {
    [thresholds_beside(table), curve_beside(table)]
        .into_iter()
        .find(|p| std::path::Path::new(p).is_file())
}

/// The null draws' estimates (`--null-permutations`) beside the
/// contact-effect table `table`: `{table without .parquet}.null.parquet`.
pub fn null_beside(table: &str) -> String {
    beside(table, NULL)
}

/// Every ligand's propensity coefficients (`--propensity-coefficients`)
/// beside the contact-effect table `table`:
/// `{table without .parquet}.propensity.parquet`.
pub fn propensity_beside(table: &str) -> String {
    beside(table, PROPENSITY)
}

/// What every table written beside a contact-effect table, now or by an
/// older run, is named by after the table's name: none of them is an
/// effect table.
const BESIDE_TABLES: [&str; 5] = [THRESHOLDS, CURVE, NULL, PROPENSITY, CELL_TYPE];
const THRESHOLDS: &str = "thresholds";
const CURVE: &str = "curve";
const NULL: &str = "null";
const PROPENSITY: &str = "propensity";
const CELL_TYPE: &str = "celltype";

/// Whether `path` is a table beside a contact-effect table
/// ([`BESIDE_TABLES`]).
pub fn is_beside_table(path: &str) -> bool {
    path.strip_suffix(".parquet")
        .and_then(|p| p.rsplit_once('.'))
        .is_some_and(|(_, what)| BESIDE_TABLES.contains(&what))
}

/// `{table without .parquet}.{what}.parquet`.
fn beside(table: &str, what: &str) -> String {
    format!(
        "{}.{what}.parquet",
        table.strip_suffix(".parquet").unwrap_or(table)
    )
}

/// `{out}.lra-simulate.parquet`, the power and calibration check.
pub fn lra_simulate_path(out: &str) -> String {
    format!("{out}.lra-simulate.parquet")
}

/// `{out}.lra-simulate.by-stratum.parquet`, each run read on the whole
/// tissue and on every stratum ([`super::write_sim_strata`]).
pub fn lra_simulate_by_stratum_path(out: &str) -> String {
    format!("{out}.lra-simulate.by-stratum.parquet")
}

/// The table of stratum reads beside the simulate table `table`
/// (`{out}.lra-simulate.parquet`); none for a path that is not one.
#[cfg(feature = "view")]
pub fn strata_table_beside(table: &str) -> Option<String> {
    table
        .strip_suffix(".lra-simulate.parquet")
        .map(lra_simulate_by_stratum_path)
}

/// `{out}.lra-simulate.json`, a single-scenario call's sidecar: written last,
/// so its presence marks the call complete.
pub fn lra_simulate_sidecar_path(out: &str) -> String {
    format!("{out}{SIDECAR_SUFFIX}")
}

/// `{out}.lra.merge.json`: the run key of the shards `pinto lra merge` put
/// together, beside its tables.
pub fn merge_record_path(out: &str) -> String {
    format!("{out}.lra.merge.json")
}

/// What a single-scenario call's sidecar is named by, after its prefix.
pub const SIDECAR_SUFFIX: &str = ".lra-simulate.json";
