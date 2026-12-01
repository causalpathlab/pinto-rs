//! Where the tables are written.

/// The effects at each exposure threshold written beside the
/// contact-effect table `table`, the full one or a subset's:
/// `{table without .parquet}.thresholds.parquet`.
pub fn thresholds_beside(table: &str) -> String {
    beside(table, "thresholds")
}

/// [`thresholds_beside`] as runs before 0.17.31 named it,
/// `{table without .parquet}.curve.parquet`: read, never written (and
/// removed when its table is written again).
pub fn curve_beside(table: &str) -> String {
    beside(table, "curve")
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

/// The per-type-pair table (`--marginal-baselines`) beside the
/// contact-effect table `table`: `{table without .parquet}.celltype.parquet`.
pub fn celltype_beside(table: &str) -> String {
    beside(table, "celltype")
}

/// The null draws' estimates (`--null-permutations`) beside the
/// contact-effect table `table`: `{table without .parquet}.null.parquet`.
pub fn null_beside(table: &str) -> String {
    beside(table, "null")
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

/// `{out}.lra-simulate.link-communities.parquet`, each run's reads on its
/// link communities under an effect planted in groups.
pub fn lra_simulate_link_communities_path(out: &str) -> String {
    format!("{out}.lra-simulate.link-communities.parquet")
}

/// `{out}.lra-simulate.by-cell-type.parquet`, each run's reads on every
/// receiver cell type under an effect planted in groups.
pub fn lra_simulate_by_cell_type_path(out: &str) -> String {
    format!("{out}.lra-simulate.by-cell-type.parquet")
}

/// `{out}`'s table of every run's reads on groups of `kind`.
pub fn lra_simulate_groups_path(
    out: &str,
    kind: crate::lr_activity::ligand_effect::simulate::GroupKind,
) -> String {
    use crate::lr_activity::ligand_effect::simulate::GroupKind;
    match kind {
        GroupKind::CellType => lra_simulate_by_cell_type_path(out),
        GroupKind::LinkCommunity => lra_simulate_link_communities_path(out),
    }
}

/// The tables of group reads beside the simulate table `table`
/// (`{out}.lra-simulate.parquet`), each with its kind: receiver cell types,
/// then link communities; none for a path that is not one.
#[cfg(feature = "view")]
pub fn group_tables_beside(
    table: &str,
) -> Vec<(
    crate::lr_activity::ligand_effect::simulate::GroupKind,
    String,
)> {
    use crate::lr_activity::ligand_effect::simulate::GroupKind;
    table
        .strip_suffix(".lra-simulate.parquet")
        .map_or_else(Vec::new, |out| {
            GroupKind::ALL
                .map(|kind| (kind, lra_simulate_groups_path(out, kind)))
                .to_vec()
        })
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
