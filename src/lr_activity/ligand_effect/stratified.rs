//! `pinto lra`'s default on a run with link communities (`--marginal-only`
//! not given): the whole tissue and then every stage-1 link community, in one
//! run, collected into one table.
//!
//! Each part is the run of its own: the whole tissue is `pinto lra` without
//! `--link-community`, community K is `pinto lra --link-community K` (its
//! exposure through K's links, its receivers alone fitted;
//! [`super::link_community_scope`]), each writing and recording its tables
//! as that run does. The contacts are read once for them all. A community
//! that `--link-community` would refuse (fewer receivers than
//! `--min-receivers`, or a fold holding none of them) is left out and said
//! so; any other failure stops the run. Then the whole tissue's table and every
//! community's are collected into `{out}.lra.by-link-community.parquet`,
//! with a `link_community` column (`all` for the whole tissue's rows), as
//! `pinto lra merge` collects them.

use super::cell_type_strata::{run_cell_type_strata, ByCellType};
use super::link_community_scope::{
    community_inputs, community_scope, community_sizes, table_and_thresholds_paths,
    CommunityNotFitted, CommunityScope,
};
use super::output::collect::collect_link_community_tables;
use super::pipeline::{prepare, run_prepared, Prepared};
use super::receivers::receiver_rows;
use super::{RunInputs, Settings};
use log::info;

/// Removes the collected tables a full run under `out` writes when it
/// stratifies, `{out}.lra.by-link-community.parquet` and
/// `{out}.lra.by-cell-type.parquet`, before the run: it writes them again
/// or, estimating the whole tissue alone, none, so an earlier run's never
/// stands beside its own.
pub fn remove_earlier_collected_tables(out: &str) -> std::io::Result<()> {
    for path in collected_table_paths(out) {
        crate::util::staging::remove_file_if_present(path)?;
    }
    Ok(())
}

/// The collected tables of a stratified run under `out`: by link community
/// and by cell type.
pub fn collected_table_paths(out: &str) -> [String; 2] {
    [
        super::output::collect::by_link_community_path(out),
        super::cell_type_strata::by_cell_type_path(out),
    ]
}

/// What a stratified run fitted, and what it left out.
#[derive(Debug)]
pub struct Stratified {
    /// The collected table, `{out}.lra.by-link-community.parquet`.
    pub table: String,
    /// The communities fitted, ascending.
    pub fitted: Vec<i64>,
    /// The communities left out, each with why.
    pub skipped: Vec<(i64, String)>,
}

/// The whole tissue, then every link community of `inp`'s contacts, each
/// as its own run would fit it, collected into one table. The receivers are
/// prepared once: each community's tissue is the whole tissue's under it
/// ([`super::tissue::Tissue::enter_community`]).
#[cfg(test)]
pub fn run_stratified(inp: &RunInputs<'_>) -> anyhow::Result<Stratified> {
    run_strata(inp, true, false).map(|(s, _)| s.expect("stratified by link community"))
}

/// The whole tissue, then every link community (`link_communities`, as
/// [`run_stratified`]) and every cell-type stratum (`cell_types`,
/// [`super::cell_type_strata`]), the receivers prepared once for them all.
pub fn run_strata(
    inp: &RunInputs<'_>,
    link_communities: bool,
    cell_types: bool,
) -> anyhow::Result<(Option<Stratified>, Option<ByCellType>)> {
    let a = &inp.settings;
    anyhow::ensure!(
        a.link_community.is_none() && a.shard.is_none() && a.only.is_empty(),
        "a stratified run fits every pair on the whole tissue and every stratum: give it \
         without --link-community, --shard or --only"
    );
    let community_of_pair = match link_communities {
        true => Some(inp.link_community_of_pair.ok_or_else(|| {
            anyhow::anyhow!(
                "a stratified run: the contacts carry no link communities \
                 (it needs a --from run with a link_community table)"
            )
        })?),
        false => None,
    };
    info!("Stratified: the whole tissue first");
    let mut prep = prepare(inp)?;
    run_prepared(inp, &prep)?;
    let whole = table_and_thresholds_paths(a.out, a.only, None).0;
    let by_link = match community_of_pair {
        Some(of_pair) => Some(link_community_strata(inp, &mut prep, of_pair, &whole)?),
        None => None,
    };
    let by_type = match cell_types {
        true => run_cell_type_strata(inp, &mut prep, &whole)?,
        false => None,
    };
    Ok((by_link, by_type))
}

/// Every link community of `inp`'s contacts (each pair's in
/// `community_of_pair`) fitted in turn on `prep`, collected with the whole
/// tissue's table `whole`.
fn link_community_strata(
    inp: &RunInputs<'_>,
    prep: &mut Prepared,
    community_of_pair: &[i64],
    whole: &str,
) -> anyhow::Result<Stratified> {
    let a = &inp.settings;
    let mut tables = vec![whole.to_string()];
    let (mut fitted, mut skipped) = (Vec::new(), Vec::new());
    let (_, row_of) = receiver_rows(inp.coords, inp.pairs);
    let sizes = community_sizes(inp.pairs, community_of_pair);
    for (n, size) in sizes.iter().enumerate() {
        let k = size.link_community;
        let inputs = community_inputs(inp.pairs, community_of_pair, k, a.min_receivers)?;
        let scope = community_scope(&inputs, &row_of, &prep.tissue.contacts);
        let settings = Settings {
            link_community: Some(k),
            ..a.clone()
        };
        let place = format!("{} of {}, {} links", n + 1, sizes.len(), size.links);
        match fit_stratum(
            inp,
            prep,
            scope,
            settings,
            (&format!("Link community {k}"), &place),
        )? {
            Some(why) => skipped.push((k, why)),
            None => {
                tables.push(table_and_thresholds_paths(a.out, a.only, Some(k)).0);
                fitted.push(k);
            }
        }
    }
    let ran = Stratified {
        table: collect_link_community_tables(&tables, a.out)?,
        fitted,
        skipped,
    };
    crate::util::staging::say(ran.summary());
    Ok(ran)
}

/// One stratum of `prep`'s tissue fitted as its own run of `inp` with
/// `settings`: its `scope` entered, every pair fitted, the whole tissue
/// left again, logged as `label` (`place` its count and size). `Some` of why
/// it was left out when it cannot be fitted ([`CommunityNotFitted`]). Every
/// method, the field methods too, is read on the stratum.
pub(super) fn fit_stratum(
    inp: &RunInputs<'_>,
    prep: &mut Prepared,
    scope: anyhow::Result<CommunityScope>,
    settings: Settings<'_>,
    (label, place): (&str, &str),
) -> anyhow::Result<Option<String>> {
    let entered = scope.and_then(|scope| prep.tissue.enter_community(scope));
    let whole = match entered {
        Ok(whole) => whole,
        Err(e) => {
            return match e.downcast_ref::<CommunityNotFitted>() {
                Some(why) => {
                    info!("{label}: left out, {why}");
                    Ok(Some(why.to_string()))
                }
                None => Err(e.context(label.to_string())),
            }
        }
    };
    info!(
        "{label} ({place}): {} receivers, at least {} tiles in each cross-fitting fold",
        prep.tissue
            .community
            .as_ref()
            .map_or(0, |c| c.receiver_rows.len()),
        prep.tissue.cf.fewest_tiles_per_fold()
    );
    if let Some(scope) = &prep.tissue.community {
        super::link_community_scope::warn_of_few_tiles(&prep.tissue.cf, scope);
    }
    let stratum = RunInputs { settings, ..*inp };
    let ran = run_prepared(&stratum, prep);
    prep.tissue.leave_community(whole);
    ran.map_err(|e| e.context(label.to_string()))?;
    Ok(None)
}

impl Stratified {
    /// The closing lines: the table, the communities in it and those left
    /// out, each with why.
    pub fn summary(&self) -> String {
        let parts = if self.fitted.is_empty() {
            "the whole tissue alone (no link community had enough receivers)".to_string()
        } else {
            let fitted: Vec<String> = self.fitted.iter().map(i64::to_string).collect();
            format!(
                "the whole tissue and {} link communities ({})",
                self.fitted.len(),
                fitted.join(", ")
            )
        };
        let mut lines = vec![format!(
            "lra by link community: {parts}\n  table: {}",
            crate::util::staging::final_str(&self.table)
        )];
        lines.extend(
            self.skipped
                .iter()
                .map(|(k, why)| format!("  link community {k} left out: {why}")),
        );
        lines.join("\n")
    }
}
