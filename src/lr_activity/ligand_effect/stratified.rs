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

use super::link_community_scope::{
    community_inputs, community_scope, community_sizes, table_and_thresholds_paths,
    CommunityNotFitted,
};
use super::output::collect::collect_link_community_tables;
use super::pipeline::{prepare, run_prepared};
use super::receivers::receiver_rows;
use super::{RunInputs, Settings};
use log::info;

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
pub fn run_stratified(inp: &RunInputs<'_>) -> anyhow::Result<Stratified> {
    let a = &inp.settings;
    anyhow::ensure!(
        a.link_community.is_none() && a.shard.is_none() && a.only.is_empty(),
        "a stratified run fits every pair on the whole tissue and every link \
         community: give it without --link-community, --shard or --only"
    );
    let community_of_pair = inp.link_community_of_pair.ok_or_else(|| {
        anyhow::anyhow!(
            "a stratified run: the contacts carry no link communities \
             (it needs a --from run with a link_community table)"
        )
    })?;
    info!("Stratified by link community: the whole tissue first");
    let mut prep = prepare(inp)?;
    run_prepared(inp, &prep)?;
    let mut tables = vec![table_and_thresholds_paths(a.out, a.only, None).0];
    let (mut fitted, mut skipped) = (Vec::new(), Vec::new());
    let (_, row_of) = receiver_rows(inp.coords, inp.pairs);
    let n_rows = prep.tissue.n();
    let sizes = community_sizes(inp.pairs, community_of_pair);
    for (n, size) in sizes.iter().enumerate() {
        let k = size.link_community;
        let inputs = community_inputs(inp.pairs, community_of_pair, k, a.min_receivers)?;
        let entered = community_scope(&inputs, &row_of, n_rows)
            .and_then(|scope| prep.tissue.enter_community(scope));
        let whole = match entered {
            Ok(whole) => whole,
            Err(e) => match e.downcast_ref::<CommunityNotFitted>() {
                Some(why) => {
                    info!("Link community {k}: left out, {why}");
                    skipped.push((k, why.to_string()));
                    continue;
                }
                None => return Err(e.context(format!("link community {k}"))),
            },
        };
        info!(
            "Link community {k} ({} of {}): {} links, {} receivers",
            n + 1,
            sizes.len(),
            size.links,
            prep.tissue
                .community
                .as_ref()
                .map_or(0, |c| c.receiver_rows.len())
        );
        let community = RunInputs {
            settings: Settings {
                link_community: Some(k),
                // the co-expression baselines describe the whole tissue
                marginal: None,
                ..a.clone()
            },
            ..*inp
        };
        let ran = run_prepared(&community, &prep);
        prep.tissue.leave_community(whole);
        ran.map_err(|e| e.context(format!("link community {k}")))?;
        tables.push(table_and_thresholds_paths(a.out, a.only, Some(k)).0);
        fitted.push(k);
    }
    let ran = Stratified {
        table: collect_link_community_tables(&tables, a.out)?,
        fitted,
        skipped,
    };
    crate::util::staging::say(ran.summary());
    Ok(ran)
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
