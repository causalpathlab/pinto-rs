//! `pinto lra --stratify-by-link-community`: the whole tissue and then every
//! stage-1 link community, in one run, collected into one table.
//!
//! Each part is the run of its own: the whole tissue is `pinto lra` without
//! `--link-community`, community K is `pinto lra --link-community K` (its
//! exposure through K's links, its receivers alone fitted;
//! [`super::link_community_scope`]), each writing and recording its tables
//! as that run does. The contacts are read once for them all. A community
//! with fewer receivers than `--min-receivers`, or that cannot be fitted, is
//! left out and said so, never stopping the others. Then the whole tissue's
//! table and every community's are collected into
//! `{out}.lra.by-link-community.parquet`, with a `link_community` column
//! (`all` for the whole tissue's rows), as `pinto lra merge` collects them.

use super::link_community_scope::{link_community_sizes, table_and_thresholds_paths};
use super::output::collect::collect_link_community_tables;
use super::pipeline::run;
use super::{RunInputs, Settings};
use log::{info, warn};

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
/// as its own run would fit it, collected into one table.
pub fn run_stratified(inp: &RunInputs<'_>) -> anyhow::Result<Stratified> {
    let a = &inp.settings;
    anyhow::ensure!(
        a.link_community.is_none(),
        "--stratify-by-link-community fits every link community; give it without \
         --link-community"
    );
    anyhow::ensure!(
        a.shard.is_none(),
        "--stratify-by-link-community runs whole: shard a community with \
         --link-community K --shard I/N instead"
    );
    let community_of_pair = inp.link_community_of_pair.ok_or_else(|| {
        anyhow::anyhow!(
            "--stratify-by-link-community: the contacts carry no link communities \
             (it needs a --from run with a link_community table)"
        )
    })?;
    info!("Stratified by link community: the whole tissue first");
    run(inp)?;
    let mut tables = vec![table_and_thresholds_paths(a.out, a.only, None).0];
    let (mut fitted, mut skipped) = (Vec::new(), Vec::new());
    // a negative id is no community
    let (pairs, communities): (Vec<_>, Vec<i64>) = inp
        .pairs
        .iter()
        .zip(community_of_pair)
        .filter(|&(_, &c)| c >= 0)
        .map(|(&p, &c)| (p, c))
        .unzip();
    let sizes = link_community_sizes(&pairs, &communities);
    for (n, size) in sizes.iter().enumerate() {
        let k = size.link_community;
        if size.receivers < a.min_receivers {
            let why = format!(
                "{} receivers, fewer than --min-receivers {}",
                size.receivers, a.min_receivers
            );
            info!("Link community {k}: left out, {why}");
            skipped.push((k, why));
            continue;
        }
        info!(
            "Link community {k} ({} of {}): {} links, up to {} receivers",
            n + 1,
            sizes.len(),
            size.links,
            size.receivers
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
        match run(&community) {
            Ok(()) => {
                tables.push(table_and_thresholds_paths(a.out, a.only, Some(k)).0);
                fitted.push(k);
            }
            Err(e) => {
                let why = format!("{e:#}");
                warn!("Link community {k}: left out, {why}");
                skipped.push((k, why));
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

impl Stratified {
    /// The closing lines: the table, the communities in it and those left
    /// out, each with why.
    pub fn summary(&self) -> String {
        let fitted: Vec<String> = self.fitted.iter().map(i64::to_string).collect();
        let mut lines = vec![format!(
            "lra by link community: the whole tissue and {} communities ({})\n  table: {}",
            self.fitted.len(),
            fitted.join(", "),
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
