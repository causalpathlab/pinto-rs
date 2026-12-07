//! `pinto lra --link-community K`: the contact effect through the contacts
//! of one stage-1 link community.
//!
//! The run's link communities cluster its spatial cell pairs (links); each
//! link has one. For community K:
//!
//! - a receiver's exposure counts only the neighbours it reaches through
//!   community-K links ([`CommunityScope::exposure_contacts`]);
//! - the receivers of community K, those with at least one community-K link,
//!   are the only rows fitted and reported. Every other receiver stays in the
//!   tissue (its counts enter its neighbours' spillover, niche and
//!   confounder means) but is left out of the cross-fitting folds and of
//!   every scope: it is out of scope, never an unexposed control through
//!   links it does not have.
//!
//! Confounders, spillover, bleed, niche and competence keep the full contact
//! graph, so the adjustment is the marginal run's.
//!
//! A link community is not a fixed property of the tissue: stage 1 clusters
//! links by the expression at both of their ends, which can include the
//! ligand, the receptor and their targets. Membership can then be a
//! descendant of exposure and of response, and a community's stratum
//! selects its receivers and its exposure links by it, which is
//! conditioning on that descendant. Its lines describe the contact effect
//! among those links, not an unconfounded effect of the ligand on the
//! tissue's receivers, and a pair whose genes helped define the community
//! can show an effect within it under the null. The shared confounders
//! leave the communities out for that reason ([`super::confounders`]).
//! `pinto lra simulate --causal-link-communities` reads its runs through the
//! same communities, which checks the fits on those receivers and links;
//! its communities are the run's, held fixed rather than rebuilt from the
//! simulated expression, so it does not reproduce that selection.

use super::cell_type_strata::CellTypeStratum;
use super::contacts::Contacts;
use super::crossfit::MIN_TILES_PER_FOLD;

/// `--min-receivers`' default: the fewest receivers of a community to fit it.
pub const MIN_RECEIVERS: usize = 200;

/// `--min-receivers` of another run on a community already fitted (the
/// viewer's `--only` runs on a `--link-community` table): any number, as
/// its receivers were enough for the table.
#[cfg(feature = "view")]
pub const FITTED_MIN_RECEIVERS: usize = 1;

/// What a `--link-community` run reads from the contacts: the community, its
/// links as data columns, and the fewest receivers it needs.
pub struct LinkCommunityInputs {
    pub link_community: i64,
    /// The community's links, as pairs of data columns.
    pub pairs: Vec<(usize, usize)>,
    pub min_receivers: usize,
}

/// Why a link community or cell-type stratum is not fitted: fewer receivers
/// than `--min-receivers`, or a cross-fitting fold holding none of them. A
/// stratified run leaves such a stratum out; `--link-community` refuses it.
#[derive(Debug)]
pub struct CommunityNotFitted(pub String);

impl std::fmt::Display for CommunityNotFitted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CommunityNotFitted {}

/// `Some` of what `result` holds; `None` where it failed as a link community
/// that cannot be fitted ([`CommunityNotFitted`]), which a caller leaves out;
/// every other error passed on.
pub fn fitted_or_left_out<T>(result: anyhow::Result<T>) -> anyhow::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(e) if e.is::<CommunityNotFitted>() => Ok(None),
        Err(e) => Err(e),
    }
}

/// What a stratum of the tissue is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StratumKind {
    /// Link community `K`: its receivers the cells with a community-`K`
    /// link, their dose through those links.
    LinkCommunity(i64),
    /// A cell-type stratum ([`super::cell_type_strata`]): the receiving
    /// type's cells (touching the sending type, when there is one), their
    /// dose through their contacts (to the sending type).
    CellTypes(CellTypeStratum),
}

/// One stratum on the tissue's rows: a link community or a cell-type
/// stratum, fitted as `--link-community` fits a community.
pub struct CommunityScope {
    /// What the stratum is.
    pub kind: StratumKind,
    /// How messages name it: `link community K`, or a cell-type stratum's
    /// `cell types A -> B`.
    pub name: String,
    /// The stratum's links between rows: the graph the exposure dose is
    /// summed over.
    pub exposure_contacts: Contacts,
    /// Whether each row is a receiver of the stratum.
    pub in_community: Vec<bool>,
    /// The receivers of the stratum, ascending rows.
    pub receiver_rows: Vec<u32>,
    /// Whether some receiver's dose is summed over fewer contacts than it
    /// has, so the count of its exposure contacts is not the design's
    /// contact count ([`super::confounders::contact_count_basis`]): true for
    /// a link community or a sender → receiver type stratum where a receiver
    /// has a contact outside it, false for a receiving type over every
    /// sender, whose receivers keep every contact. Only then does the
    /// exposure carry the stratum's own count
    /// ([`super::dose::Exposure::stratum_contact_count`]).
    pub exposure_contact_count_differs: bool,
}

/// The links of community `link_community`, of `pairs` (each pair's community
/// in `community_of_pair`).
pub fn pairs_of_link_community(
    pairs: &[(usize, usize)],
    community_of_pair: &[i64],
    link_community: i64,
) -> Vec<(usize, usize)> {
    pairs
        .iter()
        .zip(community_of_pair)
        .filter(|&(_, &c)| c == link_community)
        .map(|(&pair, _)| pair)
        .collect()
}

/// The community on the rows of the tissue whose contacts are
/// `tissue_contacts` (`row_of` each data column's row, `usize::MAX` for
/// none); an error below `min_receivers` receivers (cells with a link in
/// it).
pub fn community_scope(
    inputs: &LinkCommunityInputs,
    row_of: &[usize],
    tissue_contacts: &Contacts,
) -> anyhow::Result<CommunityScope> {
    let number_of_rows = tissue_contacts.adj.len();
    let exposure_contacts =
        super::receivers::contacts_between_rows(&inputs.pairs, row_of, number_of_rows);
    let in_community: Vec<bool> = (0..number_of_rows)
        .map(|row| exposure_contacts.degree(row) > 0)
        .collect();
    let k = inputs.link_community;
    CommunityScope::new(
        (StratumKind::LinkCommunity(k), format!("link community {k}")),
        exposure_contacts,
        in_community,
        tissue_contacts,
        inputs.min_receivers,
    )
}

impl CommunityScope {
    /// The stratum `kind`, named `name` in messages, whose receivers are the
    /// rows `in_community`, their dose summed over `exposure_contacts`, on
    /// the tissue whose contacts are `tissue_contacts`.
    /// [`CommunityNotFitted`] below `min_receivers` receivers.
    pub fn new(
        (kind, name): (StratumKind, String),
        exposure_contacts: Contacts,
        in_community: Vec<bool>,
        tissue_contacts: &Contacts,
        min_receivers: usize,
    ) -> anyhow::Result<Self> {
        let receiver_rows: Vec<u32> = (0..in_community.len() as u32)
            .filter(|&row| in_community[row as usize])
            .collect();
        if receiver_rows.len() < min_receivers {
            return Err(CommunityNotFitted(format!(
                "{name} has {} receivers, fewer than --min-receivers {min_receivers}",
                receiver_rows.len()
            ))
            .into());
        }
        let exposure_contact_count_differs = receiver_rows.iter().any(|&row| {
            exposure_contacts.degree(row as usize) != tissue_contacts.degree(row as usize)
        });
        Ok(Self {
            kind,
            name,
            exposure_contacts,
            in_community,
            receiver_rows,
            exposure_contact_count_differs,
        })
    }

    /// A cell-type stratum's (sender, receiver) type codes, the sender
    /// `None` for any: the type pairs its CellPhoneDB test tests
    /// ([`super::field_methods`]); `None` for a link community, which tests
    /// them all.
    pub fn sender_receiver_type_pair(&self) -> Option<(Option<u32>, u32)> {
        match self.kind {
            StratumKind::CellTypes(s) => Some((s.sender, s.receiver)),
            StratumKind::LinkCommunity(_) => None,
        }
    }

    /// A link community's id among the run's link communities; `None` for a
    /// cell-type stratum.
    pub fn link_community(&self) -> Option<i64> {
        match self.kind {
            StratumKind::LinkCommunity(k) => Some(k),
            StratumKind::CellTypes(_) => None,
        }
    }
}

/// One line of `pinto lra link-communities`.
pub struct LinkCommunitySize {
    pub link_community: i64,
    /// Its links (spatial pairs).
    pub links: usize,
    /// Its receivers: the distinct cells of its links, an upper bound on what
    /// `--link-community` fits (it drops cells missing from the data or
    /// without coordinates).
    pub receivers: usize,
}

/// Every link community of `pairs` (cells named any way), with its links and
/// receivers, by community.
pub fn link_community_sizes<Cell: Ord + Clone>(
    pairs: &[(Cell, Cell)],
    community_of_pair: &[i64],
) -> Vec<LinkCommunitySize> {
    let mut cells_of: std::collections::BTreeMap<i64, (usize, Vec<Cell>)> = Default::default();
    for ((i, j), &c) in pairs.iter().zip(community_of_pair) {
        let (links, cells) = cells_of.entry(c).or_default();
        *links += 1;
        cells.extend([i.clone(), j.clone()]);
    }
    cells_of
        .into_iter()
        .map(|(link_community, (links, mut cells))| {
            cells.sort_unstable();
            cells.dedup();
            LinkCommunitySize {
                link_community,
                links,
                receivers: cells.len(),
            }
        })
        .collect()
}

/// Where a run's tables sit: `{out}.lra` for the marginal run,
/// `{out}.lra.link-community-K` for a community's. Every path below is this
/// base plus the same suffix, so the marginal names are lra's as ever.
fn table_base(out: &str, link_community: Option<i64>) -> String {
    match link_community {
        Some(k) => format!("{out}.lra.link-community-{k}"),
        None => format!("{out}.lra"),
    }
}

/// The effect and curve tables of a run with `--only only` (empty for all
/// pairs) and `--link-community` (`None` for the marginal run):
/// `{out}.lra[.link-community-K][.only-TAG].parquet` and its curves.
pub fn table_and_thresholds_paths(
    out: &str,
    only: &[Box<str>],
    link_community: Option<i64>,
) -> (String, String) {
    let base = table_base(out, link_community);
    let table = if only.is_empty() {
        format!("{base}.parquet")
    } else {
        format!("{base}.only-{}.parquet", super::only::tag(only))
    };
    let thresholds = super::output::thresholds_beside(&table);
    (table, thresholds)
}

/// What a table's `q_scope` column says: corrected over every pair, within
/// the `--only` subset (`n_pairs` of `n_all`), within the link community, or
/// within both.
pub fn q_scope(
    only: &[Box<str>],
    n_pairs: usize,
    n_all: usize,
    link_community: Option<i64>,
) -> String {
    match (link_community, only.is_empty()) {
        (None, true) => super::output::Q_SCOPE_ALL.into(),
        (None, false) => super::only::q_scope(n_pairs, n_all),
        (Some(k), true) => format!("co-expression lfdr fitted within link community {k}"),
        (Some(k), false) => format!(
            "co-expression lfdr fitted within link community {k} and the --only subset ({n_pairs} of {n_all} pairs)"
        ),
    }
}

/// A shard's file: `{out}.lra[.link-community-K].shard-I-of-N.cbor`, so the
/// shards of different communities, or of the marginal run, never collide.
pub fn shard_path(out: &str, shard: super::shard::Shard, link_community: Option<i64>) -> String {
    shard_path_named(out, shard.index, shard.count, link_community)
}

/// [`shard_path`] with the shard and count as given: numbers, or the
/// `{shard}` and `{shards}` placeholders of a cluster spec.
pub fn shard_path_named(
    out: &str,
    index: impl std::fmt::Display,
    count: impl std::fmt::Display,
    link_community: Option<i64>,
) -> String {
    format!(
        "{}.shard-{index}-of-{count}.cbor",
        table_base(out, link_community)
    )
}

/// `pinto lra merge`'s record of the shards it put together, beside the
/// tables it wrote: `{out}.lra[.link-community-K].merge.json`.
pub fn merge_record_path(out: &str, link_community: Option<i64>) -> String {
    format!("{}.{MERGE_RECORD}", table_base(out, link_community))
}

/// What a merge record's name ends in, after its table's base.
const MERGE_RECORD: &str = "merge.json";

/// The options `pinto lra merge` recorded beside the table it wrote at
/// `table` (`{base}.parquet`, its record `{base}.merge.json`); `None` when
/// there is no record, or one from before merges kept their options.
#[cfg(feature = "view")]
pub fn merged_options(table: &std::path::Path) -> Option<crate::util::metadata::LraOptions> {
    let mut record = crate::util::lupin_rounds::read_json(&table.with_extension(MERGE_RECORD))?;
    serde_json::from_value(record.get_mut("options")?.take()).ok()
}

/// The link community a lra file's name says it is of: `Some(K)` for
/// `….lra.link-community-K.<rest>`, `None` for any other name (the marginal
/// run's, or not a lra file).
pub fn link_community_in_name(name: &str) -> Option<i64> {
    let (_, rest) = name.rsplit_once(".lra.link-community-")?;
    let digits = rest.split('.').next()?;
    digits.parse().ok()
}

/// The cross-fitting folds with every row outside `community` left out, so
/// only its receivers train and are predicted; [`CommunityNotFitted`] when a
/// fold keeps none of them. The tiles are the tissue's, the same for every
/// stratum and for `--link-community`, so they are not narrowed again: a
/// stratum can hold fewer than [`MIN_TILES_PER_FOLD`] tiles in a fold
/// ([`warn_of_few_tiles`]), its SEs' degrees of freedom counting the tiles
/// it has.
pub fn restrict_folds_to_community(
    folds: &super::crossfit::CrossFit,
    community: &CommunityScope,
) -> anyhow::Result<super::crossfit::CrossFit> {
    let outside: Vec<usize> = (0..community.in_community.len())
        .filter(|&row| !community.in_community[row])
        .collect();
    let restricted = folds.leaving_out(&outside);
    if restricted.test.iter().any(Vec::is_empty) {
        return Err(CommunityNotFitted(format!(
            "{}: a cross-fitting fold holds none of its {} receivers",
            community.name,
            community.receiver_rows.len()
        ))
        .into());
    }
    Ok(restricted)
}

/// A warning, logged, when the stratum `community` fitted on `folds` (its
/// restricted folds) holds fewer than [`MIN_TILES_PER_FOLD`] tiles in some
/// fold, the count the whole tissue's tiles are narrowed to give: its
/// cross-fitting and its tile-clustered SEs and jackknife rest on fewer
/// tiles than the tissue's. Each of its lines' `_df` follows the tiles that
/// carry it, so its t reference widens with few.
pub fn warn_of_few_tiles(folds: &super::crossfit::CrossFit, community: &CommunityScope) {
    let fewest = folds.fewest_tiles_per_fold();
    if fewest < MIN_TILES_PER_FOLD {
        log::warn!(
            "{}: its {} receivers leave a cross-fitting fold {fewest} of the tissue's tiles, \
             short of the {MIN_TILES_PER_FOLD} the tissue's tiles are narrowed to give the \
             whole tissue; its SEs rest on few tiles (each line's _df follows them)",
            community.name,
            community.receiver_rows.len()
        );
    }
}

/// `--link-community K`'s community and its links among the run's contacts;
/// `None` for the marginal run.
pub fn community_pairs_of_run(
    inp: &super::RunInputs<'_>,
) -> anyhow::Result<Option<LinkCommunityInputs>> {
    let Some(link_community) = inp.settings.link_community else {
        return Ok(None);
    };
    let community_of_pair = inp.link_community_of_pair.ok_or_else(|| {
        anyhow::anyhow!("--link-community {link_community}: the contacts carry no link communities")
    })?;
    community_inputs(
        inp.pairs,
        community_of_pair,
        link_community,
        inp.settings.min_receivers,
    )
    .map(Some)
}

/// Community `link_community`'s links among `pairs` (each pair's community
/// in `community_of_pair`), to fit with at least `min_receivers`; an error
/// when none of the pairs is in it.
pub fn community_inputs(
    pairs: &[(usize, usize)],
    community_of_pair: &[i64],
    link_community: i64,
    min_receivers: usize,
) -> anyhow::Result<LinkCommunityInputs> {
    let pairs = pairs_of_link_community(pairs, community_of_pair, link_community);
    anyhow::ensure!(
        !pairs.is_empty(),
        "--link-community {link_community}: no contact of the run is in that community \
         (`pinto lra link-communities` lists them)"
    );
    Ok(LinkCommunityInputs {
        link_community,
        pairs,
        min_receivers,
    })
}

/// `pinto lra link-communities`: the `--from` run's link communities over its
/// spatial contacts, one per line (community, links, receivers, whether
/// `--min-receivers` lets `--link-community` fit it), in community order, so
/// line I of the body is job I of an array.
pub fn list_link_communities(
    args: &crate::lr_activity::args::LraLinkCommunitiesArgs,
) -> anyhow::Result<()> {
    println!("link_community\tlinks\treceivers\tfitted");
    for size in recorded_link_community_sizes(&args.from)? {
        println!(
            "{}\t{}\t{}\t{}",
            size.link_community,
            size.links,
            size.receivers,
            if size.receivers >= args.min_receivers {
                "yes"
            } else {
                "no"
            }
        );
    }
    Ok(())
}

/// The link communities of the run `from` (its `.pinto.json` or prefix)
/// with their links and receivers, from the link-community table its
/// manifest records: what `pinto lra link-communities` lists.
pub fn recorded_link_community_sizes(from: &str) -> anyhow::Result<Vec<LinkCommunitySize>> {
    let run = crate::util::metadata::Run::open(from)?;
    let path = run.required_recorded_output(run.meta.link_community(), "link_community.parquet")?;
    let (pairs, communities, _) = crate::util::parquet_io::read_link_community(&path)?;
    Ok(community_sizes(&pairs, &communities))
}

/// Whether the run `from` (its `.pinto.json` or prefix) records a
/// link-community table that is there and holds the columns a stratified
/// `pinto lra` reads ([`crate::lr_activity::input::link_community_of_contacts`]),
/// which estimates the whole tissue alone without them.
#[cfg(feature = "view")]
pub fn has_link_community_table(from: &str) -> bool {
    use legume_numeric::matrix::parquet::peek_parquet_field_names;
    let Ok(run) = crate::util::metadata::Run::open(from) else {
        return false;
    };
    let Ok(path) =
        run.required_recorded_output(run.meta.link_community(), "link_community.parquet")
    else {
        return false;
    };
    peek_parquet_field_names(&path.to_string_lossy()).is_ok_and(|names| {
        ["left_cell", "right_cell", "community"]
            .iter()
            .all(|c| names.iter().any(|n| &**n == *c))
    })
}

/// [`link_community_sizes`] of the communities among `pairs` (each pair's in
/// `community_of_pair`): a negative id is no community.
pub fn community_sizes<Cell: Ord + Clone>(
    pairs: &[(Cell, Cell)],
    community_of_pair: &[i64],
) -> Vec<LinkCommunitySize> {
    let (pairs, communities): (Vec<_>, Vec<i64>) = pairs
        .iter()
        .zip(community_of_pair)
        .filter(|&(_, &community)| community >= 0)
        .map(|(pair, &community)| (pair.clone(), community))
        .unzip();
    link_community_sizes(&pairs, &communities)
}

/// The table `pinto lra merge` on `inputs` writes under `out`: the collected
/// table for effect tables; for shards, the table of the run they are of, its
/// link community read from the shard files' names
/// (`….lra.link-community-K.shard-I-of-N.cbor`), so known before they exist.
#[cfg(feature = "view")]
pub fn merge_output_of_inputs(inputs: &[String], out: &str) -> String {
    if super::output::collect::are_tables(inputs) {
        return super::output::collect::by_link_community_path(out);
    }
    let link_community = inputs
        .first()
        .and_then(|shard| link_community_in_name(shard));
    table_and_thresholds_paths(out, &[], link_community).0
}

/// The tag of a `--only` table's file name (`….only-TAG.parquet`, or the
/// thresholds table's `….only-TAG.thresholds.parquet`, or an older run's
/// `….only-TAG.curve.parquet`); `None` for any other name.
#[cfg(feature = "view")]
pub fn only_tag_in_name(name: &str) -> Option<&str> {
    let (_, rest) = name.rsplit_once(".only-")?;
    let rest = rest.strip_suffix(".parquet").unwrap_or(rest);
    Some(
        rest.strip_suffix(".thresholds")
            .or_else(|| rest.strip_suffix(".curve"))
            .unwrap_or(rest),
    )
}
