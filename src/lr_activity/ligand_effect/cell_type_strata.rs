//! `pinto lra` stratified by cell type, when the input names them: every
//! pair estimated within each cell-type stratum, each stratum fitted on its own as `--link-community` fits a
//! link community, and every stratum's table collected into
//! `{out}.lra.by-cell-type.parquet`.
//!
//! A stratum is a receiving cell type, alone or with a sending one:
//!
//! - receiver type `B` (sender `*`): `B`'s cells are the receivers, their
//!   dose summed over every contact they have, so their contact count is
//!   the design's and the exposure adds none of its own;
//! - sender `A` → receiver `B`: `B`'s cells with a contact to an `A` cell
//!   are the receivers, their dose summed over those contacts alone, whose
//!   count the exposure carries beside the design's
//!   ([`super::link_community_scope::CommunityScope::exposure_contact_count_differs`]).
//!
//! Each stratum is entered as a link community is
//! ([`super::tissue::Tissue::enter_community`]): its receivers alone in the
//! folds, the design and the scopes, its exposure through its own links.
//! Its receivers are all of one type, so it has no `type:` lines (each
//! would repeat its `all` line) and no per-type effect modifiers. The
//! whole tissue's `type:B` line and the `* -> B` stratum's `all` line hold
//! the same receivers and exposure but are different fits: the first is
//! read from the shared fit over every receiver, with per-type effect
//! modifiers; the second is `B`'s own fit over its receivers alone. Both
//! lines' `stratum_kind` is `receiver_type` ([`super::rows::stratum_kind`]);
//! the collected table's `sender_type` and `receiver_type` tell them apart.
//! Every estimator of the table (the outcome regression, the doubly robust,
//! overlap-weighted and unadjusted effects, the marginal correlation, the
//! co-expression log odds and the partial adjustments, each with its SE)
//! is thereby the stratum's own. A stratum with fewer than
//! `--min-receivers` receivers, or a fold without one, is left out and
//! said so. The collected table holds the whole tissue's rows first
//! (`sender_type` and `receiver_type` both `*`), then each stratum's.
//!
//! Every field method ([`super::field_methods`]) is read on each stratum
//! too: on its receivers and its contacts, the CellPhoneDB test on its own
//! sender type → receiver type pair(s).

use super::contacts::Contacts;
use super::link_community_scope::{CommunityScope, StratumKind};
use super::output::collect::collect_tables;
use super::pipeline::Prepared;
use super::stratified::fit_stratum;
use super::tissue::Tissue;
use super::RunInputs;
pub use crate::util::metadata::CellTypeStratumNames;
use log::info;

/// The `sender_type` or `receiver_type` of rows over any type: the whole
/// tissue's, or a receiver-type stratum's sender.
pub const ANY_TYPE: &str = "*";

/// One cell-type stratum: its receiving type, and the sending type its
/// receivers' dose is summed from (`None`: any).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellTypeStratum {
    pub sender: Option<u32>,
    pub receiver: u32,
}

impl CellTypeStratumNames {
    /// What its tables are named by ([`CellTypeStratum::tag_of`]).
    pub fn tag(&self) -> String {
        CellTypeStratum::tag_of(&self.sender_type, &self.receiver_type)
    }
}

impl CellTypeStratum {
    /// Its `sender_type` and `receiver_type` by the types' `names`.
    pub fn names(&self, names: &[Box<str>]) -> CellTypeStratumNames {
        let name = |c: u32| {
            names
                .get(c as usize)
                .map_or_else(|| c.to_string(), |n| n.to_string())
        };
        CellTypeStratumNames {
            sender_type: self.sender.map_or_else(|| ANY_TYPE.to_string(), name),
            receiver_type: name(self.receiver),
        }
    }

    /// The tag of the stratum named `(sender, receiver)`, what its tables
    /// are named by: `any-to-B` or `A-to-B`, each name's characters outside
    /// `[A-Za-z0-9._-]` as `_`.
    pub fn tag_of(sender: &str, receiver: &str) -> String {
        let clean = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || "._-".contains(c) {
                        c
                    } else {
                        '_'
                    }
                })
                .collect()
        };
        let sender = if sender == ANY_TYPE {
            "any".to_string()
        } else {
            clean(sender)
        };
        format!("{sender}-to-{}", clean(receiver))
    }
}

/// `{out}.lra.cell-type-TAG.parquet` and its thresholds table.
pub fn table_and_thresholds_paths(out: &str, tag: &str) -> (String, String) {
    let table = format!("{out}.lra.cell-type-{tag}.parquet");
    let thresholds = super::output::thresholds_beside(&table);
    (table, thresholds)
}

/// `{out}.lra.by-cell-type.parquet`.
pub fn by_cell_type_path(out: &str) -> String {
    format!("{out}.lra.by-cell-type.parquet")
}

/// Cell types on some rows: each row's code, the codes' names, and the
/// contacts between rows.
#[derive(Clone, Copy)]
pub struct TypedRows<'a> {
    pub codes: &'a [u32],
    pub names: &'a [Box<str>],
    pub contacts: &'a Contacts,
}

impl<'a> TypedRows<'a> {
    /// The tissue's rows, when its cell types are named.
    pub fn of(tissue: &'a Tissue) -> Option<Self> {
        let codes = tissue.cell_type.as_deref()?;
        (!tissue.cell_type_names.is_empty()).then_some(Self {
            codes,
            names: &tissue.cell_type_names,
            contacts: &tissue.contacts,
        })
    }

    /// The strata: every named receiving type (`unassigned` never one),
    /// then every sending → receiving pair of them with a contact, each in
    /// type order.
    pub fn strata(&self) -> Vec<CellTypeStratum> {
        let named = |c: u32| {
            self.names
                .get(c as usize)
                .is_some_and(|n| &**n != crate::lr_activity::input::UNASSIGNED)
        };
        let mut present: Vec<u32> = self.codes.iter().copied().filter(|&c| named(c)).collect();
        present.sort_unstable();
        present.dedup();
        let mut touching = std::collections::BTreeSet::new();
        for (i, adj) in self.contacts.adj.iter().enumerate() {
            for &j in adj {
                touching.insert((self.codes[j as usize], self.codes[i]));
            }
        }
        let mut out: Vec<CellTypeStratum> = present
            .iter()
            .map(|&b| CellTypeStratum {
                sender: None,
                receiver: b,
            })
            .collect();
        // each receiving type's senders, in type order
        for &b in &present {
            for &a in &present {
                if touching.contains(&(a, b)) {
                    out.push(CellTypeStratum {
                        sender: Some(a),
                        receiver: b,
                    });
                }
            }
        }
        out
    }

    /// The stratum named `named`, when these rows have it.
    #[cfg(feature = "view")]
    pub fn stratum_named(&self, named: &CellTypeStratumNames) -> Option<CellTypeStratum> {
        self.strata()
            .into_iter()
            .find(|s| s.names(self.names) == *named)
    }

    /// Stratum `s` as a scope of these rows: its receivers and the links
    /// their dose is summed over; an error below `min_receivers` receivers.
    pub fn scope(
        &self,
        s: CellTypeStratum,
        min_receivers: usize,
    ) -> anyhow::Result<CommunityScope> {
        let (codes, n) = (self.codes, self.codes.len());
        let links: Vec<(usize, usize)> = (0..n)
            .filter(|&i| codes[i] == s.receiver)
            .flat_map(|i| {
                self.contacts.adj[i]
                    .iter()
                    .filter(move |&&j| s.sender.is_none_or(|a| codes[j as usize] == a))
                    .map(move |&j| (i, j as usize))
            })
            .collect();
        let exposure_contacts = Contacts::from_pairs(n, &links);
        let in_community: Vec<bool> = (0..n)
            .map(|i| codes[i] == s.receiver && exposure_contacts.degree(i) > 0)
            .collect();
        CommunityScope::new(
            (StratumKind::CellTypes(s), s.names(self.names).label()),
            exposure_contacts,
            in_community,
            self.contacts,
            min_receivers,
        )
    }

    /// The scope of the stratum named `named`, a table's, which was fitted
    /// so had receivers enough; an error when these rows have none such.
    #[cfg(feature = "view")]
    pub fn scope_named(&self, named: &CellTypeStratumNames) -> anyhow::Result<CommunityScope> {
        let s = self
            .stratum_named(named)
            .ok_or_else(|| anyhow::anyhow!("{}: not among the run's cell types", named.label()))?;
        self.scope(s, 1)
    }
}

/// The tissue's cell-type strata ([`TypedRows::strata`]); none without
/// named cell types.
pub fn cell_type_strata(tissue: &Tissue) -> Vec<CellTypeStratum> {
    TypedRows::of(tissue).map_or_else(Vec::new, |t| t.strata())
}

/// Stratum `s` as a scope of the tissue ([`TypedRows::scope`]).
pub fn cell_type_scope(
    tissue: &Tissue,
    s: CellTypeStratum,
    min_receivers: usize,
) -> anyhow::Result<CommunityScope> {
    TypedRows::of(tissue)
        .ok_or_else(|| anyhow::anyhow!("cell-type strata need named cell types"))?
        .scope(s, min_receivers)
}

/// The tissue under the cell-type stratum `named`, as a table of it was
/// fitted ([`Tissue::enter_community`]).
#[cfg(feature = "view")]
pub fn enter_cell_type_stratum(
    tissue: &mut Tissue,
    named: &CellTypeStratumNames,
) -> anyhow::Result<()> {
    let scope = TypedRows::of(tissue)
        .ok_or_else(|| anyhow::anyhow!("{}: the run has no named cell types", named.label()))?
        .scope_named(named)?;
    tissue.enter_community(scope).map(drop)
}

/// What a by-cell-type run fitted and left out.
#[derive(Debug)]
pub struct ByCellType {
    /// The collected table, `{out}.lra.by-cell-type.parquet`.
    pub table: String,
    /// The strata fitted, as `(sender_type, receiver_type)`.
    pub fitted: Vec<(String, String)>,
    /// The strata left out, each with why.
    pub skipped: Vec<(String, String, String)>,
}

/// Every cell-type stratum of `prep`'s tissue fitted in turn, each as its
/// own run of `inp` (its tables named by its tag), and collected with the
/// whole tissue's table `whole` into `{out}.lra.by-cell-type.parquet`;
/// `None`, said so, when no named type is among the run's cells.
pub(super) fn run_cell_type_strata(
    inp: &RunInputs<'_>,
    prep: &mut Prepared,
    whole: &str,
) -> anyhow::Result<Option<ByCellType>> {
    let a = &inp.settings;
    let names = prep.tissue.cell_type_names.clone();
    let strata = cell_type_strata(&prep.tissue);
    if strata.is_empty() {
        info!("Not stratified by cell type: no named type among the run's cells");
        return Ok(None);
    }
    // two strata whose names clean to one tag would write one table
    let mut tags: Vec<(String, String)> = strata
        .iter()
        .map(|s| {
            let n = s.names(&names);
            (n.tag(), n.label())
        })
        .collect();
    tags.sort();
    if let Some(w) = tags.windows(2).find(|w| w[0].0 == w[1].0) {
        anyhow::bail!(
            "{} and {} would both write {}: rename one of the cell types",
            w[0].1,
            w[1].1,
            table_and_thresholds_paths(a.out, &w[0].0).0
        );
    }
    let any = ANY_TYPE.to_string();
    let mut parts = vec![(vec![any.clone(), any], whole.to_string())];
    let (mut fitted, mut skipped) = (Vec::new(), Vec::new());
    for (k, s) in strata.iter().enumerate() {
        let named = s.names(&names);
        let label = named.label();
        let scope = cell_type_scope(&prep.tissue, *s, a.min_receivers);
        let settings = super::Settings {
            cell_type_stratum: Some(&named),
            ..a.clone()
        };
        let place = format!("{} of {}", k + 1, strata.len());
        match fit_stratum(inp, prep, scope, settings, (&label, &place))? {
            Some(why) => skipped.push((named.sender_type, named.receiver_type, why)),
            None => {
                let (table, _) = table_and_thresholds_paths(a.out, &named.tag());
                let key = vec![named.sender_type.clone(), named.receiver_type.clone()];
                parts.push((key, table));
                fitted.push((named.sender_type, named.receiver_type));
            }
        }
    }
    let table = by_cell_type_path(a.out);
    collect_tables(&parts, &["sender_type", "receiver_type"], &table)?;
    let ran = ByCellType {
        table,
        fitted,
        skipped,
    };
    crate::util::staging::say(ran.summary());
    Ok(Some(ran))
}

impl ByCellType {
    /// The closing lines: the table, how many strata it holds and those
    /// left out, each with why.
    pub fn summary(&self) -> String {
        let mut lines = vec![format!(
            "lra by cell type: the whole tissue and {} strata (receiver types, and sender -> \
             receiver type pairs)\n  table: {}",
            self.fitted.len(),
            crate::util::staging::final_str(&self.table)
        )];
        lines.extend(
            self.skipped
                .iter()
                .map(|(a, b, why)| format!("  {a} -> {b} left out: {why}")),
        );
        lines.join("\n")
    }
}
