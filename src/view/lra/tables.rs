//! The lra layer's tables: a run's contact-effect tables (`pinto lra`'s
//! full table, its `--only` subsets, its `--link-community` tables) as the
//! layer names and reads them, and the table a `--only` run writes.

use super::*;

// * Tables

/// A contact-effect table of the run, and what it was made with.
#[derive(Clone, Debug, PartialEq)]
pub struct TableRef {
    pub path: PathBuf,
    pub thresholds: Option<PathBuf>,
    /// The `--only` subset it holds; `None` for the full table.
    pub subset: Option<LraSubset>,
    pub options: LraOptions,
}

impl TableRef {
    /// `full table`, or `link community K`, with a subset's list after it
    /// (`only L1:R1,L2:R2`), or, for a subset that names no pairs (read by
    /// its path, not recorded), its file's tag (`only-<tag>`).
    pub fn label(&self) -> String {
        use crate::lr_activity::ligand_effect::link_community_scope::only_tag_in_name;
        let community = self
            .options
            .link_community
            .map(|k| format!("link community {k}"));
        let only = self.subset.as_ref().and_then(|s| match s.only.is_empty() {
            false => Some(format!("only {}", s.only.join(","))),
            true => only_tag_in_name(&self.path.to_string_lossy()).map(|t| format!("only-{t}")),
        });
        match (community, only) {
            (None, None) => "full table".into(),
            (c, o) => [c, o].into_iter().flatten().collect::<Vec<_>>().join(" "),
        }
    }

    /// A table named by its path (`--lra-table`): a subset when its name
    /// says `--only`, its link community when it names one, its curve
    /// beside it.
    pub fn at(path: &Path, run: &Run) -> Self {
        let recorded = run.tables().into_iter().find(|t| same_file(&t.path, path));
        if let Some(t) = recorded {
            return t;
        }
        let name = path.to_string_lossy();
        // its thresholds table, or an older run's curve table
        let thresholds = existing_thresholds_beside(&name).map(PathBuf::from);
        // a --link-community table names its community, which its exposure
        // runs through, so it is never read as the marginal run's
        let link_community =
            crate::lr_activity::ligand_effect::link_community_scope::link_community_in_name(&name);
        TableRef {
            path: path.to_path_buf(),
            thresholds,
            subset: name.contains(".only-").then(|| LraSubset {
                table: name.to_string(),
                ..Default::default()
            }),
            options: Self::options_of_unrecorded(run, link_community),
        }
    }

    /// The options of a table the manifest does not record: the run's, and
    /// for a `--link-community` table its community, without the marginal
    /// run's baselines and null draws, which no community run makes.
    fn options_of_unrecorded(run: &Run, link_community: Option<i64>) -> LraOptions {
        let mut options = run.lra_options();
        if link_community.is_some() {
            options.link_community = link_community;
            options.marginal_baselines = None;
            options.marginal_permutations = None;
            options.null_permutations = None;
        }
        options
    }
}

use crate::view::data::Run;

impl Run {
    /// The options the run's full table was made with, else lra's defaults.
    pub fn lra_options(&self) -> LraOptions {
        self.meta.outputs.lra.options.clone().unwrap_or_default()
    }

    /// The run's contact-effect tables on disk: the full table first, then
    /// each `--only` subset, as the manifest records them.
    pub fn tables(&self) -> Vec<TableRef> {
        let lra = &self.meta.outputs.lra;
        let file = |p: &str| Some(self.resolve(p)).filter(|p| p.is_file());
        let mut out = Vec::new();
        if let Some(path) = lra.table.as_deref().and_then(file) {
            out.push(TableRef {
                path,
                thresholds: lra.thresholds.as_deref().and_then(file),
                subset: None,
                options: self.lra_options(),
            });
        }
        for s in &lra.subsets {
            if let Some(path) = file(&s.table) {
                out.push(TableRef {
                    path,
                    thresholds: file(&s.thresholds),
                    options: lra.subset_options(s).unwrap_or_else(|| self.lra_options()),
                    subset: Some(s.clone()),
                });
            }
        }
        out
    }
}

/// A table read: its pooled rows and its curves.
pub struct Table {
    pub r: TableRef,
    pub rows: Vec<PairRow>,
    /// Which pairs its local fdrs were fitted over (its `q_scope`
    /// column).
    pub q_scope: Box<str>,
    curves: Curves,
}

impl Table {
    pub fn load(r: TableRef) -> anyhow::Result<Self> {
        let (rows, q_scope) = read_pair_rows(&r.path.to_string_lossy())
            .map_err(|e| anyhow::anyhow!("{}: {e}", r.path.display()))?;
        let curves = match &r.thresholds {
            Some(c) => read_curves(&c.to_string_lossy())
                .map_err(|e| anyhow::anyhow!("{}: {e}", c.display()))?,
            None => Curves::default(),
        };
        Ok(Table {
            r,
            rows,
            q_scope,
            curves,
        })
    }

    /// Whether its local fdrs were fitted within a `--only` subset.
    pub fn subset_fitted(&self) -> bool {
        self.r.subset.is_some() || &*self.q_scope != Q_SCOPE_ALL
    }

    /// Row `i`'s threshold–response curve; empty without one.
    pub fn curve(&self, i: usize) -> &[CurveRow] {
        let r = &self.rows[i];
        self.curves
            .get(&(r.ligand.clone(), r.receptor.clone()))
            .map_or(&[], Vec::as_slice)
    }

    /// Row `i`'s curve by the estimate `chosen`, and the estimate it is by
    /// ([`curve_by`]).
    pub fn curve_by(&self, i: usize, chosen: Estimator) -> (Estimator, Vec<CurveRow>) {
        curve_by(self.curve(i), chosen)
    }

    /// The row of `name` (`LIGAND:RECEPTOR`, case aside); else the nearest
    /// names, for the error.
    pub fn find(&self, name: &str) -> Result<usize, Vec<String>> {
        let want = name.trim().to_uppercase();
        let (ligand, receptor) = want.split_once(':').unwrap_or((&want, ""));
        self.rows
            .iter()
            .position(|r| &*r.key.0 == ligand && &*r.key.1 == receptor)
            .ok_or_else(|| only::nearest(&want, self.rows.iter().map(PairRow::name)))
    }
}

/// `pinto lra --from {manifest}` with `only`, as the viewer starts it: no
/// `-o`, so a subset lands beside the run and the full table is its own.
pub fn lra_command(manifest: &Path, options: &LraOptions, only: &[String]) -> Vec<String> {
    use crate::lr_activity::ligand_effect::link_community_scope::FITTED_MIN_RECEIVERS;
    let mut argv = options.argv(
        Some(&manifest.to_string_lossy()),
        None,
        LraMethod::ContactEffect,
        only,
    );
    // a --link-community table's community (in `argv`), with any number of
    // receivers, as the table was fitted
    if options.link_community.is_some() {
        argv.push(crate::tui::flag_value(
            "--min-receivers",
            FITTED_MIN_RECEIVERS,
        ));
    }
    argv
}

/// The table `pinto lra --from {manifest}` writes beside the run at
/// `prefix` with `only` (the full table when empty), and its curve
/// ([`crate::lr_activity::lra_outputs`]).
pub fn lra_table(prefix: &str, only: &[String], options: LraOptions) -> TableRef {
    let list: Vec<Box<str>> = only.iter().map(|s| s.as_str().into()).collect();
    let mut made = crate::lr_activity::lra_outputs_of_link_community(
        LraMethod::ContactEffect,
        prefix,
        &list,
        options.link_community,
    )
    .into_iter();
    let path = made.next().expect("lra writes a table");
    let thresholds = made.next().expect("and its thresholds table");
    // an older run's curve table when it wrote no thresholds table
    let thresholds =
        existing_thresholds_beside(&path.to_string_lossy()).map_or(thresholds, PathBuf::from);
    let subset = (!list.is_empty()).then(|| LraSubset {
        only: only::canonical(&list),
        table: path.to_string_lossy().into_owned(),
        thresholds: thresholds.to_string_lossy().into_owned(),
        ..Default::default()
    });
    TableRef {
        path,
        thresholds: Some(thresholds),
        subset,
        options,
    }
}
