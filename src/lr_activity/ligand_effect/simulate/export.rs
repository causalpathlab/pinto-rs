//! `lra simulate --export DIR`: what every run's field methods read, on
//! each stratum it is read on, and what pinto made of it, so CellPhoneDB,
//! SpatialDM and NICHES themselves can be run on the same inputs and
//! compared. Small scenarios only: each run writes its expression over
//! every cell.
//!
//! - `cells.tsv`: each row of the tissue (`row`, from 0) with its cell
//!   name, section, coordinates, cell type code and name, and size factor;
//! - `settings.json`: the field methods' version and settings;
//! - `run-<seed>/run.json`: the run's ligand, receptor, scenario, seed,
//!   the seed of its CellPhoneDB shuffles and its SpatialDM kernel;
//! - `run-<seed>/expression.tsv`: per row, each ligand and receptor subunit
//!   as the methods read it, `log1p(x / sf)` (`ligand_1`, …, `receptor_1`,
//!   …);
//! - `run-<seed>/members.tsv`: per stratum, its cells (`row`) and each
//!   one's `role` (`receiver` or `sender`);
//! - `run-<seed>/strata.tsv`: per stratum, its CellPhoneDB (sender,
//!   receiver) type codes (empty for any) and pinto's result of each
//!   method, under the table's column names (`cellphonedb_score`,
//!   `cellphonedb_se`, `cellphonedb_df`, `cellphonedb_p`, …,
//!   `cellphonedb_type_pairs_tested`);
//! - `export.json`, written last: the call ([`call_record`]).
//!
//! Numbers are written in Rust's shortest form that reads back exactly; a
//! name holding a tab, quote or line break is quoted. A call writes into an
//! empty folder, or one its other shards write into.

use super::scenario::Scenario;
use crate::lr_activity::ligand_effect::field_methods::{
    cellphonedb, niches, spatialdm, CellRole, FieldMethodResults, StratumInputs,
    FIELD_METHODS_VERSION, METHOD_COLUMNS,
};
use crate::lr_activity::ligand_effect::reference::{push_row, write_atomic};
use crate::lr_activity::ligand_effect::tissue::Tissue;
use anyhow::Context;
use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Where `--export` writes, the call it records, the runs it has begun,
/// and the first error any run met writing there.
pub struct Export {
    dir: PathBuf,
    call: serde_json::Value,
    begun: Mutex<HashSet<u64>>,
    failed: Mutex<Option<anyhow::Error>>,
}

/// The run a stratum's inputs belong to.
pub(super) struct ExportRun<'a> {
    pub ligand: &'a str,
    pub receptor: &'a str,
    pub scenario: &'a Scenario,
    pub seed: u64,
}

impl Export {
    /// A new export in `dir` (made if missing) of the runs of the call
    /// `call` (recorded last, by [`Export::finish`]) on `tissue`, its cells
    /// named `cell_names` (by data column), its field methods' settings
    /// written. `dir` must hold no other export unless the call is
    /// `sharded`, its shards writing into the one folder.
    pub fn create(
        dir: &str,
        tissue: &Tissue,
        cell_names: &[Box<str>],
        call: serde_json::Value,
        sharded: bool,
    ) -> anyhow::Result<Self> {
        let dir = PathBuf::from(dir);
        let at = || format!("--export {}", dir.display());
        std::fs::create_dir_all(&dir).with_context(at)?;
        if !sharded {
            let used = std::fs::read_dir(&dir).with_context(at)?.any(|e| {
                e.is_ok_and(|e| {
                    let name = e.file_name();
                    let name = name.to_string_lossy();
                    name.starts_with("run-") || name == EXPORT_RECORD
                })
            });
            anyhow::ensure!(
                !used,
                "{}: holds an export already; give an empty folder",
                at()
            );
        }
        let mut cells = String::new();
        push_row(
            &mut cells,
            [
                "row",
                "cell",
                "section",
                "x",
                "y",
                "cell_type_code",
                "cell_type",
                "size_factor",
            ]
            .into_iter(),
        );
        for i in 0..tissue.n() {
            let (x, y) = (f64::from(tissue.coords[i].0), f64::from(tissue.coords[i].1));
            let (code, name) = match &tissue.cell_type {
                Some(t) => {
                    let c = t[i];
                    let name = tissue.cell_type_names.get(c as usize);
                    (c.to_string(), name.map_or("", |n| &**n))
                }
                None => (String::new(), ""),
            };
            let row = [
                &i.to_string(),
                &*cell_names[tissue.cell[i]],
                &*tissue.section_names[tissue.section[i] as usize],
                &x.to_string(),
                &y.to_string(),
                &code,
                name,
                &tissue.size_factor[i].to_string(),
            ];
            push_row(&mut cells, row.into_iter());
        }
        std::fs::write(dir.join("cells.tsv"), cells)?;
        let setup = &tissue.field_methods;
        let settings = serde_json::json!({
            "field_methods_version": FIELD_METHODS_VERSION,
            "cellphonedb": {
                "permutations": cellphonedb::PERMUTATIONS,
                "threshold": cellphonedb::THRESHOLD,
            },
            "spatialdm": {
                "l": setup.spatialdm_l,
                "single_cell": setup.spatialdm_single_cell,
                "cutoff": spatialdm::CUTOFF,
                "n_neighbors": spatialdm::NEIGHBORS,
                "n_nearest_neighbors": spatialdm::NEIGHBOR_LAYERS,
            },
            "niches": { "k": niches::K },
        });
        std::fs::write(
            dir.join("settings.json"),
            serde_json::to_string_pretty(&settings)?,
        )?;
        Ok(Self {
            dir,
            call,
            begun: Mutex::default(),
            failed: Mutex::default(),
        })
    }

    /// Write one stratum `name` of `run`: what its field methods read
    /// (`inputs`) and pinto's `results`. A run's strata come one after
    /// another, its first writing the run's own files; an error is kept
    /// for [`Export::finish`].
    pub(super) fn stratum(
        &self,
        run: &ExportRun<'_>,
        name: &str,
        inputs: &StratumInputs<'_>,
        results: &FieldMethodResults,
    ) {
        if let Err(e) = self.write_stratum(run, name, inputs, results) {
            let mut failed = self.failed.lock().unwrap_or_else(|e| e.into_inner());
            failed.get_or_insert(e.context(format!("--export {}", self.dir.display())));
        }
    }

    fn write_stratum(
        &self,
        run: &ExportRun<'_>,
        name: &str,
        inputs: &StratumInputs<'_>,
        results: &FieldMethodResults,
    ) -> anyhow::Result<()> {
        let dir = self.dir.join(format!("run-{:016x}", run.seed));
        let first = (self.begun.lock().unwrap_or_else(|e| e.into_inner())).insert(run.seed);
        if first {
            // a shard's run an earlier call of the shards left is this one's
            if dir.exists() {
                std::fs::remove_dir_all(&dir)?;
            }
            std::fs::create_dir_all(&dir)?;
            write_run(&dir, run, inputs)?;
        }
        let mut members = String::new();
        if first {
            push_row(&mut members, ["stratum", "row", "role"].into_iter());
        }
        for &(i, role) in &inputs.cells {
            let role = match role {
                CellRole::Receiver => "receiver",
                CellRole::Sender => "sender",
                CellRole::Outside => unreachable!("a stratum's cells are in it"),
            };
            push_row(&mut members, [name, &i.to_string(), role].into_iter());
        }
        append(&dir.join("members.tsv"), &members)?;
        let code = |c: Option<u32>| c.map_or(String::new(), |c| c.to_string());
        let (sender, receiver) = match inputs.sender_receiver_type_pair {
            Some((s, r)) => (code(s), code(Some(r))),
            None => (String::new(), String::new()),
        };
        let mut header = vec![
            "stratum".to_string(),
            "sender_type_code".into(),
            "receiver_type_code".into(),
        ];
        let mut line = vec![name.to_string(), sender, receiver];
        for (method, statistic, pick) in METHOD_COLUMNS {
            let m = pick(results);
            header.extend([
                statistic.into(),
                format!("{method}_se"),
                format!("{method}_df"),
                format!("{method}_p"),
            ]);
            line.extend(
                [
                    m.statistic,
                    m.standard_error,
                    m.degrees_of_freedom,
                    m.p_value,
                ]
                .map(|x| x.to_string()),
            );
        }
        header.push("cellphonedb_type_pairs_tested".into());
        line.push(results.cellphonedb_type_pairs_tested.to_string());
        let mut text = String::new();
        if first {
            push_row(&mut text, header.iter().map(String::as_str));
        }
        push_row(&mut text, line.iter().map(String::as_str));
        append(&dir.join("strata.tsv"), &text)
    }

    /// The export, its call recorded last, or the first error any run met
    /// writing it.
    pub fn finish(self) -> anyhow::Result<()> {
        if let Some(e) = self.failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        let text = serde_json::to_string_pretty(&self.call)?;
        write_atomic(&self.dir.join(EXPORT_RECORD), text.as_bytes())?;
        Ok(())
    }
}

/// The record of the call with output prefix `out` and seed `seed`, which
/// its export ends with and a finished call's is compared with.
pub fn call_record(out: &str, seed: u64) -> serde_json::Value {
    serde_json::json!({
        "out": crate::util::paths::shown_path(Path::new(out)),
        "seed": seed,
    })
}

/// The file an export's call is recorded in, written last.
pub const EXPORT_RECORD: &str = "export.json";

/// A run's `run.json` and `expression.tsv`.
fn write_run(dir: &Path, run: &ExportRun<'_>, inputs: &StratumInputs<'_>) -> anyhow::Result<()> {
    let record = serde_json::json!({
        "ligand": run.ligand,
        "receptor": run.receptor,
        "scenario": run.scenario,
        "seed": run.seed,
        "cellphonedb_seed": inputs.pair.seed,
        "spatialdm_kernel": inputs.pair.kernel,
    });
    std::fs::write(dir.join("run.json"), serde_json::to_string_pretty(&record)?)?;
    fn named<'e>(role: &str, s: Vec<&'e [f64]>) -> Vec<(String, &'e [f64])> {
        (s.into_iter().enumerate())
            .map(|(k, v)| (format!("{role}_{}", k + 1), v))
            .collect()
    }
    let e = inputs.expression;
    let columns = [
        named("ligand", e.ligand_subunits()),
        named("receptor", e.receptor_subunits()),
    ]
    .concat();
    let mut text = String::new();
    push_row(
        &mut text,
        std::iter::once("row").chain(columns.iter().map(|(n, _)| n.as_str())),
    );
    for i in 0..e.ligand.len() {
        let row: Vec<String> = std::iter::once(i.to_string())
            .chain(columns.iter().map(|(_, v)| v[i].to_string()))
            .collect();
        push_row(&mut text, row.iter().map(String::as_str));
    }
    std::fs::write(dir.join("expression.tsv"), text)?;
    Ok(())
}

/// Append `text` to `path`, made if missing.
fn append(path: &Path, text: &str) -> anyhow::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    f.write_all(text.as_bytes())?;
    Ok(())
}
