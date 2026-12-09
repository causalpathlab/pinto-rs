//! `lra simulate --export DIR`: what every run's field methods read, on
//! each stratum it is read on, and what pinto made of it, so CellPhoneDB,
//! SpatialDM and NICHES themselves can be run on the same inputs and
//! compared. Small scenarios only: each run writes its expression over
//! every cell.
//!
//! - `cells.tsv`: each row of the tissue (`row`, from 0) with its cell
//!   name, section, coordinates, cell type code and name, and size factor;
//! - `settings.json`: the call's run key (what decides its runs: the
//!   tissue, options, scenarios and pairs) and the field methods' version
//!   and settings;
//! - `run-<seed>/run.json`: the run's ligand, receptor, scenario, seed,
//!   the seed of its CellPhoneDB shuffles and its SpatialDM kernel;
//! - `run-<seed>/expression.tsv`: per row, each ligand and receptor subunit
//!   as the methods read it, `log1p(x / sf)` (`ligand_1`, …, `receptor_1`,
//!   …), and where the run reads the response form the receivers'
//!   response (`response`) the adapted methods read in the receptor's
//!   place;
//! - `run-<seed>/members.tsv`: per stratum and per form the run reads
//!   (`form`, as `--field-methods-read` names it), the cells its methods
//!   read (`row`) and each one's `role` (`receiver` or `sender`): the
//!   stratum's receivers and their senders for the receptor form; for the
//!   response form the receivers that can respond (lra's competent ones)
//!   and their senders;
//! - `run-<seed>/strata.tsv`: per stratum, its CellPhoneDB (sender,
//!   receiver) type codes (empty for any) and pinto's result of each
//!   method in each form the run reads (`settings.json`'s
//!   `field_methods_read`), under the table's column names
//!   (`cellphonedb_score`, `cellphonedb_se`, `cellphonedb_df`,
//!   `cellphonedb_p`, …, `cellphonedb_type_pairs_tested`; the response
//!   form's `cellphonedb_resp_score`, …), and the response form's reading
//!   of the response on the stratum: `response_floor` (its least value on
//!   the response form's cells, taken off for CellPhoneDB, SpatialDM and
//!   co-expression) and `response_detected_above` (the shifted response's
//!   median over its receivers, above which it is detected);
//! - `export.json`, written last, once every run is in (by the merge of a
//!   sharded call): the call ([`call_record`]).
//!
//! Numbers are written in Rust's shortest form that reads back exactly; a
//! name holding a tab, quote or line break is quoted. A call writes into an
//! empty folder, or one a call of the same run key (its other shards, or an
//! earlier attempt) wrote into: it writes the same runs, each replacing its
//! folder as it begins.

use super::scenario::Scenario;
use crate::lr_activity::ligand_effect::field_methods::{
    cellphonedb, niches, spatialdm, FieldMethodsRead, StratumInputs, FIELD_METHODS_VERSION,
    METHOD_COLUMNS,
};
use crate::lr_activity::ligand_effect::reference::{push_row, write_atomic};
use crate::lr_activity::ligand_effect::rows::EffectRow;
use crate::lr_activity::ligand_effect::tissue::Tissue;
use anyhow::Context;
use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Where `--export` writes, the call it records, the forms of the field
/// methods the run reads, the runs it has begun, and the first error any
/// run met writing there.
pub struct Export {
    dir: PathBuf,
    call: serde_json::Value,
    read: FieldMethodsRead,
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
    /// A new export in `dir` (made if missing) of the runs of the call of
    /// run key `run_key`, recorded last (by [`ExportRecord::write`]) as
    /// `call`, on `tissue`, its cells named `cell_names` (by data column),
    /// its field methods' settings and the run key written. `dir` must hold
    /// no export of another run key; one of the same (its other shards', or
    /// an earlier attempt's) is written into, its record taken away until
    /// this call ends.
    pub fn create(
        dir: &str,
        tissue: &Tissue,
        cell_names: &[Box<str>],
        (run_key, call): (&str, serde_json::Value),
    ) -> anyhow::Result<Self> {
        // absolute, so a merge run elsewhere writes the record here
        let dir = crate::util::paths::absolute(Path::new(dir));
        let at = || format!("--export {}", dir.display());
        std::fs::create_dir_all(&dir).with_context(at)?;
        let used = std::fs::read_dir(&dir).with_context(at)?.any(|e| {
            e.is_ok_and(|e| {
                let name = e.file_name();
                let name = name.to_string_lossy();
                name.starts_with("run-") || name == EXPORT_RECORD
            })
        });
        let recorded =
            crate::util::lupin_rounds::read_json(&dir.join(SETTINGS)).map(|s| s["run_key"].clone());
        anyhow::ensure!(
            !used || recorded.as_ref().and_then(|k| k.as_str()) == Some(run_key),
            "{}: holds another call's export{}; give an empty folder",
            at(),
            match recorded {
                Some(serde_json::Value::Null) =>
                    " (or one from before exports recorded their call)",
                _ => "",
            }
        );
        crate::util::staging::remove_file_if_present(dir.join(EXPORT_RECORD)).with_context(at)?;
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
        // every shard writes these alike, whole or not at all
        write_atomic(&dir.join("cells.tsv"), cells.as_bytes())?;
        let setup = &tissue.field_methods;
        let settings = serde_json::json!({
            "run_key": run_key,
            "field_methods_version": FIELD_METHODS_VERSION,
            "field_methods_read": setup.read.names(),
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
        write_atomic(
            &dir.join(SETTINGS),
            serde_json::to_string_pretty(&settings)?.as_bytes(),
        )?;
        Ok(Self {
            dir,
            call,
            read: setup.read,
            begun: Mutex::default(),
            failed: Mutex::default(),
        })
    }

    /// Write one stratum `name` of `run`: what its field methods read
    /// (`inputs`) and pinto's results in its `row`. A run's strata come one
    /// after another, its first writing the run's own files; an error is
    /// kept for [`Export::finish`].
    pub(super) fn stratum(
        &self,
        run: &ExportRun<'_>,
        name: &str,
        inputs: &StratumInputs<'_>,
        row: &EffectRow,
    ) {
        if let Err(e) = self.write_stratum(run, name, inputs, row) {
            let mut failed = self.failed.lock().unwrap_or_else(|e| e.into_inner());
            failed.get_or_insert(e.context(format!("--export {}", self.dir.display())));
        }
    }

    fn write_stratum(
        &self,
        run: &ExportRun<'_>,
        name: &str,
        inputs: &StratumInputs<'_>,
        row: &EffectRow,
    ) -> anyhow::Result<()> {
        let dir = self.dir.join(format!("run-{:016x}", run.seed));
        let first = (self.begun.lock().unwrap_or_else(|e| e.into_inner())).insert(run.seed);
        if first {
            // a run an earlier attempt of this call left is this one's
            if dir.exists() {
                std::fs::remove_dir_all(&dir)?;
            }
            std::fs::create_dir_all(&dir)?;
            write_run(&dir, run, inputs)?;
        }
        let mut members = String::new();
        if first {
            push_row(&mut members, ["stratum", "form", "row", "role"].into_iter());
        }
        for (form, cells) in &inputs.members {
            let form = crate::util::cli::value_name(form);
            for &(i, role) in cells {
                let role = role.name().expect("a stratum's cells are in it");
                push_row(
                    &mut members,
                    [name, &form, &i.to_string(), role].into_iter(),
                );
            }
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
        // each form the run reads, under the table's names
        for form in self.read.forms() {
            let results = row.field_methods_in(form);
            for (method, statistic, pick) in METHOD_COLUMNS {
                let m = pick(results);
                let prefix = form.method(method);
                header.extend([
                    form.column(statistic),
                    format!("{prefix}_se"),
                    format!("{prefix}_df"),
                    format!("{prefix}_p"),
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
            header.push(form.column("cellphonedb_type_pairs_tested"));
            line.push(results.cellphonedb_type_pairs_tested.to_string());
        }
        if let Some((_, r)) = inputs.response {
            header.extend(["response_floor".into(), "response_detected_above".into()]);
            line.extend([r.floor.to_string(), r.detected_above.to_string()]);
        }
        let mut text = String::new();
        if first {
            push_row(&mut text, header.iter().map(String::as_str));
        }
        push_row(&mut text, line.iter().map(String::as_str));
        append(&dir.join("strata.tsv"), &text)
    }

    /// The export's record, to write once every run of the call is in
    /// (by the merge of a sharded call), or the first error any run met
    /// writing it.
    pub fn finish(self) -> anyhow::Result<ExportRecord> {
        if let Some(e) = self.failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        Ok(ExportRecord {
            dir: self.dir,
            call: self.call,
        })
    }
}

/// An export's folder and the call it records, last: a shard carries it to
/// the merge.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExportRecord {
    pub dir: PathBuf,
    pub call: serde_json::Value,
}

impl ExportRecord {
    /// `export.json`, marking the export complete.
    pub fn write(&self) -> anyhow::Result<()> {
        let text = serde_json::to_string_pretty(&self.call)?;
        write_atomic(&self.dir.join(EXPORT_RECORD), text.as_bytes())
    }
}

/// The record of the call with output prefix `out` and seed `seed`, which
/// its export ends with and a finished call's is compared with.
pub fn call_record(out: &str, seed: u64) -> serde_json::Value {
    // the output's final name, which a staged `out` stands for
    let out = crate::util::staging::final_str(out);
    serde_json::json!({
        "out": crate::util::paths::shown_path(Path::new(&out)),
        "seed": seed,
    })
}

/// The file an export's call is recorded in, written last.
pub const EXPORT_RECORD: &str = "export.json";

/// The export's settings, the call among them.
const SETTINGS: &str = "settings.json";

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
    let mut columns = [
        named("ligand", e.ligand_subunits()),
        named("receptor", e.receptor_subunits()),
    ]
    .concat();
    if let Some((y, _)) = inputs.response {
        columns.push(("response".into(), y));
    }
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
