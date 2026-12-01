//! Reading what `pinto apply donor-deviation` wrote ([`crate::donor_deviation`]):
//! the per-(gene, donor) deviations, their section jackknife, and each cell
//! pair's donor, stage-1 community, state coordinates and matched distances.

pub(crate) use crate::donor_deviation::outputs::RECORD_SUFFIX;
use legume_numeric::matrix::parquet::{read_parquet_string_columns_by_name, ParquetReader};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Stage 2 of a run, held for the viewer.
pub struct DonorDeviation {
    /// The prefix its tables were written under.
    pub prefix: String,
    /// The stage-1 run it was fitted on, as its record names it.
    pub stage1_run: Option<String>,
    pub donors: Vec<Box<str>>,
    donor_index: HashMap<Box<str>, usize>,
    pub genes: Vec<Box<str>>,
    gene_index: HashMap<Box<str>, usize>,
    /// `intercept`, then the state axes' names.
    columns: Vec<Box<str>>,
    /// Coefficients per deviation: the intercept, then one per state axis.
    width: usize,
    /// `[donor][gene][width]`: the full fits, a donor's together.
    coefficients: Vec<f32>,
    /// The jackknife refits' table, read on the first ask for a z.
    refits_path: String,
    refits: std::sync::OnceLock<Refits>,
    pub pairs: CellPairs,
}

/// Stage 2's cell pairs: a pair's two cells, donor, stage-1 community, state
/// coordinates and distances to its matched other-donor pairs.
pub struct CellPairs {
    pub left: Vec<Box<str>>,
    pub right: Vec<Box<str>>,
    /// Each pair's donor, an index into [`DonorDeviation::donors`].
    pub donor: Vec<u32>,
    /// Each pair's stage-1 community, an index into `community_names`.
    pub community: Vec<u32>,
    pub community_names: Vec<Box<str>>,
    /// `[pair][width]`: 1 (the intercept's), then the pair's state axes.
    coordinates: Vec<f32>,
    width: usize,
    /// Mean distance to the pair's matched other-donor pairs in the stage-1
    /// embedding: large where no other donor has the pair's state.
    pub mean_matched_distance: Vec<f32>,
    /// Distance to the nearest of them.
    pub nearest_matched_distance: Vec<f32>,
    /// How many sections each donor's pairs are in.
    pub sections_of_donor: Vec<usize>,
}

impl CellPairs {
    pub fn len(&self) -> usize {
        self.donor.len()
    }

    /// Pair `p`'s state coordinates, the intercept's 1 first.
    pub fn coordinates_of(&self, p: usize) -> &[f32] {
        &self.coordinates[p * self.width..(p + 1) * self.width]
    }
}

/// One deviation read out at a point: the log gain and its jackknife z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gain {
    pub log_gain: f32,
    /// `log_gain / se`, the standard error from the section jackknife; 0
    /// when the gain is 0 (a deviation the group lasso set to 0), NaN
    /// without two sections to refit without.
    pub z: f32,
}

/// The index of `key` in `names`, added at the end when new.
fn intern(names: &mut Vec<Box<str>>, index: &mut HashMap<Box<str>, usize>, key: &str) -> usize {
    if let Some(&i) = index.get(key) {
        return i;
    }
    index.insert(key.into(), names.len());
    names.push(key.into());
    names.len() - 1
}

/// The prefix of stage 2 at `path`: its settings record
/// (`{prefix}.donor_deviation.json`), or the prefix itself.
fn stage2_prefix(path: &str) -> &str {
    path.strip_suffix(RECORD_SUFFIX).unwrap_or(path)
}

/// The stage-1 run stage 2 at `path` was fitted on: as its record names it
/// when that is there, else the same name beside the record (a record
/// written from another folder names it from there).
pub fn stage1_run_of(path: &str) -> anyhow::Result<PathBuf> {
    let record = format!("{}{RECORD_SUFFIX}", stage2_prefix(path));
    let named = read_record(&record)?
        .and_then(|r| r.stage1_run)
        .ok_or_else(|| anyhow::anyhow!("{record}: names no stage-1 run (stage1_run)"))?;
    let as_named = PathBuf::from(&named);
    if stage1_exists(&as_named) {
        return Ok(as_named);
    }
    let beside = Path::new(&record)
        .parent()
        .zip(as_named.file_name())
        .map(|(dir, name)| dir.join(name));
    match beside {
        Some(b) if stage1_exists(&b) => Ok(b),
        _ => anyhow::bail!("{record}: its stage-1 run {named} is not there, nor beside the record"),
    }
}

/// Whether a stage-1 run is at `prefix`: its manifest, or the manifest
/// itself.
fn stage1_exists(prefix: &Path) -> bool {
    let prefix = prefix.to_string_lossy();
    Path::new(&*prefix).is_file()
        || Path::new(&crate::util::metadata::run_manifest(&prefix)).is_file()
}

/// What the viewer takes from the settings record.
#[derive(serde::Deserialize)]
struct Record {
    stage1_run: Option<String>,
}

/// The settings record at `path`; `None` when there is none.
fn read_record(path: &str) -> anyhow::Result<Option<Record>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(
            serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{path}: {e}"))?,
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(anyhow::anyhow!("{path}: {e}")),
    }
}

/// The gene table as read: a row per (gene, donor), its numeric columns
/// row-major.
struct GeneTable {
    gene: Vec<Box<str>>,
    donor: Vec<Box<str>>,
    columns: Vec<Box<str>>,
    values: Vec<f64>,
}

impl GeneTable {
    fn read(path: &str) -> anyhow::Result<Self> {
        let numbers = ParquetReader::new(path, Some(0), None, None)?;
        let donor = read_parquet_string_columns_by_name(path, &["donor"])?
            .into_iter()
            .next()
            .unwrap_or_default();
        anyhow::ensure!(
            donor.len() == numbers.row_names.len(),
            "{path}: {} donors for {} rows",
            donor.len(),
            numbers.row_names.len()
        );
        Ok(Self {
            gene: numbers.row_names,
            donor,
            columns: numbers.column_names,
            values: numbers.row_major_data,
        })
    }
}

impl DonorDeviation {
    /// Stage 2 at `path`: its prefix, or its settings record. Its jackknife
    /// refits are read on the first ask for a z ([`DonorDeviation::gain`]).
    pub fn load(path: &str) -> anyhow::Result<Self> {
        let prefix = stage2_prefix(path).to_string();
        let [record, genes, refits, pairs] = crate::donor_deviation::outputs::output_paths(&prefix);
        for p in [&genes, &pairs] {
            anyhow::ensure!(
                Path::new(p).is_file(),
                "{p} is not there: is {prefix} the prefix of `pinto apply donor-deviation`?"
            );
        }
        let stage1_run = read_record(&record)?.and_then(|r| r.stage1_run);

        let full = GeneTable::read(&genes)?;
        anyhow::ensure!(
            full.columns.first().map(AsRef::as_ref) == Some("intercept"),
            "{genes}: no intercept column"
        );
        let width = full.columns.len();
        let (mut donors, mut donor_index) = (Vec::new(), HashMap::new());
        let (mut gene_names, mut gene_index) = (Vec::new(), HashMap::new());
        let rows: Vec<(usize, usize)> = full
            .gene
            .iter()
            .zip(&full.donor)
            .map(|(g, d)| {
                (
                    intern(&mut gene_names, &mut gene_index, g),
                    intern(&mut donors, &mut donor_index, d),
                )
            })
            .collect();
        let g_n = gene_names.len();
        let mut coefficients = vec![0f32; g_n * donors.len() * width];
        for (r, (g, d)) in rows.into_iter().enumerate() {
            let at = (d * g_n + g) * width;
            for (c, &v) in coefficients[at..at + width]
                .iter_mut()
                .zip(&full.values[r * width..(r + 1) * width])
            {
                *c = v as f32;
            }
        }

        let pairs = read_pairs(&pairs, &full.columns, &donor_index)?;
        Ok(Self {
            prefix,
            stage1_run,
            donors,
            donor_index,
            genes: gene_names,
            gene_index,
            columns: full.columns,
            width,
            coefficients,
            refits_path: refits,
            refits: std::sync::OnceLock::new(),
            pairs,
        })
    }

    /// The jackknife refits, read once; none when the table is not there
    /// or cannot be read (the log says why), so every z is NaN.
    fn refits(&self) -> &Refits {
        self.refits.get_or_init(|| {
            if !Path::new(&self.refits_path).is_file() {
                return Refits::default();
            }
            self.read_refits().unwrap_or_else(|e| {
                log::warn!("{}: {e}; gains drawn without their z", self.refits_path);
                Refits::default()
            })
        })
    }

    /// The jackknife refits, each placed by (gene, donor, section): read
    /// column-wise, a record batch at a time, its names borrowed (a refit
    /// table holds genes × donors × sections rows).
    fn read_refits(&self) -> anyhow::Result<Refits> {
        use crate::util::parquet_io::{label_column, numeric, read_named_columns};
        let mut names = vec!["gene", "donor", "left_out_section"];
        names.extend(self.columns.iter().map(|c| &**c));
        let columns = read_named_columns(Path::new(&self.refits_path), &names)?;
        let batches = columns[0].len();
        // the sections first, so the refits can be placed
        let (mut section_names, mut section_index) = (Vec::new(), HashMap::new());
        let mut section_of_row = Vec::new();
        for b in 0..batches {
            let sections = label_column(&columns[2][b..=b])?;
            for i in 0..sections.len() {
                let s = intern(&mut section_names, &mut section_index, sections.get(i));
                section_of_row.push(s as u32);
            }
        }
        let (w, d_n, s_n) = (self.width, self.donors.len(), section_names.len());
        let mut values = vec![0f32; self.genes.len() * d_n * s_n * w];
        let mut row = 0;
        for b in 0..batches {
            let (genes, donors) = (
                label_column(&columns[0][b..=b])?,
                label_column(&columns[1][b..=b])?,
            );
            let coefficients = (3..names.len())
                .map(|k| numeric(&columns[k][b..=b], |x| x as f32))
                .collect::<anyhow::Result<Vec<_>>>()?;
            for i in 0..genes.len() {
                let (gene, donor) = (genes.get(i), donors.get(i));
                let (Some(&g), Some(&d)) = (self.gene_index.get(gene), self.donor_index.get(donor))
                else {
                    anyhow::bail!("({gene}, {donor}) is not among the full fits");
                };
                let at = ((g * d_n + d) * s_n + section_of_row[row] as usize) * w;
                for (k, c) in coefficients.iter().enumerate() {
                    values[at + k] = c[i];
                }
                row += 1;
            }
        }
        Ok(Refits {
            sections: s_n,
            values,
        })
    }

    /// The index of donor `name`.
    pub fn donor(&self, name: &str) -> anyhow::Result<usize> {
        self.donor_index.get(name).copied().ok_or_else(|| {
            anyhow::anyhow!(
                "no donor {name} in stage 2; its donors: {}",
                self.donors.join(", ")
            )
        })
    }

    /// The row of `gene`, as spelled or by its symbol.
    pub fn gene(&self, name: &str) -> anyhow::Result<usize> {
        super::super::gene::find(&self.genes, name)
            .ok_or_else(|| anyhow::anyhow!("{name} has no stage-2 deviation"))
    }

    /// Whether there are refits to take a z from (two sections or more).
    pub fn has_jackknife(&self) -> bool {
        self.refits().sections >= 2
    }

    /// The donors whose pairs are in one section alone, with no others:
    /// leaving out that section leaves such a donor no pairs.
    pub fn donors_in_one_section(&self) -> Vec<&str> {
        (0..self.donors.len())
            .filter(|&d| self.pairs.sections_of_donor[d] == 1)
            .map(|d| &*self.donors[d])
            .collect()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// Donor `d`'s log gain for `gene` at state coordinates `x` (intercept
    /// first), its full fit's.
    pub fn log_gain(&self, gene: usize, d: usize, x: &[f32]) -> f32 {
        let at = (d * self.genes.len() + gene) * self.width;
        dot(&self.coefficients[at..at + self.width], x)
    }

    /// Donor `d`'s log gain at `x` summed over the genes where it is
    /// positive: its coefficients read in order, a donor's together.
    pub fn positive_log_gain(&self, d: usize, x: &[f32]) -> f32 {
        let span = self.genes.len() * self.width;
        self.coefficients[d * span..(d + 1) * span]
            .chunks(self.width)
            .map(|c| dot(c, x).max(0.))
            .sum()
    }

    /// Donor `d`'s deviation for `gene` at `x`: its log gain and jackknife
    /// z, the standard error over the section refits
    /// ([`crate::util::common::jackknife_se`]); NaN without refits.
    pub fn gain(&self, gene: usize, d: usize, x: &[f32]) -> Gain {
        let log_gain = self.log_gain(gene, d, x);
        let Refits { sections, values } = self.refits();
        if *sections < 2 {
            return Gain {
                log_gain,
                z: f32::NAN,
            };
        }
        let w = self.width;
        let row = (gene * self.donors.len() + d) * sections * w;
        let replicates: Vec<f64> = values[row..row + sections * w]
            .chunks(w)
            .map(|refit| f64::from(dot(refit, x)))
            .collect();
        let se = crate::util::common::jackknife_se(&replicates) as f32;
        let z = if log_gain == 0.0 { 0.0 } else { log_gain / se };
        Gain { log_gain, z }
    }
}

/// `Σ_k c_k x_k`.
fn dot(c: &[f32], x: &[f32]) -> f32 {
    c.iter().zip(x).map(|(c, x)| c * x).sum()
}

/// The section jackknife's refits: `[gene][donor][section][width]`, one
/// deviation's together.
#[derive(Default)]
struct Refits {
    sections: usize,
    values: Vec<f32>,
}

/// The pair table at `path`, its state axes those of the gene table
/// (`coefficient_names`, the intercept first).
fn read_pairs(
    path: &str,
    coefficient_names: &[Box<str>],
    donor_index: &HashMap<Box<str>, usize>,
) -> anyhow::Result<CellPairs> {
    let width = coefficient_names.len();
    let axes = &coefficient_names[1..];
    let distances: [Box<str>; 2] = [
        "mean_matched_distance".into(),
        "nearest_matched_distance".into(),
    ];
    let wanted: Vec<Box<str>> = distances.iter().chain(axes).cloned().collect();
    let table = ParquetReader::new(path, Some(0), None, Some(&wanted))?;
    let column = |name: &str| {
        table
            .column_names
            .iter()
            .position(|c| c.as_ref() == name)
            .ok_or_else(|| anyhow::anyhow!("{path}: no {name} column"))
    };
    let at_distance = [column(&distances[0])?, column(&distances[1])?];
    let at_axis = axes
        .iter()
        .map(|a| column(a))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let [right, donor_names, community_names_of_pair, section_names] =
        <[Vec<Box<str>>; 4]>::try_from(read_parquet_string_columns_by_name(
            path,
            &["right_cell", "donor", "community", "section"],
        )?)
        .map_err(|_| {
            anyhow::anyhow!("{path}: no right_cell, donor, community or section column")
        })?;
    let (n, cols) = (table.row_names.len(), table.column_names.len());
    let mut donor = Vec::with_capacity(n);
    let mut coordinates = Vec::with_capacity(n * width);
    let mut mean_matched_distance = Vec::with_capacity(n);
    let mut nearest_matched_distance = Vec::with_capacity(n);
    for (i, name) in donor_names.iter().enumerate() {
        let d = donor_index
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("{path}: donor {name} has no deviations"))?;
        donor.push(*d as u32);
        let row = &table.row_major_data[i * cols..(i + 1) * cols];
        coordinates.push(1.0);
        coordinates.extend(at_axis.iter().map(|&j| row[j] as f32));
        mean_matched_distance.push(row[at_distance[0]] as f32);
        nearest_matched_distance.push(row[at_distance[1]] as f32);
    }
    // each donor's sections
    let mut seen: std::collections::HashSet<(u32, &str)> = Default::default();
    let mut sections_of_donor = vec![0usize; donor_index.len()];
    for (&d, s) in donor.iter().zip(&section_names) {
        if seen.insert((d, s)) {
            sections_of_donor[d as usize] += 1;
        }
    }
    // a community numbered k is C{k}, as the map names it
    let (mut community_names, mut community_index) = (Vec::new(), HashMap::new());
    let community = community_names_of_pair
        .iter()
        .map(|c| intern(&mut community_names, &mut community_index, c) as u32)
        .collect();
    let community_names = community_names
        .into_iter()
        .map(|c: Box<str>| match c.parse::<usize>() {
            Ok(k) => format!("C{k}").into(),
            Err(_) => c,
        })
        .collect();
    Ok(CellPairs {
        left: table.row_names,
        right,
        donor,
        community,
        community_names,
        coordinates,
        width,
        mean_matched_distance,
        nearest_matched_distance,
        sections_of_donor,
    })
}
