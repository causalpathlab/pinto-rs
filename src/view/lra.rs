//! The lra layer of `pinto view`: a run's contact-effect tables (`pinto
//! lra`'s full table and its `--only` subsets), their pooled pairs as a
//! list to search by gene and sort, and one pair on the
//! map: each receiver's contact exposure to the ligand, exposed or not,
//! receptor-competent or not, and the senders, computed as lra computes
//! them ([`RunFrame`]); with the pair's threshold–response curve
//! ([`super::curve`]).
//!
//! The receivers are read once per run (again for a table made with other
//! options), the first time a pair is drawn; each pair after that costs
//! its ligand's and receptor's rows, and the last few drawn are kept.

use super::color::{Rgb, Theme};
use super::curve::Curve;
use super::dose_plot::Scope;
use super::pair_plot::PairPlot;
use chart_fits::{DoseRequest, DoseScope, PropensityCut, PropensityRequest};

use super::gene::GeneMap;
use super::lupin::same_file;
use super::render::Style;
use super::StillPair;
use super::{Base, FigureLook, Level};
use crate::lr_activity::args::LraMethod;
use crate::lr_activity::ligand_effect::link_cell_types::{type_pair_named, CellTypeLinks};
use crate::lr_activity::ligand_effect::only;
use crate::lr_activity::ligand_effect::output::{
    curve_by, existing_thresholds_beside, percent_text, read_curves, read_pair_rows, CurveRow,
    Curves, Estimator, PairRow, Q_SCOPE_ALL,
};
use crate::util::metadata::{LraOptions, LraSubset};
use std::path::{Path, PathBuf};

pub mod chart_fits;
mod on_map;
mod tables;
pub use tables::{lra_command, lra_table, Table, TableRef};
pub mod individual_effect;
mod outcome_layers;
pub use outcome_layers::OutcomeLayers;
mod together;
pub mod type_heat;
mod type_look;
#[cfg(test)]
pub(in crate::view) use on_map::pair_links;
pub use on_map::{OnMap, Receivers, TypeCodes, NO_TYPE};
pub use together::{Together, MOST_PAIRS};
use type_look::focus_codes;
pub use type_look::{TypeFocus, TypeLook, NO_CELL_TYPES};

/// Pairs drawn kept, the newest; one drawn again after that is redrawn.
const DRAWN_KEPT: usize = 3;

// * The list

/// How the pair list is ordered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Sort {
    /// The p of the estimate the list shows ([`Filter::estimator`]),
    /// smallest first.
    #[default]
    P,
    /// Largest change first, either sign.
    Effect,
    /// By ligand, then receptor.
    Name,
}

impl Sort {
    pub fn name(self) -> String {
        super::value_name(&self)
    }
}

/// Which pairs the list shows, in what order, and by which estimate.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Filter {
    /// Genes: each word must be in the ligand's or the receptor's name.
    pub search: String,
    pub sort: Sort,
    /// The estimate the list shows and sorts by: the reader's choice,
    /// [`Estimator::default`] (the outcome regression) until one is made.
    pub estimator: Estimator,
}

impl Filter {
    /// The search's words, upper case.
    fn words(&self) -> Vec<String> {
        self.search
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|w| !w.is_empty())
            .map(str::to_uppercase)
            .collect()
    }
}

/// Whether `row` passes every search word of `words` (upper case).
fn passes(row: &PairRow, words: &[String]) -> bool {
    let (l, r) = &row.key;
    words
        .iter()
        .all(|w| l.contains(w.as_str()) || r.contains(w.as_str()))
}

/// NaN last, whichever way a key sorts.
fn nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.total_cmp(&b),
        (a, b) => a.cmp(&b),
    }
}

/// The rows `f` shows, in its order.
pub fn visible(rows: &[PairRow], f: &Filter) -> Vec<usize> {
    let words = f.words();
    let mut v: Vec<usize> = (0..rows.len())
        .filter(|&i| passes(&rows[i], &words))
        .collect();
    let name = |a: usize, b: usize| rows[a].key.cmp(&rows[b].key);
    let read = |i: usize| rows[i].estimate(f.estimator);
    match f.sort {
        Sort::P => v.sort_by(|&a, &b| nan_last(read(a).p, read(b).p).then_with(|| name(a, b))),
        Sort::Effect => v.sort_by(|&a, &b| {
            nan_last(-read(a).pct.abs(), -read(b).pct.abs()).then_with(|| name(a, b))
        }),
        Sort::Name => v.sort_by(|&a, &b| name(a, b)),
    }
    v
}

/// A row's estimate by `estimator` as a percent change with its interval;
/// `not estimable` without.
pub fn change(row: &PairRow, estimator: Estimator) -> String {
    let e = row.estimate(estimator);
    if e.pct.is_finite() {
        percent_text(e.pct, e.pct_lo, e.pct_hi)
    } else {
        "not estimable".into()
    }
}

/// A p or a local fdr in a few characters; one too small for the table's
/// f32 reads as below the smallest it holds.
pub fn probability_text(probability: f64) -> String {
    if !probability.is_finite() {
        "—".into()
    } else if probability == 0.0 {
        // Stored as f32, below whose smallest it reads as 0.
        "<1e-45".into()
    } else if probability < 1e-3 {
        format!("{probability:.0e}")
    } else {
        format!("{probability:.3}")
    }
}

// * The pair on the map

/// What a pair's map shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum PairShow {
    /// Senders, and receivers by exposed or not and receptor-competent or not.
    #[default]
    Classes,
    /// Each receiver's contact exposure to the ligand.
    Exposure,
    /// Each competent receiver's response, as observed.
    Response,
    /// Each competent receiver's response were it unexposed, `Y(0)`, by the
    /// estimate chosen ([`crate::lr_activity::ligand_effect::potential_outcomes`]).
    IfUnexposed,
    /// Each competent receiver's response were it exposed, `Y(1)`.
    IfExposed,
    /// `Y(1) − Y(0)`: each competent receiver's effect, on a diverging ramp.
    Effect,
    /// Each responder's individual effect (outcome model): observed less
    /// unexposed, red above and blue below, the rest white.
    Individual,
    /// The individual effect, each section on its own scale.
    IndividualBySection,
    /// The individual effect averaged with responding neighbours.
    IndividualSmoothed,
}

impl PairShow {
    /// Whether it draws the pair's potential outcomes, which lra's fits for
    /// the pair are made again for ([`OnMap::ensure_outcomes`]).
    pub fn needs_outcomes(self) -> bool {
        !matches!(self, PairShow::Classes | PairShow::Exposure)
    }

    /// Whether it draws the individual effect, in any of its forms.
    pub fn is_individual(self) -> bool {
        matches!(
            self,
            PairShow::Individual | PairShow::IndividualBySection | PairShow::IndividualSmoothed
        )
    }

    /// What it draws, for a status line.
    pub fn describe(self) -> &'static str {
        match self {
            PairShow::Classes => "senders, exposed and competent receivers",
            PairShow::Exposure => "contact exposure to the ligand",
            PairShow::Response => "each competent receiver's response, observed",
            PairShow::IfUnexposed => "each competent receiver's response if unexposed, Y(0)",
            PairShow::IfExposed => "each competent receiver's response if exposed, Y(1)",
            PairShow::Effect => "each competent receiver's effect, Y(1) − Y(0)",
            PairShow::Individual => {
                "each responder's individual effect (outcome model): observed less unexposed"
            }
            PairShow::IndividualBySection => {
                "the individual effect (outcome model), each section on its own scale"
            }
            PairShow::IndividualSmoothed => {
                "the individual effect (outcome model), averaged over responding neighbours"
            }
        }
    }

    /// The estimate what it draws is read by, `chosen` the one asked for:
    /// the individual effect is the outcome model's alone, whatever is
    /// chosen (a doubly robust or IPW term for one receiver divides by its
    /// propensity and is no effect of its own); `None` for what no
    /// estimate reads (the classes, exposure, the response observed).
    pub fn read_by(self, chosen: Estimator) -> Option<Estimator> {
        match self {
            PairShow::Classes | PairShow::Exposure | PairShow::Response => None,
            _ if self.is_individual() => Some(Estimator::Outcome),
            _ => Some(chosen),
        }
    }
}

/// `--pair-colours`'s names: each class's, in [`Class::ALL`]'s order, then
/// the cells drawn as no receiver (outside the table's link community, or
/// no receiver of the run's).
///
/// [`Class::ALL`]: crate::lr_activity::ligand_effect::frame::Class::ALL
pub const CLASS_KEYS: [&str; 6] = [
    "sender",
    "exposed",
    "exposed-neg",
    "unexposed",
    "unexposed-neg",
    "nolink",
];

/// The pair map's colours asked for, by [`CLASS_KEYS`]: each class's, then
/// the cells' drawn as no receiver; `None` keeps the theme's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassColours(pub [Option<Rgb>; 6]);

impl std::str::FromStr for ClassColours {
    type Err = String;

    /// `NAME=#rrggbb,...`, a name of [`CLASS_KEYS`] each.
    fn from_str(s: &str) -> Result<Self, String> {
        let mut c = ClassColours::default();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (name, value) = part
                .split_once('=')
                .ok_or_else(|| format!("{part}: not NAME=#rrggbb"))?;
            let k = CLASS_KEYS
                .iter()
                .position(|k| *k == name.trim())
                .ok_or_else(|| format!("{name}: not one of {}", CLASS_KEYS.join(", ")))?;
            let colour = super::args::parse_colour(value)?;
            c.0[k] = Some(colour);
        }
        Ok(c)
    }
}

impl std::fmt::Display for ClassColours {
    /// As [`ClassColours::from_str`] reads it: the colours asked for alone.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let set: Vec<String> = CLASS_KEYS
            .iter()
            .zip(self.0)
            .filter_map(|(k, c)| Some(format!("{k}={}", super::color::hex(c?))))
            .collect();
        f.write_str(&set.join(","))
    }
}

impl ClassColours {
    /// The cells drawn as no receiver's colour, when asked for.
    pub fn no_link(&self) -> Option<Rgb> {
        self.0[5]
    }
}

/// The classes' colours in `theme`, in [`Class::ALL`](crate::lr_activity::ligand_effect::frame::Class::ALL)'s order, as
/// `asked` sets them; the unexposed receptor-negative receivers are by
/// default the tissue's dimmed grey.
pub fn class_palette(theme: Theme, asked: &ClassColours) -> Vec<Rgb> {
    let own: [Rgb; 4] = match theme {
        Theme::Dark => [
            [255, 196, 46],
            [240, 72, 62],
            [244, 168, 150],
            [86, 146, 238],
        ],
        Theme::Light => [[214, 148, 0], [196, 32, 38], [236, 150, 128], [30, 92, 200]],
    };
    let mut p = own.to_vec();
    p.push(theme.dimmed());
    for (c, a) in p.iter_mut().zip(asked.0) {
        *c = a.unwrap_or(*c);
    }
    p
}

// * The layer

/// A table to show: one of the layer's, or one named by its path (read
/// again when the layer has it, as it may have been written anew).
pub enum Which {
    At(usize),
    Path(Box<TableRef>),
}

/// A table read to be shown, not shown yet ([`LraView::stage`]): a call
/// that checks what it asks of the table first can still change nothing.
pub struct Staged {
    /// Its place among the tables; `None` for one new to them.
    at: Option<usize>,
    r: TableRef,
    /// The table as read now; `None` when the one read before is shown.
    read: Option<Table>,
}

/// A drawn pair's key: its name and threshold, and the receivers' options.
type DrawnKey = (String, u64, LraOptions);

/// The pairs drawn together: their names and thresholds, and the
/// receivers' options.
type TogetherKey = (Vec<(String, u64)>, LraOptions);

/// The layer's state: which table, which pairs the list shows, the pair
/// drawn and how, the pairs marked for a `--only` run, and what has been
/// read and drawn so far.
pub struct LraView {
    pub tables: Vec<TableRef>,
    /// The table shown, by position in `tables`; it is always read.
    pub at: usize,
    /// Which rows the list shows: see [`LraView::set_filter`].
    filter: Filter,
    /// The rows `filter` shows, in its order.
    shown: Vec<usize>,
    /// The tables read so far, by position in `tables`.
    read: Vec<Option<Table>>,
    /// The row drawn on the map, by position in the table's rows.
    pub selected: Option<usize>,
    pub show: PairShow,
    /// Pairs marked, by name, for `pinto lra --only`.
    pub marked: std::collections::BTreeSet<String>,
    /// The receivers last read, for the options they were read with.
    pub receivers: Option<Receivers>,
    /// The last pairs drawn, the newest last.
    drawn: Vec<(DrawnKey, OnMap)>,
    /// Whether the map draws the marked pairs together, not the selected one.
    pub together: bool,
    /// The marked pairs as last drawn together.
    together_drawn: Option<(TogetherKey, Together)>,
    /// How the pairs' links are read by cell type.
    pub look: TypeLook,
    /// The run's `lra simulate` numbers by group, when it planted in link
    /// communities or cell types ([`simulate_by_group`]); empty otherwise.
    pub simulate_by_group: Vec<SimulatedGroups>,
    /// The pair map's colours asked for: see [`LraView::set_colours`].
    colours: ClassColours,
}

/// One kind of group's `lra simulate` numbers: each group's runs, mean
/// estimate and mean truth by role at each effect size.
pub type SimulatedGroups = (
    crate::lr_activity::ligand_effect::simulate::GroupKind,
    Vec<crate::lr_activity::ligand_effect::output::GroupNumbers>,
);

/// The run's recorded `lra simulate` (its manifest's
/// `outputs.lra.simulate`) by group: the table of stratum reads beside it,
/// read into each group's numbers by role at each effect size, for each kind
/// it has (receiver cell types, link communities); empty without one.
pub fn simulate_by_group(
    manifest: &std::path::Path,
    meta: &crate::util::metadata::PintoMetadata,
) -> Vec<SimulatedGroups> {
    use crate::lr_activity::ligand_effect::output::{read_group_numbers, strata_table_beside};
    let Some(table) = meta
        .outputs
        .lra
        .simulate
        .as_deref()
        .and_then(|table| crate::util::metadata::resolve_beside(manifest, table))
    else {
        return Vec::new();
    };
    let Some(path) = strata_table_beside(&table.to_string_lossy())
        .filter(|path| std::path::Path::new(path).exists())
    else {
        return Vec::new();
    };
    read_group_numbers(&path).unwrap_or_default()
}

impl LraView {
    /// The layer on `tables`, the first one read; `None` without any.
    pub fn new(tables: Vec<TableRef>) -> anyhow::Result<Option<Self>> {
        if tables.is_empty() {
            return Ok(None);
        }
        let mut v = LraView {
            read: Vec::new(),
            tables,
            at: 0,
            filter: Filter::default(),
            shown: Vec::new(),
            selected: None,
            show: PairShow::Classes,
            marked: Default::default(),
            receivers: None,
            drawn: Vec::new(),
            look: TypeLook::default(),
            together: false,
            together_drawn: None,
            simulate_by_group: Vec::new(),
            colours: ClassColours::default(),
        };
        let first = v.stage(Which::At(0))?;
        v.commit(first);
        Ok(Some(v))
    }

    /// Show table `at`, read the first time it is shown; the pair drawn
    /// stays when that table has it. On an error nothing changes.
    pub fn load(&mut self, at: usize) -> anyhow::Result<()> {
        let s = self.stage(Which::At(at))?;
        self.commit(s);
        Ok(())
    }

    /// Show the table at `r`'s path, added to the tables when it is new
    /// and read: one read before is read again, as it may have been
    /// written anew. On an error nothing changes.
    pub fn load_path(&mut self, r: TableRef) -> anyhow::Result<()> {
        let s = self.stage(Which::Path(Box::new(r)))?;
        self.commit(s);
        Ok(())
    }

    /// Read the table `which` names, changing nothing: [`LraView::commit`]
    /// shows it.
    pub fn stage(&self, which: Which) -> anyhow::Result<Staged> {
        let (at, r, fresh) = match which {
            Which::At(at) => {
                let r = self
                    .tables
                    .get(at)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("no table {at}"))?;
                (Some(at), r, false)
            }
            Which::Path(r) => {
                let at = self.tables.iter().position(|t| same_file(&t.path, &r.path));
                (at, *r, true)
            }
        };
        let cached = at
            .and_then(|at| self.read.get(at)?.as_ref())
            .is_some_and(|t| !fresh && t.r == r);
        let read = if cached {
            None
        } else {
            Some(Table::load(r.clone())?)
        };
        Ok(Staged { at, r, read })
    }

    /// List the tables among `tables` the layer has not seen: what a
    /// `pinto lra` that ended since it was opened added to the run.
    pub fn add_tables(&mut self, tables: Vec<TableRef>) {
        for t in tables {
            if !self
                .tables
                .iter()
                .any(|known| same_file(&known.path, &t.path))
            {
                self.tables.push(t);
            }
        }
        self.read.resize_with(self.tables.len(), || None);
    }

    /// The table `s` holds.
    pub fn staged<'a>(&'a self, s: &'a Staged) -> &'a Table {
        s.read
            .as_ref()
            .or_else(|| self.read.get(s.at?)?.as_ref())
            .expect("a staged table is read")
    }

    /// Show the table `s` holds; the pair drawn stays when it has it.
    pub fn commit(&mut self, s: Staged) {
        let name = self.selected_row().map(PairRow::name);
        let at = match s.at {
            Some(at) => {
                self.tables[at] = s.r;
                at
            }
            None => {
                self.tables.push(s.r);
                self.tables.len() - 1
            }
        };
        self.read.resize_with(self.tables.len(), || None);
        if let Some(t) = s.read {
            self.read[at] = Some(t);
        }
        self.at = at;
        self.selected = name.and_then(|n| self.table().find(&n).ok());
        self.refilter();
    }

    /// The table shown.
    pub fn table(&self) -> &Table {
        self.read[self.at]
            .as_ref()
            .expect("the table shown is read")
    }

    pub fn filter(&self) -> &Filter {
        &self.filter
    }

    /// List the rows `f` passes, in its order.
    pub fn set_filter(&mut self, f: Filter) {
        self.filter = f;
        self.refilter();
    }

    fn refilter(&mut self) {
        self.shown = visible(self.rows(), &self.filter);
    }

    pub fn rows(&self) -> &[PairRow] {
        &self.table().rows
    }

    /// The rows the list shows, in order.
    pub fn visible(&self) -> &[usize] {
        &self.shown
    }

    pub fn selected_row(&self) -> Option<&PairRow> {
        self.read.get(self.at)?.as_ref()?.rows.get(self.selected?)
    }

    /// The names of the pairs the list shows, in order.
    pub fn shown_names(&self) -> Vec<String> {
        self.visible()
            .iter()
            .map(|&i| self.rows()[i].name())
            .collect()
    }

    /// The pairs a `--only` run takes: the marked ones, else the one
    /// selected; none when neither.
    pub fn pairs_to_run(&self) -> Vec<String> {
        if self.marked.is_empty() {
            self.selected_row().map(PairRow::name).into_iter().collect()
        } else {
            self.marked.iter().cloned().collect()
        }
    }

    /// The row of `name` in `table`, as [`LraView::select`] finds it:
    /// `None` for `""`, an unknown name an error naming the nearest.
    pub fn resolve(table: &Table, name: &str) -> anyhow::Result<Option<usize>> {
        if name.trim().is_empty() {
            return Ok(None);
        }
        match table.find(name) {
            Ok(i) => Ok(Some(i)),
            Err(near) => anyhow::bail!(
                "no pair {name:?} in {}; nearest: {}",
                table.r.label(),
                near.join(", ")
            ),
        }
    }

    /// Select the pair `name`; an unknown name is an error naming the
    /// nearest. `""` selects none.
    pub fn select(&mut self, name: &str) -> anyhow::Result<()> {
        self.selected = Self::resolve(self.table(), name)?;
        Ok(())
    }

    /// The options of the table shown: what `pinto lra --only` runs with.
    pub fn options(&self) -> LraOptions {
        self.tables
            .get(self.at)
            .map(|t| t.options.clone())
            .unwrap_or_default()
    }

    /// The shown table's seed, read without its options copied.
    pub fn seed(&self) -> u64 {
        self.tables
            .get(self.at)
            .map_or_else(|| LraOptions::default().seed, |t| t.options.seed)
    }

    /// The options the shown table's receivers are read with here
    /// ([`TypeLook::options_of`]), copied once.
    pub fn drawn_options(&self) -> LraOptions {
        match self.tables.get(self.at) {
            Some(t) => self.look.options_of(&t.options),
            None => self.look.options_of(&LraOptions::default()),
        }
    }

    /// Read the cell types from `file` in place of the tables' own, or
    /// theirs again with `None` ([`TypeLook::with_cell_types`]).
    pub fn set_cell_types(&mut self, file: Option<String>) -> anyhow::Result<()> {
        self.look = self.look.clone().with_cell_types(file)?;
        Ok(())
    }

    /// The type pair `text` names (`"SENDER > RECEIVER"`) among the cell
    /// types of the receivers read with `options` (as read here), read
    /// first when they are not; `None` for `""`.
    pub fn type_pair(
        &mut self,
        base: &Base,
        options: &LraOptions,
        text: &str,
    ) -> anyhow::Result<Option<TypeFocus>> {
        if text.trim().is_empty() {
            return Ok(None);
        }
        if self.needs_receivers_for(options) {
            self.receivers = Some(Receivers::open(base, options)?);
        }
        let rx = self.receivers.as_ref().expect("read above");
        let names = rx
            .frame
            .cell_type_names()
            .ok_or_else(|| anyhow::anyhow!("type pair {text}: {NO_CELL_TYPES}"))?;
        let (s, r) = type_pair_named(names, text).ok_or_else(|| {
            anyhow::anyhow!(
                "type pair {text}: give SENDER > RECEIVER, each one of: {}",
                names.join(", ")
            )
        })?;
        Ok(Some((names[s as usize].clone(), names[r as usize].clone())))
    }

    /// The selected pair as drawn, with its links by cell type; why not
    /// when it has none.
    pub fn shown_types(&self) -> anyhow::Result<(&OnMap, &CellTypeLinks)> {
        anyhow::ensure!(
            !self.together,
            "links by cell type are one pair's: v (over MCP, together: false) draws it alone"
        );
        let on = self
            .shown()
            .ok_or_else(|| anyhow::anyhow!("no lra pair on the map"))?;
        let types = on
            .types
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("{NO_CELL_TYPES}"))?;
        Ok((on, types))
    }

    /// Where the drawn pair's cell types come from, as lra's log names it;
    /// `None` without them.
    pub fn cell_types_from(&self) -> Option<String> {
        self.shown()?.types.as_ref()?;
        let rx = self.receivers.as_ref()?;
        let from = rx.frame.cell_types_from()?;
        Some(match self.look.cell_types {
            Some(_) => format!("{from}, in place of the table's"),
            None => from.to_string(),
        })
    }

    fn key(row: &PairRow, options: &LraOptions) -> DrawnKey {
        (row.name(), row.threshold.to_bits(), options.clone())
    }

    /// The row of `table` the pair selected now is, by name.
    pub fn selection_in(&self, table: &Table) -> Option<usize> {
        table.find(&self.selected_row()?.name()).ok()
    }

    /// Whether drawing the selected pair reads the receivers first: none
    /// read yet, or read for a table made with other options.
    pub fn needs_receivers(&self) -> bool {
        self.needs_receivers_for(&self.drawn_options())
    }

    /// [`LraView::needs_receivers`] for receivers read with `options` (as
    /// read here, [`TypeLook::options_of`]).
    pub fn needs_receivers_for(&self, options: &LraOptions) -> bool {
        self.receivers
            .as_ref()
            .is_none_or(|rx| rx.options != *options)
    }

    /// The selected pair on the map, drawn now if it has not been; the
    /// receivers are read first when they have not been for the table's
    /// options (a pass over the run's data). `None` with no pair selected.
    pub fn on_map(&mut self, base: &Base, level: usize) -> anyhow::Result<Option<&OnMap>> {
        let Some(row) = self.selected_row().cloned() else {
            return Ok(None);
        };
        let look = self.look.clone();
        self.draw(base, &self.options(), &look, &row, level)?;
        Ok(self.drawn.last().map(|(_, on)| on))
    }

    /// Draw `row`, of a table made with `table`'s options, read as `look`
    /// says, when it is not among the last drawn, the receivers read first
    /// when they are not read for those options; it is the newest drawn
    /// after. Only what is read and drawn changes: [`LraView::shown`] finds
    /// it once its table is shown and `look` is the layer's.
    pub fn draw(
        &mut self,
        base: &Base,
        table: &LraOptions,
        look: &TypeLook,
        row: &PairRow,
        level: usize,
    ) -> anyhow::Result<()> {
        let options = look.options_of(table);
        let key = Self::key(row, &options);
        let at = self.drawn.iter().position(|(k, _)| *k == key);
        // the focus by its types' codes in the receivers each pair is read on
        let links_of =
            |names: Option<&[Box<str>]>| (level, focus_codes(look.focus.as_ref(), names));
        let fresh = at.is_none_or(|at| {
            let on = &self.drawn[at].1;
            on.links_of != links_of(on.types.as_ref().map(|t| t.names.as_slice()))
        });
        if fresh && self.needs_receivers_for(&options) {
            self.receivers = Some(Receivers::open(base, &options)?);
        }
        let rx = self.receivers.as_ref();
        let links_of = links_of(rx.and_then(|rx| rx.frame.cell_type_names()));
        let mut on = match at {
            // drawn on another level, or left to another type pair: those
            // links, the pair kept
            Some(at) if fresh => {
                let rx = rx.expect("read above");
                self.drawn[at].1.relink(base, rx, links_of)?;
                self.drawn.remove(at).1
            }
            Some(at) => self.drawn.remove(at).1,
            None => OnMap::new(base, rx.expect("read above"), row, links_of)?,
        };
        on.recolour(base.theme(), &self.colours);
        if self.drawn.len() >= DRAWN_KEPT {
            self.drawn.remove(0);
        }
        self.drawn.push((key, on));
        Ok(())
    }

    /// The selected pair's potential outcomes per receiver, drawn on level
    /// `level` and read first when they are not ([`LraView::draw_outcomes`]).
    pub fn read_outcomes(&mut self, base: &Base, level: usize) -> anyhow::Result<&OutcomeLayers> {
        let row = self
            .selected_row()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("no lra pair selected"))?;
        self.on_map(base, level)?;
        let table = self.options();
        self.draw_outcomes(base, &table, &row, || {})
    }

    /// The potential outcomes of `row`, the pair drawn last ([`LraView::draw`]),
    /// read when they are not (`before_fit` called first): lra's fits made
    /// again with its table's own options (`table`, never a viewer-only cell
    /// type file), at [`outcome_threshold`]. A pair whose fits failed once
    /// fails again without fitting.
    pub fn draw_outcomes(
        &mut self,
        base: &Base,
        table: &LraOptions,
        row: &PairRow,
        before_fit: impl FnOnce(),
    ) -> anyhow::Result<&OutcomeLayers> {
        // the receivers read already, when read as the table reads its own
        // (no viewer-only cell types; a region file is read here)
        let loaded = self
            .receivers
            .as_ref()
            .filter(|rx| rx.options == *table && table.region.is_none())
            .map(|rx| rx.frame.contacts());
        let (_, on) = self
            .drawn
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("no lra pair drawn"))?;
        anyhow::ensure!(
            on.ligand == row.ligand && on.receptor == row.receptor,
            "{} is not the pair drawn last",
            row.name()
        );
        on.ensure_outcomes(base, table, outcome_threshold(row), (loaded, before_fit))
    }

    /// Whether the selected pair, drawn, still has its potential outcomes
    /// to read.
    pub fn outcomes_to_read(&self) -> bool {
        self.shown().is_some_and(|on| !on.outcomes_tried())
    }

    /// The selected pair as drawn already, without drawing it.
    pub fn shown(&self) -> Option<&OnMap> {
        let key = Self::key(self.selected_row()?, &self.drawn_options());
        self.drawn.iter().find(|(k, _)| *k == key).map(|(_, on)| on)
    }

    /// Recolour every pair drawn for `theme`.
    pub fn retheme(&mut self, theme: Theme) {
        for (_, on) in &mut self.drawn {
            on.recolour(theme, &self.colours);
        }
        if let Some((_, t)) = self.together_drawn.as_mut() {
            t.retheme(theme);
        }
    }

    /// The pair map's colours asked for.
    pub fn colours(&self) -> ClassColours {
        self.colours
    }

    /// Draw the pair map's classes in `colours` from here on, in `theme`:
    /// those drawn already too.
    pub fn set_colours(&mut self, theme: Theme, colours: ClassColours) {
        self.colours = colours;
        self.retheme(theme);
    }

    /// Mark the pairs `names` names in the table shown.
    pub fn mark_names(&mut self, names: &[&str]) -> anyhow::Result<()> {
        for name in names {
            let i = Self::resolve(self.table(), name)?
                .ok_or_else(|| anyhow::anyhow!("a pair name, not \"\""))?;
            let name = self.table().rows[i].name();
            self.marked.insert(name);
        }
        Ok(())
    }

    /// The marked pairs of the table shown, in its order.
    pub fn marked_rows(&self) -> Vec<PairRow> {
        let rows = self.rows();
        rows.iter()
            .filter(|r| self.marked.contains(&r.name()))
            .cloned()
            .collect()
    }

    /// The key the marked pairs are drawn together under.
    fn together_key(&self) -> TogetherKey {
        let marked = self.rows().iter().filter_map(|r| {
            let name = r.name();
            self.marked
                .contains(&name)
                .then(|| (name, r.threshold.to_bits()))
        });
        (marked.collect(), self.drawn_options())
    }

    /// Draw the marked pairs together on level `level` when they are not
    /// drawn so already, the receivers read first when they are not; pairs
    /// read before on the same receivers are not read again.
    pub fn draw_together(&mut self, base: &Base, level: usize) -> anyhow::Result<()> {
        let key = self.together_key();
        let rx_now = self.receivers.as_ref().filter(|rx| rx.options == key.1);
        if let (Some((k, t)), Some(rx)) = (self.together_drawn.as_mut(), rx_now) {
            if *k == key {
                if t.level() != level {
                    t.relevel(base, rx, level)?;
                }
                return Ok(());
            }
        }
        if self.needs_receivers_for(&key.1) {
            self.receivers = Some(Receivers::open(base, &key.1)?);
            self.together_drawn = None;
        }
        let before = self.together_drawn.take().map(|(_, t)| t);
        let rx = self.receivers.as_ref().expect("read above");
        let t = Together::new(base, rx, &self.marked_rows(), level, before)?;
        self.together_drawn = Some((key, t));
        Ok(())
    }

    /// The marked pairs as drawn together already, without drawing them;
    /// `None` unless the map draws pairs together.
    pub fn together_shown(&self) -> Option<&Together> {
        let (key, t) = self.together_drawn.as_ref().filter(|_| self.together)?;
        (*key == self.together_key()).then_some(t)
    }

    /// Draw what the map shows: the marked pairs together, else the
    /// selected pair.
    pub fn draw_map(&mut self, base: &Base, level: usize) -> anyhow::Result<()> {
        if self.together {
            self.draw_together(base, level)
        } else {
            self.on_map(base, level).map(|_| ())
        }
    }

    /// The level, style and feature map the map draws, as drawn already:
    /// the marked pairs together, else the selected pair as `show` asks.
    pub fn map_drawn(
        &self,
        base: &Base,
        edges: bool,
        point: f32,
        look: FigureLook,
    ) -> Option<(&Level, Style<'static>, Option<&GeneMap>)> {
        if self.together {
            let (level, style) = self.together_shown()?.drawn(base, edges, point, look);
            return Some((level, style, None));
        }
        let shown = (self.show, self.filter.estimator);
        Some(self.shown()?.drawn(base, shown, edges, point, look))
    }

    /// The selected pair as a still's redraw command names it: its table,
    /// and `plot` of it.
    pub fn still_pair(&self, plot: PairPlot) -> Option<StillPair<'_>> {
        // the table shown, named even when it is the run's own default: the
        // view may hold one the run's manifest does not record
        let table = self.tables.get(self.at).map(|t| t.path.as_path());
        // the marked pairs together, as the map draws them, else the selected
        // pair; nothing while they are to be drawn together but are not
        let replaces_map = plot.replaces_map();
        let together = match self.together && !replaces_map {
            true => Some(self.together_shown()?),
            false => None,
        };
        let name = match together {
            Some(t) => t.names().join(","),
            None => self.selected_row()?.name(),
        };
        Some(StillPair {
            name,
            show: self.show,
            table,
            plot,
            cell_types: self.look.cell_types.as_deref(),
            // a type pair leaves one pair's links on the map: not on the
            // marked pairs together, nor on a plot drawn in the map's place
            type_pair: self
                .look
                .focus_label()
                .filter(|_| together.is_none() && !replaces_map),
            estimator: chart_fits::list_asked(self.filter.estimator),
            outcomes: None,
            figure: Default::default(),
            colours: self.colours,
        })
    }

    /// The selected pair's curve, ready to draw.
    pub fn curve(&self) -> Option<Curve> {
        let table = self.table();
        let i = self.selected?;
        let row = &table.rows[i];
        // by the estimate the list shows, its average over thresholds marked;
        // the doubly robust one where the table holds no other, said in the
        // title
        let chosen = self.filter.estimator;
        let (estimator, points) = table.curve_by(i, chosen);
        let mut title = format!(
            "{}:{}  threshold-response, {}",
            row.ligand,
            row.receptor,
            super::value_name(&estimator)
        );
        if estimator != chosen {
            title.push_str(&format!(
                "  (the table holds no {} curve)",
                super::value_name(&chosen)
            ));
        }
        if table.subset_fitted() {
            title.push_str("  (subset)");
        }
        Some(Curve {
            title,
            points,
            top: row.tau_top.is_finite().then_some(row.tau_top),
            // A table from before the average has no tau_top: its effect is
            // a point of the curve, not drawn again.
            average: row
                .tau_top
                .is_finite()
                .then_some(row.estimate(estimator).effect),
        })
    }

    /// What the selected pair's doubly robust response by dose
    /// ([`super::dose_plot`]) is fitted from: a panel for the table's own
    /// scope, then one per link community of `communities`, each fitted as
    /// `pinto lra --link-community` fits it (no region, the community's
    /// links alone). Read from the table at once; [`DoseRequest::fit`]
    /// refits the pair.
    pub fn dose_request(
        &self,
        manifest: &Path,
        scale: crate::lr_activity::ligand_effect::dose_response::DoseScale,
        opts: &crate::lr_activity::ligand_effect::dose_response::DoseOpts,
        show: super::dose_plot::DoseShow,
        communities: &[i64],
    ) -> anyhow::Result<DoseRequest> {
        let pair = self
            .selected_row()
            .ok_or_else(|| anyhow::anyhow!("no lra pair selected"))?
            .name();
        let own = self.drawn_options();
        let own_name = match own.link_community {
            Some(k) => Scope::community(k),
            None => Scope::whole_tissue(),
        };
        let mut scopes = vec![DoseScope {
            name: own_name,
            options: own.clone(),
        }];
        for &k in communities
            .iter()
            .filter(|&&k| Some(k) != own.link_community)
        {
            let mut options = own.clone();
            options.link_community = Some(k);
            options.region = None;
            scopes.push(DoseScope {
                name: Scope::community(k),
                options,
            });
        }
        Ok(DoseRequest {
            manifest: manifest.to_path_buf(),
            pair,
            scale,
            opts: opts.clone(),
            show,
            scopes,
        })
    }

    /// What the selected pair's response by dose group against the
    /// propensity ([`super::propensity_plot`]) is fitted from: two groups,
    /// a panel at each of the quantiles given, else at the thresholds the
    /// table's curve holds for it; more groups, one panel cut at the
    /// quantiles given, else where the response differs most. Read from
    /// the table at once; [`PropensityRequest::fit`] refits the pair.
    pub fn propensity_request(
        &self,
        manifest: &Path,
        quantiles: Option<&[f64]>,
        groups: usize,
        receiver_type: Option<&str>,
        mode: crate::lr_activity::ligand_effect::propensity_curves::PropensityCurveMode,
        opts: &crate::lr_activity::ligand_effect::propensity_curves::PropensityCurveOpts,
    ) -> anyhow::Result<PropensityRequest> {
        use crate::lr_activity::ligand_effect::potential_outcomes::{
            DoseCutoffs, ThresholdAt, SEARCH_GRID,
        };
        let i = self
            .selected
            .ok_or_else(|| anyhow::anyhow!("no lra pair selected"))?;
        let pair = self.table().rows[i].name();
        anyhow::ensure!(groups >= 2, "{groups} dose groups: give at least two");
        let cut = if groups > 2 {
            PropensityCut::Groups(match quantiles {
                Some(qs) => {
                    anyhow::ensure!(
                        qs.len() == groups - 1,
                        "{groups} dose groups take {} cutoff quantiles, not {}",
                        groups - 1,
                        qs.len()
                    );
                    DoseCutoffs::Quantiles(qs.to_vec())
                }
                None => DoseCutoffs::Search {
                    groups,
                    grid: SEARCH_GRID.to_vec(),
                },
            })
        } else {
            PropensityCut::Thresholds(match quantiles {
                Some(qs) => {
                    for &q in qs {
                        anyhow::ensure!(
                            (0.0..1.0).contains(&q),
                            "quantile {q}: give quantiles in [0, 1)"
                        );
                    }
                    qs.iter().map(|&q| ThresholdAt::Quantile(q)).collect()
                }
                None => {
                    let (_, points) = self.table().curve_by(i, Estimator::Outcome);
                    let mut taus: Vec<f64> = points
                        .iter()
                        .map(|p| p.tau)
                        .filter(|t| t.is_finite())
                        .collect();
                    taus.sort_by(f64::total_cmp);
                    taus.dedup();
                    match taus.is_empty() {
                        true => vec![ThresholdAt::Own],
                        false => taus.into_iter().map(ThresholdAt::Tau).collect(),
                    }
                }
            })
        };
        Ok(PropensityRequest {
            manifest: manifest.to_path_buf(),
            pair,
            options: self.drawn_options(),
            cut,
            receiver_type: receiver_type.map(String::from),
            mode,
            opts: opts.clone(),
        })
    }

    /// Mark or unmark `name` for a `--only` run; whether it is marked now.
    pub fn toggle_mark(&mut self, name: String) -> bool {
        if self.marked.remove(&name) {
            false
        } else {
            self.marked.insert(name);
            true
        }
    }
}

/// The exposure threshold a pair's potential outcomes are drawn at: the one
/// lra's average over thresholds leans on most (`tau_top`), else the
/// pair's own (`exposure_threshold`).
fn outcome_threshold(row: &PairRow) -> f64 {
    if row.tau_top.is_finite() {
        row.tau_top
    } else {
        row.threshold
    }
}
