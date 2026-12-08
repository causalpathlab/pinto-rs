//! The lra layer in the terminal (`I`): the run's ligand-receptor pairs
//! (`pinto lra`) listed in the panel, searched by gene and sorted, the selected pair on the map (senders, and receivers exposed or
//! not and receptor-competent or not, or the exposure itself), its
//! threshold–response curve under the map, and `pinto lra --only` on the
//! pairs marked or the one selected, run in the background as `pinto run`
//! runs a fit, its bar in the panel; its
//! table opens in the layer when it is done. A run without a table is
//! offered a full `pinto lra`.

use super::super::dose_plot::{self, DosePanel, DosePlot};
use super::super::gene::GeneMap;
use super::super::lra::chart_fits::{DoseRequest, DoseScope, PropensityRequest};
use super::super::lra::{
    change, lra_command, lra_table, probability_text, type_heat, Filter, LraView, PairShow,
    TableRef, TypeFocus, MOST_PAIRS,
};
use super::super::propensity_plot::{self, PropensityPlot};
use super::super::render::Style;
use super::super::sheet::Figure;
use super::super::{curve, Level, StillPair};
use super::{rgb, App, Pick};
use crate::lr_activity::ligand_effect::dose_response::DoseOpts;
use crate::lr_activity::ligand_effect::output::{percent_short, strip_zeros, CONTROLS};
use crate::lr_activity::ligand_effect::propensity_curves::{
    PropensityCurveMode, PropensityCurveOpts,
};
use crate::run::tui::{JobQueue, JobState, QueuedJob};
use crate::tui::style;
use crate::util::cli::next_value;
use legume_tui::save::Field;
use legume_tui::RUN_KEY;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::style::Style as TStyle;
use ratatui::text::{Line, Span};
use ratatui::DefaultTerminal;
use std::path::{Path, PathBuf};

mod panel;

pub const LRA_HELP: &[&str] = &[
    " ↑ ↓ pair  o sort  / genes",
    " space/m mark  M mark all shown",
    " ctrl+r run lra --only: marked or this pair",
    " T next table  X stop",
    " e map: classes, exposure, outcomes",
    " d estimate: dr, outcome, ipw",
    " c under the map: curve, types, by",
    "   propensity, by dose, none; C back",
    " + - dose groups (by propensity; z/Z zoom)",
    " S scale, a link communities (by dose)",
    " y links of the next type pair",
    " v the marked pairs together, or one",
    " s save  z/Z zoom  ? all keys",
    " I or Esc leave the pairs",
];

/// How the status begins while a chart fits.
const FITTING: &str = "fitting the response";

/// Responses by propensity kept fitted: stepping back to one drawn before
/// draws it at once.
pub(super) const CHARTS_KEPT: usize = 8;

/// Panels of responses by dose kept fitted, a few pairs' worth of scopes.
pub(super) const PANELS_KEPT: usize = 64;

/// What a response by propensity was fitted for: another pair, table or
/// number of groups is fitted again.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PropensityKey {
    pub(super) pair: String,
    /// The table drawn: two tables made with the same options draw at
    /// their own thresholds.
    pub(super) table: PathBuf,
    pub(super) options: crate::util::metadata::LraOptions,
    pub(super) groups: u8,
}

/// The chart fitted on demand asked for under the map: what its fit
/// waits on before it starts.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum ChartAsked {
    Propensity(Box<PropensityKey>),
    Dose(Vec<DoseScopeKey>),
}

/// What one panel of a response by dose was fitted for: its pair, the
/// scale, and its scope (the options it was fitted with).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DoseScopeKey {
    pair: String,
    scale: super::super::args::DoseScaleShown,
    estimator: crate::lr_activity::ligand_effect::output::Estimator,
    scope: DoseScope,
}

/// A chart fitted on demand, as far as it is: drawn, why it is not (its
/// fit failed or stopped), or what it waits for (its fit, or another's).
enum ChartNow<T> {
    Drawn(T),
    Unfit(String),
    Fitting(String),
}

/// What the export says of a chart it does not save, and why.
fn not_saved(why: &str) -> String {
    format!("; the chart is not saved: {why}")
}

/// What a key that toggles a layer of the response by dose does next.
fn hides(shown: bool) -> &'static str {
    if shown {
        "hides"
    } else {
        "shows"
    }
}

/// What the layer draws under the map: `c` steps from nothing through the
/// curve, the links by type and the responses by propensity and by dose
/// (fitted on demand, so last), then back to nothing; `C` steps back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Below {
    #[default]
    Nothing,
    /// The selected pair's threshold-response curve.
    Curve,
    /// Its links by cell type, as a heatmap.
    Types,
    /// Its response by dose group against the propensity, fitted again on
    /// demand; `+` and `-` its dose groups.
    Propensity,
    /// Its response by dose (the list's estimate, doubly robust at its
    /// default), fitted again on demand; `S` its
    /// scale, `a` a panel per link community.
    Dose,
}

/// A `pinto lra` the layer started, as `pinto run` runs a fit: its
/// script beside the run, its log followed.
pub struct LraJob {
    queue: JobQueue,
    /// The table it writes.
    table: PathBuf,
    /// What it is, for the status line.
    what: String,
}

impl LraJob {
    /// Stop it, and wait until it has ended.
    pub fn stop(self) {
        let _ = self.queue.finish();
    }
}

/// Lines of a pair's reasons the panel gives, the last marked when cut.
const WHY_LINES: usize = 5;

/// An exposure threshold at three decimals, trailing zeros dropped: `0`,
/// `0.004`, `6.03`.
fn tau_text(t: f64) -> String {
    strip_zeros(&format!("{t:.3}")).to_string()
}

/// Columns of a table's label in a status line or the panel's header.
const LABEL_WIDTH: usize = 32;

impl App<'_> {
    // * Opening

    /// `I`: open or leave the layer. Opened the first time, the run's
    /// tables are read.
    pub(super) fn toggle_lra(
        &mut self,
        terminal: Option<&mut DefaultTerminal>,
    ) -> anyhow::Result<()> {
        if self.lra_on {
            self.leave_lra();
            return Ok(());
        }
        self.leave_relabel();
        if self.lra.is_none() {
            let tables = self.base.run.tables();
            if !tables.is_empty() {
                self.busy(terminal, "reading the lra table ...".into())?;
            }
            match self.new_lra_view(tables) {
                Ok(v) => self.lra = v,
                Err(e) => {
                    self.fail(format!("{e:#}"));
                    return Ok(());
                }
            }
        }
        self.lra_on = true;
        self.status = match &self.lra {
            Some(v) => format!(
                "{}: ↑ ↓ choose a pair",
                style::middle(&v.tables[v.at].label(), LABEL_WIDTH)
            ),
            None => format!("no lra table for this run: {RUN_KEY} runs pinto lra on it"),
        };
        self.pair_pending = self.lra.as_ref().is_some_and(|v| v.selected.is_some());
        self.need_map = true;
        Ok(())
    }

    /// The layer closed and its pairs dropped, read again when `I` opens
    /// it: they were drawn on another base's cells. A `pinto lra` running
    /// goes on.
    pub(super) fn forget_lra(&mut self) {
        self.lra = None;
        self.lra_on = false;
        self.lra_cursor = 0;
        self.lra_below = Below::Nothing;
        self.forget_lra_charts();
        // another run: its link communities are its own
        self.lra_dose_communities = None;
        self.lra_dose_communities_on = false;
        self.lra_search = None;
        self.pair_pending = false;
    }

    /// What the charts fitted on demand kept goes, a failure too: the
    /// tables or cell types they were fitted from may have changed. A fit
    /// in flight runs on, its answers dropped. The run's link communities,
    /// read once for the run, stay.
    pub(super) fn forget_lra_charts(&mut self) {
        self.lra_propensity_charts.forget();
        self.lra_dose_panels.forget();
        self.lra_chart_said = None;
        self.lra_chart_asked.clear();
    }

    /// `I` or Esc: the layer closed, what its charts kept and the fit
    /// running kept for when it opens again (nothing they were fitted
    /// from changed).
    fn leave_lra(&mut self) {
        self.lra_on = false;
        self.lra_search = None;
        // said again when the layer opens over the chart
        self.lra_chart_said = None;
        self.need_map = true;
        self.status = "pairs left: I opens them again".into();
    }

    // * Keys

    /// A key while the layer is open; false for the viewer's own, and
    /// for Ctrl or Alt with a key (Ctrl+C quits, as everywhere), but in
    /// the search field, which edits with them, and Ctrl+R, which runs lra.
    pub(super) fn lra_key(
        &mut self,
        key: KeyEvent,
        terminal: Option<&mut DefaultTerminal>,
    ) -> anyhow::Result<bool> {
        let chord = key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        if chord && key.code == KeyCode::Char('c') {
            return Ok(false);
        }
        // The suite's run key, as in `pinto run`: Ctrl+R runs lra.
        if legume_tui::is_run_key(&key) && self.lra_search.is_none() {
            self.start_lra();
            return Ok(true);
        }
        if let Some(mut field) = self.lra_search.take() {
            match key.code {
                KeyCode::Esc => self.set_search(String::new()),
                KeyCode::Enter => self.set_search(field.text.clone()),
                _ => {
                    if field.key(key) {
                        let text = field.text.clone();
                        self.lra_search = Some(field);
                        self.set_search(text);
                    } else {
                        self.lra_search = Some(field);
                    }
                }
            }
            return Ok(true);
        }
        if chord {
            return Ok(false);
        }
        if let Some(by) = legume_tui::keys::list_delta(&key, false).filter(|_| self.lra.is_some()) {
            self.move_cursor(by);
            return Ok(true);
        }
        match key.code {
            KeyCode::Char('I') | KeyCode::Esc => self.leave_lra(),
            KeyCode::Char('X') if self.lra_job.is_some() => self.stop_lra(),
            _ if self.lra.is_none() => return Ok(false),
            KeyCode::Char(' ' | 'm') => self.mark_pair(),
            KeyCode::Char('M') => self.mark_shown(),
            KeyCode::Char('o') => {
                let sort = self.change_filter(|f| f.sort = next_value(&f.sort)).sort;
                self.status = format!("sorted by {}", sort.name());
            }
            KeyCode::Char('d') => {
                let shown = self.change_filter(|f| f.estimator = next_value(&f.estimator));
                // an outcome layer drawn is the estimate's own
                self.need_map = true;
                let chosen = super::super::value_name(&shown.estimator);
                let show = self.lra.as_ref().map(|v| v.show);
                self.status = match show.and_then(|s| s.read_by(shown.estimator)) {
                    // the individual effect is the outcome model's alone
                    Some(drawn) if drawn != shown.estimator => format!(
                        "the {chosen} estimate shown and sorted by; the map stays the \
                         outcome model's individual effect"
                    ),
                    _ => format!("the {chosen} estimate shown and sorted by"),
                };
            }
            KeyCode::Char('/') => {
                let now = self.lra.as_ref().map(|v| v.filter().search.clone());
                self.lra_search = Some(Field::new(now.unwrap_or_default()));
            }
            KeyCode::Char('T') => self.next_table(terminal)?,
            KeyCode::Char('e') => {
                let v = self.lra.as_mut().expect("checked");
                v.show = next_value(&v.show);
                self.status = format!("{}  (e: next)", v.show.describe());
                // the potential outcomes are read with the pair's next draw
                if v.show.needs_outcomes() {
                    self.pair_pending = true;
                }
                self.need_map = true;
            }
            KeyCode::Char(c @ ('c' | 'C'))
                if c == 'c' || (self.chart_keys_free() && self.lra_chart_drawn_below()) =>
            {
                // one key for what is under the map: the drawn charts first,
                // then the two fitted on demand; C steps back while a chart
                // is drawn under the map (else it is the viewer's own C)
                const ORDER: [Below; 5] = [
                    Below::Nothing,
                    Below::Curve,
                    Below::Types,
                    Below::Propensity,
                    Below::Dose,
                ];
                let at = ORDER.iter().position(|&b| b == self.lra_below).unwrap_or(0);
                let step = if c == 'c' { 1 } else { ORDER.len() - 1 };
                self.lra_below = ORDER[(at + step) % ORDER.len()];
                self.status = self.below_status();
                self.need_map = true;
            }
            KeyCode::Char(c @ ('+' | '=' | '-' | '_')) if self.chart_keys(Below::Propensity) => {
                // dose groups, 2 to 6 as --propensity-groups takes
                let g = self.lra_propensity_groups;
                self.lra_propensity_groups = if matches!(c, '-' | '_') {
                    g.max(3) - 1
                } else {
                    (g + 1).min(6)
                };
                self.status = self.below_status();
                self.need_map = true;
            }
            KeyCode::Char(c @ ('S' | 'h' | 'O' | 'Y')) if self.chart_keys(Below::Dose) => {
                // S refits the pair; the others draw again from the fit kept
                let show = &mut self.lra_dose_show;
                match c {
                    'S' => self.lra_dose_scale = next_value(&self.lra_dose_scale),
                    'h' => show.unadjusted = !show.unadjusted,
                    'O' => show.zero = !show.zero,
                    _ => show.y_scale = next_value(&show.y_scale),
                }
                self.status = self.below_status();
                self.need_map = true;
            }
            KeyCode::Char('a') if self.chart_keys(Below::Dose) => self.toggle_dose_communities(),
            KeyCode::Char('y') => self.next_type_pair(),
            KeyCode::Char('v') => self.toggle_together(),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `a` by dose: a panel per link community the run records besides the
    /// table's own; again, the table's alone. It turns on what is not drawn
    /// (as the status shows it) and off what is; the communities are read
    /// the first time they are asked for, once for the run.
    fn toggle_dose_communities(&mut self) {
        self.lra_dose_communities_on = !self.dose_communities_drawn();
        if self.lra_dose_communities_on && self.lra_dose_communities.is_none() {
            let read = super::super::still::link_communities(Some("all"), &self.base.run.manifest);
            match communities_to_draw(read) {
                Ok(communities) => self.lra_dose_communities = Some(communities),
                Err(why) => {
                    // none to draw: `a` stays off
                    self.lra_dose_communities_on = false;
                    self.status = format!("no link communities to draw: {why}");
                    return;
                }
            }
        }
        self.status = self.below_status();
        self.need_map = true;
    }

    /// Whether the response by dose draws a panel per link community: asked
    /// for (`a`), and the run has some to draw.
    fn dose_communities_drawn(&self) -> bool {
        self.lra_dose_communities_on && self.lra_dose_communities.is_some()
    }

    /// What the status says of what is under the map, and the keys it
    /// takes.
    pub(super) fn below_status(&self) -> String {
        match self.lra_below {
            Below::Curve => {
                "threshold-response curve under the map: c for links by cell type, C back".into()
            }
            Below::Types if self.lra_chart_shows() => {
                "links by cell type under the map, receiver (rows) by sender: c for the \
                 response by propensity, C back"
                    .into()
            }
            Below::Types => format!(
                "{}; c for the response by propensity, C back",
                super::super::lra::NO_CELL_TYPES
            ),
            Below::Propensity => format!(
                "response by propensity in {} dose groups, the pair fitted again at each \
                 threshold: + - dose groups (z/Z zoom the map), c for the response by \
                 dose, C back",
                self.lra_propensity_groups
            ),
            Below::Dose => format!(
                "response by dose on a {} scale{}, response axis {}, the pair fitted again: S \
                 scale, a {}, h {} the unadjusted curve, O {} the point with no dose, Y the \
                 response axis, c hides it, C back",
                super::super::value_name(&self.lra_dose_scale),
                if self.dose_communities_drawn() {
                    " in every link community"
                } else {
                    ""
                },
                super::super::value_name(&self.lra_dose_show.y_scale),
                if self.dose_communities_drawn() {
                    "the table's scope alone"
                } else {
                    "every link community"
                },
                hides(self.lra_dose_show.unadjusted),
                hides(self.lra_dose_show.zero),
            ),
            Below::Nothing => String::new(),
        }
    }

    /// Whether a chart's own keys are its: `chart` is under the map and
    /// they shadow no other's ([`App::chart_keys_free`]).
    fn chart_keys(&self, chart: Below) -> bool {
        self.lra_below == chart && self.chart_keys_free() && self.lra_chart_drawn_below()
    }

    /// Whether the keys of the chart under the map shadow none of the
    /// batch grid's, a relabel's or the heatmap's.
    fn chart_keys_free(&self) -> bool {
        !self.grid_shows() && self.relabel.is_none() && self.view == super::plots::View::Map
    }

    /// The layer on `tables`, its cell types `--lra-cell-types`' when given.
    fn new_lra_view(&self, tables: Vec<TableRef>) -> anyhow::Result<Option<LraView>> {
        let Some(mut v) = LraView::new(tables)? else {
            return Ok(None);
        };
        v.set_cell_types(self.args.lra_cell_types.clone())?;
        v.set_colours(
            self.base.theme(),
            self.args.pair_colours.unwrap_or_default(),
        );
        let run = &self.base.run;
        v.simulate_by_group = super::super::lra::simulate_by_group(&run.manifest, &run.meta);
        Ok(Some(v))
    }

    /// `y`: the pair's links left to the next type pair carrying any of
    /// its exposure, largest share first; after the last, every link again.
    fn next_type_pair(&mut self) {
        let v = self.lra.as_mut().expect("checked");
        let types = match v.shown_types() {
            Ok((_, types)) => types,
            Err(e) => {
                self.status = e.to_string();
                return;
            }
        };
        let order: Vec<TypeFocus> = types
            .cells
            .iter()
            .filter(|c| c.active > 0)
            .map(|c| types.names_of(c))
            .collect();
        let at = v
            .look
            .focus
            .as_ref()
            .and_then(|f| order.iter().position(|p| p == f));
        v.look.focus = match at {
            None => order.first().cloned(),
            Some(i) => order.get(i + 1).cloned(),
        };
        self.status = match v.look.focus_label() {
            Some(l) => format!("links drawn: {l} (y: next)"),
            None => "links drawn: every type pair".into(),
        };
        self.pair_pending = true;
        self.need_map = true;
    }

    /// Change the list's filter with `change`, the cursor kept; the
    /// filter now.
    fn change_filter(&mut self, change: impl FnOnce(&mut Filter)) -> Filter {
        let Some(v) = self.lra.as_mut() else {
            return Filter::default();
        };
        let mut f = v.filter().clone();
        change(&mut f);
        v.set_filter(f.clone());
        self.keep_cursor();
        f
    }

    fn set_search(&mut self, text: String) {
        self.change_filter(|f| f.search = text.trim().to_string());
        if let Some(v) = self.lra.as_ref() {
            self.status = format!("{} pairs", v.visible().len());
        }
    }

    /// After the list changed: the cursor on the selected pair when it is
    /// still shown, else within the list.
    fn keep_cursor(&mut self) {
        let Some(v) = self.lra.as_ref() else { return };
        let shown = v.visible();
        self.lra_cursor = v
            .selected
            .and_then(|s| shown.iter().position(|&i| i == s))
            .unwrap_or_else(|| self.lra_cursor.min(shown.len().saturating_sub(1)));
        self.need_panel = true;
    }

    fn move_cursor(&mut self, by: isize) {
        let Some(v) = self.lra.as_ref() else { return };
        let n = v.visible().len();
        if n == 0 {
            self.status = "no pair matches: / genes".into();
            return;
        }
        let at = if v.selected.is_some() {
            (self.lra_cursor as isize).saturating_add(by)
        } else {
            0
        };
        self.pick_pair(at.clamp(0, n as isize - 1) as usize);
    }

    /// Select the pair at `at` among those shown; it is drawn with the map
    /// ([`App::draw_pending_pair`]).
    pub(super) fn pick_pair(&mut self, at: usize) {
        let Some(v) = self.lra.as_mut() else { return };
        let Some(&i) = v.visible().get(at) else {
            return;
        };
        self.lra_cursor = at;
        v.selected = Some(i);
        self.pair_pending = true;
        self.need_map = true;
    }

    /// Draw the pair selected since the map was last drawn, once.
    pub(super) fn draw_pending_pair(&mut self, terminal: Option<&mut DefaultTerminal>) {
        if std::mem::take(&mut self.pair_pending) && self.lra_on {
            self.draw_pair(terminal);
        }
    }

    /// Draw the selected pair, reading the run's receivers first when they
    /// are not read yet.
    pub(super) fn draw_pair(&mut self, mut terminal: Option<&mut DefaultTerminal>) {
        let first = self.lra.as_ref().is_some_and(LraView::needs_receivers);
        if first {
            let _ = self.busy(
                terminal.as_deref_mut(),
                "reading the run's receivers as lra saw them ...".into(),
            );
        }
        let (base, level) = (self.base, self.cur);
        let Some(v) = self.lra.as_mut() else { return };
        self.need_map = true;
        match v.draw_map(base, level) {
            // drawn together, the marks still to make: said, not a popup
            Err(e) if v.together => self.status = format!("{e:#}"),
            Err(e) => self.fail(format!("cannot draw the pair: {e:#}")),
            Ok(()) if v.together || !v.show.needs_outcomes() => {}
            // a potential outcome shown: the pair's fits made again, once;
            // where they cannot be, its classes are drawn and the reason said
            Ok(()) => {
                if v.outcomes_to_read() {
                    let _ = self.busy(
                        terminal,
                        "fitting the pair's outcome and propensity models again ...".into(),
                    );
                }
                let v = self.lra.as_mut().expect("drawn above");
                if let Err(e) = v.read_outcomes(base, level) {
                    self.status = format!("classes drawn: {e:#}");
                }
            }
        }
    }

    /// Space or `m`: mark or unmark the pair under the cursor; marked,
    /// the next pair is selected, so presses mark successive pairs.
    pub(super) fn mark_pair(&mut self) {
        let Some(v) = self.lra.as_mut() else { return };
        let at = self.lra_cursor;
        let Some(&i) = v.visible().get(at) else {
            return;
        };
        let name = v.rows()[i].name();
        let on = v.toggle_mark(name.clone());
        let (n, shown) = (v.marked.len(), v.visible().len());
        if on {
            self.pick_pair((at + 1).min(shown - 1));
        }
        self.status = format!(
            "{name} {}; {n} marked: {RUN_KEY} runs pinto lra --only on them",
            if on { "marked" } else { "unmarked" }
        );
        self.marks_changed();
    }

    /// After the marks changed: the panel, and the map when it draws the
    /// marked pairs together.
    fn marks_changed(&mut self) {
        self.need_panel = true;
        if self.lra.as_ref().is_some_and(|v| v.together) {
            self.pair_pending = true;
            self.need_map = true;
        }
    }

    /// `M`: mark every pair the filter shows, or, all marked already, unmark
    /// them: a gene's pairs in one key.
    fn mark_shown(&mut self) {
        let Some(v) = self.lra.as_mut() else { return };
        let names = v.shown_names();
        let on = names.iter().any(|name| !v.marked.contains(name));
        for name in &names {
            if on {
                v.marked.insert(name.clone());
            } else {
                v.marked.remove(name);
            }
        }
        let n = v.marked.len();
        self.status = format!(
            "{} {} pairs; {n} marked: {RUN_KEY} runs pinto lra --only on them",
            if on { "marked" } else { "unmarked" },
            names.len()
        );
        self.marks_changed();
    }

    /// `v`: the marked pairs together on the map, each link in the colour of
    /// the pair it carries most of; again, the selected pair alone.
    fn toggle_together(&mut self) {
        let v = self.lra.as_mut().expect("checked");
        v.together = !v.together;
        self.status = if v.together {
            format!(
                "the {} marked pairs together (at most {MOST_PAIRS}): v for one",
                v.marked_rows().len()
            )
        } else {
            "the selected pair".into()
        };
        self.pair_pending = true;
        self.need_map = true;
    }

    /// `T`: the next table, the full one and each subset in turn.
    fn next_table(&mut self, terminal: Option<&mut DefaultTerminal>) -> anyhow::Result<()> {
        let Some(v) = self.lra.as_mut() else {
            return Ok(());
        };
        if v.tables.len() < 2 {
            self.status =
                format!("this run has one lra table: {RUN_KEY} runs a subset of the marked pairs");
            return Ok(());
        }
        let next = (v.at + 1) % v.tables.len();
        let label = style::middle(&v.tables[next].label(), LABEL_WIDTH);
        self.busy(terminal, format!("reading {label} ..."))?;
        let v = self.lra.as_mut().expect("checked");
        match v.load(next) {
            Ok(()) => self.status = label,
            Err(e) => self.fail(format!("{e:#}")),
        }
        // The pair kept is drawn as the new table has it.
        self.pair_pending = self.lra.as_ref().is_some_and(|v| v.selected.is_some());
        self.keep_cursor();
        self.need_map = true;
        Ok(())
    }

    // * Drawing

    /// The lra pair as the map draws it, when the layer is open and its
    /// pair drawn.
    pub(super) fn lra_drawn(&self) -> Option<(&Level, Style<'static>, Option<&GeneMap>)> {
        let v = self.lra.as_ref().filter(|_| self.lra_on)?;
        v.map_drawn(self.base, self.edges, self.point, self.look)
    }

    /// Whether a chart of the selected pair is under the map: its curve,
    /// its responses by propensity or by dose, or its links by cell type
    /// (once drawn with cell types to show).
    pub(super) fn lra_chart_shows(&self) -> bool {
        let Some(v) = self
            .lra
            .as_ref()
            .filter(|v| self.lra_on && v.selected.is_some())
        else {
            return false;
        };
        match self.lra_below {
            Below::Nothing => false,
            Below::Curve | Below::Propensity | Below::Dose => true,
            // only once the pair is drawn with cell types to show
            Below::Types => v.shown_types().is_ok(),
        }
    }

    /// The file name's ending for the chart under the map.
    pub(super) fn lra_chart_suffix(&self) -> &'static str {
        match self.lra_below {
            Below::Types => "types",
            Below::Propensity => "propensity",
            Below::Dose => "dose",
            _ => "curve",
        }
    }

    /// The selected pair's response by propensity as far as it is fitted:
    /// asked for the first time for this pair, table and number of groups,
    /// it fits off the screen's thread once it has stayed under the map a
    /// moment and no other chart fits.
    fn propensity_chart(&mut self) -> Option<ChartNow<&PropensityPlot>> {
        // a chart kept is drawn only as fitted on the newest round
        self.check_newest_round();
        let key = self.propensity_key()?;
        if self.lra_propensity_charts.get(&key).is_none() {
            let what = format!("the response by propensity of {}", key.pair);
            let fitting = format!(
                "{FITTING} by propensity of {} in {} dose groups ...",
                key.pair, key.groups
            );
            let missing = self
                .lra_propensity_charts
                .missing(std::slice::from_ref(&key));
            if missing.is_empty() {
                return Some(ChartNow::Fitting(fitting));
            }
            if let Some(waits) =
                self.chart_waits(ChartAsked::Propensity(Box::new(key.clone())), &what)
            {
                return Some(ChartNow::Fitting(waits));
            }
            let request = match self.propensity_request(key.groups)? {
                Ok(r) => r,
                Err(e) => return Some(ChartNow::Unfit(e)),
            };
            self.lra_propensity_charts.start(missing, &what, move || {
                vec![request.fit().map_err(|e| format!("{e:#}"))]
            });
            return Some(ChartNow::Fitting(fitting));
        }
        Some(match self.lra_propensity_charts.get(&key)? {
            Ok(plot) => ChartNow::Drawn(plot),
            Err(e) => ChartNow::Unfit(e.clone()),
        })
    }

    /// Why the chart `asked` for, `what` it is, does not start fitting
    /// now: it has not stayed under the map long enough, or another chart
    /// fits (one at a time, of either kind); `None` when it may start.
    fn chart_waits(&mut self, asked: ChartAsked, what: &str) -> Option<String> {
        let now = self.chart_now();
        if !self.lra_chart_asked.due(asked, now) {
            return Some(format!("{what}: fitting once it stays shown ..."));
        }
        if let Some(running) = self
            .lra_propensity_charts
            .fitting()
            .or(self.lra_dose_panels.fitting())
        {
            return Some(format!("{what} waits for the fit of {running} ..."));
        }
        // a job from before the tables changed runs to its end
        (self.lra_propensity_charts.busy() || self.lra_dose_panels.busy())
            .then(|| format!("{what} waits for an earlier fit to end ..."))
    }

    /// The charts kept let go when the newest lupin round on disk is not
    /// the one last seen: a refit reads that round's cell types when the
    /// table has none of its own, whoever wrote it (lupin here, an agent,
    /// anyone). The first look only notes it; the rounds the viewer steps
    /// through are not this one's to change.
    pub(super) fn check_newest_round(&mut self) {
        // the rounds are read only when their files changed: a cheap
        // listing, exact whatever the file system's time resolution
        let manifest = &self.base.run.manifest;
        let files = crate::util::lupin_rounds::round_files(manifest);
        if self.lra_round_seen.is_some() && self.lra_round_files.as_ref() == Some(&files) {
            return;
        }
        self.lra_round_files = Some(files);
        let newest = crate::lr_activity::input::newest_round(manifest);
        let changed = self
            .lra_round_seen
            .as_ref()
            .is_some_and(|seen| match (seen, &newest) {
                (Some(a), Some(b)) => !super::super::lupin::same_file(a, b),
                (a, b) => a.is_some() != b.is_some(),
            });
        self.lra_round_seen = Some(newest);
        if changed {
            self.forget_lra_charts();
            self.need_map = true;
        }
    }

    /// The time the charts' dwell reads.
    fn chart_now(&self) -> std::time::Instant {
        self.lra_fixed_now.unwrap_or_else(std::time::Instant::now)
    }

    /// The selected pair's response by propensity in `groups` dose groups,
    /// as the screen asks it; why it cannot be.
    fn propensity_request(&self, groups: u8) -> Option<Result<PropensityRequest, String>> {
        let v = self.lra.as_ref()?;
        let opts = PropensityCurveOpts {
            seed: v.seed(),
            ..Default::default()
        };
        Some(
            v.propensity_request(
                &self.base.run.manifest,
                None,
                usize::from(groups),
                None,
                PropensityCurveMode::Aipw,
                &opts,
            )
            .map_err(|e| format!("{e:#}")),
        )
    }

    /// What the selected pair's response by propensity is fitted for now.
    pub(super) fn propensity_key(&self) -> Option<PropensityKey> {
        let v = self.lra.as_ref()?;
        Some(PropensityKey {
            pair: v.selected_row()?.name(),
            table: v.tables[v.at].path.clone(),
            options: v.drawn_options(),
            groups: self.lra_propensity_groups,
        })
    }

    /// The selected pair's response by dose as far as it is fitted: its
    /// panels kept by scope, and the scopes it lacks fitted together off
    /// the screen's thread once it has stayed under the map a moment and
    /// no other chart fits, so another scale or set of link communities
    /// fits only the panels it lacks: drawn, or what it waits for (a
    /// panel's failure is drawn in its panel).
    fn dose_chart(&mut self) -> Option<ChartNow<DosePlot>> {
        // a chart kept is drawn only as fitted on the newest round
        self.check_newest_round();
        let request = self.dose_request()?;
        let keys = self.dose_keys(&request);
        let panels: Vec<Option<DosePanel>> = keys
            .iter()
            .map(|k| {
                self.lra_dose_panels.get(k).map(|answer| match answer {
                    Ok(panel) => panel.clone(),
                    Err(why) => DosePanel {
                        scope: k.scope.name.clone(),
                        curve: Err(why.clone()),
                    },
                })
            })
            .collect();
        let (fitted, all) = (panels.iter().flatten().count(), panels.len());
        if fitted == all {
            return Some(ChartNow::Drawn(
                request.plot(panels.into_iter().flatten().collect()),
            ));
        }
        let fitting = format!(
            "{FITTING} by dose of {}: {fitted} of {all} panels fitted ...",
            request.pair
        );
        let missing = self.lra_dose_panels.missing(&keys);
        if missing.is_empty() {
            return Some(ChartNow::Fitting(fitting));
        }
        let what = format!("the response by dose of {}", request.pair);
        if let Some(waits) = self.chart_waits(ChartAsked::Dose(keys), &what) {
            return Some(ChartNow::Fitting(waits));
        }
        // the request fits only the scopes missing, in their order
        let mut batch = request;
        batch
            .scopes
            .retain(|scope| missing.iter().any(|k| k.scope == *scope));
        self.lra_dose_panels.start(missing, &what, move || {
            batch.fit().panels.into_iter().map(Ok).collect()
        });
        Some(ChartNow::Fitting(fitting))
    }

    /// The selected pair's response by dose as asked now: its scale and
    /// the link communities `a` read; none with no pair selected.
    fn dose_request(&self) -> Option<DoseRequest> {
        let v = self.lra.as_ref()?;
        v.selected_row()?;
        let opts = DoseOpts {
            seed: v.seed(),
            estimator: {
                use super::super::lra::chart_fits::{dose_estimate, list_asked};
                dose_estimate(list_asked(v.filter().estimator))
            },
            ..Default::default()
        };
        let communities = match self.dose_communities_drawn() {
            true => self.lra_dose_communities.as_deref().unwrap_or_default(),
            false => &[],
        };
        v.dose_request(
            &self.base.run.manifest,
            self.lra_dose_scale.scale(),
            &opts,
            self.lra_dose_show,
            communities,
        )
        .ok()
    }

    /// The keys of `request`'s panels, one per scope in order.
    fn dose_keys(&self, request: &DoseRequest) -> Vec<DoseScopeKey> {
        request
            .scopes
            .iter()
            .map(|scope| DoseScopeKey {
                pair: request.pair.clone(),
                scale: self.lra_dose_scale,
                estimator: request.opts.estimator,
                scope: scope.clone(),
            })
            .collect()
    }

    /// Keep the charts fitted since the last frame, let go of the least
    /// used past what is kept (never the chart on screen's), and draw the
    /// chart under the map again: drawn, or the next fit it lacks started.
    pub(super) fn poll_lra_charts(&mut self) {
        let charted = self.lra_on && matches!(self.lra_below, Below::Propensity | Below::Dose);
        let now = self.chart_now();
        // a round written while nothing is drawn is seen too
        if charted {
            self.check_newest_round();
        }
        // the dwell is kept only for the chart the screen still asks for,
        // and that chart, once it has stayed its moment, is drawn again,
        // which starts its fit, though no key is pressed
        if self.lra_chart_asked.is_set() {
            let asked = self.chart_asked_now();
            self.lra_chart_asked.keep_only(asked.as_ref());
        }
        if self.lra_chart_asked.ended_unseen(now) {
            self.need_map = true;
        }
        // what came is kept; past the cap, the least used go, never the
        // chart under the map's
        let mut came = false;
        if self.lra_propensity_charts.poll() {
            let on_screen: Vec<PropensityKey> = match charted && self.lra_below == Below::Propensity
            {
                true => self.propensity_key().into_iter().collect(),
                false => Vec::new(),
            };
            self.lra_propensity_charts.let_go_past_cap(&on_screen);
            came = true;
        }
        if self.lra_dose_panels.poll() {
            let on_screen = match self.dose_request() {
                Some(r) if charted && self.lra_below == Below::Dose => self.dose_keys(&r),
                _ => Vec::new(),
            };
            self.lra_dose_panels.let_go_past_cap(&on_screen);
            came = true;
        }
        if came && charted {
            self.need_map = true;
        }
    }

    /// The chart fitted on demand that the screen asks for now: drawn
    /// under the map, with keys not yet kept or fitting; none otherwise.
    fn chart_asked_now(&self) -> Option<ChartAsked> {
        if !self.lra_chart_drawn_below() {
            return None;
        }
        match self.lra_below {
            Below::Propensity => {
                let key = self.propensity_key()?;
                let missing = self
                    .lra_propensity_charts
                    .missing(std::slice::from_ref(&key));
                (!missing.is_empty()).then(|| ChartAsked::Propensity(Box::new(key)))
            }
            Below::Dose => {
                let keys = self.dose_keys(&self.dose_request()?);
                let missing = self.lra_dose_panels.missing(&keys);
                (!missing.is_empty()).then_some(ChartAsked::Dose(keys))
            }
            _ => None,
        }
    }

    /// The chart fitted on demand under the map as `pinto view` draws it,
    /// with the settings on screen; `None` under any other.
    fn chart_plot(&self) -> Option<super::super::pair_plot::PairPlot> {
        use super::super::pair_plot::{DoseSettings, PairPlot, PropensitySettings};
        match self.lra_below {
            Below::Propensity => Some(PairPlot::Propensity(PropensitySettings {
                groups: self.lra_propensity_groups,
                ..Default::default()
            })),
            Below::Dose => Some(PairPlot::Dose(DoseSettings {
                scale: self.lra_dose_scale,
                communities: self.dose_communities_drawn().then(|| "all".into()),
                unadjusted: self.lra_dose_show.unadjusted,
                zero: self.lra_dose_show.zero,
                y_scale: self.lra_dose_show.y_scale,
                ..Default::default()
            })),
            _ => None,
        }
    }

    /// The `pinto view` command that draws the chart under the map, its
    /// pair, table, cell types and settings as on screen, to a PNG.
    fn chart_command(&self) -> Option<String> {
        let pair = self.lra.as_ref()?.still_pair(self.chart_plot()?)?;
        let mut argv = vec!["view".to_string(), self.base.run.prefix.to_string()];
        for (name, value) in pair.flags() {
            argv.push(value.map_or_else(|| name.into(), |v| crate::tui::flag_value(name, v)));
        }
        argv.push(crate::tui::flag_value("--png", "chart.png"));
        Some(crate::tui::pinto_line(&argv))
    }

    /// Why the next map drawn has no chart of the layer under it: another
    /// view, an error over it, the batch grid, no room below it, or no
    /// chart shown; `None` when it has one. The redraw draws the chart
    /// exactly when this is `None`.
    fn why_no_chart_below(&self) -> Option<&'static str> {
        if self.view != super::plots::View::Map {
            Some("another view is shown")
        } else if self.error.is_some() {
            Some("an error is over the map")
        } else if self.grid_shows() {
            Some("the batch grid is shown")
        } else if self.bars.height == 0 {
            Some("no room under the map; make the terminal taller")
        } else if !self.lra_chart_shows() {
            Some("no pair is selected, or the pairs are closed")
        } else {
            None
        }
    }

    /// Whether the next map drawn has the layer's chart under it
    /// ([`App::why_no_chart_below`]).
    pub(super) fn lra_chart_drawn_below(&self) -> bool {
        self.why_no_chart_below().is_none()
    }

    /// The status of the chart fitted on demand under the map, said when it
    /// differs from what was last said of it: another key's status said
    /// meanwhile stays, and coming back to a chart says it again.
    fn say_chart_status(&mut self, text: Option<String>) {
        if text != self.lra_chart_said {
            if let Some(text) = &text {
                self.status = text.clone();
            }
            self.lra_chart_said = text;
        }
    }

    /// `map` with the selected pair's chart under it, as one frame; a chart
    /// still fitting, or whose fit failed, leaves the map alone and says so.
    pub(super) fn with_lra_chart(&mut self, map: super::Frame) -> super::Frame {
        let room = (map.w, self.room_below(&map));
        let (theme, px) = (self.base.theme(), self.px_per_cell.1);
        // the chart's own status line, said once it is drawn
        let drawn = self.below_status();
        let (below, status) = match self.lra_below {
            Below::Dose => match self.dose_chart() {
                Some(ChartNow::Drawn(plot)) => {
                    (Some(dose_plot::render(&plot, room, theme, px)), Some(drawn))
                }
                Some(ChartNow::Unfit(e)) => (None, Some(format!("response by dose: {e}"))),
                Some(ChartNow::Fitting(what)) => (None, Some(what)),
                None => (None, None),
            },
            Below::Propensity => match self.propensity_chart() {
                Some(ChartNow::Drawn(plot)) => (
                    Some(propensity_plot::render(plot, room, theme, px)),
                    Some(drawn),
                ),
                Some(ChartNow::Unfit(e)) => (None, Some(format!("response by propensity: {e}"))),
                Some(ChartNow::Fitting(what)) => (None, Some(what)),
                None => (None, None),
            },
            Below::Curve => (
                self.lra
                    .as_ref()
                    .and_then(LraView::curve)
                    .map(|c| curve::render(&c, room, theme, px)),
                None,
            ),
            Below::Types => (
                self.lra
                    .as_ref()
                    .and_then(LraView::shown)
                    .and_then(|on| type_heat::render(on, room, px, theme)),
                None,
            ),
            Below::Nothing => (None, None),
        };
        self.say_chart_status(status);
        match below {
            Some(below) => super::plots::stack_below(map, &below),
            None => map,
        }
    }

    /// The chart under the map, saved beside the map's export (`s`): a PNG
    /// at its still's width times the export scale, whatever room the
    /// screen gives it, and a PDF figure; a chart still fitting, or whose
    /// fit failed, is not saved, and the answer says so.
    pub(super) fn export_lra_chart(&mut self, stem: &str) -> anyhow::Result<String> {
        let scale = self.args.export_scale.max(1);
        let theme = self.base.theme();
        // a chart fitted on demand is saved as drawn (fitted on the newest
        // round, as its chart function checks); one not on screen is neither
        // fitted nor asked for here
        if matches!(self.lra_below, Below::Dose | Below::Propensity) {
            if let Some(why) = self.why_no_chart_below() {
                let command = self.chart_command().unwrap_or_default();
                return Ok(not_saved(&format!(
                    "it is not on screen ({why}); draw it with {command}"
                )));
            }
        }
        let chart = match self.lra_below {
            Below::Dose => match self.dose_chart() {
                Some(ChartNow::Drawn(plot)) => {
                    let w = dose_plot::STILL_WIDTH * scale;
                    let h = dose_plot::still_height(w, plot.panels.len());
                    Some((
                        dose_plot::still(&plot, (w, h), theme),
                        Some(Ok(
                            dose_plot::page(&plot, &Figure::default(), theme).finish()
                        )),
                        format!("response by dose · {}", plot.title),
                    ))
                }
                Some(ChartNow::Fitting(what)) => {
                    return Ok(not_saved(&format!("{what} (s again once it is drawn)")))
                }
                Some(ChartNow::Unfit(why)) => return Ok(not_saved(&why)),
                None => None,
            },
            Below::Propensity => match self.propensity_chart() {
                Some(ChartNow::Drawn(plot)) => {
                    let w = propensity_plot::STILL_WIDTH * scale;
                    Some((
                        propensity_plot::still(plot, (w, propensity_plot::still_height(w)), theme),
                        Some(Ok(
                            propensity_plot::page(plot, &Figure::default(), theme).finish()
                        )),
                        format!("response by propensity · {}", plot.title),
                    ))
                }
                Some(ChartNow::Fitting(what)) => {
                    return Ok(not_saved(&format!("{what} (s again once it is drawn)")))
                }
                Some(ChartNow::Unfit(why)) => return Ok(not_saved(&why)),
                None => None,
            },
            Below::Curve => self.lra.as_ref().and_then(LraView::curve).map(|c| {
                let w = curve::STILL_WIDTH * scale;
                (
                    curve::still(&c, (w, curve::still_height(w)), theme),
                    Some(Ok(curve::page(&c, &Figure::default(), theme).finish())),
                    format!("curve · {}", c.title),
                )
            }),
            Below::Types => self.lra.as_ref().and_then(LraView::shown).and_then(|on| {
                let w = curve::STILL_WIDTH * scale;
                let label = format!("links by cell type · {}:{}", on.ligand, on.receptor);
                Some((
                    type_heat::still(on, w, theme)?,
                    type_heat::page(on, theme)?
                        .ok()
                        .map(super::super::pdf::chart_bytes),
                    label,
                ))
            }),
            Below::Nothing => None,
        };
        let Some((frame, page, label)) = chart else {
            return Ok(String::new());
        };
        let png = format!("{stem}.png");
        frame.write_png(Path::new(&png))?;
        let pdf = match page {
            // a chart with a page: its PDF, a failure to encode it reported
            Some(bytes) => {
                std::fs::write(format!("{stem}.pdf"), bytes?)?;
                " .pdf"
            }
            None => "",
        };
        let listed = self.remember(&png, &label, &frame);
        Ok(format!(", {png}{pdf}{listed}"))
    }

    /// The pair the map draws, as the export's redraw command names it.
    pub(super) fn still_pair(&self) -> Option<StillPair<'_>> {
        let v = self.lra.as_ref().filter(|_| self.lra_on)?;
        // the selected pair is drawn when the map draws it alone
        if !v.together {
            v.shown()?;
        }
        v.still_pair(super::super::pair_plot::PairPlot::Map)
    }

    // * Running lra

    /// `X`: stop the `pinto lra` running; [`App::poll_lra`] sees it end.
    fn stop_lra(&mut self) {
        if let Some(job) = &self.lra_job {
            job.queue.stop();
            self.status = format!("stopping {}", job.what);
        }
    }

    /// The pairs `L` runs: those marked, else the one under the cursor.
    pub(super) fn pairs_to_run(&self) -> Vec<String> {
        self.lra
            .as_ref()
            .map_or_else(Vec::new, LraView::pairs_to_run)
    }

    /// Ctrl+R: `pinto lra --only` on the marked pairs or the one selected, or a
    /// full `pinto lra` on a run without a table, in the background. A subset
    /// whose table is there already is opened instead.
    fn start_lra(&mut self) {
        if self.lra_job.is_some() {
            self.status = "pinto lra is still running".into();
            return;
        }
        let manifest = self.base.run.manifest.clone();
        let only = self.pairs_to_run();
        if self.lra.is_some() && only.is_empty() {
            self.status =
                format!("choose or mark a pair first (space or m), then {RUN_KEY} runs it");
            return;
        }
        let options = self
            .lra
            .as_ref()
            .map_or_else(|| self.base.run.lra_options(), LraView::options);
        let prefix = &self.base.run.prefix;
        let table = lra_table(prefix, &only, options.clone());
        if table.path.is_file() {
            self.finish_lra(&table.path, "already there");
            return;
        }
        let dir = manifest
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let file = |p: &Path| {
            p.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
        };
        let done = dir.join(file(&table.path));
        let script = dir.join(format!(
            "{}.cmd.sh",
            file(&table.path).trim_end_matches(".parquet")
        ));
        let argv = lra_command(Path::new(&file(&manifest)), &options, &only);
        let job = QueuedJob {
            // A script an unfinished run left goes.
            clear: true,
            ..QueuedJob::reading(
                "lra",
                &dir,
                &file(Path::new(prefix)),
                argv,
                [done, script, manifest],
            )
        };
        let what = match only.as_slice() {
            [] => "pinto lra".to_string(),
            [one] => format!("pinto lra --only {one}"),
            many => format!("pinto lra --only ({} pairs)", many.len()),
        };
        let what = match options.link_community {
            Some(k) => format!("{what} in link community {k}"),
            None => what,
        };
        match std::env::current_exe() {
            Ok(exe) => {
                self.status = format!("{what} started; the table opens here when it is done");
                self.lra_job = Some(LraJob {
                    queue: JobQueue::start(vec![job], exe),
                    table: table.path,
                    what,
                });
            }
            Err(e) => self.fail(format!("cannot find pinto: {e}")),
        }
    }

    /// Follow the `pinto lra` the layer started; once it is done, open its
    /// table in the layer.
    pub(super) fn poll_lra(&mut self) {
        let Some(job) = self.lra_job.as_ref() else {
            return;
        };
        if !job.queue.finished() {
            self.need_panel |= self.lra_on;
            return;
        }
        let job = self.lra_job.take().expect("checked");
        let state = job.queue.states().into_iter().next();
        let last = job.queue.last_line(0);
        let table = job.table.clone();
        let what = job.what.clone();
        job.stop();
        match state {
            Some(JobState::Done) => self.finish_lra(&table, &format!("{what} done")),
            Some(JobState::Failed(why)) => self.fail(format!("{what}: {why}\n{last}")),
            _ => self.status = format!("{what} stopped"),
        }
        self.need_panel = true;
    }

    /// Open `table` in the layer: as the run's manifest now records it.
    fn finish_lra(&mut self, table: &Path, what: &str) {
        let run = super::super::data::Run::open(&self.base.run.prefix);
        let r = match &run {
            Ok(run) => TableRef::at(table, run),
            Err(_) => TableRef::at(table, &self.base.run),
        };
        let label = style::middle(&r.label(), LABEL_WIDTH);
        let loaded = match self.lra.as_mut() {
            Some(v) => v.load_path(r),
            None => self.new_lra_view(vec![r]).map(|v| self.lra = v),
        };
        // the charts were fitted from what the run held before
        self.forget_lra_charts();
        match loaded {
            Ok(()) => {
                self.lra_on = true;
                self.status = format!("{what}: {label}");
                self.keep_cursor();
                self.pair_pending = self.lra.as_ref().is_some_and(|v| v.selected.is_some());
            }
            Err(e) => self.fail(format!("{e:#}")),
        }
        self.need_map = true;
    }
}

/// The link communities a response by dose draws a panel for, from the
/// run's list as read: none read, or none recorded, is why there are none.
pub(super) fn communities_to_draw(read: anyhow::Result<Vec<i64>>) -> Result<Vec<i64>, String> {
    match read {
        Ok(communities) if !communities.is_empty() => Ok(communities),
        Ok(_) => Err("the run records none".into()),
        Err(e) => Err(format!("{e:#}")),
    }
}
