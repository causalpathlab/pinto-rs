//! The lra layer in the terminal (`I`): the run's ligand-receptor pairs
//! (`pinto lra`) listed in the panel, searched by gene and sorted, the selected pair on the map (senders, and receivers exposed or
//! not and receptor-competent or not, or the exposure itself), its
//! threshold–response curve under the map, and `pinto lra --only` on the
//! pairs marked or the one selected, run in the background as `pinto run`
//! runs a fit, its bar in the panel; its
//! table opens in the layer when it is done. A run without a table is
//! offered a full `pinto lra`.

use super::super::gene::GeneMap;
use super::super::lra::{
    change, lra_command, lra_table, probability_text, type_heat, Filter, LraView, PairShow,
    TableRef, TypeFocus, MOST_PAIRS,
};
use super::super::render::Style;
use super::super::{curve, Level, StillPair};
use super::{rgb, App, Pick};
use crate::lr_activity::ligand_effect::output::{percent_short, strip_zeros, CONTROLS};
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
    " c curve, types, none under the map",
    " P by propensity, K its dose groups",
    " W by dose, K scale, B communities",
    " y links of the next type pair",
    " v the marked pairs together, or one",
    " s save  z/Z zoom  ? all keys",
    " I or Esc leave the pairs",
];

/// What the layer draws under the map (`c` in the layer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Below {
    #[default]
    Nothing,
    /// The selected pair's threshold-response curve.
    Curve,
    /// Its links by cell type, as a heatmap.
    Types,
    /// Its response by dose group against the propensity, fitted again on
    /// demand (`P`).
    Propensity,
    /// Its doubly robust response by dose, fitted again on demand (`W`).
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
        self.lra_arm = None;
        self.lra_dose = None;
        self.lra_search = None;
        self.pair_pending = false;
    }

    fn leave_lra(&mut self) {
        self.lra_on = false;
        self.lra_search = None;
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
            KeyCode::Char('P') => {
                self.lra_below = match self.lra_below {
                    Below::Propensity => Below::Nothing,
                    _ => Below::Propensity,
                };
                self.status = match self.lra_below {
                    Below::Propensity => "response by propensity under the map, the pair fitted \
                                          again at each threshold: P hides it"
                        .into(),
                    _ => String::new(),
                };
                self.need_map = true;
            }
            KeyCode::Char('W') => {
                self.lra_below = match self.lra_below {
                    Below::Dose => Below::Nothing,
                    _ => Below::Dose,
                };
                self.status = match self.lra_below {
                    Below::Dose => "response by dose under the map, the pair fitted again: K its \
                                    scale, B a panel per link community, W hides it"
                        .into(),
                    _ => String::new(),
                };
                self.need_map = true;
            }
            KeyCode::Char('K') if self.lra_below == Below::Dose => {
                self.lra_dose_scale = next_value(&self.lra_dose_scale);
                self.status = format!(
                    "response by dose on a {} scale",
                    super::super::value_name(&self.lra_dose_scale)
                );
                self.need_map = true;
            }
            KeyCode::Char('B') if self.lra_below == Below::Dose => {
                self.lra_dose_communities = !self.lra_dose_communities;
                self.status = if self.lra_dose_communities {
                    "response by dose in every link community too: each is fitted again, \
                     about one fit per community"
                        .into()
                } else {
                    "response by dose in the table's scope alone".into()
                };
                self.need_map = true;
            }
            KeyCode::Char('K') if self.lra_below == Below::Propensity => {
                // K cycles 2, 3, 4 dose groups
                let next = |g: usize| if g >= 4 { 2 } else { g + 1 };
                self.lra_arm_groups = next(self.lra_arm_groups);
                self.status = format!(
                    "response by {} dose groups: K for {}",
                    self.lra_arm_groups,
                    next(self.lra_arm_groups)
                );
                self.need_map = true;
            }
            KeyCode::Char('c') => {
                self.lra_below = match self.lra_below {
                    Below::Nothing | Below::Propensity | Below::Dose => Below::Curve,
                    Below::Curve => Below::Types,
                    Below::Types => Below::Nothing,
                };
                self.status = match self.lra_below {
                    Below::Curve => "threshold-response curve under the map: c for types".into(),
                    Below::Types if self.lra_chart_shows() => {
                        "links by cell type under the map, receiver (rows) by sender: c hides it"
                            .into()
                    }
                    Below::Types => format!("{}; c hides it", super::super::lra::NO_CELL_TYPES),
                    Below::Nothing | Below::Propensity | Below::Dose => String::new(),
                };
                self.need_map = true;
            }
            KeyCode::Char('y') => self.next_type_pair(),
            KeyCode::Char('v') => self.toggle_together(),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The layer on `tables`, its cell types `--lra-cell-types`' when given.
    fn new_lra_view(&self, tables: Vec<TableRef>) -> anyhow::Result<Option<LraView>> {
        let Some(mut v) = LraView::new(tables)? else {
            return Ok(None);
        };
        v.set_cell_types(self.args.lra_cell_types.clone())?;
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

    /// Whether a chart of the selected pair is under the map: its curve, or
    /// its links by cell type.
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

    /// The selected pair's response by propensity, fitted when it was not
    /// yet for this pair; why not, when it cannot be.
    fn lra_arm_plot(&mut self) -> Option<&Result<super::super::arm_plot::ArmPlot, String>> {
        let v = self.lra.as_ref()?;
        let groups = self.lra_arm_groups;
        // the pair, its groups and the table's options name what was fitted:
        // another table or look fits again
        let name = format!(
            "{}/{groups}/{}",
            v.selected_row()?.name(),
            serde_json::to_string(&v.drawn_options()).unwrap_or_default()
        );
        if self.lra_arm.as_ref().is_none_or(|(n, _)| *n != name) {
            let opts = crate::lr_activity::ligand_effect::arm_curves::ArmOpts {
                seed: v.options().seed,
                ..Default::default()
            };
            let plot = v
                .arm_plot(
                    &self.base.run.manifest,
                    None,
                    groups,
                    None,
                    crate::lr_activity::ligand_effect::arm_curves::ArmMode::Aipw,
                    &opts,
                )
                .map_err(|e| format!("{e:#}"));
            self.lra_arm = Some((name, plot));
        }
        self.lra_arm.as_ref().map(|(_, p)| p)
    }

    /// The selected pair's response by dose, fitted when it was not yet for
    /// this pair, scale, scopes and table; why not, when it cannot be.
    fn lra_dose_plot(&mut self) -> Option<&Result<super::super::dose_plot::DosePlot, String>> {
        let v = self.lra.as_ref()?;
        let scale = self.lra_dose_scale;
        let name = format!(
            "{}/{}/{}/{}",
            v.selected_row()?.name(),
            super::super::value_name(&scale),
            self.lra_dose_communities,
            serde_json::to_string(&v.drawn_options()).unwrap_or_default()
        );
        if self.lra_dose.as_ref().is_none_or(|(n, _)| *n != name) {
            let manifest = &self.base.run.manifest;
            let plot = (|| {
                let communities = super::super::still::link_communities(
                    self.lra_dose_communities.then_some("all"),
                    manifest,
                )?;
                let opts = crate::lr_activity::ligand_effect::dose_response::DoseOpts {
                    seed: v.options().seed,
                    ..Default::default()
                };
                v.dose_plot(
                    manifest,
                    scale.scale(),
                    &opts,
                    Default::default(),
                    &communities,
                )
            })()
            .map_err(|e| format!("{e:#}"));
            self.lra_dose = Some((name, plot));
        }
        self.lra_dose.as_ref().map(|(_, p)| p)
    }

    /// `map` with the selected pair's chart under it, as one frame.
    pub(super) fn with_lra_chart(&mut self, map: super::Frame) -> super::Frame {
        let room = (map.w, self.room_below(&map));
        let (theme, px) = (self.base.theme(), self.px_per_cell.1);
        if self.lra_below == Below::Dose {
            let below = match self.lra_dose_plot() {
                Some(Ok(plot)) => Some(super::super::dose_plot::render(plot, room, theme, px)),
                Some(Err(e)) => {
                    self.status = format!("response by dose: {e}");
                    None
                }
                None => None,
            };
            return match below {
                Some(below) => super::plots::stack_below(map, &below),
                None => map,
            };
        }
        if self.lra_below == Below::Propensity {
            let below = match self.lra_arm_plot() {
                Some(Ok(plot)) => Some(super::super::arm_plot::render(plot, room, theme, px)),
                Some(Err(e)) => {
                    self.status = format!("response by propensity: {e}");
                    None
                }
                None => None,
            };
            return match below {
                Some(below) => super::plots::stack_below(map, &below),
                None => map,
            };
        }
        let Some(v) = self.lra.as_ref() else {
            return map;
        };
        let below = match self.lra_below {
            Below::Curve => v.curve().map(|c| curve::render(&c, room, theme, px)),
            Below::Types => v
                .shown()
                .and_then(|on| type_heat::render(on, room, px, theme)),
            Below::Nothing | Below::Propensity | Below::Dose => None,
        };
        match below {
            Some(below) => super::plots::stack_below(map, &below),
            None => map,
        }
    }

    /// The chart under the map, saved beside the map's export (`s`): a PNG
    /// of [`curve::STILL_WIDTH`] times the export scale, whatever room the
    /// screen gives it, and a PDF figure.
    pub(super) fn export_lra_chart(&mut self, stem: &str) -> anyhow::Result<String> {
        let w = curve::STILL_WIDTH * self.args.export_scale.max(1);
        let theme = self.base.theme();
        if self.lra_below == Below::Dose {
            use super::super::dose_plot;
            let w = dose_plot::STILL_WIDTH * self.args.export_scale.max(1);
            let Some(Ok(plot)) = self.lra_dose_plot() else {
                return Ok(String::new());
            };
            let h = dose_plot::still_height(w, plot.panels.len());
            let frame = dose_plot::still(plot, (w, h), theme);
            let page = dose_plot::page(plot, theme);
            let label = format!("response by dose · {}", plot.title);
            let png = format!("{stem}.png");
            frame.write_png(Path::new(&png))?;
            let pdf = match page {
                Ok(page) => {
                    super::super::pdf::write_chart(page, Path::new(&format!("{stem}.pdf")))?;
                    " .pdf"
                }
                Err(_) => "",
            };
            let listed = self.remember(&png, &label, &frame);
            return Ok(format!(", {png}{pdf}{listed}"));
        }
        if self.lra_below == Below::Propensity {
            use super::super::arm_plot;
            let w = arm_plot::STILL_WIDTH * self.args.export_scale.max(1);
            let Some(Ok(plot)) = self.lra_arm_plot() else {
                return Ok(String::new());
            };
            let frame = arm_plot::still(plot, (w, arm_plot::still_height(w)), theme);
            let page = arm_plot::page(plot, theme);
            let label = format!("response by propensity · {}", plot.title);
            let png = format!("{stem}.png");
            frame.write_png(Path::new(&png))?;
            let pdf = match page {
                Ok(page) => {
                    super::super::pdf::write_chart(page, Path::new(&format!("{stem}.pdf")))?;
                    " .pdf"
                }
                Err(_) => "",
            };
            let listed = self.remember(&png, &label, &frame);
            return Ok(format!(", {png}{pdf}{listed}"));
        }
        let Some(v) = self.lra.as_ref() else {
            return Ok(String::new());
        };
        let chart = match self.lra_below {
            Below::Curve => v.curve().map(|c| {
                let frame = curve::still(&c, (w, curve::still_height(w)), theme);
                (
                    frame,
                    curve::page(&c, theme),
                    format!("curve · {}", c.title),
                )
            }),
            Below::Types => v.shown().and_then(|on| {
                let label = format!("links by cell type · {}:{}", on.ligand, on.receptor);
                Some((
                    type_heat::still(on, w, theme)?,
                    type_heat::page(on, theme)?,
                    label,
                ))
            }),
            Below::Nothing | Below::Propensity | Below::Dose => None,
        };
        let Some((frame, page, label)) = chart else {
            return Ok(String::new());
        };
        let png = format!("{stem}.png");
        frame.write_png(Path::new(&png))?;
        let pdf = match page {
            Ok(page) => {
                super::super::pdf::write_chart(page, Path::new(&format!("{stem}.pdf")))?;
                " .pdf"
            }
            Err(_) => "",
        };
        let listed = self.remember(&png, &label, &frame);
        Ok(format!(", {png}{pdf}{listed}"))
    }

    /// The pair the map draws, as the export's redraw command names it.
    pub(super) fn still_pair(&self, curve: bool) -> Option<StillPair<'_>> {
        let v = self.lra.as_ref().filter(|_| self.lra_on)?;
        // the selected pair is drawn when the map draws it alone
        if !(v.together && !curve) {
            v.shown()?;
        }
        v.still_pair(curve)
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
