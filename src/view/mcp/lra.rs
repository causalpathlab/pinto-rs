//! `view_lra`: a run's contact-effect tables and their pairs, listed or
//! one pair on the map.

use super::super::lra::{self as lra_layer, LraView, PairShow, Sort};
use super::{value_enum, Open};
use crate::lr_activity::ligand_effect::output::Estimator;
use crate::lr_activity::ligand_effect::output::{has_estimate, CONTROLS};
use crate::lr_activity::outputs::opt_finite;
use crate::mcp::shown_path;
use legume_mcp::{Call, Content};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;

/// Pairs `view_lra` lists without a limit.
const LIST: usize = 20;

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub(in crate::view) struct LraArgs {
    table: Option<String>,
    search: Option<String>,
    sort: Option<String>,
    limit: Option<usize>,
    pair: Option<String>,
    show: Option<String>,
    /// Pairs to mark and unmark, by name, in the table shown.
    mark: Vec<String>,
    unmark: Vec<String>,
    /// Mark every pair the list shows (`M` in the terminal).
    mark_shown: bool,
    /// Unmark every pair.
    clear_marks: bool,
    /// Start `pinto lra --only` on the marked pairs, or the one selected
    /// when none is (ctrl+r in the terminal), as a background job.
    start: bool,
    /// Which estimate the list shows and sorts by: dr, outcome or ipw.
    estimate: Option<String>,
    /// A `cell`, `cell_type` table read in place of the tables' cell
    /// types; `""` for theirs again.
    cell_types: Option<String>,
    /// `SENDER > RECEIVER`: the pair's links left to those from that cell
    /// type to that one; `""` for all.
    type_pair: Option<String>,
    /// Draw the marked pairs together (each link in the colour of the pair
    /// it carries most of), or the selected pair alone again.
    together: Option<bool>,
}

impl Open {
    /// `view_lra`: the run's contact-effect tables and their pairs, listed
    /// as asked; with `pair`, that pair on the map from now on. What it is
    /// given stays set, as `view_map`'s arguments do.
    pub(super) fn lra(&mut self, a: LraArgs, cx: &Call) -> anyhow::Result<Vec<Content>> {
        let start = a.start;
        let reply = self.lra_with(a, &|msg| cx.progress(msg))?;
        let mut out = vec![Content::Json(reply)];
        if start {
            out.extend(self.start_marked(cx)?);
        }
        Ok(out)
    }

    /// `start`: `pinto lra --only` on the marked pairs, or the one selected,
    /// with the options of the table shown, as the terminal's ctrl+r starts
    /// it, run as `run_lra` runs it (a finished subset is read back).
    fn start_marked(&self, cx: &Call) -> anyhow::Result<Vec<Content>> {
        let v = self.lra.as_ref().expect("the layer is read");
        let only = v.pairs_to_run();
        anyhow::ensure!(
            !only.is_empty(),
            "nothing to run: mark pairs (mark, mark_shown) or select one (pair) first"
        );
        let run = &self.base.run;
        crate::run::lra_subset::start_subset(&run.manifest, &run.prefix, &v.options(), &only, cx)
    }

    /// [`Open::lra`]'s work and reply, telling `progress` what it reads.
    pub(in crate::view) fn lra_with(
        &mut self,
        a: LraArgs,
        progress: &dyn Fn(&str),
    ) -> anyhow::Result<Value> {
        // As the manifest says now: a run_lra may have ended since it was opened.
        let run = &self.base.run;
        let mut tables = super::super::data::Run::open(&run.prefix)
            .map_or_else(|_| run.tables(), |now| now.tables());
        // a table the manifest does not record (merged elsewhere), by its
        // path, as `--lra-table` gives it: a path ends in .parquet, as no
        // label or --only list does (a label may hold a `/`, in a cell type)
        let path = a.table.as_deref().filter(|t| t.ends_with(".parquet"));
        if let Some(t) = path {
            anyhow::ensure!(Path::new(t).is_file(), "{t}: no such table file");
        }
        if let Some(t) = path.filter(|_| self.lra.is_none() && tables.is_empty()) {
            tables.push(lra_layer::TableRef::at(Path::new(t), run));
        }
        match self.lra.as_mut() {
            Some(v) => v.add_tables(tables),
            None => {
                let view = LraView::new(tables)?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} has no lra table: run_lra on {} first, or give table, a table's path",
                        run.name(),
                        shown_path(&run.manifest)
                    )
                })?;
                self.lra = Some(view);
            }
        }
        // What changes, checked before any of it is kept.
        let v = self.lra.as_mut().expect("read above");
        let mut look = v.look.clone();
        if let Some(file) = &a.cell_types {
            let file = Some(file.clone()).filter(|f| !f.trim().is_empty());
            look = look.with_cell_types(file)?;
        }
        let mut filter = v.filter().clone();
        if let Some(search) = &a.search {
            filter.search = search.trim().to_string();
        }
        if let Some(sort) = a.sort.as_deref() {
            filter.sort = value_enum::<Sort>(sort, "sort")?;
        }
        if let Some(estimate) = a.estimate.as_deref() {
            filter.estimator = value_enum::<Estimator>(estimate, "estimate")?;
        }
        let show = a
            .show
            .as_deref()
            .map(|s| value_enum::<PairShow>(s, "show"))
            .transpose()?;
        let staged = match a.table.as_deref() {
            Some(t) => Some(match find_table(&v.tables, t) {
                Some(at) => v.stage(lra_layer::Which::At(at))?,
                None => v.stage(lra_layer::Which::Path(Box::new(lra_layer::TableRef::at(
                    Path::new(t),
                    &self.base.run,
                ))))?,
            }),
            None => None,
        };
        // The pair selected from now on, in the table shown from now on.
        let table = staged.as_ref().map_or_else(|| v.table(), |s| v.staged(s));
        let selected = match a.pair.as_deref() {
            Some(name) => LraView::resolve(table, name)?,
            None => v.selection_in(table),
        };
        // Marks, by the names the table shown from now on gives its pairs.
        let named = |name: &String| -> anyhow::Result<String> {
            let i = LraView::resolve(table, name)?
                .ok_or_else(|| anyhow::anyhow!("mark and unmark take pair names, not \"\""))?;
            Ok(table.rows[i].name())
        };
        let mark: Vec<String> = a.mark.iter().map(named).collect::<anyhow::Result<_>>()?;
        let unmark: Vec<String> = a.unmark.iter().map(named).collect::<anyhow::Result<_>>()?;
        // A pair asked for is drawn, and one drawn stays drawn in the
        // table switched to: drawn before anything is kept, as it is the
        // one thing left that can fail.
        let was_drawn = self.pair_drawn;
        let draw = selected.is_some() && (a.pair.is_some() || self.pair_drawn);
        let row = selected.map(|i| table.rows[i].clone());
        let options = table.r.options.clone();
        let read_with = look.options_of(&options);
        if (draw || a.type_pair.is_some()) && v.needs_receivers_for(&read_with) {
            progress("reading the run's receivers as lra saw them");
        }
        // the type pair by the cell types of the receivers the pair is read on
        if let Some(text) = &a.type_pair {
            look.focus = v.type_pair(&self.base, &read_with, text)?;
        }
        if let (true, Some(row)) = (draw, &row) {
            v.draw(&self.base, &options, &look, row, self.at)?;
            // a potential outcome shown on the pair alone: lra's fits for it
            // made again, once, with the table's own options
            let show_after = show.unwrap_or(v.show);
            if show_after.needs_outcomes() && !a.together.unwrap_or(v.together) {
                v.draw_outcomes(&self.base, &options, row, || {
                    progress("fitting the pair's outcome and propensity models again")
                })?;
            }
        }
        if let Some(s) = staged {
            v.commit(s);
        }
        v.selected = selected;
        self.pair_drawn = draw;
        v.set_filter(filter);
        if a.clear_marks {
            v.marked.clear();
        }
        if a.mark_shown {
            let shown = v.shown_names();
            v.marked.extend(shown);
        }
        v.marked.extend(mark);
        for name in &unmark {
            v.marked.remove(name);
        }
        if let Some(show) = show {
            v.show = show;
        }
        v.look = look;
        // the marked pairs together: drawn now, or why not in the reply
        if let Some(together) = a.together {
            v.together = together;
        }
        let mut together_error = None;
        // drawn when asked for, or kept drawn: a view_map of groups stays so
        if v.together && (a.together == Some(true) || was_drawn) {
            if v.needs_receivers() {
                progress("reading the run's receivers as lra saw them");
            }
            match v.draw_together(&self.base, self.at) {
                Ok(()) => self.pair_drawn = true,
                // nothing drawn together: the map shows groups, and says why
                Err(e) => {
                    self.pair_drawn = false;
                    together_error = Some(format!("{e:#}"));
                }
            }
        }
        let mut reply = self.lra_reply(a.limit.unwrap_or(LIST));
        let v = self.lra.as_ref().expect("read above");
        reply["together"] = together_reply(v, together_error);
        Ok(reply)
    }

    /// The lra layer as `view_lra` says it: the table, how many pairs,
    /// the pairs listed, and the pair selected.
    fn lra_reply(&self, limit: usize) -> Value {
        let v = self.lra.as_ref().expect("the layer is read");
        let table = v.table();
        let rows = &table.rows;
        let estimator = v.filter().estimator;
        let estimable = rows
            .iter()
            .filter(|r| {
                let e = r.estimate(estimator);
                has_estimate(e.effect, e.p)
            })
            .count();
        let shown = v.visible();
        let list: Vec<Value> = shown
            .iter()
            .take(limit)
            .map(|&i| {
                let r = &rows[i];
                json!({
                    "pair": r.name(),
                    "change": lra_layer::change(r, estimator),
                    "p": opt_finite(r.estimate(estimator).p),
                    "marked": v.marked.contains(&r.name()),
                })
            })
            .collect();
        let q_scope = table.q_scope.to_string();
        let selected = v.selected_row().map(|r| {
            let (drawn, curve) = table.curve_by(v.selected.expect("selected"), estimator);
            let mut out = json!({
                "pair": r.name(),
                "warnings": r.warnings,
                "change": lra_layer::change(r, estimator),
                "estimates": <Estimator as clap::ValueEnum>::value_variants().iter().map(|&e| {
                    let x = r.estimate(e);
                    (super::super::value_name(&e), json!({
                        "effect": opt_finite(x.effect),
                        "se": opt_finite(x.se),
                        "p": opt_finite(x.p),
                        "change": lra_layer::change(r, e),
                    }))
                }).collect::<serde_json::Map<_, _>>(),
                "effect_dr": opt_finite(r.dr.effect),
                "effect_dr_se": opt_finite(r.dr.se),
                "effect_dr_p": opt_finite(r.dr.p),
                "coexpression_lfdr": opt_finite(r.coexpression_lfdr.unwrap_or(f64::NAN)),
                "coexpression_resp_lfdr": opt_finite(r.coexpression_resp_lfdr.unwrap_or(f64::NAN)),
                "subset_fitted": table.subset_fitted(),
                "threshold": opt_finite(r.threshold),
                "tau_top": opt_finite(r.tau_top),
                "tau_top_weight": opt_finite(r.tau_top_weight),
                "controls": CONTROLS.iter().zip(&r.controls).map(|(spec, c)| json!({
                    "control": spec.key,
                    "effect_minus_control": opt_finite(c.over),
                    "p": opt_finite(c.p),
                })).collect::<Vec<_>>(),
                "receivers": r.n_receivers,
                "competent": r.n_competent,
                "exposed": r.n_exposed,
                "curve_points": curve.len(),
                // each threshold's effect by the estimate the list shows, else
                // the doubly robust one where the table holds no other
                "curve_estimate": super::super::value_name(&drawn),
                "curve": curve.iter().map(|p| json!({
                    "tau": opt_finite(p.tau),
                    "quantile": opt_finite(p.quantile),
                    "effect": opt_finite(p.effect),
                    "lo": opt_finite(p.lo),
                    "hi": opt_finite(p.hi),
                    // a simultaneous band is the doubly robust curve's alone: null else
                    "band_lo": opt_finite(p.band_lo),
                    "band_hi": opt_finite(p.band_hi),
                })).collect::<Vec<_>>(),
            });
            if let Some(on) = v.shown() {
                let classes: serde_json::Map<_, _> = on
                    .legend()
                    .iter()
                    .map(|(name, _, n)| ((*name).to_string(), Value::from(*n)))
                    .collect();
                let (in_scope, active) = on.link_counts().unzip();
                out["map"] = json!({
                    "classes": classes,
                    "link_community": v.options().link_community,
                    "exposed": on.map.count_in_scope(&on.map.exposed),
                    "competent": on.map.count_in_scope(&on.map.competent),
                    "links_in_scope": in_scope,
                    "links_active": active,
                    "threshold": on.map.threshold,
                    "competence": on.map.competence,
                });
                out["map"]["cell_types"] = cell_types_reply(v, on);
                if let Some(e) = on.outcomes_error() {
                    out["map"]["outcomes"] = json!({ "error": e });
                }
                if let Some(o) = on.outcomes_read() {
                    // the outcome layers split exposed and not at their own
                    // threshold, the one lra's average leans on most
                    out["map"]["outcomes"] = json!({
                        "threshold": o.reads.threshold,
                        "threshold_note": "the potential outcomes split exposed and unexposed at this threshold (tau_top), not at map.threshold",
                        "competent_receivers_fitted": o.reads.n_fitted(),
                        // the individual effect is the outcome model's alone
                        "estimate": v.show.read_by(estimator).map(|e| super::super::value_name(&e)),
                    });
                }
                out["drawn"] = self.pair_drawn.into();
            }
            out
        });
        let f = v.filter();
        json!({
            "table": table.r.label(),
            "path": shown_path(&table.r.path),
            "q_scope": q_scope,
            "tables": v.tables.iter().map(|t| json!({"table": t.label(), "path": shown_path(&t.path)})).collect::<Vec<_>>(),
            "pairs": rows.len(),
            "estimable": estimable,
            "filter": {
                "search": f.search,
                "sort": f.sort.name(),
                "estimate": super::super::value_name(&f.estimator),
            },
            "shown": shown.len(),
            "marked": v.marked.iter().collect::<Vec<_>>(),
            "list": list,
            "selected": selected,
            "show": super::super::value_name(&v.show),
            "reading": "change: the competent effect by the estimate filter.estimate names, as \
                        a percent change (exp(effect) - 1) with its 95% CI, averaged over \
                        exposure thresholds by their evidence (one threshold when lra was \
                        given --threshold); \
                        tau_top: the threshold the average weighs most, at weight \
                        tau_top_weight; threshold: the one the counts and the map read; \
                        estimate (filter.estimate): which estimate the list and change \
                        show and sort by, outcome unless dr or ipw is asked (none above \
                        another: the reader chooses); \
                        selected.estimates: all three, each its effect, se, p and change; \
                        controls: the doubly robust effect (effect_dr) minus the negative control \
                        (receptor-negative receivers) as a log rate ratio, with its \
                        two-sided p (a small p with a negative difference falls short of \
                        the control): null for a control that could not be checked; \
                        p: the two-sided p of the estimate shown, its SE its delete-one-tile \
                        jackknife's; coexpression_lfdr: co-expression's local false discovery \
                        rate under the null fitted to the table's pairs (q_scope), null \
                        when too few pairs to fit it or when the table holds only the \
                        response form; coexpression_resp_lfdr: the same of the adapted \
                        co-expression on the response program (--field-methods-read \
                        response, the default), null where the table lacks it; warnings: each estimator without an \
                        estimate, named by its column, and why. lra judges nothing; the \
                        reader decides. With \
                        a pair, view_map draws it: senders (ligand+), receivers exposed or not \
                        (contact exposure above threshold) and receptor+ or not; show: exposure \
                        draws the exposure itself. A --link-community table's exposure runs \
                        through its community's links alone: cells without one are no \
                        receivers (link_community, and drawn as none). With edges on, zoomed in, \
                        the links show: links_in_scope (the contacts the exposure sums over) \
                        faint, links_active (a sender's ligand reaching an exposed \
                        receptor+ receiver) from the sender's colour to the receiver's, \
                        more opaque the larger the share of the receiver's exposure (a ligand+ \
                        cell is drawn as a sender, though it can receive too). \
                        curve: the threshold-response points by curve_estimate (effect \
                        with its pointwise CI lo, hi at each threshold tau, and for dr \
                        alone the simultaneous band band_lo, band_hi; null otherwise); view_map curve: \
                        true draws them under the map, view_export curve: true writes them. \
                        map.cell_types: the pair's links by sender cell type and receiver \
                        cell type (the table's cell types: its --cell-types, else the run's \
                        newest lupin round; cell_types replaces them), each link read in \
                        both directions: links (directed, in scope), active (into an \
                        exposed receptor+ receiver), share (the summed shares of those \
                        receivers' exposure: a responder's shares sum to 1, so a receiver \
                        type's sum to its responders; responders: exposed receptor+ \
                        receivers, ligand+ ones too, though the map draws those as senders), share_of_responders (share over \
                        responders), largest share first; type_pair leaves the drawn links \
                        to one sender type > receiver type; view_map type_heatmap: true \
                        draws the shares as a heatmap.",
        })
    }
}

/// The table `name` names among `tables`: `full`, a subset by its list
/// (`L1,L2`, order and case aside), a table by its label (`link community
/// 3`), or by its path.
fn find_table(tables: &[lra_layer::TableRef], name: &str) -> Option<usize> {
    let list: Vec<Box<str>> = name.split(',').map(|s| s.trim().into()).collect();
    let canonical = crate::lr_activity::ligand_effect::only::canonical(&list);
    let path = shown_path(Path::new(name));
    tables.iter().position(|t| {
        shown_path(&t.path) == path
            || t.label().eq_ignore_ascii_case(name.trim())
            || match &t.subset {
                None => t.options.link_community.is_none() && name.eq_ignore_ascii_case("full"),
                // a list names the marginal run's subset (a community's goes
                // by its label); one read by its path names no pairs to match
                Some(s) => {
                    t.options.link_community.is_none() && !s.only.is_empty() && s.only == canonical
                }
            }
    })
}

/// The marked pairs as drawn together, or why not; `null` when the map
/// draws one pair.
fn together_reply(v: &LraView, error: Option<String>) -> Value {
    if !v.together {
        return Value::Null;
    }
    if let Some(e) = error {
        return json!({"error": e});
    }
    let Some(t) = v.together_shown() else {
        return Value::Null;
    };
    json!({"pairs": together_pairs(t), "note": TOGETHER_NOTE})
}

/// Each pair drawn together, then two or more: its colour, its responders
/// alone, and the links whose largest share is its.
pub(super) fn together_pairs(t: &lra_layer::Together) -> Value {
    let pairs = t.legend().into_iter().map(|(name, colour, n, led)| {
        json!({
            "pair": name,
            "colour": super::super::color::hex(colour),
            "responders": n,
            "links": led,
        })
    });
    Value::Array(pairs.collect())
}

/// How the pairs drawn together read.
pub(super) const TOGETHER_NOTE: &str = "the marked lra pairs are drawn together: each \
    responder (exposed, receptor+) in the colour of the pair it responds to at the highest \
    exposure quantile (its exposure ranked among the table's receivers for that pair, so \
    pairs compare); with edges, zoomed in, each link in the colour of the pair for which \
    its share of a responder's exposure, times that responder's quantile, is largest; \
    responders and links: how many each pair takes; at most 10 pairs; view_lra together: \
    false draws the selected pair alone";

/// Type pairs `view_lra` lists in `map.cell_types`, the largest share first.
const TYPE_PAIRS: usize = 30;

/// The drawn pair's links by cell type, as `view_lra` says them; `null`
/// fields without cell types.
fn cell_types_reply(v: &LraView, on: &lra_layer::OnMap) -> Value {
    let from = v.cell_types_from();
    let Some(t) = &on.types else {
        return json!({"from": null, "note": lra_layer::NO_CELL_TYPES});
    };
    let responders = t.responders as f64;
    json!({
        "from": from,
        "responders": t.responders,
        "type_pair": v.look.focus_label(),
        "type_pairs": t.cells.len(),
        "links": t.cells.iter().take(TYPE_PAIRS).map(|c| {
            let (sender, receiver) = t.names_of(c);
            json!({
            "sender": sender,
            "receiver": receiver,
            "links": c.links,
            "active": c.active,
            "share": c.share,
            "share_of_responders": opt_finite(c.share / responders),
        })}).collect::<Vec<_>>(),
    })
}

impl Open {
    /// `view_map`'s state while the marked pairs are drawn together.
    pub(super) fn together_state(&self, vp: &super::super::Viewport) -> Option<Value> {
        let v = self.lra.as_ref().filter(|_| self.pair_drawn)?;
        let t = v.together_shown()?;
        let fields = json!({"pairs": together_pairs(t), "note": TOGETHER_NOTE});
        Some(self.lra_frame(vp, fields))
    }

    /// `fields` with what every lra map's state says: the run, the image,
    /// its window and scale, the theme's colours.
    pub(super) fn lra_frame(&self, vp: &super::super::Viewport, mut fields: Value) -> Value {
        // an individual-effect layer draws its non-responders white; the
        // classes, their cells in no class as their level does
        let no_receiver = self
            .lra
            .as_ref()
            .filter(|v| !v.together)
            .and_then(|v| {
                let on = v.shown()?;
                match on.gene(&self.base, v.show, v.filter().estimator) {
                    Some(gene) => gene.no_level(),
                    None => on.classes.no_group,
                }
            })
            .unwrap_or(self.base.theme().no_community());
        let theme = self.base.theme();
        let frame = json!({
            "run": self.base.run.name(),
            "point_size": self.point,
            "theme": super::super::value_name(&theme),
            "image": [vp.w, vp.h],
            "window": super::rect(vp.window()),
            "units_per_px": vp.upp,
            "scale": super::super::scalebar::per_pixel(self.base.units, vp.upp),
            "background": super::super::color::hex(theme.background()),
            "no_receiver": super::super::color::hex(no_receiver),
        });
        if let (Value::Object(f), Value::Object(common)) = (&mut fields, frame) {
            f.extend(common);
        }
        fields
    }
}
