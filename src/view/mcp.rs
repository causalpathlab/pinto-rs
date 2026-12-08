//! The viewer's tools for `pinto mcp`: open a run, draw it, ask about its
//! groups and cells, write figures. One run and one view at a time, held
//! between calls as the terminal viewer holds them: `view_map` changes
//! only what it is given, then draws the map.
//!
//! lupin rounds are read as they are on disk; making them is lupin's.

use super::color::{hex, Theme};
use super::data::{Rect, NO_CLUSTER};
use super::gene::{GeneMap, Source};
use super::lra::{self as lra_layer, LraView, PairShow};
use super::pair_plot::{PairPlot, Plot};
use super::render::{Layer, Style, Viewport};
use super::round::{round_name, Round};
use super::{lupin, markers, scalebar, Base, Level, Show, FIT_MARGIN};
use super::{EdgesShown, FigureLook};
use crate::mcp::{parse, shown_path};
use clap::ValueEnum;
use legume_mcp::{Call, Content, Handler, ToolSpec};
use serde::Deserialize;
use serde_json::{json, Value};
use specs::specs;
use std::path::Path;

mod deviation;
mod lra;
mod next;
mod specs;

#[cfg(test)]
pub(super) use lra::LraArgs;

/// The pair's plot `view_export`'s `args` ask for, as the export reads it.
#[cfg(test)]
pub(super) fn export_plot(args: Value) -> anyhow::Result<PairPlot> {
    match parse::<ExportArgs>(args)?.pair_plot()? {
        Plot::Pair(p) => Ok(p),
        Plot::Estimates(_) => anyhow::bail!("plot estimates: not a pair's plot"),
    }
}

/// Whether `view_export`'s `args` name outputs it may write, as the export
/// checks them.
#[cfg(test)]
pub(super) fn export_outputs_checked(args: Value) -> anyhow::Result<()> {
    parse::<ExportArgs>(args)?.checked_plot().map(|_| ())
}

/// Width of a map drawn without one: enough to read a tissue by, small
/// enough to keep the image cheap for the agent.
const WIDTH: usize = 1024;

/// Largest side of a map drawn or exported.
const MAX_SIDE: usize = 4096;

/// The viewer's tools, and the run they have open.
#[derive(Default)]
pub struct Tools {
    open: Option<Open>,
    /// The view last published to followers, so an unchanged one is not
    /// published again.
    published: Option<super::Followed>,
}

/// The server's name, which `pinto view --follow` looks for.
pub const SERVER: &str = "pinto";

impl Tools {
    /// Publish the open view to followers, when it changed.
    fn publish(&mut self, cx: &Call) {
        let Some(view) = self.open.as_ref().map(Open::followed) else {
            return;
        };
        if self.published.as_ref() != Some(&view) {
            cx.state(&serde_json::to_value(&view).expect("plain fields"));
            self.published = Some(view);
        }
    }
}

/// An open run and the view on it.
pub(super) struct Open {
    base: Base,
    /// Levels loaded so far, by position in the run's levels.
    levels: Vec<Option<Level>>,
    /// The community level shown, by position.
    at: usize,
    show: Show,
    round: Option<Round>,
    layer: Layer,
    /// One flag per group of the grouping shown.
    focus: Vec<bool>,
    gene: Option<GeneMap>,
    source: Source,
    clip: f32,
    edges: bool,
    /// Which of a round's grouping's links `edges` draws.
    edges_shown: EdgesShown,
    /// Heterotypic colour, edge width and cell opacity.
    look: FigureLook,
    point: f32,
    /// The world window asked for; the map drawn covers it.
    window: Rect,
    /// The last map drawn, for `view_cell` pixels.
    drawn: Option<Viewport>,
    /// The lra layer, read on the first `view_lra`.
    pub(super) lra: Option<LraView>,
    /// Whether the map draws the lra pair selected, in place of the groups.
    pair_drawn: bool,
    /// Stage 2 (`pinto apply donor-deviation`), read on the first `view_map`
    /// that names it.
    deviation: Option<Box<super::deviation::OnMap>>,
    /// What orders stage 2's ranked genes in the reply.
    rank_by: super::deviation::RankBy,
}

impl Handler for Tools {
    fn tools(&self) -> Vec<ToolSpec> {
        specs()
    }

    fn call(&mut self, name: &str, args: Value, cx: &Call) -> anyhow::Result<Vec<Content>> {
        if name == "view_open" {
            let a: OpenArgs = parse(args)?;
            // One run in memory at a time: a failed open leaves none.
            self.open = None;
            cx.progress(&format!("loading {}", a.prefix));
            let open = Open::open_any(&a.prefix, a.level.as_deref())?;
            let summary = open.summary();
            self.open = Some(open);
            self.publish(cx);
            return Ok(vec![Content::Json(summary)]);
        }
        let open = self
            .open
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("no run open: call view_open first"))?;
        match name {
            "view_map" => {
                let shown = open.map(parse(args)?)?;
                self.publish(cx);
                Ok(shown)
            }
            "view_markers" => open.markers(parse(args)?),
            "view_cell" => open.cell(parse(args)?),
            "view_lra" => open.lra(parse(args)?, cx),
            "view_export" => open.export(parse(args)?, cx),
            _ => unreachable!("the server answers unknown tools itself"),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenArgs {
    prefix: String,
    level: Option<String>,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub(super) struct MapArgs {
    level: Option<String>,
    round: Option<String>,
    show: Option<String>,
    layer: Option<String>,
    focus: Option<Vec<Value>>,
    gene: Option<String>,
    source: Option<String>,
    clip: Option<f32>,
    edges: Option<bool>,
    edges_shown: Option<String>,
    heterotypic_colour: Option<String>,
    pair_colours: Option<String>,
    edge_width: Option<f32>,
    point_size: Option<f32>,
    point_alpha: Option<f32>,
    theme: Option<String>,
    bbox: Option<[f32; 4]>,
    fit: Option<bool>,
    batch: Option<String>,
    center: Option<[f32; 2]>,
    zoom: Option<f32>,
    width: Option<usize>,
    /// Also the selected lra pair's curve, as a second image; this call
    /// only.
    curve: bool,
    /// Also the drawn lra pair's links by cell type as a heatmap; this call
    /// only.
    type_heatmap: bool,
    /// Stage 2 to draw: its prefix or `.donor_deviation.json`; "" for none.
    deviation: Option<String>,
    /// What of stage 2 colours the cells (`--deviation-layer`).
    deviation_layer: Option<String>,
    /// What orders stage 2's ranked genes in the reply: log-gain or z.
    rank_by: Option<String>,
    /// The donor whose deviation a gain draws at every pair's state; "" for
    /// each pair's own.
    donor: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MarkersArgs {
    group: Value,
    n: Option<usize>,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct CellArgs {
    px: Option<[f32; 2]>,
    at: Option<[f32; 2]>,
    name: Option<String>,
}

/// What `view_export` runs, and tells of it.
pub(super) struct Export {
    /// The `pinto view` arguments, after `pinto`.
    pub args: Vec<String>,
    /// The files it writes.
    pub wrote: Vec<String>,
    pub summary: String,
    /// The PNG's pixels, when they are the view's.
    pub image: Option<[usize; 2]>,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub(super) struct ExportArgs {
    png: Option<String>,
    pdf: Option<String>,
    width: Option<usize>,
    overwrite: bool,
    curve: bool,
    /// A TSV path for the drawn pair's receivers' potential outcomes, every
    /// estimate (`--pair-outcomes`).
    outcomes: Option<String>,
    /// A plot of the selected pair in place of the map (`--plot`):
    /// curve, propensity or dose; or estimates, of every pair.
    plot: Option<String>,
    bandwidth: Option<f64>,
    propensity_groups: Option<u8>,
    propensity_cutoffs: Option<Vec<f64>>,
    /// aipw (default) or observed.
    propensity_curves: Option<String>,
    propensity_receiver_type: Option<String>,
    /// A TSV path for its curves.
    propensity_tsv: Option<String>,
    /// sqrt (default), log or raw.
    dose_scale: Option<String>,
    dose_bins: Option<usize>,
    dose_min_dosed: Option<usize>,
    /// all, or comma-separated link communities.
    dose_communities: Option<String>,
    /// Draw the unadjusted curve (default true).
    dose_unadjusted: Option<bool>,
    /// Draw the marginal dose density (default true).
    dose_density: Option<bool>,
    /// Draw the mean with no dose as a point at dose 0 (default false).
    dose_zero: Option<bool>,
    /// linear (default), sqrt or log1p: the response axis's scale.
    dose_y_scale: Option<String>,
    /// A TSV path for its curves, points and bins.
    dose_tsv: Option<String>,
    /// A plot's page, `WxH` with a unit: `86x86pt`, `3x3cm`.
    figure_size: Option<String>,
    /// A plot's text size, points.
    font_size: Option<f32>,
    /// A plot's title in place of its own; "" for none.
    title: Option<String>,
    /// A plot's page fill: none, white or #rrggbb.
    plot_background: Option<String>,
    /// The estimate a dose plot draws (`--lra-estimate`): dr, outcome or
    /// ipw; without it, the one view_lra chose, doubly robust for the
    /// list's default.
    dose_estimate: Option<String>,
    /// `plot: estimates`' settings, each its `--estimates-*` flag.
    estimates_tables: Option<Vec<String>>,
    estimates_x: Option<String>,
    estimates_y: Option<String>,
    estimates_panels: Option<String>,
    estimates_axes: Option<String>,
    estimates_diagonal: Option<bool>,
    estimates_colours: Option<String>,
    estimates_label_top_x: Option<usize>,
    estimates_tsv: Option<String>,
}

impl ExportArgs {
    /// Refuse an output that is not a new file of its kind: only figures
    /// and tables are written, so no other file (a script, a config, a
    /// run's .json) can be written over, and none over another unless
    /// `overwrite`.
    fn check_outputs(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.png.is_some() || self.pdf.is_some(),
            "give png, pdf or both"
        );
        let outputs = [
            (&self.png, "png"),
            (&self.pdf, "pdf"),
            (&self.outcomes, "tsv"),
            (&self.propensity_tsv, "tsv"),
            (&self.dose_tsv, "tsv"),
            (&self.estimates_tsv, "tsv"),
        ];
        for (path, ext) in outputs {
            let Some(path) = path else { continue };
            let ok = Path::new(path)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case(ext));
            anyhow::ensure!(ok, "{ext} {path:?}: a .{ext} file");
            anyhow::ensure!(
                self.overwrite || !Path::new(path).exists(),
                "{} exists; give another path, or overwrite",
                shown_path(Path::new(path))
            );
        }
        Ok(())
    }

    /// The plot's page, text and title, as these fields ask (checked as
    /// flags by [`ExportArgs::pair_plot`] already).
    fn figure(&self) -> anyhow::Result<super::sheet::Figure> {
        let size_pt = self
            .figure_size
            .as_deref()
            .map(super::sheet::parse_size)
            .transpose()
            .map_err(anyhow::Error::msg)?;
        let background = self
            .plot_background
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(|e| anyhow::anyhow!("plot_background: {e}"))?;
        Ok(super::sheet::Figure {
            size_pt,
            font_pt: self.font_size,
            title: self.title.clone(),
            background,
        })
    }

    /// The estimate `dose_estimate` asks the dose plot `plot` to draw;
    /// refused with another plot.
    fn dose_estimate(
        &self,
        plot: &Plot,
    ) -> anyhow::Result<Option<crate::lr_activity::ligand_effect::output::Estimator>> {
        let Some(e) = self.dose_estimate.as_deref() else {
            return Ok(None);
        };
        anyhow::ensure!(
            matches!(plot, Plot::Pair(PairPlot::Dose(_))),
            "dose_estimate goes with plot dose"
        );
        value_enum(e, "dose_estimate").map(Some)
    }

    /// The plot these fields ask for, and the outputs it writes checked:
    /// a setting without its plot (a TSV among them) is refused first, as
    /// the command line refuses it, so only the chosen plot's outputs are
    /// looked at.
    fn checked_plot(&self) -> anyhow::Result<Plot> {
        let plot = self.pair_plot()?;
        self.check_outputs()?;
        Ok(plot)
    }

    /// The plot these fields ask for, refused as the command line refuses
    /// the same flags ([`Plot::parse`]).
    fn pair_plot(&self) -> anyhow::Result<Plot> {
        anyhow::ensure!(
            self.estimates_tables
                .iter()
                .flatten()
                .all(|t| !t.contains(',')),
            "estimates_tables: a path with a comma cannot be given (--estimates-tables splits \
             on commas)"
        );
        anyhow::ensure!(
            self.propensity_cutoffs
                .as_ref()
                .is_none_or(|q| !q.is_empty()),
            "propensity_cutoffs: give at least one quantile, or leave it out for the table's \
             thresholds"
        );
        Plot::parse(&self.plot_flags())
    }

    /// The `pinto view` flags that ask for the plot these fields do, each
    /// field its flag of the same name but `dose_unadjusted` and
    /// `dose_density`, which say what is shown and are given as the flags
    /// that hide it (`--dose-hide-unadjusted`, `--dose-hide-density`), and
    /// `dose_zero`, given as `--dose-show-zero`; TSV paths as the records
    /// show them.
    fn plot_flags(&self) -> Vec<String> {
        let shown = |p: &String| shown_path(Path::new(p));
        let mut out: Vec<String> = Vec::new();
        if self.curve {
            out.push("--curve".into());
        }
        let values = [
            ("--plot", self.plot.clone()),
            ("--bandwidth", self.bandwidth.map(|h| h.to_string())),
            (
                "--propensity-groups",
                self.propensity_groups.map(|k| k.to_string()),
            ),
            (
                "--propensity-cutoffs",
                self.propensity_cutoffs
                    .as_ref()
                    .map(|qs| qs.iter().map(f64::to_string).collect::<Vec<_>>().join(",")),
            ),
            ("--propensity-curves", self.propensity_curves.clone()),
            (
                "--propensity-receiver-type",
                self.propensity_receiver_type.clone(),
            ),
            ("--propensity-tsv", self.propensity_tsv.as_ref().map(shown)),
            ("--dose-scale", self.dose_scale.clone()),
            ("--dose-bins", self.dose_bins.map(|n| n.to_string())),
            (
                "--dose-min-dosed",
                self.dose_min_dosed.map(|n| n.to_string()),
            ),
            ("--dose-communities", self.dose_communities.clone()),
            ("--dose-y-scale", self.dose_y_scale.clone()),
            ("--dose-show-zero", self.dose_zero.map(|on| on.to_string())),
            ("--dose-tsv", self.dose_tsv.as_ref().map(shown)),
            ("--figure-size", self.figure_size.clone()),
            ("--font-size", self.font_size.map(|pt| pt.to_string())),
            ("--title", self.title.clone()),
            ("--plot-background", self.plot_background.clone()),
            (
                "--estimates-tables",
                self.estimates_tables
                    .as_ref()
                    .map(|t| t.iter().map(&shown).collect::<Vec<_>>().join(",")),
            ),
            ("--estimates-x", self.estimates_x.clone()),
            ("--estimates-y", self.estimates_y.clone()),
            ("--estimates-panels", self.estimates_panels.clone()),
            ("--estimates-axes", self.estimates_axes.clone()),
            (
                "--estimates-diagonal",
                self.estimates_diagonal.map(|on| on.to_string()),
            ),
            ("--estimates-colours", self.estimates_colours.clone()),
            (
                "--estimates-label-top-x",
                self.estimates_label_top_x.map(|n| n.to_string()),
            ),
            ("--estimates-tsv", self.estimates_tsv.as_ref().map(shown)),
        ];
        // flag and value as one word, so a value starting with a dash is
        // read as the value it is
        let hidden = |shown: Option<bool>| shown.map(|on| (!on).to_string());
        let values = values.into_iter().chain([
            ("--dose-hide-unadjusted", hidden(self.dose_unadjusted)),
            ("--dose-hide-density", hidden(self.dose_density)),
        ]);
        out.extend(
            values.filter_map(|(name, value)| value.map(|v| crate::tui::flag_value(name, v))),
        );
        out
    }
}

impl Open {
    pub(super) fn new(prefix: &str, level: Option<&str>) -> anyhow::Result<Self> {
        // From the root, so what it answers is too. No terminal to read a
        // background from: dark, as --png draws.
        let base = Base::load(&shown_path(Path::new(prefix)), "auto", Theme::Dark)?;
        let at = base.run.level_index(level)?;
        let mut levels: Vec<Option<Level>> = base.run.levels.iter().map(|_| None).collect();
        let level = base.level(at, false)?;
        let focus = vec![false; level.comm.k];
        levels[at] = Some(level);
        let window = base.geom.bounds().pad(FIT_MARGIN);
        Ok(Open {
            base,
            levels,
            at,
            show: Show::Communities,
            round: None,
            layer: Layer::Argmax,
            focus,
            gene: None,
            source: Source::Observed,
            clip: 99.,
            edges: false,
            edges_shown: EdgesShown::All,
            look: FigureLook::default(),
            point: 1.,
            window,
            drawn: None,
            lra: None,
            pair_drawn: false,
            deviation: None,
            rank_by: Default::default(),
        })
    }

    /// The grouping shown: the level's communities, or the round's.
    fn level(&self) -> &Level {
        super::shown(&self.levels, self.round.as_ref(), self.show, self.at)
    }

    /// The run, and the grouping shown to load into.
    fn parts(&mut self) -> (&Base, &mut Level) {
        let level = super::shown_mut(&mut self.levels, self.round.as_mut(), self.show, self.at);
        (&self.base, level)
    }

    fn focus(&self) -> Option<&[bool]> {
        self.focus.iter().any(|&f| f).then_some(&self.focus[..])
    }

    /// What the run holds, and what `view_map` can be asked to show.
    pub(super) fn summary(&self) -> Value {
        let run = &self.base.run;
        let geom = &self.base.geom;
        let tags: Vec<&str> = run.levels.iter().map(|l| l.tag.as_str()).collect();
        let rounds: Vec<Value> = self
            .base
            .rounds()
            .iter()
            .map(|p| {
                json!({
                    "round": shown_path(p),
                    "name": round_name(p),
                    "level": lupin::round_level(p, &tags),
                })
            })
            .collect();
        let batches: Vec<Value> = if geom.tiles.len() > 1 {
            geom.tiles
                .iter()
                .map(|t| json!({"batch": t.name, "cells": t.n_cells, "bounds": rect(t.bounds)}))
                .collect()
        } else {
            Vec::new()
        };
        json!({
            "run": run.name(),
            "source": run.source(),
            "cells": geom.n(),
            "coords": geom.coord_names,
            "bounds": rect(geom.bounds()),
            "batches": batches,
            "levels": tags,
            "level": self.level().comm.tag,
            "k": self.level().comm.k,
            "groups": self.groups(),
            "data_files": run
                .data_files()
                .iter()
                .map(|f| shown_path(Path::new(&**f)))
                .collect::<Vec<_>>(),
            "rounds": rounds,
            "deviation": self.deviation_state(),
        })
    }

    /// The groups, largest first: id, colour and cells, and the name when
    /// it says more than the id. Out of focus they are drawn `dimmed`.
    fn groups(&self) -> Vec<Value> {
        let level = self.level();
        let comm = &level.comm;
        comm.by_size
            .iter()
            .map(|&c| {
                let (id, name) = (super::focus_name(comm, c), comm.name(c));
                let mut g = json!({
                    "group": id,
                    "colour": hex(level.palette[c]),
                    "cells": comm.sizes[c],
                });
                if name != id {
                    g["name"] = name.into();
                }
                g
            })
            .collect()
    }

    pub(super) fn map(&mut self, a: MapArgs) -> anyhow::Result<Vec<Content>> {
        // Asking for groups, a layer or a gene draws them instead of the pair.
        let regroup = a.level.is_some()
            || a.round.is_some()
            || a.show.is_some()
            || a.layer.is_some()
            || a.focus.is_some()
            || a.gene.is_some()
            || a.asks_deviation();
        // The curve is checked before anything changes: it goes with the
        // pair's map, never with groups drawn instead.
        anyhow::ensure!(
            !((a.curve || a.type_heatmap) && regroup),
            "curve, type_heatmap: they go with the pair's map; ask for groups, a layer or a gene without them"
        );
        anyhow::ensure!(
            !(a.curve || a.type_heatmap)
                || self
                    .lra
                    .as_ref()
                    .is_some_and(|v| v.selected_row().is_some()),
            "curve, type_heatmap: no lra pair selected; view_lra pair first"
        );
        if a.type_heatmap {
            // checked here, so a call that cannot draw it changes nothing
            let v = self.lra.as_ref().filter(|_| self.pair_drawn);
            let v = v.ok_or_else(|| anyhow::anyhow!("type_heatmap: view_lra pair first"))?;
            v.shown_types()
                .map_err(|e| anyhow::anyhow!("type_heatmap: {e}"))?;
        }
        // checked here, so a call that cannot set them changes nothing
        let colours = a
            .pair_colours
            .as_deref()
            .map(|s| s.parse::<lra_layer::ClassColours>())
            .transpose()
            .map_err(|e| anyhow::anyhow!("pair_colours: {e}"))?;
        anyhow::ensure!(
            colours.is_none() || self.lra.is_some(),
            "pair_colours: view_lra first, to open the run's lra tables"
        );
        let next = self.next(&a)?;
        self.commit(next);
        if regroup {
            self.pair_drawn = false;
        }
        if let Some(theme) = a.theme.as_deref() {
            let theme: Theme = value_enum(theme, "theme")?;
            if let Some(v) = self.lra.as_mut() {
                match colours {
                    Some(c) => v.set_colours(theme, c),
                    None => v.retheme(theme),
                }
            }
        } else if let (Some(c), Some(v)) = (colours, self.lra.as_mut()) {
            v.set_colours(self.base.theme(), c);
        }
        let vp = self.viewport(a.width.unwrap_or(WIDTH));
        let mut frame = self.render(&vp);
        if let Some(units) = self.base.units {
            scalebar::draw(&mut frame, &vp, units, true);
        }
        self.drawn = Some(vp);
        // The state as text, not structuredContent: a client that reads
        // that alone would never show the agent the map.
        let mut out = vec![
            Content::Png(frame.small_png()?),
            Content::Text(self.state(&vp).to_string()),
        ];
        if let Some(c) = self
            .lra
            .as_ref()
            .filter(|_| a.curve)
            .and_then(LraView::curve)
        {
            let w = vp.w;
            let plot =
                super::curve::still(&c, (w, super::curve::still_height(w)), self.base.theme());
            out.insert(1, Content::Png(plot.small_png()?));
        }
        let shown = self.lra.as_ref().and_then(LraView::shown);
        let heat = shown.filter(|_| a.type_heatmap);
        if let Some(heat) =
            heat.and_then(|on| lra_layer::type_heat::still(on, vp.w, self.base.theme()))
        {
            let at = out.len() - 1;
            out.insert(at, Content::Png(heat.small_png()?));
        }
        Ok(out)
    }

    /// The window asked for: a box, the whole tissue, a batch, or the one
    /// shown moved and zoomed.
    fn window(&self, a: &MapArgs) -> anyhow::Result<Rect> {
        let geom = &self.base.geom;
        let mut window = self.window;
        if let Some([x0, y0, x1, y1]) = a.bbox {
            window = Rect::from_corners(x0, y0, x1, y1);
        } else if a.fit == Some(true) {
            window = geom.bounds().pad(FIT_MARGIN);
        } else if let Some(name) = &a.batch {
            let tile = geom
                .tiles
                .iter()
                .find(|t| *t.name == **name)
                .ok_or_else(|| {
                    let names: Vec<&str> = geom.tiles.iter().map(|t| &*t.name).collect();
                    anyhow::anyhow!("no batch {name:?}; batches: {}", names.join(", "))
                })?;
            window = tile.bounds.pad(FIT_MARGIN);
        }
        if a.center.is_some() || a.zoom.is_some() {
            let w = window;
            let (cx, cy) = match a.center {
                Some([x, y]) => (x, y),
                None => (0.5 * (w.x0 + w.x1), 0.5 * (w.y0 + w.y1)),
            };
            let zoom = a.zoom.unwrap_or(1.);
            anyhow::ensure!(zoom > 0., "zoom {zoom}: above 1 zooms in, below 1 out");
            let (hw, hh) = (0.5 * w.width() / zoom, 0.5 * w.height() / zoom);
            window = Rect::from_corners(cx - hw, cy - hh, cx + hw, cy + hh);
        }
        let (w, h) = (window.width(), window.height());
        anyhow::ensure!(
            w.is_finite() && h.is_finite() && w > 0. && h > 0.,
            "window {:?}: no area to draw",
            rect(window)
        );
        Ok(window)
    }

    /// The window in a frame `width` wide, as tall as the window's shape.
    fn viewport(&self, width: usize) -> Viewport {
        let w = width.clamp(1, MAX_SIDE);
        Viewport::fit(self.window, w, self.window.height_at(w).min(MAX_SIDE))
    }

    fn style(&self) -> Style<'_> {
        Style {
            layer: self.layer,
            edges: self.edges.then_some(self.edges_shown),
            focus: self.focus(),
            theme: self.base.theme(),
            point: self.point,
            look: self.look,
        }
    }

    fn render(&self, vp: &Viewport) -> super::render::Frame {
        let lra = self.lra.as_ref().filter(|_| self.pair_drawn);
        let drawn = lra.and_then(|v| v.map_drawn(&self.base, self.edges, self.point, self.look));
        if let Some((level, style, gene)) = drawn {
            return self.base.render(level, &style, gene, vp);
        }
        self.base
            .render(self.level(), &self.style(), self.gene.as_ref(), vp)
    }

    /// The lra pair the map draws, when it draws one alone.
    fn pair_on_map(&self) -> Option<&lra_layer::OnMap> {
        let v = self
            .lra
            .as_ref()
            .filter(|v| self.pair_drawn && !v.together)?;
        v.shown()
    }

    /// The view as someone following the server sees it.
    fn followed(&self) -> super::Followed {
        let comm = &self.level().comm;
        let round = match drawn(self.show, self.at, self.round.as_ref()) {
            (_, _, Some(path)) => Some(shown_path(path)),
            _ => None,
        };
        super::Followed {
            run: shown_path(Path::new(&self.base.run.prefix)),
            level: self.base.run.levels[self.at].tag.clone(),
            round,
            show: self.show,
            layer: self.layer.to_string(),
            focus: super::focused(self.focus())
                .iter()
                .map(|&c| super::focus_name(comm, c).into())
                .collect(),
            gene: self
                .gene
                .as_ref()
                .and_then(GeneMap::expression_feature)
                .map(String::from),
            deviation: self.deviation_shown().cloned(),
            source: self.source,
            clip: self.clip,
            edges: self.edges,
            edges_shown: self.edges_shown,
            heterotypic_colour: self.look.heterotypic.map(hex),
            edge_width: self.look.edge_width,
            point_size: self.point,
            point_alpha: self.look.point_alpha,
            bbox: rect(self.window),
        }
    }

    /// What the map shows: enough to read it and to ask for another.
    fn state(&self, vp: &Viewport) -> Value {
        let comm = &self.level().comm;
        let theme = self.base.theme();
        let ramp = |title: String, layer: Layer| {
            json!({
                "ramp": title,
                "low": hex(layer.ramp(theme).at(0.)),
                "high": hex(layer.ramp(theme).at(1.)),
            })
        };
        let legend = match (&self.gene, self.layer) {
            // the map's own ramp: diverging from `−top` when signed
            (Some(g), _) => json!({
                "ramp": g.title(),
                "low": hex(g.ramp(theme).at(0.)),
                "middle": g.scale.signed().then(|| hex(g.ramp(theme).at(0.5))),
                "high": hex(g.ramp(theme).at(1.)),
                "bottom": g.bottom_label(),
                "top": g.top_label(),
            }),
            (None, Layer::Argmax | Layer::Soft) => json!({"groups": self.groups()}),
            (None, layer) => ramp(layer.legend_title(), layer),
        };
        let focus: Vec<String> = super::focused(self.focus())
            .iter()
            .map(|&c| super::focus_name(comm, c))
            .collect();
        if let Some(state) = self.together_state(vp) {
            return state;
        }
        if let Some(on) = self.pair_on_map() {
            let show = self.lra.as_ref().map_or(PairShow::Classes, |v| v.show);
            let legend = match show {
                PairShow::Classes => json!({"groups": on.legend().iter().map(|(name, colour, n)| {
                    json!({"group": name, "colour": hex(*colour), "cells": n})
                }).collect::<Vec<_>>()}),
                show => {
                    let estimator = self
                        .lra
                        .as_ref()
                        .map_or_else(Default::default, |v| v.filter().estimator);
                    match on.gene(&self.base, show, estimator) {
                        Some(gene) => json!({
                            "ramp": gene.title(),
                            "low": hex(gene.ramp(theme).at(0.)),
                            "middle": gene.scale.signed().then(|| hex(gene.ramp(theme).at(0.5))),
                            "high": hex(gene.ramp(theme).at(1.)),
                            "bottom": gene.bottom_label(),
                            "top": gene.top_label(),
                            "estimate": show.read_by(estimator).map(|e| super::value_name(&e)),
                        }),
                        None => {
                            json!({"note": "the potential outcomes are not read yet: view_lra show draws them"})
                        }
                    }
                }
            };
            return self.lra_frame(vp, json!({
                "pair": format!("{}:{}", on.ligand, on.receptor),
                "pair_show": super::value_name(&show),
                "pair_colours": self.lra.as_ref().map(|v| v.colours().to_string()),
                "threshold": on.map.threshold,
                "competence": on.map.competence,
                "legend": legend,
                "note": "the lra pair is drawn; view_map with level, round, show, layer, focus or gene draws groups again, view_lra pair: \"\" too",
            }));
        }
        json!({
            "run": self.base.run.name(),
            "level": self.base.run.levels[drawn(self.show, self.at, self.round.as_ref()).1].tag,
            "show": super::value_name(&self.show),
            "round": self.round.as_ref().map(|r| shown_path(&r.path)),
            "k": comm.k,
            "layer": self.layer.to_string(),
            "focus": focus,
            "gene": self.gene.as_ref().filter(|g| g.expression_feature().is_some()).map(|g| json!({
                "feature": g.feature, "source": g.source.name(), "clip": g.clip,
            })),
            "deviation": self.deviation_state(),
            "edges": self.edges,
            "edges_shown": super::value_name(&self.edges_shown),
            "links": self.links_shown(vp),
            "heterotypic_colour": self.look.heterotypic.map(hex),
            "edge_width": self.look.edge_width,
            "point_size": self.point,
            "point_alpha": self.look.point_alpha,
            "theme": super::value_name(&theme),
            "image": [vp.w, vp.h],
            "window": rect(vp.window()),
            "units_per_px": vp.upp,
            "scale": super::scalebar::per_pixel(self.base.units, vp.upp),
            "background": hex(theme.background()),
            "dimmed": hex(theme.dimmed()),
            "legend": legend,
        })
    }

    /// With edges on a round's grouping: the colour of links between two
    /// groups, and how many are within one group
    /// (isotypic) and between two (heterotypic), on the tissue and with
    /// both ends in the window.
    fn links_shown(&self, vp: &Viewport) -> Value {
        let level = self.level();
        let Some(links) = level.edges.as_ref().filter(|_| self.edges) else {
            return Value::Null;
        };
        let window = vp.window();
        let (x, y) = (&self.base.geom.x, &self.base.geom.y);
        let inside = |i: u32| window.contains(x[i as usize], y[i as usize]);
        let (a, b) = (&links.edges.a, &links.edges.b);
        let Some((iso_in, hetero_in)) = links.ends_count(|e| inside(a[e]) && inside(b[e])) else {
            return Value::Null;
        };
        let (iso, hetero) = links.kinds;
        json!({
            "heterotypic_colour": hex(self.look.heterotypic_on(self.base.theme())),
            "tissue": {"isotypic": iso, "heterotypic": hetero},
            "window": {"isotypic": iso_in, "heterotypic": hetero_in},
        })
    }

    fn markers(&mut self, a: MarkersArgs) -> anyhow::Result<Vec<Content>> {
        let id = group_id(&a.group)?;
        let focus = super::parse_focus(
            std::slice::from_ref(&id),
            &self.level().comm,
            self.level().grouping,
        )?;
        let c = focus.iter().position(|&f| f).expect("one group named");
        // A round's groupings come with theirs.
        let (base, level) = self.parts();
        base.load_features(level)?;
        let level = self.level();
        let rates = level.features.as_ref().expect("just loaded");
        let top: Vec<Value> = rates
            .top(c, a.n.unwrap_or(markers::TOP))
            .into_iter()
            .map(|m| json!({"feature": m.name, "symbol": markers::symbol(&m.name), "fold": m.fold}))
            .collect();
        Ok(vec![Content::Json(json!({
            "group": super::focus_name(&level.comm, c),
            "name": level.comm.name(c),
            "cells": level.comm.sizes[c],
            "fold": "rate in the group over the mean rate in the others, among features at or above the group's median rate",
            "markers": top,
        }))])
    }

    fn cell(&mut self, a: CellArgs) -> anyhow::Result<Vec<Content>> {
        let geom = &self.base.geom;
        let i = match (a.name, a.px, a.at) {
            (Some(name), None, None) => *geom
                .index
                .get(name.as_str())
                .ok_or_else(|| anyhow::anyhow!("no cell {name:?}"))?,
            (None, Some([px, py]), None) => {
                let vp = self
                    .drawn
                    .ok_or_else(|| anyhow::anyhow!("px: no map drawn yet; call view_map"))?;
                self.nearest(vp.to_world(px, py), self.base.spacing.max(2. * vp.upp))?
            }
            (None, None, Some([x, y])) => self.nearest((x, y), self.base.spacing)?,
            _ => anyhow::bail!("give one of name, px or at"),
        };
        let comm = &self.level().comm;
        let group = comm.cluster[i];
        let props: Vec<Value> = comm
            .top_props(i, 3)
            .into_iter()
            .map(|(c, p)| json!({"group": super::focus_name(comm, c), "p": p}))
            .collect();
        Ok(vec![Content::Json(json!({
            "cell": geom.names[i],
            "batch": (geom.tiles.len() > 1).then(|| &geom.tiles[geom.batch[i] as usize].name),
            "at": [geom.x[i], geom.y[i]],
            "group": (group != NO_CLUSTER).then(|| super::focus_name(comm, group as usize)),
            "propensity": props,
            "entropy": comm.entropy.as_ref().map(|h| h[i] as f32 / 255.),
        }))])
    }

    fn nearest(&self, at: (f32, f32), radius: f32) -> anyhow::Result<usize> {
        let geom = &self.base.geom;
        self.base
            .grid
            .nearest(&geom.x, &geom.y, at, radius)
            .ok_or_else(|| anyhow::anyhow!("no cell within {radius} of {at:?}"))
    }

    /// Write the view's figures by running the `pinto view` command that
    /// draws them, so the project's records (`runall.sh`, `INDEX.tsv`)
    /// can make them again.
    fn export(&mut self, a: ExportArgs, cx: &Call) -> anyhow::Result<Vec<Content>> {
        let e = self.export_still(&a)?;
        let outputs: Vec<std::path::PathBuf> = e.wrote.iter().map(Into::into).collect();
        cx.run_making(crate::tui::own_command(&e.args)?, &outputs, &e.summary)?;
        let mut reply = json!({
            "wrote": e.wrote,
            // What draws the same files again, without an agent.
            "command": crate::tui::pinto_line(&e.args),
        });
        if let Some(size) = e.image {
            reply["image"] = json!(size);
        }
        Ok(vec![Content::Json(reply)])
    }

    /// [`Open::export_still`] for `plot: estimates`: the `pinto view` command
    /// that draws every pair of its tables, which no pair selected need
    /// precede, in the view's theme.
    fn export_estimates(
        &self,
        a: &ExportArgs,
        e: &super::pair_plot::EstimatesSettings,
        (png, pdf): (Option<String>, Option<String>),
    ) -> anyhow::Result<Export> {
        let figure = a.figure()?;
        let mut args = vec![
            "view".to_string(),
            shown_path(Path::new(&self.base.run.prefix)),
        ];
        let mut flag = |name: &str, value: Option<String>| {
            args.push(value.map_or_else(|| name.into(), |v| crate::tui::flag_value(name, v)));
        };
        for (name, path) in [("--png", &png), ("--pdf", &pdf)] {
            if let Some(path) = path {
                flag(name, Some(path.clone()));
            }
        }
        if let Some(w) = a.width {
            flag("--width", Some(w.to_string()));
        }
        flag("--theme", Some(super::value_name(&self.style().theme)));
        for (name, value) in e.flags().into_iter().chain(figure.flags()) {
            flag(name, value);
        }
        // already as the records show it
        let tsv = e.tsv.clone();
        let wrote: Vec<String> = png.into_iter().chain(pdf).chain(tsv).collect();
        let tables = e
            .tables
            .as_ref()
            .map_or_else(|| self.base.run.tables().len(), Vec::len);
        let grid = e.panels.unwrap_or_else(|| super::estimates::grid(tables));
        let w = a.width.unwrap_or(2400);
        Ok(Export {
            args,
            wrote,
            summary: format!(
                "lra {} against {} over the pairs of {} tables, {}",
                e.y.column(),
                e.x.column(),
                tables,
                self.base.run.name()
            ),
            image: (!figure.sized()).then_some([w, super::estimates_plot::still_height(w, grid)]),
        })
    }

    /// The `pinto view` command [`Open::export`] runs for `a`, and what it
    /// tells of it, checked as it checks `a`.
    pub(super) fn export_still(&self, a: &ExportArgs) -> anyhow::Result<Export> {
        // The pair drawn, or a plot of the selected pair: asked for as the
        // command line asks, and refused as it would be.
        let plot = a.checked_plot()?;
        let dose_estimate = a.dose_estimate(&plot)?;
        let shown = |p: Option<&String>| p.map(|p| shown_path(Path::new(p)));
        let (png, pdf) = (shown(a.png.as_ref()), shown(a.pdf.as_ref()));
        let plot = match plot {
            Plot::Pair(p) => p,
            Plot::Estimates(e) => {
                anyhow::ensure!(
                    a.outcomes.is_none(),
                    "outcomes: the potential outcomes are one drawn lra pair's, not a plot's"
                );
                return self.export_estimates(a, &e, (png, pdf));
            }
        };
        let mut vp = self.viewport(a.width.unwrap_or(2400));
        let lra = self.lra.as_ref();
        anyhow::ensure!(
            !plot.replaces_map() || lra.and_then(LraView::selected_row).is_some(),
            "plot: no lra pair selected; view_lra pair first"
        );
        let mut pair = lra
            .filter(|_| plot.replaces_map() || self.pair_drawn)
            .and_then(|v| v.still_pair(plot.clone()));
        let outcomes = shown(a.outcomes.as_ref());
        anyhow::ensure!(
            outcomes.is_none()
                || (pair.as_ref().is_some_and(|p| p.plot == PairPlot::Map)
                    && !lra.is_some_and(|v| v.together)),
            "outcomes: the potential outcomes are one drawn lra pair's, not a plot's or \
             pairs drawn together; view_lra pair first"
        );
        if let Some(p) = pair.as_mut() {
            p.outcomes = outcomes.as_deref().map(Path::new);
            p.figure = a.figure()?;
            p.estimator = dose_estimate.or(p.estimator);
        }
        let w = vp.w;
        let height = match &plot {
            PairPlot::Map => None,
            PairPlot::Curve => Some(super::curve::still_height(w)),
            PairPlot::Propensity(_) => Some(super::propensity_plot::still_height(w)),
            PairPlot::Dose(d) => {
                let communities = super::still::link_communities(
                    d.communities.as_deref(),
                    &self.base.run.manifest,
                )?;
                // a panel per scope the request fits, as the still draws it
                let panels = match lra {
                    Some(v) => v
                        .dose_request(
                            &self.base.run.manifest,
                            d.scale.scale(),
                            &Default::default(),
                            Default::default(),
                            &communities,
                        )?
                        .scopes
                        .len(),
                    None => 1 + communities.len(),
                };
                Some(super::dose_plot::still_height(w, panels))
            }
        };
        if let Some(h) = height {
            vp = Viewport::fit(vp.window(), w, h);
        }
        let round = match drawn(self.show, self.at, self.round.as_ref()) {
            (show, _, Some(path)) => Some((lupin::absolute(path), show)),
            _ => None,
        };
        let still = super::Still {
            base: &self.base,
            prefix: &shown_path(Path::new(&self.base.run.prefix)),
            units: "auto",
            level: self.level(),
            style: self.style(),
            round: round.as_ref().map(|(path, show)| (path.as_path(), *show)),
            gene: self.gene.as_ref(),
            pair,
            vp,
            window: vp.window(),
        };
        let tsv = still
            .pair
            .as_ref()
            .and_then(|p| p.plot.tsv().map(String::from));
        let wrote: Vec<&String> = png
            .iter()
            .chain(&pdf)
            .chain(&outcomes)
            .chain(&tsv)
            .collect();
        let summary = match &still.pair {
            Some(p) => {
                let what = match p.plot {
                    PairPlot::Map => "lra pair",
                    PairPlot::Curve => "lra curve of",
                    PairPlot::Propensity(_) => "lra response by propensity of",
                    PairPlot::Dose(_) => "lra response by dose of",
                };
                format!("{what} {} on {}", p.name, self.base.run.name())
            }
            None => format!(
                "{} of {} {}",
                still.style.layer,
                self.base.run.name(),
                self.level().comm.tag
            ),
        };
        Ok(Export {
            args: still.args(png.as_deref(), pdf.as_deref()),
            wrote: wrote.into_iter().cloned().collect(),
            summary,
            // a sized figure's PNG is its page's pixels, not the viewport's
            image: (!still.pair.as_ref().is_some_and(|p| p.figure.sized())).then_some([vp.w, vp.h]),
        })
    }
}

/// `look` after `a`: a heterotypic colour of "" is the
/// page's text again.
fn next_look(mut look: FigureLook, a: &MapArgs) -> anyhow::Result<FigureLook> {
    match a.heterotypic_colour.as_deref() {
        Some("") => look.heterotypic = None,
        Some(c) => {
            look.heterotypic = Some(super::args::parse_colour(c).map_err(anyhow::Error::msg)?)
        }
        None => {}
    }
    if let Some(w) = a.edge_width {
        look.edge_width = super::args::check_edge_width(w).map_err(anyhow::Error::msg)?;
    }
    if let Some(x) = a.point_alpha {
        look.point_alpha = super::args::check_point_alpha(x).map_err(anyhow::Error::msg)?;
    }
    Ok(look)
}

/// What the map draws, as told apart from what else it could: what is
/// shown, of which level, from which round.
fn drawn(show: Show, at: usize, round: Option<&Round>) -> (Show, usize, Option<&Path>) {
    match (show, round) {
        (Show::Types | Show::Clusters, Some(r)) => (show, r.level, Some(&r.path)),
        _ => (Show::Communities, at, None),
    }
}

/// `v` as `--focus` spells a group: a name, or a number.
fn group_id(v: &Value) -> anyhow::Result<Box<str>> {
    match v {
        Value::String(s) => Ok(s.as_str().into()),
        Value::Number(n) => Ok(n.to_string().into()),
        _ => anyhow::bail!("group {v}: a name or a number"),
    }
}

fn value_enum<T: ValueEnum>(s: &str, what: &str) -> anyhow::Result<T> {
    T::from_str(s, true).map_err(|_| {
        let names = crate::util::cli::choices::<T>().join(", ");
        anyhow::anyhow!("{what} {s:?}: one of {names}")
    })
}

pub(super) fn rect(r: Rect) -> [f32; 4] {
    [r.x0, r.y0, r.x1, r.y1]
}
