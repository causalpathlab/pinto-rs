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

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct ExportArgs {
    png: Option<String>,
    pdf: Option<String>,
    width: Option<usize>,
    overwrite: bool,
    curve: bool,
    /// A TSV path for the drawn pair's receivers' potential outcomes, every
    /// estimate (`--pair-outcomes`).
    outcomes: Option<String>,
    /// The selected pair's response by dose group against the propensity
    /// (`--by-propensity`), in place of the map.
    by_propensity: bool,
    propensity_quantiles: Option<Vec<f64>>,
    /// Dose groups, 2 to 6 (2 by default).
    dose_groups: Option<u8>,
    /// aipw (default) or observed.
    arm_curves: Option<String>,
    bandwidth: Option<f64>,
    receiver_type: Option<String>,
    /// A TSV path for its curves.
    propensity_tsv: Option<String>,
    /// The selected pair's doubly robust response by dose
    /// (`--dose-response`), in place of the map.
    dose_response: bool,
    /// log (default), sqrt or raw.
    dose_scale: Option<String>,
    dose_bins: Option<usize>,
    min_dosed: Option<usize>,
    /// Draw the unadjusted curve (default true).
    unadjusted: Option<bool>,
    /// Draw the marginal dose density, ticks at the dosed receivers'
    /// doses (default true).
    marginal_density: Option<bool>,
    /// all, or comma-separated link communities.
    link_communities: Option<String>,
    /// A TSV path for its curves, points and bins.
    dose_tsv: Option<String>,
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
        let next = self.next(&a)?;
        self.commit(next);
        if regroup {
            self.pair_drawn = false;
        }
        if let Some(theme) = a.theme.as_deref() {
            let theme: Theme = value_enum(theme, "theme")?;
            if let Some(v) = self.lra.as_mut() {
                v.retheme(theme);
            }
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
        anyhow::ensure!(a.png.is_some() || a.pdf.is_some(), "give png, pdf or both");
        let paths: Vec<&Path> = [a.png.as_deref(), a.pdf.as_deref(), a.outcomes.as_deref()]
            .into_iter()
            .flatten()
            .map(Path::new)
            .collect();
        // Only figures and the outcomes table are written, so no other file
        // (a script, a config, a run's .json) can be written over.
        for (path, ext) in [(&a.png, "png"), (&a.pdf, "pdf"), (&a.outcomes, "tsv")] {
            if let Some(path) = path {
                let ok = Path::new(path)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case(ext));
                anyhow::ensure!(ok, "{ext} {path:?}: a .{ext} file");
            }
        }
        for p in &paths {
            anyhow::ensure!(
                a.overwrite || !p.exists(),
                "{} exists; give another path, or overwrite",
                shown_path(p)
            );
        }
        let mut vp = self.viewport(a.width.unwrap_or(2400));
        let shown = |p: Option<&String>| p.map(|p| shown_path(Path::new(p)));
        let (png, pdf) = (shown(a.png.as_ref()), shown(a.pdf.as_ref()));
        // The pair drawn, or with `curve` the selected pair's curve.
        let lra = self.lra.as_ref();
        let selected = lra.and_then(LraView::selected_row);
        anyhow::ensure!(
            !a.curve || selected.is_some(),
            "curve: no lra pair selected; view_lra pair first"
        );
        anyhow::ensure!(
            !a.by_propensity || selected.is_some(),
            "by_propensity: no lra pair selected; view_lra pair first"
        );
        anyhow::ensure!(
            !a.dose_response || selected.is_some(),
            "dose_response: no lra pair selected; view_lra pair first"
        );
        anyhow::ensure!(
            [a.curve, a.by_propensity, a.dose_response]
                .iter()
                .filter(|&&b| b)
                .count()
                <= 1,
            "curve, by_propensity and dose_response are three plots: give one"
        );
        anyhow::ensure!(
            a.by_propensity
                || (a.propensity_quantiles.is_none()
                    && a.dose_groups.is_none()
                    && a.arm_curves.is_none()
                    && a.receiver_type.is_none()
                    && a.propensity_tsv.is_none()),
            "propensity_quantiles, dose_groups, arm_curves, receiver_type and propensity_tsv \
             go with by_propensity"
        );
        anyhow::ensure!(
            a.dose_response
                || (a.dose_scale.is_none()
                    && a.dose_bins.is_none()
                    && a.min_dosed.is_none()
                    && a.unadjusted.is_none()
                    && a.marginal_density.is_none()
                    && a.link_communities.is_none()
                    && a.dose_tsv.is_none()),
            "dose_scale, dose_bins, min_dosed, unadjusted, marginal_density, link_communities and dose_tsv \
             go with dose_response"
        );
        anyhow::ensure!(
            a.bandwidth.is_none() || a.by_propensity || a.dose_response,
            "bandwidth goes with by_propensity or dose_response"
        );
        let outcomes = shown(a.outcomes.as_ref());
        let plot = a.curve || a.by_propensity || a.dose_response;
        let mut pair = lra
            .filter(|_| plot || self.pair_drawn)
            .and_then(|v| v.still_pair(plot));
        let mut dose_panels = 0;
        if a.dose_response {
            let scale = match a.dose_scale.as_deref() {
                None => super::args::DoseScaleShown::default(),
                Some(m) => clap::ValueEnum::from_str(m, true)
                    .map_err(|_| anyhow::anyhow!("dose_scale {m:?}: log, sqrt or raw"))?,
            };
            let plain = super::still::DoseResponseArgs::default();
            let communities = super::still::link_communities(
                a.link_communities.as_deref(),
                &self.base.run.manifest,
            )?;
            // the table's own community is its first panel, not another
            let own = lra.and_then(|v| v.drawn_options().link_community);
            dose_panels = 1 + communities.iter().filter(|&&k| Some(k) != own).count();
            if let Some(p) = pair.as_mut() {
                p.curve = false;
                p.dose_response = Some(super::still::DoseResponseArgs {
                    scale,
                    bins: a.dose_bins.unwrap_or(plain.bins),
                    min_dosed: a.min_dosed.unwrap_or(plain.min_dosed),
                    unadjusted: a.unadjusted.unwrap_or(plain.unadjusted),
                    marginal_density: a.marginal_density.unwrap_or(plain.marginal_density),
                    link_communities: a.link_communities.clone(),
                    bandwidth: a.bandwidth,
                    tsv: shown(a.dose_tsv.as_ref()),
                });
            }
        }
        if a.by_propensity {
            let mode = match a.arm_curves.as_deref() {
                None => super::args::ArmCurvesShown::default(),
                Some(m) => clap::ValueEnum::from_str(m, true)
                    .map_err(|_| anyhow::anyhow!("arm_curves {m:?}: aipw or observed"))?,
            };
            let groups = a.dose_groups.unwrap_or(2);
            anyhow::ensure!(
                (2..=6).contains(&groups),
                "dose_groups {groups}: give 2 to 6"
            );
            if let Some(p) = pair.as_mut() {
                p.curve = false;
                p.by_propensity = Some(super::still::ByPropensity {
                    quantiles: a.propensity_quantiles.clone(),
                    groups,
                    mode,
                    bandwidth: a.bandwidth,
                    receiver_type: a.receiver_type.clone(),
                    tsv: shown(a.propensity_tsv.as_ref()),
                });
            }
        }
        anyhow::ensure!(
            outcomes.is_none()
                || (pair.as_ref().is_some_and(|p| {
                    !p.curve && p.by_propensity.is_none() && p.dose_response.is_none()
                }) && !lra.is_some_and(|v| v.together)),
            "outcomes: the potential outcomes are one drawn lra pair's, not the curve's, \
             the by-propensity or by-dose plot's, or pairs drawn together; view_lra pair first"
        );
        if let Some(p) = pair.as_mut() {
            p.outcomes = outcomes.as_deref().map(Path::new);
        }
        if a.curve {
            let w = vp.w;
            vp = Viewport::fit(vp.window(), w, super::curve::still_height(w));
        }
        if a.by_propensity {
            let w = vp.w;
            vp = Viewport::fit(vp.window(), w, super::arm_plot::still_height(w));
        }
        if a.dose_response {
            let w = vp.w;
            vp = Viewport::fit(
                vp.window(),
                w,
                super::dose_plot::still_height(w, dose_panels),
            );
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
        let tsv = still.pair.as_ref().and_then(|p| {
            p.by_propensity
                .as_ref()
                .and_then(|b| b.tsv.clone())
                .or_else(|| p.dose_response.as_ref().and_then(|d| d.tsv.clone()))
        });
        let wrote: Vec<&String> = png
            .iter()
            .chain(&pdf)
            .chain(&outcomes)
            .chain(&tsv)
            .collect();
        let summary = match &still.pair {
            Some(p) if p.curve => format!("lra curve of {} on {}", p.name, self.base.run.name()),
            Some(p) if p.by_propensity.is_some() => format!(
                "lra response by propensity of {} on {}",
                p.name,
                self.base.run.name()
            ),
            Some(p) if p.dose_response.is_some() => format!(
                "lra response by dose of {} on {}",
                p.name,
                self.base.run.name()
            ),
            Some(p) => format!("lra pair {} on {}", p.name, self.base.run.name()),
            None => format!(
                "{} of {} {}",
                still.style.layer,
                self.base.run.name(),
                self.level().comm.tag
            ),
        };
        let outputs: Vec<std::path::PathBuf> = wrote.iter().map(Into::into).collect();
        let args = still.args(png.as_deref(), pdf.as_deref());
        cx.run_making(crate::tui::own_command(&args)?, &outputs, &summary)?;
        Ok(vec![Content::Json(json!({
            "wrote": wrote,
            "image": [vp.w, vp.h],
            // What draws the same files again, without an agent.
            "command": still.command(png.as_deref(), pdf.as_deref()),
        }))])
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
