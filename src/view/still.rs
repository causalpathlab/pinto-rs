//! Writing a still figure of a view to a file, without a terminal.

use super::args::{EdgesShown, Show, ViewArgs};
use super::arm_plot;
use super::color::{hex, Theme};
use super::data::Rect;
use super::dose_plot;
use super::gene::{GeneMap, Source};
use super::legend_swatch;
use super::markers;
use super::render::{Frame, Layer, Style, Viewport};
use super::thousands;
use super::{
    color, curve, data, focused, ids, legend_line, lra, parse_focus, pdf, scalebar, value_name,
    Base, Level, FIT_MARGIN,
};
use anyhow::Context as _;
use legume_numeric::matrix::common_io::mkdir_parent;
use std::path::Path;
use std::time::Instant;

pub(super) fn write_still(args: &ViewArgs) -> anyhow::Result<()> {
    // Without a terminal to ask, `auto` means dark.
    let theme = args.theme.unwrap_or(Theme::Dark);
    let typed = args.type_heatmap || args.type_pair.is_some();
    anyhow::ensure!(
        args.pair_outcomes.is_none() || args.pair.is_some(),
        "--pair-outcomes writes one lra pair's potential outcomes: give --pair"
    );
    if let Some(pair) = args.pair.as_deref() {
        anyhow::ensure!(
            args.pair_outcomes.is_none()
                || !(args.curve || args.by_propensity || args.dose_response || pair.contains(',')),
            "--pair-outcomes writes one pair drawn on the map: not with --curve, \
             --by-propensity, --dose-response or several pairs"
        );
        anyhow::ensure!(
            !(args.curve && typed),
            "--curve draws the pair's curve alone: drop --type-heatmap and --type-pair"
        );
        anyhow::ensure!(
            args.type_pair.is_none() || args.edges || args.type_heatmap,
            "--type-pair leaves the pair's links to one type pair: give --edges to draw them"
        );
        return write_pair_still(args, theme, pair);
    }
    anyhow::ensure!(
        !(args.curve || typed || args.lra_cell_types.is_some()),
        "--curve, --type-heatmap, --type-pair and --lra-cell-types draw an lra pair: give --pair"
    );
    let base = Base::load(args.prefix(), &args.units, theme)?;
    let mut level = match args.show {
        Show::Communities => base.level(base.run.level_index(args.level.as_deref())?, false)?,
        show => {
            let path = args.round.as_deref().ok_or_else(|| {
                anyhow::anyhow!("--show {show:?} needs --round FILE (a lupin round)")
            })?;
            let round = base.round(std::path::Path::new(path))?;
            if show == Show::Types {
                round.types
            } else {
                round.clusters
            }
        }
    };
    if let Layer::Community(c) = args.layer {
        anyhow::ensure!(c < level.comm.k, "C{c}: level has K={}", level.comm.k);
    }
    if args.structure {
        return write_structure_still(args, &base, &level, theme);
    }
    // A round's grouping's links: the level's, by the groups of their ends.
    if args.edges {
        base.load_edges(&mut level)?;
    }

    let vp = still_viewport(args, &base)?;
    let focus = args
        .focus
        .as_deref()
        .map(|ids| parse_focus(ids, &level.comm, level.grouping))
        .transpose()?;
    // The PDF lists the focused groups' markers, when the level has them.
    let has_markers = base.run.levels[level.index].feature_community.is_some();
    if focus.is_some() && args.pdf.is_some() && has_markers {
        base.load_features(&mut level)?;
    }
    let style = Style {
        layer: args.layer,
        edges: args.edges.then_some(args.edges_shown),
        focus: focus.as_deref(),
        theme,
        point: args.point_size,
        look: args.look(),
    };
    let gene = match (super::deviation::asked(args), args.gene.as_deref()) {
        (Some(pick), _) => {
            let on = super::deviation::OnMap::open(&pick.path, &base.geom)?;
            Some(on.map(&pick, args.clip, &base.grid, base.geom.n())?)
        }
        (None, Some(feature)) => {
            let source = if args.expected {
                Source::Expected
            } else {
                Source::Observed
            };
            let g = base.gene(&mut level, feature, source, args.clip)?;
            if g.fell_back(source) {
                eprintln!("no data file found for this run; showing the model-expected level");
            }
            Some(g)
        }
        (None, None) => None,
    };

    let t = Instant::now();
    write_outputs(
        &base,
        &level,
        &style,
        gene.as_ref(),
        &vp,
        args.png.as_deref().map(Path::new),
        args.pdf.as_deref().map(Path::new),
    )?;
    let took = t.elapsed();
    print_written(args);
    let scale = scalebar::per_pixel(base.units, vp.upp);
    println!("{}×{}, {scale}, in {took:.2?}", vp.w, vp.h);
    if matches!(args.layer, Layer::Argmax | Layer::Soft) {
        for &c in &level.comm.by_size {
            println!("{}", legend_line(&level.comm, c, level.palette[c]));
        }
    }
    Ok(())
}

/// The map's viewport for a still: `--bbox`, else the whole tissue, at
/// `--width` and `--height` (else the height that keeps its aspect).
fn still_viewport(args: &ViewArgs, base: &Base) -> anyhow::Result<Viewport> {
    let window = match args.bbox.as_deref() {
        Some(&[x0, y0, x1, y1]) => Rect::from_corners(x0, y0, x1, y1),
        Some(v) => anyhow::bail!("--bbox takes 4 numbers X0,Y0,X1,Y1, got {}", v.len()),
        None => base.geom.bounds().pad(FIT_MARGIN),
    };
    let w = args.width.max(1);
    let h = args.height.unwrap_or_else(|| window.height_at(w));
    Ok(Viewport::fit(window, w, h))
}

/// The link communities `--link-communities` names: `all`, every one the
/// run at `manifest` records, else the comma-separated list; none without it.
pub(super) fn link_communities(spec: Option<&str>, manifest: &Path) -> anyhow::Result<Vec<i64>> {
    use crate::lr_activity::ligand_effect::link_community_scope::recorded_link_community_sizes;
    let Some(spec) = spec.map(str::trim) else {
        return Ok(Vec::new());
    };
    if spec.eq_ignore_ascii_case("all") {
        let mut ks: Vec<i64> = recorded_link_community_sizes(&manifest.to_string_lossy())?
            .into_iter()
            .map(|s| s.link_community)
            .collect();
        ks.sort_unstable();
        return Ok(ks);
    }
    spec.split(',')
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(|k| {
            k.parse::<i64>()
                .map_err(|_| anyhow::anyhow!("--link-communities {k:?}: give all, or numbers"))
        })
        .collect()
}

/// Say each file a still wrote.
fn print_written(args: &ViewArgs) {
    let outputs = [
        args.png.as_deref(),
        args.pdf.as_deref(),
        args.pair_outcomes.as_deref(),
    ];
    for out in outputs.into_iter().flatten() {
        println!("wrote {out}");
    }
}

/// The lra layer for `--pair`: the table `--lra-table` names, else the
/// run's first, with `pair` selected.
fn pair_layer(run: &data::Run, args: &ViewArgs, pair: &str) -> anyhow::Result<lra::LraView> {
    let table = args.lra_table.as_deref();
    let tables = match table {
        Some(path) => vec![lra::TableRef::at(Path::new(path), run)],
        None => run.tables(),
    };
    let mut view = lra::LraView::new(tables)?.ok_or_else(|| {
        anyhow::anyhow!(
            "--pair: the run has no lra table; run `pinto lra --from {}` first, or give \
             --lra-table",
            run.manifest.display()
        )
    })?;
    view.set_cell_types(args.lra_cell_types.clone())?;
    view.select(pair)?;
    Ok(view)
}

/// `--pair`: the pair on the map, or with `--curve` its curve (which needs
/// only the run, not its cells), as a PNG and/or a PDF figure.
fn write_pair_still(args: &ViewArgs, theme: Theme, pair: &str) -> anyhow::Result<()> {
    let t = Instant::now();
    // the pairs named, once each; two or more are drawn together
    let mut names: Vec<&str> = Vec::new();
    for name in pair.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.len() > 1 {
        return write_pairs_together(args, theme, &names, t);
    }
    let pair = names.first().copied().unwrap_or(pair);
    if args.dose_response {
        anyhow::ensure!(
            !args.curve && !args.by_propensity,
            "--dose-response, --by-propensity and --curve are three plots: give one"
        );
        let run = data::Run::open(args.prefix())?;
        let view = pair_layer(&run, args, pair)?;
        let communities = link_communities(args.link_communities.as_deref(), &run.manifest)?;
        let opts = crate::lr_activity::ligand_effect::dose_response::DoseOpts {
            bandwidth: args.bandwidth,
            seed: view.options().seed,
            bins: args.dose_bins,
            min_dosed: args.min_dosed,
            ..Default::default()
        };
        let show = dose_plot::DoseShow {
            bins: args.dose_bins > 0,
            unadjusted: !args.no_unadjusted,
            marginal_density: !args.no_marginal_density,
        };
        let plot = view.dose_plot(
            &run.manifest,
            args.dose_scale.scale(),
            &opts,
            show,
            &communities,
        )?;
        let w = args.width.max(1);
        let h = args
            .height
            .unwrap_or(dose_plot::still_height(w, plot.panels.len()));
        if let Some(path) = args.png.as_deref() {
            writing(Path::new(path), |p| {
                dose_plot::still(&plot, (w, h), theme).write_png(p)
            })?;
        }
        if let Some(path) = args.pdf.as_deref() {
            let page = dose_plot::page(&plot, theme).map_err(anyhow::Error::msg)?;
            writing(Path::new(path), |p| Ok(pdf::write_chart(page, p)?))?;
        }
        if let Some(path) = args.dose_tsv.as_deref() {
            writing(Path::new(path), |p| dose_plot::write_tsv(&plot, p))?;
        }
        for p in &plot.panels {
            if let Err(why) = &p.curve {
                println!("{}: no curve: {why}", p.scope);
            }
        }
        return Ok(());
    }
    if args.by_propensity {
        anyhow::ensure!(
            !args.curve,
            "--by-propensity and --curve are two plots: give one"
        );
        let run = data::Run::open(args.prefix())?;
        let view = pair_layer(&run, args, pair)?;
        let opts = crate::lr_activity::ligand_effect::arm_curves::ArmOpts {
            bandwidth: args.bandwidth,
            seed: view.options().seed,
            ..Default::default()
        };
        let plot = view.arm_plot(
            &run.manifest,
            args.propensity_quantiles.as_deref(),
            usize::from(args.dose_groups),
            args.receiver_type.as_deref(),
            args.arm_curves.mode(),
            &opts,
        )?;
        let w = args.width.max(1);
        let h = args.height.unwrap_or(arm_plot::still_height(w));
        if let Some(path) = args.png.as_deref() {
            writing(Path::new(path), |p| {
                arm_plot::still(&plot, (w, h), theme).write_png(p)
            })?;
        }
        if let Some(path) = args.pdf.as_deref() {
            let page = arm_plot::page(&plot, theme).map_err(anyhow::Error::msg)?;
            writing(Path::new(path), |p| Ok(pdf::write_chart(page, p)?))?;
        }
        if let Some(path) = args.propensity_tsv.as_deref() {
            writing(Path::new(path), |p| arm_plot::write_tsv(&plot, p))?;
        }
        return Ok(());
    }
    if args.curve {
        let run = data::Run::open(args.prefix())?;
        let mut view = pair_layer(&run, args, pair)?;
        // the curve by the estimate asked for, as the list shows it
        let mut filter = view.filter().clone();
        filter.estimator = args.lra_estimate;
        view.set_filter(filter);
        let curve = view.curve().expect("a pair is selected");
        let w = args.width.max(1);
        let h = args.height.unwrap_or(curve::still_height(w));
        if let Some(path) = args.png.as_deref() {
            writing(Path::new(path), |p| {
                curve::still(&curve, (w, h), theme).write_png(p)
            })?;
        }
        if let Some(path) = args.pdf.as_deref() {
            let page = curve::page(&curve, theme).map_err(anyhow::Error::msg)?;
            writing(Path::new(path), |p| Ok(pdf::write_chart(page, p)?))?;
        }
    } else {
        let base = Base::load(args.prefix(), &args.units, theme)?;
        let mut view = pair_layer(&base.run, args, pair)?;
        let level = base.run.level_index(args.level.as_deref())?;
        if let Some(text) = args.type_pair.as_deref() {
            let options = view.drawn_options();
            view.look.focus = view.type_pair(&base, &options, text)?;
        }
        view.show = args.pair_show;
        let mut filter = view.filter().clone();
        filter.estimator = args.lra_estimate;
        view.set_filter(filter);
        view.on_map(&base, level)?;
        // a potential outcome drawn or written: lra's fits for the pair made
        // again
        if view.show.needs_outcomes() || args.pair_outcomes.is_some() {
            let outcomes = view.read_outcomes(&base, level)?;
            if let Some(path) = args.pair_outcomes.as_deref() {
                writing(Path::new(path), |p| outcomes.write_table(&base, p))?;
            }
        }
        let on = view.shown().expect("a pair is drawn");
        print_type_links(&view, on);
        if args.type_heatmap {
            return write_type_heatmap(args, theme, on, t);
        }
        let vp = still_viewport(args, &base)?;
        let (level, style, gene) = on.drawn(
            &base,
            (args.pair_show, args.lra_estimate),
            args.edges,
            args.point_size,
            args.look(),
        );
        write_outputs(
            &base,
            level,
            &style,
            gene,
            &vp,
            args.png.as_deref().map(Path::new),
            args.pdf.as_deref().map(Path::new),
        )?;
        if args.pair_show == lra::PairShow::Classes {
            for (name, colour, n) in on.legend() {
                println!("  {name:<22} {} {n:>9} receivers", color::hex(colour));
            }
        }
    }
    print_written(args);
    println!("in {:.2?}", t.elapsed());
    Ok(())
}

/// `--pair L1:R1,L2:R2`: the pairs together on the map, each link in the
/// colour of the pair it carries most of, as a PNG and/or a PDF figure.
fn write_pairs_together(
    args: &ViewArgs,
    theme: Theme,
    names: &[&str],
    t: Instant,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !(args.curve || args.type_heatmap || args.type_pair.is_some()),
        "--pair with several pairs draws them together: --curve, --type-heatmap and \
         --type-pair take one"
    );
    let base = Base::load(args.prefix(), &args.units, theme)?;
    let mut view = pair_layer(&base.run, args, names[0])?;
    view.mark_names(names)?;
    view.together = true;
    let level = base.run.level_index(args.level.as_deref())?;
    view.draw_together(&base, level)?;
    let together = view.together_shown().expect("drawn above");
    let vp = still_viewport(args, &base)?;
    let (level, style) = together.drawn(&base, args.edges, args.point_size, args.look());
    write_outputs(
        &base,
        level,
        &style,
        None,
        &vp,
        args.png.as_deref().map(Path::new),
        args.pdf.as_deref().map(Path::new),
    )?;
    println!(
        "  {:<32} {:<8} {:>10} {:>9}",
        "pair", "colour", "responders", "links"
    );
    for (name, colour, n, led) in together.legend() {
        println!("  {name:<32} {} {n:>10} {led:>9}", color::hex(colour));
    }
    print_written(args);
    println!("in {:.2?}", t.elapsed());
    Ok(())
}

/// The drawn pair's links by cell type, the largest shares first.
fn print_type_links(view: &lra::LraView, on: &lra::OnMap) {
    let Some(types) = &on.types else {
        println!("{}", lra::NO_CELL_TYPES);
        return;
    };
    let from = view.cell_types_from();
    println!(
        "links by cell type ({}; {} responders: exposed receptor+ receivers, ligand+ ones too):",
        from.unwrap_or_default(),
        types.responders
    );
    println!(
        "  {:<40} {:>9} {:>9} {:>10}",
        "sender → receiver", "links", "active", "share"
    );
    for c in types.cells.iter().take(TYPE_LINKS_PRINTED) {
        let label = types.label(c);
        println!(
            "  {label:<40} {:>9} {:>9} {:>10.2}",
            c.links, c.active, c.share
        );
    }
    if let Some(focus) = view.look.focus_label() {
        println!("links drawn: {focus}");
    }
}

/// Type pairs a pair's still prints.
const TYPE_LINKS_PRINTED: usize = 12;

/// `--type-heatmap`: the drawn pair's links by cell type as a PNG and/or
/// a PDF figure.
fn write_type_heatmap(
    args: &ViewArgs,
    theme: Theme,
    on: &lra::OnMap,
    t: Instant,
) -> anyhow::Result<()> {
    let no_types = || anyhow::anyhow!("--type-heatmap: {}", lra::NO_CELL_TYPES);
    if let Some(path) = args.png.as_deref() {
        let frame = lra::type_heat::still(on, args.width.max(1), theme).ok_or_else(no_types)?;
        writing(Path::new(path), |p| frame.write_png(p))?;
    }
    if let Some(path) = args.pdf.as_deref() {
        let page = lra::type_heat::page(on, theme).ok_or_else(no_types)?;
        let page = page.map_err(anyhow::Error::msg)?;
        writing(Path::new(path), |p| Ok(pdf::write_chart(page, p)?))?;
    }
    print_written(args);
    println!("in {:.2?}", t.elapsed());
    Ok(())
}

/// The lra pair a still draws, to say the command that draws it again.
pub(super) struct StillPair<'a> {
    pub name: String,
    pub show: lra::PairShow,
    /// The table, when it is not the run's first.
    pub table: Option<&'a Path>,
    pub curve: bool,
    /// `--lra-cell-types`, when given.
    pub cell_types: Option<&'a str>,
    /// The type pair its links are left to, `SENDER > RECEIVER`.
    pub type_pair: Option<String>,
    /// The estimate its potential outcomes are read by.
    pub estimator: crate::lr_activity::ligand_effect::output::Estimator,
    /// Where its receivers' potential outcomes are written, when asked.
    pub outcomes: Option<&'a Path>,
    /// Its response by dose group against the propensity, in place of the
    /// map, when asked.
    pub by_propensity: Option<ByPropensity>,
    /// Its doubly robust response by dose, in place of the map, when asked.
    pub dose_response: Option<DoseResponseArgs>,
}

/// `--dose-response` and its settings, as a still's command names them.
#[derive(Clone, Debug)]
pub(super) struct DoseResponseArgs {
    pub scale: super::args::DoseScaleShown,
    pub bins: usize,
    pub min_dosed: usize,
    pub unadjusted: bool,
    pub marginal_density: bool,
    pub link_communities: Option<String>,
    pub bandwidth: Option<f64>,
    pub tsv: Option<String>,
}

impl Default for DoseResponseArgs {
    fn default() -> Self {
        let opts = crate::lr_activity::ligand_effect::dose_response::DoseOpts::default();
        let show = super::dose_plot::DoseShow::default();
        Self {
            scale: Default::default(),
            bins: opts.bins,
            min_dosed: opts.min_dosed,
            unadjusted: show.unadjusted,
            marginal_density: show.marginal_density,
            link_communities: None,
            bandwidth: None,
            tsv: None,
        }
    }
}

/// `--by-propensity` and its settings, as a still's command names them.
#[derive(Clone, Debug)]
pub(super) struct ByPropensity {
    pub quantiles: Option<Vec<f64>>,
    /// Dose groups, 2 by default.
    pub groups: u8,
    pub mode: super::args::ArmCurvesShown,
    pub bandwidth: Option<f64>,
    pub receiver_type: Option<String>,
    pub tsv: Option<String>,
}

/// One view as `pinto view` draws it without a terminal, to say the
/// command that draws it again.
pub(super) struct Still<'a> {
    pub(super) base: &'a Base,
    pub(super) prefix: &'a str,
    pub(super) units: &'a str,
    pub(super) level: &'a Level,
    pub(super) style: Style<'a>,
    /// The round drawn, and what of it.
    pub(super) round: Option<(&'a Path, Show)>,
    pub(super) gene: Option<&'a GeneMap>,
    /// An lra pair drawn in place of the groups (its exposure map is the
    /// pair's, not `gene`).
    pub(super) pair: Option<StillPair<'a>>,
    pub(super) vp: Viewport,
    pub(super) window: Rect,
}

impl Still<'_> {
    /// The run's level, also under a round's grouping, whose own tag
    /// (`cell types`) is no level `--level` knows.
    pub(super) fn tag(&self) -> &str {
        &self.base.run.levels[self.level.index].tag
    }

    /// The `pinto view` command that draws this view into `png` and `pdf`.
    pub(super) fn command(&self, png: Option<&str>, pdf: Option<&str>) -> String {
        crate::tui::pinto_line(&self.args(png, pdf))
    }

    /// [`Still::command`]'s arguments, after `pinto`.
    pub(super) fn args(&self, png: Option<&str>, pdf: Option<&str>) -> Vec<String> {
        let (style, win) = (&self.style, self.window);
        let mut args = vec!["view".into(), self.prefix.to_string()];
        // each value in its flag's word, so a negative one is not read as
        // a flag
        let mut flag = |name: &str, value: Option<String>| {
            args.push(value.map_or_else(|| name.into(), |v| crate::tui::flag_value(name, v)));
        };
        for (name, path) in [("--png", png), ("--pdf", pdf)] {
            if let Some(path) = path {
                flag(name, Some(path.into()));
            }
        }
        flag("--units", Some(self.units.into()));
        flag("--width", Some(self.vp.w.to_string()));
        flag("--height", Some(self.vp.h.to_string()));
        // `{}` prints the shortest text that parses back to the same f32
        let bbox = format!("{},{},{},{}", win.x0, win.y0, win.x1, win.y1);
        flag("--bbox", Some(bbox));
        flag("--level", Some(self.tag().into()));
        flag("--layer", Some(style.layer.to_string()));
        let focused = focused(style.focus);
        if !focused.is_empty() {
            flag("--focus", Some(ids(&self.level.comm, &focused, ",")));
        }
        let look = style.look;
        if let Some(shown) = style.edges {
            flag("--edges", None);
            if shown != EdgesShown::All {
                flag("--edges-shown", Some(value_name(&shown)));
            }
            if let Some(c) = look.heterotypic {
                flag("--heterotypic-colour", Some(hex(c)));
            }
            if look.edge_width != 1. {
                flag("--edge-width", Some(look.edge_width.to_string()));
            }
        }
        if style.point != 1. {
            flag("--point-size", Some(style.point.to_string()));
        }
        if look.point_alpha != 1. {
            flag("--point-alpha", Some(look.point_alpha.to_string()));
        }
        flag("--theme", Some(value_name(&style.theme)));
        if let Some((round, show)) = self.round {
            flag("--round", Some(round.display().to_string()));
            flag("--show", Some(value_name(&show)));
        }
        if let Some(p) = &self.pair {
            flag("--pair", Some(p.name.clone()));
            flag("--pair-show", Some(value_name(&p.show)));
            if p.estimator != Default::default() {
                flag("--lra-estimate", Some(value_name(&p.estimator)));
            }
            if let Some(path) = p.outcomes {
                flag("--pair-outcomes", Some(path.display().to_string()));
            }
            if let Some(t) = p.table {
                flag("--lra-table", Some(t.display().to_string()));
            }
            if p.curve {
                flag("--curve", None);
            }
            if let Some(b) = &p.by_propensity {
                flag("--by-propensity", None);
                if let Some(qs) = &b.quantiles {
                    let qs: Vec<String> = qs.iter().map(f64::to_string).collect();
                    flag("--propensity-quantiles", Some(qs.join(",")));
                }
                if b.groups != super::args::DOSE_GROUPS {
                    flag("--dose-groups", Some(b.groups.to_string()));
                }
                if b.mode != Default::default() {
                    flag("--arm-curves", Some(value_name(&b.mode)));
                }
                if let Some(h) = b.bandwidth {
                    flag("--bandwidth", Some(h.to_string()));
                }
                if let Some(t) = &b.receiver_type {
                    flag("--receiver-type", Some(t.clone()));
                }
                if let Some(t) = &b.tsv {
                    flag("--propensity-tsv", Some(t.clone()));
                }
            }
            if let Some(d) = &p.dose_response {
                let plain = DoseResponseArgs::default();
                flag("--dose-response", None);
                if d.scale != plain.scale {
                    flag("--dose-scale", Some(value_name(&d.scale)));
                }
                if d.bins != plain.bins {
                    flag("--dose-bins", Some(d.bins.to_string()));
                }
                if d.min_dosed != plain.min_dosed {
                    flag("--min-dosed", Some(d.min_dosed.to_string()));
                }
                if !d.unadjusted {
                    flag("--no-unadjusted", None);
                }
                if !d.marginal_density {
                    flag("--no-marginal-density", None);
                }
                if let Some(k) = &d.link_communities {
                    flag("--link-communities", Some(k.clone()));
                }
                if let Some(h) = d.bandwidth {
                    flag("--bandwidth", Some(h.to_string()));
                }
                if let Some(t) = &d.tsv {
                    flag("--dose-tsv", Some(t.clone()));
                }
            }
            if let Some(f) = p.cell_types {
                flag("--lra-cell-types", Some(f.to_string()));
            }
            if let Some(t) = &p.type_pair {
                flag("--type-pair", Some(t.clone()));
            }
            return args;
        }
        if let Some((g, pick)) = self.gene.and_then(|g| g.stage2().map(|p| (g, p))) {
            flag("--deviation", Some(pick.path.clone()));
            flag("--deviation-layer", Some(pick.layer.name()));
            if let Some(gene) = &pick.gene {
                flag("--gene", Some(gene.to_string()));
            }
            if let Some(donor) = &pick.donor {
                flag("--donor", Some(donor.to_string()));
            }
            flag("--clip", Some(g.clip.to_string()));
            return args;
        }
        if let Some(g) = self.gene {
            flag("--gene", Some(g.feature.to_string()));
            flag("--clip", Some(g.clip.to_string()));
            if g.source == Source::Expected {
                flag("--expected", None);
            }
        }
        args
    }
}

/// Render `vp` once and write it as a PDF figure and/or a PNG. The PDF
/// takes the map clean and draws its own vector scale bar; the PNG gets the
/// bar burnt in afterwards, on the same buffer.
pub(super) fn write_outputs(
    base: &Base,
    level: &Level,
    style: &Style,
    gene: Option<&GeneMap>,
    vp: &Viewport,
    png: Option<&Path>,
    pdf_path: Option<&Path>,
) -> anyhow::Result<()> {
    let mut frame = base.render(level, style, gene, vp);
    if let Some(path) = pdf_path {
        writing(path, |p| {
            pdf::write(&figure(base, level, style, gene, vp, &frame), p)
        })?;
    }
    if let Some(path) = png {
        if let Some(units) = base.units {
            scalebar::draw(&mut frame, vp, units, true);
        }
        writing(path, |p| frame.write_png(p))?;
    }
    Ok(())
}

/// Write `path` by `write`, its folder made first; a failure names it.
fn writing(path: &Path, write: impl FnOnce(&Path) -> anyhow::Result<()>) -> anyhow::Result<()> {
    mkdir_parent(&path.to_string_lossy())
        .and_then(|()| write(path))
        .with_context(|| format!("writing {}", path.display()))
}

/// The PDF page for a rendered view: title, legend for the layer (or the
/// gene), and the markers of each focused community.
fn figure<'a>(
    base: &Base,
    level: &Level,
    style: &Style,
    gene: Option<&GeneMap>,
    vp: &Viewport,
    frame: &'a Frame,
) -> pdf::Figure<'a> {
    let comm = &level.comm;
    let focused = focused(style.focus);
    let mut subtitle = format!(
        "{} cells · K={} · {}",
        thousands(base.geom.n()),
        comm.k,
        scalebar::per_pixel(base.units, vp.upp)
    );
    if !focused.is_empty() {
        subtitle.push_str(&format!(" · focus {}", ids(comm, &focused, " ")));
    }

    let ramp = |title: String, ramp: &super::color::Ramp, (bottom, top): (String, String)| {
        pdf::Legend::Ramp {
            title,
            stops: (0..64).map(|i| ramp.at(i as f32 / 63.)).collect(),
            bottom,
            top,
        }
    };
    let legend = match (gene, style.layer) {
        // the gene map's own ramp: diverging from `−top` when signed
        (Some(g), _) => ramp(
            g.title(),
            g.ramp(base.theme()),
            (g.bottom_label(), g.top_label()),
        ),
        (None, Layer::Argmax | Layer::Soft) => pdf::Legend::Communities(
            comm.by_size
                .iter()
                .map(|&c| {
                    let (colour, on) = legend_swatch(c, &level.palette, style.focus, base.theme());
                    pdf::Entry {
                        label: comm.name(c),
                        count: comm.sizes[c],
                        colour,
                        on,
                    }
                })
                .collect(),
        ),
        (None, layer) => ramp(
            layer.legend_title(),
            layer.ramp(base.theme()),
            ("0".into(), "1".into()),
        ),
    };

    let markers = match level.features.as_ref() {
        Some(rates) => focused
            .iter()
            .take(4)
            .map(|&c| pdf::MarkerBlock {
                title: format!("{} markers", comm.name(c)),
                colour: level.palette[c],
                genes: rates
                    .top(c, markers::TOP)
                    .into_iter()
                    .map(|m| (markers::symbol(&m.name).to_string(), m.fold))
                    .collect(),
            })
            .collect(),
        None => Vec::new(),
    };

    pdf::Figure {
        frame,
        vp: *vp,
        title: {
            let what = gene.map_or_else(|| style.layer.to_string(), GeneMap::title);
            format!("{} · {} · {what}", base.run.name(), comm.tag)
        },
        subtitle,
        units: base.units,
        legend,
        markers,
    }
}

/// `--structure`: the level's structure plot (a panel per batch, or one for
/// every cell), as the viewer draws it, to `--png` and/or `--pdf`.
fn write_structure_still(
    args: &ViewArgs,
    base: &Base,
    level: &super::Level,
    theme: Theme,
) -> anyhow::Result<()> {
    use super::structure::Structure;
    let t = Instant::now();
    let geom = &base.geom;
    let comm = &level.comm;
    let structure = if geom.tiles.len() > 1 {
        let names: Vec<String> = geom.tiles.iter().map(|t| t.name.to_string()).collect();
        let order: Vec<usize> = (0..names.len()).collect();
        Structure::build(comm, &geom.batch, &names, &order)
    } else {
        Structure::build(comm, &vec![0u16; geom.n()], &["all cells".into()], &[0])
    };
    let w = args.width.max(1);
    let h = args.height.unwrap_or(w / 3).max(1);
    if let Some(path) = args.png.as_deref() {
        let drawn = structure.render(comm, &level.palette, (w, h), None, theme);
        writing(Path::new(path), |p| drawn.frame.write_png(p))?;
    }
    if let Some(path) = args.pdf.as_deref() {
        let title = format!("structure · level {}", comm.tag);
        let page = structure
            .figure(comm, &level.palette, &title, None, theme)
            .map_err(anyhow::Error::msg)?;
        writing(Path::new(path), |p| Ok(pdf::write_chart(page, p)?))?;
    }
    print_written(args);
    println!("structure {w}×{h}, in {:.2?}", t.elapsed());
    Ok(())
}
