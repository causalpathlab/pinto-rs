//! Writing a still figure of a view to a file, without a terminal.

use super::args::{EdgesShown, Show, ViewArgs};
use super::color::{hex, Theme};
use super::data::Rect;
use super::dose_plot;
use super::gene::{GeneMap, Source};
use super::legend_swatch;
use super::lra::chart_fits::UnknownReceiverType;
use super::markers;
use super::pair_plot::{DoseSettings, PairPlot, Plot, PropensitySettings};
use super::propensity_plot;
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
    let plot = match Plot::from_args(args)? {
        Plot::Pair(p) => p,
        Plot::Estimates(e) => return write_estimates_still(args, theme, &e),
    };
    anyhow::ensure!(
        args.pair_outcomes.is_none() || args.pair.is_some(),
        "--pair-outcomes writes one lra pair's potential outcomes: give --pair"
    );
    if let Some(pair) = args.pair.as_deref() {
        anyhow::ensure!(
            args.pair_outcomes.is_none() || !(plot.replaces_map() || pair.contains(',')),
            "--pair-outcomes writes one pair drawn on the map: not with --plot or several pairs"
        );
        anyhow::ensure!(
            !(plot.replaces_map() && typed),
            "--plot draws the pair's plot alone: drop --type-heatmap and --type-pair"
        );
        anyhow::ensure!(
            args.type_pair.is_none() || args.edges || args.type_heatmap,
            "--type-pair leaves the pair's links to one type pair: give --edges to draw them"
        );
        return write_pair_still(args, theme, pair, &plot);
    }
    anyhow::ensure!(
        !(plot.replaces_map() || typed || args.lra_cell_types.is_some()),
        "--plot, --curve, --type-heatmap, --type-pair and --lra-cell-types draw an lra pair: \
         give --pair"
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

/// The link communities `--dose-communities` names: `all`, every one the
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
                .map_err(|_| anyhow::anyhow!("--dose-communities {k:?}: give all, or numbers"))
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

/// `--pair`: the pair on the map, or `plot` of it (which needs only the
/// run, not its cells), as a PNG and/or a PDF figure.
fn write_pair_still(
    args: &ViewArgs,
    theme: Theme,
    pair: &str,
    plot: &PairPlot,
) -> anyhow::Result<()> {
    let t = Instant::now();
    // the pairs named, once each; two or more are drawn together
    let mut names: Vec<&str> = Vec::new();
    for name in pair.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.len() > 1 {
        return write_pairs_together(args, theme, &names, plot, t);
    }
    let pair = names.first().copied().unwrap_or(pair);
    match plot {
        PairPlot::Dose(d) => return write_dose_still(args, theme, pair, d),
        PairPlot::Propensity(p) => return write_propensity_still(args, theme, pair, p),
        PairPlot::Curve => {
            let run = data::Run::open(args.prefix())?;
            let mut view = pair_layer(&run, args, pair)?;
            // the curve by the estimate asked for, as the list shows it
            let mut filter = view.filter().clone();
            filter.estimator = args.lra_estimate.unwrap_or_default();
            view.set_filter(filter);
            let mut curve = view.curve().expect("a pair is selected");
            let figure = args.figure();
            figure.titled(&mut curve.title);
            write_plot(
                args,
                &figure,
                curve::still_height,
                |size| curve::still(&curve, size, figure.ground(theme)),
                || curve::figure_still(&curve, &figure, theme),
                || curve::page(&curve, &figure, theme),
            )?;
        }
        PairPlot::Map => {
            let base = Base::load(args.prefix(), &args.units, theme)?;
            let mut view = pair_layer(&base.run, args, pair)?;
            let level = base.run.level_index(args.level.as_deref())?;
            if let Some(text) = args.type_pair.as_deref() {
                let options = view.drawn_options();
                view.look.focus = view.type_pair(&base, &options, text)?;
            }
            view.show = args.pair_show;
            view.set_colours(theme, args.pair_colours.unwrap_or_default());
            let mut filter = view.filter().clone();
            filter.estimator = args.lra_estimate.unwrap_or_default();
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
                (args.pair_show, args.lra_estimate.unwrap_or_default()),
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
    }
    print_written(args);
    println!("in {:.2?}", t.elapsed());
    Ok(())
}

/// `--plot estimates`: two estimates against each other over every pair,
/// a panel per table, as a PNG and/or a PDF figure, its points as a table
/// when asked; each panel's counts by class printed.
fn write_estimates_still(
    args: &ViewArgs,
    theme: Theme,
    e: &super::pair_plot::EstimatesSettings,
) -> anyhow::Result<()> {
    use super::{estimates, estimates_plot};
    let run = data::Run::open(args.prefix())?;
    let mut plot = estimates::plot_of(&run, e)?;
    let figure = args.figure();
    figure.titled(&mut plot.title);
    write_plot(
        args,
        &figure,
        |w| estimates_plot::still_height(w, plot.grid),
        |size| estimates_plot::still(&plot, size, figure.ground(theme)),
        || estimates_plot::figure_still(&plot, &figure, theme),
        || estimates_plot::page(&plot, &figure, theme),
    )?;
    if let Some(path) = e.tsv.as_deref() {
        writing(Path::new(path), |p| estimates::write_tsv(&plot, p))?;
    }
    for p in &plot.panels {
        let count = |c: estimates::Class| p.points.iter().filter(|q| q.class == c).count();
        println!(
            "{}: {} pairs; both {}, y-only {}, x-only {}; {} labelled",
            p.title,
            p.points.len(),
            count(estimates::Class::Both),
            count(estimates::Class::YOnly),
            count(estimates::Class::XOnly),
            p.points.iter().filter(|q| q.labelled).count()
        );
    }
    print_written(args);
    if let Some(path) = e.tsv.as_deref() {
        println!("wrote {path}");
    }
    Ok(())
}

/// `--plot dose`: the pair's response by dose, a panel per scope, as a PNG
/// and/or a PDF figure, and its numbers as a table when asked.
fn write_dose_still(
    args: &ViewArgs,
    theme: Theme,
    pair: &str,
    d: &DoseSettings,
) -> anyhow::Result<()> {
    let run = data::Run::open(args.prefix())?;
    let view = pair_layer(&run, args, pair)?;
    let communities = link_communities(d.communities.as_deref(), &run.manifest)?;
    let opts = crate::lr_activity::ligand_effect::dose_response::DoseOpts {
        bandwidth: d.bandwidth,
        seed: view.seed(),
        bins: d.bins,
        min_dosed: d.min_dosed,
        estimator: super::lra::chart_fits::dose_estimate(args.lra_estimate),
        ..Default::default()
    };
    let show = dose_plot::DoseShow {
        bins: d.bins > 0,
        unadjusted: d.unadjusted,
        marginal_density: d.density,
        zero: d.zero,
        y_scale: d.y_scale,
    };
    let mut plot = view
        .dose_request(&run.manifest, d.scale.scale(), &opts, show, &communities)?
        .fit();
    let figure = args.figure();
    figure.titled(&mut plot.title);
    write_plot(
        args,
        &figure,
        |w| dose_plot::still_height(w, plot.panels.len()),
        |size| dose_plot::still(&plot, size, figure.ground(theme)),
        || dose_plot::figure_still(&plot, &figure, theme),
        || dose_plot::page(&plot, &figure, theme),
    )?;
    if let Some(path) = d.tsv.as_deref() {
        writing(Path::new(path), |p| dose_plot::write_tsv(&plot, p))?;
    }
    for p in &plot.panels {
        if let Err(why) = &p.curve {
            println!("{}: no curve: {why}", p.scope);
        }
    }
    Ok(())
}

/// `--plot propensity`: each dose group's response against the propensity
/// of exposure, as a PNG and/or a PDF figure, and its curves as a table
/// when asked.
fn write_propensity_still(
    args: &ViewArgs,
    theme: Theme,
    pair: &str,
    p: &PropensitySettings,
) -> anyhow::Result<()> {
    let run = data::Run::open(args.prefix())?;
    let view = pair_layer(&run, args, pair)?;
    let opts = crate::lr_activity::ligand_effect::propensity_curves::PropensityCurveOpts {
        bandwidth: p.bandwidth,
        seed: view.seed(),
        ..Default::default()
    };
    let mut plot = view
        .propensity_request(
            &run.manifest,
            p.cutoffs.as_deref(),
            usize::from(p.groups),
            p.receiver_type.as_deref(),
            p.curves.mode(),
            &opts,
        )?
        .fit()
        .map_err(|e| match e.downcast_ref::<UnknownReceiverType>() {
            Some(unknown) => anyhow::anyhow!("--propensity-receiver-type: {unknown}"),
            None => e,
        })?;
    let figure = args.figure();
    figure.titled(&mut plot.title);
    write_plot(
        args,
        &figure,
        propensity_plot::still_height,
        |size| propensity_plot::still(&plot, size, figure.ground(theme)),
        || propensity_plot::figure_still(&plot, &figure, theme),
        || propensity_plot::page(&plot, &figure, theme),
    )?;
    if let Some(path) = p.tsv.as_deref() {
        writing(Path::new(path), |f| propensity_plot::write_tsv(&plot, f))?;
    }
    Ok(())
}

/// `--pair L1:R1,L2:R2`: the pairs together on the map, each link in the
/// colour of the pair it carries most of, as a PNG and/or a PDF figure.
fn write_pairs_together(
    args: &ViewArgs,
    theme: Theme,
    names: &[&str],
    plot: &PairPlot,
    t: Instant,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !(plot.replaces_map() || args.type_heatmap || args.type_pair.is_some()),
        "--pair with several pairs draws them together: --plot, --type-heatmap and \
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
    /// The table the pair is read from, as `--lra-table` names it.
    pub table: Option<&'a Path>,
    /// What is drawn of it: the map, or a plot in its place.
    pub plot: PairPlot,
    /// `--lra-cell-types`, when given.
    pub cell_types: Option<&'a str>,
    /// The type pair its links are left to, `SENDER > RECEIVER`.
    pub type_pair: Option<String>,
    /// The estimate `--lra-estimate` asks for, none for its default: what
    /// its potential outcomes are read by, and a dose plot draws.
    pub estimator: Option<crate::lr_activity::ligand_effect::output::Estimator>,
    /// Where its receivers' potential outcomes are written, when asked.
    pub outcomes: Option<&'a Path>,
    /// A plot's page, text and title, as asked.
    pub figure: super::sheet::Figure,
    /// The classes' colours asked for.
    pub colours: lra::ClassColours,
}

impl StillPair<'_> {
    /// The `pinto view` flags that draw this pair as it is drawn: the pair,
    /// its look and table, and its plot.
    pub(super) fn flags(&self) -> Vec<(&'static str, Option<String>)> {
        let mut out = vec![
            ("--pair", Some(self.name.clone())),
            ("--pair-show", Some(value_name(&self.show))),
        ];
        if let Some(e) = self.estimator {
            out.push(("--lra-estimate", Some(value_name(&e))));
        }
        if self.colours != Default::default() {
            out.push(("--pair-colours", Some(self.colours.to_string())));
        }
        if let Some(path) = self.outcomes {
            out.push(("--pair-outcomes", Some(path.display().to_string())));
        }
        if let Some(t) = self.table {
            out.push(("--lra-table", Some(crate::util::paths::shown_path(t))));
        }
        out.extend(self.plot.flags());
        out.extend(self.figure.flags());
        if let Some(f) = self.cell_types {
            out.push(("--lra-cell-types", Some(f.to_string())));
        }
        if let Some(t) = &self.type_pair {
            out.push(("--type-pair", Some(t.clone())));
        }
        out
    }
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
            for (name, value) in p.flags() {
                flag(name, value);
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

/// A plot's `--png` and `--pdf`: the PNG its figure's page when a size or
/// text size is asked (`figure_still`), else `--width` pixels wide and
/// `--height` (or `still_height` of the width) tall; the PDF its vector
/// page.
fn write_plot(
    args: &ViewArgs,
    figure: &super::sheet::Figure,
    still_height: impl FnOnce(usize) -> usize,
    still: impl FnOnce((usize, usize)) -> Frame,
    figure_still: impl FnOnce() -> anyhow::Result<Frame>,
    page: impl FnOnce() -> super::sheet::Vector,
) -> anyhow::Result<()> {
    if let Some(path) = args.png.as_deref() {
        let frame = if figure.sized() {
            figure_still()?
        } else {
            let w = args.width.max(1);
            still((w, args.height.unwrap_or_else(|| still_height(w))))
        };
        writing(Path::new(path), |p| frame.write_png(p))?;
    }
    if let Some(path) = args.pdf.as_deref() {
        writing(Path::new(path), |p| Ok(page().write(p)?))?;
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
