//! A pair's response by dose, doubly robust unless another estimate is
//! asked for
//! ([`crate::lr_activity::ligand_effect::dose_response`]), one panel per
//! scope: the whole tissue, or one link community. Each panel draws the
//! curve with its 95% band, the dose bins' means as open circles with
//! their standard errors, the mean with no dose as a dashed gray line
//! across (and, when asked, as its own point at dose 0), the unadjusted
//! curve dashed and the marginal dose density, ticks at a sample of the
//! dosed receivers' doses (both unless told not to). Each panel has its own
//! dose axis and its own response axis, spanning its bars of a typical size
//! (a longer one runs past the panel to an arrowhead). Read on demand for
//! one pair, never stored with the run.

use super::args::DoseYScale;
use super::color::{to_linear, Theme};
use super::curve::{dashed, tick_labels, ticks};
use super::propensity_plot::line;
use super::render::Frame;
use super::sheet::{cut, x_labels, Anchor, Figure, Ground, Sheet, Vector};
use crate::lr_activity::ligand_effect::dose_response::{DoseResponse, DoseScale};
use crate::lr_activity::ligand_effect::output::Estimator;
use crate::util::common::upper_median;
use legume_tui::map::colour::Lin;
use legume_tui::map::text::Font;
use std::io::Write as _;

/// Panels per row.
const COLUMNS: usize = 5;

/// One scope's panel: its name, and its curve or why there is none.
#[derive(Clone, Debug)]
pub struct DosePanel {
    pub scope: Scope,
    pub curve: Result<DoseResponse, String>,
}

/// What a panel's receivers are, said in full and short: `link community
/// 3`, `LC 3`. Text names itself both ways.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub full: String,
    pub short: String,
}

impl Scope {
    pub fn whole_tissue() -> Self {
        "whole tissue".into()
    }

    pub fn community(k: i64) -> Self {
        Self {
            full: format!("link community {k}"),
            short: format!("LC {k}"),
        }
    }
}

impl From<&str> for Scope {
    fn from(s: &str) -> Self {
        Self {
            full: s.to_string(),
            short: s.to_string(),
        }
    }
}

impl std::fmt::Display for Scope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.full)
    }
}

/// What a panel shows beside the curve, its band and the no-dose point.
#[derive(Clone, Copy, Debug)]
pub struct DoseShow {
    pub bins: bool,
    pub unadjusted: bool,
    /// Ticks at a sample of the dosed receivers' doses: the dose's
    /// marginal density among them.
    pub marginal_density: bool,
    /// The mean with no dose as its own point at dose 0, its axis then
    /// starting there; without it (the default), the dose axis starts at
    /// the smallest dose and the mean is the dashed line alone.
    pub zero: bool,
    /// How the response axis is drawn; nothing is refitted.
    pub y_scale: DoseYScale,
}

impl Default for DoseShow {
    fn default() -> Self {
        Self {
            bins: true,
            unadjusted: true,
            marginal_density: true,
            zero: false,
            y_scale: DoseYScale::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DosePlot {
    pub title: String,
    /// What the curve, its bins and no dose estimate.
    pub estimator: Estimator,
    pub scale: DoseScale,
    pub show: DoseShow,
    pub panels: Vec<DosePanel>,
}

/// The plot's numbers as a table: per scope, the curve's points, the
/// unadjusted curve's, the no-dose point and the dose bins.
pub fn write_tsv(plot: &DosePlot, path: &std::path::Path) -> anyhow::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "scope\tpart\tdose\tvalue\tlo\thi\tn\tdosed\tcapped\tbandwidth\testimate"
    )?;
    for p in &plot.panels {
        let Ok(d) = &p.curve else { continue };
        let tail = format!(
            "{}\t{}\t{}\t{}",
            d.n_dosed,
            d.capped,
            d.bandwidth,
            crate::util::cli::value_name(&plot.estimator)
        );
        let s = &p.scope.full;
        for k in 0..d.x.len() {
            writeln!(
                f,
                "{s}\tcurve\t{}\t{}\t{}\t{}\t{}\t{tail}",
                d.x[k], d.fit[k], d.lo[k], d.hi[k], d.n
            )?;
            writeln!(
                f,
                "{s}\tunadjusted\t{}\t{}\t\t\t{}\t{tail}",
                d.x[k], d.unadjusted[k], d.n
            )?;
        }
        let (y, lo, hi) = d.zero;
        writeln!(f, "{s}\tno dose\t0\t{y}\t{lo}\t{hi}\t{}\t{tail}", d.n)?;
        for b in &d.bins {
            writeln!(
                f,
                "{s}\tbin\t{}\t{}\t{}\t{}\t{}\t{tail}",
                b.x,
                b.y,
                b.y - b.se,
                b.y + b.se,
                b.n
            )?;
        }
    }
    Ok(())
}

/// How many times the median bar's half-width a bar may be and still
/// count toward a panel's axis.
const LONG_BAR: f64 = 3.0;

/// The response values a panel's axis spans: the estimate drawn, its
/// curve, band and points, and each bar (a bin's SE, no dose's 95% band)
/// no longer than [`LONG_BAR`] times the median bar; a longer one runs
/// past the panel. The dashed lines, the unadjusted curve and the no-dose
/// mean, are drawn on this axis, cut at its ends.
fn panel_values(d: &DoseResponse, show: DoseShow) -> Vec<f64> {
    let mut v: Vec<f64> = d.fit.iter().chain(&d.lo).chain(&d.hi).copied().collect();
    // each bar as its point, its ends and its longer half
    let mut bars = Vec::new();
    if show.zero {
        let (y, lo, hi) = d.zero;
        bars.push((y, lo, hi, (y - lo).max(hi - y)));
    }
    if show.bins {
        bars.extend(d.bins.iter().map(|b| (b.y, b.y - b.se, b.y + b.se, b.se)));
    }
    let mut halves: Vec<f64> = bars.iter().map(|b| b.3).filter(|h| h.is_finite()).collect();
    let most = upper_median(&mut halves).map_or(f64::INFINITY, |m| LONG_BAR * m);
    for (y, lo, hi, half) in bars {
        v.push(y);
        if half <= most {
            v.extend([lo, hi]);
        }
    }
    v.retain(|x| x.is_finite());
    // no estimate to span: the dashed lines, so the panel still shows them
    if v.is_empty() {
        v = (d.unadjusted.iter().chain([&d.zero.0]))
            .copied()
            .filter(|x| x.is_finite())
            .collect();
    }
    v
}

/// Each panel's axes ([`axes`]), `None` for one without a curve.
type PanelAxes = Vec<Option<(f64, f64, f64, f64)>>;

/// `plot`'s panels' axes, in its panels' order.
fn panel_axes(plot: &DosePlot) -> PanelAxes {
    let curve = |p: &DosePanel| p.curve.as_ref().ok().and_then(|d| axes(d, plot.show));
    plot.panels.iter().map(curve).collect()
}

/// Whether response `v` falls on the response axis `(lo, hi)`, on `show`'s
/// scale.
fn on_axis(show: DoseShow, (lo, hi): (f64, f64), v: f64) -> bool {
    (lo..=hi).contains(&show.y_scale.apply(v))
}

/// The marks the key names: `plot.show` with the unadjusted curve only
/// when some panel draws it on its axis, and whether some panel draws the
/// no-dose mean (as its point, or its dashed line on the axis).
fn drawn_marks(plot: &DosePlot, axes: &PanelAxes) -> (DoseShow, bool) {
    let show = plot.show;
    let (mut unadjusted, mut no_dose) = (false, show.zero);
    for (p, ax) in plot.panels.iter().zip(axes) {
        let (Ok(d), Some((_, _, lo, hi))) = (&p.curve, ax) else {
            continue;
        };
        let on = |v: &f64| on_axis(show, (*lo, *hi), *v);
        unadjusted |= show.unadjusted && d.unadjusted.iter().any(on);
        no_dose |= on(&d.zero.0);
    }
    (DoseShow { unadjusted, ..show }, no_dose)
}

/// A bar at `x` from row `top` to `bottom`, ending in an arrowhead `head`
/// rows long at each end that `past` (above, below) says the bar runs on
/// beyond.
fn whisker<S: Sheet>(
    s: &mut S,
    x: i32,
    (top, bottom): (i32, i32),
    past: (bool, bool),
    ink: Lin,
    head: i32,
) {
    s.fill([x, top.max(0), x + 1, bottom.max(0) + 1], ink);
    if past.0 {
        s.arrowhead(x, top, head, true, ink);
    }
    if past.1 {
        s.arrowhead(x, bottom, head, false, ink);
    }
}

/// A point as an open circle of radius `r` around `(x, y)`: filled with
/// the background, so a bar through it stops at its rim.
fn open_circle<S: Sheet>(s: &mut S, at: (f32, f32), r: f32, ink: Lin) {
    let bg = s.background();
    s.disc(at, r, bg);
    s.ring(at, r, 1.0, ink);
}

/// A panel's axes: its dose axis from no dose (or, with no point there,
/// its smallest dose) to its curve's end, and its response axis on its
/// scale, padded; `None` when either is empty.
fn axes(d: &DoseResponse, show: DoseShow) -> Option<(f64, f64, f64, f64)> {
    let x_hi = d.x.last().copied().unwrap_or(f64::NAN);
    let x_lo = if show.zero {
        0.0
    } else {
        d.x.iter()
            .chain(&d.doses)
            .chain(d.bins.iter().map(|b| &b.x))
            .copied()
            .fold(f64::INFINITY, f64::min)
    };
    let (y_lo, y_hi) = panel_values(d, show)
        .into_iter()
        .map(|v| show.y_scale.apply(v))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        });
    if !(y_lo.is_finite() && y_hi > y_lo && x_hi > x_lo) {
        return None;
    }
    let pad = (y_hi - y_lo) * 0.06;
    Some((x_lo, x_hi, y_lo - pad, y_hi + pad))
}

/// A panel's response ticks and their labels, round on the axis's scale.
fn y_ticks(show: DoseShow, (y_lo, y_hi): (f64, f64)) -> (Vec<f64>, Vec<String>) {
    let yt = ticks(show.y_scale.invert(y_lo), show.y_scale.invert(y_hi));
    let labels = tick_labels(&yt);
    (yt, labels)
}

/// A panel's counts, longest first: the capped receivers left out first,
/// then the dosed.
fn count_forms(d: &DoseResponse) -> [String; 3] {
    let n = format!("n {}, dosed {}", d.n, d.n_dosed);
    let full = match d.capped {
        0 => n.clone(),
        c => format!("{n}, {c} capped"),
    };
    [full, n, format!("n {}", d.n)]
}

/// Each panel's heading lines (and whether a line is its scope), as they
/// fit the panel's `room`: its scope, then its counts or why it has no
/// curve. The scope and the counts take the longest form that fits every
/// panel, so panels side by side say the same things; counts that fit no
/// panel in any form are left out of all.
fn headings<S: Sheet>(
    s: &S,
    font: Font,
    panels: &[DosePanel],
    room: impl Fn(usize) -> i32,
) -> Vec<Vec<(String, bool)>> {
    // each panel's room and its forms, longest first
    struct Forms<'a> {
        room: i32,
        scope: [&'a str; 2],
        counts: Option<[String; 3]>,
    }
    let forms: Vec<Forms> = panels
        .iter()
        .enumerate()
        .map(|(j, p)| Forms {
            room: room(j),
            scope: [p.scope.full.as_str(), p.scope.short.as_str()],
            counts: p.curve.as_ref().ok().map(count_forms),
        })
        .collect();
    let fits = |room: i32, t: &str| s.width(font, t) <= room;
    let scope_k = (0..2)
        .find(|&k| forms.iter().all(|f| fits(f.room, f.scope[k])))
        .unwrap_or(1);
    let count_k = (0..3).find(|&k| {
        forms
            .iter()
            .all(|f| f.counts.as_ref().is_none_or(|c| fits(f.room, &c[k])))
    });
    panels
        .iter()
        .zip(forms)
        .map(|(p, f)| {
            let second = match (&p.curve, f.counts, count_k) {
                (Ok(_), Some(c), Some(k)) => c.into_iter().nth(k).unwrap_or_default(),
                (Err(why), _, _) => cut(s, font, why, f.room),
                _ => String::new(),
            };
            [
                (cut(s, font, f.scope[scope_k], f.room), true),
                (second, false),
            ]
            .into_iter()
            .filter(|(l, _)| !l.is_empty())
            .collect()
        })
        .collect()
}

/// A dashed line a legend names.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Dashed {
    Unadjusted,
    NoDose,
}

/// The key a figure too narrow for [`key`] draws: the dashed lines, each
/// a sample of it and its name.
fn legend(show: DoseShow, no_dose: bool) -> Vec<(Dashed, &'static str)> {
    let mut v = Vec::new();
    if show.unadjusted {
        v.push((Dashed::Unadjusted, "unadjusted"));
    }
    if no_dose {
        v.push((Dashed::NoDose, "no dose"));
    }
    v
}

/// The key under the panels on one line: what each mark is.
fn key(show: DoseShow, no_dose: bool, estimator: Estimator) -> String {
    let name = estimator.name();
    let mut key = format!("solid: {name}, 95% band");
    if no_dose {
        key.push_str(if show.zero {
            "; gray circle at 0 and dashed across: no dose"
        } else {
            "; gray dashed: no dose"
        });
    }
    if show.bins {
        key.push_str(match estimator {
            Estimator::Outcome => "; circles: the model at dose bins' means, +/- 1 SE",
            Estimator::Dr | Estimator::Ipw => "; circles: dose-bin means, +/- 1 SE",
        });
    }
    if show.unadjusted {
        key.push_str("; dashed: unadjusted");
    }
    if show.marginal_density {
        key.push_str("; ticks: marginal dose density");
    }
    key
}

/// Draw `plot` over the whole of `s` in `font` (titles in `bold`). Room is
/// kept for the title and the key only when they are drawn, so a small
/// figure is all panels.
pub fn draw<S: Sheet>(s: &mut S, plot: &DosePlot, theme: Theme, font: Font, bold: Font) {
    let page = theme.page();
    let (text_ink, dim, hint) = (
        to_linear(page.text),
        to_linear(page.muted),
        to_linear(page.hint),
    );
    let (curve_ink, zero_ink): (Lin, Lin) = match theme {
        Theme::Light => (to_linear([45, 120, 205]), to_linear([140, 140, 140])),
        Theme::Dark => (to_linear([120, 185, 255]), to_linear([150, 150, 150])),
    };
    let (w, h) = s.size();
    let lh = font.line_height() as i32;
    let top = if plot.title.is_empty() {
        lh / 4
    } else {
        let title = cut(s, bold, &plot.title, w - lh);
        s.text(bold, &title, (lh / 2, lh / 4), Anchor::Left, text_ink);
        lh * 3 / 2
    };
    // the full key where it fits, else the legend of the dashed lines
    let axes = panel_axes(plot);
    let (marks, no_dose) = drawn_marks(plot, &axes);
    let key = key(marks, no_dose, plot.estimator);
    let full = s.width(font, &key) <= w - lh;
    let sample = lh;
    // each entry with its width: its sample, a space and its name
    let entries: Vec<_> = legend(marks, no_dose)
        .into_iter()
        .map(|(mark, l)| (mark, l, sample + lh / 4 + s.width(font, l)))
        .collect();
    let legend_w: i32 = entries.iter().map(|e| e.2 + lh / 2).sum();
    let legended = !full && !entries.is_empty() && legend_w - lh / 2 <= w - lh;
    let keyed = if full || legended { lh * 5 / 4 } else { 0 };
    let zero_thick = (lh / 10).max(2);
    let unadjusted_stroke = (lh as f32 / 8.0).max(2.0);

    let n = plot.panels.len().max(1);
    let cols = n.min(COLUMNS) as i32;
    let rows = n.div_ceil(COLUMNS) as i32;
    // above a panel its heading's lines that fit; below it its dose ticks
    // and their labels; under the last row the axis's title and the key
    let ticked = lh * 7 / 4;
    let bottom = ticked + lh * 5 / 4 + keyed;
    // left of each panel its response labels, the widest any panel has;
    // left of the first the axis's title too
    let label_w = axes
        .iter()
        .flatten()
        .flat_map(|&(_, _, lo, hi)| y_ticks(plot.show, (lo, hi)).1)
        .map(|l| s.width(font, &l))
        .max()
        .unwrap_or(0);
    let labels = label_w + lh / 2 + lh / 4;
    let (left_pad, gap_x) = (lh * 3 / 2 + labels, (lh + labels).max(lh * 2));
    let pw = ((w - left_pad - lh - gap_x * (cols - 1)) / cols).max(4);
    // a heading's room: to the next panel's labels, or the page's edge
    let room = |x0: i32| (x0 + pw + gap_x - labels).min(w) - x0;
    let x0_of = |j: usize| left_pad + (j % COLUMNS) as i32 * (pw + gap_x);
    let heads = headings(s, font, &plot.panels, |j| room(x0_of(j)));
    let head_lines = heads.iter().map(Vec::len).max().unwrap_or(0) as i32;
    let head = head_lines * lh * 5 / 4 + lh / 4;
    let ph = ((h - top - bottom - head * rows - ticked * (rows - 1)) / rows).max(4);
    let mut last_y1 = top + head + ph;
    for (j, p) in plot.panels.iter().enumerate() {
        let r = (j / COLUMNS) as i32;
        let x0 = x0_of(j);
        let y0 = top + head + r * (ph + ticked + head);
        let (x1, y1) = (x0 + pw, y0 + ph);
        last_y1 = last_y1.max(y1);
        // the heading's lines, top down from the same row in every panel:
        // each panel's scope on the first
        for (k, (line, first)) in heads[j].iter().enumerate() {
            let ink = if *first { text_ink } else { hint };
            let at = y0 - head + lh / 4 + k as i32 * (lh * 5 / 4);
            s.text(font, line, (x0, at), Anchor::Left, ink);
        }
        s.fill([x0, y1, x1, y1 + 1], dim);
        s.fill([x0, y0, x0 + 1, y1 + 1], dim);
        let Ok(d) = &p.curve else { continue };
        let Some((x_lo, x_hi, y_lo, y_hi)) = axes[j] else {
            continue;
        };
        let sy = |v: f64| plot.show.y_scale.apply(v);
        let px = |v: f64| {
            let t = ((v - x_lo) / (x_hi - x_lo)).clamp(0., 1.) as f32;
            x0 as f32 + t * (x1 - x0 - lh) as f32 + lh as f32 / 2.
        };
        // a response's row, and its row on the panel: a point or bar
        // past it is pressed to its edge, a line is cut there
        let row = |v: f64| {
            let t = ((sy(v) - y_lo) / (y_hi - y_lo)).clamp(-1e4, 1e4) as f32;
            y1 as f32 - t * (y1 - y0) as f32
        };
        let rows = (y0 as f32, y1 as f32);
        let py = |v: f64| row(v).clamp(rows.0, rows.1);
        // round responses, placed on the scale
        let (yt, y_labels) = y_ticks(plot.show, (y_lo, y_hi));
        for (&yv, label) in yt.iter().zip(y_labels) {
            let at = py(yv) as i32;
            s.fill([x0 - lh / 3, at, x0, at + 1], dim);
            s.text(
                font,
                &label,
                (x0 - lh / 2, at - lh / 2),
                Anchor::Right,
                text_ink,
            );
        }
        let xt = ticks(x_lo, x_hi);
        let placed: Vec<(i32, String)> = xt
            .iter()
            .map(|&v| px(v) as i32)
            .zip(tick_labels(&xt))
            .collect();
        for &(at, _) in &placed {
            s.fill([at, y1, at + 1, y1 + lh / 3], dim);
        }
        x_labels(s, font, placed, y1 + lh / 2, text_ink);
        if plot.show.marginal_density {
            for &v in &d.doses {
                let at = px(v) as i32;
                s.rug(at, (y1 - lh / 2, y1), hint);
            }
        }
        let band: Vec<(f32, f32, f32)> = (0..d.x.len())
            .filter(|&k| d.lo[k].is_finite() && d.hi[k].is_finite())
            .map(|k| (px(d.x[k]), py(d.hi[k]), py(d.lo[k])))
            .collect();
        s.band(&band, curve_ink, 0.22);
        // the mean with no dose, dashed across the panel when on it
        if on_axis(plot.show, (y_lo, y_hi), d.zero.0) {
            let y = py(d.zero.0) as i32 - zero_thick / 2;
            let span = (px(x_lo) as i32, px(x_hi) as i32);
            dashed(s, span, y.max(0), (lh / 4).max(2), zero_thick, zero_ink);
        }
        if plot.show.unadjusted {
            let at = (&d.x[..], &d.unadjusted[..]);
            line(s, at, (&px, &row, rows), text_ink, true, unadjusted_stroke);
        }
        line(s, (&d.x, &d.fit), (&px, &row, rows), curve_ink, false, 1.0);
        // a point with its interval as a short vertical bar, an arrowhead
        // where it runs past the panel
        let head = (lh / 3).max(3);
        // each point an open circle
        // as big as the text, but no bigger than a panel's 45th, so a
        // small panel's points do not cover its curve
        let r = (lh as f32 / 4.0).min(pw as f32 / 45.0).max(2.5);
        let point = |s: &mut S, x: f64, (y, lo, hi): (f64, f64, f64), ink: Lin| {
            if !(y.is_finite() && lo.is_finite() && hi.is_finite()) {
                return;
            }
            let cx = px(x) as i32;
            whisker(
                s,
                cx,
                (py(hi) as i32, py(lo) as i32),
                (sy(hi) > y_hi, sy(lo) < y_lo),
                ink,
                head,
            );
            open_circle(s, (cx as f32 + 0.5, py(y)), r, ink);
        };
        if plot.show.bins {
            for b in &d.bins {
                point(s, b.x, (b.y, b.y - b.se, b.y + b.se), text_ink);
            }
        }
        if plot.show.zero {
            point(s, 0.0, d.zero, zero_ink);
        }
    }
    // the axes' titles, short or cut when the page is narrow
    let x_title = match s.width(font, plot.scale.label()) <= w - lh {
        true => plot.scale.label(),
        false => plot.scale.short_label(),
    };
    let x_title = cut(s, font, x_title, w - lh);
    s.text(
        font,
        &x_title,
        (w / 2, last_y1 + ticked),
        Anchor::Centre,
        text_ink,
    );
    let y_title = cut(s, font, plot.show.y_scale.label(), h - lh);
    let y_at = (h / 2 + s.width(font, &y_title) / 2).min(h - lh / 2);
    s.text_up(font, &y_title, (lh / 4, y_at), text_ink);
    let at = h - lh - lh / 4;
    if full {
        s.text(font, &key, (lh / 2, at), Anchor::Left, hint);
    } else if legended {
        let mut x = lh / 2;
        let mid = at + lh / 2;
        for (mark, label, width) in entries {
            match mark {
                Dashed::Unadjusted => {
                    // drawn as the curve is: every other of three segments
                    let xs = [0.0, 0.4, 0.6, 1.0].map(|t| x as f64 + t * sample as f64);
                    let at = (&xs[..], &[0.0; 4][..]);
                    let rows = (mid as f32, mid as f32);
                    let place = (&|v: f64| v as f32, &|_| mid as f32);
                    line(
                        s,
                        at,
                        (place.0, place.1, rows),
                        text_ink,
                        true,
                        unadjusted_stroke,
                    );
                }
                Dashed::NoDose => {
                    let y = mid - zero_thick / 2;
                    dashed(s, (x, x + sample), y, (lh / 4).max(2), zero_thick, zero_ink);
                }
            }
            s.text(font, label, (x + sample + lh / 4, at), Anchor::Left, hint);
            x += width + lh / 2;
        }
    }
}

/// Width of a still at export scale 1.
pub const STILL_WIDTH: usize = 1600;

/// The plot's height over its width, for `panels` panels.
fn aspect(panels: usize) -> f32 {
    let rows = panels.max(1).div_ceil(COLUMNS);
    (3 + 7 * rows) as f32 / 40.
}

/// A still's height `w` wide, for `panels` panels.
pub fn still_height(w: usize, panels: usize) -> usize {
    let rows = panels.max(1).div_ceil(COLUMNS);
    (w * (3 + 7 * rows) / 40).max(1)
}

/// The plot as a still image `w × h`.
pub fn still(plot: &DosePlot, (w, h): (usize, usize), ground: impl Into<Ground>) -> Frame {
    let (w, h) = (w.max(1), h.max(1));
    let rows = plot.panels.len().max(1).div_ceil(COLUMNS);
    let cell = (h as f32 / (12. + 14. * rows as f32)).clamp(10., 48.);
    render(plot, (w, h), ground, cell)
}

/// The plot as `figure` asks for it in a PNG: its page at
/// [`super::sheet::PNG_DPI`] (less for big text), its text in points.
pub fn figure_still(plot: &DosePlot, figure: &Figure, theme: Theme) -> anyhow::Result<Frame> {
    figure.png(aspect(plot.panels.len()), theme, |s, theme, font, bold| {
        draw(s, plot, theme, font, bold)
    })
}

/// The plot as pixels, `w × h`, its text drawn for lines `cell_px` tall.
pub fn render(
    plot: &DosePlot,
    (w, h): (usize, usize),
    ground: impl Into<Ground>,
    cell_px: f32,
) -> Frame {
    let ground = ground.into();
    let mut frame = ground.raster(w.max(1), h.max(1));
    let (font, bold) = legume_tui::export::fonts(cell_px.max(6.));
    draw(&mut frame, plot, ground.theme, font, bold);
    Frame::from_raster(&frame, ground.colour)
}

/// The plot as a vector PDF page, as `figure` asks.
pub fn page(plot: &DosePlot, figure: &Figure, theme: Theme) -> Vector {
    figure.pdf(aspect(plot.panels.len()), theme, |s, theme, font, bold| {
        draw(s, plot, theme, font, bold)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lr_activity::ligand_effect::dose_response::DoseBin;
    use crate::view::propensity_plot::clip_rows;
    use legume_tui::map::raster::Frame as Raster;

    fn curve() -> DoseResponse {
        let x: Vec<f64> = (0..40).map(|k| 0.1 + 1.5 * k as f64 / 39.).collect();
        let fit: Vec<f64> = x.iter().map(|v| 0.3 + 0.05 * v).collect();
        DoseResponse {
            lo: fit.iter().map(|v| v - 0.01).collect(),
            hi: fit.iter().map(|v| v + 0.01).collect(),
            unadjusted: fit.iter().map(|v| v + 0.03).collect(),
            zero: (0.29, 0.28, 0.30),
            bins: (0..10)
                .map(|b| {
                    let x = 0.2 + 0.13 * b as f64;
                    DoseBin {
                        x,
                        y: 0.3 + 0.05 * x,
                        se: 0.01,
                        n: 30,
                    }
                })
                .collect(),
            doses: x.clone(),
            x,
            fit,
            n: 900,
            n_dosed: 300,
            capped: 2,
            bandwidth: 0.2,
        }
    }

    fn plot() -> DosePlot {
        DosePlot {
            title: "L1:R1  response by dose".into(),
            estimator: Estimator::Dr,
            scale: DoseScale::Log,
            show: DoseShow {
                marginal_density: true,
                ..DoseShow::default()
            },
            panels: vec![
                DosePanel {
                    scope: "whole tissue".into(),
                    curve: Ok(curve()),
                },
                DosePanel {
                    scope: "link community 1".into(),
                    curve: Err("150 dosed receivers, fewer than the 200 a curve needs".into()),
                },
                DosePanel {
                    scope: "link community 2".into(),
                    curve: Ok(curve()),
                },
            ],
        }
    }

    /// The curve and its band alone, nothing beside them.
    fn curve_only() -> DoseShow {
        DoseShow {
            bins: false,
            unadjusted: false,
            marginal_density: false,
            ..DoseShow::default()
        }
    }

    /// `d` alone in a plot showing `show`.
    fn one_panel(d: &DoseResponse, show: DoseShow) -> DosePlot {
        DosePlot {
            show,
            panels: vec![DosePanel {
                scope: "s".into(),
                curve: Ok(d.clone()),
            }],
            ..plot()
        }
    }

    /// Whether `f` is blue, as the band is, at `(x, y)`.
    fn blue(f: &Frame, x: usize, y: usize) -> bool {
        let q = &f.rgba[f.offset(x, y)..][..3];
        i32::from(q[2]) > i32::from(q[0]) + 30
    }

    #[test]
    fn a_plot_shows_the_bins_the_unadjusted_curve_and_the_marginal_dose_density_unless_told_not_to()
    {
        let show = DoseShow::default();
        assert!(show.bins && show.unadjusted && show.marginal_density);
        let settings = crate::view::pair_plot::DoseSettings::default();
        assert!(settings.unadjusted && settings.density);
        // the point at 0 only when asked for, so the dose axis zooms in on
        // the doses; the dashed no-dose line is always drawn
        assert!(!show.zero && !settings.zero);
        // drawn and smoothed along the square root of the dose
        assert_eq!(settings.scale, crate::view::args::DoseScaleShown::Sqrt);
    }

    #[test]
    fn a_bar_far_longer_than_the_rest_does_not_stretch_the_axis() {
        let range = |d: &DoseResponse| {
            let show = DoseShow {
                zero: true,
                ..DoseShow::default()
            };
            let v = panel_values(d, show);
            let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (lo, hi)
        };
        // bars of a size all count
        let d = curve();
        let (lo, hi) = range(&d);
        let last = d.bins.last().unwrap();
        assert!(hi >= last.y + last.se && lo <= d.zero.1, "{lo} {hi}");
        // one bin's bar and the no-dose band far past the rest do not
        let mut d = curve();
        d.bins[3].se = 1.0;
        d.zero = (0.29, -0.5, 1.1);
        let (lo, hi) = range(&d);
        assert!(lo > 0.25 && hi < 0.45, "stretched to {lo}..{hi}");
        // their means still count
        assert!(lo <= d.zero.0 && hi >= d.bins[3].y);
    }

    /// The y axis spans the estimate drawn: the dashed lines (the
    /// unadjusted curve, and the no-dose mean when no point marks it) are
    /// drawn on it, never stretch it.
    #[test]
    fn the_dashed_lines_leave_the_axis_alone() {
        for y_scale in [DoseYScale::Linear, DoseYScale::Sqrt, DoseYScale::Log1p] {
            let show = DoseShow {
                y_scale,
                ..DoseShow::default()
            };
            let mut far = curve();
            for v in far.unadjusted.iter_mut().skip(30) {
                *v += 5.0;
            }
            far.zero.0 = -3.0;
            assert_eq!(axes(&far, show), axes(&curve(), show), "{y_scale:?}");
        }
    }

    /// The key names a dashed line only where some panel draws it.
    #[test]
    fn the_key_names_only_the_dashed_lines_drawn() {
        let on = one_panel(&curve(), DoseShow::default());
        let marks_of = |p: &DosePlot| drawn_marks(p, &panel_axes(p));
        let (marks, no_dose) = marks_of(&on);
        assert!(marks.unadjusted && no_dose);
        let mut far = curve();
        for v in &mut far.unadjusted {
            *v += 5.0;
        }
        far.zero.0 = 5.0;
        let (marks, no_dose) = marks_of(&one_panel(&far, DoseShow::default()));
        assert!(!marks.unadjusted && !no_dose);
        assert!(!key(marks, no_dose, Estimator::Dr).contains("dashed"));
        // the point at 0 is always on its axis
        let zero = DoseShow {
            zero: true,
            ..DoseShow::default()
        };
        assert!(marks_of(&one_panel(&far, zero)).1);
    }

    /// A panel with no estimate to span is spanned by its dashed lines.
    #[test]
    fn with_no_estimate_the_dashed_lines_span_the_axis() {
        let mut d = curve();
        for v in d.fit.iter_mut().chain(&mut d.lo).chain(&mut d.hi) {
            *v = f64::NAN;
        }
        let show = DoseShow {
            bins: false,
            ..DoseShow::default()
        };
        let (_, _, lo, hi) = axes(&d, show).expect("an axis");
        assert!(lo <= d.zero.0 && hi >= d.unadjusted[39], "{lo}..{hi}");
    }

    /// A dashed line wholly off the panel draws nothing: not a line
    /// pressed along its edge.
    #[test]
    fn a_dashed_line_off_the_panel_is_not_drawn() {
        let frame = |d: &DoseResponse| {
            let p = one_panel(d, DoseShow::default());
            still(&p, (800, 400), Theme::Light).rgba
        };
        let mut none = curve();
        none.unadjusted.fill(f64::NAN);
        none.zero.0 = f64::NAN;
        let mut far = curve();
        for v in &mut far.unadjusted {
            *v += 5.0;
        }
        far.zero.0 = 5.0;
        assert!(frame(&far) == frame(&none), "drawn off the panel");
        // on the panel they are drawn
        assert!(frame(&curve()) != frame(&none));
    }

    /// A line inks only the panel's rows, however far its values run.
    #[test]
    fn a_line_stays_within_its_rows() {
        let mut f = Raster::blank(60, 60, [255, 255, 255]);
        let (x, y) = ([0.0, 1.0, 2.0, 3.0], [0.0, 3.0, -2.0, 1.0]);
        let px = |v: f64| 10.0 + 13.0 * v as f32;
        let py = |v: f64| 40.0 - 10.0 * v as f32;
        let ink = to_linear([0, 0, 0]);
        line(&mut f, (&x, &y), (&px, &py, (20.0, 40.0)), ink, false, 1.0);
        let img = f.to_image();
        let inked = |r: std::ops::Range<u32>| {
            r.flat_map(|y| (0..60).map(move |x| (x, y)))
                .filter(|&(x, y)| img.get_pixel(x, y).0[0] < 200)
                .count()
        };
        assert!(inked(22..39) > 0, "drawn on the panel");
        assert_eq!(inked(0..19) + inked(42..60), 0, "drawn off it");
    }

    /// A segment leaving the panel is cut where it crosses the edge.
    #[test]
    fn a_segment_is_cut_at_the_panel_edge() {
        let rows = (10.0, 50.0);
        // inside: as it is
        assert_eq!(
            clip_rows((0.0, 20.0), (10.0, 40.0), rows),
            Some(((0.0, 20.0), (10.0, 40.0)))
        );
        // up past the top: cut at it, a third of the way along
        assert_eq!(
            clip_rows((0.0, 40.0), (30.0, -50.0), rows),
            Some(((0.0, 40.0), (10.0, 10.0)))
        );
        // down past the bottom, from either end
        assert_eq!(
            clip_rows((0.0, 70.0), (20.0, 30.0), rows),
            Some(((10.0, 50.0), (20.0, 30.0)))
        );
        // across the panel: cut at both edges
        assert_eq!(
            clip_rows((0.0, 0.0), (60.0, 60.0), rows),
            Some(((10.0, 10.0), (50.0, 50.0)))
        );
        // wholly above or below: nothing
        assert_eq!(clip_rows((0.0, 0.0), (9.0, 5.0), rows), None);
        assert_eq!(clip_rows((0.0, 60.0), (9.0, 51.0), rows), None);
    }

    /// A figure too narrow for the full key still names the dashed lines.
    #[test]
    fn a_narrow_key_names_the_dashed_lines() {
        let show = DoseShow::default();
        assert_eq!(
            legend(show, true),
            [
                (Dashed::Unadjusted, "unadjusted"),
                (Dashed::NoDose, "no dose")
            ]
        );
        let no_unadjusted = DoseShow {
            unadjusted: false,
            ..show
        };
        assert_eq!(legend(no_unadjusted, true), [(Dashed::NoDose, "no dose")]);
        assert_eq!(legend(no_unadjusted, false), []);
    }

    #[test]
    fn a_bar_past_the_panel_ends_in_an_arrowhead() {
        let ink = to_linear([0, 0, 0]);
        let widths = |past: (bool, bool)| {
            let mut f = Raster::blank(40, 40, [255, 255, 255]);
            whisker(&mut f, 20, (5, 35), past, ink, 4);
            let img = f.to_image();
            let width = |y: u32| (0..40).filter(|&x| img.get_pixel(x, y).0[0] < 128).count();
            (width(7), width(20), width(33))
        };
        assert_eq!(widths((false, false)), (1, 1, 1));
        let (top, mid, bottom) = widths((true, true));
        assert!(top >= 3 && bottom >= 3 && mid == 1, "{top} {mid} {bottom}");
        let (top, _, bottom) = widths((true, false));
        assert!(top >= 3 && bottom == 1, "{top} {bottom}");
    }

    #[test]
    fn a_point_is_an_open_circle_over_its_bar() {
        let ink = to_linear([0, 0, 0]);
        let mut f = Raster::blank(40, 40, [255, 255, 255]);
        whisker(&mut f, 20, (2, 38), (false, false), ink, 4);
        open_circle(&mut f, (20.5, 20.5), 6.0, ink);
        let img = f.to_image();
        let dark = |x: u32, y: u32| img.get_pixel(x, y).0[0] < 128;
        // hollow, the bar hidden inside it, and inked around
        assert!(!dark(20, 20) && !dark(20, 17) && !dark(18, 20));
        for (x, y) in [(26, 20), (14, 20), (20, 26), (20, 14)] {
            assert!(dark(x, y), "rim at {x},{y}");
        }
        // the bar runs on past it
        assert!(dark(20, 5) && dark(20, 35));
    }

    #[test]
    fn with_no_dose_point_its_band_leaves_the_axis_alone() {
        let mut d = curve();
        d.zero = (0.29, 0.20, 0.38);
        let lowest = |zero: bool| {
            let show = DoseShow {
                bins: false,
                zero,
                ..DoseShow::default()
            };
            panel_values(&d, show)
                .into_iter()
                .fold(f64::INFINITY, f64::min)
        };
        assert!(lowest(true) <= 0.20);
        // nor its mean: that is the dashed line, drawn on the axis
        assert!(lowest(false) > 0.29);
    }

    #[test]
    fn with_no_dose_point_the_dose_axis_starts_at_the_smallest_dose() {
        // doses well away from 0
        let mut d = curve();
        for v in d.x.iter_mut().chain(&mut d.doses) {
            *v += 0.8;
        }
        for b in &mut d.bins {
            b.x += 0.8;
        }
        let band_width = |zero: bool| {
            let p = one_panel(
                &d,
                DoseShow {
                    zero,
                    ..curve_only()
                },
            );
            let (w, h) = (800, 400);
            let f = still(&p, (w, h), Theme::Light);
            (0..w).filter(|&x| (0..h).any(|y| blue(&f, x, y))).count()
        };
        let (from_zero, from_dosed) = (band_width(true), band_width(false));
        assert!(
            from_dosed as f64 > 1.3 * from_zero as f64,
            "{from_zero} columns from 0, {from_dosed} from the smallest dose"
        );
    }

    #[test]
    fn a_y_scale_keeps_the_sign_and_inverts() {
        assert_eq!(DoseYScale::Sqrt.apply(-4.0), -2.0);
        assert_eq!(DoseYScale::Sqrt.apply(9.0), 3.0);
        assert!((DoseYScale::Log1p.apply(-(1f64.exp() - 1.0)) + 1.0).abs() < 1e-12);
        assert_eq!(DoseYScale::Linear.apply(-0.3), -0.3);
        for s in [DoseYScale::Linear, DoseYScale::Sqrt, DoseYScale::Log1p] {
            for y in [-2.5, -0.01, 0.0, 0.3, 7.0] {
                assert!((s.invert(s.apply(y)) - y).abs() < 1e-12, "{s:?} {y}");
            }
        }
        assert_eq!(DoseYScale::default(), DoseYScale::Linear);
    }

    #[test]
    fn a_concave_y_scale_draws_the_middle_of_the_range_higher() {
        // a curve from near 0 to 4
        let mut d = curve();
        let n = d.x.len();
        d.fit = (0..n)
            .map(|k| 0.01 + 4.0 * k as f64 / (n - 1) as f64)
            .collect();
        d.lo = d.fit.iter().map(|v| v * 0.98).collect();
        d.hi = d.fit.iter().map(|v| v * 1.02).collect();
        d.zero = (0.5, 0.4, 0.6);
        let row = |y_scale: DoseYScale| {
            let show = DoseShow {
                zero: false,
                y_scale,
                ..curve_only()
            };
            let (w, h) = (800, 500);
            let f = still(&one_panel(&d, show), (w, h), Theme::Light);
            // the band's mean row in a column halfway along it
            let x = w * 3 / 5;
            let rows: Vec<usize> = (0..h).filter(|&y| blue(&f, x, y)).collect();
            assert!(!rows.is_empty(), "{y_scale:?}: no band at column {x}");
            rows.iter().sum::<usize>() / rows.len()
        };
        let linear = row(DoseYScale::Linear);
        for s in [DoseYScale::Sqrt, DoseYScale::Log1p] {
            let at = row(s);
            assert!(at + 20 < linear, "{s:?}: row {at}, linear {linear}");
        }
    }

    #[test]
    fn each_panel_has_its_own_dose_axis() {
        // the same curve, the second at twice the doses
        let near = curve();
        let mut far = curve();
        for v in far.x.iter_mut().chain(&mut far.doses) {
            *v *= 2.0;
        }
        let mut p = plot();
        p.show = DoseShow {
            zero: true,
            ..curve_only()
        };
        p.panels = [near, far]
            .into_iter()
            .map(|d| DosePanel {
                scope: "s".into(),
                curve: Ok(d),
            })
            .collect();
        let (w, h) = (1000, 400);
        let f = still(&p, (w, h), Theme::Light);
        // the columns with the band in them, as runs: one per panel
        let banded: Vec<bool> = (0..w).map(|x| (0..h).any(|y| blue(&f, x, y))).collect();
        let mut runs = Vec::new();
        let mut from = None;
        for (x, &b) in banded.iter().chain([&false]).enumerate() {
            match (b, from) {
                (true, None) => from = Some(x),
                (false, Some(a)) => {
                    runs.push(x - a);
                    from = None;
                }
                _ => {}
            }
        }
        assert_eq!(runs.len(), 2, "{runs:?}");
        // each fills its own panel alike
        assert!(runs[0].abs_diff(runs[1]) <= 3, "{runs:?}");
    }

    #[test]
    fn the_curve_and_its_band_are_drawn_in_blue() {
        let mut p = plot();
        p.show = curve_only();
        p.panels.truncate(1);
        for theme in [Theme::Light, Theme::Dark] {
            let f = still(&p, (800, 600), theme);
            let (mut blue, mut red) = (0, 0);
            for [r, _, b, _] in f.rgba.as_chunks::<4>().0 {
                let (r, b) = (i32::from(*r), i32::from(*b));
                blue += usize::from(b > r + 30);
                red += usize::from(r > b + 30);
            }
            assert!(blue > 10 * red, "{theme:?}: {blue} blue, {red} warm pixels");
        }
    }

    #[test]
    fn the_no_dose_mean_is_a_gray_dashed_line_across_the_panel() {
        let mut p = plot();
        p.show = curve_only();
        p.panels.truncate(1);
        // above the band over most doses, inside the axis the band sets
        if let Ok(d) = &mut p.panels[0].curve {
            d.zero = (0.37, 0.36, 0.38);
        }
        let (w, h) = (800, 600);
        for theme in [Theme::Light, Theme::Dark] {
            let bg = theme.background().map(i32::from);
            let f = still(&p, (w, h), theme);
            // the most dashes of gray along any row inside the panel, right
            // of the response axis's labels
            let dashes = (h / 8..7 * h / 8)
                .map(|y| {
                    let gray = |x: usize| {
                        let q = &f.rgba[f.offset(x, y)..][..3];
                        let [r, g, b] = [q[0], q[1], q[2]].map(i32::from);
                        (r - g).abs() < 12 && (g - b).abs() < 12 && (r - bg[0]).abs() > 40
                    };
                    (w / 5..w).filter(|&x| gray(x) && !gray(x - 1)).count()
                })
                .max()
                .unwrap_or(0);
            assert!(dashes >= 15, "{theme:?}: {dashes} dashes at most in a row");
        }
    }

    #[test]
    fn a_wider_line_inks_more_pixels() {
        let x: Vec<f64> = (0..40).map(f64::from).collect();
        let y: Vec<f64> = x.iter().map(|v| 50.0 + 0.5 * v).collect();
        let inked = |width: f32| {
            let mut f = Raster::blank(200, 120, [255, 255, 255]);
            let (px, py) = (
                |v: f64| (10.0 + 4.0 * v) as f32,
                |v: f64| (120.0 - v) as f32,
            );
            line(
                &mut f,
                (&x, &y),
                (&px, &py, (0.0, f32::INFINITY)),
                to_linear([0, 0, 0]),
                true,
                width,
            );
            f.to_image().pixels().filter(|p| p.0[0] < 250).count()
        };
        let (thin, wide) = (inked(1.0), inked(3.0));
        // an anti-aliased hairline already touches two pixels across
        assert!(
            wide as f64 > 1.8 * thin as f64,
            "{thin} pixels at 1, {wide} at 3"
        );
    }

    /// Panels side by side say the same things: when one's counts fit only
    /// without its capped receivers, every panel leaves them out, and a
    /// scope too long anywhere is short everywhere.
    #[test]
    fn panels_share_their_headings_form() {
        use crate::view::sheet::testing::Fills;
        let panel = |k: i64, (n, n_dosed, capped)| {
            let mut d = curve();
            (d.n, d.n_dosed, d.capped) = (n, n_dosed, capped);
            DosePanel {
                scope: Scope::community(k),
                curve: Ok(d),
            }
        };
        let panels = [panel(10, (12396, 10761, 20)), panel(2, (6198, 174, 3))];
        let s = Fills {
            size: (1000, 1000),
            fills: Vec::new(),
            texts: Vec::new(),
        };
        let (font, _) = Vector::fonts();
        let room = s.width(font, "n 6198, dosed 174, 3 capped");
        let heads = headings(&s, font, &panels, |_| room);
        let lines: Vec<Vec<&str>> = heads
            .iter()
            .map(|h| h.iter().map(|(l, _)| l.as_str()).collect())
            .collect();
        assert_eq!(
            lines,
            [
                ["link community 10", "n 12396, dosed 10761"],
                ["link community 2", "n 6198, dosed 174"]
            ]
        );
        let narrow = s.width(font, "n 6198");
        let heads = headings(&s, font, &panels, |_| narrow);
        let scopes: Vec<&str> = heads.iter().map(|h| h[0].0.as_str()).collect();
        assert_eq!(scopes, ["LC 10", "LC 2"]);
        // counts fit no panel in any form: no panel shows them
        let heads = headings(&s, font, &panels, |_| s.width(font, "LC 10"));
        assert!(heads.iter().all(|h| h.len() == 1), "{heads:?}");
    }

    /// The key names the estimate the curve draws.
    #[test]
    fn the_key_names_the_estimate() {
        let show = DoseShow::default();
        assert!(key(show, true, Estimator::Dr).starts_with("solid: doubly robust,"));
        assert!(key(show, true, Estimator::Outcome).starts_with("solid: outcome model,"));
        assert!(key(show, true, Estimator::Ipw).starts_with("solid: weighted (IPW),"));
    }

    /// With no size asked, a page keeps the plot's own shape: one row of
    /// panels is a wide strip.
    #[test]
    fn a_page_keeps_the_plots_own_shape() {
        let p = one_panel(&curve(), DoseShow::default());
        let pdf = page(&p, &Figure::default(), Theme::Light).finish();
        let (w, h) = crate::view::sheet::testing::vector_page(&pdf);
        assert_eq!((w, h), (504., 504. * aspect(1)));
    }

    /// A paper panel, 86 pt square with 5 pt text and no title, is mostly
    /// its axes: no room is kept for a title or a full key not drawn, only
    /// a line for the legend of the dashed lines.
    #[test]
    fn a_small_square_figure_is_mostly_its_panel() {
        use crate::view::sheet::testing::Fills;
        use crate::view::sheet::Vector;
        let mut p = one_panel(&curve(), DoseShow::default());
        Figure {
            title: Some(String::new()),
            ..Default::default()
        }
        .titled(&mut p.title);
        let side = (86. * Vector::units_per_pt(5.)).round() as i32;
        let mut s = Fills {
            size: (side, side),
            fills: Vec::new(),
            texts: Vec::new(),
        };
        let (font, bold) = Vector::fonts();
        draw(&mut s, &p, Theme::Light, font, bold);
        // the panel's y axis, one unit wide, and its x axis, one tall
        let tall = s
            .fills
            .iter()
            .filter(|r| r[2] - r[0] == 1)
            .map(|r| r[3] - r[1]);
        let wide = s
            .fills
            .iter()
            .filter(|r| r[3] - r[1] == 1)
            .map(|r| r[2] - r[0]);
        let (ph, pw) = (tall.max().unwrap(), wide.max().unwrap());
        assert!(ph * 5 > side * 2, "panel {ph} of {side} tall");
        assert!(pw * 2 > side, "panel {pw} of {side} wide");
        assert!(!s.texts.iter().any(|t| t == &plot().title), "no title");
        assert!(
            !s.texts.iter().any(|t| t.starts_with("solid:")),
            "no full key: it does not fit"
        );
        // the legend names the dashed lines, title or not
        for (_, label) in legend(p.show, true) {
            assert!(s.texts.iter().any(|t| t == label), "{label}");
        }
    }

    /// The page as `--plot-background` asks: by default the theme's, as
    /// before; a colour filled and inked to read on it; none unfilled,
    /// transparent in the PNG, inked as on white. Hollow points are filled
    /// with the page's colour, so none of the theme's grey is left.
    #[test]
    fn a_page_takes_the_background_asked() {
        use crate::view::sheet::testing::{fills, page_fill};
        use crate::view::sheet::Backdrop;
        let p = one_panel(&curve(), DoseShow::default());
        let near =
            |a: [f32; 3], b: [u8; 3]| (0..3).all(|k| (a[k] - b[k] as f32 / 255.).abs() < 1e-3);
        let sized = |background| Figure {
            size_pt: Some((86., 86.)),
            font_pt: Some(5.5),
            background,
            ..Default::default()
        };
        // the default: the theme's page, filled, in the PDF and the PNG
        for theme in [Theme::Light, Theme::Dark] {
            let pdf = page(&p, &sized(None), theme).finish();
            assert!(
                near(page_fill(&pdf).unwrap(), theme.background()),
                "{theme:?}"
            );
            let f = figure_still(&p, &sized(None), theme).unwrap();
            let [r, g, b] = theme.background();
            assert_eq!(f.rgba[..4], [r, g, b, 255], "{theme:?}");
        }
        let grey = Theme::Light.background();
        for (asked, colour, fill) in [
            (Backdrop::Colour([255; 3]), [255; 3], true),
            (Backdrop::None, [255; 3], false),
        ] {
            for theme in [Theme::Light, Theme::Dark] {
                let figure = sized(Some(asked));
                // inked as on a light page, whatever the theme
                assert_eq!(figure.ground(theme).theme, Theme::Light, "{asked:?}");
                let pdf = page(&p, &figure, theme).finish();
                let all = fills(&pdf);
                assert_eq!(page_fill(&pdf).is_some(), fill, "{asked:?}");
                if fill {
                    assert!(near(page_fill(&pdf).unwrap(), colour));
                }
                assert!(
                    !all.iter().any(|&c| near(c, grey)),
                    "{asked:?} {theme:?}: no grey left"
                );
                assert!(!all.iter().any(|&c| near(c, Theme::Dark.background())));
                // its text in the light theme's ink, never the dark's
                assert!(all.iter().any(|&c| near(c, Theme::Light.text())));
                assert!(!all.iter().any(|&c| near(c, Theme::Dark.text())));
                // the hollow points filled with the page's colour
                assert!(all.iter().any(|&c| near(c, colour)), "{asked:?}");
                let f = figure_still(&p, &figure, theme).unwrap();
                let alpha = if fill { 255 } else { 0 };
                assert_eq!(f.rgba[3], alpha, "{asked:?}: the corner");
                // text inked dark, as on a light page
                let inked = |f: &Frame| {
                    let ink = Theme::Light.text();
                    f.rgba
                        .chunks(4)
                        .any(|px| px[3] == 255 && (0..3).all(|k| px[k].abs_diff(ink[k]) < 8))
                };
                assert!(inked(&f), "{asked:?} {theme:?}: dark text");
                // the same without a size asked
                let size = (STILL_WIDTH, still_height(STILL_WIDTH, 1));
                let f = still(&p, size, figure.ground(theme));
                assert_eq!(f.rgba[3], alpha, "{asked:?}: the still's corner");
                assert!(inked(&f), "{asked:?} {theme:?}: the still's dark text");
            }
        }
        // a dark colour: filled with it, inked as on the dark theme
        let figure = sized(Some(Backdrop::Colour([32; 3])));
        assert_eq!(figure.ground(Theme::Light).theme, Theme::Dark);
        let pdf = page(&p, &figure, Theme::Light).finish();
        assert!(near(page_fill(&pdf).unwrap(), [32; 3]));
    }

    #[test]
    fn it_draws_as_pixels_and_a_page_and_a_table() {
        let p = plot();
        for theme in [Theme::Light, Theme::Dark] {
            let size = (STILL_WIDTH, still_height(STILL_WIDTH, p.panels.len()));
            let f = still(&p, size, theme);
            assert_eq!((f.w, f.h), size);
            let pdf = page(&p, &Figure::default(), theme).finish();
            crate::view::sheet::testing::vector_page(&pdf);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.tsv");
        write_tsv(&p, &path).unwrap();
        let t = std::fs::read_to_string(&path).unwrap();
        // two drawn scopes: 40 curve and 40 unadjusted points, a no-dose
        // point and 10 bins each, under one header
        assert_eq!(t.lines().count(), 1 + 2 * (40 * 2 + 1 + 10));
        assert!(t.lines().all(|l| !l.starts_with("link community 1")));
    }
}
