//! A pair's threshold–response curve: the competent effect, by the
//! estimate the list shows, at each exposure threshold, as a percent
//! change, with its pointwise 95%
//! intervals as whiskers and the simultaneous 95% band over the
//! thresholds shaded behind. The x axis is the threshold's quantile among
//! the positive exposures. The table's effect is the average over these
//! thresholds, weighted by their evidence: it is drawn dashed across the
//! plot, and the threshold it leans on most is ringed.
//!
//! Drawn on a [`Sheet`]: on screen and in a PNG as pixels, in a PDF as
//! paths and text.

use super::color::{to_linear, Rgb, Theme};
use super::render::Frame;
use super::sheet::{cut, fitting, x_labels, Anchor, Figure, Ground, Sheet, Vector};
use crate::lr_activity::ligand_effect::output::CurveRow;
use legume_tui::map::colour::Lin;
use legume_tui::map::text::Font;

/// What the plot shows.
pub struct Curve {
    pub title: String,
    /// Its points, by the estimate drawn ([`CurveRow::by`]): the shade is
    /// their simultaneous band where they hold one (the doubly robust
    /// curve's), else their pointwise interval.
    pub points: Vec<CurveRow>,
    /// The threshold τ the table's average leans on most, ringed when it
    /// is a point.
    pub top: Option<f64>,
    /// The table's effect (log rate ratio): the average over thresholds.
    pub average: Option<f64>,
}

/// A log rate ratio as a percent change.
pub(super) fn pct(x: f64) -> f64 {
    x.exp_m1() * 100.
}

/// The line's colour, and the band's under it.
fn ink(theme: Theme) -> Rgb {
    match theme {
        Theme::Dark => [110, 170, 255],
        Theme::Light => [25, 85, 190],
    }
}

/// Percent ticks as their labels, signed, with the decimals that say each
/// exactly (`-0.25%`, not `-0.2%`).
pub(crate) fn percent_labels(ticks: &[f64]) -> Vec<String> {
    tick_labels(ticks)
        .into_iter()
        .zip(ticks)
        .map(|(l, &t)| {
            if t > 0. {
                format!("+{l}%")
            } else {
                format!("{l}%")
            }
        })
        .collect()
}

/// Three to six round ticks covering `lo..=hi`.
pub fn ticks(lo: f64, hi: f64) -> Vec<f64> {
    if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
        return vec![if lo.is_finite() { lo } else { 0. }];
    }
    let raw = (hi - lo) / 4.;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1., 2., 2.5, 5., 10.]
        .iter()
        .map(|m| m * mag)
        .find(|s| (hi - lo) / s <= 5.)
        .unwrap_or(10. * mag);
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    (first..=last).map(|k| k as f64 * step).collect()
}

/// `ticks` as labels, all with the fewest decimals (up to six) at which
/// each prints exactly, so a quarter step is not rounded to its neighbour.
pub fn tick_labels(ticks: &[f64]) -> Vec<String> {
    let exact = |d: usize| {
        let scale = 10f64.powi(d as i32);
        ticks
            .iter()
            .all(|t| ((t * scale).round() - t * scale).abs() < 1e-6)
    };
    let d = (0..=6).find(|&d| exact(d)).unwrap_or(6);
    ticks.iter().map(|t| format!("{t:.d$}")).collect()
}

/// The y range `c` is drawn over, in percent: its points' and the
/// average's, with 0, padded; `None` when no threshold has a point.
#[cfg(test)]
pub fn y_range(c: &Curve) -> Option<(f64, f64)> {
    layout(c).1
}

/// The points that can be drawn, by quantile, as percent changes; their
/// y range (with 0 and the average), padded.
fn layout(c: &Curve) -> (Vec<CurveRow>, Option<(f64, f64)>) {
    let points = &c.points;
    // In percent from here on.
    let mut pts: Vec<CurveRow> = points
        .iter()
        .filter(|p| p.quantile.is_finite() && p.effect.is_finite())
        .map(|p| CurveRow {
            effect: pct(p.effect),
            lo: pct(p.lo),
            hi: pct(p.hi),
            band_lo: pct(p.band_lo),
            band_hi: pct(p.band_hi),
            ..*p
        })
        .collect();
    pts.sort_by(|a, b| a.quantile.total_cmp(&b.quantile));
    let ys = pts
        .iter()
        .flat_map(|p| [p.effect, p.lo, p.hi, p.band_lo, p.band_hi])
        .chain(c.average.map(pct))
        .filter(|v| v.is_finite())
        .chain(std::iter::once(0.));
    let (lo, hi) = ys.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), y| {
        (a.min(y), b.max(y))
    });
    if pts.is_empty() {
        return (pts, None);
    }
    let pad = ((hi - lo) * 0.08).max(0.1);
    (pts, Some((lo - pad, hi + pad)))
}

/// The key's two lines: both drawn, or neither (the dashes and the ring
/// need the second).
fn key(simultaneous: bool) -> [&'static str; 2] {
    [
        if simultaneous {
            "line: effect at each threshold; whiskers: pointwise 95%; shade: simultaneous 95% band"
        } else {
            "line: effect at each threshold; whiskers and shade: pointwise 95%"
        },
        if simultaneous {
            "dashed: the table's effect, averaged over thresholds; ring: the threshold it weighs most"
        } else {
            "dashed: the table's effect, averaged over thresholds; ring: the doubly robust average's top"
        },
    ]
}

/// Draw `c` over the whole of `s` in `font` (titles in `bold`). Room is
/// kept for the title and the key only when they are drawn.
pub fn draw<S: Sheet>(s: &mut S, c: &Curve, theme: Theme, font: Font, bold: Font) {
    let page = theme.page();
    let (text_ink, dim) = (to_linear(page.text), to_linear(page.muted));
    let (w, h) = s.size();
    let lh = font.line_height() as i32;
    let top = if c.title.is_empty() {
        lh / 2
    } else {
        let title = cut(s, bold, &c.title, w - lh);
        s.text(bold, &title, (lh / 2, lh / 4), Anchor::Left, text_ink);
        lh * 2
    };
    let (pts, range) = layout(c);
    let Some((y_lo, y_hi)) = range else {
        let msg = "no threshold-response curve: not estimable at any threshold";
        s.text(font, msg, (lh / 2, 2 * lh), Anchor::Left, text_ink);
        return;
    };
    let simultaneous = pts
        .iter()
        .any(|p| p.band_lo.is_finite() && p.band_hi.is_finite());
    let key = key(simultaneous);
    let keyed = key.iter().all(|line| s.width(font, line) <= w - lh);
    let ys = ticks(y_lo, y_hi);
    let y_labels = percent_labels(&ys);
    let left = y_labels.iter().map(|l| s.width(font, l)).max().unwrap_or(0) + lh * 2;
    let bottom = if keyed { lh * 5 } else { lh * 3 };
    let right = lh;
    let (x0, x1, y0, y1) = (
        left,
        (w - right).max(left + 2),
        top,
        (h - bottom).max(top + 2),
    );
    let px = |q: f64| x0 as f32 + (q.clamp(0., 1.) as f32) * (x1 - x0) as f32;
    let py = |v: f64| {
        let t = ((v - y_lo) / (y_hi - y_lo)).clamp(0., 1.) as f32;
        y1 as f32 - t * (y1 - y0) as f32
    };
    // Axes and the zero line.
    s.fill([x0, y1, x1, y1 + 1], dim);
    s.fill([x0, y0, x0 + 1, y1 + 1], dim);
    dashed(s, (x0, x1), py(0.) as i32, (lh / 8).max(2), 1, dim);
    for (&y, l) in ys.iter().zip(&y_labels) {
        let at = py(y) as i32;
        s.fill([x0 - lh / 3, at, x0, at + 1], dim);
        s.text(font, l, (x0 - lh / 2, at - lh / 2), Anchor::Right, text_ink);
    }
    let quarters = (0..=4).map(|k| (px(k as f64 / 4.) as i32, format!("{}", k * 25)));
    for (at, _) in quarters.clone() {
        s.fill([at, y1, at + 1, y1 + lh / 3], dim);
    }
    x_labels(s, font, quarters, y1 + lh / 2, text_ink);
    let titles = [
        "exposure threshold: percentile of the positive exposures",
        "threshold: exposure percentile",
        "threshold percentile",
    ];
    if let Some(xt) = fitting(s, font, w - lh, &titles) {
        let at = ((x0 + x1) / 2).clamp(
            lh / 2 + s.width(font, xt) / 2,
            w - lh / 2 - s.width(font, xt) / 2,
        );
        s.text(font, xt, (at, y1 + lh * 3 / 2), Anchor::Centre, text_ink);
    }
    s.text_up(font, "% change", (lh / 4, (y0 + y1) / 2 + 2 * lh), text_ink);

    let line = to_linear(ink(theme));
    // The simultaneous band, else the pointwise interval, column by column
    // between its points.
    let band: Vec<(f32, f32, f32)> = pts
        .iter()
        .map(|p| match simultaneous {
            true => (p.quantile, p.band_hi, p.band_lo),
            false => (p.quantile, p.hi, p.lo),
        })
        .filter(|(_, hi, lo)| hi.is_finite() && lo.is_finite())
        .map(|(q, hi, lo)| (px(q), py(hi), py(lo)))
        .collect();
    s.band(&band, line, 0.16);
    // Pointwise intervals, the curve and its points.
    let r = (lh as f32 / 5.).max(1.5);
    for p in &pts {
        if p.lo.is_finite() && p.hi.is_finite() {
            let x = px(p.quantile);
            s.segment((x, py(p.hi)), (x, py(p.lo)), 2., line, 0.9);
        }
    }
    for w in pts.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let (pa, pb) = (
            (px(a.quantile), py(a.effect)),
            (px(b.quantile), py(b.effect)),
        );
        s.segment(pa, pb, 1., line, 1.);
    }
    // The table's average, dashed across the plot.
    if let Some(avg) = c.average.map(pct).filter(|v| v.is_finite()) {
        dashed(s, (x0, x1), py(avg) as i32, (lh / 2).max(4), 2, text_ink);
    }
    for p in &pts {
        let at = (px(p.quantile), py(p.effect));
        s.disc(at, r, line);
        let ringed = c
            .top
            .is_some_and(|t| (t - p.tau).abs() <= 1e-6 * t.abs().max(1.));
        if ringed {
            s.ring(at, r + 1.5, 1.0, text_ink);
        }
    }
    if keyed {
        let hint = to_linear(page.hint);
        for (k, l) in key.iter().enumerate() {
            let y = h - (2 - k as i32) * lh - lh / 4;
            s.text(font, l, (lh / 2, y), Anchor::Left, hint);
        }
    }
}

/// A dashed line from column `x0` to `x1` at row `y`: dashes `dash` long,
/// gaps as long, `thick` thick.
pub(super) fn dashed<S: Sheet>(
    s: &mut S,
    span: (i32, i32),
    y: i32,
    dash: i32,
    thick: i32,
    ink: Lin,
) {
    dashed_line(s, false, y, span, (dash, thick), ink, &[]);
}

/// A dashed line at `at` from `a` to `b`, a column when `up` else a row,
/// its dashes `dash` long and `thick`, none touching any of `gaps`
/// (`[x0, y0, x1, y1]`).
pub(super) fn dashed_line<S: Sheet>(
    s: &mut S,
    up: bool,
    at: i32,
    (a, b): (i32, i32),
    (dash, thick): (i32, i32),
    ink: Lin,
    gaps: &[[f32; 4]],
) {
    for v in (a..b).step_by(2 * dash.max(1) as usize) {
        let end = (v + dash).min(b);
        let r = if up {
            [at, v, at + thick, end]
        } else {
            [v, at, end, at + thick]
        };
        let f = r.map(|v| v as f32);
        let open = |g: &[f32; 4]| f[0] < g[2] && g[0] < f[2] && f[1] < g[3] && g[1] < f[3];
        if !gaps.iter().any(open) {
            s.fill(r, ink);
        }
    }
}

/// Width of a curve the viewer saves (`s`) at export scale 1.
pub const STILL_WIDTH: usize = 1200;

/// The plot's height over its width.
const ASPECT: f32 = 0.6;

/// A curve's height `w` wide, as every still draws it.
pub fn still_height(w: usize) -> usize {
    (w * 3 / 5).max(1)
}

/// The plot as a still image `w × h`, its text sized to the image as the
/// screen sizes it to its cells.
pub fn still(c: &Curve, (w, h): (usize, usize), ground: impl Into<Ground>) -> Frame {
    let (w, h) = (w.max(1), h.max(1));
    let cell = (h as f32 / 28.).clamp(10., 64.);
    render(c, (w, h), ground, cell)
}

/// The plot as `figure` asks for it in a PNG: its page at
/// [`super::sheet::PNG_DPI`] (less for big text), its text in points.
pub fn figure_still(c: &Curve, figure: &Figure, theme: Theme) -> anyhow::Result<Frame> {
    figure.png(ASPECT, theme, |s, theme, font, bold| {
        draw(s, c, theme, font, bold)
    })
}

/// The plot as pixels, `w × h`, its text drawn for lines `cell_px` tall.
pub fn render(c: &Curve, (w, h): (usize, usize), ground: impl Into<Ground>, cell_px: f32) -> Frame {
    let ground = ground.into();
    let mut frame = ground.raster(w.max(1), h.max(1));
    let (font, bold) = legume_tui::export::fonts(cell_px.max(6.));
    draw(&mut frame, c, ground.theme, font, bold);
    Frame::from_raster(&frame, ground.colour)
}

/// The plot as a vector PDF page, as `figure` asks.
pub fn page(c: &Curve, figure: &Figure, theme: Theme) -> Vector {
    figure.pdf(ASPECT, theme, |s, theme, font, bold| {
        draw(s, c, theme, font, bold)
    })
}
