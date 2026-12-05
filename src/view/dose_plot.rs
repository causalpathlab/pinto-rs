//! A pair's doubly robust response by dose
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
use super::curve::{dashed, shade, tick_labels, ticks};
use super::pdf::{chart_fits, chart_page, CHART_PAGE};
use super::propensity_plot::line;
use super::render::Frame;
use crate::lr_activity::ligand_effect::dose_response::{DoseResponse, DoseScale};
use crate::util::common::upper_median;
use legume_tui::export::Page;
use legume_tui::map::colour::Lin;
use legume_tui::map::raster::{self, Frame as Raster};
use legume_tui::map::text::{self, Font};
use std::io::Write as _;

/// Panels per row.
const COLUMNS: usize = 5;

/// One scope's panel: its name, and its curve or why there is none.
#[derive(Clone, Debug)]
pub struct DosePanel {
    pub scope: String,
    pub curve: Result<DoseResponse, String>,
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
        "scope\tpart\tdose\tvalue\tlo\thi\tn\tdosed\tcapped\tbandwidth"
    )?;
    for p in &plot.panels {
        let Ok(d) = &p.curve else { continue };
        let tail = format!("{}\t{}\t{}", d.n_dosed, d.capped, d.bandwidth);
        let s = &p.scope;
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

/// The response values a panel's axis spans: its curves, the band, every
/// point, and each bar (a bin's SE, no dose's 95% band) no longer than
/// [`LONG_BAR`] times the median bar; a longer one runs past the panel.
fn panel_values(d: &DoseResponse, show: DoseShow) -> Vec<f64> {
    let mut v: Vec<f64> = d.fit.iter().chain(&d.lo).chain(&d.hi).copied().collect();
    if show.unadjusted {
        v.extend(&d.unadjusted);
    }
    // each bar as its point, its ends and its longer half; with no point
    // at 0, its mean alone, drawn as the dashed line
    let mut bars = Vec::new();
    if show.zero {
        let (y, lo, hi) = d.zero;
        bars.push((y, lo, hi, (y - lo).max(hi - y)));
    } else {
        v.push(d.zero.0);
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
    v
}

/// A bar at `x` from row `top` to `bottom`, ending in an arrowhead `head`
/// rows long at each end that `past` (above, below) says the bar runs on
/// beyond.
fn whisker(
    frame: &mut Raster,
    x: i32,
    (top, bottom): (i32, i32),
    past: (bool, bool),
    ink: Lin,
    head: i32,
) {
    let at = |v: i32| v.max(0) as usize;
    frame.fill([at(x), at(top), at(x + 1), at(bottom + 1)], ink);
    // a filled triangle, its tip at the bar's end
    for i in 0..head {
        if past.0 {
            frame.fill(
                [at(x - i), at(top + i), at(x + i + 1), at(top + i + 1)],
                ink,
            );
        }
        if past.1 {
            frame.fill(
                [at(x - i), at(bottom - i), at(x + i + 1), at(bottom - i + 1)],
                ink,
            );
        }
    }
}

/// A point as an open circle of radius `r` around `(x, y)`: filled with
/// the background, so a bar through it stops at its rim.
fn open_circle(frame: &mut Raster, (x, y): (f32, f32), r: f32, ink: Lin) {
    let bg = frame.background();
    raster::stamp(frame, x, y, r, raster::Shape::Circle, bg, 1.0);
    raster::ring(frame, x, y, r, ink);
}

/// Draw `plot` over the whole of `frame` in `font` (titles in `bold`).
pub fn draw(frame: &mut Raster, plot: &DosePlot, theme: Theme, font: Font, bold: Font) {
    let page = theme.page();
    let bg = frame.background();
    let (text_ink, dim, hint) = (
        to_linear(page.text),
        to_linear(page.muted),
        to_linear(page.hint),
    );
    let (curve_ink, zero_ink): (Lin, Lin) = match theme {
        Theme::Light => (to_linear([45, 120, 205]), to_linear([140, 140, 140])),
        Theme::Dark => (to_linear([120, 185, 255]), to_linear([150, 150, 150])),
    };
    let (w, h) = (frame.w as i32, frame.h as i32);
    let lh = font.line_height() as i32;
    text::draw(frame, bold, &plot.title, lh / 2, lh / 4, text_ink, bg);

    let n = plot.panels.len().max(1);
    let cols = n.min(COLUMNS) as i32;
    let rows = n.div_ceil(COLUMNS) as i32;
    // below the last row: the axis's title and the key; between rows, a
    // panel's dose tick labels and the next one's two heading lines
    let (top, bottom, left_pad, gap_x, gap_y) = (lh * 2, lh * 5, lh * 5, lh * 2, lh * 5);
    let pw = ((w - left_pad - lh - gap_x * (cols - 1)) / cols).max(4);
    let ph = ((h - top - bottom - gap_y * rows) / rows).max(4);
    for (j, p) in plot.panels.iter().enumerate() {
        let (c, r) = ((j % COLUMNS) as i32, (j / COLUMNS) as i32);
        let x0 = left_pad + c * (pw + gap_x);
        let y0 = top + gap_y + r * (ph + gap_y);
        let (x1, y1) = (x0 + pw, y0 + ph);
        let head2 = match &p.curve {
            Ok(d) if d.capped > 0 => format!("n {}, dosed {}, {} capped", d.n, d.n_dosed, d.capped),
            Ok(d) => format!("n {}, dosed {}", d.n, d.n_dosed),
            Err(why) => why.chars().take((pw / (lh / 2).max(1)) as usize).collect(),
        };
        text::draw(
            frame,
            font,
            &p.scope,
            x0,
            y0 - lh * 2 - lh / 2,
            text_ink,
            bg,
        );
        text::draw(frame, font, &head2, x0, y0 - lh - lh / 4, hint, bg);
        frame.fill(
            [x0 as usize, y1 as usize, x1 as usize, y1 as usize + 1],
            dim,
        );
        frame.fill(
            [x0 as usize, y0 as usize, x0 as usize + 1, y1 as usize + 1],
            dim,
        );
        let Ok(d) = &p.curve else { continue };
        // the panel's own dose axis: from no dose (or, with no point
        // there, its smallest dose) to its curve's end
        let x_hi = d.x.last().copied().unwrap_or(f64::NAN);
        let x_lo = if plot.show.zero {
            0.0
        } else {
            d.x.iter()
                .chain(&d.doses)
                .chain(d.bins.iter().map(|b| &b.x))
                .copied()
                .fold(f64::INFINITY, f64::min)
        };
        // the response axis on its scale: its range, padding and every
        // position taken there
        let sy = |v: f64| plot.show.y_scale.apply(v);
        let (y_lo, y_hi) = panel_values(d, plot.show)
            .into_iter()
            .map(sy)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                (a.min(v), b.max(v))
            });
        if !(y_lo.is_finite() && y_hi > y_lo && x_hi > x_lo) {
            continue;
        }
        let pad = (y_hi - y_lo) * 0.06;
        let (y_lo, y_hi) = (y_lo - pad, y_hi + pad);
        let px = |v: f64| {
            let t = ((v - x_lo) / (x_hi - x_lo)).clamp(0., 1.) as f32;
            x0 as f32 + t * (x1 - x0 - lh) as f32 + lh as f32 / 2.
        };
        let py = |v: f64| {
            let t = ((sy(v) - y_lo) / (y_hi - y_lo)).clamp(0., 1.) as f32;
            y1 as f32 - t * (y1 - y0) as f32
        };
        // round responses, placed on the scale
        let yt = ticks(
            plot.show.y_scale.invert(y_lo),
            plot.show.y_scale.invert(y_hi),
        );
        for (&yv, s) in yt.iter().zip(tick_labels(&yt)) {
            let at = py(yv) as i32;
            frame.fill(
                [
                    (x0 - lh / 3) as usize,
                    at as usize,
                    x0 as usize,
                    at as usize + 1,
                ],
                dim,
            );
            let tw = font.width(&s) as i32;
            text::draw(frame, font, &s, x0 - lh / 2 - tw, at - lh / 2, text_ink, bg);
        }
        let xt = ticks(x_lo, x_hi);
        for (&xv, s) in xt.iter().zip(tick_labels(&xt)) {
            let at = px(xv) as i32;
            frame.fill(
                [
                    at as usize,
                    y1 as usize,
                    at as usize + 1,
                    (y1 + lh / 3) as usize,
                ],
                dim,
            );
            let tw = font.width(&s) as i32;
            text::draw(frame, font, &s, at - tw / 2, y1 + lh / 2, text_ink, bg);
        }
        if plot.show.marginal_density {
            for &v in &d.doses {
                let at = px(v) as usize;
                frame.fill([at, (y1 - lh / 2) as usize, at + 1, y1 as usize], hint);
            }
        }
        let band: Vec<(f32, f32, f32)> = (0..d.x.len())
            .filter(|&k| d.lo[k].is_finite() && d.hi[k].is_finite())
            .map(|k| (px(d.x[k]), py(d.hi[k]), py(d.lo[k])))
            .collect();
        shade(frame, &band, curve_ink, 0.22);
        // the mean with no dose, dashed across the panel
        if d.zero.0.is_finite() {
            let thick = (lh / 10).max(2);
            let y = py(d.zero.0) as i32 - thick / 2;
            let span = (px(x_lo) as i32, px(x_hi) as i32);
            dashed(
                frame,
                span,
                y.max(0) as usize,
                (lh / 4).max(2),
                thick as usize,
                zero_ink,
            );
        }
        if plot.show.unadjusted {
            let stroke = (lh as f32 / 8.0).max(2.0);
            line(
                frame,
                (&d.x, &d.unadjusted),
                &px,
                &py,
                text_ink,
                true,
                stroke,
            );
        }
        line(frame, (&d.x, &d.fit), &px, &py, curve_ink, false, 1.0);
        // a point with its interval as a short vertical bar, an arrowhead
        // where it runs past the panel
        let head = (lh / 3).max(3);
        // each point an open circle
        let r = (lh as f32 / 4.0).max(2.5);
        let point = |frame: &mut Raster, x: f64, (y, lo, hi): (f64, f64, f64), ink: Lin| {
            if !(y.is_finite() && lo.is_finite() && hi.is_finite()) {
                return;
            }
            let cx = px(x) as i32;
            whisker(
                frame,
                cx,
                (py(hi) as i32, py(lo) as i32),
                (sy(hi) > y_hi, sy(lo) < y_lo),
                ink,
                head,
            );
            open_circle(frame, (cx as f32 + 0.5, py(y)), r, ink);
        };
        if plot.show.bins {
            for b in &d.bins {
                point(frame, b.x, (b.y, b.y - b.se, b.y + b.se), text_ink);
            }
        }
        if plot.show.zero {
            point(frame, 0.0, d.zero, zero_ink);
        }
    }
    let xt = plot.scale.label();
    let tw = font.width(xt) as i32;
    text::draw(
        frame,
        font,
        xt,
        (w - tw) / 2,
        h - bottom + 2 * lh,
        text_ink,
        bg,
    );
    text::draw_vertical(
        frame,
        font,
        plot.show.y_scale.label(),
        (lh / 4, h / 2 + 2 * lh),
        text_ink,
        bg,
    );
    let mut key = String::from(if plot.show.zero {
        "solid: doubly robust, 95% band; gray circle at 0 and dashed across: no dose"
    } else {
        "solid: doubly robust, 95% band; gray dashed: no dose"
    });
    if plot.show.bins {
        key.push_str("; circles: dose-bin means, +/- 1 SE");
    }
    if plot.show.unadjusted {
        key.push_str("; dashed: unadjusted");
    }
    if plot.show.marginal_density {
        key.push_str("; ticks: marginal dose density");
    }
    if font.width(&key) as i32 <= w - lh {
        text::draw(frame, font, &key, lh / 2, h - lh - lh / 4, hint, bg);
    }
}

/// Width of a still at export scale 1.
pub const STILL_WIDTH: usize = 1600;

/// A still's height `w` wide, for `panels` panels.
pub fn still_height(w: usize, panels: usize) -> usize {
    let rows = panels.max(1).div_ceil(COLUMNS);
    (w * (3 + 7 * rows) / 40).max(1)
}

/// The plot as a still image `w × h`.
pub fn still(plot: &DosePlot, (w, h): (usize, usize), theme: Theme) -> Frame {
    let (w, h) = (w.max(1), h.max(1));
    let rows = plot.panels.len().max(1).div_ceil(COLUMNS);
    let cell = (h as f32 / (12. + 14. * rows as f32)).clamp(10., 48.);
    render(plot, (w, h), theme, cell)
}

/// The plot as pixels, `w × h`, its text drawn for lines `cell_px` tall.
pub fn render(plot: &DosePlot, (w, h): (usize, usize), theme: Theme, cell_px: f32) -> Frame {
    let bg = theme.background();
    let mut frame = Raster::blank_exact(w.max(1), h.max(1), bg);
    let (font, bold) = legume_tui::export::fonts(cell_px.max(6.));
    draw(&mut frame, plot, theme, font, bold);
    Frame::from_raster(&frame, bg)
}

/// The plot as a PDF page, its text kept as text.
pub fn page(plot: &DosePlot, theme: Theme) -> Result<Page, &'static str> {
    let rows = plot.panels.len().max(1).div_ceil(COLUMNS);
    let (w, h) = CHART_PAGE.px((3 + 7 * rows) as f32 / 40.);
    chart_fits(w, h)?;
    let (font, bold) = CHART_PAGE.fonts();
    let (page, ()) = chart_page((w, h), theme, |frame| draw(frame, plot, theme, font, bold));
    Ok(page)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lr_activity::ligand_effect::dose_response::DoseBin;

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
        // the mean stays, drawn as the dashed line
        assert!(lowest(false) > 0.25 && lowest(false) <= 0.29);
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
        // above the band, well inside the panel
        if let Ok(d) = &mut p.panels[0].curve {
            d.zero = (0.45, 0.44, 0.46);
        }
        let (w, h) = (800, 600);
        for theme in [Theme::Light, Theme::Dark] {
            let bg = theme.background().map(i32::from);
            let f = still(&p, (w, h), theme);
            // the most dashes of gray along any row inside the panel, right
            // of the response axis's labels
            let dashes = (h / 4..3 * h / 4)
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
                &px,
                &py,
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

    #[test]
    fn it_draws_as_pixels_and_a_page_and_a_table() {
        let p = plot();
        for theme in [Theme::Light, Theme::Dark] {
            let size = (STILL_WIDTH, still_height(STILL_WIDTH, p.panels.len()));
            let f = still(&p, size, theme);
            assert_eq!((f.w, f.h), size);
            assert!(page(&p, theme).is_ok());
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
