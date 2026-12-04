//! A pair's doubly robust response by dose
//! ([`crate::lr_activity::ligand_effect::dose_response`]), one panel per
//! scope: the whole tissue, or one link community. Each panel draws the
//! curve with its 95% band, the dose bins' means with their standard errors, the mean with
//! no dose as its own point at dose 0, and, when asked, the unadjusted
//! curve dashed and the marginal dose density, ticks at a sample of the
//! dosed receivers' doses (both unless told not to). The panels share the dose axis and
//! each has its own response axis. Read on demand for one pair, never
//! stored with the run.

use super::color::{to_linear, Theme};
use super::curve::{shade, ticks};
use super::pdf::{chart_fits, chart_page, CHART_PAGE};
use super::propensity_plot::line;
use super::render::Frame;
use crate::lr_activity::ligand_effect::dose_response::{DoseResponse, DoseScale};
use legume_tui::export::Page;
use legume_tui::map::colour::Lin;
use legume_tui::map::raster::Frame as Raster;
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
}

impl Default for DoseShow {
    fn default() -> Self {
        Self {
            bins: true,
            unadjusted: true,
            marginal_density: true,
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

/// The response values a panel draws, for its axis.
fn panel_values(d: &DoseResponse, show: DoseShow) -> Vec<f64> {
    let mut v: Vec<f64> = d.fit.iter().chain(&d.lo).chain(&d.hi).copied().collect();
    v.extend([d.zero.0, d.zero.1, d.zero.2]);
    if show.unadjusted {
        v.extend(&d.unadjusted);
    }
    if show.bins {
        v.extend(d.bins.iter().flat_map(|b| [b.y - b.se, b.y + b.se]));
    }
    v.retain(|x| x.is_finite());
    v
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
        Theme::Light => (to_linear([205, 40, 40]), to_linear([40, 100, 190])),
        Theme::Dark => (to_linear([255, 110, 90]), to_linear([110, 170, 255])),
    };
    let (w, h) = (frame.w as i32, frame.h as i32);
    let lh = font.line_height() as i32;
    text::draw(frame, bold, &plot.title, lh / 2, lh / 4, text_ink, bg);

    // the dose axis, shared: from no dose to the furthest curve
    let x_hi = plot
        .panels
        .iter()
        .filter_map(|p| p.curve.as_ref().ok())
        .flat_map(|d| d.x.last().copied())
        .fold(f64::NEG_INFINITY, f64::max);
    let n = plot.panels.len().max(1);
    let cols = n.min(COLUMNS) as i32;
    let rows = n.div_ceil(COLUMNS) as i32;
    // below the last row: its tick labels, the axis's title, the key
    let (top, bottom, left_pad, gap_x, gap_y) = (lh * 2, lh * 5, lh * 5, lh * 2, lh * 4);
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
        let ys = panel_values(d, plot.show);
        let (y_lo, y_hi) = ys
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        if !(y_lo.is_finite() && y_hi > y_lo && x_hi > 0.0) {
            continue;
        }
        let pad = (y_hi - y_lo) * 0.06;
        let (y_lo, y_hi) = (y_lo - pad, y_hi + pad);
        let px = |v: f64| {
            x0 as f32 + ((v / x_hi).clamp(0., 1.) as f32) * (x1 - x0 - lh) as f32 + lh as f32 / 2.
        };
        let py = |v: f64| {
            let t = ((v - y_lo) / (y_hi - y_lo)).clamp(0., 1.) as f32;
            y1 as f32 - t * (y1 - y0) as f32
        };
        for yv in ticks(y_lo, y_hi) {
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
            let s = format!("{yv:.2}");
            let tw = font.width(&s) as i32;
            text::draw(frame, font, &s, x0 - lh / 2 - tw, at - lh / 2, text_ink, bg);
        }
        if r == rows - 1 || j + COLUMNS >= n {
            for xv in ticks(0.0, x_hi) {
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
                let s = format!("{xv:.1}");
                let tw = font.width(&s) as i32;
                text::draw(frame, font, &s, at - tw / 2, y1 + lh / 2, text_ink, bg);
            }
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
        shade(frame, &band, curve_ink, 0.18);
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
        // a point with its interval as a short vertical bar
        let point = |frame: &mut Raster, x: f64, (y, lo, hi): (f64, f64, f64), ink: Lin, r: i32| {
            if !(y.is_finite() && lo.is_finite() && hi.is_finite()) {
                return;
            }
            let (cx, cy) = (px(x) as i32, py(y) as i32);
            frame.fill(
                [
                    cx as usize,
                    py(hi) as usize,
                    cx as usize + 1,
                    py(lo) as usize + 1,
                ],
                ink,
            );
            frame.fill(
                [
                    (cx - r) as usize,
                    (cy - r) as usize,
                    (cx + r + 1) as usize,
                    (cy + r + 1) as usize,
                ],
                ink,
            );
        };
        if plot.show.bins {
            for b in &d.bins {
                point(
                    frame,
                    b.x,
                    (b.y, b.y - b.se, b.y + b.se),
                    text_ink,
                    (lh / 8).max(1),
                );
            }
        }
        point(frame, 0.0, d.zero, zero_ink, (lh / 5).max(2));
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
        "response",
        (lh / 4, h / 2 + 2 * lh),
        text_ink,
        bg,
    );
    let mut key = String::from("solid: doubly robust, 95% band; dot at 0: no dose");
    if plot.show.bins {
        key.push_str("; points: dose-bin means, +/- 1 SE");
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

    #[test]
    fn a_plot_shows_the_bins_the_unadjusted_curve_and_the_marginal_dose_density_unless_told_not_to()
    {
        let show = DoseShow::default();
        assert!(show.bins && show.unadjusted && show.marginal_density);
        let settings = crate::view::pair_plot::DoseSettings::default();
        assert!(settings.unadjusted && settings.density);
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
