//! A pair's response by dose group against the receivers' propensity of
//! exposure, one panel per exposure threshold: each group's curve
//! ([`crate::lr_activity::ligand_effect::propensity_curves`]) with its pointwise
//! 95% band, the outcome model's own curves dashed, and a rug of the
//! receivers' propensities. Read on demand for one pair, never stored with
//! the run.
//!
//! Drawn into legume-tui's raster frame as the threshold-response curve
//! is: on screen and in a PNG as pixels, in a PDF with its text kept as
//! text.

use super::color::{to_linear, Rgb, Theme};
use super::curve::{shade, ticks};
use super::lra::chart_fits::{type_code, UnknownReceiverType};
use super::pdf::{chart_fits, chart_page, CHART_PAGE};
use super::render::Frame;
use crate::lr_activity::ligand_effect::potential_outcomes::{DoseGroupOutcomes, ReceiverOutcomes};
use crate::lr_activity::ligand_effect::propensity_curves::{
    propensity_curves, PropensityCurve, PropensityCurveInputs, PropensityCurveMode,
    PropensityCurveOpts,
};
use legume_tui::export::Page;
use legume_tui::map::colour::Lin;
use legume_tui::map::raster::{self, Frame as Raster};
use legume_tui::map::text::{self, Font};
use std::io::Write as _;

/// Most rug ticks drawn per panel.
const RUG: usize = 250;

/// One panel's curves: two groups about one threshold, or more about
/// several cutoffs.
pub struct PropensityPanel {
    /// The cutoffs between the groups, and each one's share of the
    /// positive doses at or below it.
    pub cutoffs: Vec<f64>,
    pub quantiles: Vec<f64>,
    /// Whether the cutoffs were searched for on the data drawn.
    pub searched: bool,
    pub curves: Vec<PropensityCurve>,
    /// The outcome model's own curves, dashed.
    pub model: Vec<PropensityCurve>,
    pub bandwidth: f64,
    /// The receivers' propensities, for the rug.
    pub rug: Vec<f64>,
    /// Why there are no curves, when there are none.
    pub error: Option<String>,
}

/// What the plot shows.
pub struct PropensityPlot {
    pub title: String,
    pub mode: PropensityCurveMode,
    pub panels: Vec<PropensityPanel>,
}

/// Which receivers are drawn: those competent and fitted, of `cell_type`
/// when one is named (by its name among the run's cell types).
fn scope(r: &ReceiverOutcomes, cell_type: Option<&str>) -> anyhow::Result<Vec<usize>> {
    let fitted: Vec<bool> = (0..r.cell.len())
        .map(|i| r.competent[i] && r.propensity[i].is_finite() && r.m0[i].is_finite())
        .collect();
    rows_of(
        &fitted,
        r.cell_type.as_deref(),
        &r.cell_type_names,
        cell_type,
    )
}

/// The rows `fitted` keeps, of `cell_type` when one is named among `names`
/// (each row's code in `codes`).
fn rows_of(
    fitted: &[bool],
    codes: Option<&[u32]>,
    names: &[Box<str>],
    cell_type: Option<&str>,
) -> anyhow::Result<Vec<usize>> {
    let code = match cell_type {
        None => None,
        Some(name) => {
            let codes = codes.ok_or_else(|| UnknownReceiverType {
                name: name.to_string(),
                known: Vec::new(),
            })?;
            Some((codes, type_code(names, name)? as u32))
        }
    };
    Ok((0..fitted.len())
        .filter(|&i| fitted[i])
        .filter(|&i| code.is_none_or(|(codes, k)| codes[i] == k))
        .collect())
}

/// One threshold's panel from its potential outcomes.
pub fn panel(
    r: &ReceiverOutcomes,
    cell_type: Option<&str>,
    mode: PropensityCurveMode,
    opts: &PropensityCurveOpts,
) -> anyhow::Result<PropensityPanel> {
    let rows = scope(r, cell_type)?;
    let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let x = pick(&r.propensity);
    let group: Vec<u8> = rows.iter().map(|&i| u8::from(r.exposed[i])).collect();
    let y = pick(&r.observed);
    let cluster: Vec<u32> = rows.iter().map(|&i| r.cluster[i]).collect();
    let (m0, m1) = (pick(&r.m0), pick(&r.m1));
    let (pm0, pm1) = (pick(&r.pooled_m0), pick(&r.pooled_m1));
    let held_out = [m0.as_slice(), m1.as_slice()];
    let pooled = [pm0.as_slice(), pm1.as_slice()];
    let inputs = |m| PropensityCurveInputs {
        x: &x,
        group: &group,
        y: &y,
        m,
        cluster: &cluster,
    };
    let drawn = propensity_curves(&inputs(&held_out), mode, opts)?;
    // the outcome model as drawn elsewhere: pooled over its folds, at the
    // drawn curves' bandwidth
    let model_opts = PropensityCurveOpts {
        bandwidth: Some(drawn.bandwidth),
        draws: 0,
        ..opts.clone()
    };
    let model = propensity_curves(&inputs(&pooled), PropensityCurveMode::Model, &model_opts)?;
    let step = x.len().div_ceil(RUG).max(1);
    Ok(PropensityPanel {
        cutoffs: vec![r.threshold],
        quantiles: vec![r.quantile],
        searched: false,
        curves: drawn.curves,
        model: model.curves,
        bandwidth: drawn.bandwidth,
        rug: x.iter().step_by(step).copied().collect(),
        error: None,
    })
}

/// The panel of a pair's receivers in dose groups: one curve per group
/// against their score ([`DoseGroupOutcomes`]).
pub fn group_panel(
    d: &DoseGroupOutcomes,
    cell_type: Option<&str>,
    mode: PropensityCurveMode,
    opts: &PropensityCurveOpts,
) -> anyhow::Result<PropensityPanel> {
    let rows = rows_of(
        &d.fitted,
        d.cell_type.as_deref(),
        &d.cell_type_names,
        cell_type,
    )?;
    let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let x = pick(&d.score);
    let group: Vec<u8> = rows.iter().map(|&i| d.group[i]).collect();
    let y = pick(&d.observed);
    let cluster: Vec<u32> = rows.iter().map(|&i| d.cluster[i]).collect();
    let m: Vec<Vec<f64>> = d.m.iter().map(|v| pick(v)).collect();
    let pooled: Vec<Vec<f64>> = d.pooled_m.iter().map(|v| pick(v)).collect();
    let m_s: Vec<&[f64]> = m.iter().map(Vec::as_slice).collect();
    let pooled_s: Vec<&[f64]> = pooled.iter().map(Vec::as_slice).collect();
    let inputs = |m| PropensityCurveInputs {
        x: &x,
        group: &group,
        y: &y,
        m,
        cluster: &cluster,
    };
    let drawn = propensity_curves(&inputs(&m_s), mode, opts)?;
    let model_opts = PropensityCurveOpts {
        bandwidth: Some(drawn.bandwidth),
        draws: 0,
        ..opts.clone()
    };
    let model = propensity_curves(&inputs(&pooled_s), PropensityCurveMode::Model, &model_opts)?;
    let step = x.len().div_ceil(RUG).max(1);
    Ok(PropensityPanel {
        cutoffs: d.cutoffs.clone(),
        quantiles: d.quantiles.clone(),
        searched: d.searched,
        curves: drawn.curves,
        model: model.curves,
        bandwidth: drawn.bandwidth,
        rug: x.iter().step_by(step).copied().collect(),
        error: None,
    })
}

/// A panel for a threshold with no curves, saying why.
pub fn empty_panel(why: String) -> PropensityPanel {
    PropensityPanel {
        cutoffs: Vec::new(),
        quantiles: Vec::new(),
        searched: false,
        curves: Vec::new(),
        model: Vec::new(),
        bandwidth: f64::NAN,
        rug: Vec::new(),
        error: Some(why),
    }
}

/// The plot's curves as a table: one row per panel, group and point.
pub fn write_tsv(plot: &PropensityPlot, path: &std::path::Path) -> anyhow::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "cutoffs\tquantiles\tsearched\tgroup\tcurve\tscore\tvalue\tlo\thi\tn\tbandwidth"
    )?;
    let joined = |v: &[f64]| v.iter().map(f64::to_string).collect::<Vec<_>>().join(";");
    for p in &plot.panels {
        let (cutoffs, quantiles) = (joined(&p.cutoffs), joined(&p.quantiles));
        for (curve, set) in [(mode_name(plot.mode), &p.curves), ("model", &p.model)] {
            for c in set {
                for k in 0..c.x.len() {
                    writeln!(
                        f,
                        "{cutoffs}\t{quantiles}\t{}\t{}\t{curve}\t{}\t{}\t{}\t{}\t{}\t{}",
                        p.searched, c.group, c.x[k], c.fit[k], c.lo[k], c.hi[k], c.n, p.bandwidth
                    )?;
                }
            }
        }
    }
    Ok(())
}

pub fn mode_name(mode: PropensityCurveMode) -> &'static str {
    match mode {
        PropensityCurveMode::Aipw => "aipw",
        PropensityCurveMode::Observed => "observed",
        PropensityCurveMode::Model => "model",
    }
}

/// The groups' colours: the lower dose cool, the higher warm.
fn group_ink(theme: Theme, g: usize) -> Rgb {
    let light = [
        [40, 100, 190],
        [205, 60, 40],
        [40, 150, 80],
        [140, 70, 170],
        [150, 100, 40],
        [20, 140, 150],
    ];
    let dark = [
        [110, 170, 255],
        [255, 120, 90],
        [110, 210, 140],
        [200, 150, 255],
        [220, 170, 100],
        [90, 210, 220],
    ];
    match theme {
        Theme::Light => light[g % light.len()],
        Theme::Dark => dark[g % dark.len()],
    }
}

/// Draw `plot` over the whole of `frame` in `font` (titles in `bold`).
pub fn draw(frame: &mut Raster, plot: &PropensityPlot, theme: Theme, font: Font, bold: Font) {
    let page = theme.page();
    let bg = frame.background();
    let (text_ink, dim, hint) = (
        to_linear(page.text),
        to_linear(page.muted),
        to_linear(page.hint),
    );
    let (w, h) = (frame.w as i32, frame.h as i32);
    let lh = font.line_height() as i32;
    text::draw(frame, bold, &plot.title, lh / 2, lh / 4, text_ink, bg);
    let n = plot.panels.len().max(1) as i32;
    // the y range over every panel's curves and bands
    let ys = plot
        .panels
        .iter()
        .flat_map(|p| p.curves.iter().chain(&p.model))
        .flat_map(|c| c.fit.iter().chain(&c.lo).chain(&c.hi))
        .copied()
        .filter(|v| v.is_finite());
    let (y_lo, y_hi) = ys.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
        (a.min(v), b.max(v))
    });
    if !(y_lo.is_finite() && y_hi > y_lo) {
        let why = plot
            .panels
            .iter()
            .find_map(|p| p.error.as_deref())
            .unwrap_or("no curves: too few receivers at every threshold");
        text::draw(frame, font, why, lh / 2, 2 * lh, text_ink, bg);
        return;
    }
    let pad = (y_hi - y_lo) * 0.06;
    let (y_lo, y_hi) = (y_lo - pad, y_hi + pad);
    let yt = ticks(y_lo, y_hi);
    let y_labels: Vec<String> = yt.iter().map(|y| format!("{y:.2}")).collect();
    let left = y_labels
        .iter()
        .map(|s| font.width(s) as i32)
        .max()
        .unwrap_or(0)
        + lh * 2;
    let (top, bottom, right, gap) = (lh * 3, lh * 5, lh, lh * 2);
    let pw = ((w - left - right - gap * (n - 1)) / n).max(4);
    let (y0, y1) = (top, (h - bottom).max(top + 2));
    let py = |v: f64| {
        let t = ((v - y_lo) / (y_hi - y_lo)).clamp(0., 1.) as f32;
        y1 as f32 - t * (y1 - y0) as f32
    };
    text::draw_vertical(
        frame,
        font,
        "response",
        (lh / 4, (y0 + y1) / 2 + 2 * lh),
        text_ink,
        bg,
    );
    for (j, p) in plot.panels.iter().enumerate() {
        let x0 = left + j as i32 * (pw + gap);
        let x1 = x0 + pw;
        let head = match (&p.error, p.cutoffs.as_slice()) {
            (Some(_), _) => "no estimate".to_string(),
            (None, [t]) => format!("threshold {t:.3}  (q{:.0})", 100. * p.quantiles[0]),
            (None, cuts) => {
                let at: Vec<String> = cuts
                    .iter()
                    .zip(&p.quantiles)
                    .map(|(t, q)| format!("{t:.3} (q{:.0})", 100. * q))
                    .collect();
                let how = if p.searched { ", searched" } else { "" };
                format!("cutoffs {}{how}", at.join(", "))
            }
        };
        text::draw(frame, font, &head, x0, top - lh * 3 / 2, text_ink, bg);
        frame.fill(
            [x0 as usize, y1 as usize, x1 as usize, y1 as usize + 1],
            dim,
        );
        frame.fill(
            [x0 as usize, y0 as usize, x0 as usize + 1, y1 as usize + 1],
            dim,
        );
        if j == 0 {
            for (&y, s) in yt.iter().zip(&y_labels) {
                let at = py(y) as i32;
                frame.fill(
                    [
                        (x0 - lh / 3) as usize,
                        at as usize,
                        x0 as usize,
                        at as usize + 1,
                    ],
                    dim,
                );
                let tw = font.width(s) as i32;
                text::draw(frame, font, s, x0 - lh / 2 - tw, at - lh / 2, text_ink, bg);
            }
        }
        if let Some(why) = &p.error {
            let short: String = why
                .chars()
                .take(((pw / lh.max(1)) * 2).max(8) as usize)
                .collect();
            text::draw(frame, font, &short, x0 + lh / 2, y0 + lh, hint, bg);
            continue;
        }
        let xs = p.curves.iter().flat_map(|c| c.x.iter()).copied();
        let (x_lo, x_hi) = xs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        });
        if x_hi.partial_cmp(&x_lo) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        let px = |v: f64| {
            x0 as f32 + (((v - x_lo) / (x_hi - x_lo)).clamp(0., 1.) as f32) * (x1 - x0) as f32
        };
        for xv in ticks(x_lo, x_hi) {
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
            let s = format!("{xv:.2}");
            let tw = font.width(&s) as i32;
            text::draw(frame, font, &s, at - tw / 2, y1 + lh / 2, text_ink, bg);
        }
        // rug under the axis
        for &v in &p.rug {
            if (x_lo..=x_hi).contains(&v) {
                let at = px(v) as usize;
                frame.fill([at, (y1 - lh / 4) as usize, at + 1, y1 as usize], dim);
            }
        }
        for c in &p.curves {
            let ink = to_linear(group_ink(theme, c.group));
            let band: Vec<(f32, f32, f32)> = (0..c.x.len())
                .filter(|&k| c.lo[k].is_finite() && c.hi[k].is_finite())
                .map(|k| (px(c.x[k]), py(c.hi[k]), py(c.lo[k])))
                .collect();
            shade(frame, &band, ink, 0.16);
            line(frame, (&c.x, &c.fit), &px, &py, ink, false, 1.0);
        }
        for c in &p.model {
            line(
                frame,
                (&c.x, &c.fit),
                &px,
                &py,
                to_linear(group_ink(theme, c.group)),
                true,
                1.0,
            );
        }
    }
    let groups = plot
        .panels
        .iter()
        .map(|p| p.curves.len())
        .max()
        .unwrap_or(2);
    let xt = if groups > 2 {
        "score: mean propensity of a dose above each cutoff"
    } else {
        "propensity of exposure"
    };
    let tw = font.width(xt) as i32;
    text::draw(
        frame,
        font,
        xt,
        (left + w - right - tw) / 2,
        y1 + lh * 3 / 2,
        text_ink,
        bg,
    );
    let groups_key = if groups > 2 {
        "groups by dose, lowest first: blue, red, green, purple, brown, teal"
    } else {
        "blue: at or below the threshold, red: above"
    };
    let key = format!(
        "{groups_key}; solid: {}, 95% band; dashed: outcome model",
        match plot.mode {
            PropensityCurveMode::Aipw => "doubly robust",
            PropensityCurveMode::Observed => "observed",
            PropensityCurveMode::Model => "outcome model",
        }
    );
    if font.width(&key) as i32 <= w - lh {
        text::draw(frame, font, &key, lh / 2, h - lh - lh / 4, hint, bg);
    }
}

/// `y` against `x` as a line through its finite points; dashed every
/// other segment; `width` pixels wide.
pub(super) fn line(
    frame: &mut Raster,
    (x, y): (&[f64], &[f64]),
    px: &dyn Fn(f64) -> f32,
    py: &dyn Fn(f64) -> f32,
    ink: Lin,
    dashed: bool,
    width: f32,
) {
    // a wider line is hairlines side by side, a pixel apart
    let strands = width.round().max(1.0) as i32;
    for k in 1..x.len() {
        if dashed && k % 2 == 0 {
            continue;
        }
        let (a, b) = (y[k - 1], y[k]);
        if !(a.is_finite() && b.is_finite()) {
            continue;
        }
        let (p, q) = ((px(x[k - 1]), py(a)), (px(x[k]), py(b)));
        let len = (q.0 - p.0).hypot(q.1 - p.1).max(f32::EPSILON);
        let normal = ((p.1 - q.1) / len, (q.0 - p.0) / len);
        for s in 0..strands {
            let o = s as f32 - (strands - 1) as f32 / 2.0;
            let shift = |(u, v): (f32, f32)| (u + o * normal.0, v + o * normal.1);
            raster::edge(
                frame,
                shift(p),
                shift(q),
                (0., 0.),
                ink,
                if dashed { 0.7 } else { 1.0 },
            );
        }
    }
}

/// Width of a still at export scale 1.
pub const STILL_WIDTH: usize = 1600;

/// A still's height `w` wide.
pub fn still_height(w: usize) -> usize {
    (w * 9 / 20).max(1)
}

/// The plot as a still image `w × h`.
pub fn still(plot: &PropensityPlot, (w, h): (usize, usize), theme: Theme) -> Frame {
    let (w, h) = (w.max(1), h.max(1));
    let cell = (h as f32 / 28.).clamp(10., 64.);
    render(plot, (w, h), theme, cell)
}

/// The plot as pixels, `w × h`, its text drawn for lines `cell_px` tall.
pub fn render(plot: &PropensityPlot, (w, h): (usize, usize), theme: Theme, cell_px: f32) -> Frame {
    let bg = theme.background();
    let mut frame = Raster::blank_exact(w.max(1), h.max(1), bg);
    let (font, bold) = legume_tui::export::fonts(cell_px.max(6.));
    draw(&mut frame, plot, theme, font, bold);
    Frame::from_raster(&frame, bg)
}

/// The plot as a PDF page, its text kept as text.
pub fn page(plot: &PropensityPlot, theme: Theme) -> Result<Page, &'static str> {
    let (w, h) = CHART_PAGE.px(0.45);
    chart_fits(w, h)?;
    let (font, bold) = CHART_PAGE.fonts();
    let (page, ()) = chart_page((w, h), theme, |frame| draw(frame, plot, theme, font, bold));
    Ok(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(group: usize, shift: f64) -> PropensityCurve {
        let x: Vec<f64> = (0..50).map(|k| 0.1 + 0.8 * k as f64 / 49.).collect();
        let fit: Vec<f64> = x.iter().map(|v| shift + v).collect();
        PropensityCurve {
            group,
            lo: fit.iter().map(|v| v - 0.1).collect(),
            hi: fit.iter().map(|v| v + 0.1).collect(),
            x,
            fit,
            n: 100,
        }
    }

    fn plot() -> PropensityPlot {
        let good = PropensityPanel {
            cutoffs: vec![1.5],
            quantiles: vec![0.5],
            searched: false,
            curves: vec![curve(0, 0.0), curve(1, 0.5)],
            model: vec![curve(0, 0.1), curve(1, 0.4)],
            bandwidth: 0.05,
            rug: vec![0.2, 0.5, 0.8],
            error: None,
        };
        PropensityPlot {
            title: "L1:R1  response by propensity, aipw  (all receivers)".into(),
            mode: PropensityCurveMode::Aipw,
            panels: vec![good, empty_panel("too few receivers".into())],
        }
    }

    #[test]
    fn it_draws_as_pixels_and_a_page_and_a_table() {
        let p = plot();
        for theme in [Theme::Dark, Theme::Light] {
            let f = still(&p, (1200, still_height(1200)), theme);
            assert_eq!((f.w, f.h), (1200, still_height(1200)));
            assert!(page(&p, theme).is_ok());
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.tsv");
        write_tsv(&p, &path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        // header, then 2 curves and 2 model curves of 50 points
        assert_eq!(text.lines().count(), 1 + 4 * 50);
        assert!(text.lines().nth(1).unwrap().contains("\taipw\t"));
    }

    #[test]
    fn a_plot_with_no_curves_says_why() {
        let p = PropensityPlot {
            title: "t".into(),
            mode: PropensityCurveMode::Observed,
            panels: vec![empty_panel("no estimate there".into())],
        };
        let f = still(&p, (600, 300), Theme::Light);
        assert_eq!((f.w, f.h), (600, 300));
    }
}
