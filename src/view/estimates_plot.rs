//! `--plot estimates` drawn: a panel per table, each pair a point at its
//! two estimates, coloured by its Holm class (`neither` small and light,
//! underneath), zero lines on both axes, the y = x diagonal when asked,
//! and the chosen pairs labelled where their labels touch no other label,
//! no coloured point and no zero line, when any such place is near.

use super::color::{to_linear, Theme};
use super::curve::{dashed_line, tick_labels, ticks};
use super::estimates::{Class, EstimateColumn, EstimatesPlot, Panel, Point};
use super::render::Frame;
use super::sheet::{cut, fitting, x_labels, Anchor, Figure, Ground, Sheet, Vector};
use legume_tui::map::colour::Lin;
use legume_tui::map::text::Font;

/// A rectangle `[x0, y0, x1, y1]` in a sheet's units.
pub type Rect = [f32; 4];

fn overlaps(a: Rect, b: Rect) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// `r` grown by `pad` on every side.
fn grow(r: Rect, pad: f32) -> Rect {
    [r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad]
}

/// A point drawn on a panel, where its label must not go.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub at: (f32, f32),
    pub r: f32,
    pub class: Class,
}

impl Mark {
    /// The square the point's disc fills.
    fn disc(&self) -> Rect {
        grow([self.at.0, self.at.1, self.at.0, self.at.1], self.r)
    }

    /// A `neither` point: a label may cover it, at a small cost.
    fn faint(&self) -> bool {
        self.class == Class::Neither
    }
}

/// A label to place: its point's mark, and its box's size.
#[derive(Clone, Copy, Debug)]
pub struct Wanted {
    pub mark: usize,
    pub size: (f32, f32),
}

/// Where each of `wanted` is put in `panel`: a box toward one of 16
/// directions from its point, on rings farther and farther out, slid into
/// the panel where it runs past an edge; of those, the one that costs
/// least: over another label most of all, over a coloured mark a lot,
/// across a zero line (`zero`, its column and row when on the panel)
/// less, over a faint mark a little, and its distance from its point.
/// Placed in order, then each placed again among all the others while
/// that costs less. A label wider or taller than the panel is put at its
/// top left.
pub fn place_labels(
    panel: Rect,
    marks: &[Mark],
    wanted: &[Wanted],
    zero: (Option<f32>, Option<f32>),
    line: f32,
) -> Vec<Rect> {
    const RINGS: [f32; 10] = [0.3, 0.7, 1.2, 1.8, 2.6, 3.6, 4.8, 6.4, 8.5, 11.];
    const TURNS: usize = 16;
    const PASSES: usize = 4;
    const CROWDED: f32 = 1e7;
    let pad = line / 8.;
    // what a box costs its label but for other labels: the marks it
    // covers, a zero line it crosses, its distance from its point
    let own_cost = |at: (f32, f32), b: Rect| {
        let grown = grow(b, pad);
        let (mut covered, mut faint) = (0usize, 0usize);
        for m in marks {
            if m.faint() {
                faint += usize::from(overlaps(b, m.disc()));
            } else {
                covered += usize::from(overlaps(grown, m.disc()));
            }
        }
        let across = zero.0.is_some_and(|x| b[0] < x && x < b[2])
            || zero.1.is_some_and(|y| b[1] < y && y < b[3]);
        let near = (at.0.clamp(b[0], b[2]), at.1.clamp(b[1], b[3]));
        1e5 * covered as f32
            + if across { 30. * line } else { 0. }
            + (faint as f32).min(60.) * line / 6.
            + (near.0 - at.0).hypot(near.1 - at.1)
    };
    // each label's places, each with its own cost
    let options: Vec<Vec<(Rect, f32)>> = wanted
        .iter()
        .map(|w| {
            let m = marks[w.mark];
            let (bw, bh) = w.size;
            let boxes: Vec<Rect> = if bw > panel[2] - panel[0] || bh > panel[3] - panel[1] {
                vec![[panel[0], panel[1], panel[0] + bw, panel[1] + bh]]
            } else {
                let turns = (0..TURNS).map(|t| {
                    let a = t as f32 * std::f32::consts::TAU / TURNS as f32;
                    (a.cos(), a.sin())
                });
                let turns: Vec<(f32, f32)> = turns.collect();
                RINGS
                    .iter()
                    .flat_map(|k| turns.iter().map(move |t| (k * line + m.r, *t)))
                    .map(|(rad, (cos, sin))| {
                        let cx = (m.at.0 + cos * (rad + bw / 2.))
                            .clamp(panel[0] + bw / 2., panel[2] - bw / 2.);
                        let cy = (m.at.1 - sin * (rad + bh / 2.))
                            .clamp(panel[1] + bh / 2., panel[3] - bh / 2.);
                        [cx - bw / 2., cy - bh / 2., cx + bw / 2., cy + bh / 2.]
                    })
                    .collect()
            };
            boxes.into_iter().map(|b| (b, own_cost(m.at, b))).collect()
        })
        .collect();
    // what option `o` costs label `i` among the labels of `placed` but its own
    let cost = |i: usize, (b, own): (Rect, f32), placed: &[Rect]| {
        let grown = grow(b, pad);
        let crowded = placed
            .iter()
            .enumerate()
            .filter(|&(j, p)| j != i && overlaps(grown, *p))
            .count();
        CROWDED * crowded as f32 + own
    };
    // the cheapest of `i`'s places, the first of equals
    let best = |i: usize, placed: &[Rect]| -> (f32, Rect) {
        options[i]
            .iter()
            .map(|&o| (cost(i, o, placed), o.0))
            .reduce(|a, c| if c.0 < a.0 { c } else { a })
            .expect("a place at least")
    };
    let mut placed: Vec<Rect> = Vec::with_capacity(wanted.len());
    let mut chosen: Vec<f32> = Vec::with_capacity(wanted.len());
    for i in 0..wanted.len() {
        let b = best(i, &placed).1;
        placed.push(b);
        chosen.push(own_cost(marks[wanted[i].mark].at, b));
    }
    for _ in 0..PASSES {
        let mut moved = false;
        for i in 0..wanted.len() {
            let now = cost(i, (placed[i], chosen[i]), &placed);
            let (c, b) = best(i, &placed);
            if c < now {
                placed[i] = b;
                chosen[i] = own_cost(marks[wanted[i].mark].at, b);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    placed
}

/// `(lo, hi)` of `v` with 0, padded by a 20th either way.
fn range(v: impl Iterator<Item = f64>) -> (f64, f64) {
    let (lo, hi) = v
        .filter(|v| v.is_finite())
        .fold((0f64, 0f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let pad = ((hi - lo) / 20.).max(1e-9);
    (lo - pad, hi + pad)
}

/// Each panel's x and y range: its own, or every panel's together.
fn ranges(plot: &EstimatesPlot) -> Vec<((f64, f64), (f64, f64))> {
    let of = |ps: &[&Panel]| {
        let pts = || ps.iter().flat_map(|p| &p.points);
        (range(pts().map(|p| p.x)), range(pts().map(|p| p.y)))
    };
    if plot.shared {
        let all: Vec<&Panel> = plot.panels.iter().collect();
        vec![of(&all); plot.panels.len()]
    } else {
        plot.panels.iter().map(|p| of(&[p])).collect()
    }
}

/// The classes drawn in any panel, in the key's order.
fn shown_classes(plot: &EstimatesPlot) -> Vec<Class> {
    Class::ALL
        .into_iter()
        .rev()
        .filter(|c| {
            plot.panels
                .iter()
                .any(|p| p.points.iter().any(|q| q.class == *c))
        })
        .collect()
}

/// A class as the key names it.
fn class_name(plot: &EstimatesPlot, c: Class) -> String {
    match c {
        Class::YOnly => format!("{} only", plot.y.short()),
        Class::XOnly => format!("{} only", plot.x.short()),
        Class::Both | Class::Neither => c.key().into(),
    }
}

/// `e`'s axis title in `room`: its words, else without their parenthesis,
/// else its short name, else that cut.
fn axis_title<S: Sheet>(s: &S, font: Font, e: EstimateColumn, room: i32) -> String {
    let words = e.words();
    let bare = words.split(" (").next().unwrap_or(words);
    fitting(s, font, room, &[words, bare, e.short()])
        .map_or_else(|| cut(s, font, e.short(), room), str::to_string)
}

/// The label of `pairs`, of one ligand, as lines: `LIGAND→RECEPTOR` for
/// one pair where it is at most `room` wide, else `LIGAND→` over each
/// receptor.
fn label_lines<S: Sheet>(s: &S, font: Font, pairs: &[&Point], room: i32) -> Vec<String> {
    match pairs {
        [p] if s.width(font, &p.label()) <= room => vec![p.label()],
        _ => std::iter::once(format!("{}→", pairs[0].ligand))
            .chain(pairs.iter().map(|p| p.receptor.to_string()))
            .collect(),
    }
}

/// What a panel is drawn with.
struct Pen {
    font: Font,
    lh: i32,
    /// Text, axes and ticks, and the zero lines and diagonal.
    text: Lin,
    dim: Lin,
    hint: Lin,
    /// Thin lines' width.
    thin: i32,
}

/// Draw `plot` over the whole of `s` in `font` (its title in `bold`).
pub fn draw<S: Sheet>(s: &mut S, plot: &EstimatesPlot, theme: Theme, font: Font, bold: Font) {
    let page = theme.page();
    let lh = font.line_height() as i32;
    let pen = Pen {
        font,
        lh,
        text: to_linear(page.text),
        dim: to_linear(page.muted),
        hint: to_linear(page.hint),
        thin: (lh / 16).max(1),
    };
    let (w, h) = s.size();
    let top = if plot.title.is_empty() {
        lh / 4
    } else {
        let title = cut(s, bold, &plot.title, w - lh);
        s.text(bold, &title, (lh / 2, lh / 4), Anchor::Left, pen.text);
        lh * 3 / 2
    };
    let classes = shown_classes(plot);
    let keyed = if classes.is_empty() { 0 } else { lh * 5 / 4 };
    let ranges = ranges(plot);
    let (cols, rows) = plot.grid;
    let (cols, rows) = (cols.max(1) as i32, rows.max(1) as i32);
    // left of each panel its y labels, the widest any panel has; left of
    // the first the axis's title too; above each its title, below its x
    // ticks and labels; under the last row the axis's title and the key
    let label_w = ranges
        .iter()
        .flat_map(|(_, (lo, hi))| tick_labels(&ticks(*lo, *hi)))
        .map(|l| s.width(font, &l))
        .max()
        .unwrap_or(0);
    let labels = label_w + lh / 2;
    let left_pad = lh * 3 / 2 + labels;
    let gap_x = labels + lh / 2;
    let head = lh * 5 / 4;
    let ticked = lh * 3 / 2;
    let bottom = ticked + lh * 5 / 4 + keyed;
    let pw = ((w - left_pad - lh / 2 - gap_x * (cols - 1)) / cols).max(4);
    let ph = ((h - top - bottom - head * rows - ticked * (rows - 1)) / rows).max(4);
    let mut last_y1 = top + head + ph;
    for (j, panel) in plot.panels.iter().enumerate() {
        let (c, r) = ((j as i32) % cols, (j as i32) / cols);
        if r >= rows {
            break;
        }
        let x0 = left_pad + c * (pw + gap_x);
        let y0 = top + head + r * (ph + ticked + head);
        last_y1 = last_y1.max(y0 + ph);
        let room = if c == cols - 1 {
            w - x0 - lh / 4
        } else {
            pw + gap_x - lh / 2
        };
        let title = cut(s, font, &panel.title, room);
        s.text(
            font,
            &title,
            (x0, y0 - head + lh / 8),
            Anchor::Left,
            pen.text,
        );
        draw_panel(s, plot, panel, ranges[j], [x0, y0, x0 + pw, y0 + ph], &pen);
    }
    // the axes' titles, along the panels, and the key of the classes drawn
    let x_title = axis_title(s, font, plot.x, w - lh);
    s.text(
        font,
        &x_title,
        (w / 2, last_y1 + ticked),
        Anchor::Centre,
        pen.text,
    );
    let (first_y0, span) = (top + head, last_y1 - top - head);
    let y_title = axis_title(s, font, plot.y, span);
    let y_at = first_y0 + span / 2 + s.width(font, &y_title) / 2;
    s.text_up(font, &y_title, (lh / 4, y_at), pen.text);
    draw_key(s, plot, &classes, last_y1 + ticked + lh * 5 / 4, &pen);
}

/// One panel in `[x0, y0, x1, y1]`, its ranges `((xl, xh), (yl, yh))`: its
/// axes and ticks, its zero lines broken under its labels, the diagonal
/// when asked, its points, and its labels.
fn draw_panel<S: Sheet>(
    s: &mut S,
    plot: &EstimatesPlot,
    panel: &Panel,
    ((xl, xh), (yl, yh)): ((f64, f64), (f64, f64)),
    [x0, y0, x1, y1]: [i32; 4],
    pen: &Pen,
) {
    let (font, lh, thin) = (pen.font, pen.lh, pen.thin);
    s.fill([x0, y1, x1, y1 + 1], pen.dim);
    s.fill([x0, y0, x0 + 1, y1 + 1], pen.dim);
    let px = |v: f64| x0 as f32 + ((v - xl) / (xh - xl)) as f32 * (x1 - x0) as f32;
    let py = |v: f64| y1 as f32 - ((v - yl) / (yh - yl)) as f32 * (y1 - y0) as f32;
    let yt = ticks(yl, yh);
    for (&v, label) in yt.iter().zip(tick_labels(&yt)) {
        let at = py(v) as i32;
        s.fill([x0 - lh / 4, at, x0, at + 1], pen.dim);
        s.text(
            font,
            &label,
            (x0 - lh / 3, at - lh / 2),
            Anchor::Right,
            pen.text,
        );
    }
    let xt = ticks(xl, xh);
    let placed: Vec<(i32, String)> = xt
        .iter()
        .map(|&v| px(v) as i32)
        .zip(tick_labels(&xt))
        .collect();
    for &(at, _) in &placed {
        s.fill([at, y1, at + 1, y1 + lh / 4], pen.dim);
    }
    x_labels(s, font, placed, y1 + lh / 3, pen.text);
    // where the points fall, `neither` first and small
    let r_big = (lh as f32 / 6.).min((x1 - x0) as f32 / 60.).max(1.5);
    let r_small = (r_big * 0.55).max(1.0);
    let mut marks: Vec<Mark> = Vec::with_capacity(panel.points.len());
    let mut mark_of = vec![usize::MAX; panel.points.len()];
    for class in Class::ALL {
        let r = if class == Class::Neither {
            r_small
        } else {
            r_big
        };
        for (i, p) in panel.points.iter().enumerate() {
            if p.class == class && p.x.is_finite() && p.y.is_finite() {
                mark_of[i] = marks.len();
                marks.push(Mark {
                    at: (px(p.x), py(p.y)),
                    r,
                    class,
                });
            }
        }
    }
    // the labels: the y-only pairs first, then the x-only by x p
    let mut chosen: Vec<usize> = (0..panel.points.len())
        .filter(|&i| panel.points[i].labelled && mark_of[i] != usize::MAX)
        .collect();
    chosen.sort_by(|&a, &b| {
        let (p, q) = (&panel.points[a], &panel.points[b]);
        (q.class == Class::YOnly)
            .cmp(&(p.class == Class::YOnly))
            .then(p.x_p.total_cmp(&q.x_p))
    });
    // pairs of one ligand drawn at one place share a label, in the order
    // of the first of them
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &i in &chosen {
        let (p, m) = (&panel.points[i], marks[mark_of[i]]);
        let with = groups.iter_mut().find(|g| {
            let (q, n) = (&panel.points[g[0]], marks[mark_of[g[0]]]);
            q.ligand == p.ligand && (m.at.0 - n.at.0).hypot(m.at.1 - n.at.1) <= m.r
        });
        match with {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    // a label on one line where it fits in half the panel, else broken
    // after its arrow
    let row = lh as f32 * 0.9;
    let texts: Vec<Vec<String>> = groups
        .iter()
        .map(|g| {
            let pairs: Vec<&Point> = g.iter().map(|&i| &panel.points[i]).collect();
            label_lines(s, font, &pairs, (x1 - x0) / 2)
        })
        .collect();
    let wanted: Vec<Wanted> = groups
        .iter()
        .zip(&texts)
        .map(|(g, lines)| Wanted {
            mark: mark_of[g[0]],
            size: (
                lines.iter().map(|l| s.width(font, l)).max().unwrap_or(0) as f32,
                row * lines.len() as f32,
            ),
        })
        .collect();
    let (zx, zy) = (px(0.0), py(0.0));
    let on = |v: f32, (a, b): (i32, i32)| (v > a as f32 && v < b as f32).then_some(v);
    let zero = (on(zx, (x0, x1)), on(zy, (y0, y1)));
    let area = [x0 as f32 + 1., y0 as f32, x1 as f32, y1 as f32 - 1.];
    let boxes = place_labels(area, &marks, &wanted, zero, lh as f32);
    // the zero lines, broken under the labels, and the diagonal, under
    // the points
    let dash = ((lh / 5).max(2), thin);
    let gaps: Vec<Rect> = boxes.iter().map(|b| grow(*b, lh as f32 / 8.)).collect();
    dashed_line(s, false, zy as i32, (x0, x1), dash, pen.hint, &gaps);
    dashed_line(s, true, zx as i32, (y0, y1), dash, pen.hint, &gaps);
    if plot.diagonal {
        let (lo, hi) = (xl.max(yl), xh.min(yh));
        if lo < hi {
            s.segment(
                (px(lo), py(lo)),
                (px(hi), py(hi)),
                thin as f32,
                pen.hint,
                1.0,
            );
        }
    }
    for m in &marks {
        s.disc(m.at, m.r, to_linear(plot.inks.of(m.class)));
    }
    for ((g, lines), b) in groups.iter().zip(&texts).zip(boxes) {
        let m = marks[mark_of[g[0]]];
        let ink = to_linear(plot.inks.of(m.class));
        // a leader from the point to the box's nearest edge, when apart
        let near = (m.at.0.clamp(b[0], b[2]), m.at.1.clamp(b[1], b[3]));
        if (near.0 - m.at.0).hypot(near.1 - m.at.1) > m.r + lh as f32 / 2. {
            s.segment(m.at, near, thin as f32, ink, 0.8);
        }
        for (k, line) in lines.iter().enumerate() {
            let top_at = (b[1] + k as f32 * row + (row - lh as f32) / 2.) as i32;
            s.text(font, line, (b[0] as i32, top_at), Anchor::Left, ink);
        }
    }
}

/// The key of `classes` along row `at`, and what passing means where it
/// fits; each name cut to its share of the row where they do not all fit.
fn draw_key<S: Sheet>(s: &mut S, plot: &EstimatesPlot, classes: &[Class], at: i32, pen: &Pen) {
    if classes.is_empty() {
        return;
    }
    let (font, lh) = (pen.font, pen.lh);
    let (w, _) = s.size();
    let r = (lh as f32 / 5.).max(1.5);
    let share = (w - lh) / classes.len() as i32 - lh;
    let names: Vec<String> = classes.iter().map(|&c| class_name(plot, c)).collect();
    let fit = names.iter().map(|n| s.width(font, n) + lh).sum::<i32>() <= w - lh;
    let names: Vec<String> = if fit {
        names
    } else {
        names.iter().map(|n| cut(s, font, n, share)).collect()
    };
    let widths: Vec<i32> = names.iter().map(|n| s.width(font, n) + lh).collect();
    let total: i32 = widths.iter().sum::<i32>() + lh;
    let note = "Holm-adjusted p < 0.05 within each table";
    let mut x = lh / 2;
    for ((&c, name), width) in classes.iter().zip(&names).zip(widths) {
        s.disc(
            (x as f32 + r, (at + lh / 2) as f32),
            r,
            to_linear(plot.inks.of(c)),
        );
        s.text(font, name, (x + lh / 2, at), Anchor::Left, pen.text);
        x += width;
    }
    if total + s.width(font, note) <= w - lh {
        s.text(font, note, (x + lh / 2, at), Anchor::Left, pen.hint);
    }
}

/// Height over width for a grid of `(cols, rows)` panels: its rows over
/// its columns, and the room around them.
fn aspect((cols, rows): (usize, usize)) -> f32 {
    rows.max(1) as f32 / cols.max(1) as f32 * 0.85 + 0.12
}

/// A still's height for width `w`, its panels in a grid of `(cols, rows)`.
pub fn still_height(w: usize, grid: (usize, usize)) -> usize {
    ((w as f32 * aspect(grid)) as usize).max(1)
}

/// The plot as a still image `w × h`.
pub fn still(plot: &EstimatesPlot, (w, h): (usize, usize), ground: impl Into<Ground>) -> Frame {
    let (w, h) = (w.max(1), h.max(1));
    let rows = plot.grid.1.max(1) as f32;
    let cell = (h as f32 / (8. + 10. * rows)).clamp(10., 48.);
    render(plot, (w, h), ground, cell)
}

/// The plot as `figure` asks for it in a PNG.
pub fn figure_still(plot: &EstimatesPlot, figure: &Figure, theme: Theme) -> anyhow::Result<Frame> {
    figure.png(aspect(plot.grid), theme, |s, theme, font, bold| {
        draw(s, plot, theme, font, bold)
    })
}

/// The plot as pixels, `w × h`, its text drawn for lines `cell_px` tall.
pub fn render(
    plot: &EstimatesPlot,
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
pub fn page(plot: &EstimatesPlot, figure: &Figure, theme: Theme) -> Vector {
    figure.pdf(aspect(plot.grid), theme, |s, theme, font, bold| {
        draw(s, plot, theme, font, bold)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inside(a: Rect, b: Rect) -> bool {
        a[0] >= b[0] && a[1] >= b[1] && a[2] <= b[2] && a[3] <= b[3]
    }

    /// Crowded scenes, a cluster of coloured points to the right with six
    /// labels on its points, placed with no label over another: the
    /// labels placed first give way to those after where it takes that.
    #[test]
    fn crowded_labels_give_way_to_each_other() {
        let mut seed = 7u64;
        let mut next = |n: f32| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 * n
        };
        let panel = [0., 0., 550., 680.];
        for scene in 0..40 {
            let marks: Vec<Mark> = (0..60)
                .map(|k| Mark {
                    at: (300. + next(240.), 180. + next(220.)),
                    r: 9.,
                    class: if k >= 30 {
                        Class::Neither
                    } else {
                        Class::XOnly
                    },
                })
                .collect();
            let wanted: Vec<Wanted> = (0..6)
                .map(|_| Wanted {
                    mark: next(30.) as usize,
                    size: (150. + next(150.), 115.),
                })
                .collect();
            let boxes = place_labels(panel, &marks, &wanted, (Some(250.), Some(330.)), 64.);
            for (i, a) in boxes.iter().enumerate() {
                for b in &boxes[..i] {
                    assert!(!overlaps(*a, *b), "scene {scene}: {a:?} over {b:?}");
                }
            }
        }
    }

    /// A zero line's dashes stop where a label's box is.
    #[test]
    fn zero_lines_break_under_labels() {
        let ground = Ground::from(Theme::Light);
        let mut r = ground.raster(100, 10);
        let ink = to_linear([0, 0, 0]);
        dashed_line(
            &mut r,
            false,
            4,
            (0, 100),
            (2, 1),
            ink,
            &[[40., 0., 60., 10.]],
        );
        let f = Frame::from_raster(&r, ground.colour);
        let dark = |x: usize| f.rgba[(4 * 100 + x) * 4] < 128;
        assert!((0..40).any(dark), "dashes left of the label");
        assert!((60..100).any(dark), "dashes right of it");
        assert!(!(40..60).any(dark), "none under it");
    }

    /// The key names only the classes some panel draws, in its order.
    #[test]
    fn the_key_leaves_out_a_class_with_no_points() {
        use super::super::estimates::{points, ClassInks, EstimateColumn};
        let row = |l: &str, v: [f64; 4]| (l.into(), "GENE0".into(), v);
        let panel = |rows| Panel {
            title: "t".into(),
            table: "t".into(),
            points: points(rows, 3, (true, true)),
        };
        let mut plot = EstimatesPlot {
            title: String::new(),
            x: EstimateColumn::MarginalCor,
            y: EstimateColumn::EffectOutcome,
            panels: vec![
                panel(vec![row("GENE1", [0.1, 1e-9, 0.0, 0.9])]),
                panel(vec![row("GENE2", [0.0, 0.9, 0.0, 0.9])]),
            ],
            grid: (2, 1),
            shared: false,
            diagonal: false,
            inks: ClassInks::default(),
        };
        assert_eq!(shown_classes(&plot), [Class::XOnly, Class::Neither]);
        plot.panels[1] = panel(vec![row("GENE3", [0.0, 1e-9, 0.1, 1e-9])]);
        assert_eq!(shown_classes(&plot), [Class::Both, Class::XOnly]);
        assert_eq!(class_name(&plot, Class::YOnly), "outcome regression only");
    }

    /// Labels of points at one place (pairs of one ligand, one x) are put
    /// apart: no two overlap, every one inside its panel, none over a
    /// coloured point.
    #[test]
    fn labels_of_points_at_one_place_are_put_apart() {
        let panel = [0., 0., 600., 700.];
        let mut marks: Vec<Mark> = (0..40)
            .map(|k| Mark {
                at: (380. + (k % 8) as f32 * 25., 260. + (k / 8) as f32 * 20.),
                r: 8.,
                class: Class::XOnly,
            })
            .collect();
        for _ in 0..3 {
            marks.push(Mark {
                at: (500., 280.),
                r: 8.,
                class: Class::XOnly,
            });
        }
        let wanted: Vec<Wanted> = (40..43)
            .chain([0, 7])
            .map(|mark| Wanted {
                mark,
                size: (280., 115.),
            })
            .collect();
        let boxes = place_labels(panel, &marks, &wanted, (Some(300.), Some(350.)), 64.);
        for (i, a) in boxes.iter().enumerate() {
            assert!(inside(*a, panel), "{a:?}");
            for b in &boxes[..i] {
                assert!(!overlaps(*a, *b), "{a:?} over {b:?}");
            }
            for m in &marks {
                assert!(!overlaps(*a, m.disc()), "{a:?} over a point at {:?}", m.at);
            }
        }
    }
}
