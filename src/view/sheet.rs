//! What the lra plots (the curve, the response by propensity, the response
//! by dose) are drawn on: a [`Sheet`]. A [`Raster`] sheet is pixels, for
//! the terminal and a PNG, drawn exactly as before; a [`Vector`] sheet is
//! a PDF page whose every mark is a path and every label text, so a figure
//! scales to any size and its parts can be edited.
//!
//! Coordinates are a sheet's own units, y down, as pixels are. A figure's
//! sheet has as many to the point as make its text's line [`LINE_UNITS`]
//! tall, so text of any size is drawn at its size (the raster font's
//! scale is bounded) and the plots' layout, made in whole units, lands
//! within a small part of a line. On a figure every rule and line is at
//! least [`HAIRLINE_PT`] wide ([`Ruled`]).

use legume_tui::export::font::{helvetica_width, win_ansi};
use legume_tui::map::colour::{to_srgb, Lin};
use legume_tui::map::raster::{self, Canvas, Frame as Raster, Shape};
use legume_tui::map::text::{self, Font};
use pdf_writer::types::LineCapStyle;
use pdf_writer::{Content, Finish, Name, Pdf, Rect, Ref, Str};

use super::color::{Rgb, Theme};

/// Where a line of text sits on the x it is drawn at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    Left,
    Centre,
    Right,
}

/// A surface the plots draw on: pixels or a PDF page.
pub trait Sheet {
    /// Width and height, in the sheet's units.
    fn size(&self) -> (i32, i32);
    /// The page colour.
    fn background(&self) -> Lin;
    /// The width of `s` set in `font`, in the sheet's units.
    fn width(&self, font: Font, s: &str) -> i32;
    /// A filled rectangle `[x0, y0, x1, y1)`: an axis, a tick, a dash.
    fn fill(&mut self, r: [i32; 4], ink: Lin);
    /// A straight line from `a` to `b`, `width` wide, at opacity `alpha`.
    fn segment(&mut self, a: (f32, f32), b: (f32, f32), width: f32, ink: Lin, alpha: f32);
    /// The area between `(x, top, bottom)` points, joined along x.
    fn band(&mut self, pts: &[(f32, f32, f32)], ink: Lin, alpha: f32);
    /// A filled disc.
    fn disc(&mut self, at: (f32, f32), r: f32, ink: Lin);
    /// A circle's outline, `width` thick.
    fn ring(&mut self, at: (f32, f32), r: f32, width: f32, ink: Lin);
    /// An arrowhead on a vertical bar at `x`: its tip at row `tip`, `head`
    /// long, pointing up when `up`.
    fn arrowhead(&mut self, x: i32, tip: i32, head: i32, up: bool, ink: Lin);
    /// A line of text, its top at `at.1`, placed on `at.0` by `anchor`.
    fn text(&mut self, font: Font, s: &str, at: (i32, i32), anchor: Anchor, ink: Lin);
    /// Text read bottom to top in a column whose left is `at.0` and whose
    /// bottom is `at.1`.
    fn text_up(&mut self, font: Font, s: &str, at: (i32, i32), ink: Lin);
    /// A rug's tick at column `x`, from row `top` to `bottom`: one unit
    /// wide on any sheet, as many ticks read as a density, not as rules.
    fn rug(&mut self, x: i32, (top, bottom): (i32, i32), ink: Lin) {
        self.fill([x, top, x + 1, bottom], ink);
    }
}

impl Sheet for Raster {
    fn size(&self) -> (i32, i32) {
        (self.w as i32, self.h as i32)
    }
    fn background(&self) -> Lin {
        Raster::background(self)
    }
    fn width(&self, font: Font, s: &str) -> i32 {
        font.width(&spelled(s, Glyphs::Latin1)) as i32
    }
    fn fill(&mut self, [x0, y0, x1, y1]: [i32; 4], ink: Lin) {
        let at = |v: i32| v.max(0) as usize;
        Raster::fill(self, [at(x0), at(y0), at(x1), at(y1)], ink);
    }
    fn segment(&mut self, p: (f32, f32), q: (f32, f32), width: f32, ink: Lin, alpha: f32) {
        // a wider line is hairlines side by side, a pixel apart
        let strands = width.round().max(1.0) as i32;
        let len = (q.0 - p.0).hypot(q.1 - p.1).max(f32::EPSILON);
        let normal = ((p.1 - q.1) / len, (q.0 - p.0) / len);
        for s in 0..strands {
            let o = s as f32 - (strands - 1) as f32 / 2.0;
            let shift = |(u, v): (f32, f32)| (u + o * normal.0, v + o * normal.1);
            raster::edge(self, shift(p), shift(q), (0., 0.), ink, alpha);
        }
    }
    fn band(&mut self, pts: &[(f32, f32, f32)], c: Lin, alpha: f32) {
        // each pixel column once, interpolated along x
        let (w, h) = (self.w, self.h);
        let (Some(first), Some(last)) = (pts.first(), pts.last()) else {
            return;
        };
        let from = first.0.round().max(0.) as usize;
        let to = (last.0.round().max(0.) as usize).min(w);
        let mut seg = 0;
        for x in from..to {
            let xf = x as f32 + 0.5;
            while seg + 2 < pts.len() && pts[seg + 1].0 < xf {
                seg += 1;
            }
            let ((xa, ta, ba), (xb, tb, bb)) = match pts.get(seg + 1) {
                Some(&b) => (pts[seg], b),
                None => (pts[seg], pts[seg]),
            };
            let t = if xb > xa {
                ((xf - xa) / (xb - xa)).clamp(0., 1.)
            } else {
                0.
            };
            let (top, bot) = (ta + t * (tb - ta), ba + t * (bb - ba));
            let (y0, y1) = (top.max(0.) as usize, (bot.max(0.) as usize).min(h));
            for y in y0..y1 {
                self.blend(x, y, c, alpha);
            }
        }
    }
    fn disc(&mut self, (x, y): (f32, f32), r: f32, ink: Lin) {
        raster::stamp(self, x, y, r, Shape::Circle, ink, 1.0);
    }
    fn ring(&mut self, (x, y): (f32, f32), r: f32, width: f32, ink: Lin) {
        // a wider outline is rings a pixel apart, inward
        for k in 0..width.round().max(1.0) as i32 {
            raster::ring(self, x, y, r - k as f32, ink);
        }
    }
    fn arrowhead(&mut self, x: i32, tip: i32, head: i32, up: bool, ink: Lin) {
        // a filled triangle, row by row
        for i in 0..head {
            let row = if up { tip + i } else { tip - i };
            Sheet::fill(self, [x - i, row, x + i + 1, row + 1], ink);
        }
    }
    fn text(&mut self, font: Font, s: &str, (x, y): (i32, i32), anchor: Anchor, ink: Lin) {
        let s = spelled(s, Glyphs::Latin1);
        let left = match anchor {
            Anchor::Left => x,
            Anchor::Centre => x - font.width(&s) as i32 / 2,
            Anchor::Right => x - font.width(&s) as i32,
        };
        let bg = Raster::background(self);
        text::draw(self, font, &s, left, y, ink, bg);
    }
    fn text_up(&mut self, font: Font, s: &str, at: (i32, i32), ink: Lin) {
        let bg = Raster::background(self);
        text::draw_vertical(self, font, &spelled(s, Glyphs::Latin1), at, ink, bg);
    }
}

/// The characters a sheet's font has: the raster font's Latin-1, or the
/// PDF standard fonts' WinAnsi (Latin-1 and a few signs more: dashes,
/// curly quotes, an ellipsis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glyphs {
    Latin1,
    WinAnsi,
}

/// `s` in the characters `glyphs` has: a sign it lacks written as it has
/// it (an arrow as `->`, `≥` as `>=`, a minus as a dash, a Greek letter by
/// its name), so a label such as `GENE1-α → R1` reads the same on a page and
/// in a PNG rather than as `?`. What has no such spelling is kept, and
/// drawn as the font draws a sign it lacks.
pub fn spelled(s: &str, glyphs: Glyphs) -> std::borrow::Cow<'_, str> {
    const GREEK: [&str; 24] = [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
        "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi",
        "chi", "psi", "omega",
    ];
    const LOWER: &str = "αβγδεζηθικλμνξοπρστυφχψω";
    if s.is_ascii() {
        return s.into();
    }
    let latin1 = glyphs == Glyphs::Latin1;
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let sign = match c {
            '→' | '⟶' => Some("->"),
            '←' | '⟵' => Some("<-"),
            '↔' => Some("<->"),
            '≥' => Some(">="),
            '≤' => Some("<="),
            '≠' => Some("!="),
            '≈' => Some("~"),
            '−' => Some(if latin1 { "-" } else { "–" }),
            '–' | '—' if latin1 => Some("-"),
            '…' if latin1 => Some("..."),
            '‘' | '’' if latin1 => Some("'"),
            '“' | '”' if latin1 => Some("\""),
            '•' if latin1 => Some("·"),
            _ => None,
        };
        // a Greek letter by its name, capitalised for a capital; ς is σ
        let lower = match c.to_lowercase().next() {
            Some('ς') => 'σ',
            Some(l) => l,
            None => c,
        };
        let greek = LOWER.chars().position(|g| g == lower).map(|k| GREEK[k]);
        match (sign, greek) {
            (Some(sign), _) => out.push_str(sign),
            (None, Some(name)) if c.is_uppercase() => {
                out.push_str(&name[..1].to_uppercase());
                out.push_str(&name[1..]);
            }
            (None, Some(name)) => out.push_str(name),
            (None, None) => out.push(c),
        }
    }
    out.into()
}

/// A figure's text line, in its sheet's units: the raster font at twice
/// its 32-unit size, well inside the scales it can be drawn at.
pub const LINE_UNITS: f32 = 64.;

/// The thinnest rule or line a figure draws, points: thinner would fade in
/// print.
pub const HAIRLINE_PT: f32 = 0.4;

/// Point size of text whose line is `line` units tall, and where its
/// baseline sits below the line's top, as fractions of it: as legume-tui
/// sets a raster's kept text, so the two exports agree.
const EM_PER_LINE: f32 = 0.74;
const BASELINE: f32 = 0.78;

/// A PDF page drawn as paths and text.
pub struct Vector {
    /// The page as asked, points.
    pt: (f32, f32),
    /// Units to the point.
    k: f32,
    bg: Lin,
    content: Content,
    /// The opacities used, each a graphics state of the page.
    alphas: Vec<f32>,
}

impl Vector {
    /// A blank page `w × h` points of `k` units to the point, filled in
    /// `bg` when `fill`, else with no fill: `bg` is then only what a mark
    /// that must read as the page is drawn in.
    pub fn new(pt: (f32, f32), k: f32, bg: Lin, fill: bool) -> Self {
        let mut content = Content::new();
        // the page's units, y down, as the plots place things
        content.transform([1. / k, 0., 0., -1. / k, 0., pt.1]);
        let mut page = Self {
            pt,
            k,
            bg,
            content,
            alphas: Vec::new(),
        };
        if fill {
            let (w, h) = page.size();
            page.colour(bg, true);
            page.content.rect(0., 0., w as f32, h as f32);
            page.content.fill_nonzero();
        }
        page
    }

    /// The units to the point that set text `pt` points tall on lines
    /// [`LINE_UNITS`] apart.
    pub fn units_per_pt(pt: f32) -> f32 {
        LINE_UNITS * EM_PER_LINE / pt
    }

    /// Fonts whose lines are [`LINE_UNITS`] apart: regular and bold.
    pub fn fonts() -> (Font, Font) {
        legume_tui::export::fonts(LINE_UNITS)
    }

    fn colour(&mut self, ink: Lin, fill: bool) {
        let [r, g, b] = to_srgb(ink).map(|v| v as f32 / 255.);
        if fill {
            self.content.set_fill_rgb(r, g, b);
        } else {
            self.content.set_stroke_rgb(r, g, b);
        }
    }

    /// Paint at opacity `alpha` from here until [`Vector::opaque`].
    fn translucent(&mut self, alpha: f32) {
        let k = match self.alphas.iter().position(|&a| a == alpha) {
            Some(k) => k,
            None => {
                self.alphas.push(alpha);
                self.alphas.len() - 1
            }
        };
        self.content.save_state();
        self.content
            .set_parameters(Name(format!("A{k}").as_bytes()));
    }

    fn opaque(&mut self) {
        self.content.restore_state();
    }

    /// Text of `font` as the page sets it: its size in units, and the
    /// bytes Helvetica shows.
    fn set(font: Font, s: &str) -> (f32, Vec<u8>) {
        let size = font.line_height() as f32 * EM_PER_LINE;
        (size, win_ansi(&super::pdf::standard_font_text(s)))
    }

    /// Set bytes' width in units, at `size`.
    fn set_width(font: Font, size: f32, bytes: &[u8]) -> i32 {
        (helvetica_width(bytes, font.is_bold()) * size).round() as i32
    }

    fn show(&mut self, font: Font, (size, bytes): (f32, Vec<u8>), matrix: [f32; 6], ink: Lin) {
        self.colour(ink, true);
        let name = Name(if font.is_bold() { b"F2" } else { b"F1" });
        self.content.begin_text();
        self.content.set_font(name, size);
        self.content.set_text_matrix(matrix);
        self.content.show(Str(&bytes));
        self.content.end_text();
    }

    /// The page as the bytes of a one-page PDF.
    pub fn finish(self) -> Vec<u8> {
        let (catalog, tree, page, content, regular, bold) = (
            Ref::new(1),
            Ref::new(2),
            Ref::new(3),
            Ref::new(4),
            Ref::new(5),
            Ref::new(6),
        );
        let (wpt, hpt) = self.pt;
        let mut pdf = Pdf::new();
        pdf.catalog(catalog).pages(tree);
        pdf.pages(tree).kids([page]).count(1);
        let mut p = pdf.page(page);
        p.media_box(Rect::new(0., 0., wpt, hpt));
        p.parent(tree);
        p.contents(content);
        {
            let mut res = p.resources();
            res.fonts()
                .pair(Name(b"F1"), regular)
                .pair(Name(b"F2"), bold);
            let mut states = res.ext_g_states();
            for (k, &a) in self.alphas.iter().enumerate() {
                states
                    .insert(Name(format!("A{k}").as_bytes()))
                    .start::<pdf_writer::writers::ExtGraphicsState>()
                    .non_stroking_alpha(a)
                    .stroking_alpha(a);
            }
        }
        p.finish();
        super::pdf::standard_fonts(&mut pdf, regular, bold);
        pdf.stream(content, &self.content.finish());
        pdf.finish()
    }

    /// Write the page to `path` as a PDF.
    pub fn write(self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.finish())
    }
}

impl Sheet for Vector {
    fn size(&self) -> (i32, i32) {
        let unit = |pt: f32| (pt * self.k).round().max(1.) as i32;
        (unit(self.pt.0), unit(self.pt.1))
    }
    fn background(&self) -> Lin {
        self.bg
    }
    fn width(&self, font: Font, s: &str) -> i32 {
        let (size, bytes) = Self::set(font, s);
        Self::set_width(font, size, &bytes)
    }
    fn fill(&mut self, [x0, y0, x1, y1]: [i32; 4], ink: Lin) {
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        self.colour(ink, true);
        self.content
            .rect(x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32);
        self.content.fill_nonzero();
    }
    fn segment(&mut self, a: (f32, f32), b: (f32, f32), width: f32, ink: Lin, alpha: f32) {
        let translucent = alpha < 1.0;
        if translucent {
            self.translucent(alpha);
        }
        self.colour(ink, false);
        self.content.set_line_width(width.max(1.));
        self.content.set_line_cap(LineCapStyle::RoundCap);
        self.content.move_to(a.0, a.1);
        self.content.line_to(b.0, b.1);
        self.content.stroke();
        if translucent {
            self.opaque();
        }
    }
    fn band(&mut self, pts: &[(f32, f32, f32)], ink: Lin, alpha: f32) {
        let Some(&(x, top, _)) = pts.first() else {
            return;
        };
        self.translucent(alpha);
        self.colour(ink, true);
        self.content.move_to(x, top);
        for &(x, top, _) in &pts[1..] {
            self.content.line_to(x, top);
        }
        for &(x, _, bottom) in pts.iter().rev() {
            self.content.line_to(x, bottom);
        }
        self.content.close_path();
        self.content.fill_nonzero();
        self.opaque();
    }
    fn disc(&mut self, (x, y): (f32, f32), r: f32, ink: Lin) {
        self.colour(ink, true);
        circle(&mut self.content, (x, y), r);
        self.content.fill_nonzero();
    }
    fn ring(&mut self, (x, y): (f32, f32), r: f32, width: f32, ink: Lin) {
        self.colour(ink, false);
        self.content.set_line_width(width.max(1.));
        circle(&mut self.content, (x, y), r);
        self.content.stroke();
    }
    fn arrowhead(&mut self, x: i32, tip: i32, head: i32, up: bool, ink: Lin) {
        let (x, tip, head) = (x as f32 + 0.5, tip as f32, head as f32);
        let base = if up { tip + head } else { tip - head };
        self.colour(ink, true);
        self.content.move_to(x, tip);
        self.content.line_to(x - head, base);
        self.content.line_to(x + head, base);
        self.content.close_path();
        self.content.fill_nonzero();
    }
    fn text(&mut self, font: Font, s: &str, (x, y): (i32, i32), anchor: Anchor, ink: Lin) {
        let set = Self::set(font, s);
        let w = Self::set_width(font, set.0, &set.1);
        let left = match anchor {
            Anchor::Left => x,
            Anchor::Centre => x - w / 2,
            Anchor::Right => x - w,
        };
        let base = y as f32 + BASELINE * font.line_height() as f32;
        // the page's y runs down: the text set upright again
        self.show(font, set, [1., 0., 0., -1., left as f32, base], ink);
    }
    fn text_up(&mut self, font: Font, s: &str, (x, y): (i32, i32), ink: Lin) {
        let base = x as f32 + BASELINE * font.line_height() as f32;
        // turned a quarter left: reads up the page
        self.show(
            font,
            Self::set(font, s),
            [0., -1., -1., 0., base, y as f32],
            ink,
        );
    }
}

/// A circle as four Bézier arcs.
fn circle(c: &mut Content, (x, y): (f32, f32), r: f32) {
    let k = 0.552_284_8 * r;
    c.move_to(x + r, y);
    c.cubic_to(x + r, y + k, x + k, y + r, x, y + r);
    c.cubic_to(x - k, y + r, x - r, y + k, x - r, y);
    c.cubic_to(x - r, y - k, x - k, y - r, x, y - r);
    c.cubic_to(x + k, y - r, x + r, y - k, x + r, y);
    c.close_path();
}

/// Tick labels under an axis, each centred on its tick at `x` with its
/// top at `y`: one that would touch the last drawn is left out, so a
/// narrow panel keeps every other label rather than a smear.
pub fn x_labels<S: Sheet>(
    s: &mut S,
    font: Font,
    labels: impl IntoIterator<Item = (i32, String)>,
    y: i32,
    ink: Lin,
) {
    let gap = font.line_height() as i32 / 2;
    let mut free = i32::MIN;
    for (x, label) in labels {
        let w = s.width(font, &label);
        if x - w / 2 >= free {
            s.text(font, &label, (x, y), Anchor::Centre, ink);
            free = x + w - w / 2 + gap;
        }
    }
}

/// `text` as wide as `room` allows on `s` in `font`: whole, or cut and
/// ended with an ellipsis; empty when not even a letter fits.
pub fn cut<S: Sheet>(s: &S, font: Font, text: &str, room: i32) -> String {
    if s.width(font, text) <= room {
        return text.to_string();
    }
    if text.is_empty() || room <= 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let shown = |n: usize| format!("{}…", chars[..n].iter().collect::<String>().trim_end());
    // the longest prefix that fits, by halves: a prefix only grows
    let (mut lo, mut hi) = (0, chars.len() - 1);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if s.width(font, &shown(mid)) <= room {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        String::new()
    } else {
        shown(lo)
    }
}

/// The first of `texts` no wider than `room` on `s` in `font`.
pub fn fitting<'t, S: Sheet>(s: &S, font: Font, room: i32, texts: &[&'t str]) -> Option<&'t str> {
    texts.iter().copied().find(|t| s.width(font, t) <= room)
}

/// A sheet whose rules and lines are never thinner than `hair` units: a
/// fill narrower than that is widened about its middle, a line drawn that
/// wide. What a plot draws one unit wide for the screen keeps a width that
/// prints on a figure.
pub struct Ruled<'a, S> {
    pub sheet: &'a mut S,
    pub hair: f32,
}

impl<S: Sheet> Sheet for Ruled<'_, S> {
    fn size(&self) -> (i32, i32) {
        self.sheet.size()
    }
    fn background(&self) -> Lin {
        self.sheet.background()
    }
    fn width(&self, font: Font, s: &str) -> i32 {
        self.sheet.width(font, s)
    }
    fn fill(&mut self, [mut x0, mut y0, mut x1, mut y1]: [i32; 4], ink: Lin) {
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        // only a rule's thickness, its short side, grows to a hairline: a
        // dash keeps its length
        let hair = self.hair.ceil() as i32;
        let (a, b) = if x1 - x0 <= y1 - y0 {
            (&mut x0, &mut x1)
        } else {
            (&mut y0, &mut y1)
        };
        if *b - *a < hair {
            *a = (*a + *b - hair) / 2;
            *b = *a + hair;
        }
        self.sheet.fill([x0, y0, x1, y1], ink);
    }
    fn segment(&mut self, a: (f32, f32), b: (f32, f32), width: f32, ink: Lin, alpha: f32) {
        self.sheet.segment(a, b, width.max(self.hair), ink, alpha);
    }
    fn band(&mut self, pts: &[(f32, f32, f32)], ink: Lin, alpha: f32) {
        self.sheet.band(pts, ink, alpha);
    }
    fn disc(&mut self, at: (f32, f32), r: f32, ink: Lin) {
        self.sheet.disc(at, r, ink);
    }
    fn ring(&mut self, at: (f32, f32), r: f32, width: f32, ink: Lin) {
        self.sheet.ring(at, r, width.max(self.hair), ink);
    }
    fn arrowhead(&mut self, x: i32, tip: i32, head: i32, up: bool, ink: Lin) {
        self.sheet.arrowhead(x, tip, head, up, ink);
    }
    fn text(&mut self, font: Font, s: &str, at: (i32, i32), anchor: Anchor, ink: Lin) {
        self.sheet.text(font, s, at, anchor, ink);
    }
    fn text_up(&mut self, font: Font, s: &str, at: (i32, i32), ink: Lin) {
        self.sheet.text_up(font, s, at, ink);
    }
    fn rug(&mut self, x: i32, rows: (i32, i32), ink: Lin) {
        self.sheet.rug(x, rows, ink);
    }
}

/// A plot's figure as asked for (`--figure-size`, `--font-size`,
/// `--title`, `--plot-background`): its page and its text, else the
/// plot's own.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Figure {
    /// The page, width and height in points.
    pub size_pt: Option<(f32, f32)>,
    /// The text's size, points.
    pub font_pt: Option<f32>,
    /// The title in place of the plot's; empty for none.
    pub title: Option<String>,
    /// What the page is filled with in place of the theme's background.
    pub background: Option<Backdrop>,
}

/// A plot's page as `--plot-background` asks: a colour, or no fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backdrop {
    Colour(Rgb),
    /// No fill: transparent in a PDF and a PNG alike, its marks inked as
    /// on white.
    None,
}

impl std::str::FromStr for Backdrop {
    type Err = String;

    /// `none`, `white` or `#rrggbb`.
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Backdrop::None),
            "white" => Ok(Backdrop::Colour([255; 3])),
            _ => crate::view::color::parse_hex(s)
                .map(Backdrop::Colour)
                .ok_or_else(|| format!("{s:?}: none, white or a colour as #rrggbb")),
        }
    }
}

impl std::fmt::Display for Backdrop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backdrop::None => f.write_str("none"),
            Backdrop::Colour(c) => f.write_str(&crate::view::color::hex(*c)),
        }
    }
}

/// What a plot is drawn on: the theme its marks are inked in, its page's
/// colour, and whether the page is filled with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    pub theme: Theme,
    pub colour: Rgb,
    pub fill: bool,
}

impl From<Theme> for Ground {
    /// The theme's own page.
    fn from(theme: Theme) -> Self {
        Ground {
            theme,
            colour: theme.background(),
            fill: true,
        }
    }
}

impl Ground {
    /// A blank raster `w × h` on this ground: transparent when unfilled.
    pub fn raster(&self, w: usize, h: usize) -> Raster {
        let frame = Raster::blank_exact(w, h, self.colour);
        if self.fill {
            frame
        } else {
            frame.transparent()
        }
    }
}

/// A plot's page by default: a double-column figure, 7 in wide.
pub const PAGE_WIDTH_PT: f32 = 504.;
/// Its text by default: lines 11 pt apart, as a chart page sets them.
pub const FONT_PT: f32 = 11. * EM_PER_LINE;
/// The text sizes a figure takes, points.
pub const FONT_SIZES: std::ops::RangeInclusive<f32> = 2.0..=72.0;

/// A PNG of a figure sized in points: 600 dpi, or less for text too big
/// for the raster font at that (its lines at most 128 pixels).
pub const PNG_DPI: f32 = 600.;
/// The raster font's tallest line, pixels.
const MAX_LINE_PX: f32 = 128.;

impl Figure {
    /// Whether a size or text size was asked for: a PNG is then the
    /// figure's page at [`PNG_DPI`], not `--width` pixels.
    pub fn sized(&self) -> bool {
        self.size_pt.is_some() || self.font_pt.is_some()
    }

    /// The page in points, for a plot `aspect` (height over width) tall.
    pub fn page_pt(&self, aspect: f32) -> (f32, f32) {
        self.size_pt
            .unwrap_or((PAGE_WIDTH_PT, PAGE_WIDTH_PT * aspect))
    }

    pub fn font_pt(&self) -> f32 {
        self.font_pt.unwrap_or(FONT_PT)
    }

    /// What a plot of `theme` is drawn on as this figure asks: a colour
    /// asked for inked by the theme that reads on it, no fill as on white.
    pub fn ground(&self, theme: Theme) -> Ground {
        match self.background {
            None => theme.into(),
            Some(Backdrop::Colour(colour)) => Ground {
                theme: Theme::for_background(colour),
                colour,
                fill: true,
            },
            Some(Backdrop::None) => Ground {
                theme: Theme::Light,
                colour: [255; 3],
                fill: false,
            },
        }
    }

    /// The flags that ask for this figure again.
    pub fn flags(&self) -> Vec<(&'static str, Option<String>)> {
        let mut out = Vec::new();
        if let Some((w, h)) = self.size_pt {
            out.push(("--figure-size", Some(format!("{w}x{h}pt"))));
        }
        if let Some(pt) = self.font_pt {
            out.push(("--font-size", Some(pt.to_string())));
        }
        if let Some(t) = &self.title {
            out.push(("--title", Some(t.clone())));
        }
        if let Some(b) = self.background {
            out.push(("--plot-background", Some(b.to_string())));
        }
        out
    }

    /// `title` as the figure asks: replaced, or kept.
    pub fn titled(&self, title: &mut String) {
        if let Some(t) = &self.title {
            title.clone_from(t);
        }
    }

    /// The plot as a vector page `aspect` tall on the [`Figure::ground`]
    /// of `theme`, drawn by `draw` in its theme and the figure's fonts, its
    /// rules at least [`HAIRLINE_PT`].
    pub fn pdf(
        &self,
        aspect: f32,
        theme: Theme,
        draw: impl FnOnce(&mut Ruled<'_, Vector>, Theme, Font, Font),
    ) -> Vector {
        let ground = self.ground(theme);
        let k = Vector::units_per_pt(self.font_pt());
        let bg = legume_tui::map::colour::to_linear(ground.colour);
        let mut page = Vector::new(self.page_pt(aspect), k, bg, ground.fill);
        let (font, bold) = Vector::fonts();
        let mut ruled = Ruled {
            sheet: &mut page,
            hair: HAIRLINE_PT * k,
        };
        draw(&mut ruled, ground.theme, font, bold);
        page
    }

    /// The plot as a PNG's pixels `aspect` tall, drawn by `draw`: its page
    /// at [`PNG_DPI`], or less for big text, its rules at least
    /// [`HAIRLINE_PT`]. Refused when the page is too many pixels.
    pub fn png(
        &self,
        aspect: f32,
        theme: Theme,
        draw: impl FnOnce(&mut Ruled<'_, Raster>, Theme, Font, Font),
    ) -> anyhow::Result<super::render::Frame> {
        let ground = self.ground(theme);
        let ((w, h), line, px) = self.png_px(aspect);
        legume_tui::export::fits((w, h), px * 72.).map_err(|e| {
            anyhow::anyhow!("--figure-size: a {w} x {h} pixel PNG is too big ({e})")
        })?;
        let mut frame = ground.raster(w, h);
        let (font, bold) = legume_tui::export::fonts(line);
        let mut ruled = Ruled {
            sheet: &mut frame,
            hair: HAIRLINE_PT * px,
        };
        draw(&mut ruled, ground.theme, font, bold);
        Ok(super::render::Frame::from_raster(&frame, ground.colour))
    }

    /// A PNG's pixels, its text's line in pixels, and its pixels to the
    /// point, for a plot `aspect` tall.
    fn png_px(&self, aspect: f32) -> ((usize, usize), f32, f32) {
        let (w, h) = self.page_pt(aspect);
        let line_pt = self.font_pt() / EM_PER_LINE;
        let px = (PNG_DPI / 72.).min(MAX_LINE_PX / line_pt);
        let size = (
            (w * px).round().max(1.) as usize,
            (h * px).round().max(1.) as usize,
        );
        (size, line_pt * px, px)
    }
}

/// `WxH` with a unit, `86x86pt`, `3x3cm`, `30x30mm` or `3.5x2in` (points
/// when none is given), as points.
pub fn parse_size(s: &str) -> Result<(f32, f32), String> {
    let t = s.trim().to_ascii_lowercase();
    let (num, per) = [
        ("pt", 1.),
        ("cm", 72. / 2.54),
        ("mm", 72. / 25.4),
        ("in", 72.),
    ]
    .into_iter()
    .find_map(|(unit, k)| t.strip_suffix(unit).map(|n| (n.to_string(), k)))
    .unwrap_or((t.clone(), 1.));
    let bad = || format!("{s}: give WxH with a unit, as 86x86pt, 3x3cm, 30x30mm or 3.5x2in");
    let (w, h) = num.split_once('x').ok_or_else(bad)?;
    let side = |v: &str| -> Result<f32, String> {
        let v: f32 = v.trim().parse().map_err(|_| bad())?;
        (v.is_finite() && v > 0.).then_some(v * per).ok_or_else(bad)
    };
    let (w, h) = (side(w)?, side(h)?);
    if w.max(h) > 14_400. {
        return Err(format!("{s}: past the 200 in a PDF reader opens"));
    }
    Ok((w, h))
}

/// A text size in points, from 2 to 72.
pub fn parse_font_size(s: &str) -> Result<f32, String> {
    super::args::parse_in(s.trim(), &FONT_SIZES, "a text size in points")
}

/// Checks of a page written by [`Vector`], for the plots' tests.
#[cfg(test)]
pub(crate) mod testing {
    /// The fill colour an `rg` operator line sets, 0..1 per channel.
    fn rg(line: &str) -> Option<[f32; 3]> {
        let v: Vec<f32> = line
            .strip_suffix(" rg")?
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        Some([v[0], v[1], v[2]])
    }

    /// Every fill colour `pdf`'s page sets, in order.
    pub(crate) fn fills(pdf: &[u8]) -> Vec<[f32; 3]> {
        String::from_utf8_lossy(pdf)
            .lines()
            .filter_map(rg)
            .collect()
    }

    /// The colour the page of `pdf` is filled with: its first marks after
    /// placing the page, a colour and a rectangle from the corner filled;
    /// none when it starts with anything else.
    pub(crate) fn page_fill(pdf: &[u8]) -> Option<[f32; 3]> {
        let text = String::from_utf8_lossy(pdf);
        let at = text.find("stream\n").expect("a content stream") + "stream\n".len();
        let mut ops = text[at..].lines().skip_while(|l| l.ends_with(" cm"));
        let colour = rg(ops.next()?)?;
        let rect = ops.next()?;
        let corner = rect.starts_with("0 0 ") && rect.ends_with(" re");
        (corner && ops.next()? == "f").then_some(colour)
    }

    /// `pdf`'s page size in points, after checking it holds no image:
    /// every mark a path, every label text.
    pub(crate) fn vector_page(pdf: &[u8]) -> (f32, f32) {
        let text = String::from_utf8_lossy(pdf);
        assert!(text.starts_with("%PDF"), "a PDF");
        assert!(!text.contains("/Image"), "no raster in a vector page");
        assert!(text.contains("/Helvetica"), "its labels are text");
        let at = text.find("/MediaBox [").expect("a media box") + "/MediaBox [".len();
        let nums: Vec<f32> = text[at..]
            .split(']')
            .next()
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        (nums[2] - nums[0], nums[3] - nums[1])
    }

    /// A sheet that keeps the rectangles drawn on it, for a plot's layout.
    pub(crate) struct Fills {
        pub size: (i32, i32),
        pub fills: Vec<[i32; 4]>,
        pub texts: Vec<String>,
    }

    impl super::Sheet for Fills {
        fn size(&self) -> (i32, i32) {
            self.size
        }
        fn background(&self) -> super::Lin {
            [1.; 3]
        }
        fn width(&self, font: super::Font, s: &str) -> i32 {
            font.width(s) as i32
        }
        fn fill(&mut self, r: [i32; 4], _: super::Lin) {
            self.fills.push(r);
        }
        fn segment(&mut self, _: (f32, f32), _: (f32, f32), _: f32, _: super::Lin, _: f32) {}
        fn band(&mut self, _: &[(f32, f32, f32)], _: super::Lin, _: f32) {}
        fn disc(&mut self, _: (f32, f32), _: f32, _: super::Lin) {}
        fn ring(&mut self, _: (f32, f32), _: f32, _: f32, _: super::Lin) {}
        fn arrowhead(&mut self, _: i32, _: i32, _: i32, _: bool, _: super::Lin) {}
        fn text(
            &mut self,
            _: super::Font,
            s: &str,
            _: (i32, i32),
            _: super::Anchor,
            _: super::Lin,
        ) {
            self.texts.push(s.to_string());
        }
        fn text_up(&mut self, _: super::Font, s: &str, _: (i32, i32), _: super::Lin) {
            self.texts.push(s.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_is_read_in_its_unit() {
        assert_eq!(parse_size("86x86pt"), Ok((86., 86.)));
        assert_eq!(parse_size("86X40"), Ok((86., 40.)));
        let (w, h) = parse_size("3x2cm").unwrap();
        assert!((w - 85.039).abs() < 0.01 && (h - 56.693).abs() < 0.01);
        assert_eq!(parse_size("1x2in"), Ok((72., 144.)));
        for bad in ["86", "0x3cm", "-1x2", "axb", "300x300in"] {
            assert!(parse_size(bad).is_err(), "{bad}");
        }
        assert_eq!(parse_font_size("5.5"), Ok(5.5));
        assert!(parse_font_size("0").is_err());
    }

    #[test]
    fn a_vector_page_is_paths_and_text_at_its_size() {
        let mut page = Vector::new((86., 60.), 10., [1.; 3], true);
        let (font, bold) = Vector::fonts();
        page.fill([0, 0, 100, 10], [0.; 3]);
        page.band(&[(0., 0., 50.), (100., 10., 40.)], [0., 0., 1.], 0.2);
        page.segment((0., 0.), (50., 50.), 3., [0.; 3], 0.7);
        page.disc((40., 40.), 5., [1., 0., 0.]);
        page.ring((40., 40.), 5., 2., [0.; 3]);
        page.arrowhead(20, 20, 6, true, [0.; 3]);
        page.text(bold, "title", (10, 10), Anchor::Left, [0.; 3]);
        page.text_up(font, "up", (0, 500), [0.; 3]);
        let pdf = page.finish();
        let (w, h) = testing::vector_page(&pdf);
        assert!(
            (w - 86.).abs() < 0.01 && (h - 60.).abs() < 0.01,
            "{w} x {h}"
        );
        // the band's and the dashed line's opacities as graphics states
        let text = String::from_utf8_lossy(&pdf);
        assert!(text.contains("/ca 0.2") && text.contains("/ca 0.7"));
    }

    /// Text is the size asked on a figure's page, from small to big: the
    /// raster font's bounded scale does not cap it.
    #[test]
    fn text_on_a_figure_page_is_the_size_asked() {
        for pt in [2., 5.5, 12., 30., 72.] {
            let figure = Figure {
                size_pt: Some((86., 86.)),
                font_pt: Some(pt),
                ..Default::default()
            };
            let pdf = figure
                .pdf(1., Theme::Light, |s, _, font, _| {
                    s.text(font, "x", (0, 0), Anchor::Left, [0.; 3])
                })
                .finish();
            let text = String::from_utf8_lossy(&pdf);
            let number = |before: &str| -> f32 {
                let at = text.find(before).unwrap();
                let head = text[..at].trim_end();
                head[head.rfind(char::is_whitespace).unwrap() + 1..]
                    .parse()
                    .unwrap()
            };
            // the font's size in units, scaled to points by the page's matrix
            let (size, scale) = (number(" Tf"), number(" 0 0 "));
            let got = size * scale;
            assert!((got - pt).abs() < 0.01 * pt, "{pt} pt asked, {got} set");
        }
    }

    /// A PNG's text is the size asked up to the raster font's biggest,
    /// at 600 dpi while it fits, and a page too big for pixels is refused.
    #[test]
    fn a_png_keeps_its_text_size_and_refuses_too_many_pixels() {
        for pt in [5.5, 12., 30.] {
            let figure = Figure {
                size_pt: Some((86., 86.)),
                font_pt: Some(pt),
                ..Default::default()
            };
            let ((w, _), line, px) = figure.png_px(1.);
            assert!(line <= MAX_LINE_PX + 0.01, "{pt}: {line}");
            let got = line / px * EM_PER_LINE;
            assert!((got - pt).abs() < 0.01 * pt, "{pt} pt asked, {got} drawn");
            assert_eq!(w, (86. * px).round() as usize);
        }
        let big = Figure {
            size_pt: Some((200. * 72., 200. * 72.)),
            ..Default::default()
        };
        let e = big
            .png(1., Theme::Dark, |_, _, _, _| {})
            .err()
            .expect("refused");
        assert!(e.to_string().contains("too big"), "{e}");
    }

    /// A rule one unit wide is drawn a hairline wide on a figure; one
    /// already wider, a fill, and a rug's tick are kept.
    #[test]
    fn a_figure_widens_its_hairlines() {
        let mut s = testing::Fills {
            size: (100, 100),
            fills: Vec::new(),
            texts: Vec::new(),
        };
        let mut ruled = Ruled {
            sheet: &mut s,
            hair: 4.,
        };
        ruled.fill([10, 0, 11, 50], [0.; 3]);
        ruled.fill([0, 20, 30, 21], [0.; 3]);
        // a dash, short both ways, is made thicker but no longer
        ruled.fill([50, 60, 52, 61], [0.; 3]);
        ruled.fill([0, 0, 30, 30], [0.; 3]);
        ruled.rug(40, (0, 5), [0.; 3]);
        assert_eq!(
            s.fills,
            [
                [8, 0, 12, 50],
                [0, 18, 30, 22],
                [50, 58, 52, 62],
                [0, 0, 30, 30],
                [40, 0, 41, 5]
            ]
        );
    }

    /// Text too wide is cut to the longest start that fits with its
    /// ellipsis; text that fits is whole; no room is no text.
    #[test]
    fn text_is_cut_to_its_room() {
        let s = testing::Fills {
            size: (100, 100),
            fills: Vec::new(),
            texts: Vec::new(),
        };
        let (font, _) = Vector::fonts();
        let text = "link community 12";
        let whole = s.width(font, text);
        assert_eq!(cut(&s, font, text, whole), text);
        for room in [whole / 2, whole - 1, whole / 5] {
            let got = cut(&s, font, text, room);
            assert!(
                got.ends_with('…') && s.width(font, &got) <= room,
                "{room}: {got}"
            );
            // the next start that reads differently does not fit
            let n = got.chars().count() - 1;
            let longer = (n + 1..text.len())
                .map(|m| format!("{}…", text[..m].trim_end()))
                .find(|l| *l != got)
                .unwrap();
            assert!(
                s.width(font, &longer) > room,
                "{room}: {got}, yet {longer} fits"
            );
        }
        assert_eq!(cut(&s, font, text, 1), "");
        // nothing to cut, or no room at all: nothing, never a panic
        assert_eq!(cut(&s, font, "", -5), "");
        assert_eq!(cut(&s, font, text, -5), "");
    }

    /// Signs a font lacks are spelled in what it has, the same on a page
    /// and in pixels; what it has is kept.
    #[test]
    fn a_label_is_spelled_in_the_fonts_characters() {
        let label = "L1 → R1 (GENE1-α, Ω ≥ 2, x − 1…)";
        assert_eq!(
            spelled(label, Glyphs::WinAnsi),
            "L1 -> R1 (GENE1-alpha, Omega >= 2, x – 1…)"
        );
        assert_eq!(
            spelled(label, Glyphs::Latin1),
            "L1 -> R1 (GENE1-alpha, Omega >= 2, x - 1...)"
        );
        assert_eq!(spelled("σς τ", Glyphs::WinAnsi), "sigmasigma tau");
        // a code point in the Greek block that names no letter is kept
        assert_eq!(spelled("\u{3a2}", Glyphs::WinAnsi), "\u{3a2}");
        let kept = "µ 5° ±2 é";
        assert_eq!(spelled(kept, Glyphs::Latin1), kept);
        // every character left is one the font draws
        assert!(spelled(label, Glyphs::Latin1)
            .chars()
            .all(|c| (c as u32) < 0x100));
        assert!(!win_ansi(&spelled(label, Glyphs::WinAnsi)).contains(&b'?'));
    }

    #[test]
    fn a_figure_replaces_or_keeps_the_title() {
        let mut t = "run · L1:R1".to_string();
        Figure::default().titled(&mut t);
        assert_eq!(t, "run · L1:R1");
        let none = Figure {
            title: Some(String::new()),
            ..Default::default()
        };
        none.titled(&mut t);
        assert_eq!(t, "");
    }
}
