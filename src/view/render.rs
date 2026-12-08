//! Viewport → RGBA frame.
//!
//! Three modes, picked by how many cells fall on one screen pixel:
//!
//! - **points**, when cells are a few pixels apart: every visible cell is a
//!   disc sized to the typical cell spacing, with edges underneath once they
//!   are long enough on screen to read;
//! - **average**, when cells are about a pixel apart: each pixel shows the
//!   mean colour (in linear light) of the cells that land on it, so a
//!   continuous layer stays smooth instead of showing per-cell noise;
//! - **bins**, when a pixel is wider than a finest grid bin: each pixel shows
//!   the pyramid bin under it, at the finest level whose bins are at least a
//!   pixel wide, so the cost no longer grows with the number of cells.
//!
//! Rows are split into bands drawn in parallel; each band reads only the
//! grid rows it overlaps.

use super::args::{EdgesShown, FigureLook};
use super::color::{self, Ramp, Rgb, Theme};
use super::data::{Communities, Geometry, Rect, NO_CLUSTER};
use super::index::{Grid, Links, Pyramid, PyramidLevel, HETEROTYPIC};
use crate::util::common::*;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use legume_tui::map::kitty::cellart::{Cells, Glyphs};
use legume_tui::map::viewport::{Limits, YAxis};
use std::ops::RangeInclusive;

/// Rows per parallel band. Tall enough that grid rows shared by two bands
/// (read by both) stay a small part of each band's work.
const BAND: usize = 64;

/// Edges are drawn only once the typical edge spans this many pixels.
const MIN_EDGE_PX: f32 = 4.;

/// Below this cell spacing in pixels, pixels average their cells.
const MIN_POINT_PX: f32 = 2.5;

/// What colours a cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layer {
    /// The cell's most likely community.
    Argmax,
    /// Community colours mixed by the cell's propensity.
    Soft,
    /// Propensity entropy / ln K.
    Entropy,
    /// One community's propensity.
    Community(usize),
    /// A feature's level, held as the single community of a gene map.
    Gene,
}

impl std::str::FromStr for Layer {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s {
            "argmax" => Ok(Layer::Argmax),
            "soft" => Ok(Layer::Soft),
            "entropy" => Ok(Layer::Entropy),
            _ => community_id(s).map(Layer::Community).ok_or_else(|| {
                anyhow::anyhow!("unknown layer {s:?}: use argmax, soft, entropy or C<k>")
            }),
        }
    }
}

/// `C7`, `c7` or `7` → 7.
pub fn community_id(s: &str) -> Option<usize> {
    s.strip_prefix(['c', 'C']).unwrap_or(s).parse().ok()
}

impl Layer {
    /// The colour ramp of a continuous layer in `theme` (the community
    /// ramp for the layers without one).
    pub fn ramp(&self, theme: Theme) -> &'static Ramp {
        match self {
            Layer::Entropy => color::viridis(),
            Layer::Gene => theme.expression(),
            _ => theme.magma(),
        }
    }

    /// Whether `comm` can be drawn in this layer: its community is one of
    /// them, its entropy is there.
    pub fn check(&self, comm: &Communities) -> anyhow::Result<()> {
        match *self {
            Layer::Community(c) => {
                anyhow::ensure!(c < comm.k, "C{c}: the grouping has K={}", comm.k)
            }
            Layer::Entropy => {
                anyhow::ensure!(comm.entropy.is_some(), "this grouping has no entropy")
            }
            _ => {}
        }
        Ok(())
    }

    /// This layer for `comm`, drawn another way: past its last community,
    /// its last; entropy it does not have, its most likely community.
    pub fn fit(self, comm: &Communities) -> Layer {
        match self {
            Layer::Community(c) => Layer::Community(c.min(comm.k.saturating_sub(1))),
            Layer::Entropy if comm.entropy.is_none() => Layer::Argmax,
            layer => layer,
        }
    }

    /// Legend title of a continuous layer.
    pub fn legend_title(&self) -> String {
        match self {
            Layer::Community(c) => format!("C{c} propensity"),
            Layer::Gene => "feature level".into(),
            _ => "entropy / ln K".into(),
        }
    }
}

impl std::fmt::Display for Layer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Layer::Argmax => write!(f, "argmax"),
            Layer::Soft => write!(f, "soft"),
            Layer::Entropy => write!(f, "entropy"),
            Layer::Community(c) => write!(f, "C{c}"),
            Layer::Gene => write!(f, "gene"),
        }
    }
}

/// Everything a frame is drawn from.
pub struct Scene<'a> {
    pub geom: &'a Geometry,
    pub comm: &'a Communities,
    pub grid: &'a Grid,
    pub pyramid: &'a Pyramid,
    pub edges: Option<&'a Links>,
    /// Typical distance between neighbouring cells, world units.
    pub spacing: f32,
}

/// Where the map looks: legume-tui's viewport, a centre and pixels per
/// world unit, with y down the screen.
pub type MapView = legume_tui::map::viewport::Viewport;

/// Zoom `cam` by `f` (> 1 zooms out) keeping the world point under pixel
/// `anchor` (the centre without one) under it, its world units a pixel
/// kept between `limits`, in either order (a batch with no extent is
/// fitted to less than its finest zoom; legume-tui orders them).
pub fn zoom(cam: &mut MapView, f: f32, anchor: Option<(f32, f32)>, limits: (f32, f32)) {
    let (ax, ay) = anchor.unwrap_or((0.5 * cam.w as f32, 0.5 * cam.h as f32));
    let limits = Limits {
        scale: Some((1. / limits.0, 1. / limits.1)),
        keep_inside: None,
    };
    cam.zoom_at(1. / f, ax, ay, &limits);
}

/// The world window drawn into a `w × h` frame.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub x0: f32,
    pub y0: f32,
    /// World units per pixel.
    pub upp: f32,
    pub w: usize,
    pub h: usize,
}

impl Viewport {
    /// Fit `r` in a `w × h` frame, centred, filling the tighter axis
    /// exactly. Callers wanting a margin pad `r` first.
    pub fn fit(r: Rect, w: usize, h: usize) -> Self {
        let upp = (r.width() / w as f32)
            .max(r.height() / h as f32)
            .max(f32::MIN_POSITIVE);
        Viewport::at((0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)), upp, w, h)
    }

    /// The `w × h` frame centred on `centre` at `upp` world units a pixel.
    pub fn at(centre: (f32, f32), upp: f32, w: usize, h: usize) -> Self {
        Viewport {
            x0: centre.0 - 0.5 * w as f32 * upp,
            y0: centre.1 - 0.5 * h as f32 * upp,
            upp,
            w,
            h,
        }
    }

    /// The world point at the frame's centre.
    pub fn centre(&self) -> (f32, f32) {
        (
            self.x0 + 0.5 * self.w as f32 * self.upp,
            self.y0 + 0.5 * self.h as f32 * self.upp,
        )
    }

    /// The window `cam` shows.
    pub fn of(cam: &MapView) -> Self {
        debug_assert_eq!(cam.y, YAxis::Down, "pinto's maps run y down");
        let [x0, y0, _, _] = cam.window();
        Viewport {
            x0,
            y0,
            upp: cam.upp(),
            w: cam.w,
            h: cam.h,
        }
    }

    /// The camera that shows this window.
    pub fn camera(&self) -> MapView {
        let (cx, cy) = self.centre();
        MapView {
            cx,
            cy,
            scale: 1. / self.upp,
            w: self.w,
            h: self.h,
            y: YAxis::Down,
        }
    }

    pub fn to_px(self, x: f32, y: f32) -> (f32, f32) {
        ((x - self.x0) / self.upp, (y - self.y0) / self.upp)
    }

    /// The world point at pixel `(px, py)`.
    pub fn to_world(self, px: f32, py: f32) -> (f32, f32) {
        (self.x0 + px * self.upp, self.y0 + py * self.upp)
    }

    /// The world window the frame covers.
    pub fn window(&self) -> Rect {
        Rect {
            x0: self.x0,
            y0: self.y0,
            x1: self.x0 + self.w as f32 * self.upp,
            y1: self.y0 + self.h as f32 * self.upp,
        }
    }
}

#[derive(Clone)]
pub struct Frame {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
    /// The colour the frame was cleared to: what anything drawn over it
    /// (scale bar, text-mode edges) must read against.
    pub background: Rgb,
}

impl Frame {
    /// A `w × h` frame cleared to `background`.
    pub fn blank(w: usize, h: usize, background: Rgb) -> Self {
        let [r, g, b] = background;
        Frame {
            w,
            h,
            rgba: [r, g, b, 255].repeat(w * h),
            background,
        }
    }

    /// Byte offset of pixel `(x, y)`.
    pub fn offset(&self, x: usize, y: usize) -> usize {
        (y * self.w + x) * 4
    }

    /// legume-tui's `frame`, drawn on `background`, as pinto's bytes.
    pub fn from_raster(frame: &legume_tui::map::raster::Frame, background: Rgb) -> Self {
        Frame {
            w: frame.w,
            h: frame.h,
            rgba: frame.to_image().into_raw(),
            background,
        }
    }

    /// The frame in `cols × rows` block characters of `glyphs`, each `ppc`
    /// of its pixels; past its edge reads as its background.
    pub fn cells(&self, glyphs: Glyphs, ppc: (usize, usize), size: (usize, usize)) -> Cells {
        Cells::fit_srgba(
            (self.w, self.h),
            &self.rgba,
            self.background,
            glyphs,
            ppc,
            size,
        )
        .expect("a frame holds its w × h pixels")
    }

    pub fn write_png(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let file = std::io::BufWriter::new(std::fs::File::create(path)?);
        self.encode(
            file,
            ExtendedColorType::Rgba8,
            CompressionType::Fast,
            &self.rgba,
        )
    }

    /// The frame as a PNG to send rather than keep: opaque RGB, compressed
    /// harder, about half the bytes of [`Frame::write_png`]'s.
    pub fn small_png(&self) -> anyhow::Result<Vec<u8>> {
        let rgb: Vec<u8> = self
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect();
        let mut out = Vec::new();
        self.encode(
            &mut out,
            ExtendedColorType::Rgb8,
            CompressionType::Best,
            &rgb,
        )?;
        Ok(out)
    }

    fn encode(
        &self,
        out: impl std::io::Write,
        colour: ExtendedColorType,
        compression: CompressionType,
        data: &[u8],
    ) -> anyhow::Result<()> {
        PngEncoder::new_with_quality(out, compression, FilterType::Adaptive).write_image(
            data,
            self.w as u32,
            self.h as u32,
            colour,
        )?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Style<'f> {
    pub layer: Layer,
    /// Edges, and which of a round's grouping's links are drawn (links by
    /// link community are all drawn); `None` draws none.
    pub edges: Option<EdgesShown>,
    /// Communities to show, one flag per community; the rest are dimmed and
    /// their edges hidden. `None` shows every community.
    pub focus: Option<&'f [bool]>,
    pub theme: Theme,
    /// Disc size, × the default. Above 1, discs are also drawn from
    /// further out, where cells would otherwise be averaged.
    pub point: f32,
    /// Heterotypic links' colour, edge width and cell opacity.
    pub look: FigureLook,
}

/// Colours for one layer, shared by the point, average and bin paths.
struct Paint<'a> {
    layer: Layer,
    focus: Option<&'a [bool]>,
    theme: Theme,
    /// One colour per community.
    palette: &'a [Rgb],
    /// Palette in linear light, for mixing.
    linear: Vec<[f32; 3]>,
    ramp: &'static Ramp,
    /// [`Style::look`].
    look: FigureLook,
    /// A cell without a level, on a feature map.
    no_level: Rgb,
    /// A cell in no group, on a map of groups.
    no_group: Rgb,
}

impl<'a> Paint<'a> {
    fn new(style: &Style<'a>, palette: &'a [Rgb]) -> Self {
        Paint {
            layer: style.layer,
            focus: style.focus,
            theme: style.theme,
            palette,
            linear: palette.iter().map(|&c| color::to_linear(c)).collect(),
            ramp: style.layer.ramp(style.theme),
            look: style.look,
            no_level: style.theme.no_community(),
            no_group: style.theme.no_community(),
        }
    }

    fn k(&self) -> usize {
        self.palette.len()
    }

    fn community(&self, c: u16) -> Rgb {
        self.palette
            .get(c as usize)
            .copied()
            .unwrap_or(self.no_group)
    }

    /// Weighted mix of community colours in linear light; `None` when the
    /// weights are all zero.
    fn mix_linear(&self, weights: impl Iterator<Item = f32>) -> Option<[f32; 3]> {
        let mut acc = [0f32; 3];
        let mut total = 0f32;
        for (w, lin) in weights.zip(&self.linear) {
            total += w;
            for (a, &l) in acc.iter_mut().zip(lin) {
                *a += w * l;
            }
        }
        (total > 0.).then(|| acc.map(|v| v / total))
    }

    fn mix(&self, weights: impl Iterator<Item = f32>) -> Rgb {
        self.mix_linear(weights)
            .map_or(self.theme.no_community(), |c| c.map(color::encode))
    }

    fn in_focus(&self, c: u16) -> bool {
        self.focus
            .is_none_or(|f| f.get(c as usize).copied().unwrap_or(false))
    }

    /// Share of `weights` on focused communities; 1 with no focus.
    fn focused_share(&self, weights: impl Iterator<Item = f32>) -> f32 {
        let Some(focus) = self.focus else { return 1. };
        let (mut on, mut all) = (0f32, 0f32);
        for (w, &f) in weights.zip(focus) {
            all += w;
            if f {
                on += w;
            }
        }
        if all > 0. {
            on / all
        } else {
            0.
        }
    }

    /// Fade `c` toward the dimmed colour by the unfocused share.
    fn dim(&self, c: Rgb, share: f32) -> Rgb {
        if share >= 1. {
            return c;
        }
        let dimmed = self.theme.dimmed();
        [0, 1, 2].map(|ch| {
            let d = dimmed[ch] as f32;
            (d + share * (c[ch] as f32 - d)).round() as u8
        })
    }

    fn row<'c>(&self, comm: &'c Communities, i: usize) -> &'c [u8] {
        &comm.prop[i * self.k()..(i + 1) * self.k()]
    }

    fn cell(&self, comm: &Communities, i: usize) -> Rgb {
        let c = self.cell_colour(comm, i);
        if self.focus.is_none() {
            return c;
        }
        let share = match self.layer {
            Layer::Soft => self.focused_share(self.row(comm, i).iter().map(|&q| q as f32)),
            _ => f32::from(u8::from(self.in_focus(comm.cluster[i]))),
        };
        self.dim(c, share)
    }

    /// [`Self::cell`] in linear light, for averaging. The unfocused soft mix
    /// stays linear instead of going to a byte and back.
    fn cell_linear(&self, comm: &Communities, i: usize) -> [f32; 3] {
        if self.layer == Layer::Soft && self.focus.is_none() {
            if let Some(c) = self.mix_linear(self.row(comm, i).iter().map(|&q| q as f32)) {
                return c;
            }
        }
        color::to_linear(self.cell(comm, i))
    }

    /// Whether cell `i` has a level to draw: on a gene map, a cell whose
    /// file never measured the gene has none.
    fn has_level(&self, comm: &Communities, i: usize) -> bool {
        self.layer != Layer::Gene || comm.cluster[i] != NO_CLUSTER
    }

    fn cell_colour(&self, comm: &Communities, i: usize) -> Rgb {
        match self.layer {
            Layer::Argmax => self.community(comm.cluster[i]),
            Layer::Soft => self.mix(self.row(comm, i).iter().map(|&q| q as f32)),
            Layer::Entropy => match comm.entropy.as_ref() {
                Some(h) => self.ramp.at_u8(h[i]),
                None => self.theme.no_community(),
            },
            Layer::Community(c) => self
                .ramp
                .at_u8(self.row(comm, i).get(c).copied().unwrap_or(0)),
            _ if !self.has_level(comm, i) => self.no_level,
            Layer::Gene => self.ramp.at_u8(self.row(comm, i)[0]),
        }
    }

    fn bin(&self, level: &PyramidLevel, b: usize) -> Rgb {
        let k = self.k();
        let sums = &level.prop[b * k..(b + 1) * k];
        let n = level.count[b] as f32;
        let c = match self.layer {
            Layer::Argmax => self.community(level.top[b]),
            Layer::Soft => self.mix(sums.iter().copied()),
            Layer::Entropy => self.ramp.at(level.entropy[b] / n),
            Layer::Community(c) => self.ramp.at(sums.get(c).map_or(0., |p| p / n)),
            // Over the cells with a level; none, and the bin has none.
            Layer::Gene => match n - level.absent[b] as f32 {
                m if m > 0. => self.ramp.at(sums[0] / m),
                _ => self.no_level,
            },
        };
        self.dim(c, self.focused_share(sums.iter().copied()))
    }
}

/// How a viewport is drawn; see the module docs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Points,
    Average,
    /// Pyramid level drawn.
    Bins(usize),
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Mode::Points => write!(f, "points"),
            Mode::Average => write!(f, "average"),
            Mode::Bins(l) => write!(f, "bins L{l}"),
        }
    }
}

/// `point` is [`Style::point`].
pub fn mode(scene: &Scene, vp: &Viewport, point: f32) -> Mode {
    if scene.spacing / vp.upp * point.max(1.) >= MIN_POINT_PX {
        Mode::Points
    } else if vp.upp <= scene.grid.bin {
        Mode::Average
    } else {
        let levels = &scene.pyramid.levels;
        Mode::Bins(
            levels
                .iter()
                .position(|l| l.bin >= vp.upp)
                .unwrap_or(levels.len() - 1),
        )
    }
}

/// `scene` in `palette`, a cell in no group in `no_group` when given, else
/// the theme's.
pub fn render(
    scene: &Scene,
    vp: &Viewport,
    style: &Style,
    palette: &[Rgb],
    no_group: Option<Rgb>,
) -> Frame {
    let colours = Colours {
        ramp: style.layer.ramp(style.theme),
        no_level: None,
        no_group,
    };
    render_on_ramp(scene, vp, style, palette, colours)
}

/// How a layer's values are coloured: its ramp, and the colour of a cell
/// without a value when not the theme's.
#[derive(Clone, Copy)]
pub struct Colours {
    pub ramp: &'static Ramp,
    pub no_level: Option<Rgb>,
    /// A cell in no group's colour, when not the theme's.
    pub no_group: Option<Rgb>,
}

/// [`render`] with the layer's values in `colours` in place of the layer's
/// own (a feature map's).
pub fn render_on_ramp(
    scene: &Scene,
    vp: &Viewport,
    style: &Style,
    palette: &[Rgb],
    colours: Colours,
) -> Frame {
    let mut paint = Paint::new(style, palette);
    paint.ramp = colours.ramp;
    paint.no_level = colours.no_level.unwrap_or(paint.no_level);
    paint.no_group = colours.no_group.unwrap_or(paint.no_group);
    let background = style.theme.background();
    let mut frame = Frame {
        w: vp.w,
        h: vp.h,
        rgba: vec![0u8; vp.w * vp.h * 4],
        background,
    };
    let spacing_px = scene.spacing / vp.upp;
    match mode(scene, vp, style.point) {
        Mode::Points => {
            let edges = scene
                .edges
                .zip(style.edges)
                .filter(|_| spacing_px >= MIN_EDGE_PX);
            // Smaller discs when edges show, so the lines between them read.
            let fill = if edges.is_some() { 0.28 } else { 0.45 };
            let radius = (fill * spacing_px * style.point).max(0.5);
            // Line offsets across its minor axis, for thickness.
            let width = ((0.06 * spacing_px).clamp(1., 3.) * style.look.edge_width)
                .round()
                .max(1.) as i64;
            let across: Vec<i64> = (0..width).map(|o| o - width / 2).collect();
            for_bands(
                &mut frame,
                background,
                || (),
                |_, canvas| {
                    if let Some((links, shown)) = edges {
                        draw_edges(canvas, scene, vp, &paint, links, shown, &across);
                    }
                    draw_points(canvas, scene, vp, &paint, radius);
                },
            );
        }
        Mode::Average => {
            // Half the expected cells per pixel counts as fully covered, so
            // sparse pixels at the tissue edge fade instead of speckling.
            let full = 0.5 / (spacing_px * spacing_px);
            for_bands(&mut frame, background, Vec::new, |acc, canvas| {
                draw_average(canvas, scene, vp, &paint, full, acc);
            });
        }
        Mode::Bins(l) => {
            let level = &scene.pyramid.levels[l];
            for_bands(
                &mut frame,
                background,
                || (),
                |_, canvas| {
                    draw_bins(canvas, scene, vp, &paint, level);
                },
            );
        }
    }
    frame
}

/// Split the frame into bands of rows, clear each to the background and
/// draw it in parallel. `init` makes per-thread scratch state, reused
/// across the bands that thread draws.
fn for_bands<T>(
    frame: &mut Frame,
    background: Rgb,
    init: impl Fn() -> T + Sync + Send,
    draw: impl Fn(&mut T, &mut Canvas) + Sync + Send,
) {
    let w = frame.w;
    frame
        .rgba
        .par_chunks_mut(BAND * w * 4)
        .enumerate()
        .for_each_init(init, |state, (band, buf)| {
            for px in buf.as_chunks_mut::<4>().0 {
                px.copy_from_slice(&[background[0], background[1], background[2], 255]);
            }
            let r0 = band * BAND;
            let r1 = r0 + buf.len() / (w * 4);
            draw(state, &mut Canvas { buf, w, r0, r1 });
        });
}

/// One band of the frame: rows `r0..r1`.
struct Canvas<'b> {
    buf: &'b mut [u8],
    w: usize,
    r0: usize,
    r1: usize,
}

impl Canvas<'_> {
    /// Byte offset of pixel `(x, y)`, if it lies in this band.
    fn at(&self, x: i64, y: i64) -> Option<usize> {
        let inside = x >= 0 && x < self.w as i64 && y >= self.r0 as i64 && y < self.r1 as i64;
        inside.then(|| ((y as usize - self.r0) * self.w + x as usize) * 4)
    }

    fn blend(&mut self, x: i64, y: i64, c: Rgb, alpha: f32) {
        if let Some(o) = self.at(x, y) {
            blend(&mut self.buf[o..o + 3], c, alpha);
        }
    }

    /// Grid bin columns and rows under this band, widened by `pad` world
    /// units on every side.
    fn bins(
        &self,
        grid: &Grid,
        vp: &Viewport,
        pad: f32,
    ) -> (RangeInclusive<usize>, RangeInclusive<usize>) {
        let (ix0, iy0) = grid.bin_of(vp.x0 - pad, vp.y0 + self.r0 as f32 * vp.upp - pad);
        let (ix1, iy1) = grid.bin_of(
            vp.x0 + vp.w as f32 * vp.upp + pad,
            vp.y0 + self.r1 as f32 * vp.upp + pad,
        );
        (ix0..=ix1, iy0..=iy1)
    }
}

/// Draw `c` over the RGB pixel `dst` with opacity `alpha`.
fn blend(dst: &mut [u8], c: Rgb, alpha: f32) {
    for (d, &s) in dst.iter_mut().zip(&c) {
        let v = *d as f32;
        *d = (v + alpha * (s as f32 - v)).round() as u8;
    }
}

fn draw_points(canvas: &mut Canvas, scene: &Scene, vp: &Viewport, paint: &Paint, radius: f32) {
    let (xs, ys) = canvas.bins(scene.grid, vp, radius * vp.upp);
    let reach = radius.ceil() as i64;
    let r2 = radius * radius;
    for iy in ys {
        for ix in xs.clone() {
            for &i in scene.grid.cells(ix, iy) {
                let i = i as usize;
                let (px, py) = vp.to_px(scene.geom.x[i], scene.geom.y[i]);
                if py + radius < canvas.r0 as f32 || py - radius >= canvas.r1 as f32 {
                    continue;
                }
                let c = paint.cell(scene.comm, i);
                let (cx, cy) = (px.floor() as i64, py.floor() as i64);
                for dy in -reach..=reach {
                    for dx in -reach..=reach {
                        let (ox, oy) = ((cx + dx) as f32 + 0.5 - px, (cy + dy) as f32 + 0.5 - py);
                        if ox * ox + oy * oy <= r2 {
                            canvas.blend(cx + dx, cy + dy, c, paint.look.point_alpha);
                        }
                    }
                }
            }
        }
    }
}

/// `acc` is per-thread scratch: linear RGB sums and a count per pixel of
/// the cells with a level, and a count of those without.
fn draw_average(
    canvas: &mut Canvas,
    scene: &Scene,
    vp: &Viewport,
    paint: &Paint,
    full: f32,
    acc: &mut Vec<[f32; 5]>,
) {
    let (w, r0, r1) = (canvas.w, canvas.r0, canvas.r1);
    acc.clear();
    acc.resize((r1 - r0) * w, [0.; 5]);
    let (xs, ys) = canvas.bins(scene.grid, vp, 0.);
    for iy in ys {
        for ix in xs.clone() {
            for &i in scene.grid.cells(ix, iy) {
                let i = i as usize;
                let (px, py) = vp.to_px(scene.geom.x[i], scene.geom.y[i]);
                let (px, py) = (px.floor(), py.floor());
                if px < 0. || px >= w as f32 || py < r0 as f32 || py >= r1 as f32 {
                    continue;
                }
                let a = &mut acc[(py as usize - r0) * w + px as usize];
                if !paint.has_level(scene.comm, i) {
                    a[4] += 1.;
                    continue;
                }
                let c = paint.cell_linear(scene.comm, i);
                for ch in 0..3 {
                    a[ch] += c[ch];
                }
                a[3] += 1.;
            }
        }
    }
    // A pixel's colour is its cells with a level; with none, it shows them
    // as having none. Every cell counts towards its cover.
    let none = paint.no_level;
    for (a, px) in acc.iter().zip(canvas.buf.as_chunks_mut::<4>().0) {
        let cover = ((a[3] + a[4]) / full).min(1.) * paint.look.point_alpha;
        if a[3] > 0. {
            let c = [0, 1, 2].map(|ch| color::encode(a[ch] / a[3]));
            blend(&mut px[..3], c, cover);
        } else if a[4] > 0. {
            blend(&mut px[..3], none, cover);
        }
    }
}

/// The links in view: by link community, or on a round's grouping in
/// their ends' group, those `shown` takes, links between two groups on top.
fn draw_edges(
    canvas: &mut Canvas,
    scene: &Scene,
    vp: &Viewport,
    paint: &Paint,
    links: &Links,
    shown: EdgesShown,
    across: &[i64],
) {
    let (edges, index) = (&*links.edges, &*links.index);
    // A wide line reaches past its ends' rows into neighbouring bands.
    let half = across.iter().map(|o| o.unsigned_abs()).max().unwrap_or(0) as f32 + 1.;
    let (xs, ys) = canvas.bins(scene.grid, vp, index.max_len + half * vp.upp);
    let (x, y) = (&scene.geom.x, &scene.geom.y);
    let ends = |e: usize| {
        (
            x[edges.a[e] as usize],
            y[edges.a[e] as usize],
            x[edges.b[e] as usize],
            y[edges.b[e] as usize],
        )
    };
    let mut on_top = Vec::new();
    for iy in ys {
        for ix in xs.clone() {
            for &e in index.edges(ix, iy) {
                let e = e as usize;
                let (ax, ay, bx, by) = ends(e);
                let (_, ay) = vp.to_px(ax, ay);
                let (_, by) = vp.to_px(bx, by);
                if ay.max(by) + half < canvas.r0 as f32 || ay.min(by) - half >= canvas.r1 as f32 {
                    continue;
                }
                if let Some(pair) = &links.pair {
                    // An lra pair: links in scope faint, the active on top.
                    if pair.in_scope[e] {
                        if pair.share[e] > 0. {
                            on_top.push(e);
                        } else {
                            let faint = paint.theme.text();
                            draw_line(canvas, vp, ends(e), (faint, faint), FAINT_LINK, across);
                        }
                    }
                    continue;
                }
                let colour = match &links.ends {
                    None => {
                        let c = edges.community[e];
                        paint.in_focus(c).then(|| paint.community(c))
                    }
                    // A link with an end in no group is neither kind.
                    Some(groups) => match groups[e] {
                        NO_CLUSTER => None,
                        HETEROTYPIC => {
                            // Shown when either end's group is focused.
                            let (a, b) = (edges.a[e] as usize, edges.b[e] as usize);
                            let focused = [a, b]
                                .iter()
                                .any(|&i| paint.in_focus(scene.comm.cluster[i]));
                            if shown.draws(true) && focused {
                                on_top.push(e);
                            }
                            None
                        }
                        g => (shown.draws(false) && paint.in_focus(g)).then(|| paint.community(g)),
                    },
                };
                if let Some(c) = colour {
                    draw_line(canvas, vp, ends(e), (c, c), LINE_ALPHA, across);
                }
            }
        }
    }
    if let Some(pair) = &links.pair {
        // From the sender's colour at its end to the exposed receptor-positive
        // receiver's at the other, more opaque the more of its exposure it
        // carries.
        // Several pairs together: each link in its pair's colour.
        let (sender, receiver) = (paint.community(0), paint.community(1));
        for e in on_top {
            let (ax, ay, bx, by) = ends(e);
            let line = if pair.a_sends[e] {
                (ax, ay, bx, by)
            } else {
                (bx, by, ax, ay)
            };
            let colours = match &pair.pair_of {
                Some(p) => {
                    let c = paint.community(p[e]);
                    (c, c)
                }
                None => (sender, receiver),
            };
            let share = pair.share[e].sqrt();
            let alpha = FAINT_LINK + (LINE_ALPHA - FAINT_LINK) * share;
            draw_line(canvas, vp, line, colours, alpha, across);
        }
        return;
    }
    let between = paint.look.heterotypic_on(paint.theme);
    for e in on_top {
        draw_line(canvas, vp, ends(e), (between, between), LINE_ALPHA, across);
    }
}

/// A link's opacity.
const LINE_ALPHA: f32 = 0.85;

/// An lra pair's links that carry none of its ligand to a responder.
const FAINT_LINK: f32 = 0.3;

/// The line between world points `(ax, ay)` and `(bx, by)`, from colour
/// `c.0` at the first to `c.1` at the second, `alpha` opaque, its
/// thickness `across` its minor axis.
fn draw_line(
    canvas: &mut Canvas,
    vp: &Viewport,
    (ax, ay, bx, by): (f32, f32, f32, f32),
    (c0, c1): (Rgb, Rgb),
    alpha: f32,
    across: &[i64],
) {
    let (ax, ay) = vp.to_px(ax, ay);
    let (bx, by) = vp.to_px(bx, by);
    let steps = (bx - ax).abs().max((by - ay).abs()).ceil().max(1.) as usize;
    let steep = (by - ay).abs() > (bx - ax).abs();
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let (px, py) = (ax + t * (bx - ax), ay + t * (by - ay));
        let (px, py) = (px.floor() as i64, py.floor() as i64);
        let c = if c0 == c1 {
            c0
        } else {
            [0, 1, 2].map(|ch| {
                let (from, to) = (c0[ch] as f32, c1[ch] as f32);
                (from + t * (to - from)).round() as u8
            })
        };
        for &o in across {
            let (qx, qy) = if steep { (px + o, py) } else { (px, py + o) };
            canvas.blend(qx, qy, c, alpha);
        }
    }
}

fn draw_bins(
    canvas: &mut Canvas,
    scene: &Scene,
    vp: &Viewport,
    paint: &Paint,
    level: &PyramidLevel,
) {
    let (ox, oy) = scene.grid.origin;
    let w = canvas.w;
    for (r, line) in canvas.buf.chunks_exact_mut(w * 4).enumerate() {
        let wy = vp.y0 + ((canvas.r0 + r) as f32 + 0.5) * vp.upp;
        let by = ((wy - oy) / level.bin).floor();
        if by < 0. || by >= level.ny as f32 {
            continue;
        }
        let by = by as usize;
        // Neighbouring pixels usually share a bin; colour each bin once.
        let mut last: Option<(usize, Rgb)> = None;
        for col in 0..w {
            let wx = vp.x0 + (col as f32 + 0.5) * vp.upp;
            let bx = ((wx - ox) / level.bin).floor();
            if bx < 0. || bx >= level.nx as f32 {
                continue;
            }
            let b = by * level.nx + bx as usize;
            let n = level.count[b];
            if n == 0 {
                continue;
            }
            let c = match last {
                Some((lb, c)) if lb == b => c,
                _ => {
                    let c = paint.bin(level, b);
                    last = Some((b, c));
                    c
                }
            };
            // Bins at the tissue edge hold few cells; they fade in up to
            // half the mean occupancy so the outline reads as an outline.
            let alpha = (n as f32 / level.full).min(1.) * paint.look.point_alpha;
            blend(&mut line[col * 4..col * 4 + 3], c, alpha);
        }
    }
}
