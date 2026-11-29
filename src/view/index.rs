//! Spatial index and summary pyramid.
//!
//! [`Grid`] buckets cells into square bins (CSR: offsets + cell ids), so a
//! viewport touches only the cells inside it. [`Pyramid`] summarizes those
//! bins at successively coarser 2×2 merges: when a screen pixel covers many
//! cells, the renderer reads one bin instead of every cell under it.

use super::data::{Communities, Edges, Rect, NO_CLUSTER};
use crate::util::common::*;
use std::sync::Arc;

/// Cells [`Grid::pitch`] measures, at most.
const PITCH_SAMPLE: usize = 2000;

/// Square bins over the world bounds, cells stored bin by bin.
pub struct Grid {
    pub origin: (f32, f32),
    /// Bin side, world units.
    pub bin: f32,
    pub nx: usize,
    pub ny: usize,
    cells: Csr,
}

impl Grid {
    /// Size bins for about `per_bin` cells each on average over `bounds`.
    pub fn build(x: &[f32], y: &[f32], bounds: Rect, per_bin: f32) -> Self {
        let n = x.len().max(1) as f32;
        let area = (bounds.width() * bounds.height()).max(f32::MIN_POSITIVE);
        let mut bin = (area * per_bin / n).sqrt();
        if !bin.is_finite() || bin <= 0. {
            bin = bounds.width().max(bounds.height()).max(1.);
        }
        let nx = ((bounds.width() / bin).floor() as usize + 1).max(1);
        let ny = ((bounds.height() / bin).floor() as usize + 1).max(1);

        let mut grid = Grid {
            origin: (bounds.x0, bounds.y0),
            bin,
            nx,
            ny,
            cells: Csr::default(),
        };

        let bins: Vec<u32> = x
            .iter()
            .zip(y)
            .map(|(&xi, &yi)| grid.bin_id(xi, yi))
            .collect();
        grid.cells = Csr::bucket(&bins, nx * ny);
        grid
    }

    /// Bin holding world point `(x, y)`, clamped to the grid.
    pub fn bin_of(&self, x: f32, y: f32) -> (usize, usize) {
        let ix = ((x - self.origin.0) / self.bin).floor().max(0.) as usize;
        let iy = ((y - self.origin.1) / self.bin).floor().max(0.) as usize;
        (ix.min(self.nx - 1), iy.min(self.ny - 1))
    }

    pub fn bin_id(&self, x: f32, y: f32) -> u32 {
        let (ix, iy) = self.bin_of(x, y);
        (iy * self.nx + ix) as u32
    }

    /// The cell nearest `at` within `radius`, if any. `x`, `y` are the
    /// coordinates the grid was built from.
    pub fn nearest(&self, x: &[f32], y: &[f32], at: (f32, f32), radius: f32) -> Option<usize> {
        let (ix0, iy0) = self.bin_of(at.0 - radius, at.1 - radius);
        let (ix1, iy1) = self.bin_of(at.0 + radius, at.1 + radius);
        self.nearest_in(x, y, at, (ix0, iy0, ix1, iy1), None)
            .filter(|&(d, _)| d <= radius)
            .map(|(_, i)| i)
    }

    /// The cell nearest `at` among the bins `ix0..=ix1` × `iy0..=iy1`,
    /// leaving out `except`, with its distance.
    fn nearest_in(
        &self,
        x: &[f32],
        y: &[f32],
        at: (f32, f32),
        (ix0, iy0, ix1, iy1): (usize, usize, usize, usize),
        except: Option<usize>,
    ) -> Option<(f32, usize)> {
        let mut best: Option<(f32, usize)> = None;
        for i in self.cells_in((ix0, iy0, ix1, iy1)) {
            let d = (x[i] - at.0).hypot(y[i] - at.1);
            if Some(i) != except && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, i));
            }
        }
        best
    }

    /// The cells of the bins `ix0..=ix1` × `iy0..=iy1`.
    fn cells_in(
        &self,
        (ix0, iy0, ix1, iy1): (usize, usize, usize, usize),
    ) -> impl Iterator<Item = usize> + '_ {
        (iy0..=iy1).flat_map(move |iy| {
            (ix0..=ix1).flat_map(move |ix| self.cells(ix, iy).iter().map(|&i| i as usize))
        })
    }

    /// The cells within `radius` of `at` (`at` among them when it is a
    /// cell). `x`, `y` are the coordinates the grid was built from.
    pub fn within<'a>(
        &'a self,
        (x, y): (&'a [f32], &'a [f32]),
        at: (f32, f32),
        radius: f32,
    ) -> impl Iterator<Item = usize> + 'a {
        let (ix0, iy0) = self.bin_of(at.0 - radius, at.1 - radius);
        let (ix1, iy1) = self.bin_of(at.0 + radius, at.1 + radius);
        let r2 = radius * radius;
        self.cells_in((ix0, iy0, ix1, iy1)).filter(move |&i| {
            let (dx, dy) = (x[i] - at.0, y[i] - at.1);
            dx * dx + dy * dy <= r2
        })
    }

    /// The cells' pitch: the median distance from a cell to its nearest
    /// other, over up to [`PITCH_SAMPLE`] cells spread through the data;
    /// `None` with fewer than two cells.
    pub fn pitch(&self, x: &[f32], y: &[f32]) -> Option<f32> {
        let n = x.len();
        if n < 2 {
            return None;
        }
        let step = n.div_ceil(PITCH_SAMPLE);
        let mut d: Vec<f32> = (0..n)
            .step_by(step)
            .filter_map(|i| self.nearest_other(x, y, i))
            .collect();
        let mid = d.len().checked_sub(1)? / 2;
        Some(*d.select_nth_unstable_by(mid, f32::total_cmp).1)
    }

    /// The distance from cell `i` to its nearest other cell: the bins
    /// around it, ring by ring, until a nearer cell can lie no further out
    /// or the whole grid has been searched.
    fn nearest_other(&self, x: &[f32], y: &[f32], i: usize) -> Option<f32> {
        let (cx, cy) = self.bin_of(x[i], y[i]);
        let mut ring = 1;
        loop {
            let (ix0, iy0) = (cx.saturating_sub(ring), cy.saturating_sub(ring));
            let (ix1, iy1) = ((cx + ring).min(self.nx - 1), (cy + ring).min(self.ny - 1));
            let best = self.nearest_in(x, y, (x[i], y[i]), (ix0, iy0, ix1, iy1), Some(i));
            let whole = ix0 == 0 && iy0 == 0 && ix1 == self.nx - 1 && iy1 == self.ny - 1;
            // Cells beyond this ring are at least `ring` bins away.
            match best {
                Some((d, _)) if whole || d <= ring as f32 * self.bin => return Some(d),
                None if whole => return None,
                _ => ring += 1,
            }
        }
    }

    /// Bins holding at least one cell.
    pub fn occupied_bins(&self) -> usize {
        self.cells.start.windows(2).filter(|w| w[1] > w[0]).count()
    }

    /// Cells in bin `(ix, iy)`.
    pub fn cells(&self, ix: usize, iy: usize) -> &[u32] {
        self.cells.get(iy * self.nx + ix)
    }
}

/// Items grouped by bin: bin `b` holds `ids[start[b]..start[b + 1]]`.
#[derive(Default)]
struct Csr {
    start: Vec<u32>,
    ids: Vec<u32>,
}

impl Csr {
    /// Counting sort of item `i` into bin `bins[i]`.
    fn bucket(bins: &[u32], n_bins: usize) -> Self {
        let mut start = vec![0u32; n_bins + 1];
        for &b in bins {
            start[b as usize + 1] += 1;
        }
        for i in 0..n_bins {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut ids = vec![0u32; bins.len()];
        for (i, &b) in bins.iter().enumerate() {
            let slot = &mut fill[b as usize];
            ids[*slot as usize] = i as u32;
            *slot += 1;
        }
        Csr { start, ids }
    }

    fn get(&self, b: usize) -> &[u32] {
        &self.ids[self.start[b] as usize..self.start[b + 1] as usize]
    }
}

/// Edges bucketed by the grid bin of their first endpoint. A view reads the
/// bins it covers, widened by `max_len`, the longest edge.
pub struct EdgeIndex {
    nx: usize,
    edges: Csr,
    pub max_len: f32,
}

impl EdgeIndex {
    pub fn build(grid: &Grid, x: &[f32], y: &[f32], edges: &Edges) -> Self {
        let bins: Vec<u32> = edges
            .a
            .iter()
            .map(|&a| grid.bin_id(x[a as usize], y[a as usize]))
            .collect();
        let csr = Csr::bucket(&bins, grid.nx * grid.ny);
        let max_len = edges
            .a
            .iter()
            .zip(&edges.b)
            .map(|(&a, &b)| {
                let (a, b) = (a as usize, b as usize);
                (x[a] - x[b]).hypot(y[a] - y[b])
            })
            .fold(0f32, f32::max);
        EdgeIndex {
            nx: grid.nx,
            edges: csr,
            max_len,
        }
    }

    /// Edges whose first endpoint is in bin `(ix, iy)`.
    pub fn edges(&self, ix: usize, iy: usize) -> &[u32] {
        self.edges.get(iy * self.nx + ix)
    }
}

/// One pyramid level: `nx × ny` bins of side `bin`.
pub struct PyramidLevel {
    pub nx: usize,
    pub ny: usize,
    pub bin: f32,
    pub count: Vec<u32>,
    /// Cells with no community ([`NO_CLUSTER`]) among `count`: on a gene
    /// map, the cells whose file never measured the gene.
    pub absent: Vec<u32>,
    /// Summed propensity, `nx·ny × k`.
    pub prop: Vec<f32>,
    /// Summed normalized entropy (0 when the level has none).
    pub entropy: Vec<f32>,
    /// Community with the largest summed propensity, [`NO_CLUSTER`] if empty.
    pub top: Vec<u16>,
    /// Half the mean cell count of occupied bins: the count at which a bin
    /// is drawn fully opaque.
    pub full: f32,
}

impl PyramidLevel {
    fn empty(nx: usize, ny: usize, bin: f32, k: usize) -> Self {
        let nb = nx * ny;
        PyramidLevel {
            nx,
            ny,
            bin,
            count: vec![0; nb],
            absent: vec![0; nb],
            prop: vec![0.; nb * k],
            entropy: vec![0.; nb],
            top: vec![NO_CLUSTER; nb],
            full: 1.,
        }
    }

    /// Fill the per-bin summaries derived from the sums.
    fn finish(&mut self, k: usize) {
        let prop = &self.prop;
        self.top.par_iter_mut().enumerate().for_each(|(b, top)| {
            *top = argmax(&prop[b * k..(b + 1) * k]);
        });
        let (filled, total) = self
            .count
            .iter()
            .filter(|&&c| c > 0)
            .fold((0usize, 0u64), |(n, s), &c| (n + 1, s + c as u64));
        self.full = 0.5 * total as f32 / filled.max(1) as f32;
    }

    pub fn bytes(&self) -> usize {
        self.count.len() * 4
            + self.absent.len() * 4
            + self.prop.len() * 4
            + self.entropy.len() * 4
            + self.top.len() * 2
    }
}

fn argmax(v: &[f32]) -> u16 {
    let mut best = NO_CLUSTER;
    let mut best_v = 0f32;
    for (c, &p) in v.iter().enumerate() {
        if p > best_v {
            best_v = p;
            best = c as u16;
        }
    }
    best
}

/// Level 0 is the [`Grid`] itself; each next level merges 2×2 bins, down
/// to a single bin.
pub struct Pyramid {
    pub levels: Vec<PyramidLevel>,
}

impl Pyramid {
    pub fn build(grid: &Grid, comm: &Communities) -> Self {
        let k = comm.k;
        let mut base = PyramidLevel::empty(grid.nx, grid.ny, grid.bin, k);
        let nx = grid.nx;

        base.prop
            .par_chunks_mut(k.max(1))
            .zip(base.count.par_iter_mut())
            .zip(base.absent.par_iter_mut())
            .zip(base.entropy.par_iter_mut())
            .enumerate()
            .for_each(|(b, (((prop, count), absent), ent))| {
                let cells = grid.cells(b % nx, b / nx);
                *count = cells.len() as u32;
                for &i in cells {
                    let i = i as usize;
                    *absent += u32::from(comm.cluster[i] == NO_CLUSTER);
                    let row = &comm.prop[i * k..(i + 1) * k];
                    for (acc, &q) in prop.iter_mut().zip(row) {
                        *acc += q as f32 / 255.;
                    }
                    if let Some(h) = comm.entropy.as_ref() {
                        *ent += h[i] as f32 / 255.;
                    }
                }
            });
        base.finish(k);

        let mut levels = vec![base];
        loop {
            let prev = levels.last().expect("non-empty");
            if prev.nx == 1 && prev.ny == 1 {
                break;
            }
            let next = coarsen(prev, k);
            levels.push(next);
        }
        Pyramid { levels }
    }

    pub fn bytes(&self) -> usize {
        self.levels.iter().map(PyramidLevel::bytes).sum()
    }
}

fn coarsen(prev: &PyramidLevel, k: usize) -> PyramidLevel {
    let nx = prev.nx.div_ceil(2);
    let ny = prev.ny.div_ceil(2);
    let mut next = PyramidLevel::empty(nx, ny, prev.bin * 2., k);

    next.prop
        .par_chunks_mut(k.max(1))
        .zip(next.count.par_iter_mut())
        .zip(next.absent.par_iter_mut())
        .zip(next.entropy.par_iter_mut())
        .enumerate()
        .for_each(|(b, (((prop, count), absent), ent))| {
            let (bx, by) = (b % nx, b / nx);
            for (cx, cy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (px, py) = (2 * bx + cx, 2 * by + cy);
                if px >= prev.nx || py >= prev.ny {
                    continue;
                }
                let pb = py * prev.nx + px;
                *count += prev.count[pb];
                *absent += prev.absent[pb];
                *ent += prev.entropy[pb];
                for (acc, &p) in prop.iter_mut().zip(&prev.prop[pb * k..(pb + 1) * k]) {
                    *acc += p;
                }
            }
        });
    next.finish(k);
    next
}

/// In [`Links::ends`], a link whose two ends are in different groups of a
/// lupin round (heterotypic, for cell types).
pub const HETEROTYPIC: u16 = u16::MAX - 1;

/// A level's links as drawn: its link-community edges and their index,
/// read once and shared by the level and the round's groupings made from
/// it, and, on a grouping, each link's group by its ends.
#[derive(Clone)]
pub struct Links {
    pub edges: Arc<Edges>,
    pub index: Arc<EdgeIndex>,
    /// On a round's grouping, per link: its ends' group when they share
    /// one (isotypic), [`HETEROTYPIC`] between two, [`NO_CLUSTER`] with an
    /// end in none. `None` draws the links by link community.
    pub ends: Option<Vec<u16>>,
    /// On a grouping, its isotypic and heterotypic links on the tissue.
    pub kinds: (usize, usize),
    /// On an lra pair's map, what each link carries; `None` elsewhere.
    pub pair: Option<Arc<PairLinks>>,
}

/// An lra pair on the links: each link drawn faint when its ends are
/// contacts the pair's exposure is summed over (the table's link
/// community's, or every contact), and bright, from its sending end to its
/// receiving end, by the share of an exposed receptor-competent receiver's
/// exposure it carries. Links outside are not drawn.
pub struct PairLinks {
    pub in_scope: Vec<bool>,
    /// The larger of the two directions' shares, in [0, 1].
    pub share: Vec<f32>,
    /// Whether the link's `a` end is the sender of that share.
    pub a_sends: Vec<bool>,
    /// Links in scope, and those carrying a share.
    pub counts: (usize, usize),
    /// With several pairs drawn together, the pair (its colour in the
    /// grouping) whose share each link carries: the largest.
    pub pair_of: Option<Vec<u16>>,
}

impl Links {
    /// These links on a grouping of `cluster` per cell.
    pub fn by_ends(&self, cluster: &[u16]) -> Links {
        let ends = self
            .edges
            .a
            .iter()
            .zip(&self.edges.b)
            .map(
                |(&a, &b)| match (cluster[a as usize], cluster[b as usize]) {
                    (NO_CLUSTER, _) | (_, NO_CLUSTER) => NO_CLUSTER,
                    (ca, cb) if ca == cb => ca,
                    _ => HETEROTYPIC,
                },
            )
            .collect();
        let mut links = Links {
            edges: self.edges.clone(),
            index: self.index.clone(),
            ends: Some(ends),
            kinds: (0, 0),
            pair: None,
        };
        links.kinds = links.ends_count(|_| true).expect("by ends");
        links
    }

    /// On a grouping, the links `keep` takes (by position) within one group
    /// (isotypic) and between two (heterotypic).
    pub fn ends_count(&self, keep: impl Fn(usize) -> bool) -> Option<(usize, usize)> {
        let ends = self.ends.as_ref()?;
        let (mut iso, mut hetero) = (0, 0);
        for (e, &g) in ends.iter().enumerate() {
            match g {
                NO_CLUSTER => {}
                _ if !keep(e) => {}
                HETEROTYPIC => hetero += 1,
                _ => iso += 1,
            }
        }
        Some((iso, hetero))
    }
}
