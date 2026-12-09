//! Each cell's nearest cells within its section, as the field methods'
//! originals read them: exact, with ties broken by row (R's `order`).

use std::collections::{BTreeMap, HashMap};

/// The cells of each group (section) of `group`, in row order.
pub(super) fn by_group(group: &[u32]) -> Vec<Vec<usize>> {
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, &g) in group.iter().enumerate() {
        groups.entry(g).or_default().push(i);
    }
    groups.into_values().collect()
}

/// A uniform grid over a section's cells, for their nearest cells.
pub(super) struct Grid {
    h: f64,
    origin: (f64, f64),
    cells: HashMap<(i64, i64), Vec<usize>>,
    extent: i64,
}

impl Grid {
    /// The grid over the cells `members` of `points`.
    pub(super) fn new(points: &[(f64, f64)], members: &[usize]) -> Self {
        let (origin, h) = corner_and_spacing(points, members);
        let mut cells: HashMap<(i64, i64), Vec<usize>> = Default::default();
        let mut extent = 0;
        for &i in members {
            let key = Self::key_of(points[i], origin, h);
            extent = extent.max(key.0).max(key.1);
            cells.entry(key).or_default().push(i);
        }
        Self {
            h,
            origin,
            cells,
            extent,
        }
    }

    fn key_of(p: (f64, f64), origin: (f64, f64), h: f64) -> (i64, i64) {
        (
            ((p.0 - origin.0) / h).floor() as i64,
            ((p.1 - origin.1) / h).floor() as i64,
        )
    }

    /// The `k` cells nearest cell `a` (`a` itself among them, first), with
    /// their squared distances, nearest first; only those within squared
    /// distance `reach` when given. Rings of grid cells are read outwards
    /// until `k` cells lie within the radius a ring guarantees (every cell
    /// within `r h` of `a` lies within ring `r`), or that radius passes
    /// `reach`.
    pub(super) fn nearest(
        &self,
        points: &[(f64, f64)],
        a: usize,
        k: usize,
        reach: Option<f64>,
    ) -> Vec<(usize, f64)> {
        let p = points[a];
        let (cx, cy) = Self::key_of(p, self.origin, self.h);
        let mut found: Vec<(usize, f64)> = Vec::new();
        let d2 = |i: usize| {
            let (dx, dy) = (points[i].0 - p.0, points[i].1 - p.1);
            dx * dx + dy * dy
        };
        let mut r: i64 = 0;
        loop {
            // ring r's border: its top and bottom rows, then its sides
            let mut read = |x: i64, y: i64| {
                if let Some(c) = self.cells.get(&(x, y)) {
                    found.extend(c.iter().map(|&i| (i, d2(i))));
                }
            };
            if r == 0 {
                read(cx, cy);
            } else {
                for x in cx - r..=cx + r {
                    read(x, cy - r);
                    read(x, cy + r);
                }
                for y in cy - r + 1..cy + r {
                    read(cx - r, y);
                    read(cx + r, y);
                }
            }
            let covered = (r as f64 * self.h).powi(2);
            let within = found.iter().filter(|&&(_, d)| d <= covered).count();
            let everything = r > self.extent + cx.abs() + cy.abs() + 1;
            if within >= k || everything || reach.is_some_and(|x| covered >= x) {
                break;
            }
            r += 1;
        }
        if let Some(x) = reach {
            found.retain(|&(_, d)| d <= x);
        }
        // the cell itself first, then by distance (ties by row)
        found.sort_by(|x, y| {
            (x.0 != a)
                .cmp(&(y.0 != a))
                .then(x.1.total_cmp(&y.1))
                .then(x.0.cmp(&y.0))
        });
        found.truncate(k);
        found
    }
}

/// Rows of items packed end to end (a sparse matrix's rows), one array
/// and its row offsets in place of a vector per row: what the cached
/// weights and neighbourhoods are held as.
pub(super) struct Rows<T> {
    start: Vec<usize>,
    items: Vec<T>,
}

impl<T> Rows<T> {
    pub fn pack(rows: Vec<Vec<T>>) -> Self {
        let mut start = Vec::with_capacity(rows.len() + 1);
        start.push(0);
        let mut items = Vec::with_capacity(rows.iter().map(Vec::len).sum());
        for r in rows {
            items.extend(r);
            start.push(items.len());
        }
        Self { start, items }
    }

    /// How many rows.
    pub fn n(&self) -> usize {
        self.start.len() - 1
    }

    pub fn row(&self, a: usize) -> &[T] {
        &self.items[self.start[a]..self.start[a + 1]]
    }

    pub fn iter(&self) -> impl Iterator<Item = &[T]> {
        (0..self.n()).map(|a| self.row(a))
    }

    /// The bytes it holds.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.start[..]) + std::mem::size_of_val(&self.items[..])
    }
}

/// The cells' lower corner, and a grid spacing about a cell's width: the
/// side of their bounding box over the square root of their number. Any
/// positive spacing gives the same neighbours; one about a cell's width
/// keeps both the rings read and the cells per grid cell few, whatever the
/// kernel's length.
fn corner_and_spacing(points: &[(f64, f64)], members: &[usize]) -> ((f64, f64), f64) {
    let (mut lo, mut hi) = (
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for &i in members {
        lo = (lo.0.min(points[i].0), lo.1.min(points[i].1));
        hi = (hi.0.max(points[i].0), hi.1.max(points[i].1));
    }
    let side = (hi.0 - lo.0).max(hi.1 - lo.1);
    let h = side / (members.len() as f64).sqrt();
    (lo, if h > 0.0 && h.is_finite() { h } else { 1.0 })
}

#[cfg(test)]
mod tests {
    use super::Grid;

    /// The grid's nearest cells are those of sorting every cell by
    /// distance (ties by row, the cell itself first), at any k and reach,
    /// on scattered points of uneven density.
    #[test]
    fn the_grid_finds_the_cells_a_full_sort_finds() {
        let points: Vec<(f64, f64)> = (0..400u64)
            .map(|i| {
                let u = ((i * 2_654_435_761) % 1000) as f64 / 1000.0;
                let v = ((i * 40_503 + 17) % 997) as f64 / 997.0;
                (u * u * 50.0, v * 30.0)
            })
            .collect();
        let members: Vec<usize> = (0..points.len()).collect();
        let grid = Grid::new(&points, &members);
        let d2 = |a: usize, b: usize| {
            let (dx, dy) = (points[a].0 - points[b].0, points[a].1 - points[b].1);
            dx * dx + dy * dy
        };
        for (k, reach) in [
            (1, None),
            (5, None),
            (40, None),
            (186, Some(9.0)),
            (400, None),
        ] {
            for a in (0..points.len()).step_by(7) {
                let mut want: Vec<(usize, f64)> = members.iter().map(|&b| (b, d2(a, b))).collect();
                if let Some(x) = reach {
                    want.retain(|&(_, d)| d <= x);
                }
                want.sort_by(|x, y| {
                    (x.0 != a)
                        .cmp(&(y.0 != a))
                        .then(x.1.total_cmp(&y.1))
                        .then(x.0.cmp(&y.0))
                });
                want.truncate(k);
                assert_eq!(grid.nearest(&points, a, k, reach), want, "cell {a}, k {k}");
            }
        }
    }
}
