//! Several lra pairs on the map at once: the marked pairs of a table, each
//! receiver in the colour of the pair it is most exposed to, and each link
//! in the colour of the pair it carries most.
//!
//! Pairs differ in how much ligand reaches a receiver, so exposures are
//! compared by quantile: a receiver's exposure to a pair is the share of
//! the table's receivers exposed no more to it. A responder (exposed and
//! receptor-competent) takes the pair, among those it responds to, at
//! whose quantile it stands highest. A link weighs, for each pair, its
//! share of a responder's exposure ([`PairMap::share`]) by that
//! responder's quantile, in the larger direction, and takes the pair it
//! weighs most for (the first, on a tie). Nothing is called: every number
//! is continuous.

use super::on_map::{in_scope_cells, walk_links, Carried, Receivers};
use crate::lr_activity::ligand_effect::frame::PairMap;
use crate::lr_activity::ligand_effect::output::PairRow;
use crate::view::args::EdgesShown;
use crate::view::color::{Rgb, Theme};
use crate::view::data::{Communities, NO_CLUSTER};
use crate::view::index::{Links, PairLinks};
use crate::view::render::{Layer, Style};
use crate::view::{Base, FigureLook, Level};

/// The most pairs drawn together: past it their colours no longer tell
/// them apart.
pub const MOST_PAIRS: usize = 10;

/// One pair as read for drawing together: its name and threshold, its map
/// and each receiver row's exposure quantile.
struct PairRead {
    name: String,
    threshold: u64,
    map: PairMap,
    quantile: Vec<f32>,
}

impl PairRead {
    /// `row` on `rx`, or as read before in `kept`.
    fn of(row: &PairRow, rx: &Receivers, kept: &mut Vec<PairRead>) -> anyhow::Result<Self> {
        let (name, threshold) = (row.name(), row.threshold.to_bits());
        if let Some(at) = kept
            .iter()
            .position(|p| p.name == name && p.threshold == threshold)
        {
            return Ok(kept.swap_remove(at));
        }
        let given = row.threshold.is_finite().then_some(row.threshold);
        let map = rx.frame.pair(&row.ligand, &row.receptor, given)?;
        let quantile = exposure_quantile(&map);
        Ok(PairRead {
            name,
            threshold,
            map,
            quantile,
        })
    }
}

/// Several pairs drawn on the map at once.
pub struct Together {
    pairs: Vec<PairRead>,
    /// Receivers by the pair they are most exposed to among those they
    /// respond to; with the level's links, each in its pair's colour.
    pub classes: Level,
    /// Links each pair carries most.
    links_led: Vec<usize>,
}

impl Together {
    /// `rows` (two to [`MOST_PAIRS`]) on `rx`, drawn on `base`'s cells with
    /// the links of `level`; pairs read for `before` (on the same
    /// receivers) are not read again.
    pub fn new(
        base: &Base,
        rx: &Receivers,
        rows: &[PairRow],
        level: usize,
        before: Option<Together>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            rows.len() >= 2,
            "{} pair(s) marked: mark two or more to draw together (one is drawn alone)",
            rows.len()
        );
        anyhow::ensure!(
            rows.len() <= MOST_PAIRS,
            "{} pairs marked: at most {MOST_PAIRS} are drawn together, as their colours \
             no longer tell more apart",
            rows.len()
        );
        let mut kept = before.map(|t| t.pairs).unwrap_or_default();
        let pairs = rows
            .iter()
            .map(|r| PairRead::of(r, rx, &mut kept))
            .collect::<anyhow::Result<Vec<_>>>()?;
        // the table's scope is the same for every pair
        let mut group = vec![NO_CLUSTER; base.geom.n()];
        for (r, i) in in_scope_cells(rx, &pairs[0].map) {
            group[i] = most_exposed(&pairs, r).map_or(NO_CLUSTER, |p| p as u16);
        }
        let names: Vec<Box<str>> = pairs.iter().map(|p| p.name.as_str().into()).collect();
        let comm = Communities::from_groups("lra pairs", group, names);
        let mut classes = base.grouping(level, comm, None);
        classes.palette = base.theme().palette(pairs.len());
        let mut together = Together {
            links_led: vec![0; pairs.len()],
            pairs,
            classes,
        };
        together.relevel(base, rx, level)?;
        Ok(together)
    }

    /// The pairs' names, in the table's order.
    pub fn names(&self) -> Vec<&str> {
        self.pairs.iter().map(|p| p.name.as_str()).collect()
    }

    /// The level whose links it carries.
    pub fn level(&self) -> usize {
        self.classes.index
    }

    /// The same pairs with the links of `level`; the receivers' grouping
    /// stays.
    pub(super) fn relevel(
        &mut self,
        base: &Base,
        rx: &Receivers,
        level: usize,
    ) -> anyhow::Result<()> {
        self.classes.index = level;
        self.classes.edges = None;
        self.links_led = vec![0; self.pairs.len()];
        if base.run.levels[level].link_community.is_some() {
            let links = base.links(level)?;
            let pair = self.led_links(&links, rx);
            self.classes.edges = Some(Links {
                pair: Some(pair.into()),
                ..links
            });
        }
        Ok(())
    }

    /// Each link in scope with the pair it weighs most for, from that
    /// pair's sending end, its share for the opacity; the links each pair
    /// carries most counted.
    pub(in crate::view) fn led_links(&mut self, links: &Links, rx: &Receivers) -> PairLinks {
        let pairs = &self.pairs;
        let carry = |a: usize, b: usize| {
            let mut best = (0., 0f32, true, 0u16);
            for (p, read) in pairs.iter().enumerate() {
                for (from, to, a_sends) in [(a, b, true), (b, a, false)] {
                    let share = read.map.share(from, to);
                    let weight = share * f64::from(read.quantile[to]);
                    if weight > best.0 {
                        best = (weight, share as f32, a_sends, p as u16);
                    }
                }
            }
            Some(Carried {
                share: best.1,
                a_sends: best.2,
                pair: best.3,
            })
        };
        let (mut out, pair_of) = walk_links(links, rx, carry);
        self.links_led = vec![0; pairs.len()];
        for (e, &p) in pair_of.iter().enumerate() {
            if out.in_scope[e] && out.share[e] > 0. {
                self.links_led[p as usize] += 1;
            }
        }
        out.pair_of = Some(pair_of);
        out
    }

    /// The level and style that draw it on `base`, its links with `edges`
    /// (where the level has them).
    pub fn drawn(
        &self,
        base: &Base,
        edges: bool,
        point: f32,
        look: FigureLook,
    ) -> (&Level, Style<'static>) {
        let style = Style {
            layer: Layer::Argmax,
            edges: (edges && self.classes.edges.is_some()).then_some(EdgesShown::All),
            focus: None,
            theme: base.theme(),
            point,
            look,
        };
        (&self.classes, style)
    }

    /// Recolour for `theme`.
    pub fn retheme(&mut self, theme: Theme) {
        self.classes.palette = theme.palette(self.pairs.len());
    }

    /// Each pair with its colour, the responders most exposed to it, and
    /// the links it carries most.
    pub fn legend(&self) -> Vec<(String, Rgb, usize, usize)> {
        let comm = &self.classes.comm;
        (0..self.pairs.len())
            .map(|p| {
                let colour = self.classes.palette[p];
                (comm.name(p), colour, comm.sizes[p], self.links_led[p])
            })
            .collect()
    }
}

/// The pair row `r` responds to at the highest exposure quantile (the first,
/// on a tie); `None` when it responds to none.
fn most_exposed(pairs: &[PairRead], r: usize) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (p, read) in pairs.iter().enumerate() {
        let responds = read.map.exposed[r] && read.map.competent[r];
        if responds && best.is_none_or(|(_, q)| read.quantile[r] > q) {
            best = Some((p, read.quantile[r]));
        }
    }
    best.map(|(p, _)| p)
}

/// Each row's exposure quantile among the rows in `map`'s scope: the share
/// of them exposed no more; 0 out of scope.
fn exposure_quantile(map: &PairMap) -> Vec<f32> {
    let mut sorted: Vec<f64> = (0..map.n())
        .filter(|&r| map.in_scope(r))
        .map(|r| map.exposure[r])
        .collect();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len().max(1) as f32;
    (0..map.n())
        .map(|r| {
            if !map.in_scope(r) {
                return 0.;
            }
            let e = map.exposure[r];
            sorted.partition_point(|&x| x <= e) as f32 / n
        })
        .collect()
}
