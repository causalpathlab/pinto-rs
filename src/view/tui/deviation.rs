//! Stage 2 (`pinto apply donor-deviation`) in the terminal, opened with
//! `--deviation` (or its `.donor_deviation.json` as the run): `d` and `D`
//! step its layers, `n` and `N` step the ranked genes on the gain map, `y`
//! steps the donor whose deviation the gain draws ([`crate::view::deviation`]).

use super::App;
use crate::view::deviation::{DeviationLayer, OnMap, Pick, RankBy};
use crate::view::gene::GeneMap;

/// Where there is no stage 2 to step through.
const NO_STAGE2: &str = "no stage 2: pinto view --deviation <its prefix>";

impl App<'_> {
    /// Stage 2 at `path`, on the tissue's cells, drawn as `args` asks.
    pub(super) fn open_deviation(&mut self, path: &str) {
        if self.open_stage2(path) {
            if let Some(pick) = crate::view::deviation::asked(self.args) {
                self.show_deviation(pick);
            }
        }
    }

    /// Open stage 2 at `path` in place of the one open; on failure, say why
    /// and keep none (so nothing is drawn from another). Whether it opened.
    fn open_stage2(&mut self, path: &str) -> bool {
        match OnMap::open(path, &self.tissue.geom) {
            Ok(on) => {
                self.deviation = Some(Box::new(on));
                true
            }
            Err(e) => {
                self.deviation = None;
                self.fail(format!("stage 2: {e}"));
                false
            }
        }
    }

    /// The stage-2 pick drawn, when the map is one.
    fn deviation_shown(&self) -> Option<&Pick> {
        self.gene.as_ref().and_then(GeneMap::stage2)
    }

    /// Draw `pick`, opening its stage 2 first when another is open.
    pub(super) fn show_deviation(&mut self, pick: Pick) {
        if self.laid_out.is_some() {
            self.status = "stage 2 draws on the tissue: u back to it".into();
            return;
        }
        let open = self
            .deviation
            .as_ref()
            .is_some_and(|on| on.path == pick.path);
        if !open && !self.open_stage2(&pick.path) {
            return;
        }
        let on = self.deviation.as_deref().expect("open");
        let (base, clip) = (self.base, self.clip);
        match on.map(&pick, clip, &base.grid, base.geom.n()) {
            Ok(map) => {
                self.status = deviation_status(on, &pick, &map.title(), self.args.rank_by);
                self.view = super::plots::View::Map;
                self.gene = Some(map);
            }
            Err(e) => self.fail(format!("stage 2: {e}")),
        }
        self.need_map = true;
        self.need_panel = true;
    }

    /// `d` (`by` 1) or `D` (−1): the next or previous stage-2 layer, the
    /// groups before the first and after the last. A gain draws the gene
    /// shown last, else the gene ranked first.
    pub(super) fn step_deviation_layer(&mut self, by: isize) {
        let Some(on) = self.deviation.as_deref() else {
            self.status = NO_STAGE2.into();
            return;
        };
        let shown = self.deviation_shown().cloned();
        let at = shown
            .as_ref()
            .and_then(|p| DeviationLayer::ALL.iter().position(|&l| l == p.layer));
        // the groups at n, the layers at 0..n
        let n = DeviationLayer::ALL.len() as isize;
        let next = (at.map_or(n, |i| i as isize) + by).rem_euclid(n + 1);
        if next == n {
            self.gene = None;
            self.status = "groups".into();
            self.need_map = true;
            self.need_panel = true;
            return;
        }
        let gene = shown.as_ref().and_then(|p| p.gene.clone()).or_else(|| {
            on.ranked(None, self.args.rank_by)
                .first()
                .map(|r| on.stage2.genes[r.gene].clone())
        });
        let donor = shown.as_ref().and_then(|p| p.donor.clone());
        let pick = Pick::new(
            &on.path,
            Some(DeviationLayer::ALL[next as usize]),
            gene.as_deref(),
            donor.as_deref(),
        );
        self.show_deviation(pick);
    }

    /// `n` (`by` 1) or `N` (−1): the gain of the next or previous ranked
    /// gene.
    pub(super) fn step_deviation_gene(&mut self, by: isize) {
        let Some(on) = self.deviation.as_deref() else {
            self.status = NO_STAGE2.into();
            return;
        };
        let ranked = on.ranked(None, self.args.rank_by);
        let n = ranked.len() as isize;
        if n == 0 {
            self.status = "stage 2 ranks no gene: none departs anywhere".into();
            return;
        }
        let shown = self.deviation_shown().cloned();
        let at = shown
            .as_ref()
            .filter(|p| p.layer.of_a_gene())
            .and_then(|p| p.gene.as_deref())
            .and_then(|g| on.stage2.gene(g).ok())
            .and_then(|g| ranked.iter().position(|r| r.gene == g));
        let next = match at {
            Some(i) => (i as isize + by).rem_euclid(n),
            None if by > 0 => 0,
            None => n - 1,
        };
        let gene = &on.stage2.genes[ranked[next as usize].gene];
        let donor = shown.as_ref().and_then(|p| p.donor.as_deref());
        let layer = shown
            .as_ref()
            .map(|p| p.layer)
            .filter(|l| l.of_a_gene())
            .unwrap_or(DeviationLayer::Gain);
        let pick = Pick::new(&on.path, Some(layer), Some(gene), donor);
        self.show_deviation(pick);
    }

    /// `y`: the gain drawn in the next donor at every pair's state, after
    /// the last each pair's own.
    pub(super) fn step_deviation_donor(&mut self) {
        let Some(pick) = self
            .deviation_shown()
            .filter(|p| p.layer.of_a_gene())
            .cloned()
        else {
            self.status = "y steps the donor of a gene's gain or z: n for one".into();
            return;
        };
        let Some(on) = self.deviation.as_deref() else {
            return;
        };
        let donors = &on.stage2.donors;
        let at = pick
            .donor
            .as_deref()
            .and_then(|d| donors.iter().position(|x| **x == *d));
        let donor = match at {
            None => donors.first().cloned(),
            Some(i) => donors.get(i + 1).cloned(),
        };
        self.show_deviation(Pick { donor, ..pick });
    }
}

/// The status line for `pick`: what is drawn, and for a gene's layer, where
/// its gene ranks by `by` and where it departs most (log gain and z).
fn deviation_status(on: &OnMap, pick: &Pick, title: &str, by: RankBy) -> String {
    let stage2 = &on.stage2;
    let ranked = on.ranked(None, by);
    let gene = pick.gene.as_deref().and_then(|g| stage2.gene(g).ok());
    let rank = gene.and_then(|g| ranked.iter().position(|r| r.gene == g));
    match (rank, gene) {
        (Some(i), _) => {
            let r = &ranked[i];
            format!(
                "{title} · #{} of {} by {}: log gain {:+.2}, z {:+.1} in donor {} in {} \
                 ({} pairs)  (n N genes, y donor, d D layers)",
                i + 1,
                ranked.len(),
                by.name(),
                r.gain.log_gain,
                r.gain.z,
                stage2.donors[r.donor],
                stage2.pairs.community_names[r.community],
                r.pairs,
            )
        }
        (None, Some(_)) => format!("{title} · not among the {} ranked", ranked.len()),
        (None, None) => format!("{title}  (d D layers, n N genes)"),
    }
}
