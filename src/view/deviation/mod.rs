//! Stage 2 (`pinto apply donor-deviation`) on the run's map. Stage 2 reads
//! out cell pairs; a cell is drawn with the mean of the pairs it is an end
//! of. Every layer is a continuous statistic as stage 2 wrote it or as its
//! tables give it; nothing is cut, faded or hidden by a threshold.
//!
//! - **donor share** (stage 1): the share of a pair's stage-1 community
//!   held by the pair's own donor; 1 where only one donor has the
//!   community.
//! - **positive gain**: the pair's log gains summed over the genes where
//!   they are positive, `Σ_g max(0, log_gain(g, pair))`: how much the
//!   pair's donor raises at its state over its matched other-donor pairs.
//! - **gain** (`--gene`): one gene's log gain in the pair's own donor, or
//!   in `--donor`'s at every pair's state ("if this were donor D"), on the
//!   diverging ramp.
//! - **gain z**: that gain over its section-jackknife standard error.
//! - **matched distance**: the mean (or nearest) distance to the pair's
//!   matched other-donor pairs in the stage-1 embedding: large where no
//!   other donor has the pair's state.
//!
//! Genes are ranked ([`ranking`]) by what the reader picks ([`RankBy`]).

mod cli;
mod ranking;
mod tables;

pub(crate) use cli::{asked, opened_from_record, print_summary, sections_note};
pub(crate) use ranking::{donor_community_states, rank_genes, DonorState, RankBy, Ranked};
pub(crate) use tables::{stage1_run_of, DonorDeviation, RECORD_SUFFIX};

use super::data::Geometry;
use super::gene::{top_of, GeneMap, Scale};
use super::index::Grid;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Genes a ranking holds.
pub const RANKED: usize = 100;

/// What of stage 2 colours the cells.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum DeviationLayer {
    /// Stage 1: the share of the pair's community held by its donor.
    DonorShare,
    /// Stage 2: the pair's positive log gains summed over the genes.
    PositiveGain,
    /// Stage 2: one gene's log gain (`--gene`).
    Gain,
    /// Stage 2: that log gain over its section-jackknife standard error.
    GainZ,
    /// The mean distance to the pair's matched other-donor pairs.
    MatchedDistance,
    /// The distance to the nearest of them.
    NearestMatchedDistance,
}

impl DeviationLayer {
    pub const ALL: [DeviationLayer; 6] = [
        DeviationLayer::DonorShare,
        DeviationLayer::PositiveGain,
        DeviationLayer::Gain,
        DeviationLayer::GainZ,
        DeviationLayer::MatchedDistance,
        DeviationLayer::NearestMatchedDistance,
    ];

    /// Whether it draws one gene (`--gene`, `--donor`).
    pub fn of_a_gene(self) -> bool {
        matches!(self, DeviationLayer::Gain | DeviationLayer::GainZ)
    }

    /// What its ramp measures, `gene` and `donor` for a gene's layer.
    pub fn title(self, gene: Option<&str>, donor: Option<&str>) -> String {
        let of = || {
            format!(
                "{} in {}",
                gene.unwrap_or("?"),
                donor.map_or_else(|| "its own donor".to_string(), |d| format!("donor {d}")),
            )
        };
        match self {
            DeviationLayer::DonorShare => "share of its stage-1 community held by its donor".into(),
            DeviationLayer::PositiveGain => "Σ positive log gain over the genes".into(),
            DeviationLayer::Gain => format!("log gain of {}", of()),
            DeviationLayer::GainZ => format!("jackknife z of the log gain of {}", of()),
            DeviationLayer::MatchedDistance => "mean distance to matched other-donor pairs".into(),
            DeviationLayer::NearestMatchedDistance => {
                "distance to the nearest matched other-donor pair".into()
            }
        }
    }

    /// Its name as `--deviation-layer` takes it.
    pub fn name(self) -> String {
        crate::util::cli::value_name(&self)
    }
}

/// What stage 2 shows: stage 2 itself (its prefix or settings record, as
/// given), the layer, and a gene layer's gene and donor.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Pick {
    pub path: String,
    pub layer: DeviationLayer,
    #[serde(default)]
    pub gene: Option<Box<str>>,
    #[serde(default)]
    pub donor: Option<Box<str>>,
}

impl Pick {
    /// The layer `layer` asks for, a gain when only a gene is given, else
    /// the positive gain; the gene and donor kept for a gene's layer alone.
    pub fn new(
        path: &str,
        layer: Option<DeviationLayer>,
        gene: Option<&str>,
        donor: Option<&str>,
    ) -> Self {
        let layer = layer.unwrap_or(if gene.is_some() {
            DeviationLayer::Gain
        } else {
            DeviationLayer::PositiveGain
        });
        let kept = |v: Option<&str>| v.filter(|_| layer.of_a_gene()).map(Into::into);
        Pick {
            path: path.to_string(),
            layer,
            gene: kept(gene),
            donor: kept(donor),
        }
    }
}

/// A ranking's donor (`None`: every donor) and what orders it.
type RankingKey = (Option<usize>, RankBy);

/// Each cell's value and whether it has one.
type CellValues = Arc<(Vec<f32>, Vec<bool>)>;

/// Stage 2 joined to the map's cells.
pub struct OnMap {
    pub stage2: DonorDeviation,
    /// The path it was opened from, as given.
    pub path: String,
    /// Each pair's two cells on the map (`None`: not on it).
    ends: Vec<[Option<u32>; 2]>,
    /// Pairs with neither end on the map.
    pub off_map: usize,
    /// Each donor's mean state in each stage-1 community, ranked over.
    states: Vec<DonorState>,
    /// The genes ranked, by the donor ranked over (`None`: every donor) and
    /// what orders them, the first [`RANKED`]: made on the first ask.
    ranked: Mutex<HashMap<RankingKey, Arc<Vec<Ranked>>>>,
    /// The cells' values of the pick drawn last, kept so another clip or
    /// a redraw of it does not compute them again.
    cells: Mutex<Option<(Pick, CellValues)>>,
}

impl OnMap {
    /// Stage 2 at `path` (its prefix or settings record), on `geom`'s cells.
    pub fn open(path: &str, geom: &Geometry) -> anyhow::Result<Self> {
        let mut stage2 = DonorDeviation::load(path)?;
        let pairs = &stage2.pairs;
        let at = |name: &str| geom.index.get(name).map(|&i| i as u32);
        let ends: Vec<[Option<u32>; 2]> = pairs
            .left
            .par_iter()
            .zip(&pairs.right)
            .map(|(l, r)| [at(l), at(r)])
            .collect();
        // the names are matched: no need of them from here on
        stage2.pairs.left = Vec::new();
        stage2.pairs.right = Vec::new();
        let off_map = ends
            .iter()
            .filter(|e| e.iter().all(Option::is_none))
            .count();
        anyhow::ensure!(
            off_map < ends.len(),
            "none of stage 2's {} cell pairs has a cell on this run's map: was {} fitted on it?",
            ends.len(),
            stage2.prefix
        );
        if off_map > 0 {
            log::warn!(
                "{off_map} of stage 2's {} cell pairs have no cell on the map",
                ends.len()
            );
        }
        Ok(OnMap {
            states: donor_community_states(&stage2),
            stage2,
            path: path.to_string(),
            ends,
            off_map,
            ranked: Default::default(),
            cells: Default::default(),
        })
    }

    /// The first [`RANKED`] genes by `by` over each donor's community
    /// states ([`rank_genes`]), `donor`'s alone when given; ranked once.
    pub fn ranked(&self, donor: Option<usize>, by: RankBy) -> Arc<Vec<Ranked>> {
        let mut cache = self.ranked.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .entry((donor, by))
            .or_insert_with(|| rank_genes(&self.stage2, &self.states, donor, by, RANKED).into())
            .clone()
    }

    /// Each pair's value of `pick` (NaN: none).
    pub fn pair_values(&self, pick: &Pick) -> anyhow::Result<Vec<f32>> {
        let s = &self.stage2;
        let pairs = &s.pairs;
        Ok(match pick.layer {
            DeviationLayer::DonorShare => donor_share(pairs, s.donors.len()),
            DeviationLayer::PositiveGain => (0..pairs.len())
                .into_par_iter()
                .map(|p| s.positive_log_gain(pairs.donor[p] as usize, pairs.coordinates_of(p)))
                .collect(),
            layer @ (DeviationLayer::Gain | DeviationLayer::GainZ) => {
                let gene = pick.gene.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("{} draws one gene: give the gene", layer.name())
                })?;
                let g = s.gene(gene)?;
                let donor = pick.donor.as_deref().map(|d| s.donor(d)).transpose()?;
                anyhow::ensure!(
                    layer == DeviationLayer::Gain || s.has_jackknife(),
                    "gain-z: stage 2 at {} has no jackknife refits to take a z from",
                    s.prefix
                );
                (0..pairs.len())
                    .into_par_iter()
                    .map(|p| {
                        let (d, x) = (
                            donor.unwrap_or(pairs.donor[p] as usize),
                            pairs.coordinates_of(p),
                        );
                        match layer {
                            DeviationLayer::Gain => s.log_gain(g, d, x),
                            _ => s.gain(g, d, x).z,
                        }
                    })
                    .collect()
            }
            DeviationLayer::MatchedDistance => pairs.mean_matched_distance.clone(),
            DeviationLayer::NearestMatchedDistance => pairs.nearest_matched_distance.clone(),
        })
    }

    /// Each cell's mean over the pairs it is an end of, and whether it is
    /// an end of any with a value.
    pub fn onto_cells(&self, pair_values: &[f32], n_cells: usize) -> (Vec<f32>, Vec<bool>) {
        let mut sum = vec![0f64; n_cells];
        let mut count = vec![0u32; n_cells];
        for (ends, &v) in self.ends.iter().zip(pair_values) {
            if !v.is_finite() {
                continue;
            }
            for &c in ends.iter().flatten() {
                sum[c as usize] += f64::from(v);
                count[c as usize] += 1;
            }
        }
        let values = sum
            .iter()
            .zip(&count)
            .map(|(&s, &n)| if n > 0 { (s / f64::from(n)) as f32 } else { 0. })
            .collect();
        (values, count.iter().map(|&n| n > 0).collect())
    }

    /// [`OnMap::onto_cells`] of `pick`'s pair values, made again only when
    /// another pick is asked for than the one made last.
    fn cell_values(&self, pick: &Pick, n_cells: usize) -> anyhow::Result<CellValues> {
        let mut last = self.cells.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, cells)) = last.as_ref().filter(|(made, _)| made == pick) {
            return Ok(cells.clone());
        }
        let cells: CellValues = self.onto_cells(&self.pair_values(pick)?, n_cells).into();
        *last = Some((pick.clone(), cells.clone()));
        Ok(cells)
    }

    /// `pick` on the map: each cell its pairs' mean, up to the `clip`
    /// percentile (of `|value|` for a gene's layer, drawn diverging; a donor
    /// share's ramp ends at 1).
    pub fn map(
        &self,
        pick: &Pick,
        clip: f32,
        grid: &Grid,
        n_cells: usize,
    ) -> anyhow::Result<GeneMap> {
        let cells = self.cell_values(pick, n_cells)?;
        let (values, measured) = (&cells.0, &cells.1);
        let shown: Vec<f32> = values
            .iter()
            .zip(measured)
            .filter(|(_, &m)| m)
            .map(|(&v, _)| v)
            .collect();
        let (scale, top, clip) = match pick.layer {
            DeviationLayer::DonorShare => (Scale::Levels, 1.0, 100.),
            layer if layer.of_a_gene() => {
                let sizes: Vec<f32> = shown.iter().map(|v| v.abs()).collect();
                (Scale::Diverging, top_of(&sizes, clip), clip)
            }
            _ => (Scale::Levels, top_of(&shown, clip), clip),
        };
        let title = pick
            .layer
            .title(pick.gene.as_deref(), pick.donor.as_deref());
        let feature = pick.gene.as_deref().unwrap_or("stage 2");
        let map = GeneMap::on_scale(feature, (values, measured), (top, clip), scale, grid)
            .labelled(&title);
        Ok(GeneMap {
            deviation: Some(pick.clone()),
            ..map
        })
    }
}

/// Each pair's share of its stage-1 community held by its own donor.
fn donor_share(pairs: &tables::CellPairs, n_donors: usize) -> Vec<f32> {
    let n_communities = pairs.community_names.len();
    let mut in_community = vec![0usize; n_communities];
    let mut of_donor = vec![0usize; n_communities * n_donors];
    for (&k, &d) in pairs.community.iter().zip(&pairs.donor) {
        in_community[k as usize] += 1;
        of_donor[k as usize * n_donors + d as usize] += 1;
    }
    pairs
        .community
        .iter()
        .zip(&pairs.donor)
        .map(|(&k, &d)| {
            of_donor[k as usize * n_donors + d as usize] as f32 / in_community[k as usize] as f32
        })
        .collect()
}
