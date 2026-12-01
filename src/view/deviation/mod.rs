//! Stage 2 (`pinto apply donor-deviation`) on the run's map. Stage 2 reads
//! out cell pairs; a cell is drawn with the mean of the pairs it is an end
//! of.
//!
//! - **donor share** (stage 1): the share of a pair's stage-1 community
//!   held by the pair's own donor; 1 where only one donor has the
//!   community.
//! - **positive gain** (stage 2): the pair's log gains summed over the
//!   genes where they are positive, `Σ_g max(0, log_gain(g, pair))`: how
//!   much the pair's donor raises at its state over its matched other-donor
//!   pairs.
//! - **gain** (`--gene`): one gene's log gain in the pair's own donor, or
//!   in `--donor`'s at every pair's state ("if this were donor D"), on the
//!   diverging ramp; faded toward 0 where its section-jackknife `|z|` is
//!   under [`Z_FULL`], so only supported departures stand out.
//! - **matched distance**: the mean (or nearest) distance to the pair's
//!   matched other-donor pairs in the stage-1 embedding: large where no
//!   other donor has the pair's state.
//!
//! Genes are ranked ([`rank_genes`]) by their largest `|z|` over each
//! donor's mean state in each stage-1 community.

mod tables;

pub(crate) use tables::{stage1_run_of, DonorDeviation, Gain, RECORD_SUFFIX};

use super::data::Geometry;
use super::gene::{top_of, GeneMap, Scale};
use super::index::Grid;
use rayon::prelude::*;

/// `|z|` at which a gain is drawn in full; below it, it fades toward 0.
pub const Z_FULL: f32 = 2.0;

/// A donor needs this many of its pairs in a community for the community's
/// gain to be ranked: fewer is a state the donor barely has.
pub const MIN_PAIRS_IN_COMMUNITY: usize = 10;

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
    /// Stage 2: one gene's log gain (`--gene`), faded by its jackknife z.
    Gain,
    /// The mean distance to the pair's matched other-donor pairs.
    MatchedDistance,
    /// The distance to the nearest of them.
    NearestMatchedDistance,
}

impl DeviationLayer {
    pub const ALL: [DeviationLayer; 5] = [
        DeviationLayer::DonorShare,
        DeviationLayer::PositiveGain,
        DeviationLayer::Gain,
        DeviationLayer::MatchedDistance,
        DeviationLayer::NearestMatchedDistance,
    ];

    /// What its ramp measures, `gene` and `donor` for a gain.
    pub fn title(self, gene: Option<&str>, donor: Option<&str>) -> String {
        match self {
            DeviationLayer::DonorShare => "share of its stage-1 community held by its donor".into(),
            DeviationLayer::PositiveGain => "Σ positive log gain over the genes".into(),
            DeviationLayer::Gain => format!(
                "log gain of {} in {} (faded at |z| < {Z_FULL})",
                gene.unwrap_or("?"),
                donor.map_or_else(|| "its own donor".to_string(), |d| format!("donor {d}")),
            ),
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
/// given), the layer, and a gain's gene and donor.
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
    /// the positive gain.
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
        Pick {
            path: path.to_string(),
            layer,
            gene: (layer == DeviationLayer::Gain)
                .then(|| gene.map(Into::into))
                .flatten(),
            donor: (layer == DeviationLayer::Gain)
                .then(|| donor.map(Into::into))
                .flatten(),
        }
    }
}

/// Each cell's value and whether it has one.
type CellValues = std::sync::Arc<(Vec<f32>, Vec<bool>)>;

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
    /// The genes ranked, by the donor ranked over (`None`: every donor),
    /// the first [`RANKED`]: made on the first ask.
    ranked: std::sync::Mutex<std::collections::HashMap<Option<usize>, std::sync::Arc<Vec<Ranked>>>>,
    /// The cells' values of the pick drawn last, kept so another clip or
    /// a redraw of it does not compute them again.
    cells: std::sync::Mutex<Option<(Pick, CellValues)>>,
}

/// How much of a gain to draw at jackknife `z`: all of it from
/// `|z| = Z_FULL` up, fading quadratically to nothing at 0. Without a
/// jackknife (`z` NaN) nothing fades.
pub fn weight(z: f32) -> f32 {
    if z.is_nan() {
        1.0
    } else {
        (z.abs() / Z_FULL).min(1.0).powi(2)
    }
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

    /// The first [`RANKED`] genes by their largest departure over each
    /// donor's community states ([`rank_genes`]), `donor`'s alone when given;
    /// ranked once per donor.
    pub fn ranked(&self, donor: Option<usize>) -> std::sync::Arc<Vec<Ranked>> {
        let mut cache = self.ranked.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .entry(donor)
            .or_insert_with(|| rank_genes(&self.stage2, &self.states, donor, RANKED).into())
            .clone()
    }

    /// Each pair's value of `pick` (NaN: none).
    pub fn pair_values(&self, pick: &Pick) -> anyhow::Result<Vec<f32>> {
        let s = &self.stage2;
        let pairs = &s.pairs;
        Ok(match pick.layer {
            DeviationLayer::DonorShare => donor_share(pairs, s.donors.len()),
            DeviationLayer::PositiveGain => positive_gain(s),
            DeviationLayer::Gain => {
                let gene = pick.gene.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("the gain layer draws one gene's log gain: give the gene")
                })?;
                let g = s.gene(gene)?;
                let donor = pick.donor.as_deref().map(|d| s.donor(d)).transpose()?;
                (0..pairs.len())
                    .into_par_iter()
                    .map(|p| {
                        let d = donor.unwrap_or(pairs.donor[p] as usize);
                        let gain = s.gain(g, d, pairs.coordinates_of(p));
                        gain.log_gain * weight(gain.z)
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
    /// percentile (of `|value|` for a gain; a donor share's ramp ends at 1).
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
            DeviationLayer::Gain => {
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

/// Each pair's log gains, in its own donor at its state, summed over the
/// genes where they are positive.
fn positive_gain(s: &DonorDeviation) -> Vec<f32> {
    let pairs = &s.pairs;
    (0..pairs.len())
        .into_par_iter()
        .map(|p| s.positive_log_gain(pairs.donor[p] as usize, pairs.coordinates_of(p)))
        .collect()
}

/// A donor's pairs in one stage-1 community: their mean state coordinates.
pub struct DonorState {
    pub donor: usize,
    pub community: usize,
    pub mean: Vec<f32>,
}

/// The mean state coordinates of each donor's pairs in each stage-1
/// community, where the donor has at least [`MIN_PAIRS_IN_COMMUNITY`].
pub fn donor_community_states(s: &DonorDeviation) -> Vec<DonorState> {
    let (w, d_n, pairs) = (s.width(), s.donors.len(), &s.pairs);
    let slots = pairs.community_names.len() * d_n;
    let mut counts = vec![0usize; slots];
    let mut sums = vec![0f64; slots * w];
    for p in 0..pairs.len() {
        let slot = pairs.community[p] as usize * d_n + pairs.donor[p] as usize;
        counts[slot] += 1;
        for (acc, &x) in sums[slot * w..(slot + 1) * w]
            .iter_mut()
            .zip(pairs.coordinates_of(p))
        {
            *acc += f64::from(x);
        }
    }
    (0..slots)
        .filter(|&slot| counts[slot] >= MIN_PAIRS_IN_COMMUNITY)
        .map(|slot| DonorState {
            donor: slot % d_n,
            community: slot / d_n,
            mean: sums[slot * w..(slot + 1) * w]
                .iter()
                .map(|x| (x / counts[slot] as f64) as f32)
                .collect(),
        })
        .collect()
}

/// A ranked gene and where it departs most: its score, and its gain at
/// that donor's mean state in that community.
pub struct Ranked {
    pub gene: usize,
    /// `|z|`, or `|log gain|` without a jackknife.
    pub score: f32,
    pub donor: usize,
    pub community: usize,
    pub gain: Gain,
}

/// Genes by their largest `|z|` over the donor-community states (`donor`'s
/// only, when given), the largest first, the first `top`; by their largest
/// `|log gain|` without a jackknife. A gain is linear in the state, so a
/// donor's mean gain over its pairs in a community is its gain at their mean
/// state. Genes with no departure anywhere are left out.
pub fn rank_genes(
    s: &DonorDeviation,
    states: &[DonorState],
    donor: Option<usize>,
    top: usize,
) -> Vec<Ranked> {
    let states: Vec<&DonorState> = states
        .iter()
        .filter(|st| donor.is_none_or(|want| st.donor == want))
        .collect();
    let jackknife = s.has_jackknife();
    let score = |gain: &Gain| {
        let v = if jackknife {
            gain.z.abs()
        } else {
            gain.log_gain.abs()
        };
        // a z without a spread (every refit alike) is no evidence either way
        if v.is_finite() {
            v
        } else {
            0.0
        }
    };
    let mut ranked: Vec<Ranked> = (0..s.genes.len())
        .into_par_iter()
        .filter_map(|g| {
            let (st, gain, best) = states
                .iter()
                .map(|st| {
                    let gain = s.gain(g, st.donor, &st.mean);
                    (st, gain, score(&gain))
                })
                .max_by(|a, b| a.2.total_cmp(&b.2))?;
            (best > 0.0).then_some(Ranked {
                gene: g,
                score: best,
                donor: st.donor,
                community: st.community,
                gain,
            })
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.gene.cmp(&b.gene)));
    ranked.truncate(top);
    ranked
}

/// `args` opened on a stage-2 record (`{prefix}.donor_deviation.json` as
/// the run): the stage-1 run the record names, with that stage 2 drawn.
/// `None` when the run is no such record.
pub fn opened_from_record(
    args: &super::args::ViewArgs,
) -> anyhow::Result<Option<super::args::ViewArgs>> {
    let Some(record) = args
        .prefix
        .as_deref()
        .filter(|p| p.ends_with(RECORD_SUFFIX))
    else {
        return Ok(None);
    };
    let stage1 = stage1_run_of(record)?;
    log::info!(
        "{record} is stage 2 of {}: opening that run with it",
        stage1.display()
    );
    Ok(Some(super::args::ViewArgs {
        prefix: Some(stage1.to_string_lossy().into()),
        deviation: Some(args.deviation.clone().unwrap_or_else(|| record.into())),
        ..args.clone()
    }))
}

/// What `args` asks stage 2 to draw, when it names stage 2.
pub fn asked(args: &super::args::ViewArgs) -> Option<Pick> {
    args.deviation.as_deref().map(|path| {
        Pick::new(
            path,
            args.deviation_layer,
            args.gene.as_deref(),
            args.donor.as_deref(),
        )
    })
}

/// Genes `--summary` lists.
const SUMMARY_GENES: usize = 20;

/// Genes a ranking holds.
pub const RANKED: usize = 100;

/// Stage 2 for `--summary`: its donors, pairs and the genes ranked by their
/// largest departure (`donor`'s alone, when named).
pub fn print_summary(on: &OnMap, donor: Option<&str>) -> anyhow::Result<()> {
    let s = &on.stage2;
    println!(
        "stage 2  {}: {} donors, {} genes, {} cell pairs ({} off the map), {} state axes, {}",
        s.prefix,
        s.donors.len(),
        s.genes.len(),
        s.pairs.len(),
        on.off_map,
        s.width() - 1,
        if s.has_jackknife() {
            "section jackknife"
        } else {
            "no jackknife"
        }
    );
    let donor = donor.map(|d| s.donor(d)).transpose()?;
    let ranked = on.ranked(donor);
    let what = if s.has_jackknife() {
        "|z|"
    } else {
        "|log gain|"
    };
    println!(
        "genes    by their largest {what} over each donor's mean state in each stage-1 \
         community (≥ {MIN_PAIRS_IN_COMMUNITY} pairs)"
    );
    for r in ranked.iter().take(SUMMARY_GENES) {
        println!(
            "  {:<16} {what} {:>6.2}  log gain {:>+7.3}  donor {} in {}",
            s.genes[r.gene],
            r.score,
            r.gain.log_gain,
            s.donors[r.donor],
            s.pairs.community_names[r.community]
        );
    }
    Ok(())
}
