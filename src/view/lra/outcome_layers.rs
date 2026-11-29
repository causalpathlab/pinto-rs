//! A pair's potential outcomes on the map: its receivers' reads from lra's
//! own fits ([`ReceiverOutcomes`]) matched to the map's cells, and each
//! layer drawn from them, made the first time it is shown. Only
//! receptor-competent receivers carry a value; the rest are drawn as cells
//! without one.

use super::individual_effect::{
    neighbourhood_mean, scaled_by_section, INDIVIDUAL_CLIP, SMOOTHING_PRIOR, SMOOTHING_RINGS,
};
use super::PairShow;
use crate::lr_activity::ligand_effect::output::Estimator;
use crate::lr_activity::ligand_effect::potential_outcomes::ReceiverOutcomes;
use crate::view::gene::{significant, top_of_sizes, GeneMap, Scale};
use crate::view::Base;
use clap::ValueEnum;
use std::cell::OnceCell;

/// Percentile of the values' sizes each layer's ramp tops out at.
const LAYER_CLIP: f32 = 99.;

/// The layers [`PairShow`] draws from the outcomes, in this order.
const LAYERS: [PairShow; 7] = [
    PairShow::Response,
    PairShow::IfUnexposed,
    PairShow::IfExposed,
    PairShow::Effect,
    PairShow::Individual,
    PairShow::IndividualBySection,
    PairShow::IndividualSmoothed,
];

/// Values on the map's cells, and whether each cell has one.
type OnCells = (Vec<f32>, Vec<bool>);

/// One pair's receiver outcomes on the map.
pub struct OutcomeLayers {
    pub reads: ReceiverOutcomes,
    /// Each receiver row's map cell, if it is on the map.
    cell_of_row: Vec<Option<usize>>,
    /// Per layer and estimator, made when first drawn.
    layers: Vec<OnceCell<GeneMap>>,
    /// The individual effect smoothed on the map's cells, made once.
    smoothed: OnceCell<OnCells>,
}

impl OutcomeLayers {
    /// `reads` on `base`'s cells.
    pub fn new(base: &Base, reads: ReceiverOutcomes) -> Self {
        let cell_of_row = reads
            .cell
            .iter()
            .map(|name| base.geom.index.get(name).copied())
            .collect();
        OutcomeLayers {
            reads,
            cell_of_row,
            layers: (0..LAYERS.len() * Estimator::value_variants().len())
                .map(|_| OnceCell::new())
                .collect(),
            smoothed: OnceCell::new(),
        }
    }

    /// The layer `show` draws by `estimator` (by the estimate it reads,
    /// [`PairShow::read_by`]), titled for `pair`; `None` for a show that is
    /// not an outcome's.
    pub fn layer(
        &self,
        base: &Base,
        show: PairShow,
        estimator: Estimator,
        pair: &str,
    ) -> Option<&GeneMap> {
        let k = LAYERS.iter().position(|&s| s == show)?;
        let estimators = Estimator::value_variants();
        // one map per estimate it reads, the first for one that reads none
        let e = show
            .read_by(estimator)
            .and_then(|read| estimators.iter().position(|&x| x == read))
            .unwrap_or(0);
        let slot = k * estimators.len() + e;
        Some(self.layers[slot].get_or_init(|| self.make(base, show, estimator, pair)))
    }

    fn make(&self, base: &Base, show: PairShow, estimator: Estimator, pair: &str) -> GeneMap {
        let r = &self.reads;
        let on_cells = |of_row: &[f64]| self.on_cells(base.geom.n(), of_row);
        // the values drawn, and the maps its scale is read from: Y(0) and
        // Y(1) on one, so their colours compare
        let (shown, read_with): (OnCells, Vec<OnCells>) = match show {
            PairShow::IfUnexposed | PairShow::IfExposed => {
                let (y0, y1) = r.potential(estimator);
                let (y0, y1) = (on_cells(&y0), on_cells(&y1));
                let shown = if show == PairShow::IfUnexposed {
                    y0.clone()
                } else {
                    y1.clone()
                };
                (shown, vec![y0, y1])
            }
            PairShow::Response => {
                let observed: Vec<f64> = (0..r.observed.len())
                    .map(|i| {
                        if r.competent[i] {
                            r.observed[i]
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                let shown = on_cells(&observed);
                (shown.clone(), vec![shown])
            }
            PairShow::IndividualSmoothed => {
                let shown = self.smoothed_cells(base).clone();
                (shown.clone(), vec![shown])
            }
            PairShow::IndividualBySection => {
                let (values, measured) = on_cells(&r.individual());
                let section = &base.geom.batch;
                let scaled = scaled_by_section((&values, &measured), section, INDIVIDUAL_CLIP);
                let shown = (scaled, measured);
                (shown.clone(), vec![shown])
            }
            _ => {
                let effect: Vec<f64> = if show == PairShow::Individual {
                    r.individual()
                } else {
                    let (y0, y1) = r.potential(estimator);
                    y0.iter().zip(&y1).map(|(a, b)| b - a).collect()
                };
                let shown = on_cells(&effect);
                (shown.clone(), vec![shown])
            }
        };
        let maps: Vec<(&[f32], &[bool])> = read_with
            .iter()
            .map(|(v, m)| (v.as_slice(), m.as_slice()))
            .collect();
        // the individual effect, mostly near 0, tops out lower so it reads;
        // by section it is scaled already, 1 each section's top
        let clip = if show.is_individual() {
            INDIVIDUAL_CLIP
        } else {
            LAYER_CLIP
        };
        let top = if show == PairShow::IndividualBySection {
            1.
        } else {
            top_of_sizes(&maps, clip)
        };
        // the effect always, and any layer with a value below 0, on a
        // diverging ramp (a program can weigh targets down, an IPW term can
        // go below 0); the individual effect on the responders'
        let below_zero = maps
            .iter()
            .any(|(v, m)| v.iter().zip(m.iter()).any(|(&v, &m)| m && v < 0.));
        let scale = if show.is_individual() {
            Scale::Responders
        } else if show == PairShow::Effect || below_zero {
            Scale::Diverging
        } else {
            Scale::Levels
        };
        let by = super::super::value_name(&estimator);
        let what = match show {
            PairShow::Response => "response observed".to_string(),
            PairShow::IfUnexposed => format!("response if unexposed, Y(0), {by}"),
            PairShow::IfExposed => format!("response if exposed, Y(1), {by}"),
            PairShow::Individual => "individual effect (outcome model)".to_string(),
            PairShow::IndividualBySection => {
                "individual effect (outcome model), each section on its own scale".to_string()
            }
            PairShow::IndividualSmoothed => {
                "individual effect (outcome model), averaged over responding neighbours".to_string()
            }
            _ => format!("effect Y(1) − Y(0), {by}"),
        };
        // a community table's map is its links' alone: said in the title
        let through = r
            .link_community
            .map_or_else(String::new, |k| format!(", link community {k}"));
        let label = format!(
            "{pair} {what}{through}, τ {}",
            significant(r.threshold as f32, 3)
        );
        GeneMap::on_scale(pair, (&shown.0, &shown.1), (top, clip), scale, &base.grid)
            .labelled(&label)
    }

    /// Each responder's individual effect on the map's cells, smoothed
    /// ([`neighbourhood_mean`]): made once, for the map and the table alike.
    fn smoothed_cells(&self, base: &Base) -> &OnCells {
        self.smoothed.get_or_init(|| {
            let (values, measured) = self.on_cells(base.geom.n(), &self.reads.individual());
            let geom = &base.geom;
            let spots = (
                geom.x.as_slice(),
                geom.y.as_slice(),
                geom.batch.as_slice(),
                &base.grid,
            );
            let rings = (SMOOTHING_RINGS, SMOOTHING_PRIOR);
            let smoothed = neighbourhood_mean(spots, (&values, &measured), rings);
            (smoothed, measured)
        })
    }

    /// Per-row values on the map's `n` cells: each value and whether the
    /// cell has one (a finite value of a receiver on the map).
    fn on_cells(&self, n: usize, of_row: &[f64]) -> OnCells {
        let (mut values, mut measured) = (vec![0f32; n], vec![false; n]);
        for (&v, cell) in of_row.iter().zip(&self.cell_of_row) {
            if let (Some(i), true) = (*cell, v.is_finite()) {
                values[i] = v as f32;
                measured[i] = true;
            }
        }
        (values, measured)
    }
}

impl OutcomeLayers {
    /// Every receiver's reads as a TSV at `path`: its cell, exposure,
    /// whether exposed and competent, the response observed, the outcome
    /// model's `m₀` and `m₁`, the propensity, and `Y(0)`, `Y(1)` and the
    /// effect `Y(1) − Y(0)` by each estimator, then the outcome model's
    /// pooled `m₀` and `m₁` and each responder's individual effect, alone
    /// and smoothed as the map draws it (empty where there is none: a
    /// receiver not competent, not fitted, or for the individual effect
    /// not a responder).
    pub fn write_table(&self, base: &Base, path: &std::path::Path) -> anyhow::Result<()> {
        use std::io::Write as _;
        let r = &self.reads;
        let estimators = Estimator::value_variants();
        let by: Vec<(Vec<f64>, Vec<f64>)> = estimators.iter().map(|&e| r.potential(e)).collect();
        let individual = r.individual();
        let smoothed = self.smoothed_of_row(base);
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        write!(
            out,
            "cell\texposure\texposed\tcompetent\tobserved\tm0\tm1\tpropensity"
        )?;
        for e in estimators {
            let e = super::super::value_name(e);
            write!(out, "\ty0_{e}\ty1_{e}\teffect_{e}")?;
        }
        writeln!(
            out,
            "\tpooled_m0\tpooled_m1\tindividual\tindividual_smoothed"
        )?;
        // a number, or nothing where there is none
        let number = |out: &mut std::io::BufWriter<_>, x: f64| -> std::io::Result<()> {
            out.write_all(b"\t")?;
            if x.is_finite() {
                write!(out, "{x:.6}")?;
            }
            Ok(())
        };
        for i in 0..r.cell.len() {
            out.write_all(r.cell[i].as_bytes())?;
            number(&mut out, r.exposure[i])?;
            write!(
                out,
                "\t{}\t{}",
                u8::from(r.exposed[i]),
                u8::from(r.competent[i])
            )?;
            for x in [r.observed[i], r.m0[i], r.m1[i], r.propensity[i]] {
                number(&mut out, x)?;
            }
            for (y0, y1) in &by {
                for x in [y0[i], y1[i], y1[i] - y0[i]] {
                    number(&mut out, x)?;
                }
            }
            for x in [r.pooled_m0[i], r.pooled_m1[i], individual[i], smoothed[i]] {
                number(&mut out, x)?;
            }
            writeln!(out)?;
        }
        out.flush()?;
        Ok(())
    }

    /// Each receiver row's individual effect smoothed as the map draws it
    /// ([`OutcomeLayers::smoothed_cells`]); NaN for a row not on the map or
    /// without a value.
    fn smoothed_of_row(&self, base: &Base) -> Vec<f64> {
        let (smoothed, measured) = self.smoothed_cells(base);
        self.cell_of_row
            .iter()
            .map(|cell| match cell {
                Some(c) if measured[*c] => f64::from(smoothed[*c]),
                _ => f64::NAN,
            })
            .collect()
    }
}
