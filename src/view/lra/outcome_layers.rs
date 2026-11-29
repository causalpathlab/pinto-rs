//! A pair's potential outcomes on the map: its receivers' reads from lra's
//! own fits ([`ReceiverOutcomes`]) matched to the map's cells, and each
//! layer drawn from them, made the first time it is shown. Only
//! receptor-competent receivers carry a value; the rest are drawn as cells
//! without one.

use super::PairShow;
use crate::lr_activity::ligand_effect::output::Estimator;
use crate::lr_activity::ligand_effect::potential_outcomes::ReceiverOutcomes;
use crate::view::gene::{significant, top_of_sizes, GeneMap};
use crate::view::Base;
use clap::ValueEnum;
use std::cell::OnceCell;

/// Percentile of the values' sizes each layer's ramp tops out at.
const LAYER_CLIP: f32 = 99.;

/// The layers [`PairShow`] draws from the outcomes, in this order.
const LAYERS: [PairShow; 4] = [
    PairShow::Response,
    PairShow::IfUnexposed,
    PairShow::IfExposed,
    PairShow::Effect,
];

/// One pair's receiver outcomes on the map.
pub struct OutcomeLayers {
    pub reads: ReceiverOutcomes,
    /// Each receiver row's map cell, if it is on the map.
    cell_of_row: Vec<Option<usize>>,
    /// Per layer and estimator, made when first drawn.
    layers: Vec<OnceCell<GeneMap>>,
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
        }
    }

    /// The layer `show` draws by `estimator` (the observed response is the
    /// same for every estimator), titled for `pair`; `None` for a show
    /// that is not an outcome's.
    pub fn layer(
        &self,
        base: &Base,
        show: PairShow,
        estimator: Estimator,
        pair: &str,
    ) -> Option<&GeneMap> {
        let k = LAYERS.iter().position(|&s| s == show)?;
        let e = Estimator::value_variants()
            .iter()
            .position(|&x| x == estimator)?;
        let slot =
            k * Estimator::value_variants().len() + if show == PairShow::Response { 0 } else { e };
        Some(self.layers[slot].get_or_init(|| self.make(base, show, estimator, pair)))
    }

    fn make(&self, base: &Base, show: PairShow, estimator: Estimator, pair: &str) -> GeneMap {
        let r = &self.reads;
        let (y0, y1) = r.potential(estimator);
        let observed: Vec<f64> = (0..y0.len())
            .map(|i| {
                if r.competent[i] {
                    r.observed[i]
                } else {
                    f64::NAN
                }
            })
            .collect();
        let effect: Vec<f64> = y0.iter().zip(&y1).map(|(a, b)| b - a).collect();
        let on_cells = |of_row: &[f64]| self.on_cells(base.geom.n(), of_row);
        let shown = on_cells(match show {
            PairShow::Response => &observed,
            PairShow::IfUnexposed => &y0,
            PairShow::IfExposed => &y1,
            _ => &effect,
        });
        // Y(0) and Y(1) on one scale and ramp, so their colours compare
        let read_with: Vec<(Vec<f32>, Vec<bool>)> = match show {
            PairShow::IfUnexposed | PairShow::IfExposed => vec![on_cells(&y0), on_cells(&y1)],
            _ => vec![shown.clone()],
        };
        let maps: Vec<(&[f32], &[bool])> = read_with
            .iter()
            .map(|(v, m)| (v.as_slice(), m.as_slice()))
            .collect();
        let top = top_of_sizes(&maps, LAYER_CLIP);
        // the effect always, and any layer with a value below 0, on a
        // diverging ramp (a program can weigh targets down, an IPW term can
        // go below 0)
        let below_zero = maps
            .iter()
            .any(|(v, m)| v.iter().zip(m.iter()).any(|(&v, &m)| m && v < 0.));
        let signed = show == PairShow::Effect || below_zero;
        let by = super::super::value_name(&estimator);
        let what = match show {
            PairShow::Response => "response observed".to_string(),
            PairShow::IfUnexposed => format!("response if unexposed, Y(0), {by}"),
            PairShow::IfExposed => format!("response if exposed, Y(1), {by}"),
            _ => format!("effect Y(1) − Y(0), {by}"),
        };
        let label = format!("{pair} {what}, τ {}", significant(r.threshold as f32, 3));
        GeneMap::on_scale(
            pair,
            (&shown.0, &shown.1),
            (top, LAYER_CLIP),
            signed,
            &base.grid,
        )
        .labelled(&label)
    }

    /// Per-row values on the map's `n` cells: each value and whether the
    /// cell has one (a finite value of a receiver on the map).
    fn on_cells(&self, n: usize, of_row: &[f64]) -> (Vec<f32>, Vec<bool>) {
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
    /// effect `Y(1) − Y(0)` by each estimator (empty where there is none:
    /// a receiver not competent, or not fitted).
    pub fn write_table(&self, path: &std::path::Path) -> anyhow::Result<()> {
        use std::io::Write as _;
        let r = &self.reads;
        let estimators = Estimator::value_variants();
        let by: Vec<(Vec<f64>, Vec<f64>)> = estimators.iter().map(|&e| r.potential(e)).collect();
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        write!(
            out,
            "cell\texposure\texposed\tcompetent\tobserved\tm0\tm1\tpropensity"
        )?;
        for e in estimators {
            let e = super::super::value_name(e);
            write!(out, "\ty0_{e}\ty1_{e}\teffect_{e}")?;
        }
        writeln!(out)?;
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
            writeln!(out)?;
        }
        out.flush()?;
        Ok(())
    }
}
