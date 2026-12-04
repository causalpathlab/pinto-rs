//! What a contact-effect estimate is asked to do: its options and their defaults.

use super::inference::{Estimate, ONE_CLUSTER_DF};
use super::overlap::NuisanceOpts;
use crate::lr_activity::args::RegionJackknife;

/// Competence thresholds averaged over (share of an identity bin detecting
/// the receptor).
pub const COMPETENCE_GRID: [f64; 3] = [0.05, 0.1, 0.2];

/// The single competence threshold `lra-simulate` plants on
/// ([`super::Internals::benchmark_competence`]).
pub const BENCHMARK_COMPETENCE: [f64; 1] = [0.1];

/// Prior SD of an effect at one exposure threshold, in multiples of the
/// estimand's median standard error ([`super::averaging::abf_weights`]).
pub const ABF_PRIOR_SCALE: f64 = 10.0;

/// Quantiles of the positive doses of a pair's arm receivers (the stratum's
/// receivers competent at the middle competence threshold) the curve visits
/// beside τ = 0 ([`super::curve::curve_taus`]).
pub const CURVE_QUANTILES: [f64; 3] = [0.25, 0.5, 0.75];

/// Most curve quantiles `--curve-quantiles` takes.
pub const MAX_CURVE_QUANTILES: usize = 19;

/// The quantiles the curve visits beside τ = 0 and the pair's own
/// threshold (`--curve-quantiles`, [`CURVE_QUANTILES`] by default): each in
/// (0, 1), strictly increasing. The estimate averages over the same
/// thresholds, so other quantiles change it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveQuantiles {
    q: [f64; MAX_CURVE_QUANTILES],
    len: usize,
}

impl CurveQuantiles {
    /// `qs` sorted, once each; refused when one is outside (0, 1), or
    /// there are none or more than [`MAX_CURVE_QUANTILES`].
    pub fn new(qs: &[f64]) -> Result<Self, String> {
        let mut v: Vec<f64> = qs.to_vec();
        if let Some(bad) = v
            .iter()
            .find(|q| !(q.is_finite() && **q > 0.0 && **q < 1.0))
        {
            return Err(format!("curve quantile {bad}: each must be in (0, 1)"));
        }
        v.sort_by(f64::total_cmp);
        v.dedup();
        if v.is_empty() || v.len() > MAX_CURVE_QUANTILES {
            return Err(format!(
                "{} curve quantiles: give 1 to {MAX_CURVE_QUANTILES}",
                v.len()
            ));
        }
        let mut q = [0.0; MAX_CURVE_QUANTILES];
        q[..v.len()].copy_from_slice(&v);
        Ok(Self { q, len: v.len() })
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.q[..self.len]
    }
}

impl Default for CurveQuantiles {
    fn default() -> Self {
        Self::new(&CURVE_QUANTILES).expect("the default quantiles are valid")
    }
}

/// Multiplier draws for the simultaneous band.
pub const BAND_DRAWS: usize = 2000;

#[derive(Clone, Copy, Debug)]
pub struct EffectOpts {
    /// Keep the main fit's arm weights per threshold, for a simulated truth.
    pub keep_arm_weights: bool,
    /// Exposure threshold τ; `None` picks it per pair
    /// ([`super::dose::choose_threshold`]).
    pub threshold: Option<f64>,
    /// Shares of an identity bin detecting the receptor for its receivers
    /// to count as competent, averaged over ([`COMPETENCE_GRID`]); the
    /// benchmark plants on one.
    pub competences: &'static [f64],
    /// Read the pair beyond its own threshold: the threshold–response
    /// curve, and the average over those thresholds
    /// ([`super::thresholds::over_thresholds`]).
    pub curve: bool,
    pub nuisance: NuisanceOpts,
    /// Fewest receivers in either arm (exposed, unexposed) of a subgroup
    /// for its effect to be reported.
    pub min_arm: usize,
    /// Smallest effective sample size of a subgroup's overlap weights.
    pub min_ess: f64,
    /// Smallest mean overlap weight `e(1 − e)` (at most 0.25). The effective
    /// sample size cannot see weights that are all tiny alike; this can.
    pub min_overlap: f64,
    /// Prior SD in multiples of the median standard error ([`ABF_PRIOR_SCALE`]).
    pub abf_prior_scale: f64,
    /// The curve's quantiles, and the thresholds the estimate averages over
    /// ([`CurveQuantiles`]).
    pub curve_quantiles: CurveQuantiles,
    pub seed: u64,
    /// Run even the fits whose every subset leaves an arm thin
    /// ([`super::fits::Reads`]), which the guard then reports as not estimable all the
    /// same; for tests that check skipping them changes nothing.
    pub fit_thin: bool,
    /// How a region row is jackknifed
    /// ([`super::jackknife`]).
    pub region_jackknife: RegionJackknife,
}

impl Default for EffectOpts {
    fn default() -> Self {
        Self {
            keep_arm_weights: false,
            threshold: None,
            competences: &[0.1],
            curve: true,
            nuisance: NuisanceOpts::default(),
            min_arm: 20,
            min_ess: 30.0,
            min_overlap: 0.01,
            abf_prior_scale: ABF_PRIOR_SCALE,
            curve_quantiles: CurveQuantiles::default(),
            seed: 42,
            fit_thin: false,
            region_jackknife: RegionJackknife::NoRefit,
        }
    }
}

impl EffectOpts {
    /// The middle competence threshold, the one counts, diagnostics and
    /// the benchmark read.
    pub fn competence(&self) -> f64 {
        self.competences[self.competences.len() / 2]
    }

    /// NaN out a subgroup estimate whose arms or overlap are too thin for
    /// its standard error to mean anything: a handful of exposed receivers,
    /// or exposure nearly universal, leaves the influence-function variance
    /// resting on a few points. So does a subgroup inside one variance
    /// cluster: its clustered SE is a rounding residue with no degrees of
    /// freedom; it comes back with `df` 0 to say so ([`ONE_CLUSTER_DF`]).
    ///
    /// A rejection removes the estimate (`theta`, `se`, `df`), not the
    /// description of the data it was made on: the counts (`n`,
    /// `n_treated`) and the fit's overlap diagnostics (`mean_h`, `ess`) are
    /// kept, so a line with no estimate still says how thin its arms or
    /// its overlap were. [`super::inference::usable`] reads only the
    /// estimate, so the averages still leave the rejected one out.
    pub fn guard(&self, (e, sums): (Estimate, Vec<f64>)) -> (Estimate, Vec<f64>) {
        let thin = self.thin_arm(e.n, e.n_treated)
            // NaN fails both comparisons, so a NaN estimate counts as thin.
            || e.ess.is_nan()
            || e.ess < self.min_ess
            || e.mean_h.is_nan()
            || e.mean_h < self.min_overlap;
        let one_cluster = !thin && e.theta.is_finite() && (e.df.is_nan() || e.df <= 0.0);
        if thin || one_cluster {
            let df = if one_cluster {
                ONE_CLUSTER_DF
            } else {
                f64::NAN
            };
            let rejected = Estimate {
                theta: f64::NAN,
                se: f64::NAN,
                df,
                ..e
            };
            (rejected, vec![0.0; sums.len()])
        } else {
            (e, sums)
        }
    }

    /// Whether `n` receivers, `treated` of them exposed, leave an arm
    /// under `min_arm` ([`thin_arm`]).
    pub fn thin_arm(&self, n: usize, treated: usize) -> bool {
        thin_arm(self.min_arm, n, treated)
    }
}

/// Whether `n` receivers, `treated`
/// of them exposed, leave either arm under `min_arm`: the arm guard
/// ([`EffectOpts::guard`]), the fits skipped as hopeless ([`super::fits::Reads`]) and
/// the warnings all read this one rule.
pub fn thin_arm(min_arm: usize, n: usize, treated: usize) -> bool {
    treated < min_arm || n.saturating_sub(treated) < min_arm
}
