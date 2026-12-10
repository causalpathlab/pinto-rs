//! Drawing counts and running one simulated pair.

use super::calibrate::{
    bin_shares, marker_bins, n_bins, receivers_by_bin, rows_by_bin, Producers, SimBase,
    MARKER_LIFT, R_FLOOR,
};
use super::communities::{group_signs, SimCellTypes, SimCommunities};
use super::fields::{confounding, field_sha256, SimShared};
use super::reference_data::{CountDistributions, ReferenceProgramGenes};
use super::row::{SimRow, StratumKey, StratumRead};
use super::scenario::{Competence, Composition, Scenario, MAX_EFFECT_COEF};
use crate::lr_activity::ligand_effect::averaging::abf_weights;
use crate::lr_activity::ligand_effect::contacts::Contacts;
use crate::lr_activity::ligand_effect::dose::{
    choose_threshold, exposed, receiver_doses, Exposure,
};
use crate::lr_activity::ligand_effect::effects::{ScopeEffects, Sensitivity};
use crate::lr_activity::ligand_effect::estimate::{stratum_row, InputsSink, PairData};
use crate::lr_activity::ligand_effect::field_methods::StratumInputs;
use crate::lr_activity::ligand_effect::fits::Rows;
use crate::lr_activity::ligand_effect::jackknife::{
    over_thresholds_jackknifed, Jackknife, PairFit,
};
use crate::lr_activity::ligand_effect::options::EffectOpts;
use crate::lr_activity::ligand_effect::pairs::scarcest_subunit;
use crate::lr_activity::ligand_effect::pipeline::competent_receivers;
use crate::lr_activity::ligand_effect::response::{expected_bleed, Response};
use crate::lr_activity::ligand_effect::rows::EffectRow;
use crate::lr_activity::ligand_effect::thresholds::{pair_exposure, thresholds, ThresholdAverage};
use crate::lr_activity::ligand_effect::tissue::{CommunityView, Scope, Tissue, ALL_SECTIONS};
use legume_numeric::matrix::rand_util::mix_seed;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Poisson, StandardNormal};

mod program;
mod reads;
use program::*;
#[cfg(test)]
pub use reads::seen_contrast;
use reads::*;

/// What multiplies a gene's bin mean at each row, for genes of positive then
/// of negative weight: the field `f` at strength `beta` (normalized to keep the
/// mean) and the marker types' lift.
pub fn sign_lifts(f: &[f64], beta: f64, marker: &[bool], bin: &[usize]) -> [Vec<f64>; 2] {
    [1.0, -1.0].map(|s| {
        let norm = f.iter().map(|z| (s * beta * z).exp()).sum::<f64>() / f.len().max(1) as f64;
        (0..f.len())
            .map(|i| {
                let m = if marker[bin[i]] { s * MARKER_LIFT } else { 0.0 };
                (s * beta * f[i] + m).exp() / norm
            })
            .collect()
    })
}

/// The coefficient on a standardized field that gives it `pve` of a
/// logistic model's latent variance, whose noise is the logistic's `π²/3`.
pub fn logit_coef(pve: f64) -> f64 {
    let pve = pve.clamp(0.0, 1.0 - 1e-9);
    (pve * std::f64::consts::PI.powi(2) / 3.0 / (1.0 - pve)).sqrt()
}

/// The coefficient on a standardized field that gives it `|pve|` of a log
/// rate's variance, carrying the sign of `pve`.
pub fn log_rate_coef(pve: f64) -> f64 {
    pve.signum() * pve.abs().sqrt()
}

/// Per-cell, per-gene log-rate noise of variance `var`, mean-preserving:
/// the multiplier `e^{√var ε − var/2}`.
fn noise_lift(rng: &mut SmallRng, var: f64) -> f64 {
    let e: f64 = StandardNormal.sample(rng);
    (var.sqrt() * e - 0.5 * var).exp()
}

/// Log-mean noise per row, mean-preserving like [`noise_lift`], its
/// standard normals rescaled so their variance within identity bins `bin`
/// is exactly `var`.
pub fn exact_noise_lift(rng: &mut SmallRng, var: f64, bin: &[usize]) -> Vec<f64> {
    let e: Vec<f64> = (0..bin.len()).map(|_| StandardNormal.sample(rng)).collect();
    let drawn = within_bin_variance(&e, &vec![true; bin.len()], bin);
    let scale = if drawn > 0.0 {
        (var / drawn).sqrt()
    } else {
        0.0
    };
    e.iter().map(|z| (scale * z - 0.5 * var).exp()).collect()
}

/// The Poisson quantile at `u`: [`crate::simulate::draw::nb_quantile`]
/// without dispersion.
fn poisson_quantile(u: f64, lam: f64) -> f64 {
    f64::from(crate::simulate::draw::nb_quantile(u, lam, 0.0))
}

fn poisson(rng: &mut SmallRng, rate: f64) -> f64 {
    if rate > 0.0 {
        Poisson::new(rate).map(|p| p.sample(rng)).unwrap_or(0.0)
    } else {
        0.0
    }
}

/// Mean of `a − b` over `subset`; NaN for an empty subset.
fn sample_effect(a: &[f64], b: &[f64], subset: &[bool]) -> f64 {
    let (mut s, mut k) = (0.0, 0usize);
    for i in (0..a.len()).filter(|&i| subset[i]) {
        s += a[i] - b[i];
        k += 1;
    }
    if k == 0 {
        f64::NAN
    } else {
        s / k as f64
    }
}

/// What stays fixed through one run of a scenario.
struct Run<'a> {
    tissue: &'a Tissue,
    base: &'a SimBase<'a>,
    scen: &'a Scenario,
    opts: &'a EffectOpts,
    /// The run's seed; each random stream mixes in its own salt.
    seed: u64,
    /// The hidden field, drawn for the run or shared ([`SimShared::field`]).
    f: std::borrow::Cow<'a, [f64]>,
    /// Where the effect is planted, and its sign in each group it is planted
    /// in, one per term ([`group_signs`]).
    planted: Planted<'a>,
    signs: Vec<f64>,
    /// `V`, the log-mean variance beyond the cell type that the effect,
    /// the response field and the noise take their shares of: the
    /// reference cells' within their groups under reference data
    /// ([`ReferenceProgramGenes::log_mean_variance_within`]), else 1.
    log_mean_variance: f64,
    /// The noise's share of `V`, and whether the reference groups' tempered
    /// mixtures carry it ([`ReferenceProgramGenes::count_distributions_keeping`]):
    /// under reference data with `V` > 0; else log-mean noise does.
    noise_var: f64,
    mixtures_carry_noise: bool,
    /// `composition=off`'s program, pooled over the competent receivers;
    /// `None` keeps the receiver's own bin. The program sees the receiver's
    /// bin only through [`Run::baseline`], [`Run::shape_bin`] and
    /// [`Run::program_marker`].
    pooled: Option<Pooled>,
    /// The receptor lifted by a receptor effect; `None` reads the real one
    /// ([`Run::receptor_counts`]).
    receptor: Option<LiftedReceptor>,
    /// `--export` ([`SimShared::export`]).
    export: Option<&'a super::Export>,
}

/// Where a run's effect is planted: which receivers respond, and through
/// which links their true dose is summed.
enum Planted<'a> {
    /// Every competent receiver, through every contact.
    Everywhere,
    /// The receivers of `scen.region`'s scope, through every contact.
    Region(Vec<bool>),
    /// The receivers of the run's causal link communities (indices into
    /// `c`'s), each through its carrying links ([`super::communities`]).
    LinkCommunities {
        c: &'a SimCommunities,
        causal: Vec<usize>,
    },
    /// The receivers of the run's causal cell types (indices into `c`'s),
    /// through every contact ([`SimCellTypes`]).
    CellTypes {
        c: &'a SimCellTypes,
        causal: Vec<usize>,
    },
}

impl Planted<'_> {
    /// Whether receiver `i` can respond.
    fn reaches(&self, i: usize) -> bool {
        match self {
            Planted::Everywhere => true,
            Planted::Region(inside) => inside[i],
            Planted::LinkCommunities { c, causal } => causal
                .iter()
                .any(|&k| c.communities[k].view.community.in_community[i]),
            Planted::CellTypes { c, causal } => causal.iter().any(|&k| c.types[k].inside()[i]),
        }
    }

    /// The planted effect's sign in each of its terms: drawn per causal
    /// group ([`group_signs`]), positive for the one term of a region or the
    /// whole tissue.
    fn signs(&self, negative_share: f64, seed: u64) -> Vec<f64> {
        match self {
            Planted::LinkCommunities { causal, .. } | Planted::CellTypes { causal, .. } => {
                group_signs(causal.len(), negative_share, seed)
            }
            _ => vec![1.0],
        }
    }

    /// The sign of causal group `k`'s effect, from the run's `signs` (one
    /// per term, in causal order); 0 for a group the effect is not in.
    fn sign_of(&self, k: usize, signs: &[f64]) -> f64 {
        match self {
            Planted::LinkCommunities { causal, .. } | Planted::CellTypes { causal, .. } => causal
                .iter()
                .position(|&j| j == k)
                .map_or(0.0, |t| signs[t]),
            _ => 0.0,
        }
    }

    /// The receivers of causal link community `k`.
    fn receivers_of(&self, k: usize) -> &[bool] {
        match self {
            Planted::LinkCommunities { c, .. } => &c.communities[k].view.community.in_community,
            Planted::CellTypes { c, .. } => c.types[k].inside(),
            _ => unreachable!("only a link community's or cell type's term names one"),
        }
    }
}

/// Who truly makes ligand, and what is detected of it.
struct TrueLigand {
    /// The identity bins of the marker type; none without a marker scenario.
    marker: Vec<bool>,
    /// The true rate of each row, 0 for a non-producer.
    rate: Vec<f64>,
    /// The detected counts.
    counts: Vec<f64>,
}

fn draw_ligand(run: &Run<'_>, shared: &SimShared<'_>, rng: &mut SmallRng) -> TrueLigand {
    let (tissue, scen, f) = (run.tissue, run.scen, &run.f);
    let n = tissue.n();
    let (sf, bin) = (&tissue.size_factor, &tissue.identity_bin);
    let mut cal = shared.producers.clone();
    let marker = if scen.marker {
        marker_bins(&cal)
    } else {
        vec![false; n_bins(tissue)]
    };
    if scen.marker {
        for (c, &m) in cal.iter_mut().zip(&marker) {
            if !m {
                c.p = 0.0;
            }
        }
    }
    let alpha = logit_coef(scen.ligand_field_pve);
    let rate: Vec<f64> = (0..n)
        .map(|i| {
            let Producers { p, r, .. } = cal[bin[i]];
            let pi = if p <= 0.0 {
                0.0
            } else {
                let q = p.clamp(1e-9, 1.0 - 1e-9);
                let eta = (q / (1.0 - q)).ln() + alpha * f[i];
                1.0 / (1.0 + (-eta).exp())
            };
            if rng.random::<f64>() < pi {
                r
            } else {
                0.0
            }
        })
        .collect();
    let counts: Vec<f64> = (0..n).map(|i| poisson(rng, sf[i] * rate[i])).collect();
    TrueLigand {
        marker,
        rate,
        counts,
    }
}

/// What receivers respond to: the latent dose.
struct LatentExposure {
    /// `T*`, the true contact exposure: through any causal link community
    /// under them.
    t: Vec<bool>,
    /// The planted effect's terms, one per causal link community (one for
    /// every contact without them), each standardized apart ([`draw_program`]).
    terms: Vec<EffectTerm>,
}

/// One term of the planted effect: how much of it each receiver's true dose
/// through some links reaches (0 where that dose is not over its threshold),
/// and the receivers it is standardized among (`None`: every responder).
struct EffectTerm {
    x: Vec<f64>,
    inside: Option<usize>,
}

/// The planted exposure from the true ligand `rate`: each term's threshold
/// rule read over the doses of the competent receivers (`comp`) among those
/// it reaches, as the estimator reads its own threshold over the competent
/// receivers its arms count
/// ([`crate::lr_activity::ligand_effect::thresholds::pair_exposure`]).
fn latent_exposure(run: &Run<'_>, rate: &[f64], comp: &[bool]) -> LatentExposure {
    let tissue = run.tissue;
    let n = tissue.n();
    // under causal link communities, each one's dose through its carrying
    // links, its threshold rule read over its competent receivers' doses
    let doses: Vec<(&Contacts, Option<usize>)> = match &run.planted {
        Planted::LinkCommunities { c, causal } => causal
            .iter()
            .map(|&k| (&c.communities[k].carrying, Some(k)))
            .collect(),
        Planted::CellTypes { .. } => return cell_type_exposure(run, rate, comp),
        _ => vec![(&tissue.contacts, None)],
    };
    let mut t = vec![false; n];
    let terms = doses
        .into_iter()
        .map(|(contacts, inside)| {
            let dose = contacts.sum(rate);
            let rows: Vec<bool> = match inside {
                Some(k) => (run.planted.receivers_of(k).iter().zip(comp))
                    .map(|(&r, &c)| r && c)
                    .collect(),
                None => comp.to_vec(),
            };
            let tau = choose_threshold(&receiver_doses(&dose, Some(&rows)), run.opts);
            let exposed_here = exposed(&dose, tau);
            let share = dose_share(run.scen, &dose);
            let x = (0..n)
                .map(|i| if exposed_here[i] { share[i] } else { 0.0 })
                .collect();
            for (any, here) in t.iter_mut().zip(&exposed_here) {
                *any |= here;
            }
            EffectTerm { x, inside }
        })
        .collect();
    LatentExposure { t, terms }
}

/// [`latent_exposure`] under causal cell types: one dose through every
/// contact, its threshold read over every competent receiver (`comp`) as
/// the pooled fit reads it, and one term per causal type, the dose's reach
/// on its receivers alone.
fn cell_type_exposure(run: &Run<'_>, rate: &[f64], comp: &[bool]) -> LatentExposure {
    let Planted::CellTypes { c, causal } = &run.planted else {
        unreachable!("called under causal cell types")
    };
    let dose = run.tissue.contacts.sum(rate);
    let t = exposed(
        &dose,
        choose_threshold(&receiver_doses(&dose, Some(comp)), run.opts),
    );
    let share = dose_share(run.scen, &dose);
    let terms = causal
        .iter()
        .map(|&k| {
            let inside = c.types[k].inside();
            let x = (0..dose.len())
                .map(|i| if t[i] && inside[i] { share[i] } else { 0.0 })
                .collect();
            EffectTerm { x, inside: Some(k) }
        })
        .collect();
    LatentExposure { t, terms }
}

/// How much of the planted effect each true dose reaches: all of it, or
/// under a dose response a Hill curve of the dose, half way at
/// `scen.dose_midpoint`'s quantile of the positive doses.
fn dose_share(scen: &Scenario, dose: &[f64]) -> Vec<f64> {
    if !scen.dose_response {
        return vec![1.0; dose.len()];
    }
    let mut pos: Vec<f64> = dose.iter().copied().filter(|&v| v > 0.0).collect();
    pos.sort_by(f64::total_cmp);
    let (q, order) = (scen.dose_midpoint, scen.dose_order);
    let k = pos
        .get(((pos.len() as f64 - 1.0) * q) as usize)
        .copied()
        .unwrap_or(1.0);
    dose.iter()
        .map(|&v| {
            let (x, m) = (v.powi(order), k.powi(order));
            x / (x + m).max(1e-300)
        })
        .collect()
}

/// `composition=off`'s program: every receiver's baseline and counts'
/// shape pooled over the competent receivers at their bins' shares,
/// whatever its own bin, and no marker type lifting its own program.
pub(crate) struct Pooled {
    /// Each identity bin's share of the competent receivers (of every row
    /// where none is competent).
    pub shares: Vec<f64>,
    /// Each program gene's baseline: its bin means at `shares`.
    pub means: Vec<f64>,
    /// Each row's bin whose reference cell group its counts take their
    /// shape from under reference data, drawn at `shares`.
    pub shape_bin: Vec<usize>,
}

impl Pooled {
    /// Pooled over `base`'s competent receivers on `tissue`, the shape bins
    /// drawn from a stream seeded by `seed`.
    pub fn new(tissue: &Tissue, base: &SimBase<'_>, seed: u64) -> anyhow::Result<Self> {
        let competent = base.competent;
        let any = competent.iter().any(|&c| c);
        let shares = bin_shares(&rows_by_bin(tissue, |i| competent[i] || !any));
        let ng = base.target_weights.len();
        let means = (0..ng)
            .map(|g| {
                (shares.iter().enumerate())
                    .map(|(b, s)| s * base.target_bin_means[b * ng + g])
                    .sum()
            })
            .collect();
        let pick = rand_distr::weighted::WeightedIndex::new(&shares)?;
        let mut rng = SmallRng::seed_from_u64(seed);
        let shape_bin = (0..tissue.n()).map(|_| pick.sample(&mut rng)).collect();
        Ok(Self {
            shares,
            means,
            shape_bin,
        })
    }
}

impl Run<'_> {
    /// The receptor's counts the rows read (the scarcest subunit's).
    pub(super) fn receptor_counts(&self) -> &[f64] {
        (self.receptor.as_ref()).map_or(self.base.receptor_counts, |r| &r.counts)
    }

    /// A complex receptor's subunits' counts the rows read.
    pub(super) fn receptor_subunits(&self) -> Option<&[Vec<f64>]> {
        match &self.receptor {
            Some(r) => r.subunits.as_deref(),
            None => self.base.receptor_subunits,
        }
    }

    /// Program gene `g`'s baseline in identity bin `b`.
    fn baseline(&self, b: usize, g: usize) -> f64 {
        match &self.pooled {
            Some(p) => p.means[g],
            None => self.base.target_bin_means[b * self.base.target_weights.len() + g],
        }
    }

    /// The bin whose reference cell group row `i`'s counts take their
    /// shape from.
    fn shape_bin(&self, i: usize) -> usize {
        (self.pooled.as_ref()).map_or(self.tissue.identity_bin[i], |p| p.shape_bin[i])
    }

    /// The marker bins that lift their own program: the ligand's `marker`,
    /// none when pooled (the marker type keeps the ligand and the
    /// responders).
    fn program_marker<'m>(&self, marker: &'m [bool]) -> std::borrow::Cow<'m, [bool]> {
        match self.pooled {
            Some(_) => std::borrow::Cow::Owned(vec![false; marker.len()]),
            None => std::borrow::Cow::Borrowed(marker),
        }
    }
}

/// Who responds, whom the estimator calls competent, and how the effect
/// falls on them.
struct Receivers {
    responds: Vec<bool>,
    comp: Vec<bool>,
    /// The share of the planted effect per identity bin.
    u_bin: Vec<f64>,
}

/// Whom the estimator calls competent: `competent` by its own rule, and
/// under the marker scenario the marker type too.
fn with_marker(run: &Run<'_>, ligand: &TrueLigand, mut competent: Vec<bool>) -> Vec<bool> {
    if run.scen.marker {
        let bin = &run.tissue.identity_bin;
        for (c, &b) in competent.iter_mut().zip(bin) {
            *c |= ligand.marker[b];
        }
    }
    competent
}

fn who_responds(run: &Run<'_>, ligand: &TrueLigand, competent: &[bool]) -> Receivers {
    let (tissue, scen) = (run.tissue, run.scen);
    let n = tissue.n();
    let (bin, marker) = (&tissue.identity_bin, &ligand.marker);
    let responds: Vec<bool> = (0..n)
        .map(|i| {
            run.planted.reaches(i)
                && if scen.marker {
                    marker[bin[i]]
                } else {
                    competent[i]
                }
        })
        .collect();
    let comp = with_marker(run, ligand, competent.to_vec());
    let nb = n_bins(tissue);
    let u_bin: Vec<f64> = if scen.heterogeneous {
        let mut r = SmallRng::seed_from_u64(mix_seed(run.seed, 5));
        (0..nb).map(|_| 0.5 + r.random::<f64>()).collect()
    } else {
        vec![1.0; nb]
    };
    Receivers {
        responds,
        comp,
        u_bin,
    }
}

/// One program gene's counts: observed, and potential in `T*`.
/// Each receiver's planted log-rate lift under `T*`, before a gene's sign:
/// each effect term ([`LatentExposure::terms`]) times its bin's share, scaled
/// to unit variance within identity bins among the responders it is
/// standardized among (a link community's own), so no community swamps
/// another; one coefficient then scales their sum to explain `effect_pve`
/// among all responders ([`effect_coef`]), each term's own coefficient capped
/// at [`MAX_EFFECT_COEF`]. With one term this is the term's own calibration.
/// Zero for a receiver that does not respond. The program's: the lift
/// over the responders at `effect_pve` ([`planted_lift_over`]).
fn planted_lift(run: &Run<'_>, latent: &LatentExposure, receivers: &Receivers) -> Vec<f64> {
    let pve = run.scen.effect_pve * run.log_mean_variance;
    planted_lift_over(run, latent, &receivers.u_bin, &receivers.responds, pve)
}

/// [`planted_lift`] over the rows `reach` at `pve` of the log rate's
/// variance, each term scaled by its bin's share `u_bin`.
fn planted_lift_over(
    run: &Run<'_>,
    latent: &LatentExposure,
    u_bin: &[f64],
    responds: &[bool],
    pve: f64,
) -> Vec<f64> {
    let tissue = run.tissue;
    let (n, bin) = (tissue.n(), &tissue.identity_bin);
    let terms: Vec<EffectTermOn> = latent
        .terms
        .iter()
        .zip(&run.signs)
        .map(|(term, &sign)| {
            let x = (0..n).map(|i| sign * term.x[i] * u_bin[bin[i]]).collect();
            let among = match term.inside {
                Some(k) => {
                    let inside = run.planted.receivers_of(k);
                    (0..n).map(|i| responds[i] && inside[i]).collect()
                }
                None => responds.to_vec(),
            };
            EffectTermOn { x, among }
        })
        .collect();
    combine_effect_terms(&terms, responds, bin, pve)
}

/// The receptor the run's rows read: the real one, or under a receptor
/// effect its counts lifted ([`lift_receptor`]).
pub(super) struct LiftedReceptor {
    counts: Vec<f64>,
    subunits: Option<Vec<Vec<f64>>>,
}

/// `receptor_effect_pve`'s receptor: in every exposed receiver the effect
/// is planted in (`latent`'s `T*`, competent or not), the real receptor's
/// log rate raised by the planted effect's terms, calibrated as the
/// program's are ([`planted_lift_over`]) to a log-rate variance of
/// `receptor_effect_pve × V` over those receivers within bins, `V` the one
/// the program's effect and noise share: an added Poisson count of the
/// row's bin rate (at least [`R_FLOOR`], so a bin that never detects the
/// receptor can gain it) times `e^ℓ − 1` for a rise, the counts thinned to
/// `e^ℓ` for a fall, from a stream seeded by `seed`. A complex's subunits
/// are each lifted so, its count the scarcest of them. `None`, the real
/// receptor bit for bit, where the effect is 0 or withheld.
fn lift_receptor(
    run: &Run<'_>,
    latent: &LatentExposure,
    receivers: &Receivers,
    seed: u64,
) -> anyhow::Result<Option<LiftedReceptor>> {
    let pve = run.scen.receptor_effect_pve;
    if pve <= 0.0 {
        return Ok(None);
    }
    let (tissue, base) = (run.tissue, run.base);
    let n = tissue.n();
    let reach: Vec<bool> = (0..n).map(|i| run.planted.reaches(i)).collect();
    let lift = planted_lift_over(
        run,
        latent,
        &receivers.u_bin,
        &reach,
        pve * run.log_mean_variance,
    );
    let mut rng = SmallRng::seed_from_u64(seed);
    let (sf, bin) = (&tissue.size_factor, &tissue.identity_bin);
    let mut depth = vec![0.0; n_bins(tissue)];
    for i in 0..n {
        depth[bin[i]] += sf[i];
    }
    let mut lifted = |counts: &[f64]| -> anyhow::Result<Vec<f64>> {
        // each bin's rate per size factor
        let mut sum = vec![0.0; depth.len()];
        for i in 0..n {
            sum[bin[i]] += counts[i];
        }
        let rate: Vec<f64> = (sum.iter().zip(&depth))
            .map(|(s, d)| (s / d.max(1e-300)).max(R_FLOOR))
            .collect();
        (0..n)
            .map(|i| {
                let (c, l) = (counts[i], lift[i]);
                if !latent.t[i] || l == 0.0 {
                    return Ok(c);
                }
                if l > 0.0 {
                    let mean = sf[i] * rate[bin[i]] * l.exp_m1();
                    // nothing to add where the row has no depth
                    if mean <= 0.0 {
                        return Ok(c);
                    }
                    let added = Poisson::new(mean).map_err(|e| {
                        anyhow::anyhow!("receptor lift of row {i}: Poisson mean {mean}: {e}")
                    })?;
                    Ok(c + added.sample(&mut rng))
                } else {
                    // the whole counts thinned, a fraction kept in proportion
                    let (whole, kept) = (c.max(0.0).trunc(), l.exp());
                    let thinned = rand_distr::Binomial::new(whole as u64, kept)
                        .map_err(|e| anyhow::anyhow!("receptor thinning of row {i}: {e}"))?;
                    Ok(thinned.sample(&mut rng) as f64 + (c - whole) * kept)
                }
            })
            .collect()
    };
    Ok(Some(match base.receptor_subunits {
        Some(subunits) => {
            let subunits =
                (subunits.iter().map(|c| lifted(c))).collect::<anyhow::Result<Vec<_>>>()?;
            LiftedReceptor {
                counts: scarcest_subunit(&subunits),
                subunits: Some(subunits),
            }
        }
        None => LiftedReceptor {
            counts: lifted(base.receptor_counts)?,
            subunits: None,
        },
    }))
}

/// One effect term on the rows: its value per row, and the rows it is
/// standardized among.
pub struct EffectTermOn {
    pub x: Vec<f64>,
    pub among: Vec<bool>,
}

/// The planted lift of `terms`: each scaled to unit variance within identity
/// `bin`s over its own rows, their sum scaled by one coefficient to explain
/// `effect_pve` within bins over the `responds` rows ([`effect_coef`]), each
/// term's own coefficient capped at [`MAX_EFFECT_COEF`]; 0 off the
/// responders and for a term that does not vary.
pub fn combine_effect_terms(
    terms: &[EffectTermOn],
    responds: &[bool],
    bin: &[usize],
    effect_pve: f64,
) -> Vec<f64> {
    let n = responds.len();
    let scaled: Vec<(&[f64], f64)> = terms
        .iter()
        .map(|t| {
            (
                t.x.as_slice(),
                within_bin_variance(&t.x, &t.among, bin).sqrt(),
            )
        })
        .filter(|(_, sd)| *sd > 0.0)
        .collect();
    let standardized: Vec<f64> = (0..n)
        .map(|i| scaled.iter().map(|(x, sd)| x[i] / sd).sum())
        .collect();
    let theta = effect_coef(effect_pve, &standardized, responds, bin);
    if theta <= 0.0 {
        return vec![0.0; n];
    }
    let coefs: Vec<f64> = scaled
        .iter()
        .map(|(_, sd)| (theta / sd).min(MAX_EFFECT_COEF))
        .collect();
    (0..n)
        .map(|i| {
            if responds[i] {
                scaled.iter().zip(&coefs).map(|((x, _), c)| c * x[i]).sum()
            } else {
                0.0
            }
        })
        .collect()
}

/// The variance of `x` within identity bins over the rows `among`: each row
/// less its bin's mean, squared and averaged; 0 over no rows.
pub fn within_bin_variance(x: &[f64], among: &[bool], bin: &[usize]) -> f64 {
    let nb = bin.iter().copied().max().map_or(0, |b| b + 1);
    let (mut sum, mut cnt) = (vec![0.0; nb], vec![0usize; nb]);
    for i in (0..x.len()).filter(|&i| among[i]) {
        sum[bin[i]] += x[i];
        cnt[bin[i]] += 1;
    }
    let (mut ss, mut n) = (0.0, 0usize);
    for i in (0..x.len()).filter(|&i| among[i]) {
        ss += (x[i] - sum[bin[i]] / cnt[bin[i]] as f64).powi(2);
        n += 1;
    }
    ss / n.max(1) as f64
}

/// Share of competent receivers whose seen exposure is not their true exposure.
fn misclassified_share(comp: &[bool], seen: &[bool], truth: &[bool]) -> f64 {
    let k = comp.iter().filter(|&&c| c).count();
    let miss = (0..comp.len())
        .filter(|&i| comp[i] && seen[i] != truth[i])
        .count();
    miss as f64 / k.max(1) as f64
}

/// Log-rate noise of a program gene: what the effect's and the field's
/// shares leave of its variance.
fn log_rate_noise(effect_pve: f64, field_pve: f64) -> f64 {
    (1.0 - effect_pve - field_pve.abs()).max(0.0)
}

/// The effect's log-rate coefficient: `√effect_pve` over the standard
/// deviation of the exposure term `x` (true exposure × the bin's share × the
/// dose share) across responding receivers, centred within identity bin, so
/// it explains `effect_pve` of a gene's log-rate variance beyond the cell type;
/// at most [`MAX_EFFECT_COEF`], where the exposure term barely varies.
pub fn effect_coef(effect_pve: f64, x: &[f64], responds: &[bool], bin: &[usize]) -> f64 {
    if effect_pve <= 0.0 {
        return 0.0;
    }
    let var = within_bin_variance(x, responds, bin);
    if var > 0.0 {
        (effect_pve / var).sqrt().min(MAX_EFFECT_COEF)
    } else {
        0.0
    }
}

/// One run of `scen` on `base`, with the pair's shared ingredients
/// computed once ([`super::SimShared`]); see the module doc.
pub fn simulate(
    tissue: &Tissue,
    base: &SimBase<'_>,
    shared: &SimShared<'_>,
    scen: &Scenario,
    opts: &EffectOpts,
    seed: u64,
) -> anyhow::Result<SimRow> {
    let start = std::time::Instant::now();
    let opts = &EffectOpts {
        keep_arm_weights: true,
        ..*opts
    };
    let n = tissue.n();
    let bin = &tissue.identity_bin;
    let nb = n_bins(tissue);
    let ng = base.target_weights.len();
    scen.validate()?;
    scen.check_reads(tissue.field_methods.read)?;
    anyhow::ensure!(ng > 0, "the program has no genes");
    anyhow::ensure!(
        base.target_bin_means.len() == nb * ng,
        "program bin means are {} long, expected {nb} bins × {ng} genes",
        base.target_bin_means.len()
    );
    let seed = mix_seed(seed, scen.rep as u64);
    let f = match shared.field {
        Some(f) => f.into(),
        None => confounding(
            tissue,
            base.confounder_gene,
            shared.gene_fields,
            scen,
            mix_seed(seed, 1),
        )?
        .into(),
    };
    // the planted region's line label and rows
    let region_scope = scen
        .region
        .map(|code| tissue.region_scope(code))
        .transpose()?;
    let region_rows = region_scope.map(|(_, rows)| rows);
    let effect = scen.effect_pve > 0.0;
    // the groups the effects are planted in, the program's or the
    // receptor's; the others are only read. A group carrying the receptor
    // effect alone reads with sign 0, lra's truth there 0.
    let plants = effect || scen.receptor_effect_pve > 0.0;
    let planting = (
        shared.communities.filter(|c| c.plant.is_some()),
        shared.cell_types.filter(|c| c.max_causal.is_some()),
    );
    let planted = match (region_rows, planting.0, planting.1) {
        (Some(rows), None, None) => Planted::Region(tissue.mask(rows)),
        (None, Some(c), None) => Planted::LinkCommunities {
            c,
            causal: c.causal(plants, seed),
        },
        (None, None, Some(c)) => Planted::CellTypes {
            c,
            causal: c.causal(plants, seed),
        },
        (None, None, None) => Planted::Everywhere,
        _ => anyhow::bail!(
            "an effect is planted in a region, through link communities or in cell types: one"
        ),
    };
    let signs = planted.signs(shared.effect_sign_mix, seed);
    let pooled = match scen.composition {
        Composition::Keep => None,
        Composition::Off => Some(Pooled::new(tissue, base, mix_seed(seed, 8))?),
    };
    // `V` of the reference groups at the shares the receivers draw them at
    let (log_mean_variance, mixtures_carry_noise) = match shared.reference_data {
        Some(r) if r.log_mean_variance_within > 0.0 => {
            let v = (pooled.as_ref()).map_or(r.log_mean_variance_within, |p| {
                r.log_mean_variance_at(&p.shares)
            });
            (v, true)
        }
        _ => (1.0, false),
    };
    // the reference groups' mixtures carry the noise's share of `V`, all of
    // their spread being `V`
    let noise_share = log_rate_noise(
        scen.noise_effect_pve.unwrap_or(scen.effect_pve),
        scen.response_field_pve,
    );
    let reference_counts = shared
        .reference_data
        .map(|r| r.count_distributions_keeping(noise_share));
    let mut run = Run {
        tissue,
        base,
        scen,
        opts,
        seed,
        f,
        planted,
        signs,
        log_mean_variance,
        noise_var: noise_share * log_mean_variance,
        mixtures_carry_noise,
        pooled,
        receptor: None,
        export: shared.export,
    };

    // The ligand and the program draw from this one stream, ligand first.
    let mut rng = SmallRng::seed_from_u64(mix_seed(seed, 2));
    let ligand = draw_ligand(&run, shared, &mut rng);
    let receivers = who_responds(&run, &ligand, run.base.competent);
    let latent = latent_exposure(&run, &ligand.rate, &receivers.comp);
    // The pooled scope, and the planted region's when there is one.
    let scope_rows: Vec<Vec<u32>> = std::iter::once(tissue.scope_rows[0].as_slice())
        .chain(region_rows)
        .map(<[u32]>::to_vec)
        .collect();
    let rows = Rows {
        scope_rows: &scope_rows,
        ..Rows::cells(tissue)
    };
    let beta = log_rate_coef(scen.response_field_pve * run.log_mean_variance);
    let lifts = sign_lifts(&run.f, beta, &run.program_marker(&ligand.marker), bin);
    let ProgramResponses {
        y_seen,
        y1,
        y0,
        bleed,
    } = draw_program(
        &run,
        &lifts,
        &latent,
        &receivers,
        shared.reference_data.zip(reference_counts.as_ref()),
        &mut rng,
    );
    // the receptor the rows read, and whom the estimator calls competent:
    // under `reread`, read again from the lifted receptor (the marker type
    // kept), as lra reads real data where the ligand induces its receptor
    run.receptor = lift_receptor(&run, &latent, &receivers, mix_seed(seed, 9))?;
    // (an unlifted receptor reads as before: nothing to read again)
    let reread = (scen.competence == Competence::Reread && run.receptor.is_some()).then(|| {
        let read = competent_receivers(tissue, run.receptor_counts(), opts);
        with_marker(&run, &ligand, read)
    });
    let comp: &Vec<bool> = reread.as_ref().unwrap_or(&receivers.comp);
    // what the estimator sees: its own exposure rule on the detected counts,
    // its own threshold read over the competent receivers its arms count
    let ligand_exposure = Exposure::build(tissue, &ligand.counts, run.opts);
    let exposure: &Exposure =
        &pair_exposure(rows, &ligand_exposure, std::slice::from_ref(comp), run.opts);
    let misclassified = misclassified_share(comp, &exposure.t, &latent.t);

    let response = Response::new(tissue, y_seen, &bleed);

    let fit = PairFit {
        ex: exposure,
        responses: std::slice::from_ref(&response),
        levels: std::slice::from_ref(comp),
        opts,
    };
    let (avg, records) = read_rows(tissue, rows, &fit)?;
    let outcomes = Outcomes {
        y1: &y1,
        y0: &y0,
        t_star: &latent.t,
        dose: &exposure.dose,
    };
    let (truth, truth_exposed) = effect_truths(&outcomes, comp, &avg, opts, 0);
    // Who truly responds to the drawn effect: the exposed responders, none
    // in a null run (no effect drawn), whatever the planting reaches, as the
    // group plantings draw no causal group without an effect.
    let affected: Vec<bool> = (0..n)
        .map(|i| effect && latent.t[i] && receivers.responds[i])
        .collect();
    // every link community and receiver cell type, each fitted on its own
    // as stratified `lra` fits it, whichever the effect was planted in
    let (link_communities, cell_types) = GroupReads {
        run: &run,
        counts: &ligand.counts,
        pooled: exposure,
        comp,
        response: &response,
        outcomes: &outcomes,
        affected: &affected,
    }
    .every(shared);
    // The whole tissue as a stratum: the pooled row regular `lra` writes,
    // with its truths. A planted pair's sign is its truth's (the groups
    // planted in may differ in sign, --effect-sign-mix); a null pair (no
    // effect drawn) has none.
    let sign = match effect {
        true if truth.is_finite() && truth != 0.0 => truth.signum(),
        true => 1.0,
        false => 0.0,
    };
    let whole = StratumRead {
        stratum: StratumKey::Whole,
        sign,
        truth,
        truth_exposed,
        reached_share: reached_share(comp, &affected),
        row: run_row(
            &run,
            ((ALL_SECTIONS, Scope::All), None, &tissue.scope_rows[0]),
            &ligand.counts,
            exposure,
            &response,
            comp,
            (avg.scopes[0], records[0]),
        ),
    };
    // The planted region as a stratum: its row of the pooled fit, as `lra
    // --region` writes a region's row, with the region's truths; its sign the
    // region's one term's (+1) for a planted pair, none for a null pair.
    let planted_region = match (&run.planted, scen.region, region_scope) {
        (Planted::Region(inside), Some(code), Some((label, rows_in_region))) => {
            let comp_in: Vec<bool> = (0..n).map(|i| comp[i] && inside[i]).collect();
            let (truth, truth_exposed) = effect_truths(&outcomes, &comp_in, &avg, opts, 1);
            Some(StratumRead {
                stratum: StratumKey::PlantedRegion(code),
                sign: if effect { run.signs[0] } else { 0.0 },
                truth,
                truth_exposed,
                reached_share: reached_share(&comp_in, &affected),
                row: run_row(
                    &run,
                    ((label, Scope::Region(code)), None, rows_in_region),
                    &ligand.counts,
                    exposure,
                    &response,
                    comp,
                    (avg.scopes[1], records[1]),
                ),
            })
        }
        _ => None,
    };
    Ok(SimRow {
        ligand: base.ligand.into(),
        receptor: base.receptor.into(),
        scenario: *scen,
        misclassified,
        seconds: start.elapsed().as_secs_f64(),
        strata: std::iter::once(whole)
            .chain(planted_region)
            .chain(link_communities)
            .chain(cell_types)
            .collect(),
        causal_link_communities: match &run.planted {
            Planted::LinkCommunities { c, causal } => causal
                .iter()
                .filter_map(|&k| c.communities[k].link_community())
                .collect(),
            _ => Vec::new(),
        },
        field_sha256: shared.field.map(|_| field_sha256(&run.f).into()),
    })
}
