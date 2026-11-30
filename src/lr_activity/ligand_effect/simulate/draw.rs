//! Drawing counts and running one simulated pair.

use super::calibrate::{marker_bins, n_bins, receivers_by_bin, Producers, SimBase, MARKER_LIFT};
use super::communities::SimCommunities;
use super::fields::{confounding, field_sha256, SimShared};
use super::reference_data::{CountDistributions, ReferenceProgramGenes};
use super::row::{CommunityRead, RegionRead, SimRow};
use super::scenario::{Scenario, MAX_EFFECT_COEF};
use crate::lr_activity::ligand_effect::association::marginal_correlation;
use crate::lr_activity::ligand_effect::averaging::abf_weights;
use crate::lr_activity::ligand_effect::baselines::{baselines, Baselines};
use crate::lr_activity::ligand_effect::contacts::Contacts;
use crate::lr_activity::ligand_effect::dose::{
    choose_threshold, exposed, receiver_doses, Exposure,
};
use crate::lr_activity::ligand_effect::effects::Sensitivity;
use crate::lr_activity::ligand_effect::fits::Rows;
use crate::lr_activity::ligand_effect::inference::Estimate;
use crate::lr_activity::ligand_effect::jackknife::{jackknife, scope_tiles, Jackknife, PairFit};
use crate::lr_activity::ligand_effect::options::EffectOpts;
use crate::lr_activity::ligand_effect::overlap::FoldStarts;
use crate::lr_activity::ligand_effect::response::{expected_bleed, Response};
use crate::lr_activity::ligand_effect::thresholds::{
    over_thresholds, thresholds, ThresholdAverage,
};
use crate::lr_activity::ligand_effect::tissue::{CommunityView, Tissue};
use legume_numeric::matrix::rand_util::mix_seed;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Poisson, StandardNormal};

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
    /// Where the effect is planted.
    planted: Planted<'a>,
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
        }
    }

    /// The receivers of causal link community `k`.
    fn receivers_of(&self, k: usize) -> &[bool] {
        match self {
            Planted::LinkCommunities { c, .. } => &c.communities[k].view.community.in_community,
            _ => unreachable!("only a link community's term names one"),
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

fn latent_exposure(run: &Run<'_>, rate: &[f64]) -> LatentExposure {
    let tissue = run.tissue;
    let n = tissue.n();
    // under causal link communities, each one's dose through its carrying
    // links, its threshold rule read over its receivers' doses, as the
    // estimator reads it over the receivers it fits
    let doses: Vec<(&Contacts, Option<usize>)> = match &run.planted {
        Planted::LinkCommunities { c, causal } => causal
            .iter()
            .map(|&k| (&c.communities[k].carrying, Some(k)))
            .collect(),
        _ => vec![(&tissue.contacts, None)],
    };
    let mut t = vec![false; n];
    let terms = doses
        .into_iter()
        .map(|(contacts, inside)| {
            let dose = contacts.sum(rate);
            let rows = inside.map(|k| run.planted.receivers_of(k));
            let tau = choose_threshold(&receiver_doses(&dose, rows), run.opts);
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

/// What the estimator sees: the detected ligand's exposure, and the baselines.
struct SeenByEstimator {
    exposure: Exposure,
    baselines: Baselines,
    baseline_seconds: f64,
}

/// The detected counts; the estimator's own exposure rule on them; and the
/// co-expression baselines on the same counts.
fn seen_by_estimator(run: &Run<'_>, ligand_counts: &[f64]) -> SeenByEstimator {
    let (tissue, base, opts) = (run.tissue, run.base, run.opts);
    let exposure = Exposure::build(tissue, ligand_counts, opts);

    // The receptor is the real one: the hidden field never touches it, so
    // competence is a fixed set of identity bins.
    let clock = std::time::Instant::now();
    let coexpression_baselines = baselines(
        tissue,
        ligand_counts,
        base.receptor_counts,
        mix_seed(run.seed, 8),
    );
    let baseline_seconds = clock.elapsed().as_secs_f64();
    SeenByEstimator {
        exposure,
        baselines: coexpression_baselines,
        baseline_seconds,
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
    let comp: Vec<bool> = (0..n)
        .map(|i| competent[i] || (scen.marker && marker[bin[i]]))
        .collect();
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
struct GeneCounts {
    obs: Vec<f64>,
    c1: Vec<f64>,
    c0: Vec<f64>,
}

impl GeneCounts {
    fn new(n: usize) -> Self {
        Self {
            obs: vec![0.0; n],
            c1: vec![0.0; n],
            c0: vec![0.0; n],
        }
    }
}

/// What every gene of a program is drawn on: the field's and markers'
/// lifts by sign ([`sign_lifts`]), the true exposure, and each receiver's
/// planted log-rate lift under `T*` before the gene's sign
/// (`θ · u_bin · dose share`), zero for a receiver that does not respond.
struct ProgramDraw<'a> {
    lifts: &'a [Vec<f64>; 2],
    latent: &'a LatentExposure,
    planted: &'a [f64],
}

/// A program gene the reference data has: the reference data, the run's
/// count distributions of it, the gene's position in it, and the receivers'
/// copula factors.
#[derive(Clone, Copy)]
struct ReferenceGene<'a> {
    r: &'a ReferenceProgramGenes,
    counts: &'a CountDistributions,
    j: usize,
    factors: &'a [f64],
}

/// Draw gene `g`'s counts from one shared uniform per receiver, so that
/// potential counts differ by the effect alone; from the reference data when
/// it has the gene.
fn draw_gene(
    run: &Run<'_>,
    g: usize,
    d: &ProgramDraw<'_>,
    reference_data: Option<ReferenceGene<'_>>,
    c: &mut GeneCounts,
    rng: &mut SmallRng,
) {
    let (lifts, latent, planted) = (d.lifts, d.latent, d.planted);
    let (tissue, base) = (run.tissue, run.base);
    let (sf, bin) = (&tissue.size_factor, &tissue.identity_bin);
    let ng = base.target_weights.len();
    let w = base.target_weights[g];
    let s = if w < 0.0 { -1.0 } else { 1.0 };
    let lift = &lifts[(w < 0.0) as usize];
    let noise_var = run.noise_var;
    // under reference data whose groups show no spread to carry the noise,
    // log-mean noise beside the copula: iid, rescaled to exactly `noise_var`
    // within identity bins
    let reference_noise = reference_data
        .filter(|_| !run.mixtures_carry_noise)
        .map(|_| exact_noise_lift(rng, noise_var, bin));
    let rank = reference_data.map_or(0, |x| x.r.copula_rank());
    for i in 0..tissue.n() {
        let b = bin[i];
        let tissue_mean = sf[i] * base.target_bin_means[b * ng + g] * lift[i];
        // the receiver's quantile and its mean before the effect: through the
        // reference data's copula, its spread its own; or a uniform and the
        // log-normal noise
        let (u, mean) = match reference_data {
            Some(x) => {
                let own: f64 = StandardNormal.sample(rng);
                let factors = x.factors.get(i * rank..(i + 1) * rank).unwrap_or(&[]);
                let noise = reference_noise.as_ref().map_or(1.0, |lift| lift[i]);
                (
                    crate::simulate::draw::phi(x.r.copula_latent(x.j, factors, own)),
                    tissue_mean * noise,
                )
            }
            None => {
                let noise = noise_lift(rng, noise_var);
                let u: f64 = rng.random();
                (u, tissue_mean * noise)
            }
        };
        let th = s * planted[i];
        let q = |l: f64| match reference_data {
            Some(x) => {
                x.r.count_at_quantile(x.counts, b, x.j, u, mean * l.exp(), poisson_quantile)
            }
            None => poisson_quantile(u, mean * l.exp()),
        };
        let hi = q(th);
        let lo = if th == 0.0 { hi } else { q(0.0) };
        c.c1[i] = hi;
        c.c0[i] = lo;
        c.obs[i] = if latent.t[i] { hi } else { lo };
    }
}

/// The program's responses: as observed (`y_seen`), and potential in `T*`
/// (`y1`, `y0`), with the estimator's bleed covariate.
struct ProgramResponses {
    y_seen: Vec<f64>,
    y1: Vec<f64>,
    y0: Vec<f64>,
    bleed: Vec<f64>,
}

impl ProgramResponses {
    fn new(n: usize) -> Self {
        Self {
            y_seen: vec![0.0; n],
            y1: vec![0.0; n],
            y0: vec![0.0; n],
            bleed: vec![0.0; n],
        }
    }

    /// Accumulate a gene of weight `w`.
    fn add_gene(&mut self, run: &Run<'_>, w: f64, bin_cells: &[usize], c: &GeneCounts) {
        let tissue = run.tissue;
        let (sf, bin) = (&tissue.size_factor, &tissue.identity_bin);
        // The bleed covariate from the observed counts, as
        // [`super::super::response::program_columns`] reads them: bin means,
        // then expected neighbour counts.
        let mut m = vec![0.0; bin_cells.len()];
        for (i, s) in sf.iter().enumerate() {
            let obs = c.obs[i] / s;
            self.y_seen[i] += w * obs.ln_1p();
            self.y1[i] += w * (c.c1[i] / s).ln_1p();
            self.y0[i] += w * (c.c0[i] / s).ln_1p();
            m[bin[i]] += obs;
        }
        for (mb, &k) in m.iter_mut().zip(bin_cells) {
            *mb /= k.max(1) as f64;
        }
        for (o, x) in self
            .bleed
            .iter_mut()
            .zip(expected_bleed(&m, bin, &tissue.contacts, sf))
        {
            *o += w * x;
        }
    }

    fn divide_by(&mut self, total_w: f64) {
        for v in [
            &mut self.y_seen,
            &mut self.y1,
            &mut self.y0,
            &mut self.bleed,
        ] {
            for x in v.iter_mut() {
                *x /= total_w;
            }
        }
    }
}

/// The program, gene by gene.
fn draw_program(
    run: &Run<'_>,
    lifts: &[Vec<f64>; 2],
    latent: &LatentExposure,
    receivers: &Receivers,
    reference_data: Option<(&ReferenceProgramGenes, &CountDistributions)>,
    rng: &mut SmallRng,
) -> ProgramResponses {
    let (tissue, weights) = (run.tissue, run.base.target_weights);
    let n = tissue.n();
    let bin_cells = receivers_by_bin(tissue);
    let planted = planted_lift(run, latent, receivers);
    let mut counts = GeneCounts::new(n);
    let mut out = ProgramResponses::new(n);
    // under reference data, each receiver's copula factors, drawn first,
    // when one of the program's genes is in the copula
    let reference_data = reference_data.zip(run.base.reference_position_of_target);
    let any_copula_gene = reference_data
        .is_some_and(|((r, _), position)| position.iter().flatten().any(|&j| r.in_copula(j)));
    let copula_factors: Vec<f64> = match reference_data {
        Some(((r, _), _)) if any_copula_gene => (0..n * r.copula_rank())
            .map(|_| StandardNormal.sample(rng))
            .collect(),
        _ => Vec::new(),
    };
    let d = ProgramDraw {
        lifts,
        latent,
        planted: &planted,
    };
    for (g, &w) in weights.iter().enumerate() {
        let gene_in_reference_data = reference_data.and_then(|((r, counts), position)| {
            position[g].map(|j| ReferenceGene {
                r,
                counts,
                j,
                factors: &copula_factors,
            })
        });
        draw_gene(run, g, &d, gene_in_reference_data, &mut counts, rng);
        out.add_gene(run, w, &bin_cells, &counts);
    }
    let total_w: f64 = weights.iter().map(|w| w.abs()).sum::<f64>().max(1e-12);
    out.divide_by(total_w);
    out
}

/// Each receiver's planted log-rate lift under `T*`, before a gene's sign:
/// each effect term ([`LatentExposure::terms`]) times its bin's share, scaled
/// to unit variance within identity bins among the responders it is
/// standardized among (a link community's own), so no community swamps
/// another; one coefficient then scales their sum to explain `effect_pve`
/// among all responders ([`effect_coef`]), each term's own coefficient capped
/// at [`MAX_EFFECT_COEF`]. With one term this is the term's own calibration.
/// Zero for a receiver that does not respond.
fn planted_lift(run: &Run<'_>, latent: &LatentExposure, receivers: &Receivers) -> Vec<f64> {
    let tissue = run.tissue;
    let (n, bin) = (tissue.n(), &tissue.identity_bin);
    let responds = &receivers.responds;
    let terms: Vec<EffectTermOn> = latent
        .terms
        .iter()
        .map(|term| {
            let x = (0..n)
                .map(|i| term.x[i] * receivers.u_bin[bin[i]])
                .collect();
            let among = match term.inside {
                Some(k) => {
                    let inside = run.planted.receivers_of(k);
                    (0..n).map(|i| responds[i] && inside[i]).collect()
                }
                None => responds.clone(),
            };
            EffectTermOn { x, among }
        })
        .collect();
    combine_effect_terms(
        &terms,
        responds,
        bin,
        run.scen.effect_pve * run.log_mean_variance,
    )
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

/// `effect` contrasted between the seen arms `t` over the competent receivers,
/// each arm's mean under `weight`. An empty arm has no contrast.
pub fn seen_contrast(effect: &[f64], t: &[bool], comp: &[bool], weight: &[f64]) -> f64 {
    let (mut num, mut den) = ([0.0; 2], [0.0; 2]);
    for i in (0..effect.len()).filter(|&i| comp[i]) {
        let arm = t[i] as usize;
        num[arm] += weight[i] * effect[i];
        den[arm] += weight[i];
    }
    if den[0] > 0.0 && den[1] > 0.0 {
        num[1] / den[1] - num[0] / den[0]
    } else {
        f64::NAN
    }
}

/// A pair's estimands over the exposure thresholds on `rows`, as `lra` reads
/// them: at the curve's thresholds unless one is fixed (no curve read then),
/// the pooled row's estimators on the tile jackknife.
fn read_rows(
    tissue: &Tissue,
    rows: Rows<'_>,
    fit: &PairFit<'_>,
) -> anyhow::Result<ThresholdAverage> {
    let opts = fit.opts;
    let taus = if opts.threshold.is_none() {
        thresholds(fit.ex, fit.levels, opts)
    } else {
        Vec::new()
    };
    let tiles = scope_tiles(tissue, rows);
    let jack_rows = Rows {
        jackknife: Some(&tiles),
        ..rows
    };
    let mut avg = over_thresholds(
        jack_rows,
        fit,
        &taus,
        Sensitivity::STEPS,
        FoldStarts::default(),
    )?;
    if let Some(j) = avg.jackknife.first().copied() {
        j.apply(&mut avg.scopes[0], true);
    }
    Ok(avg)
}

/// What a run is read on: its drawn ligand counts, competent receivers and
/// response.
type Drawn<'a> = (&'a [f64], &'a [bool], &'a Response);

/// The run on `view` as `--link-community` reads it: the exposure seen
/// through its links, its competent receivers alone, its pooled row
/// ([`read_rows`]), against the truths of its own arms. `causal` says
/// whether the effect was planted through its links. A fit that fails is a
/// read without an estimate, as `lra` reports a pair it cannot fit: the run
/// keeps its other reads.
fn read_community(
    run: &Run<'_>,
    (view, causal): (&CommunityView, bool),
    (counts, comp, response): Drawn<'_>,
    outcomes: &Outcomes<'_>,
) -> CommunityRead {
    let (tissue, opts) = (run.tissue, run.opts);
    let inside = &view.community.in_community;
    let exposure = Exposure::build_through(
        tissue,
        (&view.community.exposure_contacts, Some(inside)),
        counts,
        opts,
    );
    let comp: Vec<bool> = comp.iter().zip(inside).map(|(&c, &i)| c && i).collect();
    let fit = PairFit {
        ex: &exposure,
        responses: std::slice::from_ref(response),
        levels: std::slice::from_ref(&comp),
        opts,
    };
    let rows = Rows {
        scope_rows: std::slice::from_ref(&view.parts.scope_rows[0]),
        ..view.rows()
    };
    let link_community = view.community.link_community;
    let read = read_rows(tissue, rows, &fit).map(|avg| {
        let outcomes = Outcomes {
            dose: &exposure.dose,
            ..*outcomes
        };
        let (truth, truth_exposed) = effect_truths(&outcomes, &comp, &avg, opts, 0);
        let e = avg.scopes[0];
        (truth, truth_exposed, e.competent, e.outcome)
    });
    let (truth, truth_exposed, estimate, outcome) = read.unwrap_or_else(|e| {
        log::warn!(
            "{}-{} on link community {link_community}: {e:#}",
            run.base.ligand,
            run.base.receptor
        );
        let none = Estimate::nan(0, 0);
        (f64::NAN, f64::NAN, none, none)
    });
    CommunityRead {
        link_community,
        causal,
        truth,
        truth_exposed,
        estimate,
        outcome,
    }
}

/// A run's potential outcomes, true exposure and seen dose, per receiver:
/// what its truths are read from.
#[derive(Clone, Copy)]
struct Outcomes<'a> {
    y1: &'a [f64],
    y0: &'a [f64],
    t_star: &'a [bool],
    dose: &'a [f64],
}

/// [`SimRow::truth`] and [`SimRow::truth_exposed`] of scope `scope` of
/// `avg`, whose competent receivers are `comp`.
fn effect_truths(
    o: &Outcomes<'_>,
    comp: &[bool],
    avg: &ThresholdAverage,
    opts: &EffectOpts,
    scope: usize,
) -> (f64, f64) {
    let Outcomes {
        y1,
        y0,
        t_star,
        dose,
    } = *o;
    let averaged = if opts.threshold.is_some() {
        1
    } else {
        avg.points.len()
    };
    let realized: Vec<f64> = (0..y1.len())
        .map(|i| if t_star[i] { y1[i] - y0[i] } else { 0.0 })
        .collect();
    let parts: Vec<_> = avg.scope_points[..averaged]
        .iter()
        .map(|p| p[scope])
        .collect();
    let (weights, _) = abf_weights(&parts, opts.abf_prior_scale);
    let truth = if weights.is_empty() {
        f64::NAN
    } else {
        weights
            .iter()
            .map(|&(k, w)| {
                let t = exposed(dose, avg.points[k].tau);
                w * seen_contrast(&realized, &t, comp, &avg.arm_weights[k])
            })
            .sum()
    };
    let among: Vec<bool> = (0..y1.len()).map(|i| comp[i] && t_star[i]).collect();
    (truth, sample_effect(y1, y0, &among))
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
    let region_rows = scen
        .region
        .map(|code| tissue.region_rows(code))
        .transpose()?;
    let communities = shared.communities;
    let planted = match (region_rows, communities) {
        (Some(_), Some(_)) => {
            anyhow::bail!("an effect is planted in a region or through a link community, not both")
        }
        (Some(rows), None) => Planted::Region(tissue.mask(rows)),
        (None, Some(c)) => Planted::LinkCommunities {
            c,
            causal: c.causal(scen.effect_pve > 0.0, seed),
        },
        (None, None) => Planted::Everywhere,
    };
    let (log_mean_variance, mixtures_carry_noise) = match shared.reference_data {
        Some(r) if r.log_mean_variance_within > 0.0 => (r.log_mean_variance_within, true),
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
    let run = Run {
        tissue,
        base,
        scen,
        opts,
        seed,
        f,
        planted,
        log_mean_variance,
        noise_var: noise_share * log_mean_variance,
        mixtures_carry_noise,
    };

    // The ligand and the program draw from this one stream, ligand first.
    let mut rng = SmallRng::seed_from_u64(mix_seed(seed, 2));
    let ligand = draw_ligand(&run, shared, &mut rng);
    let latent = latent_exposure(&run, &ligand.rate);
    let seen = seen_by_estimator(&run, &ligand.counts);
    let exposure = &seen.exposure;
    let receivers = who_responds(&run, &ligand, run.base.competent);
    let comp = &receivers.comp;

    let beta = log_rate_coef(scen.response_field_pve * run.log_mean_variance);
    let lifts = sign_lifts(&run.f, beta, &ligand.marker, bin);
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
    let misclassified = misclassified_share(comp, &exposure.t, &latent.t);

    let response = Response::new(tissue, y_seen, &bleed);

    // The pooled scope, and the planted region's when there is one.
    let scope_rows: Vec<Vec<u32>> = std::iter::once(tissue.scope_rows[0].as_slice())
        .chain(region_rows)
        .map(<[u32]>::to_vec)
        .collect();
    let rows = Rows {
        scope_rows: &scope_rows,
        ..Rows::cells(tissue)
    };
    let fit = PairFit {
        ex: exposure,
        responses: std::slice::from_ref(&response),
        levels: std::slice::from_ref(comp),
        opts,
    };
    let mut avg = read_rows(tissue, rows, &fit)?;
    // The planted region's row is jackknifed in every run, as `lra` would a
    // region row near significance: the benchmark measures the widened row.
    let jack = match region_rows {
        Some(_) => {
            let j = jackknife(rows, tissue, &scope_rows[1], &fit)?;
            j.widen(&mut avg.scopes[1]);
            j
        }
        None => Jackknife::NONE,
    };
    let e = avg.scopes[0];
    let outcomes = Outcomes {
        y1: &y1,
        y0: &y0,
        t_star: &latent.t,
        dose: &exposure.dose,
    };
    let (truth, truth_exposed) = effect_truths(&outcomes, comp, &avg, opts, 0);
    // the planted region's row, when the effect was planted in one
    let region = match &run.planted {
        Planted::Region(inside) => Some(inside),
        _ => None,
    }
    .map(|inside| {
        let comp_in: Vec<bool> = (0..n).map(|i| comp[i] && inside[i]).collect();
        let (truth, truth_exposed) = effect_truths(&outcomes, &comp_in, &avg, opts, 1);
        RegionRead {
            truth,
            truth_exposed,
            estimate: avg.scopes[1].competent,
            versus_rest: avg.scopes[1].versus_rest,
            jackknife: jack,
        }
    });
    // under a planted link community, the run on it and on the other one
    let drawn = (ligand.counts.as_slice(), comp.as_slice(), &response);
    // under causal link communities, the run on every community it reads
    let link_communities = match &run.planted {
        Planted::LinkCommunities { c, causal } => c
            .read(causal)
            .into_iter()
            .map(|k| {
                let view = (&c.communities[k].view, causal.contains(&k));
                read_community(&run, view, drawn, &outcomes)
            })
            .collect(),
        _ => Vec::new(),
    };
    let comp_rows: Vec<u32> = (0..n as u32).filter(|&i| comp[i as usize]).collect();
    let log_dose: Vec<f64> = exposure.dose.iter().map(|d| d.ln_1p()).collect();
    let marginal_cor = marginal_correlation(&response.y, &log_dose, &comp_rows, rows.cf);
    Ok(SimRow {
        ligand: base.ligand.into(),
        receptor: base.receptor.into(),
        scenario: *scen,
        truth,
        truth_exposed,
        estimate: e.competent,
        marginal_cor,
        unadj: e.unadj,
        ipw: e.ipw,
        outcome: e.outcome,
        incompetent: e.incompetent,
        steps: e.steps,
        contrast: e.effect,
        misclassified,
        baselines: seen.baselines,
        seconds: start.elapsed().as_secs_f64(),
        baseline_seconds: seen.baseline_seconds,
        region,
        link_communities,
        causal_link_communities: match &run.planted {
            Planted::LinkCommunities { c, causal } => causal
                .iter()
                .map(|&k| c.communities[k].view.community.link_community)
                .collect(),
            _ => Vec::new(),
        },
        field_sha256: shared.field.map(|_| field_sha256(&run.f).into()),
    })
}
