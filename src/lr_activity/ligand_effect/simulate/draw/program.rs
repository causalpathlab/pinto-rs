//! The program genes of a run: each drawn from the reference data's count
//! distribution for its cell group, or from the tissue's bin means, with the
//! run's effect and field on its log rate.

use super::*;

pub(super) struct GeneCounts {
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
pub(super) struct ProgramDraw<'a> {
    lifts: &'a [Vec<f64>; 2],
    latent: &'a LatentExposure,
    planted: &'a [f64],
}

/// A program gene the reference data has: the reference data, the run's
/// count distributions of it, the gene's position in it, and the receivers'
/// copula factors.
#[derive(Clone, Copy)]
pub(super) struct ReferenceGene<'a> {
    r: &'a ReferenceProgramGenes,
    counts: &'a CountDistributions,
    j: usize,
    factors: &'a [f64],
}

/// Draw gene `g`'s counts from one shared uniform per receiver, so that
/// potential counts differ by the effect alone; from the reference data when
/// it has the gene.
pub(super) fn draw_gene(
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
        let tissue_mean = sf[i] * run.baseline(b, g) * lift[i];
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
            Some(x) => (x.r).count_at_quantile(
                x.counts,
                run.shape_bin(i),
                x.j,
                u,
                mean * l.exp(),
                poisson_quantile,
            ),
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
pub(super) struct ProgramResponses {
    pub(super) y_seen: Vec<f64>,
    pub(super) y1: Vec<f64>,
    pub(super) y0: Vec<f64>,
    pub(super) bleed: Vec<f64>,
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
pub(super) fn draw_program(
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
