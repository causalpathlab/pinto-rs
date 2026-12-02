//! An estimate with its standard error, and the t and normal reference it is
//! read against.

use legume_numeric::continuous_distribution::{
    ContinuousDistributionSymmetricAboutZero, StandardNormalDistribution, StudentTDistribution,
};

/// The `df` of a not-estimable estimate whose rows lie in fewer than two
/// variance clusters, so the warnings can say why.
pub const ONE_CLUSTER_DF: f64 = 0.0;

/// One subgroup's estimate.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug)]
pub struct Estimate {
    pub theta: f64,
    pub se: f64,
    pub n: usize,
    pub n_treated: usize,
    /// Mean overlap weight; 0.25 is perfect balance, near 0 means the
    /// subgroup's exposure was nearly determined by its confounders.
    pub mean_h: f64,
    /// Kish effective sample size of the overlap weights.
    pub ess: f64,
    /// Degrees of freedom of the t reference: the effective clusters
    /// carrying the estimate minus one ([`effective_clusters`]); after
    /// Rubin's rules, Barnard & Rubin's.
    pub df: f64,
}

impl Estimate {
    /// No estimate, and no counts: what an older record without one reads.
    pub fn missing() -> Self {
        Self::nan(0, 0)
    }

    pub fn nan(n: usize, n_treated: usize) -> Self {
        Self {
            theta: f64::NAN,
            se: f64::NAN,
            n,
            n_treated,
            mean_h: f64::NAN,
            ess: f64::NAN,
            df: f64::NAN,
        }
    }

    pub fn z(&self) -> f64 {
        self.theta / self.se
    }

    /// Two-sided p of `θ = 0` against the t reference; NaN stays NaN.
    pub fn p(&self) -> f64 {
        t_two_sided_p(self.z(), self.df)
    }

    /// The two-sided 5% critical value of the t reference.
    pub fn crit(&self) -> f64 {
        t_crit_975(self.df)
    }

    /// The 95% interval of the t reference.
    pub fn interval(&self) -> (f64, f64) {
        let half = self.crit() * self.se;
        (self.theta - half, self.theta + half)
    }
}

/// Two-sided 5% normal critical value, `Φ⁻¹(0.975)`.
pub const Z_975: f64 = 1.959_963_984_540_054;

/// Two-sided p of `t` with `df` degrees of freedom (legume-numeric's t, the
/// normal when `df` is infinite); NaN for a NaN `t` or a `df` that is NaN or
/// not positive (Rubin's rules can give a fractional df below 1). Read from
/// the same tail as [`t_crit_975`], so `t_two_sided_p(t_crit_975(df), df)`
/// is 0.05.
pub fn t_two_sided_p(t: f64, df: f64) -> f64 {
    StudentTDistribution::new(df).map_or(f64::NAN, |d| d.two_sided_p_value(t))
}

/// Upper-tail normal p, `P(Z ≥ z)`; NaN stays NaN.
pub fn upper_normal_p(z: f64) -> f64 {
    StandardNormalDistribution.survival_probability(z)
}

/// Upper-tail p of `t` against t with `df` degrees of freedom, `P(T ≥ t)`;
/// NaN where [`t_two_sided_p`] is.
pub fn t_upper_p(t: f64, df: f64) -> f64 {
    let two = t_two_sided_p(t, df);
    if t >= 0.0 {
        two / 2.0
    } else {
        1.0 - two / 2.0
    }
}

/// The normal score with upper tail `p`, `−Φ⁻¹(p)`: a statistic read against
/// its own reference put on the normal's scale, as a two-group model
/// fitted on z reads it; `+∞` at `p = 0`, NaN stays NaN.
pub fn normal_score_of_upper_p(p: f64) -> f64 {
    match p {
        p if p.is_nan() => f64::NAN,
        p if p <= 0.0 => f64::INFINITY,
        p if p >= 1.0 => f64::NEG_INFINITY,
        p => -StandardNormalDistribution.quantile(p),
    }
}

/// The upper 2.5% point of t with `df` degrees of freedom; the normal's
/// when `df` is infinite, NaN when `df` is NaN or not positive.
pub fn t_crit_975(df: f64) -> f64 {
    StudentTDistribution::new(df).map_or(f64::NAN, |d| d.two_sided_critical_value(0.05))
}

/// A tile's first-order shift of an estimate when the tile is deleted: its
/// sum of the estimate's linearization `ψ_c` over `1 − h_c`, `h_c` the
/// tile's share of what the estimate divides by (its overlap weight, rows,
/// instances). A tile carrying most of the estimate moves it most when
/// deleted, where its `ψ_c`, measured against an estimate it largely made,
/// is near zero; dividing by `1 − h_c` restores it (CR3: Bell & McCaffrey
/// 2002, Surv Methodol 28:169; MacKinnon & Webb 2017, J Appl Econom 32:233),
/// so the variance does not collapse on a few dominant tiles. A share of 1
/// (one tile alone) leaves the sum as it is; the variance is then NaN.
pub fn deletion_shift(sum: f64, share: f64) -> f64 {
    if share < 1.0 {
        sum / (1.0 - share)
    } else {
        sum
    }
}

/// The delete-one-tile SD from each tile's shift ([`deletion_shift`]),
/// `sqrt((C − 1) / C Σ_c d_c²)` as the jackknife has it, and the t
/// reference's degrees of freedom `C_eff − 1` (NaN below two tiles), `C`
/// counting the tiles that carry the estimate and `C_eff`
/// ([`effective_clusters`]) how many of them the variance rests on. With
/// tiles alike this is the clustered (CR1) SD; it is wider where a few
/// carry most.
pub fn tile_deletion_sd(shifts: &[f64]) -> (f64, f64) {
    let sums = shifts;
    let used = sums.iter().filter(|s| **s != 0.0).count();
    let ss: f64 = sums.iter().map(|s| s * s).sum();
    let scale = if used > 1 {
        (used as f64 - 1.0) / used as f64
    } else {
        1.0
    };
    let df = if used > 1 {
        effective_clusters(sums) - 1.0
    } else {
        f64::NAN
    };
    ((ss * scale).sqrt(), df)
}

/// How many of the clusters carrying `sums` the clustered variance rests
/// on: `3 (Σ s_c²)² / Σ s_c⁴ − 2`, between 2 and the `C` clusters that
/// carry any (NaN below two).
///
/// The clustered variance is a sum of one squared term per cluster, so its
/// Satterthwaite degrees of freedom are `(Σ σ_c²)² / Σ σ_c⁴` (Bell &
/// McCaffrey 2002, Surv Methodol 28:169); `s_c²` estimates `σ_c²`, and
/// `s_c⁴` estimates `3 σ_c⁴` for a normal `s_c`, hence the 3, and
/// `(Σ s_c²)²` estimates `(Σ σ_c²)² + 2 Σ σ_c⁴`, hence the `− 2`: `C`
/// clusters alike count as about `C`, one carrying nearly all as 1 (held
/// at 2, so the reference keeps a degree of freedom). A subgroup inside a few tiles of
/// many, as a region of one donor is, leaves the rest of the tiles nearly
/// empty: `C − 1` would read their count as information, and a t reference
/// on it rejects too often (MacKinnon & Webb 2017, J Appl Econom 32:233;
/// Carter, Schnepel & Steigerwald 2017, Rev Econ Stat 99:698).
pub fn effective_clusters(sums: &[f64]) -> f64 {
    let used = sums.iter().filter(|s| **s != 0.0).count();
    if used < 2 {
        return f64::NAN;
    }
    let s2: f64 = sums.iter().map(|s| s * s).sum();
    let s4: f64 = sums.iter().map(|s| s.powi(4)).sum();
    if s4 <= 0.0 || !s4.is_finite() {
        return used as f64;
    }
    (3.0 * s2 * s2 / s4 - 2.0).clamp(2.0, used as f64)
}

/// Whether an analysis's estimate can enter Rubin's rules: a finite estimate
/// and SE and a positive df. A NaN df (fewer than two variance clusters)
/// makes the analysis not estimable; it never reads as infinite df.
pub fn usable(e: &Estimate) -> bool {
    e.theta.is_finite() && e.se.is_finite() && e.df > 0.0
}

/// The jackknife SE of replicates `v`, `sqrt((G − 1)/G Σ (v_g − v̄)²)`, and
/// its t reference's df, `G_eff − 1`, `G_eff` counting the replicates the
/// variance rests on as [`effective_clusters`] counts clusters; NaN with a
/// non-finite replicate or fewer than two.
pub fn jackknife_sd(v: &[f64]) -> (f64, f64) {
    let se = crate::util::common::jackknife_se(v);
    if !se.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let dev: Vec<f64> = v.iter().map(|x| x - mean).collect();
    (se, effective_clusters(&dev) - 1.0)
}
