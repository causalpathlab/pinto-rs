//! The response's association with the exposure, with no outcome model: the
//! weighted contrast of the arms and the marginal correlation.

use super::crossfit::CrossFit;
use super::inference::{deletion_shift, tile_deletion_sd, Estimate};

/// The weighted mean response of the exposed minus that of the unexposed over
/// `rows`, each arm's weights normalized within it (Hájek), with its
/// delete-one-tile variance ([`tile_deletion_sd`]). Weight 1 is the
/// unadjusted difference ([`super::effects::ScopeEffects::unadj`]), what a
/// co-expression style comparison would report on the same scale; the
/// overlap weight of a row's own arm
/// ([`super::overlap::OverlapTerms::arm_weight`], `1 − e` exposed, `e`
/// unexposed) is overlap weighting with no outcome model
/// ([`super::effects::ScopeEffects::ipw`], `effect_ipw`): the overlap
/// population's (ATO) contrast, not inverse-probability weighting.
///
/// Each arm's mean is a ratio of its own, so deleting a tile moves each by
/// its own shift ([`deletion_shift`]); an arm whose weight lies in a single
/// tile has no delete-one-tile variance (deleting that tile empties it), so
/// the SE and df are NaN. Such an analysis enters no average over the
/// competence, weighting and threshold choices, which need its variance
/// ([`super::inference::usable`]), and a table line where every analysis
/// has one reports no estimate.
pub fn arm_contrast(
    y: &[f64],
    t: &[bool],
    rows: &[u32],
    cf: &CrossFit,
    weight: impl Fn(usize) -> f64,
) -> Estimate {
    let (mut w1, mut s1, mut w0, mut s0) = (0.0, 0.0, 0.0, 0.0);
    let mut treated = 0usize;
    for &i in rows {
        let i = i as usize;
        let w = weight(i);
        if t[i] {
            treated += 1;
            w1 += w;
            s1 += w * y[i];
        } else {
            w0 += w;
            s0 += w * y[i];
        }
    }
    if w1 <= 1e-12 || w0 <= 1e-12 {
        return Estimate::nan(rows.len(), treated);
    }
    let (m1, m0) = (s1 / w1, s0 / w0);
    // each arm's linearization summed per tile, with the tile's share of the
    // arm's weight: deleting the tile moves each arm's mean by its own shift
    let tiles = cf.n_clusters();
    let (mut d1, mut d0) = (vec![0.0; tiles], vec![0.0; tiles]);
    let (mut h1, mut h0) = (vec![0.0; tiles], vec![0.0; tiles]);
    for &i in rows {
        let i = i as usize;
        let (c, w) = (cf.cluster[i] as usize, weight(i));
        if t[i] {
            d1[c] += w * (y[i] - m1) / w1;
            h1[c] += w / w1;
        } else {
            d0[c] += w * (y[i] - m0) / w0;
            h0[c] += w / w0;
        }
    }
    let shifts: Vec<f64> = (0..tiles)
        .map(|c| deletion_shift(d1[c], h1[c]) - deletion_shift(d0[c], h0[c]))
        .collect();
    let (se, df) = tile_deletion_sd(&shifts);
    Estimate {
        theta: m1 - m0,
        se,
        df,
        ..Estimate::nan(rows.len(), treated)
    }
}

/// Pearson's correlation of `y` and `x` over `rows`, with the tile-clustered
/// variance of its linearization, delete-one-tile ([`tile_deletion_sd`]): the marginal association, no threshold and
/// no adjustment. A constant `y` or `x` has none.
pub fn marginal_correlation(y: &[f64], x: &[f64], rows: &[u32], cf: &CrossFit) -> Estimate {
    let nan = Estimate::nan(rows.len(), 0);
    let n = rows.len() as f64;
    let mean = |v: &[f64]| rows.iter().map(|&i| v[i as usize]).sum::<f64>() / n;
    let (my, mx) = (mean(y), mean(x));
    let spread = |v: &[f64], m: f64| {
        (rows
            .iter()
            .map(|&i| (v[i as usize] - m).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    };
    let (sy, sx) = (spread(y, my), spread(x, mx));
    if rows.is_empty() || sy <= 1e-12 || sx <= 1e-12 {
        return nan;
    }
    let scaled = |i: u32| ((y[i as usize] - my) / sy, (x[i as usize] - mx) / sx);
    let r = rows
        .iter()
        .map(|&i| {
            let (a, b) = scaled(i);
            a * b
        })
        .sum::<f64>()
        / n;
    let (mut sums, mut share) = (vec![0.0; cf.n_clusters()], vec![0.0; cf.n_clusters()]);
    for &i in rows {
        let (a, b) = scaled(i);
        let c = cf.cluster[i as usize] as usize;
        sums[c] += (a * b - 0.5 * r * (a * a + b * b)) / n;
        share[c] += 1.0 / n;
    }
    let shifts: Vec<f64> = sums
        .iter()
        .zip(&share)
        .map(|(&s, &h)| deletion_shift(s, h))
        .collect();
    let (se, df) = tile_deletion_sd(&shifts);
    Estimate {
        theta: r,
        se,
        df,
        ..nan
    }
}
