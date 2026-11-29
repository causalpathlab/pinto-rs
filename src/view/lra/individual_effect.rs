//! How the individual effect is drawn on the map: each responder's value
//! averaged with its responding neighbours (smoothed), or each section on
//! its own scale. Only responders (exposed, receptor-competent receivers)
//! carry a value; the averages and scales are over them alone.

use crate::view::gene::top_of;
use crate::view::index::Grid;

/// How far a responder's neighbours reach, in spot spacings: two rings
/// of a spot array.
pub const SMOOTHING_RINGS: f32 = 2.1;

/// How strongly a responder with few responding neighbours is pulled
/// towards the mean over every responder: as if this many more neighbours
/// at that mean were among its own.
pub const SMOOTHING_PRIOR: f32 = 4.;

/// Percentile of the responders' sizes an individual-effect map's scale
/// tops out at (each section's own, by section): most are near 0, so it
/// sits below the other layers' 99th.
pub const INDIVIDUAL_CLIP: f32 = 95.;

/// Each measured cell's value averaged with the measured cells of its own
/// section within `rings` spot spacings of it (its own included; sections
/// laid side by side never mix), with `prior` cells at the mean over every
/// measured cell added in; the rest unchanged. `x`, `y` are the
/// coordinates `grid` was built from, `section` each cell's.
pub fn neighbourhood_mean(
    (x, y, section, grid): (&[f32], &[f32], &[u16], &Grid),
    (values, measured): (&[f32], &[bool]),
    (rings, prior): (f32, f32),
) -> Vec<f32> {
    let Some(pitch) = grid.pitch(x, y) else {
        return values.to_vec();
    };
    let (total, count) = values
        .iter()
        .zip(measured)
        .filter(|(_, &m)| m)
        .fold((0f32, 0f32), |(s, n), (v, _)| (s + v, n + 1.));
    let overall = if count > 0. { total / count } else { 0. };
    let r = rings * pitch;
    (0..values.len())
        .map(|i| {
            if !measured[i] {
                return values[i];
            }
            let (mut sum, mut n) = (0f32, 0f32);
            for j in grid.within((x, y), (x[i], y[i]), r) {
                if measured[j] && section[j] == section[i] {
                    sum += values[j];
                    n += 1.;
                }
            }
            (sum + prior * overall) / (n + prior).max(1.)
        })
        .collect()
}

/// The fewest responders a section's own scale is read from; a section
/// with fewer takes the whole map's, so a handful never fill its scale.
pub const SECTION_MIN_RESPONDERS: usize = 30;

/// Each measured cell's value over its section's `clip` percentile of the
/// measured values' sizes, so 1 is that percentile in every section (the
/// whole map's for a section of fewer than [`SECTION_MIN_RESPONDERS`]);
/// `section` is each cell's.
pub fn scaled_by_section(
    (values, measured): (&[f32], &[bool]),
    section: &[u16],
    clip: f32,
) -> Vec<f32> {
    // each section's measured sizes, in one pass
    let sections = section
        .iter()
        .map(|&s| s as usize)
        .max()
        .map_or(0, |m| m + 1);
    let mut sizes: Vec<Vec<f32>> = vec![Vec::new(); sections];
    for ((&v, &m), &s) in values.iter().zip(measured).zip(section) {
        if m {
            sizes[s as usize].push(v.abs());
        }
    }
    let whole: Vec<f32> = sizes.iter().flatten().copied().collect();
    let whole = top_of(&whole, clip);
    let top: Vec<f32> = sizes
        .iter()
        .map(|s| {
            if s.len() < SECTION_MIN_RESPONDERS {
                whole
            } else {
                top_of(s, clip)
            }
        })
        .collect();
    (0..values.len())
        .map(|i| {
            let t = top[section[i] as usize];
            if measured[i] && t > 0. {
                values[i] / t
            } else {
                values[i]
            }
        })
        .collect()
}
