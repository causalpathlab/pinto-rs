//! The contrast, fitted one gene at a time.
//!
//! For a gene, every anchor pair opens a set: the anchor and its matched
//! other-donor pairs. The positive is drawn among the set's members in
//! proportion to the gene's activity on them (pooled counts divided by the
//! same-section factor). Every member is scored by ITS OWN donor's deviation
//! of the gene at its state coordinates:
//!
//! ```text
//! score(m)  = deviation[gene, donor(m)] · state_coordinates(m)
//! loss      = Σ_sets Σ_{m in set} activity(m) · (logsumexp_{set} score − score(m))
//!             / Σ_sets Σ_{m in set} activity(m)
//!           + group_lasso_penalty · Σ_donors ‖deviation[gene, donor]‖
//! ```
//!
//! Where every donor's pairs in a state carry the gene alike, the members of
//! a set are drawn equally and the deviations stay at 0. Where one donor's
//! pairs carry more of it than their matches, that donor's deviation grows
//! in the direction of those pairs' state. Scoring every member by its own
//! donor, all donors fitted together, lets the penalty keep the majority at
//! 0, so one deviating donor does not push the others'.
//!
//! The problem is convex and separate for each gene; it is solved exactly
//! (every member of every set, no sampled negatives) by FISTA with the
//! group-lasso proximal step and a gradient-based momentum restart.

use super::matched_other_donor_pairs::MatchedOtherDonorPairs;

/// The members of every set with any activity of one gene.
pub struct ContrastSetsOfGene {
    /// `[sets × members_per_set]`: each set's anchor pair, then its matched
    /// other-donor pairs.
    pub member_pair: Vec<u32>,
    /// The gene's activity on each member, aligned with `member_pair`.
    pub member_activity: Vec<f32>,
    pub members_per_set: usize,
}

/// Whether a gene has any activity (`activity_of_pair`, dense over all
/// pairs) on a set with `members`: a set with none adds nothing to the loss,
/// so both fit paths leave it out (`contrast_sets_of_gene`,
/// `batched_contrast_fit::SetsOnDevice::rows_of_gene`).
pub(super) fn set_has_activity(
    mut members: impl Iterator<Item = u32>,
    activity_of_pair: &[f32],
) -> bool {
    members.any(|m| activity_of_pair[m as usize] > 0.0)
}

/// The sets of `anchor_pairs` in which the gene has any activity
/// ([`set_has_activity`]).
pub fn contrast_sets_of_gene(
    activity_of_pair: &[f32],
    anchor_pairs: &[u32],
    matched: &MatchedOtherDonorPairs,
) -> ContrastSetsOfGene {
    let members_per_set = matched.members_per_set();
    let mut member_pair = Vec::new();
    let mut member_activity = Vec::new();
    for &anchor in anchor_pairs {
        if !set_has_activity(matched.members_of_set(anchor), activity_of_pair) {
            continue;
        }
        for m in matched.members_of_set(anchor) {
            member_pair.push(m);
            member_activity.push(activity_of_pair[m as usize]);
        }
    }
    ContrastSetsOfGene {
        member_pair,
        member_activity,
        members_per_set,
    }
}

/// What the deviations are scored on: every pair's state coordinates
/// (row-major, `coordinates_per_pair` wide, intercept first) and its donor.
pub struct PairStates<'a> {
    pub state_coordinates: &'a [f32],
    pub coordinates_per_pair: usize,
    pub donor_index_of_pair: &'a [usize],
    pub number_of_donors: usize,
}

impl PairStates<'_> {
    fn coordinates_of(&self, pair: u32) -> &[f32] {
        let start = pair as usize * self.coordinates_per_pair;
        &self.state_coordinates[start..start + self.coordinates_per_pair]
    }
}

/// One gene's deviation: `[donors × coordinates_per_pair]`, row-major
/// (donor `d`'s coefficients at `d * coordinates_per_pair ..`).
pub type DeviationOfGene = Vec<f32>;

/// A gene's sets laid out for its fits: each member's state coordinates and
/// their squared norm, donor, activity and section side by side in set
/// order, gathered once so that the fits' iterations read them in order
/// (once for the full fit and its refits alike,
/// `section_jackknife::fit_with_section_jackknife`), rather than from every
/// pair of the tissue. With its gene's sets, it holds about
/// (anchors × members) × (state axes + 7) numbers per gene in fitting, one
/// gene per thread.
pub struct GatheredSets {
    width: usize,
    members_per_set: usize,
    /// `[members × width]`.
    coordinates: Vec<f32>,
    squared_norm: Vec<f32>,
    donor: Vec<u32>,
    activity: Vec<f32>,
    section: Vec<u32>,
}

/// What a fit reads of each set member, side by side in member order:
/// `[members × width]` state coordinates, their squared norm (the step's
/// curvature bound, [`MembersOfSets::kept_activity_and_curvature`]), donor
/// and section. Gathered the same way for a gene's sets on the CPU path
/// ([`GatheredSets`]) and for every anchor set on the device
/// (`batched_contrast_fit::SetsOnDevice`).
pub(super) struct GatheredMembers {
    pub coordinates: Vec<f32>,
    pub squared_norm: Vec<f32>,
    pub donor: Vec<u32>,
    pub section: Vec<u32>,
}

impl GatheredMembers {
    /// The members `member_pair` on `states`, each with its section from
    /// `section_index_of_pair`.
    pub(super) fn of(
        member_pair: &[u32],
        states: &PairStates,
        section_index_of_pair: &[usize],
    ) -> Self {
        let width = states.coordinates_per_pair;
        let mut coordinates = Vec::with_capacity(member_pair.len() * width);
        for &pair in member_pair {
            coordinates.extend_from_slice(states.coordinates_of(pair));
        }
        let pairs = member_pair.iter().map(|&p| p as usize);
        GatheredMembers {
            squared_norm: coordinates
                .chunks(width.max(1))
                .map(|z| z.iter().map(|x| x * x).sum())
                .collect(),
            coordinates,
            donor: pairs
                .clone()
                .map(|p| states.donor_index_of_pair[p] as u32)
                .collect(),
            section: pairs.map(|p| section_index_of_pair[p] as u32).collect(),
        }
    }
}

impl GatheredSets {
    /// `sets` on `states`, each member with its section from
    /// `section_index_of_pair`.
    pub fn new(
        sets: &ContrastSetsOfGene,
        states: &PairStates,
        section_index_of_pair: &[usize],
    ) -> Self {
        let members = GatheredMembers::of(&sets.member_pair, states, section_index_of_pair);
        GatheredSets {
            width: states.coordinates_per_pair,
            members_per_set: sets.members_per_set,
            coordinates: members.coordinates,
            squared_norm: members.squared_norm,
            donor: members.donor,
            activity: sets.member_activity.clone(),
            section: members.section,
        }
    }

    fn number_of_sets(&self) -> usize {
        self.donor.len() / self.members_per_set.max(1)
    }

    fn members(&self, set: usize) -> std::ops::Range<usize> {
        set * self.members_per_set..(set + 1) * self.members_per_set
    }

    fn outside(&self, m: usize, left_out: Option<u32>) -> bool {
        outside(self.section[m], left_out)
    }

    /// See [`MembersOfSets::kept_activity_and_curvature`].
    pub(super) fn kept_activity_and_curvature(&self, left_out: Option<u32>) -> (Vec<f32>, f32) {
        MembersOfSets {
            activity: &self.activity,
            squared_norm: &self.squared_norm,
            section: &self.section,
            members_per_set: self.members_per_set,
        }
        .kept_activity_and_curvature(left_out)
    }

    /// For every fit still running, the gradient of the smooth part of its
    /// loss at its `extrapolated` deviation, normalized by the activity it
    /// keeps (and with `loss`, the loss itself): one pass over the sets for
    /// all of them, each set's members read once.
    fn gradients(&self, fits: &mut [Fit], loss: bool) {
        let width = self.width;
        for fit in fits.iter_mut().filter(|f| f.running) {
            fit.gradient.iter_mut().for_each(|g| *g = 0.0);
            fit.loss = 0.0;
        }
        // each member's exp(score − max score) in its set, 0 when left out
        let mut weight = vec![0f32; self.members_per_set];
        for set in 0..self.number_of_sets() {
            let members = self.members(set);
            for fit in fits.iter_mut().filter(|f| f.running) {
                let set_activity = fit.kept_activity[set];
                if set_activity <= 0.0 {
                    continue;
                }
                let left_out = fit.left_out;
                let mut max_score = f32::NEG_INFINITY;
                for (w, m) in weight.iter_mut().zip(members.clone()) {
                    *w = if self.outside(m, left_out) {
                        let d = self.donor[m] as usize;
                        dot(
                            &fit.extrapolated[d * width..(d + 1) * width],
                            &self.coordinates[m * width..(m + 1) * width],
                        )
                    } else {
                        f32::NEG_INFINITY
                    };
                    max_score = max_score.max(*w);
                }
                let mut partition = 0f32;
                for w in weight.iter_mut() {
                    *w = (*w - max_score).exp();
                    partition += *w;
                }
                let log_partition = if loss {
                    max_score + partition.ln()
                } else {
                    0.0
                };
                for (&w, m) in weight.iter().zip(members.clone()) {
                    if w == 0.0 && !self.outside(m, left_out) {
                        continue;
                    }
                    let a = self.activity[m];
                    if loss {
                        let score = max_score + w.ln();
                        fit.loss += (a * (log_partition - score)) as f64;
                    }
                    // d loss / d score(m) = set activity · P(m) − activity(m)
                    let g = set_activity * w / partition - a;
                    let d = self.donor[m] as usize;
                    for (gradient, x) in fit.gradient[d * width..(d + 1) * width]
                        .iter_mut()
                        .zip(&self.coordinates[m * width..(m + 1) * width])
                    {
                        *gradient += g * x;
                    }
                }
            }
        }
        for fit in fits.iter_mut().filter(|f| f.running) {
            let total = fit.total_activity;
            fit.gradient
                .iter_mut()
                .for_each(|g| *g = (*g as f64 / total) as f32);
            fit.loss /= total;
        }
    }
}

/// Whether a member of `section` is outside the section `left_out` leaves
/// out. A member counts in that fit when it and its set's anchor (the set's
/// first member) both are; a set whose anchor is not has no kept activity
/// ([`MembersOfSets::kept_activity_and_curvature`]) and is skipped whole.
fn outside(section: u32, left_out: Option<u32>) -> bool {
    left_out.is_none_or(|s| section != s)
}

/// A gene's sets, member by member in set order: what each fit's kept
/// activity and step are read from, on the CPU path ([`GatheredSets`]) and
/// the device path (`batched_contrast_fit`) alike.
pub(super) struct MembersOfSets<'a> {
    pub activity: &'a [f32],
    pub squared_norm: &'a [f32],
    pub section: &'a [u32],
    pub members_per_set: usize,
}

impl MembersOfSets<'_> {
    /// In a fit leaving out `left_out`: each set's kept activity (0 for a
    /// set anchored in it), and a bound on the smooth loss's curvature,
    /// each kept set's largest squared norm of a kept member averaged by
    /// the set's kept activity (the loss's Hessian averages each set's
    /// softmax covariance of its members' coordinates the same way, and a
    /// covariance is at most the largest squared norm). Both are fixed for
    /// the fit.
    pub(super) fn kept_activity_and_curvature(&self, left_out: Option<u32>) -> (Vec<f32>, f32) {
        let (mut weighted, mut total) = (0f64, 0f64);
        let kept_activity = self
            .activity
            .chunks(self.members_per_set.max(1))
            .zip(self.squared_norm.chunks(self.members_per_set.max(1)))
            .zip(self.section.chunks(self.members_per_set.max(1)))
            .map(|((activity, squared_norm), section)| {
                if !outside(section[0], left_out) {
                    return 0.0;
                }
                let (mut kept, mut largest) = (0f32, 0f32);
                for ((&a, &n), _) in activity
                    .iter()
                    .zip(squared_norm)
                    .zip(section)
                    .filter(|(_, &s)| outside(s, left_out))
                {
                    kept += a;
                    largest = largest.max(n);
                }
                weighted += kept as f64 * largest as f64;
                total += kept as f64;
                kept
            })
            .collect();
        let bound = if total > 0.0 {
            ((weighted / total) as f32).max(1e-6)
        } else {
            1e-6
        };
        (kept_activity, bound)
    }
}

/// What a fit's FISTA is scaled by: its total kept activity (the loss's
/// normalizer; a fit with none never runs) and its step, `1 / L` with `L`
/// its curvature bound. The same for a fit on the CPU and on the device.
#[derive(Clone, Copy, Debug)]
pub(super) struct FitScale {
    pub total_activity: f64,
    pub step: f32,
}

impl FitScale {
    /// From each kept set's activity and the curvature bound
    /// ([`MembersOfSets::kept_activity_and_curvature`]).
    pub(super) fn of(kept_activity: &[f32], curvature_bound: f32) -> Self {
        FitScale {
            total_activity: kept_activity.iter().map(|&a| a as f64).sum(),
            step: 1.0 / curvature_bound,
        }
    }
}

/// The iterations a gene's fits ran: their sum, number and largest.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct IterationCounts {
    pub total: usize,
    pub fits: usize,
    pub largest: usize,
}

impl IterationCounts {
    /// Of fits that ran `iterations` each.
    pub(super) fn of(iterations: impl Iterator<Item = usize>) -> Self {
        iterations.fold(Self::default(), |counts, i| Self {
            total: counts.total + i,
            fits: counts.fits + 1,
            largest: counts.largest.max(i),
        })
    }

    pub(super) fn with(self, other: &Self) -> Self {
        Self {
            total: self.total + other.total,
            fits: self.fits + other.fits,
            largest: self.largest.max(other.largest),
        }
    }

    pub(super) fn mean(&self) -> f64 {
        self.total as f64 / self.fits.max(1) as f64
    }
}

/// One fit in progress: FISTA's iterates, the section it leaves out, and
/// what that fixes (each set's kept activity, their total, the step).
struct Fit {
    left_out: Option<u32>,
    kept_activity: Vec<f32>,
    total_activity: f64,
    step: f32,
    deviation: Vec<f32>,
    extrapolated: Vec<f32>,
    gradient: Vec<f32>,
    loss: f64,
    momentum: f32,
    running: bool,
    iterations: usize,
}

impl Fit {
    /// A fit on `gathered` from `start`, leaving out `left_out`.
    fn new(gathered: &GatheredSets, start: Vec<f32>, left_out: Option<u32>) -> Self {
        let (kept_activity, curvature) = gathered.kept_activity_and_curvature(left_out);
        let FitScale {
            total_activity,
            step,
        } = FitScale::of(&kept_activity, curvature);
        Fit {
            left_out,
            kept_activity,
            total_activity,
            step,
            extrapolated: start.clone(),
            gradient: vec![0f32; start.len()],
            deviation: start,
            loss: 0.0,
            momentum: 1.0,
            running: total_activity > 0.0,
            iterations: 0,
        }
    }
}

/// Every pair in section 0, for fits that leave no section out.
#[cfg(test)]
fn one_section(states: &PairStates) -> Vec<usize> {
    vec![0; states.donor_index_of_pair.len()]
}

/// The smooth part of the loss at `deviation`, optionally without one
/// section's pairs (`left_out`: each pair's section, the one left out),
/// normalized by the activity it keeps; its gradient goes into `gradient`
/// (same layout).
#[cfg(test)]
pub fn contrast_loss_and_gradient(
    deviation: &[f32],
    sets: &ContrastSetsOfGene,
    states: &PairStates,
    left_out: Option<(&[usize], usize)>,
    gradient: &mut [f32],
) -> f32 {
    let whole = one_section(states);
    let sections = left_out.map_or(whole.as_slice(), |l| l.0);
    let gathered = GatheredSets::new(sets, states, sections);
    let mut fits = [Fit::new(
        &gathered,
        deviation.to_vec(),
        left_out.map(|l| l.1 as u32),
    )];
    gathered.gradients(&mut fits, true);
    gradient.copy_from_slice(&fits[0].gradient);
    fits[0].loss as f32
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The group-lasso proximal step: each donor's coefficient row shrunk in
/// norm by `threshold`, or set to 0 when its norm is below it.
pub fn shrink_each_donor_row_by_group_lasso(deviation: &mut [f32], width: usize, threshold: f32) {
    for row in deviation.chunks_mut(width) {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        let keep = if norm > threshold {
            1.0 - threshold / norm
        } else {
            0.0
        };
        row.iter_mut().for_each(|x| *x *= keep);
    }
}

/// One fit's result: the deviation, and whether it reached `max_iterations`
/// before its gradient mapping fell below the tolerance (the run warns when
/// any fit did).
pub struct FitOfGene {
    pub deviation: DeviationOfGene,
    pub reached_iteration_cap: bool,
    /// The iterations it ran.
    pub iterations: usize,
}

/// How the per-gene fit runs.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ContrastFitSettings {
    pub group_lasso_penalty: f32,
    pub max_iterations: usize,
    /// Stop when the gradient mapping, (y − prox(y − step ∇f(y))) / step,
    /// is below this in norm: the proximal gradient is then near 0, so the
    /// fit is at its optimum whatever it started from (a step-size rule
    /// would stop a warm-started refit almost at once).
    pub gradient_mapping_tolerance: f32,
}

/// Fit one gene's deviation by FISTA, from 0 or from `start`, optionally
/// without one section's pairs (`left_out`: each pair's section, the one
/// left out).
#[cfg(test)]
pub fn fit_deviation_of_gene(
    sets: &ContrastSetsOfGene,
    states: &PairStates,
    start: Option<&[f32]>,
    left_out: Option<(&[usize], usize)>,
    settings: &ContrastFitSettings,
) -> FitOfGene {
    let size = states.number_of_donors * states.coordinates_per_pair;
    let start = start.map_or_else(|| vec![0f32; size], <[f32]>::to_vec);
    let whole = one_section(states);
    let sections = left_out.map_or(whole.as_slice(), |l| l.0);
    let gathered = GatheredSets::new(sets, states, sections);
    fit_together(&gathered, &start, &[left_out.map(|l| l.1 as u32)], settings)
        .pop()
        .expect("one fit")
}

/// Fit several deviations of one gene at once by FISTA, each from `start`
/// and leaving out its section in `left_outs` (`None`: none), all on
/// `gathered`: each iteration is one pass over the sets for every fit still
/// running (the full fit alone, or the refits of the section jackknife
/// together). Each fit's step is 1 / L with L the activity-weighted bound on
/// its loss's curvature ([`GatheredSets::kept_activity_and_curvature`]): a
/// bound for the whole loss, not its one most extreme pair, so the step is
/// as long as the loss allows. Each fit stops at its own optimum.
pub fn fit_together(
    gathered: &GatheredSets,
    start: &[f32],
    left_outs: &[Option<u32>],
    settings: &ContrastFitSettings,
) -> Vec<FitOfGene> {
    let width = gathered.width;
    let mut fits: Vec<Fit> = left_outs
        .iter()
        .map(|&left_out| Fit::new(gathered, start.to_vec(), left_out))
        .collect();
    for _ in 0..settings.max_iterations {
        if !fits.iter().any(|f| f.running) {
            break;
        }
        gathered.gradients(&mut fits, false);
        for fit in fits.iter_mut().filter(|f| f.running) {
            let step = fit.step;
            fit.iterations += 1;
            let mut next: Vec<f32> = fit
                .extrapolated
                .iter()
                .zip(&fit.gradient)
                .map(|(y, g)| y - step * g)
                .collect();
            shrink_each_donor_row_by_group_lasso(
                &mut next,
                width,
                step * settings.group_lasso_penalty,
            );
            // restart the momentum when the step goes against the gradient
            let against_gradient: f32 = fit
                .extrapolated
                .iter()
                .zip(&next)
                .zip(&fit.deviation)
                .map(|((y, n), d)| (y - n) * (n - d))
                .sum();
            let blend = if against_gradient > 0.0 {
                fit.momentum = 1.0;
                0.0
            } else {
                let next_momentum = (1.0 + (1.0 + 4.0 * fit.momentum * fit.momentum).sqrt()) / 2.0;
                let blend = (fit.momentum - 1.0) / next_momentum;
                fit.momentum = next_momentum;
                blend
            };
            // the gradient mapping (y − next) / step: 0 only at an optimum
            let gradient_mapping_squared: f32 = fit
                .extrapolated
                .iter()
                .zip(&next)
                .map(|(y, n)| (y - n) * (y - n))
                .sum::<f32>()
                / (step * step);
            for ((y, n), d) in fit.extrapolated.iter_mut().zip(&next).zip(&fit.deviation) {
                *y = n + blend * (n - d);
            }
            fit.deviation = next;
            if gradient_mapping_squared.sqrt() <= settings.gradient_mapping_tolerance {
                fit.running = false;
            }
        }
    }
    fits.into_iter()
        .map(|f| FitOfGene {
            reached_iteration_cap: f.running,
            iterations: f.iterations,
            deviation: f.deviation,
        })
        .collect()
}
