//! The per-gene contrast fit (`contrast_fit`), for a block of genes at once
//! on a candle device: CUDA (`--device cuda`), and the CPU device, which
//! runs the same code for the tests.
//!
//! What every gene shares is built once ([`SetsOnDevice`]): each anchor
//! set's members (the anchor, then its matched other-donor pairs), with
//! their state coordinates, donors and sections. A gene brings only its
//! sets with counts ([`GeneRows`], read on the CPU by the CPU path's own
//! rule, `contrast_fit::set_has_activity`), each with its members'
//! activities, and each fit's total kept activity and step (the CPU path's
//! `contrast_fit::MembersOfSets` and `FitScale`). A sparse gene thus costs
//! its few sets, not every anchor's.
//!
//! A batch item is one (gene, fit). One FISTA iteration for all items: the
//! gradient of every running item's loss in one pass over the block's rows
//! (`contrast_gradient_op`), divided by its total activity; then, per item,
//! the group-lasso proximal step on each donor row and momentum with a
//! gradient-based restart, as in `contrast_fit::fit_together`. An item stops
//! at its own tolerance; the gradient skips it from then on.
//!
//! A block runs in two phases: the genes' full fits, from 0, then their
//! refits without each section, each started from its gene's full fit (the
//! jackknife refits are exact; the start only shortens them,
//! `section_jackknife`).
//!
//! Sums on a GPU are not ordered as on a CPU, so results agree with
//! `contrast_fit` to the fit's tolerance, not bit for bit.

use super::contrast_fit::{
    set_has_activity, ContrastFitSettings, FitScale, GatheredMembers, IterationCounts,
    MembersOfSets, PairStates,
};
use super::contrast_gradient_op::{
    ChunkTensors, ContrastGradient, ContrastLaunch, KernelLayout, RowTensors, SetTensors,
    MAX_MEMBERS_PER_SET, NO_SECTION,
};
use super::matched_other_donor_pairs::MatchedOtherDonorPairs;
use super::outputs::FittedGene;
use legume_numeric::candle::candle_core::{DType, Device, Tensor, D};

/// FISTA iterations between checks of which items have stopped (each check
/// copies a flag per item back from the device).
const ITERATIONS_PER_STOPPING_CHECK: usize = 10;

/// Device tensors an item keeps alive during an iteration, `[donors ×
/// width]` each: its deviation, extrapolation, momentum terms, gradient,
/// step and proximal results.
const LIVE_TENSORS_PER_ITEM: usize = 16;

/// Why the cuda kernel cannot fit a run with `members_per_set` members per
/// set and `number_of_donors` × `coordinates_per_pair` coefficients per
/// fit, if it cannot (the cpu path has no such limits).
pub fn cuda_cannot_fit(
    members_per_set: usize,
    number_of_donors: usize,
    coordinates_per_pair: usize,
) -> Option<String> {
    if members_per_set > MAX_MEMBERS_PER_SET {
        return Some(format!(
            "its kernel takes at most {} matched pairs per anchor ({} asked)",
            MAX_MEMBERS_PER_SET - 1,
            members_per_set - 1
        ));
    }
    if KernelLayout::GPU.fits_per_launch(number_of_donors * coordinates_per_pair) == 0 {
        return Some(format!(
            "{number_of_donors} donors x {coordinates_per_pair} state coordinates is too wide \
             for its kernel"
        ));
    }
    None
}

/// The anchor sets every gene's fit shares, on the device, and on the host
/// what a gene's rows and steps are read from.
pub struct SetsOnDevice {
    tensors: SetTensors,
    /// `[sets × members]`: each set's anchor, then its matched pairs.
    member_pair: Vec<u32>,
    /// Each member's squared norm of its state coordinates and its section.
    squared_norm: Vec<f32>,
    section: Vec<u32>,
    members_per_set: usize,
    coordinates_per_pair: usize,
    number_of_donors: usize,
    number_of_sections: usize,
    layout: KernelLayout,
    device: Device,
}

impl SetsOnDevice {
    /// The sets of `anchor_pairs` (each with its matched pairs) on
    /// `device`, each member with its section from `section_index_of_pair`;
    /// a run [`cuda_cannot_fit`] is refused.
    pub fn new(
        anchor_pairs: &[u32],
        matched: &MatchedOtherDonorPairs,
        states: &PairStates,
        section_index_of_pair: &[usize],
        number_of_sections: usize,
        device: &Device,
    ) -> anyhow::Result<Self> {
        Self::with_layout(
            anchor_pairs,
            matched,
            states,
            section_index_of_pair,
            number_of_sections,
            KernelLayout::GPU,
            device,
        )
    }

    /// As [`SetsOnDevice::new`], the kernel split as `layout` says.
    pub fn with_layout(
        anchor_pairs: &[u32],
        matched: &MatchedOtherDonorPairs,
        states: &PairStates,
        section_index_of_pair: &[usize],
        number_of_sections: usize,
        layout: KernelLayout,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let members_per_set = matched.members_per_set();
        if let Some(reason) = cuda_cannot_fit(
            members_per_set,
            states.number_of_donors,
            states.coordinates_per_pair,
        ) {
            anyhow::bail!("--device cuda: {reason}");
        }
        anyhow::ensure!(
            number_of_sections < NO_SECTION as usize,
            "{number_of_sections} sections"
        );
        let member_pair: Vec<u32> = anchor_pairs
            .iter()
            .flat_map(|&anchor| matched.members_of_set(anchor))
            .collect();
        let members = GatheredMembers::of(&member_pair, states, section_index_of_pair);
        let on_device = |values: &[u32]| Tensor::from_slice(values, values.len(), device);
        let tensors = SetTensors {
            coordinates: Tensor::from_slice(
                &members.coordinates,
                members.coordinates.len(),
                device,
            )?,
            donor: on_device(&members.donor)?,
            section: on_device(&members.section)?,
        };
        Ok(Self {
            tensors,
            member_pair,
            squared_norm: members.squared_norm,
            section: members.section,
            members_per_set,
            coordinates_per_pair: states.coordinates_per_pair,
            number_of_donors: states.number_of_donors,
            number_of_sections,
            layout,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn block_width(&self) -> usize {
        self.number_of_donors * self.coordinates_per_pair
    }

    /// A gene's rows: its sets with any activity (`activity_of_pair`, dense
    /// over all pairs; [`set_has_activity`]), and the full fit's and each
    /// section's refit's [`FitScale`].
    pub fn rows_of_gene(&self, activity_of_pair: &[f32]) -> GeneRows {
        let m = self.members_per_set;
        let (mut row_set, mut row_activity) = (Vec::new(), Vec::new());
        for (set, members) in self.member_pair.chunks(m).enumerate() {
            if set_has_activity(members.iter().copied(), activity_of_pair) {
                row_set.push(set as u32);
                row_activity.extend(members.iter().map(|&p| activity_of_pair[p as usize]));
            }
        }
        let squared_norm = members_of_rows(&self.squared_norm, &row_set, m);
        let section = members_of_rows(&self.section, &row_set, m);
        let members = MembersOfSets {
            activity: &row_activity,
            squared_norm: &squared_norm,
            section: &section,
            members_per_set: m,
        };
        let scale_of_fit = std::iter::once(None)
            .chain((0..self.number_of_sections as u32).map(Some))
            .map(|left_out| {
                let (kept, bound) = members.kept_activity_and_curvature(left_out);
                FitScale::of(&kept, bound)
            })
            .collect();
        GeneRows {
            row_set,
            row_activity,
            scale_of_fit,
        }
    }

    /// Device bytes a gene's rows and its items take while its block is
    /// fitted.
    pub fn bytes_of_gene(&self, gene: &GeneRows) -> usize {
        let rows = gene.row_set.len() * (self.members_per_set + 1);
        let items = gene.scale_of_fit.len() * self.block_width() * LIVE_TENSORS_PER_ITEM;
        (rows + items) * std::mem::size_of::<f32>()
    }
}

/// `per_member` (`[sets × members]`) at the sets `row_set`, in their order.
fn members_of_rows<T: Copy>(per_member: &[T], row_set: &[u32], members: usize) -> Vec<T> {
    row_set
        .iter()
        .flat_map(|&s| {
            per_member[s as usize * members..(s as usize + 1) * members]
                .iter()
                .copied()
        })
        .collect()
}

/// One gene's sets with counts and its fits' scales, read on the CPU.
pub struct GeneRows {
    /// The anchor sets with any of the gene's activity.
    row_set: Vec<u32>,
    /// `[rows × members]`: the gene's activity on each member.
    row_activity: Vec<f32>,
    /// The full fit's, then each section's refit's.
    scale_of_fit: Vec<FitScale>,
}

impl GeneRows {
    pub fn number_of_rows(&self) -> usize {
        self.row_set.len()
    }
}

/// A block of genes' rows on the device. Every array has at least one
/// entry (a device buffer cannot be empty).
fn row_tensors(sets: &SetsOnDevice, genes: &[GeneRows]) -> anyhow::Result<RowTensors> {
    let m = sets.members_per_set;
    let rows: usize = genes.iter().map(GeneRows::number_of_rows).sum();
    anyhow::ensure!(
        rows < u32::MAX as usize,
        "{rows} rows in one block of genes"
    );
    let mut gene_row_begin = Vec::with_capacity(genes.len() + 1);
    let mut row_set = Vec::with_capacity(rows.max(1));
    let mut row_activity = Vec::with_capacity(rows.max(1) * m);
    gene_row_begin.push(0u32);
    for gene in genes {
        row_set.extend_from_slice(&gene.row_set);
        row_activity.extend_from_slice(&gene.row_activity);
        gene_row_begin.push(row_set.len() as u32);
    }
    if rows == 0 {
        row_set.push(0);
        row_activity.resize(m, 0.0);
    }
    let device = &sets.device;
    Ok(RowTensors {
        gene_row_begin_on_device: Tensor::from_slice(
            &gene_row_begin,
            gene_row_begin.len(),
            device,
        )?,
        gene_row_begin,
        row_set: Tensor::from_slice(&row_set, row_set.len(), device)?,
        row_activity: Tensor::from_slice(&row_activity, row_activity.len(), device)?,
    })
}

/// The rows of each gene with a fit still running (`running`, by gene) cut
/// into chunks of `rows_per_chunk`, a thread block each, so a gene whose
/// fits have all stopped takes no block. The arrays have at least one
/// entry; only `chunks` are read.
fn chunk_tensors(
    sets: &SetsOnDevice,
    rows: &RowTensors,
    running: &[bool],
    rows_per_chunk: usize,
) -> anyhow::Result<ChunkTensors> {
    let (mut chunk_gene, mut chunk_row_begin) = (Vec::new(), Vec::new());
    for (g, (bounds, _)) in rows
        .gene_row_begin
        .windows(2)
        .zip(running)
        .enumerate()
        .filter(|(_, (_, &running))| running)
    {
        for begin in (bounds[0]..bounds[1]).step_by(rows_per_chunk) {
            chunk_gene.push(g as u32);
            chunk_row_begin.push(begin);
        }
    }
    let chunks = chunk_gene.len();
    if chunks == 0 {
        chunk_gene.push(0);
        chunk_row_begin.push(0);
    }
    let device = &sets.device;
    Ok(ChunkTensors {
        chunk_gene: Tensor::from_slice(&chunk_gene, chunk_gene.len(), device)?,
        chunk_row_begin: Tensor::from_slice(&chunk_row_begin, chunk_row_begin.len(), device)?,
        chunks,
    })
}

/// Fit a block of genes: each gene's full fit, then its refits without
/// each section, with how many reached the iteration cap and the
/// iterations they ran.
pub fn fit_block_of_genes(
    sets: &SetsOnDevice,
    genes: &[GeneRows],
    settings: &ContrastFitSettings,
) -> anyhow::Result<Vec<FittedGene>> {
    if genes.is_empty() {
        return Ok(Vec::new());
    }
    let rows = row_tensors(sets, genes)?;
    let sections = sets.number_of_sections;
    // phase 1: each gene's full fit, from 0
    let full_scales: Vec<FitScale> = genes.iter().map(|g| g.scale_of_fit[0]).collect();
    let full_fits = fista_on_items(sets, &rows, &[NO_SECTION], None, &full_scales, settings)?;
    let mut fits = full_fits
        .deviation
        .to_vec2::<f32>()?
        .into_iter()
        .zip(&full_fits.reached_iteration_cap)
        .map(|(deviation, &reached_cap)| FittedGene {
            deviation,
            deviation_without_section: Vec::with_capacity(sections),
            fits_at_iteration_cap: usize::from(reached_cap),
            iterations: IterationCounts::default(),
        })
        .collect::<Vec<_>>();
    // phase 2: each gene's refit without each section, from its full fit
    let mut refit_iterations = Vec::new();
    if sections > 0 {
        let item_gene: Vec<u32> = (0..genes.len() as u32)
            .flat_map(|g| std::iter::repeat_n(g, sections))
            .collect();
        let starts = legume_numeric::candle::fast_index::gather_rows(
            &full_fits.deviation,
            &Tensor::new(item_gene.as_slice(), &sets.device)?,
        )?;
        let refit_scales: Vec<FitScale> = genes
            .iter()
            .flat_map(|g| g.scale_of_fit[1..].iter().copied())
            .collect();
        let left_out: Vec<u32> = (0..sections as u32).collect();
        let refits = fista_on_items(
            sets,
            &rows,
            &left_out,
            Some(starts),
            &refit_scales,
            settings,
        )?;
        for ((refit, &reached_cap), &g) in refits
            .deviation
            .to_vec2::<f32>()?
            .into_iter()
            .zip(&refits.reached_iteration_cap)
            .zip(&item_gene)
        {
            let fit = &mut fits[g as usize];
            fit.deviation_without_section.push(refit);
            fit.fits_at_iteration_cap += usize::from(reached_cap);
        }
        refit_iterations = refits.iterations;
    }
    for (g, fit) in fits.iter_mut().enumerate() {
        let refits = refit_iterations.get(g * sections..(g + 1) * sections);
        fit.iterations = IterationCounts::of(
            std::iter::once(full_fits.iterations[g]).chain(refits.into_iter().flatten().copied()),
        );
    }
    Ok(fits)
}

/// A batch's fitted items: `[items, donors × width]`, and per item whether
/// it reached `max_iterations` before converging and the iterations it ran.
struct ItemFits {
    deviation: Tensor,
    reached_iteration_cap: Vec<bool>,
    iterations: Vec<usize>,
}

/// FISTA on the items of a block: gene `g`'s fit `f` is item `g · fits +
/// f`, `fits = left_out.len()`, fit `f` leaving out section `left_out[f]`
/// ([`NO_SECTION`]: none), scaled by `scales[item]`, from `start` (`[items,
/// donors × width]`) or 0.
fn fista_on_items(
    sets: &SetsOnDevice,
    rows: &RowTensors,
    left_out: &[u32],
    start: Option<Tensor>,
    scales: &[FitScale],
    settings: &ContrastFitSettings,
) -> anyhow::Result<ItemFits> {
    let device = &sets.device;
    let items = scales.len();
    let fits = left_out.len();
    let width = sets.coordinates_per_pair;
    let donors = sets.number_of_donors;
    let block_width = sets.block_width();
    let column = |values: Vec<f32>| Tensor::from_vec(values, (items, 1), device);
    let total_activity = column(
        scales
            .iter()
            .map(|s| (s.total_activity as f32).max(f32::MIN_POSITIVE))
            .collect(),
    )?;
    let step = column(scales.iter().map(|s| s.step).collect())?;
    let threshold = step.affine(settings.group_lasso_penalty as f64, 0.0)?;
    let left_out_of_fit = Tensor::new(left_out, device)?;
    // at least 1: `SetsOnDevice::new` refuses a run too wide for one fit
    let fits_per_launch = sets.layout.fits_per_launch(block_width);
    let rows_per_chunk = sets.layout.rows_per_chunk(fits_per_launch.min(fits));
    let launches: Vec<ContrastLaunch> = (0..fits)
        .step_by(fits_per_launch)
        .map(|fit_begin| ContrastLaunch {
            fits: fits as u32,
            fit_begin: fit_begin as u32,
            fit_count: fits_per_launch.min(fits - fit_begin) as u32,
            block_width: block_width as u32,
            width: width as u32,
            members: sets.members_per_set as u32,
            rows_per_chunk: rows_per_chunk as u32,
            threads: sets.layout.threads as u32,
        })
        .collect();
    let running_of_item: Vec<bool> = scales.iter().map(|s| s.total_activity > 0.0).collect();
    let mut running_genes = genes_running(&running_of_item, fits);
    let mut chunks = chunk_tensors(sets, rows, &running_genes, rows_per_chunk)?;

    let mut deviation = match start {
        Some(start) => start,
        None => Tensor::zeros((items, block_width), DType::F32, device)?,
    };
    let mut extrapolated = deviation.clone();
    let mut momentum = Tensor::ones((items, 1), DType::F32, device)?;
    // 1 while the item is still being fitted; an item without activity never
    // runs, as in `contrast_fit::fit_together`
    let mut active = column(
        running_of_item
            .iter()
            .map(|&running| f32::from(u8::from(running)))
            .collect(),
    )?;
    let mut iterations_of_item = Tensor::zeros((items, 1), DType::F32, device)?;
    let tolerance_squared = (settings.gradient_mapping_tolerance as f64).powi(2);
    let step_tolerance = step.sqr()?.affine(tolerance_squared, 0.0)?;
    for iteration in 0..settings.max_iterations {
        let gradient = Tensor::zeros((items, block_width), DType::F32, device)?;
        for &launch in &launches {
            gradient.inplace_op1(&ContrastGradient {
                extrapolated: &extrapolated,
                active: &active,
                left_out: &left_out_of_fit,
                rows,
                chunks: &chunks,
                sets: &sets.tensors,
                launch,
            })?;
        }
        let gradient = gradient.broadcast_div(&total_activity)?;
        let stepped = extrapolated.sub(&gradient.broadcast_mul(&step)?)?;
        let next = shrink_each_donor_row(&stepped, &threshold, donors, width)?;
        // restart the momentum when the step goes against the gradient
        let against_gradient = extrapolated
            .sub(&next)?
            .mul(&next.sub(&deviation)?)?
            .sum_keepdim(1)?;
        let restart = against_gradient.gt(0.0)?;
        let next_momentum = momentum.sqr()?.affine(4.0, 1.0)?.sqrt()?.affine(0.5, 0.5)?;
        let blend = momentum.affine(1.0, -1.0)?.div(&next_momentum)?;
        let blend = restart.where_cond(&blend.zeros_like()?, &blend)?;
        momentum = restart.where_cond(&momentum.ones_like()?, &next_momentum)?;
        // stop at the gradient mapping (y − next) / step, 0 only at an optimum:
        // ‖y − next‖² ≤ (tolerance · step)²
        let stopped = extrapolated
            .sub(&next)?
            .sqr()?
            .sum_keepdim(1)?
            .le(&step_tolerance)?
            .to_dtype(DType::F32)?;
        iterations_of_item = iterations_of_item.add(&active)?;
        // stopped items keep their coefficients; running ones take the step
        let next = blend_where_active(&next, &deviation, &active)?;
        // a stopped item's next is its deviation, so its extrapolation is too
        extrapolated = next.add(&next.sub(&deviation)?.broadcast_mul(&blend)?)?;
        deviation = next;
        active = active.mul(&stopped.affine(-1.0, 1.0)?)?;
        // every few iterations: stop when every item has, and drop the genes
        // whose fits have all stopped from the thread blocks
        if (iteration + 1) % ITERATIONS_PER_STOPPING_CHECK == 0 {
            let running = genes_running(&items_running(&active)?, fits);
            if !running.contains(&true) {
                break;
            }
            if running != running_genes {
                chunks = chunk_tensors(sets, rows, &running, rows_per_chunk)?;
                running_genes = running;
            }
        }
    }
    Ok(ItemFits {
        deviation,
        // an item still running ran out of iterations before it converged
        reached_iteration_cap: items_running(&active)?,
        iterations: iterations_of_item
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|i| i as usize)
            .collect(),
    })
}

/// Which items are still running, from `active` (`[items, 1]`, 1 or 0).
fn items_running(active: &Tensor) -> anyhow::Result<Vec<bool>> {
    Ok(active
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|a| a > 0.0)
        .collect())
}

/// Per gene, whether any of its `fits` items (gene-major) is running.
fn genes_running(running_of_item: &[bool], fits: usize) -> Vec<bool> {
    running_of_item
        .chunks(fits.max(1))
        .map(|of_gene| of_gene.contains(&true))
        .collect()
}

/// `value` where `active` (`[items, 1]`) is 1, `otherwise` where it is 0.
fn blend_where_active(
    value: &Tensor,
    otherwise: &Tensor,
    active: &Tensor,
) -> anyhow::Result<Tensor> {
    Ok(otherwise.add(&value.sub(otherwise)?.broadcast_mul(active)?)?)
}

/// The group-lasso proximal step on `[items, donors × width]`: each donor
/// row shrunk in norm by the item's `threshold` (`[items, 1]`), or set to 0
/// when its norm is below it.
fn shrink_each_donor_row(
    deviation: &Tensor,
    threshold: &Tensor,
    donors: usize,
    width: usize,
) -> anyhow::Result<Tensor> {
    let items = deviation.dim(0)?;
    let rows = deviation.reshape((items, donors, width))?;
    let norm = rows.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-30)?;
    let keep = norm
        .broadcast_div(&threshold.unsqueeze(2)?)?
        .recip()?
        .affine(-1.0, 1.0)?
        .relu()?;
    Ok(rows
        .broadcast_mul(&keep)?
        .reshape((items, donors * width))?)
}
