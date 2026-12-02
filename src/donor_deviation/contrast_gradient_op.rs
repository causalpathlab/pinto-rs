//! The contrast's gradient for a block of genes and their fits, as one
//! candle in-place op ([`ContrastGradient`]): plain Rust on the CPU (the
//! reference the tests check), one kernel on CUDA, compiled at first use.
//!
//! A gene's rows are only its sets with counts (`batched_contrast_fit`), so
//! a sparse gene costs its few sets, as on the CPU path. A thread block
//! takes a chunk of one gene's rows (its sets), with the deviations of the
//! gene's fits (the full fit, or the refits without each section) in
//! shared memory. Its threads take the rows a few at a time, one thread per
//! (row, fit), so the fits of one row add into different gradients and
//! never wait on each other. A thread scores the set's members (each by
//! its own donor's deviation, a member of the left-out section at −∞),
//! takes their softmax, and adds each member's
//! `(set activity · P(m) − activity(m)) · coordinates(m)` into its donor's
//! row of the fit's gradient, held in shared memory and added to the output
//! once per block. A fit that has stopped is skipped, and a block whose gene
//! has no fit running exits at once. Sums are not ordered as on the CPU, so
//! results agree with it to rounding, not bit for bit.

use super::contrast_fit::dot;
use legume_numeric::candle::candle_core::{
    self, CpuStorage, InplaceOp1, Layout, Result, Storage, Tensor,
};
use std::sync::RwLockReadGuard;

/// The section a fit leaves out when it leaves none: the full fit.
pub(super) const NO_SECTION: u32 = u32::MAX;

/// The most members a set may have on the device (`--matched-pairs` at
/// most one fewer): the kernel keeps a set's scores in an array of this
/// size, in local memory whatever its size.
pub(super) const MAX_MEMBERS_PER_SET: usize = 128;

/// Shared memory a block may take without opting in to more.
const SHARED_BYTES: usize = 48 * 1024;

/// Shared-memory floats one fit of a launch takes in a block: its
/// deviation and its gradient (`block_width` each) and its running flag,
/// laid out as the kernel's `deviation_of_fit`, `gradient_of_fit` and
/// `active_of_fit`.
fn shared_floats_per_fit(block_width: usize) -> usize {
    2 * block_width + 1
}

/// How the kernel splits a block of genes: threads per thread block, the
/// passes a block makes over its chunk of rows (each pass `threads / fits`
/// rows), and the fits one launch takes at most. [`KernelLayout::GPU`] is
/// the one runs use; the tests take a tiny one, so that a gene spans
/// several chunks and the fits several launches.
#[derive(Clone, Copy, Debug)]
pub(super) struct KernelLayout {
    pub threads: usize,
    pub passes_per_chunk: usize,
    pub max_fits_per_launch: usize,
}

impl KernelLayout {
    /// 256 threads; 16 passes, short enough that a gene's rows spread over
    /// many blocks even when only a few genes still run, long enough that a
    /// block does real work for the deviations it loads; 32 fits, so each
    /// pass takes several rows.
    pub const GPU: Self = Self {
        threads: 256,
        passes_per_chunk: 16,
        max_fits_per_launch: 32,
    };

    /// Rows (sets of one gene) per thread block in a launch of `fit_count`
    /// fits.
    pub fn rows_per_chunk(&self, fit_count: usize) -> usize {
        (self.threads / fit_count.max(1)).max(1) * self.passes_per_chunk
    }

    /// How many fits one launch takes: as many as a block's shared memory
    /// holds, at most `max_fits_per_launch` and the threads (a thread per
    /// fit of a row).
    pub fn fits_per_launch(&self, block_width: usize) -> usize {
        (SHARED_BYTES / std::mem::size_of::<f32>() / shared_floats_per_fit(block_width))
            .min(self.max_fits_per_launch)
            .min(self.threads)
    }
}

/// Every anchor set's members, on the device: `[sets × members × width]`
/// state coordinates, `[sets × members]` donors and sections.
pub(super) struct SetTensors {
    pub coordinates: Tensor,
    pub donor: Tensor,
    pub section: Tensor,
}

/// A block of genes' rows: gene `g`'s are rows `gene_row_begin[g]..
/// gene_row_begin[g + 1]`, kept on the host and the device; each row's set
/// and its members' activities (`[rows × members]`) on the device.
pub(super) struct RowTensors {
    pub gene_row_begin: Vec<u32>,
    pub gene_row_begin_on_device: Tensor,
    pub row_set: Tensor,
    pub row_activity: Tensor,
}

impl RowTensors {
    pub fn number_of_genes(&self) -> usize {
        self.gene_row_begin.len() - 1
    }
}

/// The thread blocks' chunks of rows: chunk `c` is gene `chunk_gene[c]`'s
/// rows from `chunk_row_begin[c]`, a launch's `rows_per_chunk` at most;
/// only the first `chunks` entries are read.
pub(super) struct ChunkTensors {
    pub chunk_gene: Tensor,
    pub chunk_row_begin: Tensor,
    pub chunks: usize,
}

/// The shape of one launch: fits `fit_begin..fit_begin + fit_count` of
/// every gene, `fits` per gene in the item layout (`item = gene · fits +
/// fit`), blocks of `threads` threads each taking `rows_per_chunk` rows at
/// most. `ContrastLaunch` in the kernel.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(super) struct ContrastLaunch {
    pub fits: u32,
    pub fit_begin: u32,
    pub fit_count: u32,
    pub block_width: u32,
    pub width: u32,
    pub members: u32,
    pub rows_per_chunk: u32,
    pub threads: u32,
}

// SAFETY: `ContrastLaunch` is `#[repr(C)]` plain data, passed by value as
// the kernel's `ContrastLaunch`.
#[cfg(feature = "cuda")]
unsafe impl candle_core::cuda_backend::cudarc::driver::DeviceRepr for ContrastLaunch {}

/// Adds, into the `[genes · fits, donors × width]` tensor it runs on, the
/// gradient of each running fit's loss at `extrapolated` (same layout),
/// not yet divided by the fit's total activity. `active` is `[genes ·
/// fits]` (1 running, 0 stopped), `left_out` the section each fit leaves
/// out (`[fits]`, [`NO_SECTION`] for none).
pub(super) struct ContrastGradient<'a> {
    pub extrapolated: &'a Tensor,
    pub active: &'a Tensor,
    pub left_out: &'a Tensor,
    pub rows: &'a RowTensors,
    pub chunks: &'a ChunkTensors,
    pub sets: &'a SetTensors,
    pub launch: ContrastLaunch,
}

/// A contiguous tensor's storage, read-locked.
fn storage(t: &Tensor) -> Result<RwLockReadGuard<'_, Storage>> {
    let (s, l) = t.storage_and_layout();
    if l.contiguous_offsets() != Some((0, t.elem_count())) {
        candle_core::bail!("contrast gradient needs whole contiguous tensors");
    }
    Ok(s)
}

impl ContrastGradient<'_> {
    /// What the kernel needs of a launch: the whole `[genes · fits, donors
    /// × width]` output (it writes every item's gradient by its offset),
    /// and a thread for each fit of the launch (a pass takes `threads /
    /// fits` rows).
    fn check_launch(&self, layout: &Layout) -> Result<()> {
        let p = self.launch;
        if p.fit_count == 0 || p.fit_count > p.threads {
            candle_core::bail!(
                "contrast gradient: {} fits in a launch of {} threads",
                p.fit_count,
                p.threads
            );
        }
        let items = self.rows.number_of_genes() * p.fits as usize;
        if layout.contiguous_offsets() != Some((0, items * p.block_width as usize)) {
            candle_core::bail!(
                "contrast gradient: the output must be a whole contiguous [{items}, {}] tensor",
                p.block_width
            );
        }
        Ok(())
    }

    fn inputs(&self) -> Result<[RwLockReadGuard<'_, Storage>; 11]> {
        let (r, c, s) = (self.rows, self.chunks, self.sets);
        Ok([
            storage(self.extrapolated)?,
            storage(self.active)?,
            storage(self.left_out)?,
            storage(&r.gene_row_begin_on_device)?,
            storage(&c.chunk_gene)?,
            storage(&c.chunk_row_begin)?,
            storage(&r.row_set)?,
            storage(&r.row_activity)?,
            storage(&s.coordinates)?,
            storage(&s.donor)?,
            storage(&s.section)?,
        ])
    }
}

fn cpu_f32<'a>(s: &'a Storage, what: &str) -> Result<&'a [f32]> {
    match s {
        Storage::Cpu(CpuStorage::F32(v)) => Ok(v),
        _ => candle_core::bail!("contrast gradient: {what} must be f32 on the cpu"),
    }
}

fn cpu_u32<'a>(s: &'a Storage, what: &str) -> Result<&'a [u32]> {
    match s {
        Storage::Cpu(CpuStorage::U32(v)) => Ok(v),
        _ => candle_core::bail!("contrast gradient: {what} must be u32 on the cpu"),
    }
}

impl InplaceOp1 for ContrastGradient<'_> {
    fn name(&self) -> &'static str {
        "contrast-gradient"
    }

    /// The kernel's arithmetic, chunk by chunk as its thread blocks take
    /// them, on one thread (the CPU path proper is `contrast_fit`; this is
    /// the reference the device path is tested against).
    fn cpu_fwd(&self, out: &mut CpuStorage, layout: &Layout) -> Result<()> {
        self.check_launch(layout)?;
        let CpuStorage::F32(out) = out else {
            candle_core::bail!("contrast gradient: the output must be f32")
        };
        let [x, act, lo, gr, cg, cb, rs, ra, z, dn, sc] = self.inputs()?;
        let (extrapolated, active, left_out) = (
            cpu_f32(&x, "extrapolated")?,
            cpu_f32(&act, "active")?,
            cpu_u32(&lo, "left_out")?,
        );
        let (gene_row_begin, chunk_gene, chunk_row_begin) = (
            cpu_u32(&gr, "gene_row_begin")?,
            cpu_u32(&cg, "chunk_gene")?,
            cpu_u32(&cb, "chunk_row_begin")?,
        );
        let (row_set, row_activity) = (cpu_u32(&rs, "row_set")?, cpu_f32(&ra, "row_activity")?);
        let (coordinates, donor, section) = (
            cpu_f32(&z, "coordinates")?,
            cpu_u32(&dn, "donor")?,
            cpu_u32(&sc, "section")?,
        );
        let p = self.launch;
        let (fits, bw, width, members) = (
            p.fits as usize,
            p.block_width as usize,
            p.width as usize,
            p.members as usize,
        );
        let fit_range = p.fit_begin as usize..(p.fit_begin + p.fit_count) as usize;
        let mut score = vec![0f32; members];
        for chunk in 0..self.chunks.chunks {
            let gene = chunk_gene[chunk] as usize;
            let begin = chunk_row_begin[chunk] as usize;
            let end = (begin + p.rows_per_chunk as usize).min(gene_row_begin[gene + 1] as usize);
            for r in begin..end {
                let set = row_set[r] as usize;
                let a = &row_activity[r * members..(r + 1) * members];
                let z = &coordinates[set * members * width..(set + 1) * members * width];
                let d = &donor[set * members..(set + 1) * members];
                let s = &section[set * members..(set + 1) * members];
                let coordinates_of = |m: usize| &z[m * width..(m + 1) * width];
                for f in fit_range.clone() {
                    let item = gene * fits + f;
                    let left = left_out[f];
                    if active[item] <= 0.0 || s[0] == left {
                        continue;
                    }
                    let delta = &extrapolated[item * bw..(item + 1) * bw];
                    let (mut kept, mut top) = (0f32, f32::NEG_INFINITY);
                    for m in 0..members {
                        if s[m] == left {
                            score[m] = f32::NEG_INFINITY;
                            continue;
                        }
                        kept += a[m];
                        let donor_row = d[m] as usize * width..(d[m] as usize + 1) * width;
                        score[m] = dot(&delta[donor_row], coordinates_of(m));
                        top = top.max(score[m]);
                    }
                    if kept <= 0.0 {
                        continue;
                    }
                    let mut partition = 0f32;
                    for m in 0..members {
                        score[m] = if s[m] == left {
                            0.0
                        } else {
                            (score[m] - top).exp()
                        };
                        partition += score[m];
                    }
                    let g = &mut out[item * bw..(item + 1) * bw];
                    for m in (0..members).filter(|&m| s[m] != left) {
                        let weight = kept * score[m] / partition - a[m];
                        let gd = &mut g[d[m] as usize * width..(d[m] as usize + 1) * width];
                        for (gw, x) in gd.iter_mut().zip(coordinates_of(m)) {
                            *gw += weight * x;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, out: &mut candle_core::CudaStorage, layout: &Layout) -> Result<()> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        self.check_launch(layout)?;
        if self.chunks.chunks == 0 {
            return Ok(());
        }
        let func = out.device().get_or_load_custom_func(
            "contrast_gradient",
            "pinto_contrast_gradient",
            cuda_ptx()?,
        )?;
        fn cuda(s: &Storage) -> Result<&candle_core::CudaStorage> {
            match s {
                Storage::Cuda(c) => Ok(c),
                _ => candle_core::bail!("contrast gradient inputs must be on the cuda device"),
            }
        }
        let [x, act, lo, gr, cg, cb, rs, ra, z, dn, sc] = &self.inputs()?;
        let p = self.launch;
        let cfg = LaunchConfig {
            grid_dim: (self.chunks.chunks as u32, 1, 1),
            block_dim: (p.threads, 1, 1),
            shared_mem_bytes: (p.fit_count as usize
                * shared_floats_per_fit(p.block_width as usize)
                * std::mem::size_of::<f32>()) as u32,
        };
        let mut b = func.builder();
        b.arg(cuda(x)?.as_cuda_slice::<f32>()?)
            .arg(cuda(act)?.as_cuda_slice::<f32>()?)
            .arg(cuda(lo)?.as_cuda_slice::<u32>()?)
            .arg(cuda(gr)?.as_cuda_slice::<u32>()?)
            .arg(cuda(cg)?.as_cuda_slice::<u32>()?)
            .arg(cuda(cb)?.as_cuda_slice::<u32>()?)
            .arg(cuda(rs)?.as_cuda_slice::<u32>()?)
            .arg(cuda(ra)?.as_cuda_slice::<f32>()?)
            .arg(cuda(z)?.as_cuda_slice::<f32>()?)
            .arg(cuda(dn)?.as_cuda_slice::<u32>()?)
            .arg(cuda(sc)?.as_cuda_slice::<u32>()?)
            .arg(out.as_cuda_slice_mut::<f32>()?)
            .arg(&p);
        // SAFETY: the arguments match `contrast_gradient` in CUDA_SRC, every
        // index the kernel reads is bounded by the shapes the host built
        // (`batched_contrast_fit`), and it writes only the output's items
        // (`check_launch`).
        unsafe { b.launch(cfg) }.w()?;
        Ok(())
    }
}

/// The kernel; `MAX_MEMBERS` is defined ahead of it from
/// [`MAX_MEMBERS_PER_SET`] ([`cuda_ptx`]).
#[cfg(feature = "cuda")]
const CUDA_SRC: &str = r#"
struct ContrastLaunch {
    unsigned int fits;
    unsigned int fit_begin;
    unsigned int fit_count;
    unsigned int block_width;
    unsigned int width;
    unsigned int members;
    unsigned int rows_per_chunk;
    unsigned int threads;
};

extern "C" __global__ void contrast_gradient(
    const float* __restrict__ extrapolated,
    const float* __restrict__ active,
    const unsigned int* __restrict__ left_out,
    const unsigned int* __restrict__ gene_row_begin,
    const unsigned int* __restrict__ chunk_gene,
    const unsigned int* __restrict__ chunk_row_begin,
    const unsigned int* __restrict__ row_set,
    const float* __restrict__ row_activity,
    const float* __restrict__ coordinates,
    const unsigned int* __restrict__ donor,
    const unsigned int* __restrict__ section,
    float* __restrict__ gradient,
    const ContrastLaunch p)
{
    // per fit of the launch: deviation and gradient, then the running flags
    // (`shared_floats_per_fit`)
    extern __shared__ float shared[];
    const unsigned int fc = p.fit_count, bw = p.block_width;
    float* deviation_of_fit = shared;
    float* gradient_of_fit = shared + fc * bw;
    float* active_of_fit = shared + 2 * fc * bw;
    const unsigned int gene = chunk_gene[blockIdx.x];
    const size_t first_item = (size_t)gene * p.fits + p.fit_begin;
    for (unsigned int i = threadIdx.x; i < fc; i += blockDim.x)
        active_of_fit[i] = active[first_item + i];
    __syncthreads();
    // a gene with no fit running loads nothing
    bool any = false;
    for (unsigned int f = 0; f < fc; ++f) any = any || active_of_fit[f] > 0.0f;
    if (!any) return;
    for (unsigned int i = threadIdx.x; i < fc * bw; i += blockDim.x) {
        deviation_of_fit[i] = extrapolated[first_item * bw + i];
        gradient_of_fit[i] = 0.0f;
    }
    __syncthreads();
    const float neg_inf = __int_as_float(0xff800000);
    const unsigned int begin = chunk_row_begin[blockIdx.x];
    const unsigned int end = min(begin + p.rows_per_chunk, gene_row_begin[gene + 1]);
    float score[MAX_MEMBERS];
    // the threads of a pass take `rows_per_pass` rows, one fit each: fits
    // of one row add into different fits' gradients, so they never collide
    const unsigned int f = threadIdx.x % fc;
    const unsigned int rows_per_pass = blockDim.x / fc;
    const unsigned int out = left_out[p.fit_begin + f];
    const bool runs = threadIdx.x < rows_per_pass * fc && active_of_fit[f] > 0.0f;
    const float* delta = deviation_of_fit + f * bw;
    float* g = gradient_of_fit + f * bw;
    for (unsigned int r = begin + threadIdx.x / fc; runs && r < end; r += rows_per_pass) {
        const unsigned int set = row_set[r];
        const unsigned int* s = section + (size_t)set * p.members;
        if (s[0] == out) continue;
        const float* a = row_activity + (size_t)r * p.members;
        const float* z = coordinates + (size_t)set * p.members * p.width;
        const unsigned int* d = donor + (size_t)set * p.members;
        float kept = 0.0f, top = neg_inf;
        for (unsigned int m = 0; m < p.members; ++m) {
            if (s[m] == out) { score[m] = neg_inf; continue; }
            kept += a[m];
            const float* row = delta + d[m] * p.width;
            const float* x = z + m * p.width;
            float v = 0.0f;
            for (unsigned int w = 0; w < p.width; ++w) v += row[w] * x[w];
            score[m] = v;
            top = fmaxf(top, v);
        }
        if (kept <= 0.0f) continue;
        float partition = 0.0f;
        for (unsigned int m = 0; m < p.members; ++m) {
            const float e = s[m] == out ? 0.0f : expf(score[m] - top);
            score[m] = e;
            partition += e;
        }
        for (unsigned int m = 0; m < p.members; ++m) {
            if (s[m] == out) continue;
            const float weight = kept * score[m] / partition - a[m];
            if (weight == 0.0f) continue;
            float* gd = g + d[m] * p.width;
            const float* x = z + m * p.width;
            for (unsigned int w = 0; w < p.width; ++w) atomicAdd(gd + w, weight * x[w]);
        }
    }
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < fc * bw; i += blockDim.x) {
        const float v = gradient_of_fit[i];
        if (v != 0.0f) atomicAdd(gradient + first_item * bw + i, v);
    }
}
"#;

/// The kernel's PTX, with `MAX_MEMBERS` set from [`MAX_MEMBERS_PER_SET`].
#[cfg(feature = "cuda")]
fn cuda_ptx() -> Result<&'static str> {
    static PTX: std::sync::OnceLock<std::result::Result<String, String>> =
        std::sync::OnceLock::new();
    crate::util::device::ptx_compiled_once(
        &PTX,
        || format!("#define MAX_MEMBERS {MAX_MEMBERS_PER_SET}\n{CUDA_SRC}"),
        "contrast gradient",
    )
}
