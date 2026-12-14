# PINTO

**P**roximity-derived **I**nteraction **N**etwork analysis to dissect **T**issue
**O**rganizations.

PINTO segments spatial transcriptomics tissue into coherent regions by
clustering cell-cell edges of a spatial KNN graph. Each edge carries an
expression profile, and a collapsed Gibbs sampler assigns edges to communities;
per-cell soft membership falls out of the edge labels.

This is the standalone crate extracted from
[`legume-rs`](https://github.com/causalpathlab/legume-rs). The crates.io
package is `pinto-rs`; the installed binary is `pinto`. Its terminal
screens use [`legume-tui`](https://crates.io/crates/legume-tui), which the
other legume viewers share.

## Installation

```sh
cargo install pinto-rs
# optional: --features hdf5 / cuda / metal
```

## Subcommands

The commands sit under a few verbs:

| command | what it does |
|---|---|
| `pinto fit <method>` | a fit: `lc`, `dsvd`, `cage`, `cage-cell`, and the spatial baselines `spatialde2`, `stagate`, `spatialpca`, `mefisto` (and each as `-pb`) |
| `pinto apply <op>` | on a fitted run: `predict`, `impute`, `propensity` |
| `pinto lra`, `pinto lra simulate` | ligand-receptor analysis, and its power and calibration check |
| `pinto sim <op>` | simulation with a planted truth: `new`, `score`, `pairs`, `baseline` |
| `pinto compare`, `pinto view`, `pinto run`, `pinto mcp` | as before |
| `pinto session <op>` | the detachable sessions: `list`, `attach`, `kill`, `rename` |

The sections below are headed by the method's own name.

Every run writes `{out}.pinto.json`, the manifest the other commands find
its files by. Commands that record into a run's manifest (lra and its power
check, several at once on one fit among them) take turns on it through a
hidden lock file beside it (`.run1.pinto.json.lock` beside
`run1.pinto.json`), which is kept. It is not an output: a run copied or
packaged without it loses nothing.

### `lc` (link-community), recommended

```sh
pinto fit lc data.h5 -c tissue_positions.csv -o out
pinto fit lc data.h5 -c coords.csv -o out --n-communities 25
pinto fit lc data.h5 -o out   # expression-only
```

Without `--batch-files` or `--auto-batch`, each data file is its own batch,
named by the file less its data extension (`sampleA.zarr` and
`sampleA.zarr.zip` are batch `sampleA`), so the names do not depend on the
order the files are given in. Two data files of the same name in one run
are refused. `pinto apply predict` and `pinto apply impute` give a query file the
model's batch of the same name, warning when it is not the model's own
file.

With several batches (data files, or `--batch-files` labels), lc estimates
batch effects δ, as dsvd and cage do. The manifest names `{out}.delta.parquet`,
and `{out}.delta_cells.parquet` with each cell's batch. `--ignore-batch` fits
without δ.

#### Per-cell covariates

Every fit also bins per-cell nuisance programs (cell cycle, mitochondrial
and ribosomal shares, sex, dissociation stress, hypoxia, interferon) as a
second axis of batch, with the same implementation, flags and defaults as
senna and chickpea (legume-genomic-types' `covariate` module). Each chosen
covariate's gene sets are scored per cell, the scores are binned together
(a Gaussian mixture, the number of bins chosen by ICL, at most 10), and a
cell's δ label becomes `batch|cvK`, so δ is estimated per batch and bin.
`--covariate all` (the default) bins the covariates whose genes match and
that show groups of their own, a list (`--covariate mito,cycle`) bins
exactly those, and `none` bins nothing; `--covariate-genes` adds gene sets
of your own. One batch is enough: its cells' bins are δ's levels.

The bins drive δ alone. Sections, the pair table, the viewer and cage's
per-batch training keep the plain batch labels, and each cell of a pair is
divided by its own bin's δ. A fit on feature modules (or on
`--feature-inclusion moran`'s features) scores the covariates on the genes
the modules came from. A fit writes `{out}.covariate_model.json` (what
bins new cells), `{out}.covariates.parquet` (each cell's scores and δ
label) and `{out}.covariate_effect.parquet` (each row's log δ per bin,
centred over the bins: a gene, or a module on a module fit), all recorded in the manifest. `pinto apply
predict` and `impute` bin their query cells by the model's recorded
covariates. Nothing is binned under `--ignore-batch`.

#### The state-aware batch fold

δ is one fold per feature and batch. A donor's effect that differs by cell
state (donor by cell type) does not fit in it, and that part keeps donors
apart in every neighbourhood. So on top of δ every fit estimates a fold per
feature, state and batch (data-beans' state-aware batch fold), and divides by
it in place of δ:

1. The data are read once into pseudobulk sums: the collapse's finest groups,
   one batch each.
2. **Coarsening, bottom up.** A Ward tree over the coarsest groups, on their
   δ-adjusted profiles, is cut where both children span at least half the
   batches (or two donors), each with at least 10 coarsest pseudobulks. The
   nodes stay state-pure and keep pseudobulk sample sizes.
3. **Uncoarsening, top down.** Pseudobulks move between nodes by local swaps
   when a node's fold-corrected profile explains them better, as long as
   every node still spans.
4. **The fold.** Within each node, each pseudobulk is matched to its 10
   nearest pseudobulks in every other batch. Each node's fold is a residual
   over its parent's, shrunk by a pseudo-count of 10.

Two properties to know when reading a fold. There is no caliper: every
pseudobulk is matched, however far its nearest pseudobulks of other batches
are (δ's softmax weights are relative too), so a state found in one donor
only is matched to the nearest of another state and its markers enter that
donor's fold. That is why stage 2 (`apply donor-deviation`) reads pooled raw
counts, not counts divided by the fold. And a node's residual, centred over
its n batches, is n/(n−1) times the log fold on exact data; it is not
rescaled, since the matching and the pseudo-count shrink it (the rescale did
worse on the sims).

Cell pairs, the units of lc, dsvd and cage, get a fold of their own. Each
cell's reads are split once over its within-batch pairs and a self-loop, so
no read counts twice; a pair across batches keeps δ. `--pair-fold-states`
sets the states the pair fold is estimated over:

- `link` (the default): each pair is divided by the fold its two cells
  predict, and the leftover is fitted over the pairs' own states (a tree over
  the pair groups, cut, swapped and matched as above). The pair fold is the
  cells' prediction times the leftover.
- `endpoint`: each pair is placed on the cells' tree by its two cells' nodes,
  and one matched fold is fitted per pair node.

lc divides its edge profiles by the pair fold and its super-cells by the cell
fold; dsvd divides its pair channels by the pair fold; cage divides its
pair weights by the pair fold. Their dictionaries and
`{out}.feature_community.parquet` stay on counts divided by the cell fold,
and the spatial baselines (and their `-pb` forms) divide by the cell fold.
A run falls back to δ alone, with a log line, under `--cnv-clones` or when
the collapse's groups do not cover the cells; it never fails for want of
spanning batches. A fit writes its cell fold beside δ
(`{out}.batch_fold_cells.parquet`, `{out}.batch_fold_cell_nodes.parquet`, and
`{out}.batch_fold_link_states.parquet` under `link`), recorded in its manifest.
`pinto apply predict` of a cage run keeps the fit's node for a cell the fit saw
under the same name (several files name cells `barcode@section`, as the fit
did; one file names them by barcode alone) and places each other query cell of a batch the model knows on the node whose
composition explains it best (its counts summed with its up to 4 nearest
spatial neighbours in the same batch); that node's fold divides the counts its
feature-community profiles are summarised from, while its encoder, trained on
δ-divided rows, still reads δ. `pinto apply impute` divides the run's own
reference cells by the fold of the node the fit left each in. A batch new to
the model, a cell with no reads, and a run that saved no fold keep δ. lc and
dsvd keep δ in predict's held-out scoring and in impute for now.

lc's fine Gibbs and greedy steps group the edges by connected component and
split a component of at least 512 edges into near-equal blocks of at least
256 edges, at most `--max-threads` blocks a component; the coarse cascade
levels before them sweep their edges in one sequence. Each block is swept in
order with its own random stream; the blocks, split or whole components
alike, run in parallel against one snapshot of the others and see their moves
only at the end of a sweep. The block layout and the Gibbs draws depend on
`--seed`, the data and `--max-threads`, which the manifest records
(`max_threads`), not on the machine: the same `--seed` and `--max-threads`
give the same lc draws on any machine, whatever threads run them.

`--max-threads N` (default 16), on every command that runs a fit, a
simulation or a comparison, is the most worker threads a run uses: rayon's own count (`RAYON_NUM_THREADS` when set, else the core
count), at most N. By default pinto takes at most 16 worker threads, so on a
machine with more than 16 cores a default run leaves the other cores free.
Raise `--max-threads` to use more cores, including for lc's fine Gibbs, which
then splits a large component into up to that many blocks.
`RAYON_NUM_THREADS` can lower the threads below `--max-threads` without
changing lc's draws; it cannot raise them above it. The commands that
`pinto run`, `pinto view` and `pinto mcp` start take their own
`--max-threads` unless the job gives one.

`--atomic-outputs` (off by default) makes a run's outputs complete or absent.
The run writes them in a hidden folder beside their final place,
`.{name}.partial-{pid}-{random}`, and renames them into place only when it
succeeds. The files that mark a run complete come last: the manifest
`{out}.pinto.json`, srt-simulate's `manifest.json` and a single lra-simulate scenario's `{out}.lra-simulate.json`. An earlier
run's are taken away before the first output moves and the new ones put there
after the last, so a manifest on disk means the run completed.

Every command takes the flag. These stage their outputs: the fits (lc,
delta-svd, propensity, cage, cage-cell, predict, impute and the spatial
baselines, spatialde2, stagate, spatialpca, mefisto and their `-pb` forms),
lra, lra-simulate, srt-simulate, srt-sim-baseline, compare, and
srt-sim-score and srt-sim-pairs when given an `--out`. The rest have nothing
to stage: `pinto view` writes the stills it draws (`--png`, `--pdf`) in place,
as without the flag, and `pinto run`, `pinto mcp`, attach, sessions, kill and
rename write no outputs of their own.

A run that fails or panics removes the hidden folder, with any folder it had
to make above it, and leaves nothing under the final names; one that is killed
leaves the hidden folder behind. Should the final move itself fail part way,
the folder is kept with the outputs not yet moved, the markers and stores the
move had taken aside are put back (a file already renamed over is not), and
the error names the folder. The paths a run records (the
manifest's outputs among them) and the paths its messages name are the final
ones, and what it prints on stdout at its end comes once the outputs are in
place. An earlier run's file that this run does not write is left as it was.

Some places take no rename, and a run that would write there is refused. An
earlier manifest that could only be written in place (a link, read-only,
another user's or hard-linked) cannot be taken away and put back whole: a fit
is refused at its start, before it does any work, and any run before its
first output moves; move the manifest away, or run without the flag. So is an
output whose final name is taken by a link, by a folder where a file would
land or by a file where a folder would. Two runs with the flag must not write
the same `--out` at the same time: each one's outputs are whole, but nothing
keeps one run's manifest from landing beside the other's files.

lra changes the manifest it records into (its `--from` run's, or the one at
its `--out`) only once its own outputs are in place, on the manifest as it is
then, so what other runs recorded meanwhile is kept; as without the flag, a
manifest already there that cannot be changed costs a warning, and one that
has to be made and cannot be is an error. srt-simulate stages
its folder, moved there whole when it is missing or empty, else file by file
into it. A link to a folder, and an `--out` of `.` or `..`, are staged beside
the folder they lead to (the folder a run stands in is filled, never
replaced); the root, and a folder on another file system than the one it is
in, are refused before the run starts. A job of a `pinto run` session takes
the flag from the session, which has no row for it in a method's form. The
`pinto mcp` tools that start a fit, a prediction, a simulation, a baseline,
an lra or a comparison take `atomic_outputs`, true or false; left
out, it is as the server was started.

Feature modules: `--feature-network pairs.tsv` takes a feature-feature network
you supply, a two-column file of feature pairs named as the data's features
(tab-separated, or comma-separated for `.csv`; lines naming features the data
lacks are skipped). pinto ships no network of its own. lc clusters the network
into feature modules (Leiden; Traag, Waltman and van Eck 2019) and profiles
each cell pair by how far its two cells co-express pairs of modules, in place
of the random projection of all features. It writes
`{out}.feature_graph.parquet`, the pairs it kept.

```sh
pinto fit lc data.h5 -c coords.csv -o out --feature-network pairs.tsv
```

### `dsvd` (delta-svd), recommended

```sh
pinto fit dsvd data.h5 -c coords.csv -o out
```

dsvd scales each cell's counts to a total of 1e4 and takes their log, so
cells are compared at one sequencing depth. With batches, each pair's counts
are instead divided by its pair fold, scaled to match (see the state-aware
batch fold above), and taken log1p without the 1e4 rescale. For each spatial cell pair and feature it then takes a shared
channel (the two cells' values summed) and a difference channel (their
absolute difference), pools them over graph-coarsened samples of pairs, and factors the
pooled Poisson-Gamma means by a randomized SVD; each pair's latent code is cut
into link communities. It stands beside lc as a first fit: it writes the same
propensity, link-community and feature-community tables, so `pinto view`,
`lra` and `prop` read a dsvd run as they read an lc run.

### `prop` (propensity)

```sh
pinto apply propensity -z out.latent.parquet -e out.coord_pairs.parquet -o prop
```

### `cage`, `cage-cell` / `predict` / `impute`

```sh
pinto fit cage data.h5 -c coords.csv -o out
pinto fit cage data.h5 -c coords.csv -o out --feature-inclusion moran
pinto fit cage data.h5 -c coords.csv -o out --feature-modules 20
pinto fit cage data.h5 -c coords.csv -o out --feature-modules 0
pinto fit cage-cell data.h5 -c coords.csv -o out
pinto fit cage-cell data.h5 -c coords.csv -o out --feature-modules 20
```

cage learns an embedding of super-cells (pseudobulks of neighbouring cells) on
the coarsened spatial graph, one feature at a time, and places every cell and
cell pair on it with a small encoder. The encoder trains on the super-cells'
pairs, each thinned at random to a cell pair's depth, and then only encodes
the cell pairs. Where most features are noise, a run takes one of two
remedies, never both. By default the features are embedded through M learned
modules (sparsemax membership, Martins and Astudillo 2016), writing the module
tables. `--feature-modules auto`, the default, takes M from the data: features
with no grouping evidence share one background module, and the rest are the
communities Leiden (Traag, Waltman and van Eck 2019) finds in the
nearest-neighbour graph of their profiles over the finest pseudobulks; the
resolved M is logged, and a run that finds fewer than two modules trains
without them. `--feature-modules 20` fixes M, and `--feature-modules 0` turns
the modules off. `--feature-inclusion moran` instead trains each feature with
its probability of spatial signal (a jackknifed Moran's I, Moran 1950, through
the two-group local fdr of Efron et al. 2001), writing
`{out}.feature_inclusion.parquet`; given alone it turns the default modules
off, and given beside an explicit `--feature-modules` it is refused.
`cage-cell` is cage trained on cell pairs, for comparison with cell-level
methods: every within-batch cell pair has an embedding row of its own (the
latent), scored against other pairs of its batch, and a cell's embedding is
the mean of its pairs' rows; no encoder is fitted. It trains until each pair's
row has been updated `--pair-updates` times on average (default 200; the step
count is that times the pair count over the pairs a step touches, logged), with
`--epochs` (default 1000 here) a cap, a learning rate of 0.02 (cage's 0.005),
and an epoch drawing about four positives per pair. It estimates and removes
batch effects as cage does (`--ignore-batch` runs it without), and takes either
remedy as cage does: its modules start from pseudobulks built for that alone,
and training pools the sparse counts of the cells of the pairs each step draws.
`pinto apply predict` applies a cage run to new data (a cage-cell model is refused
for now); see each command's `--help`.
A query batch the model trained on (the same `--batch-files` label, or a
data file of the same name as one of the model's) is divided by the model's
own batch effects; only a new batch is estimated on the query. `pinto apply impute` divides the
reference cells of a cage run by the run's batch effects before pooling
them, and an lc or dsvd run's too when its manifest marks the profiles
batch-adjusted (every run with batch effects); an older model's raw-count
profiles meet raw counts. A cage run's reference cells are divided by its saved
fold (see above); an lc or dsvd run's by δ.

### `lra`: ligand-receptor analysis

`pinto lra` asks, per ligand-receptor pair, whether cells touching
ligand-carrying neighbours change their response program compared with
similar cells that do not. It reads any prior run's manifest (lc, cage,
dsvd, ...) or data files with coordinates:

```sh
pinto lra --from out/run1.pinto.json          # writes out/run1.lra.parquet
pinto lra data.zarr --coord cells.csv -o out/lra
pinto lra --from out/run1.pinto.json --lr-pairs my_pairs.tsv
pinto lra --from out/run1.pinto.json --only L1,L2:R1_R2
pinto lra                                      # at a terminal: the screens below
```

With nothing to read, at a terminal, `pinto lra` opens `pinto run`'s
screens for the analysis instead: a file browser picks the fitted run
(its `.pinto.json`; `f` picks another), `lra` is queued and `lra simulate`
(its power check) can be, each with its flags on the Parameters screen
(`--shard`, which splits a run for a cluster, is left out), ctrl+r shows
the commands and runs them, writing beside the run, and `v` opens the run
in `pinto view` with its pairs listed (as `I` does there). It is a session
as `pinto run` is (ctrl+] detaches it).

Pairs and response programs come from a reference (LIANA+ consensus
pairs; receptor -> signalling -> TF -> target programs from OmniPath and
CollecTRI), downloaded once into a cache. `--lr-pairs` and `--targets` add
to it. A complex is named by its subunits joined with `_` (`R1_R2`);
every subunit must be in the data, and the complex counts as its scarcest
subunit, for ligands and receptors alike. In a `--targets` GMT file a set
name with `_` keys a ligand or receptor the pair list uses whole
(`R1_R2`), otherwise a `ligand_receptor` pair, split at the `_`
that names a listed pair (else the first). `PINTO_REFERENCE_DIR=<dir>`
moves the cache, `PINTO_OFFLINE=1` never downloads,
`PINTO_REFERENCE_REFRESH=1` rebuilds it. The analysis's fixed settings are
recorded in the manifest under `outputs.lra.settings`.
With `--from`, cell types of the run's newest lupin round, when it has
one, adjust the estimate as confounders (the receiver's own type and the
share of each type among its neighbours) and strata and add one row per
receiver cell type (`type:<name>`); without a round there are none.
`unassigned`, a cell without a label, is a level of the adjustment but no
type: it gets no row and no stratum, its cells counted in the pooled,
section and region rows. The
labels come from expression-derived clusters: the receiver identity
projection leaves the ligand, receptor and target genes out, but the
clustering behind the labels may have used them. `--cell-types` (a `cell`,
`cell_type` table) stands in for the round.

`--region` (a `cell`, `region` table, such as a fit's donor-only communities)
adds an indicator per region within each section to the adjustment, which the
smooth fields cannot give at a sharp edge, and a row per region
(`region:<name>`, co-expression's lfdr fitted within the region). Every section and region
row also carries `effect_dr_vs_rest` (with `_se`, `_df`, `_p`): its effect minus
that on every other receiver, from the same fit, the test that an effect is
the region's or the donor's own. Every line's estimators carry their
delete-one-tile jackknife SE over the tiles of its sections (no full refit:
the propensity's and the outcome model's coefficients moved by each tile's
influence; NaN where deleting a tile leaves an estimate undefined, as
`warnings` says), and `jackknife_ratio` is `effect_dr_se` over its SE before
the jackknife. On a region row `effect_dr` and its two contrasts keep their
clustered SE where it is larger, never narrowed; `--region-jackknife refit`
also refits the nuisance models per tile of the region's sections and widens
by that, conservatively.
No jackknife removes confounding finer than the smooth fields follow: a hidden
spatial field at that scale that drives both a ligand and its response
inside a region biases the region's row, as it biases the pooled row, so a
region row carries the same limit as every other. The smooth fields are a
random Fourier basis per section, 64 frequencies per scale (8 and 32
contact lengths) split among the sections with at least 16 each (so the
block widens by 16 columns per section and scale past four sections): its
resolution falls with a section's area over the scale squared and with the
number of sections, so a confounder varying over a few times 8 contact
lengths in a large section is only partly absorbed. `pinto lra simulate`
with `--set confounder=bumps` and `confound_scale` near the scales measures
how much (`confounder=fourier` shares the adjustment's basis and reads
optimistic).

`--only` estimates a few pairs instead of all of them: comma-separated
`LIGAND:RECEPTOR` entries (a complex joins its subunits with `_`,
`L2:R1_R2`) or bare ligands for all of their pairs, matched on
genes (case and subunit order aside) among the reference pairs and
`--lr-pairs`; an entry no pair answers is an error that names the nearest
pairs. The receivers and each pair's estimate are those of the full run
(the receiver identity still leaves out every pair's genes), so a subset
takes seconds. A subset never writes over the full table: it goes to
`{out}.lra.only-<tag>.parquet` (and `.thresholds.parquet`), `<tag>` the list
itself when short (`l1+l2`) or a short hash of it, with or without
`-o`, and the manifest records it apart, under `outputs.lra.subsets`, the
full table staying `outputs.lra.table`. Co-expression's local fdr is fitted
within the subset only (a short list has none): the `q_scope` column (`all
pairs` in a full table) says so.

On a run with link communities or named cell types, `pinto lra` also
estimates within each stratum, each fitted on its own (`--marginal-only`
estimates the whole tissue alone): every link community, as
`--link-community K` does, into `{out}.lra.by-link-community.parquet` (a
`link_community` column, `all` for the whole tissue), and every receiving
cell type and sending -> receiving type pair into
`{out}.lra.by-cell-type.parquet` (`sender_type`, `receiver_type`, `*` for
any). A link community's receivers and links are selected by a membership
stage 1 clusters from the expression at both ends of each link, which can
include the pair's own genes: its rows are the contact effect among those
links, not an unconfounded effect on the tissue's receivers, and a pair
whose genes helped define the community can show one there under the null.
A cell-type stratum has no `type:` rows; the whole tissue's `type:B` row
(the shared fit, with per-type effect modifiers) and the `* -> B` stratum's
`all` row (B's own fit) hold the same receivers but are different fits. A
stratum's exposure carries its own contact count only where its links drop
some of a receiver's contacts (a link community, a sending -> receiving
pair). A stratum keeps the tissue's confounder columns (about 160 at the
defaults), its absolute ridge penalty and its tiles, so one of a few hundred
receivers is fitted with little shrinkage and can rest on fewer tiles per
fold than the tissue (the log says so; its `_df` follows them). A full run
first removes an earlier run's collected tables, and one whose
link-community table cannot be read estimates the whole tissue alone.

Every line of every lra table (each run's and each stratum's, the
collected and merged tables, the null draws and `lra simulate`'s
by-stratum table) carries `stratum_kind`, right after `section`: what its
stratum is, outer level first, comma separated. On the whole tissue,
`whole` (the pooled line), `section`, `region` and `receiver_type` (a
`type:<name>` line); within a link community, `link_community`,
`link_community,section`, `link_community,region` and
`link_community,receiver_type`; within a receiving cell type over any
sender, `receiver_type`, `receiver_type,section` and
`receiver_type,region`; within a sending -> receiving type pair,
`type_pair`, `type_pair,section` and `type_pair,region`. The whole
tissue's `type:B` line and the `* -> B` stratum's `all` line are both
`receiver_type`, the same receivers in two fits; `sender_type` and
`receiver_type` (`*`, `*` for the whole tissue) tell them apart.

Every table line also carries the accepted field methods, each its
published tool's algorithm at the tool's defaults, checked against the tool
itself (scores equal to floating point, permutation p within its noise).
Each reads the line's stratum's cells (its receivers and the senders in
contact with them; every cell for the whole tissue) as its whole input,
from the ligand and receptor counts (a complex its subunits) as
`log1p(x / sf)`, `sf` a cell's depth over the median depth (scanpy's
`normalize_total` then `log1p`). None adjusts for a confounder. As
published, none reads the response: they score whether ligand and receptor
are expressed together, which a ligand made by one cell type and a
receptor carried by another satisfies whatever the receivers do. Each p is
one-sided (more than chance). The columns below are this published form
(`--field-methods-read receptor`); by default each method reads the
receivers' response instead, an adapted method in columns of its own
(below the list).

- `cellphonedb_score`, `cellphonedb_p`, `cellphonedb_type_pairs_tested`:
  CellPhoneDB's statistical analysis (Efremova 2020; version 5). For each
  ordered sender cluster A → receiver cluster B, the mean
  `(m_L(A) + m_R(B)) / 2` (a complex its least subunit), tested where each
  gene is detected in more than 10% of its cluster; p is the share of 1000
  shuffles of the cell-type labels whose mean exceeds the real one (no +1,
  so it can be 0, in steps of 0.001), and 1 where untested. Clusters are
  the run's cell types (`--cell-types` or the lupin round), `unassigned`
  among them as CellPhoneDB treats any label; without cell types these
  columns are NaN. On a sender type → receiver type line the result is
  CellPhoneDB's own for that pair. Any other line (the whole tissue, a
  section, a region, a link community, a receiver type) reads every cluster
  pair it holds and reports the one of smallest p (the larger mean among
  equal p), uncorrected: pinto's reduction to one number per line, how
  CellPhoneDB's output is commonly read, but not a calibrated p for the
  line. `cellphonedb_type_pairs_tested` counts the pairs that passed the
  detection rule.
- `spatialdm_moran_i`, `spatialdm_p`: SpatialDM's global test (Li 2023;
  version 0.3.1, `method='z-score'`): the global bivariate Moran's I of
  ligand and receptor over a radial basis kernel `exp(-d²/2l²)`, its p the
  normal tail of `I / σ`. A secreted pair reads each cell's 186 nearest
  cells, weights under 0.1 cut; a pair of any other CellChatDB category
  (cell-cell contact, ECM-receptor, ...) its 6 nearest, as in SpatialDM
  (`--spatialdm-categories`, the category per pair; a pair not listed is
  secreted). `l` is the median contact length unless
  `--spatialdm-l` sets it. The weights' diagonal is 0 (SpatialDM's
  `single_cell=True`, for cells); `--spatialdm-spots` sets SpatialDM's
  own default, 1. Each section is its own block.
- `niches_contact_score` (`niches_p` NaN): NICHES's neighbourhood-to-cell
  value (Raredon 2022; version 1.2 at its defaults): a receiver's receptor
  times the mean ligand over its 4 mutual nearest neighbours and itself (a
  complex the product of its subunits). NICHES gives a value per cell and
  no test; the line's value is their mean over its receivers, pinto's
  summary.
- `coexpression_log_odds`, `coexpression_se`, `coexpression_df`,
  `coexpression_p`: pinto's own, the Jeffreys log odds of ligand detected
  in the sender and receptor detected in the receiver over the stratum's
  contacts, its SE clustered by tile as every lra SE is, its p on t.

By default (`--field-methods-read response`) each method reads the
receivers' response program in the receptor's place: the published
statistic on lra's response, an adapted method rather than the published
one, labelled so wherever it is shown ("CellPhoneDB-style score on the
target program", ...). Its columns are the published form's with `_resp`
after the method's name: `cellphonedb_resp_score`, `cellphonedb_resp_p`,
`cellphonedb_resp_type_pairs_tested`, `spatialdm_resp_moran_i`,
`niches_resp_contact_score`, `coexpression_resp_log_odds`, and so on, with
`coexpression_resp_lfdr`. The response form reads the receivers lra's
estimators read: those of the stratum that can respond, the cells of
identity bins where the receptor is detected often enough (lra's
competence), and the cells in contact with them as senders. Receivers that
cannot respond would only dilute the response, and the receptor form's
detection rule, which the response takes the place of, would have kept
them out. Each method runs as published on those cells, as on any subset
of a tissue. A cell that cannot respond but touches one that can stays as
its sender, its ligand part of the exposure; NICHES and co-expression
read the response at the receivers alone, while CellPhoneDB (by cluster)
and SpatialDM (symmetric) read it at every cell they are given, as they
read a sender's receptor in the published form. The response is the program's own weighting as
lra reads it, the signed weighted mean of its genes' `log1p(x / sf)`. It
can be negative and is never undetected, so CellPhoneDB, SpatialDM and
co-expression read it shifted by its least value on those cells
(SpatialDM's I and CellPhoneDB's p are unchanged by the shift), NICHES
reads it as it is, and a receiver's shifted response counts as detected
(CellPhoneDB's 10% rule, co-expression's table) above its median over the
receivers read. About
half the receivers are so detected by construction: on a stratum of one
receiver type CellPhoneDB's 10% rule always passes the receiving side, and
`cellphonedb_resp_type_pairs_tested` tells little there. The response form
tests whether ligand in contact goes with the receivers'
program, which a confounder such as cell-type composition produces as
well: lra's estimators adjust for it, these do not.

Their p values test their own nulls, not "no contact effect". On a
simulated tissue with nothing confounding (`composition=off`, no hidden
field) and no effect, co-expression's p is uniform, but SpatialDM's and
CellPhoneDB's are not, as their published tests define them. SpatialDM's
z-test takes `σ` from the weights alone, which holds when neither
variable is spatially structured; a ligand made in patches varies more
once smoothed, so its null z spreads wider than the normal and the test
rejects more often than its level. CellPhoneDB's p asks whether the
pair's expression is specific to the cell types; a ligand made by one
type is, so its p is 0 with no contact effect at all. Their statistics
still rank: each method's AUPRC rises with the planted effect.
`--field-methods-read receptor` writes the published methods alone,
`response,receptor` both; the manifest records which
(`options.field_methods.read`). A table made before the response form
holds the published form alone.

Each method has three columns beside its statistic, named by the method:
`cellphonedb_se`, `cellphonedb_df`, `cellphonedb_p` (likewise `spatialdm_`,
`niches_` and `coexpression_`), the same four for every method so one
long-form melt reads them all. Only the co-expression log odds has a
sampling SE: the other methods' `_se` and `_df` are NaN on every line by
definition, not a failure to compute them. The manifest records what the
field methods used (`options.field_methods` of the table: its version,
SpatialDM's `l`, `single_cell` and kernels, and how many pairs
`--spatialdm-categories` left unlisted). A table without that record was
made before these methods (pinto 0.17.52 or earlier): its `cellphonedb_*`,
`spatialdm_*` and `niches_*` columns are pinto's earlier approximations,
not the published methods, and should be remade before they are compared.

To run CellPhoneDB, SpatialDM and NICHES themselves on what pinto read,
`pinto lra simulate --export DIR` (a small scenario: every run writes its
expression over every cell) writes `cells.tsv` (each cell's section,
coordinates, cell type and size factor), `settings.json` (the call's run
key and the field methods' settings), and per run
`run-<seed>/` with `run.json` (the pair, scenario, CellPhoneDB's shuffle
seed and SpatialDM's kernel), `expression.tsv` (each ligand and receptor
subunit as `log1p(x / sf)`, and the receivers' response the response form
reads, `response`), `members.tsv` (per stratum and form, the cells its
methods read, receivers and senders: the response form's receivers are
those that can respond)
and `strata.tsv` (pinto's result of each method per stratum in each form
the run reads, under the table's column names, with the response form's
`response_floor` and `response_detected_above` on its cells), then, once
every run is in (for a sharded call, by `pinto lra merge`), `export.json`
naming the call. DIR must be empty or hold an export of the same tissue,
options, scenarios and pairs: a call's shards write into one folder, and a
call cut off before its `export.json` is run again into the folder it left. Each tool is then run
on a stratum's cells, its sections laid far apart in one frame.

These field methods, the co-expression log odds and its local fdr
(`coexpression_lfdr`) among them, need no lc run. Two other methods, run
instead of the contact effect, test co-expression within link communities
and do need an lc run and `--lr-pairs`: `--method coexpression-test`
(permutation test, `{out}.lr_activity.parquet`) and `--method
coexpression-scores` (descriptive log odds per batch,
`{out}.lr_scores.parquet`).

Reading `{out}.lra.parquet`: one row per pair and section (`all` is the
pooled row). The competent effect, a log-rate change of the response
program (`exp(x) - 1` is the percent change), is estimated three ways,
side by side, none above another: `effect_dr`, doubly robust
(augmented overlap weighting), consistent if either the outcome model or
the propensity is right, with `_se`, `_df`, `_p`, `_lo` and `_hi`, the
negative controls and contrasts below being its; `effect_outcome`, the outcome regression alone, consistent if
the outcome model is right, with `_se`, `_df`, `_p`, `_lo` and `_hi`; and
`effect_ipw`, overlap weights alone with no outcome model, consistent if
the propensity is right, with the same columns. Despite its name
`effect_ipw` is not inverse-probability weighting (`1/e`, `1/(1 - e)`,
the whole population's effect): it is the Hájek overlap-weighted contrast
(the exposed weighted `1 - e`, the unexposed `e`, normalized within each
arm; Li, Morgan & Zaslavsky 2018), the overlap population's effect, as
`effect_dr`'s is, so it differs from a standard IPW estimate when the
effect varies with the propensity. Where one estimate has to come first,
the run summary, `run_lra` and the viewer read `effect_outcome` unless the
reader chooses another (`pinto view --lra-estimate`, the viewer's `d`,
`view_lra estimate`), and each says which it reads. lra judges nothing:
every statistic is reported, and the reader decides; `warnings` names each
estimator without an estimate (by its column) and why, and each estimator
the tile jackknife left without an SE; a low-overlap refusal gives the
refused fits' mean overlap weight `e(1 - e)` (0.25 perfect balance) and
the Kish effective sample size of those weights. A reader shows each
estimate as a percent change, `exp(x) - 1`, its interval mapped from `_lo`
and `_hi`. Beside them: `marginal_cor` (the correlation of
response and contact ligand) and `effect_unadj` (the mean response of
exposed competent receivers minus that of unexposed ones, every receiver
weighted 1 and nothing adjusted for), each with `_se`. No control guards
`effect_ipw`'s or `effect_outcome`'s interval, and the outcome regression
can target a different contrast when exposure is misclassified. `effect_unadj`, `effect_ipw` and `effect_outcome`
also carry `_df` and `_p` (two-sided, t reference), and are each averaged
over the exposure thresholds by its own evidence, as `effect_dr` is. That
average leans each to its own largest z, so its p is not the t reference's;
the negative controls, averaged the same way, guard `effect_dr` alone. Each of the
four estimators (`effect_dr`, `effect_ipw`, `effect_outcome`,
`effect_unadj`) has its SE from a delete-one-tile jackknife, on every row
(pooled, section, region, cell type; on a region row `effect_dr` and its
two contrasts keep their clustered SE where it is larger, see `--region`
above): the nuisance fits are kept and each tile holding rows of the
row is left out of the averages in turn (no refit), and each replicate is the
whole estimate as reported, every exposure threshold's estimate and the
threshold average with its weights recomputed, so the SE is that of the
averaged estimate itself; its df is the tiles the variance rests on less one.
The tiles are squares `--tile-width` contact lengths on a side (default 25,
at least 3, narrowed on the whole tissue until each of the 5 cross-fitting
folds holds 8; a link community or cell-type stratum keeps them and can hold
fewer in a fold): the
folds deal out whole tiles, the SEs cluster by them, and the null draws
shuffle within them. Narrower tiles give more clusters and tighter SEs, but
tiles narrower than the residuals' spatial correlation leave SEs too small;
check a width with `pinto lra simulate --tile-width` (it does not read the
run's) before using it. Since 0.17.5 this jackknife SE is all of it: the
between-choice term of Rubin's rules and the spread between thresholds that
0.17.4 added are not, since every replicate recomputes every choice and
threshold. `effect_dr`'s
contrasts (`effect_dr_contrast`, `effect_dr_vs_rest`) take the same
jackknife, so they compare like with like.
`effect_outcome`'s replicates also re-solve its outcome model without the
tile (the ridge on its fold's Gram less the tile's, no refit), where its
sampling error lives, and that leave-out also gives it its SE at each
threshold, which weighs its thresholds in the average. The thresholds are weighed by
approximate Bayes factors whose prior SD is `--abf-prior-scale` (default 10)
times the upper-median SE over the thresholds: smaller = smoother weights
across thresholds. `pinto view` shows the pairs and draws
each on the tissue (see `view`, `I`).

A pair has an estimate only if its
receptor-competent receivers fill both arms at the middle competence threshold.
The threshold on neighbouring ligand is not chosen: each pair is estimated at
any detected ligand and at the quartiles of its positive doses (other
quantiles with `--curve-quantiles`, e.g. `0.1,0.25,0.5,0.75,0.9`; the
default writes the tables it always wrote; both read on
the receptor-competent receivers the arms count; when any detected ligand
leaves an arm thin, the pair's own threshold, `exposure_threshold`, is
their median dose), and those
estimates are averaged by their approximate Bayes factors, so doses that fit the
response better count for more and disagreement between them widens the
interval. The control is averaged by its own evidence. The prior on an effect
is set from the pair's own standard errors (ten times their median over the
thresholds), so the weights do not depend on the response's units.
`tau_top` and `tau_top_weight` say which threshold the average leans on
most.

Every test reads its t reference on the effective number of variance tiles,
`3 (Σ s²)² / Σ s⁴` over the tiles' sums, between 2 and the tiles that carry the
row (`effect_dr_df` is that count less one). A row whose signal sits in
a few of many tiles, as a region of one donor does, is tested on those few.

The negative control is the effect in receptor-negative receivers
(`effect_dr_incompetent`, with `_se`, `_df` and `_p`; its SE is the
clustered one, which no jackknife widens) and the contrast between the two
(`effect_dr_contrast`, likewise, its SE from the jackknife): an effect that does not
exceed the control is not specific to the receptor. A hidden field can move
the control too, so a control that is itself significant does not rule out
a larger effect.

Co-expression, a baseline, also gets Efron's local false discovery rate
within its section: the probability that a pair there is not co-expressed
beyond the rest, from a two-group model of the section's scores.
`coexpression_lfdr` is under the null fitted to the bulk of the section (the
empirical null, which absorbs the spatial autocorrelation that moves every
pair alike). A section of
fewer than 100 pairs (a short `--only` list, a small link community) has no
local fdr. Nothing is corrected by Benjamini–Hochberg, whose theoretical
null and dependence condition these tables do not meet.

`--null-permutations K` estimates every pair again under `K` draws of its
ligand shuffled within each identity bin × spatial tile: the ligand keeps
its cell-type make-up and coarse spatial pattern, and only the fine alignment
of contacts with responders breaks. Each draw's estimates go to
`{table}.null.parquet` beside the table (`outputs.lra.null` in the manifest),
one row per pair, section, draw and estimator: `estimator` is `dr` (the
doubly robust effect, the table's `effect_dr`) or `outcome` (the outcome
regression, its `effect_outcome`), each with `estimate`, `se`, `df` and `p`
as the table has them (the same delete-one-tile jackknife).
It is a comparison for the reader, not a verdict: lra reads nothing from it,
and cells are not exchangeable across contacts, so this null is not the
truth's either; how far it strays from N(0, 1), either way, is the tissue's
own. A draw is seeded by the run's seed, the ligand and its index, so the
pairs of one ligand share it, and a shard draws it as the whole run does.
A draw on which a pair cannot be estimated leaves its rows with no
estimate, as the table does. Each draw costs about one more run's fits:
what the null table does not hold (the field methods, `marginal_cor`, the
sensitivity fits and the threshold–response curve) is not read on a draw.

`--propensity-coefficients` writes what each ligand's propensity of
exposure is fitted on to `{table}.propensity.parquet` beside the table (for
a link community, `{out}.lra.link-community-K.propensity.parquet`): one row
per ligand, exposure threshold `tau`, fold and column of the full design's
fit (the adjustment steps' fits are not written). `own_threshold` is 1 where
a pair of the ligand reads its effect at `tau`, 0 for a point of the
threshold–response curve alone. `group` names the column's confounder group
(`intercept`, `section`, `smooth@<scale>`, `identity`, `neighbour identity`,
`cell type`, `neighbour cell type`, `region`, `depth`, `contact count`) or
the ligand's own columns (`own ligand`, `ligand niche`, and where a link
community's exposure contacts differ from the tissue's, `stratum contact
count`), and `index` the column within it. `coefficient` is the fold's
logistic ridge coefficient on the standardized scale (each column centred
and scaled over the tissue's receivers, the intercept as is): the change in
log-odds of exposure per standard deviation of the column, the others held,
shrunk by the ridge. The fit stops at a propensity's tolerance, so a
coefficient moves by up to a few thousandths between fits that agree on
every propensity. Pairs whose ligands name one gene otherwise share its
fits, written under each name. A sharded run's shards each keep their
ligands' fits and
`pinto lra merge` writes the table, a fit two shards both made once; a
merge refuses shards of which only some were run with the flag (the flag
is part of the run's recorded options).

### `lra-simulate`: power and calibration check

Can this tissue detect ligand effects of a given size, and does the
analysis stay honest under confounding? `pinto lra simulate` keeps the real
tissue, plants effects of known size with and without hidden spatial
confounders, and writes each run's estimate, SE, df and p by every method
beside the planted truth to `{out}.lra-simulate.parquet` (numbers only: the
reader judges calibration and power from them); `pinto lra` on the same run
then points to it.

The receptor stays the real one: the hidden field never touches it, so the
receivers analyzed are a fixed set of cell types. Every run's lines also
carry the field methods, which do not adjust for confounders, each with its
statistic and p as `pinto lra` writes them: CellPhoneDB's mean and
permutation p (Efremova 2020; over the run's cell types), SpatialDM's
global bivariate Moran's I and z-score p (Li 2023), NICHES's
neighbourhood-to-cell value averaged over the receivers (Raredon 2022; no
p), and lra's own
co-expression log odds. The summary gives, per scenario, the share of runs
with an estimate and each view's mean estimate, truth, bias, SE and spread;
every run's p values are in the tables.

```sh
pinto lra simulate --from out/run1.pinto.json
pinto lra simulate --from out/run1.pinto.json --region region.tsv --plant-region D3_specific_domain_1
```

`--lr-pairs` and `--targets` add pairs and programs as for `pinto lra` (for
gene names no reference knows, such as a simulation's). `--plant-region`
plants every effect in one `--region` label only, and reads each run on that
region's row beside the pooled one: its line of
`{out}.lra-simulate.by-stratum.parquet` (`section` `region:<name>`,
`stratum_kind` `region`) holds
every method `lra --region` reports on a region's row, with the region's
truths, and the `region_*` columns of `{out}.lra-simulate.parquet` repeat
lra's effect on it (`region_estimate`, `region_se`, `region_df`,
`region_p`) and its contrast with the rest (`region_vs_rest`); the summary
and the table (`planted_region`) name the region.

**One scenario per call.** A sweep over scenarios runs one call per point
and seed, many at once, and scores each call by AUROC and AUPRC. `--set
KEY=VALUE` (repeatable), `--pairs N`, `--null-pairs N` or `--one` selects
this mode in place of the built-in grid:

```sh
pinto lra simulate --from out/run1.pinto.json -o sweep/p07-s3 --seed 3 \
  --set effect_pve=0.02 --set ligand_field_pve=0.25 --set response_field_pve=-0.25 \
  --set confounder=bumps --set confound_scale=32 --pairs 10 --null-pairs 10
```

The keys are the table's own column names, so a sweep axis is a column:
`effect_pve` (the planted effect's share of the program genes' log-rate
variance), `ligand_field_pve` and `response_field_pve` (the hidden field's
share of the producer log odds and, signed, of the response),
`confound_scale` (the field's length scale, in contact lengths),
`confounder` (`fourier`, `bumps` or `realgene`), `confound_shape`
(`linear` or `quadratic`), `composition` (`keep` or `off`),
`receptor_effect_pve` (the receptor's lift, below), `competence` (`pre`
or `reread`), `heterogeneous`, `marker` and `dose_response` (`true`/`false`
or `1`/`0`), `dose_midpoint` and `dose_order` (the dose response's
half-way quantile and Hill order) and `rep`. Unset keys are no effect and no hidden field,
composition kept; a point out of range is refused before any data is read,
and the mode needs `-o`.

No hidden field is not no confounding. Each program gene's baseline is the
real gene's mean in the receiver's identity bin, and the ligand is
calibrated per bin too, so cell type sets both who makes the ligand and the
receivers' response, and neighbours' identities are correlated: with no
effect and no field, the seen exposure and the baseline response still
share the bin (composition confounding), which lra adjusts for and the
unadjusted difference, `marginal_cor` and the field methods do not.
`composition=off` removes that path: every cell's program is drawn from one
baseline per gene, the bins' means at their shares of the competent
receivers, and under `--reference-data` each receiver's counts take their
shape from a cell group drawn at those shares rather than its own. The
ligand stays calibrated per bin. The table's `composition` column records
it (a table without the column was made before the key, `keep`).

The field methods read the receptor, which the planted effect leaves
alone, so on their own null they have nothing to find. `receptor_effect_pve`
gives them something, read by their receptor form (`--field-methods-read
receptor`, which the key needs): in every exposed receiver the effect is
planted in, competent or not, the receptor's log rate rises with the same
exposure terms the program's does, calibrated within identity bins to a
variance of `receptor_effect_pve` times the `V` the program's effect and
noise share (on the program's scale, not a share of the receptor's own
variance). A rise adds a Poisson count at the bin's receptor rate,
floored so a type that never detects the receptor can gain it; a fall
under `--effect-sign-mix` thins the counts; a complex's subunits are each
lifted, its count the scarcest. 0 leaves the real receptor bit for bit,
and a null pair withholds it with its effect. Who responds is the
competence before the lift. lra reads it from the receptor before the lift
too (`competence=pre`, the default), so its columns are those of the run
without the lift, bit for bit; `competence=reread` has it read competence
from the lifted receptor, as on real data where the ligand induces its
receptor, which makes competence follow exposure (it needs
`receptor_effect_pve` above 0). The table records both
keys (a table without the columns reads as 0 and `pre`).

Every call holds both labels: the pairs fit to benchmark are ranked by
ligand abundance and the top `--pairs` plus `--null-pairs` (default 10
each) taken, some carrying the effect and the rest none, all under the
same hidden field. The fewer label is spread evenly among the more, the
`k`-th of `few` at rank `floor((k + 1/2) m / few)` of the `m` taken, as
Bresenham's line algorithm spreads its steps (Bresenham 1965, IBM Systems
Journal 4(1):25-30): both labels then have the same mean abundance rank to
within one, whatever the counts, so abundance does not sort them beyond
that. Equal counts alternate, even ranks planted, each planted pair one
rank above a null one. With fewer pairs to benchmark the call takes what
there is, each label keeping its asked share, and warns, as it does below
20 rows. `realgene` draws its field from the most abundant gene outside every
pair of the call, and fails when there is none rather than change the
point. `--plant-region` applies as above; the scores below stay the whole
tissue's, lra's on the region being `region_estimate`, `region_se`,
`region_df` and `region_p`, and every method's on the region its line of
the by-stratum table. `-o` must not be the `--from` run's prefix, whose
table is the grid's.

The call writes `{out}.lra-simulate.parquet`, the table above plus
`planted` (0/1) and, for each estimator (`effect_dr`; `effect_outcome`;
`effect_ipw`; `effect_unadj`; side by side), its estimate with `_se`
(delete-one-tile jackknife), `_df` and `_p` (two-sided, t reference), and
`marginal_cor_p`. The five p columns are
doubles computed at full precision (the grid's columns stay floats), so a
p far below a float's smallest value is kept rather than written as 0. A row not estimable
stays, with NaN scores. Then, last and atomically, it writes
`{out}.lra-simulate.json`, whose presence marks the call complete: the
resolved scenario, the counts planted and null and the rule that labelled
them, each pair's ligand, receptor, rank, label, seed and run time, the
real-gene confounder, `--seed`, `rep`, the pinto version, the reference
record (path and sha256) and the table's sha256. `field_sha256` names the
hidden field the call drew, and each pair's the field it ran under, the
same for every pair. It records nothing in the run's manifest.

Each pair's draws start from `mix_seed(--seed, rank)`, with `rep` mixed in,
and the hidden field from `--seed` and `rep` alone, so a pair's rows depend on
its rank and label alone, not on the other pairs of the call (save under
`realgene`, whose gene can change with `--pairs` and `--null-pairs`; the
counts also decide which ranks take which label), and the same flags give the
same table, byte for byte, on any number of threads. These streams are not the
built-in grid's: a point of the grid and the same point run alone give
different draws. Pairs run at once as memory allows within pinto's worker
threads (at most `--max-threads`, 16 by default); a runner starting
several calls side by side sets `PINTO_MEMORY_BUDGET` (bytes) per call, since
each process otherwise takes half the free memory for itself.

### `srt-simulate`, `srt-sim-score`, `srt-sim-pairs`, `srt-sim-baseline`: multi-donor data with a planted truth

Do methods find the same domains in every donor, and keep a domain that
only one donor has, when donor effects are as large as cell-type effects?
`pinto sim new` makes several donors' sections with a known answer,
`pinto sim score-by-set` scores any labelling against it,
`pinto sim score-by-pair` scores a latent mapping on pairs of spots, and
`pinto sim baseline` runs the two usual workflows (pool every donor, or
analyze each donor alone) for comparison.

**What is simulated.** Location sets a spot's domain (smooth random fields
on real or grid coordinates), the domain sets its mix of cell states, and
the states set expression. One donor can own an extra domain, a new cell
state or a new mix of shared ones, which is biology to keep. Counts are
negative binomial through a low-rank Gaussian copula, or, with
`--reference-data`, drawn from a real data set (see below). With one donor and no
nuisance this reduces to SRTsim's reference-free domains (Zhu, Shang and
Zhou 2023); the copula follows scDesign3 (Song et al. 2023) in form.

**Reference data (`--reference-data`).** `pinto sim new --reference-data
ref.zarr.zip` takes the sections' expression from a real data set (genes by
cells; `.zarr.zip`, `.zarr` or `.h5`; convert an AnnData file with
`data-beans from-h5ad ref.h5ad -o ref`). data-beans fits each gene's count
distribution in each of the data set's cell groups (a Poisson mixture), its
coupling to depth, and a Gaussian copula of the highly variable genes; the
planted cell states take the cell groups largest first
(`--reference-data-labels` names them, else k-means), so a spot of one state
draws its group's counts, its depth and noise the data set's own. The
donor, donor-by-cell-type and section shifts are shares of the data set's
variance between states, and `realized_pve_expressed_genes` in the manifest
says how close they came. The manifest records the data set's size and a
fingerprint of its content, never its path; `--set` refuses what the
reference data replaces (`n_genes`, `log_mean`, `dispersion`,
`copula_rank`, ...).

```sh
pinto sim new --scenario donor-confounded --reference-data fan2019.zarr.zip -o sim
```

`pinto lra simulate --reference-data ref.zarr.zip` draws the program genes
of its planted effects the same way: each identity bin takes the cell group
whose mean counts over those genes correlate best with the bin's, and each
program gene the data set has is drawn from that group's count distribution
around the tissue's own mean, correlated with the other program genes as in
the data set (the Poisson log-normal draw otherwise). Its record names the
data set by size and fingerprint (`{out}.lra-simulate.reference-data.json`
beside the grid's table, `reference_data` in a single scenario's JSON).

**Ligand-receptor pairs.** The planted genes (GENE1, GENE2, ...) are named
by no ligand-receptor reference (with `--reference-data` the genes are real, and
lra's own reference applies too), so `sim new` also writes `truth/lr_pairs.tsv` and
`truth/targets.tsv`: per state, a ligand of its program alone and a
receptor of the next state's alone, with the rest of the receiving state's
program as the receptor's response program (no ligand or receptor is
anyone's target). No ligand-receptor effect is planted, so on the
simulation they are nulls; `lra simulate` plants its own:

```sh
pinto lra simulate --from res/lc.pinto.json \
  --lr-pairs sim/truth/lr_pairs.tsv --targets sim/truth/targets.tsv
```
`--set nuisance_off=true` with the same seed draws the exact counterfactual
without donor or section effects.

**The variance shares.** Each spot's log rate is a sum of terms, each
holding a set share of the log rate's variance:

| dial | share of |
|---|---|
| `pve_type` | the cell types (each a cell state of the model), the signal that defines domains |
| `pve_donor` | donor-wide effects, the same in every cell type |
| `pve_inter` | donor-by-cell-type effects |
| `pve_section` | per-section effects |
| (none) | spot noise: what the four shares leave |

Noise is the remainder, so raising one share with the others fixed shrinks
the noise, not the other shares.

**The size of the donor effect** is its share of the log rate's variance,
`pve_donor + pve_inter`: donor-wide plus donor-by-cell-type, the two terms
that differ between donors. `pve_section` is the per-section share on top,
so the whole nuisance is `N = pve_donor + pve_inter + pve_section`. Wherever
a result says "the donor effect" or labels a sweep by it, it means
`pve_donor + pve_inter` at a stated `pve_type`, and how the two donor terms
split it should be stated too, since donor-by-cell-type effects are the harder
ones. A sweep over the nuisance shares has to choose what gives way, and
the choice changes what a trend along N means:

| held fixed | set | as N grows |
|---|---|---|
| `pve_type` | `pve_type = t` | the noise shrinks; the cell-type signal grows against it |
| the type-to-noise ratio | `pve_type = t × (1 − N)` | type and noise shrink together |
| the noise share | `pve_type = 1 − noise − N` | the cell-type signal shrinks |

Every run logs the shares it has, noise spelt out as the remainder. A
nuisance share that is set but off is named with the reason: with
`nuisance_off`, or when it has nothing to vary across (one donor or
section, or every one unconfounded), the term is dropped and its share does not
pass to the noise. With nuisance on, the log gives the type-to-noise ratio
here and with the nuisance shares at 0. The `nuisance_off` counterfactual
keeps the noise share, so its ratio is the run's own. The manifest records
the shares realized on the program genes. Sections can be freed of the
section shift (`unconfounded_sections`), and donors of every shift: an
unconfounded donor has no donor-wide, donor-by-cell-type or section shift on
any of its sections. `--set n_unconfounded_donors=1` gives any scenario one
such donor, drawn from the seed on a stream of its own (so the rest of the
data is drawn as without it), never the owner of a domain only one donor
has; more than the eligible donors is refused. `unconfounded_donors=[0]`
names them instead (one way or the other, not both). `truth/donors.parquet`
and each spot in `truth/spots.parquet` say whether the donor is
`confounded` (some donor-wide, donor-by-cell-type or section shift reaches it;
`false` throughout when no nuisance term is on), and the manifest lists the unconfounded donors and whether
they were drawn.

**Named scenarios** set the rest; `--set key=value` changes any parameter,
and `pinto sim new --help` lists them. Each has 3 donors with 2
sections each, and 4 spatial domains shared by every donor, each 95% one
cell type, with the cell type 30% of the log rate's variance:

| scenario | donor and section shifts | a domain only one donor has |
|---|---|---|
| `unconfounded` (the default) | none | none |
| `donor-confounded` | donor-wide 15%, donor-by-cell-type 15%, section 2% | none |
| `donor-confounded-donor-only-cell-type` | donor-wide 15%, donor-by-cell-type 15%, section 2% | the third donor's, about 15% of its spots, a cell type no other donor has (its program at cosine 0.3 to the first shared cell type's) |
| `donor-confounded-donor-only-mix` | donor-wide 15%, donor-by-cell-type 15%, section 2% | the third donor's, about 15% of its spots, the first two shared cell types in equal parts, a mix no shared domain uses |
| `composition-shift` | none, but donors differ in domain proportions (log-scale spread 0.5) | the third donor's, about 15% of its spots, a cell type no other donor has |

```sh
pinto sim new --scenario donor-confounded-donor-only-cell-type \
  --set pve_donor=0.2 --set seed=2 -o sim
pinto view sim/truth/truth.pinto.json          # the planted domains, states and donors
# one shift-free donor, drawn from the seed
pinto sim new --scenario donor-confounded-donor-only-cell-type \
  --set n_unconfounded_donors=1 -o sim-one-free
```

**Outputs.** `sim/sections/S*.zarr.zip` (counts) and `S*.coords.parquet`
(`row_um`, `col_um`) per section; `sim/truth/` with each spot's section,
donor and whether it is confounded, domain and its owner, state and mixture,
each donor's status (`donors.parquet`), and the truth as a run that
`pinto view` opens; `sim/manifest.json` with every parameter and the
unconfounded donors. A missing or
empty `sim` is written as `sim.partial` and moved into place once whole, so
a stopped run leaves no `sim`; a `sim` that already holds files is written
in place.

**Scoring.** `pinto sim score-by-set --truth sim --labels <runs or tables>`
runs two tests:

1. *Donor-invariant domains*, on spots of shared domains, labels against
   domains: `shared_ari` (adjusted Rand index); `shared_ami` (adjusted
   mutual information, Vinh, Epps and Bailey 2010: the expected MI exact
   under the hypergeometric model, arithmetic-mean normalization; 0 chance,
   1 the same partition); `shared_nmi` (normalized mutual information,
   arithmetic mean; not corrected for chance, so many small labels raise
   it); and `donor_conditional_entropy`, `H(donor | label, domain) /
   H(donor | domain)`, 0 to 1 (1: labels mix the donors fully; 0: the label
   sets the donor), pooled over the shared domains by their spots and for
   each (`donor_conditional_entropy_by_domain`; a domain in one donor is
   skipped with a note, and the pooled value is null when none is left).
2. *Donor-specific domains*, each within its owning donor's spots only
   (`within: "owner_donor"`), so a label is not marked down for spots it
   holds in other donors: its best-matching label there, and that label's
   `f1`, `precision` (`prec` in the table; low: the owner's shared spots
   absorbed) and `recall`, all over the owner's spots.

**Scoring on pairs.** A clustering has its own preferences (how many
groups, how big), so `pinto sim score-by-pair --truth sim --vectors <inputs>`
scores the per-cell vectors themselves: a run's propensity at `--level`
(lc, dsvd and cage alike: give the run's prefix), a spatial baseline's
`{out}.cell_embedding.parquet`, or any table with a `cell` column and
numeric columns. Two spots' similarity is the cosine of their
vectors, scored by AUROC (Mann-Whitney, ties counting a half; Hanley and
McNeil 1982) and AUPRC (average precision) on four sets of pairs, each
reported with its prevalence (the AUPRC of chance):
`shared_domain_across_donors`, shared-domain spots of two donors, positive
when they share a domain; `shared_domain_within_donor`, the same within one
donor, the reference, with `donor_gap` (within less across) what the donor
costs the mapping; `patches`, for each donor-specific domain,
`donor_domain_vs_own_donor`, pairs of its spots against one of its spots
with a spot of the same donor outside it, half and half (`negatives:
"same_donor_outside_domain"`, so telling donors apart scores 0.5); and
`neighbour_same_domain`, each spot's `--knn` (6) nearest neighbours in its
section, positive when they share a domain. The sampled sets take `--pairs`
(20000) pairs each from `--seed`, so a score is reproducible; the table
shows the AUROCs and `-o` writes every number as JSON.

**Scoring another method.** Any tool can be scored:

1. Export the sections, e.g. `data-beans to-h5ad` or `data-beans to-mtx` on
   each `sim/sections/S*.zarr.zip`, and fit them with that tool.
2. Write a table with a `cell` column and a label column (`--label-column`,
   default `label`). With several sections a cell is named
   `barcode@section` (e.g. `S1_00001@S1`), as pinto names them; with one,
   the bare barcode. `sim/truth/spots.parquet` lists every name.
3. `pinto sim score-by-set --truth sim --labels that.tsv`. Unlabelled cells
   (empty, `NA`, `-1`, `unassigned`) are left out and counted.

**Baselines.** `pinto sim baseline --truth sim --method <m> -o m.tsv`
writes such a table:

- `pooled`: the scanpy recipe (Wolf, Angerer and Theis 2018) on all
  sections together, no batch handling: normalization, seurat-flavour HVGs
  (Satija et al. 2015), scaling, PCA, a kNN graph and Leiden (Traag,
  Waltman and van Eck 2019) toward the true number of domains;
- `harmony`: the same with the PCs corrected for the donor by Harmony
  (Korsunsky et al. 2019);
- `per-donor`: the recipe on each donor alone, toward the domains that
  donor holds, then each cluster labelled by marker correlation with the
  largest donor's clusters, as scmap-cluster projects onto reference
  centroids (Kiselev, Yiu and Hemberg 2018).

Agents get the same loop as MCP tools: `run_simulate`, `run_sim_score_by_set`,
`run_sim_score_by_pair` and `run_sim_baseline` (see `mcp` below).

### Spatial baselines: `spatialde2`, `stagate`, `spatialpca`, `mefisto` and their `-pb` forms

Published spatial-domain methods, ported to run on pinto's inputs so they
can be scored beside `lc`, `cage` and `dsvd`:

- `spatialde2`: SpatialDE2's tissue segmentation, a Poisson hidden Markov
  random field with a Dirichlet-process prior over regions (Kats,
  Vento-Tormo and Stegle 2021, bioRxiv 10.1101/2021.10.27.466045);
- `stagate`: a graph-attention autoencoder over the spatial graph (STAGATE;
  Dong and Zhang 2022, Nature Communications 13:1739), its embedding
  clustered by pinto's own methods: seeded k-means into exactly
  `--n-clusters` domains, or Leiden when `--n-clusters` is not given. With
  `--n-clusters` this differs from the STAGATE tutorial, which fits a
  Gaussian mixture in R (a GPL package, not ported) at that step;
- `spatialpca`: SpatialPCA, probabilistic PCA whose spatial PCs carry a
  spatial kernel prior (Shang and Zhou 2022, Nature Communications
  13:7203, doi:10.1038/s41467-022-34879-1), its PCs clustered by pinto's
  k-means or Leiden (in place of the paper's Walktrap and Louvain) and
  refined by the paper's majority vote over each cell's 6 nearest;
- `mefisto`: MEFISTO, multi-group Bayesian factor analysis with spatially
  smooth factors (Velten et al. 2022, Nature Methods 19:179,
  doi:10.1038/s41592-021-01343-9), the sections as its groups, its factors
  (each scaled by its weights' norm) clustered by pinto's k-means or
  Leiden (the paper does not cluster).

`spatialde2` and `stagate` are model-level ports of its reference code: the same preprocessing,
model, loss or updates, defaults, stopping rule and clustering step (but
for stagate's fixed-K clustering, above), not bit-for-bit output; each
module's documentation names the repository and commit read, the function
behind each step, and every deliberate deviation. The license texts of
SpatialDE, STAGATE_pyG and STAGATE (MIT) and of scanpy (BSD 3-Clause), with
their copyright lines, are in `THIRD_PARTY_NOTICES.md`. They take the flags `lc`
does for its inputs: the data files (one section each), `-c` coordinate
files, `--coord-column-names`, `-b` batch files, `-o` the output prefix and
`--seed`; spatial graphs are built within a section only. `--n-clusters`
sets the number of domains as each original takes it (see each `--help` for
its default and what it does when not given).

Every baseline runs pinto's sparse formulation of its method only, and
none has a `--reference` mode: the original dense formulations cost too
much time and memory at real cell counts. For `spatialde2` the graph is
the reference's own `neighbors=k` option (`--neighbors`, 100 by default),
in place of its default graph, every pair of cells in a section
connected. For `stagate` the sparse form is the same model and gives the
same numbers as the original's dense input up to float rounding; it keeps
the input sparse on the CPU, while on a GPU `stagate` holds the selected
genes dense, and the manifest and `baseline.json` record the layout held
as `input_layout`. Segmentation runs on every gene by default, as
SpatialDE2's `tissue_segmentation` does; `--n-top-genes` passes a list of
the most expressed.

`spatialpca` and `mefisto` are written from their papers and supplements
alone (their reference code is GPL or otherwise copyleft, and none of it is
read or translated), over one shared sparse factor core: the latent factor
model `Y = W Z + E` with a spatial prior on each factor. The papers'
dense-kernel priors (SpatialPCA's Gaussian
kernel with its low-rank approximation, MEFISTO's Gaussian processes on
inducing cells) cost too much time and memory at real cell counts, so
pinto implements the papers' models with that prior replaced by a sparse
precision on the per-section kNN graph, `(I + rho L) cbar(rho)`, and
offers the `-pb` forms for scale. Its strength is fitted
with the rest (one `rho` for SpatialPCA, one per factor for MEFISTO), so
no `N × N` matrix and no `O(N^3)` step is met: determinants and traces come
from the graph's spectrum (exact on sections of at most 2000 cells,
stochastic Lanczos quadrature above), solves from conjugate gradients.
SpatialPCA's preprocessing is the paper's, each step written from its
own paper: the spatially variable genes by SPARK-X (Zhu, Sun and Zhou
2021, Genome Biology 22:184, doi:10.1186/s13059-021-02404-0) at a
Benjamini-Yekutieli FDR of 0.05, at most `--n-genes` (3000), then
SCTransform's Pearson residuals (Hafemeister and Satija 2019, Genome
Biology 20:296, doi:10.1186/s13059-019-1874-1), standardized per gene
(the paper takes SPARK, a GPL package, on small data sets; SPARK-X serves
all here). MEFISTO models the most variable genes (`--n-genes`), as its
paper does. Each module's documentation lists every
deviation. The visible flags are the number of factors (`--n-factors`,
`--n-pcs` for `spatialpca`; 20 and 4 by default) and of genes (3000 and
2000); the papers' tuning knobs are hidden.

`spatialde2-pb` fits `spatialde2` on super-cells and unravels the fit
back to cells. The cells are coarsened as `cage` coarsens them, to about
`-d` (`--n-pseudobulk`) super-cells within each section, each with its
cells' counts summed and their centroid as coordinates, on the cell graph
collapsed onto them (a super-edge's weight sums the cell-cell edges it
collapses, so the super-cells' model is the cells' model with each
super-cell's cells sharing a region). Each cell's region posterior is then
re-inferred on its own counts and the cell graph with the fit held fixed.
`{out}.cell_pb.parquet` records each cell's super-cell and that
super-cell's label (broadcasting it is a diagnostic, not the output), and
the manifest's `baseline` block records the input. The bar it was held
to: on a simulated section at one super-cell per eight cells, within 0.1
ARI of the cell-level fit and better than the broadcast labels at domain
boundaries.

`spatialpca-pb` and `mefisto-pb` fit the sparse model on the same
super-cells and collapsed graph, then unravel to cells by conditional
re-inference with the fit's loadings held fixed: SpatialPCA's `W` (its
noise, `tau` and `rho` refitted on the cells), MEFISTO's weights, ARD and
sparsity (its noise, factors and each factor's `rho` refitted). Both were
held to the same bar and met it.

`stagate-pb` trains `stagate` (sparse) on the same super-cells, on the
cell graph folded onto them, unweighted (STAGATE's attention takes no edge
weights) and symmetric. The trained encoder then embeds every cell from
its own counts on the cell graph, made symmetric the same way; the domains
are clustered on the super-cells' embedding (k-means or Leiden, as
`stagate`), each cell takes the nearest domain centroid, and the domains
no cell takes are dropped, so `n_domains` counts those present. The
centroids are taken on the cells' embedding, grouped by their
super-cells' domains, since single cells' sparser counts sit on another
scale than the summed counts the encoder was trained on. It was held to
the same bar and met it.

One deviation is shared: with two or more batches (data files, `-b`
labels, or `--auto-batch` components) the counts are divided by the
input's own batch effects (δ, estimated as `cage` estimates them and
written to `{out}.delta.parquet`) before the method's own preprocessing.
The baselines take cage's batch flags under the same names and defaults
(`--batch-files`, `--auto-batch`, `--ignore-batch`, `--cnv-clones`). A
baseline reads its input through the same preprocessing as lc, dsvd and
cage: the same cell QC (on by default; `--no-qc` keeps every cell), the
same `--auto-batch` components on pinto's spatial graph, the same δ, the
same ablations
(`--permute-coords`, `--drop-features`, `--mask-cells`) and the same cells
table; the `-pb` forms coarsen along pinto's cell-pair graph.
`--ignore-batch` runs the original method on the counts as stored.

All fit the whole tissue in memory, so each estimates its peak before its
large allocations, logs it, and stops with an error when the estimate
exceeds the memory budget: `PINTO_MEMORY_BUDGET` (bytes) when set, else
half the memory available to the process at the start (cgroup limits
included). The first check comes from the files' stored shape (cells,
genes and nonzeros), with nothing preloaded: the counts are read after
it, preloaded as the other commands read them, and a file that does not
store its nonzero count leaves that read unchecked. Under `--auto-batch`
the batches are known only once the read has found the components; the
check charges each section as one batch.
`stagate` grows with the cells, the edges and the genes, and far faster
with a `--rad-cutoff` that takes many neighbours. Lower `--n-top-genes`,
`--k-cutoff` or `--rad-cutoff` (`--neighbors` or `--n-clusters` for
`spatialde2`), train `stagate` on a GPU (`--device cuda`, in a build with
the `cuda` feature), lower `--n-genes` for `spatialpca` and `mefisto`
(which grow linearly with the cells; their `-pb` forms fit on
super-cells), or raise
`PINTO_MEMORY_BUDGET` knowingly; a runner starting several at once gives
each its share.

```sh
pinto fit stagate s1.zarr,s2.zarr -c s1.coords.parquet,s2.coords.parquet -o res/stagate --n-clusters 4
pinto sim score-by-set --truth sim --labels res/stagate
pinto sim score-by-pair --truth sim --vectors res/stagate.cell_embedding.parquet
```

Each writes a pinto run, so `pinto view`, `compare`, `srt-sim-score` and
`srt-sim-pairs` read it as they read a fit: `{out}.pinto.json` (the
manifest), `{out}.propensity.parquet` (cell × domain membership: the
method's posterior where it has one, else one-hot), `{out}.cells.parquet`,
`{out}.cell_embedding.parquet` (the method's per-cell vectors),
`{out}.labels.tsv` (`cell<TAB>label`) and `{out}.baseline.json` (the
settings, as run). `pinto run` lists them after the fits, and over MCP
`run_methods` and `run_fit` take them as they take `lc`.

### Ablations, `compare` and held-out scoring

An ablation is a fit with one thing taken away or scrambled. Set it against
its parent with `pinto compare`. lc, cage and dsvd all take the flags; only
one ablation is allowed per run.

```sh
pinto fit lc data*.zarr.zip -c coords... --seed 42 -o base
pinto fit lc data*.zarr.zip -c coords... --seed 42 -o perm \
    --permute-coords within-batch --ablation-parent base.pinto.json
pinto compare base.pinto.json perm.pinto.json -o base_vs_perm
```

- `--permute-coords within-batch` shuffles cells among their own section's
  positions. `block` moves whole square tiles (`--permute-block` per side).
  Only the graph sees the scrambled positions; the written coordinates stay
  the cells' own.
- `--drop-features FILE|REGEX` drops features before QC.
- `--mask-cells FILE` masks the listed cells after QC. By default
  (`--mask-mode cut-edges`) the graph is built with them and their edges are
  then cut, so cells on either side of a masked region are not joined across
  it.
- The manifest records `ablation: {parent, kind, spec, seed}`.

`pinto compare A B` joins the two runs' labels on cell name. It reports ARI,
NMI, a Hungarian matching on Jaccard, and A's communities that vanish, split
or merge in B. A community's partners are the communities holding at least
`--tau` of its cells. Writes `{out}.compare.json` and
`{out}.contingency.parquet`.

Held-out scoring: fit lc without a donor, then
`pinto apply predict donor.zarr.zip -c donor.cells.parquet --model fit -o held_out`.
Each cell pair is split in two: its counts are thinned, or with
`--ablate-features` the listed features are hidden from the fit, as
`senna predict` does it. The pair's community mix is fitted on one part and
the other part is scored. The donor's batch shift δ comes from the fitting
parts only. `{out}.predictive.parquet` uses the column names cage and senna
use, with the training-composition null (`--null-from`), plus a pooled K=1
profile. The manifest's `holdout` block has the totals, the ceiling and a
per-section breakdown.

`pinto compare --paired A B` sets two models' held-out scores against each
other. A and B are `pinto apply predict` runs on the same held-out cells, each side a
comma list for leave-one-donor-out folds. Units are joined on their cell pair.
The donor is the replicate: `--donor-map` groups sections into donors. Writes
`{out}.paired.json` with each donor's difference in nats per count, exact sign
and Wilcoxon tests over donors, and a donor bootstrap interval.

### `run`

Set up fits in the terminal and run them. Pick data files (coordinate and
batch files beside them are paired by sample name), queue `lc`, `dsvd`, `cage`
and `cage-cell` (or the spatial baselines `spatialde2`, `stagate`,
`spatialpca` and `mefisto` and their `-pb` forms, listed after them), and change any flag; each method's form is read from its own
`--help`. ctrl+r shows the exact commands, checked as pinto would parse them,
and runs them in turn with their log on screen; each fit shows a progress bar,
plus a sparkline of its score (loss, NLL or moves) once it has two values and
the row has room. Tab or shift-enter moves to the next screen (shift-enter
only where the terminal can tell it apart from enter). Once a run ends, the
methods it finished are unqueued (marked ✓), so ctrl+r again, or `r` on the
Run screen, runs only the ones stopped, failed or not reached; space queues
one again. `X` on the Run screen stops the fits; `?` lists every key of the
screen; `q` quits (once nothing runs) and Esc closes a popup. Each reruns into its old `--out`, after first clearing the script
and batch files its unfinished run left there.

```sh
pinto run data/        # the file browser starts in data/
bash lc.cmd.sh         # each run is saved as {out}.cmd.sh to run again
```

It first asks for an output header, what every result of the run is named
after: `exp1` gives `exp1_lc`, `exp1_cage`, …, and `results/` gives
`results/lc`, … (the folder is made when the fit starts). Esc leaves each
`--out` as the method's name. `O` on the Methods screen changes the header
later, and `o` names one `--out` by hand. Anywhere in pinto, an `--out`
ending in `/` is a folder: `pinto fit lc … --out res/` writes `res/lc.*`, and the
folder is made as needed.

Each data file is its own batch unless you say otherwise: `n` puts all its
cells in one named batch (two files given one name are one batch), `b` takes
a label file, and `e` renames its labels. The Data screen lists the batches
this makes. Label files the run needs beyond the ones given are written to
`{out}.batches/`.

After the fits, the Methods screen lists `lra` and `lra-simulate`, which run
on a fitted run instead of data files: set `--from` to the run's
`.pinto.json` (or its prefix) on the Parameters screen, with `--lr-pairs`,
`--targets` or `--only` as `pinto lra` takes them (files typed as
seen from where `pinto run` started). They are run and saved as
`{out}.cmd.sh` like the fits, write `{out}.lra.parquet` (a subset's
`{out}.lra.only-<tag>.parquet`) or `{out}.lra-simulate.parquet`, and
record them in the `--from` run's manifest; `v` opens that run.

A saved script refuses to run over what its run writes (a fit's
`{out}.pinto.json`, lra's table), and `pinto run` never writes over a script.
`v` opens a finished run in `pinto view`.

### `view`

Zoomable map of a run's communities, in the terminal. Pan and zoom from the
whole section down to single cells and their edges; switch between argmax,
soft mixture, entropy and single-community layers, and between levels.

```sh
pinto view out                 # interactive; ? lists the keys
pinto view out --summary       # what the run holds
pinto view out --png map.png --layer soft --width 3000
pinto view out --png zoom.png --bbox 8200,6800,8800,7250 --edges
pinto view out --png big.png --point-size 2     # larger cell discs
pinto view out --pdf fig.pdf --focus C3,C17     # figure page: map, scale bar,
                                                # legend, focused markers
pinto view out --png gene.png --gene SYMBOL     # one gene: observed log1p CP10k
pinto view out --png gene.png --gene SYMBOL --expected --clip 95
pinto view out --png pair.png --pair L1:R3  # an lra pair: senders, exposed
                                                # and receptor+ receivers
pinto view out --png pair.png --pair L1:R3 --pair-show exposure
pinto view out --pdf effect.pdf --pair L1:R3 --pair-show effect \
  --pair-outcomes L1-R3.outcomes.tsv   # per-receiver effects, and their table
pinto view out --png ite.png --pair L1:R3 --pair-show individual-smoothed
                                     # each responder's individual effect
pinto view out --png curve.png --pdf curve.pdf --pair L1:R3 --curve
pinto view out --pdf prop.pdf --pair L1:R3 --plot propensity \
  --propensity-tsv prop.tsv          # response by dose group against propensity
pinto view out --pdf dose.pdf --pair L1:R3 --plot dose --dose-communities all \
  --dose-tsv dose.tsv                # doubly robust response by dose, per community
pinto view out --png k3.png --pair L1:R3 --edges --bbox 8200,6800,8800,7250 \
  --lra-table out.lra.link-community-3.parquet   # through community 3's links
pinto view out --png k3.png --pair L1:R3 --edges --type-pair 'B cell > T cell'
pinto view out --png types.png --pair L1:R3 --type-heatmap   # links by type
pinto view out --png both.png --pair L1:R3,L2:R5 --edges   # pairs together
```

A pair's potential outcomes come from lra's own fits for it, made again
with the table's options, at the threshold its average leans on most
(`tau_top`, written in the layer's title) and competence at the middle of
its grid. Each receptor-competent receiver's `Y(0)` and `Y(1)` are read by
`--lra-estimate`: `outcome` (the default until the reader chooses
another) the outcome model's predictions without and with the exposure
(`m₀`, `m₁`); `ipw` the inverse-probability (Horvitz–Thompson) terms,
`(1 − T) y / (1 − e)` and `T y / e`; `dr` the doubly
robust `m₀ + (1 − T)(y − m₀) / (1 − e)` and `m₁ + T (y − m₁) / e`.
`--pair-show response` draws the response observed, `if-unexposed` and
`if-exposed` draw `Y(0)` and `Y(1)` on one scale, and `effect` draws
`Y(1) − Y(0)` on a diverging ramp; the other cells have no value. The
doubly robust effects, averaged by the overlap weights `e(1 − e)`, are the
pair's curve point at that threshold. The estimate reads each receiver's
`m₀` and `m₁` from the cross-fitting fold model that held it out; what is
drawn of the outcome model reads them averaged over every fold's model, so
the folds' small differences, which are noise, draw no tiles. That model is
linear, and its exposure effect adds a term per competence threshold the
receiver meets and, with named cell types (`--cell-types` or the lupin
round), a term per receiver cell type but the most common, with no term
for the two together: its `m₁ − m₀` is one value per competence class
(the highest competence threshold the receiver meets, or none) and
receiver cell type, and without named types one value per competence
class; the `ipw` terms are
inverse-probability terms taken one receiver at a time, so their mean is
not the table's `effect_ipw`, the Hájek overlap-weighted contrast (the
exposed weighted `1 − e`, the unexposed `e`, normalized within each arm).

`--pair-show individual` draws each responder's (exposed, receptor+)
individual treatment effect, the treatment its exposure to the ligand: its
response observed less the outcome model's had it been unexposed,
`y − m₀`. It is the outcome model's alone, whatever `--lra-estimate`
says: a doubly robust or IPW term for one receiver divides its residual by
its propensity, which near 0 blows single spots up, and the IPW one has no
unexposed counterpart; those terms mean something only averaged, as the
table reads them. Red is above the model's
unexposed response, blue below, deeper the further; every other cell is
white. One responder's value carries its own noise, often larger than the
pair's average effect, so `individual-smoothed` averages each responder with
its responding neighbours within two rings of spots, pulling one with few
towards the mean over all responders, and `individual-by-section` puts each
section on its own scale (1 its 95th percentile). From a `--link-community K` table the
individual effect is community K's alone: exposure summed over its links,
its responders alone drawn (every other cell white), the model fitted on
its receivers; the layer's title names the community. The full table's is
the whole tissue's, every link. `--pair-outcomes FILE`
writes every receiver's reads as a TSV: its exposure, whether exposed and
competent, the response, `m0`, `m1` (the held-out fold model's), the
propensity, `y0_`, `y1_` and `effect_` for each estimate, then
`pooled_m0`, `pooled_m1`, `individual` and `individual_smoothed` (empty
where there is none). Where lra has no estimate at
that threshold, or the files the table was made with have moved, nothing is
fitted and the map keeps the pair's classes. In the viewer `e` steps the
map through classes, exposure and the outcome layers, and `d` the estimate
the list sorts by and the layers read; over MCP, `view_lra` takes `show`
and `estimate`, and `view_export` writes the table (`outcomes`).

`--plot` draws a pair as a chart in place of the map: `curve` (the
threshold-response curve, also `--curve`), `propensity` or `dose`. Each
refits the pair as lra fits it, so nothing of it is stored with the run,
and each setting below goes only with its own plot (another is refused).

- `--plot propensity`: each dose group's response smoothed against the
  receivers' propensity of exposure, with a pointwise 95% band from a
  bootstrap over tiles, and the outcome model's own curves dashed
  (`--propensity-curves aipw`, the default, smooths the doubly robust
  potential outcomes; `observed`, the group's own responses). Two groups
  (`--propensity-groups`, 2 to 6) give a panel per exposure threshold, at
  the table's thresholds or `--propensity-cutoffs` (quantiles of the
  positive exposures); more give one panel, cut at the cutoffs given or
  where the response differs most. `--propensity-receiver-type` keeps one
  cell type's receivers; `--propensity-tsv` writes the curves.
- `--plot dose`: the mean response had every receiver been given each
  dose, doubly robust (Kennedy, Ma, McHugh and Small 2017): lra's outcome
  model with a spline in dose, and the chance of any dose and the dose's
  density given the receiver, both refit on lra's summaries of it (its
  prediction with no dose, lra's propensity, competence, cell type), all
  cross-fitted on lra's folds. The pseudo-outcomes are smoothed along the
  dose (`--dose-scale sqrt`, the default, `log` or `raw`) with a
  bandwidth chosen by leave-one-tile-out risk and a pointwise 95% band
  from a bootstrap over tiles; weights are capped at 20 and the panel
  says how many were. No dose is a gray dashed line across the panel;
  equal-count dose bins (`--dose-bins`, 20) are drawn as open
  circles with their standard errors, the unadjusted curve dashed and ticks
  at the doses (their marginal density). Each panel has its own dose and
  response axes, the latter spanning its bars of a typical size: one over
  three times the median runs past the panel to an arrowhead. The
  unadjusted curve and the ticks go with `--dose-hide-unadjusted` and
  `--dose-hide-density`; each dose axis starts at its smallest dose, and
  `--dose-show-zero` also draws no dose as a point at 0, the axis then
  starting there; `--dose-y-scale sqrt` or `log1p` draws the response axis
  on that scale, the sign kept (`linear` by default), nothing refitted. A
  scope with fewer than `--dose-min-dosed` (200) dosed receivers draws no
  curve and says why. `--dose-communities all` (or a list) adds a panel per
  link community, each fitted as `pinto lra --link-community` fits it;
  `--dose-tsv` writes the curves, points and bins.

`--bandwidth` fixes either plot's smoother instead of choosing it. Over
MCP, `view_export` takes the same settings (`plot`, `propensity_groups`,
`dose_scale`, `dose_communities`, and so on).

With edges on (`--edges`, or the edge key in the viewer), a pair's map
zoomed in far enough shows its links too: those its exposure is summed over
are faint, and a link that carries the ligand to an exposed receptor+
receiver runs from the sender's colour to the receiver's, more opaque the
larger its share of that receiver's exposure (a ligand+ cell is drawn as a
sender, though it can receive as well). A
`--link-community K` table sums exposure over community K's links only, so
cells with no community-K link are drawn as no receiver.

With cell types (the table's `--cell-types` when that file is still there,
else the run's newest lupin round, or `--lra-cell-types FILE` in their
place), a pair's links are also read by sender type and receiver type, in
both directions: per type pair its links, the active ones and their summed
shares of the responders' exposure (a responder's shares sum to 1, so a
receiver type's sum to its responders; responders count ligand+ cells that
are exposed and receptor+ too). `--pair` prints the largest; `--type-pair
'SENDER > RECEIVER'` draws only those links; `--type-heatmap` draws the
shares as a heatmap, receiver type by sender type. In the viewer, `c` puts
the curve, then the heatmap, under the map, and `y` steps the links through
the type pairs; over MCP, `view_lra` lists them (`map.cell_types`) and takes
`type_pair` and `cell_types`, and `view_map type_heatmap` draws them.

Several pairs (at most 10) are drawn together: `--pair L1:R3,L2:R5`, `v`
in the viewer on the marked pairs, or `view_lra together: true` over MCP.
Pairs reach receivers at different doses, so exposures are compared by
quantile (a receiver's exposure ranked among the table's receivers for
that pair). Each responder (exposed, receptor+) takes the colour of the
pair it responds to at the highest quantile; with edges, each link takes
the colour of the pair for which its share of a responder's exposure,
times that responder's quantile, is largest.

In the viewer, arrows or a drag pan, the wheel or `z`/`Z` zoom, `<`/`>`
shrink or grow the cell discs (`--point-size` for images), `l`/`L` step
through levels, and `Esc` steps back (chart, gene, focus); `q` quits. Keys
follow one rule: lowercase looks, uppercase decides or writes (and enters a
mode), Shift reverses, and a mode refuses keys it doesn't use. Click a cell
or legend entry (or step with `]`/`[`) to show one group with its marker
features, then click a marker to map that gene (`g`/`G` step through them,
`o` switches observed/model-expected, `p` the ramp top p99/p95); `s` exports
the current view as PNG, PDF, and a `.txt` with
the command that redraws it. The scale bar's units are guessed from the
coordinate columns; Space Ranger's image pixels read in µm when its
`scalefactors_json.json` sits beside the coordinates or in `spatial/`
(`--units um|px|none` to override). Map colours follow the
terminal's background (`--theme light|dark` to choose; images default to dark);
`t` switches between dark and a light background for paper, and what `s`
saves is drawn in it.
Drag the side panel's left edge to widen or narrow it (the annotation panel
keeps a width of its own). Errors, such as a lupin run that fails, open in a
popup over the map until a key or click.

Without a run, `pinto view` opens a browser to pick a `*.pinto.json` (↑↓,
Enter, ← up, type to narrow, `~` home).

#### Annotation with lupin

Cell types come from [lupin](https://crates.io/crates/lupin-rs) (0.6.1 or
later, on the `PATH` or at `$PINTO_LUPIN`); the viewer runs it and never
writes labels itself. lupin re-reads the run's data files, so for `.h5` data
install it with HDF5 as pinto was: `cargo install lupin-rs --features hdf5`.

- `A` picks a marker panel (`gene<TAB>type` lines) and annotates the level
  on screen with `lupin annotate --level … --method enrichment`, writing a
  round `{prefix}.{level}.a{k}.lupin.json`.
- `c`/`C` step the map through communities → the round's cell types → its
  clusters; `.`/`,` step through the rounds made from the run.
- `R` relabels the round's clusters, one at a time (`→`/`←`, or click):
  `↑`/`↓` choose a gene, `y` makes it a marker of the working type (`Tab`
  picks the type), `n` drops it from its type, space clears the mark;
  Enter labels, `K` keeps the label, `M` merges (`↑`/`↓` and space, or clicks,
  choose the clusters; Enter names them), `u` takes a decision back. Each
  needs a rationale. Decisions stay in a draft beside the round until `S`
  sends them to `lupin relabel --next`, after a confirmation; `P` previews
  what they would change.

```sh
pinto view out --round out.final.a1.r1.lupin.json --show types --png types.png
pinto view out --round out.final.a1.r1.lupin.json --show types --edges \
    --png interfaces.png                          # links by their ends' types
pinto view out --round out.final.a1.r1.lupin.json --show types --edges \
    --edges-shown heterotypic --png between.png   # only links between types
```

With `--edges` (`e` in the viewer) on a round's types or clusters, each link
of the level the round annotated is drawn by the groups of its two ends: a
link within one group (isotypic) in that group's colour, and one between two
groups (heterotypic) in the page's text colour, on top. `--edges-shown
heterotypic|isotypic` (view_map's `edges_shown`) draws only one kind; the side
panel and view_map's reply count both, on the tissue and in the window.
For a figure, `--heterotypic-colour '#d7191c'` draws the heterotypic links in a
colour of their own, `--edge-width 2` widens every line, and `--point-alpha 0.5`
fades the cells so the lines under them show (view_map's `heterotypic_colour`,
`edge_width`, `point_alpha`):

```sh
pinto view out --round out.final.a1.r1.lupin.json --show types --edges \
    --edges-shown heterotypic --heterotypic-colour '#d7191c' --edge-width 2 \
    --point-alpha 0.6 --width 4000 --png interfaces.png
```

#### Ligand-receptor pairs (`pinto lra`)

`I` opens the run's lra table (the full table, or with `T` each `--only`
subset in turn) as a list in the side panel: one line per pair with its
change and p, sorted by p (`o`: by effect, by name), and `/` keeps the
pairs naming a gene. `↑`/`↓` (or a click) pick a
pair: the panel gives its effect as a percent change (`exp(x) - 1`) with its
95% CI, p, coexpression lfdr (marked subset-fitted in a subset), the
threshold its average weighs most, counts, the effect minus the control with
its p, and its warnings, and the map draws it, computed as lra computes it:
senders (cells carrying the ligand), and receivers exposed or not (their
contact exposure to the ligand above the table's threshold) and
receptor-competent or not (`receptor+` or `receptor-`: whether, among the
cells of their identity bin, the share with the receptor detected reaches
the middle competence threshold, 10%; the identity bin is an expression bin
that leaves out the signalling and program genes, not a cell type, so a
receiver's own receptor count counts only through that share). `e`
draws the exposure itself instead; `c` steps what is under the map
through the threshold-response curve, the links by cell type, the
response by propensity and the response by dose, then nothing (`C` steps
back; by propensity `+` and `-` change the dose groups, by dose `S` the
scale and `a` adds a panel per link community, which refit the pair when
drawn; `h` hides or shows the unadjusted curve, `O` the point with no dose,
and `Y` steps the response axis through linear, sqrt and log1p). The curve shows the effect at each exposure threshold by the
estimate the list shows (outcome regression or doubly robust, pointwise 95% whiskers, the doubly
robust one's simultaneous 95% band; the table's effect, averaged over
thresholds, dashed across it, and the threshold that average weighs most
ringed). It reads `{out}.lra.thresholds.parquet`: one row per
pair and threshold, `tau` and `quantile`, the outcome regression's
`effect_outcome` with `_se`, `_df`, `_p`, `_lo` and `_hi` (SE and df its
delete-one-tile jackknife's), the doubly robust `effect_dr` with the same
(a cluster-robust SE) and `band_lo`, `band_hi`. `quantile` is the share of
the positive doses of the stratum's receptor-competent receivers at or below
`tau`. Each point is one analysis (the plain program at the middle
competence threshold): not combined over competence thresholds or program
weightings, not averaged over thresholds and not jackknifed, so the point at
the table's `exposure_threshold` is not the table's `effect_dr`. A run
before 0.17.31 wrote it as `{out}.lra.curve.parquet` (the doubly robust
effect alone); the viewer reads either. The
first pair drawn reads the run's receivers once (a pass over its data); each
pair after that reads two genes.

Space or `m` marks pairs, and `M` marks all the list shows (one gene's
pairs after `/`); ctrl+r runs `pinto lra --only` on the marked ones,
or on the pair under the cursor when none is marked, in the background beside
the run (`{prefix}.lra.only-<tag>.parquet`, its script
`{prefix}.lra.only-<tag>.cmd.sh`). The panel shows its progress bar, `X` stops
it, and its table opens in the list when it is done. On a run without an lra table, `I` then ctrl+r runs the full `pinto lra`.
`s` saves the pair's map, and its curve when shown, as PNG and PDF with the
`pinto view --pair` command that redraws them.

#### Batches side by side

A run of several batches lays them out in one tiled map; `b` jumps from one
to the next. `w` shows every batch in a grid instead, each fitted to its own
tile and numbered, so a small section is drawn as large as a big one. Point
at a tile (or choose with the arrows) and click it or press Enter to open
that batch; `w` or `Esc` goes back to the map. Drag a tile onto another
place (or Shift and an arrow) to rearrange the batches. Once a batch is
open, the grid keeps the map's zoom and pan: every tile shows its own batch
the way the map shows that one. In the grid, the wheel (around the pointer),
`z`/`Z` and `<`/`>` change only the batch pointed at, which then keeps its
own zoom and point size (the side panel shows them); `a` switches them to
change every batch together, and back (holding Alt does the same where the
terminal sends it; a stock macOS terminal does not). `0` fits every batch again and drops their own
settings, and opening a batch opens it at its tile's zoom. With the structure plot on
(`H`), each tile has its own batch's bars under it, on one stack order across
batches; click a community in them to see where it lies. `s` saves the grid
as a PNG with a `.txt` listing the batches by tile number.

#### Layouts of the cells

`u` draws the cells laid out by a table of theirs in place of the tissue:
UMAP, then tUMAP, t-SNE, PHATE, the diffusion map, ForceAtlas2, LLE and the
stress layout, and after the last the tissue again. `U` steps through the
tables: each level's propensity, then the cell embedding when the run has
one; any `N × K` table of the cells will do. Every layout is legume-numeric's
coarsened layout: the cells' kNN graph is coarsened into at most 1,000
pseudobulks, the layout is run on the pseudobulk graph, and each cell is
placed from the pseudobulks near it in that graph, with `senna layout`'s
settings: a propensity is laid out by its square roots (Hellinger), an
embedding by each cell's direction (cosine). Colours, genes, edges and
the other layers draw on a layout as they draw on the tissue; cells the
table lacks are left out, and a layout has no scale bar. A layout is made on
a thread of its own, once per table and layout, and kept until the view
closes.

Without a terminal, `--layout` writes a layout to a parquet table and exits:

```sh
pinto view out --layout tsne --layout-out out.tsne.parquet
pinto view out --layout umap --layout-table out.cell_embedding.parquet --layout-out out.umap.parquet
```

`--layout-table` takes any N × K table (default: the run's final propensity);
community columns (`C0`, `C1`, …) are read as a propensity, anything else as
an embedding. Besides the viewer's layouts, `--layout` takes `sugiyama`
(layered by breadth-first level from a root) and `radial` (the maximum
spanning tree drawn radially).

#### Structure plot and heatmap

`H` (or shift-enter, where the terminal tells it from enter) steps through
the charts: the map with a structure plot under it, then a
gene heatmap in place of the map, then the map again (`Esc` goes straight
back). Both follow the grouping on screen (communities, or with `c` the
round's cell types or clusters):

- **structure plot**: each cell's community propensities (the share of its
  edges in each link community) as a stacked bar, communities in order of
  overall prevalence, cells in panels by group (or batch) and within a panel
  by dominant community, then its share. Click a community in it (or in the
  side panel's list) to see where it lies: on a map of communities it is
  focused as a legend click would; on a map of a round's groups the map
  shows its propensity. Click again or `Esc` to let go;
- **heatmap**: each group's top genes by their margin over the next highest
  group, so each row peaks in its own column: the model proposes candidates,
  and the groups' mean observed log1p CP10k, ln(1 + 1e4 · count / the cell's
  total count), chooses among them (the model's rates alone when there are
  no data files). Values are z-scored per gene and
  clipped to ±2.5. `+`/`-` change the genes per group; clicking a gene maps
  it. The heatmap takes only its own keys, `c`, `s`, `f`, `?` and `q`.

`--structure` with `--png` or `--pdf` draws the structure plot (a panel per
batch) instead of the map, without a terminal.

`s` saves the view: the map as PNG, PDF and `.txt`, the structure plot as
a PNG and a PDF figure, the heatmap as a table and a PDF figure. Saved
files are listed with thumbnails on the left of the map, kept in
`.pinto-view/` in the working directory (`f` hides them).

By default (`--graphics auto`) the viewer asks the terminal what it
supports. It uses kitty graphics on kitty and Ghostty, iTerm2 images on
iTerm2, WezTerm and VS Code, and sixel on foot and xterm. Everywhere else,
and inside tmux, it draws coloured quadrant blocks (2×2 pixels per
character). `--graphics` picks one instead: `sixel` and `iterm2` for those
protocols, `quadrants` for the blocks above, `symbols` for block
boundaries at eighths of a character, `blocks` for half-blocks, `kitty`
for kitty graphics through a temporary file (inline over ssh), and
`kitty-inline` for kitty graphics always inline. Inside tmux,
`kitty-inline` goes through passthrough (best effort; needs
`allow-passthrough` on).

### Sessions

`pinto run` and `pinto view` keep going when the terminal goes: a dropped
connection, or ctrl+], detaches them (the first time, it asks for a
name), and the fits or lupin run on. Started again with nothing named, each
offers the live sessions to return to; ctrl+\ switches to another one
(`LEGUME_TUI_DETACH_KEY` and `LEGUME_TUI_SWITCH_KEY` name others, e.g.
`ctrl+alt+k`).
On return the screen is drawn again for the terminal it is on now, its
image protocol asked anew. What a session ends with while nobody is
attached (the fits' summary, an error) is said by the next `pinto session list`,
`attach`, `kill` or start. `--no-detach` (or `LEGUME_TUI_NO_DETACH=1`) runs
in this terminal only.

```sh
pinto session list             # the live ones, with what each is doing
pinto session attach fits      # back to one, by its name or id
pinto session rename run-1 fits
pinto session kill fits        # stops it as ctrl+c does: the fits running are stopped
```

### `mcp`: agents (MCP)

`pinto mcp` serves `pinto run` and the viewer over the
[Model Context Protocol](https://modelcontextprotocol.io) on stdin/stdout,
so any MCP client can fit a run and look at it as `pinto view` shows it, with
any model behind it (Claude, GPT, Gemini, or a local one). The agent sets up
fits as `pinto run` does, gets the map as an image with its legend, and asks
about groups and cells.

#### Connect a client

The server is one command, `pinto mcp`. A client needs that, and where the
project is: the server keeps its records (below) in its working directory, or
in `LEGUME_MCP_PROJECT` when set. Set it whenever the client may start servers
somewhere else (desktop apps usually do). If the client cannot find `pinto`,
give its full path (`which pinto`).

Most clients (Claude Desktop, Cursor's `.cursor/mcp.json`, Gemini CLI's
`settings.json`, and others) take this shape:

```json
{
  "mcpServers": {
    "pinto": {
      "command": "pinto",
      "args": ["mcp"],
      "env": { "LEGUME_MCP_PROJECT": "/path/to/project" }
    }
  }
}
```

Claude Code:

```sh
claude mcp add pinto -e LEGUME_MCP_PROJECT="$PWD" -- pinto mcp
```

VS Code (`.vscode/mcp.json`):

```json
{ "servers": { "pinto": { "type": "stdio", "command": "pinto", "args": ["mcp"],
                          "env": { "LEGUME_MCP_PROJECT": "${workspaceFolder}" } } } }
```

Codex CLI (`~/.codex/config.toml`):

```toml
[mcp_servers.pinto]
command = "pinto"
args = ["mcp"]
env = { LEGUME_MCP_PROJECT = "/path/to/project" }
```

Key names differ between clients; the server needs only the command, its
argument and, optionally, the environment. Nothing is sent anywhere by pinto:
the model sees what the tools return (maps as PNG images among it), and where
that goes is up to the client and model you choose (a local model keeps it on
the machine). An image reaches the model only if the client passes images on.

#### What the agent does

The server tells the agent how to work when it connects (the MCP
`instructions`); `pinto mcp --help` prints them. Some clients do not pass those
to the model; with one of them, put that text in the agent's own instructions
(an `AGENTS.md`, a system prompt).

The tools mirror the command line: a field passing a flag is described by the
flag's short help, and a flag hidden from `--help` is in no tool's schema nor in
`run_methods` (`run_fit` still takes it by name in `flags`).

| Tool | Does |
|---|---|
| `run_methods` | pinto's fitting methods (what `pinto run` sets up: `lc`, `dsvd`, `cage`, `cage-cell`, then the spatial baselines `spatialde2`, `stagate`, `spatialpca`, `mefisto`, `spatialde2-pb`, `stagate-pb`, `spatialpca-pb`, `mefisto-pb`); with a method, the flags its `--help` shows: name, short help, default, choices (hidden flags are in no tool schema) |
| `run_fit` | fits one method on data files with their coordinates (and batches), with the command `pinto run` would build, checked as pinto parses it and run as a child `pinto`: a background job by default (`background: false` waits), never over an existing run; `flags` takes the flags `run_methods` lists by name |
| `run_predict` | `pinto apply predict` as a recorded job: on an lc model, held-out pairs scored by count thinning or `ablate-features`, beside the training null, a pooled K=1 profile and the ceiling; returns the manifest's `holdout` block when run to its end |
| `run_region` | the cells of a run inside a polygon (world coordinates as `view_map` shows them, or a GeoJSON file in section coordinates) written as `{out}.cells.txt` for `run_fit`'s `mask-cells` |
| `run_compare` | `pinto compare` on two runs (prefix or `.pinto.json`): ARI, NMI, a Hungarian community matching with each pair's Jaccard, and A's communities that vanish, split or merge in B (partners hold ≥ `tau` of a community's cells); writes `{out}.compare.json` and `{out}.contingency.parquet`. With `paired: true`, two models' `run_predict` scores on the same held-out cells, tested over donors (`{out}.paired.json`) |
| `run_lra` | `pinto lra --from <run>` as a recorded job, or `pinto lra` on `data_files` with `coord_files` (`batch_files`, `knn_spatial`): `method` (contact-effect, coexpression-test, coexpression-scores), `out`, `lr_pairs`, `targets`, `species`, `seed`, `only`, `link_community` with `min_receivers`, `coord_column_names` (with data files), `shard` (`I/N`: only shard I of the pairs, to `{out}.lra.shard-I-of-N.cbor`, no table; each shard its own job, e.g. a Slurm array task, then `run_lra_merge`), `cluster_shards` (`N`: runs nothing; writes `{out}.lra.cluster.json`, a legume benchmark spec of the N shards and their merge, and replies with the legume-mcp `benchmark_plan`, `benchmark_start` and `benchmark_status` calls that run it on a cluster), `null_permutations` (`--null-permutations`, also writing `{out}.lra.null.parquet`, slot `lra.null`), `propensity_coefficients` (`--propensity-coefficients`, also writing `{out}.lra.propensity.parquet`), and for the link-community co-expression methods (coexpression-test, coexpression-scores) `n_permutations` and `min_gene_count`; writes `{out}.lra.parquet` and `{out}.lra.thresholds.parquet` (slots `lra.table` and `lra.thresholds` in the run's manifest; with `only`, `{out}.lra.only-<tag>.parquet` under `lra.subsets`, co-expression's lfdr fitted within the subset) and replies with how many pairs have an estimate by the estimator it names (`estimate`: `effect_outcome`, read first unless the reader chooses another; none above another) and those with its smallest p (percent change with its 95% CI, p) and, when the tissue has no power check yet, `run_lra_simulate` as the next call (with the same `lr_pairs`, `targets` and `species`); called again on a finished `out`, it reads the tables back, and refuses a call whose options differ from those the manifest records for them |
| `run_lra_link_communities` | `pinto lra link-communities` in the call: the run's link communities with their links and receivers, and `fitted`, whether `run_lra` with `link_community` fits each (`min_receivers`); writes nothing |
| `run_lra_merge` | `pinto lra merge` as a recorded job: `shards` (every `{out}.lra.shard-I-of-N.cbor` of one `run_lra` run with `shard`, in any order) and `out`; writes the tables a run without `shard` writes, its p-values and co-expression's local fdr over every pair, recorded in the run's manifest, and replies as `run_lra` does; called again on a finished `out`, it reads the tables back |
| `run_lra_simulate` | `pinto lra simulate --from <run>` as a recorded job, or on `data_files` with `coord_files` (`batch_files`, `knn_spatial`): `out`, `species`, `seed`; writes `{out}.lra-simulate.parquet` (slot `lra.simulate`) and replies with numbers only: per scenario its runs and the share with an estimate, and under an effect planted in groups each group's runs, mean estimate and mean truth by role; every run's estimates, SEs, p values and truths are in the tables. `one`, `set`, `pairs` and `null_pairs` run one scenario instead (`--one`, `--set`, `--pairs`, `--null-pairs`): the table with its `planted` label and p columns, then `{out}.lra-simulate.json`, nothing recorded in the manifest |
| `run_simulate` | `pinto sim new` as a recorded job: `scenario`, `set` (`key=value`, any parameter), `coords` with `coord_column_names`, `out`; the settings and coordinate files are checked before it starts, an existing `out` is refused, and the reply names the truth run `<out>/truth/truth.pinto.json` for `view_open` and `run_sim_score_by_set`, and lists the sections to fit as `fit.data` with `fit.coords` and the flags to read them as `fit.flags` ; it also gives the run's variance `shares` and a `shares_note` that spells them out (noise as the remainder, any share set but off) for the agent to relay |
| `run_sim_score_by_set` | `pinto sim score-by-set` in the call: `truth` (the simulation's truth run or folder), `labels` (runs or label tables), `level`, `label_column`; replies with the two tests as a table, one row per labelling and donor-specific domain, and as JSON; a labelling that cannot be scored is listed under `failed` and the rest are scored |
| `run_sim_score_by_pair` | `pinto sim score-by-pair` in the call: `truth`, `vectors` (runs at `level`, their propensity, cage's among them; or vector tables such as a spatial baseline's `cell_embedding`), `pairs`, `seed`, `knn`; replies with each set's AUROC as a table, one row per input and donor-specific domain, and every AUROC, AUPRC and prevalence as JSON; an input that cannot be scored is listed under `failed` and the rest are scored |
| `run_sim_baseline` | `pinto sim baseline` as a recorded job: `truth`, `method` (`pooled`, `harmony` or `per-donor`), `n_clusters`, `seed`, `out`; writes `<out>.tsv`, a cell/label table the reply names as `labels` for `run_sim_score_by_set` |
| `view_open` | opens a run; its cells, bounds, batches, levels, groups with their map colours, data files and lupin rounds |
| `view_map` | draws the map as a PNG with its state and legend; level, layer, focus, gene (source, clip), round and `show`, theme, edges, point size, box / fit / batch / center / zoom, width; settings stay until changed, and a call that fails changes nothing |
| `view_markers` | a group's top features, by fold over the other groups |
| `view_cell` | the cell under a pixel of the last map, at a world point, or by name: batch, group, strongest propensities, entropy |
| `view_lra` | the run's lra tables (the full one and `--only` subsets, `table`; or a table by its path, one merged elsewhere that the run's manifest does not record, read with the options its `pinto lra merge` kept beside it, else the run's) and their pairs: how many have an estimate and a list searched by `search` (genes), `sort`ed by p, effect or name, each with its percent change and p by `estimate` (dr, outcome or ipw); `pair` returns that pair's row and makes `view_map` draw it (senders, receivers exposed or not and receptor-competent or not; `show: exposure` the exposure itself; `response`, `if-unexposed`, `if-exposed` or `effect` each competent receiver's potential outcomes by `estimate`; `individual`, `individual-smoothed` or `individual-by-section` each responder's individual effect, the outcome model's whatever `estimate`) until a group layer, gene or `pair: ""` is asked for; `mark`, `unmark`, `mark_shown` and `clear_marks` keep a set of marked pairs, and `start` runs `pinto lra --only` on them (or on the selected pair) as a background job, as space, `M` and ctrl+r do in the terminal; settings stay until changed |
| `view_export` | writes the view as a PNG and/or a PDF figure (only `.png`/`.pdf`, replacing one only with `overwrite`), by running the `pinto view` command it returns; with `curve: true`, the selected lra pair's threshold-response curve; with `outcomes` (a `.tsv`), the drawn pair's potential outcomes per receiver |
| `notebook` | (from legume-mcp) an entry in the day's lab notebook |
| `job_status`, `job_wait`, `job_cancel` | (from legume-mcp) follow a `run_fit` (or `run_predict`, `run_lra`, `run_lra_simulate`, `run_lra_merge`, `run_simulate`, `run_sim_baseline`) in the background, or stop it |

Focus takes a level's communities (`C3` or `3`), and when a round is shown,
lupin's cluster ids (`K3` or `3`) or cell types.

#### Records

The server keeps the project's records, laid out after Noble's guide to
organizing computational biology projects [1] (see
[legume-mcp](https://crates.io/crates/legume-mcp)):

- `results/<YYYY-MM-DD>/runall.sh`: every step that wrote something, in order,
  with paths relative to the project. Each `run_fit` is its `pinto fit lc` (or
  `cage`, `dsvd`, a baseline's) command, each `run_lra` its `pinto lra` command, and each `view_export`
  its `pinto view --png/--pdf` command, so `bash results/<day>/runall.sh`
  makes the fits and figures again without the agent.
- `results/<YYYY-MM-DD>/notebook.md`: the agent's plan, observations and
  conclusions.
- `results/INDEX.tsv`: one row per output with a one-line summary.

`LEGUME_MCP_RECORDS=off` keeps none.

#### Watching

While an agent works, the server writes a live feed to
`$XDG_RUNTIME_DIR/legume-mcp/pinto-<pid>/` (`LEGUME_MCP_WATCH=off` writes
none), with its view after each change. Follow it in a viewer of your own:

```sh
pinto view --follow          # the newest `pinto mcp`; --follow PID for another
```

The map follows the agent's view as it changes, and the panel lists its last
calls. A change of your own (a key, a click, a zoom) pauses following, and `F`
follows again. Nothing goes back to the agent. The viewer is a session like any
other, so you can detach it and attach again later.

[1] W. S. Noble, "A quick guide to organizing computational biology projects",
PLoS Comput Biol 5(7): e1000424 (2009). doi:10.1371/journal.pcbi.1000424

## Input data

- **Expression:** `.h5` or `.zarr` via `data-beans`
  (`data-beans from-mtx … --backend hdf5 -o data.h5`). Convert an AnnData
  `.h5ad` first with `data-beans from-h5ad` and pass the result: pinto no
  longer converts one on the fly, though a `{base}.db.zarr` an earlier
  version cached beside it is still used, so delete a stale cache.
- **Coordinates:** CSV/TSV/parquet (Visium / Xenium column names recognized).
- **Batch (optional):** `-b labels.txt`.

## License

MIT
