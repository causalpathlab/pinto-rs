//! Ligand-receptor analysis, `pinto lra`: the contact effect
//! ([`ligand_effect`], the default method) and, below, the co-expression
//! test per link community (`--method coexpression-test`).
//!
//! The co-expression test reads a `pinto fit lc` run's edge→community
//! assignments and a directional ligand→receptor list, and tests whether
//! each pair's ligand and receptor are active together along the contacts
//! of each link community: pseudobulk samples of (batch × propensity bin),
//! a weighted covariance per (batch, community, pair), and a null that
//! permutes the ligand's samples within propensity-stratified buckets.
//! [`fit`] has the design in full, [`orientation`] why the test is
//! symmetric in the pair.
//!
//! ## Statistical justification
//!
//! Pseudobulk-then-test follows the SC-DE consensus that cell-level
//! inference inflates type-I error (Squair 2021 *Nat Commun* 12:5692;
//! Crowell 2020 *Nat Commun* 11:6077; muscat). Stratified permutation is
//! a textbook restricted-exchangeability null (Good 2005 *Permutation
//! Tests*; Pesarin & Salmaso 2010 *Permutation Tests for Complex Data*).
//! Stratifying samples by a coarse expression-propensity binary code is
//! structurally similar to propensity-score stratification in observational
//! causal inference (Rosenbaum & Rubin 1983 *Biometrika* 70:41–55; with
//! the over-conditioning caveat in Rosenbaum 1984 *J R Stat Soc A*
//! 147:656–666 — mitigated here by random projection over all genes vs
//! the few-hundred LR genes in the test, plus masking to broad-stroke top
//! bits). The propensity codes themselves are sign-random-projection LSH
//! on SVD axes (Charikar 2002 *STOC '02*). The motivation is that
//! cell-label permutation nulls in the standard CCC stack (CellChat,
//! CellPhoneDB, Squidpy, NicheNet, LIANA, COMMOT) pick up
//! cell-type-marginal correlations as significant L→R coupling — see
//! Dimitrov 2022 *Nat Commun* 13:3224 for the field benchmark.

pub mod args;
pub mod edge_scores;
pub mod fit;
pub mod input;
pub mod io;
pub mod ligand_effect;
pub mod orientation;
pub mod outputs;

#[cfg(test)]
mod tests;

pub use args::{LraSimulateArgs, SrtLrActivityArgs};
pub use fit::{fit_lra_simulate, fit_srt_lr_activity};

/// Whether a contact-effect `pinto lra` estimates through each link
/// community as well as on the whole tissue: by default when its `--from` run
/// `records` a link-community table, unless the call asks for `one_scope`
/// (`--marginal-only`, `--link-community`, `--shard` or `--only`). The
/// command line and MCP decide by this alike.
pub fn stratifies_by_default(records: bool, one_scope: bool) -> bool {
    records && !one_scope
}

/// What `pinto lra --method {method} -o {out}` writes (with `--only`
/// `only`, when not empty), its table first: the names its writers write
/// and the MCP reply reads.
pub fn lra_outputs(
    method: args::LraMethod,
    out: &str,
    only: &[Box<str>],
) -> Vec<std::path::PathBuf> {
    lra_outputs_of_link_community(method, out, only, None)
}

/// [`lra_outputs`] of a `--link-community` run (`None` for the marginal run).
pub fn lra_outputs_of_link_community(
    method: args::LraMethod,
    out: &str,
    only: &[Box<str>],
    link_community: Option<i64>,
) -> Vec<std::path::PathBuf> {
    use args::LraMethod::*;
    match method {
        ContactEffect => {
            let (table, curve) = ligand_effect::link_community_scope::table_and_thresholds_paths(
                out,
                only,
                link_community,
            );
            vec![table.into(), curve.into()]
        }
        CoexpressionTest => vec![
            format!("{out}.lr_activity.parquet").into(),
            format!("{out}.lr_activity.json").into(),
        ],
        CoexpressionScores => vec![format!("{out}.lr_scores.parquet").into()],
    }
}

/// `pinto lra --from {from}` with `method` and `options` (`--out` when
/// given, else beside the run), each choice that is not lra's default,
/// then `--only only` when not empty: the one command line `run_lra` and
/// the viewer start.
#[cfg(feature = "view")]
impl crate::util::metadata::LraOptions {
    pub fn argv(
        &self,
        from: Option<&str>,
        out: Option<&str>,
        method: args::LraMethod,
        only: &[String],
    ) -> Vec<String> {
        use crate::tui::flag_value;
        let mut argv: Vec<String> = vec!["lra".into()];
        if let Some(from) = from {
            argv.push(flag_value("--from", from));
        }
        if let Some(o) = out {
            argv.push(flag_value("--out", o));
        }
        if let Some(k) = self.null_permutations {
            argv.push(flag_value("--null-permutations", k));
        }
        if self.propensity_coefficients {
            argv.push("--propensity-coefficients".into());
        }
        let field = self.field_methods.as_ref();
        if field.is_some_and(|f| !f.spatialdm_single_cell) {
            argv.push("--spatialdm-spots".into());
        }
        // each value in its flag's word, so a negative one reaches lra's check
        let mut flag = |name: &str, value: String| argv.push(flag_value(name, value));
        if method != args::LraMethod::default() {
            flag("--method", crate::util::cli::value_name(&method));
        }
        if let Some(p) = &self.lr_pairs {
            flag("--lr-pairs", p.clone());
        }
        if !self.targets.is_empty() {
            flag("--targets", self.targets.join(","));
        }
        if let Some(c) = &self.cell_types {
            flag("--cell-types", c.clone());
        }
        if let Some(r) = &self.region {
            flag("--region", r.clone());
        }
        let d = Self::default();
        if self.region_jackknife != d.region_jackknife {
            flag("--region-jackknife", self.region_jackknife.clone());
        }
        if self.abf_prior_scale != d.abf_prior_scale {
            flag("--abf-prior-scale", self.abf_prior_scale.to_string());
        }
        if self.curve_quantiles != d.curve_quantiles {
            let qs: Vec<String> = self.curve_quantiles.iter().map(f64::to_string).collect();
            flag("--curve-quantiles", qs.join(","));
        }
        if self.tile_width != d.tile_width {
            flag("--tile-width", self.tile_width.to_string());
        }
        if self.species != d.species {
            flag("--species", self.species.clone());
        }
        if self.seed != d.seed {
            flag("--seed", self.seed.to_string());
        }
        if let Some(k) = self.link_community {
            flag("--link-community", k.to_string());
        }
        if let Some(l) = field.and_then(|f| f.spatialdm_l_given) {
            flag("--spatialdm-l", l.to_string());
        }
        if let Some(c) = field.and_then(|f| f.spatialdm_categories.clone()) {
            flag("--spatialdm-categories", c);
        }
        // the forms the table holds, so a rerun's columns are its own
        if let Some(f) =
            field.filter(|f| f.read != ligand_effect::field_methods::FieldMethodsRead::default())
        {
            flag("--field-methods-read", f.read.names().join(","));
        }
        if !only.is_empty() {
            flag("--only", only.join(","));
        }
        argv
    }
}

/// `path` as every lra method records it in the `--from` run's manifest:
/// absolute, so it reads the same from the manifest's directory and from
/// wherever lra ran, and the final path of one staged under
/// `--atomic-outputs`, which is what the manifest holds once the run is in
/// place.
pub fn recorded(path: &std::path::Path) -> String {
    crate::util::paths::shown_path(&crate::util::staging::final_path(path))
}

/// `pinto lra --help`: the three methods, the reference, what is reported.
pub fn lra_long_about() -> String {
    "Ligand-receptor analysis on spatial contacts.\n\
         \n\
         Reads a prior run (--from run.pinto.json: lc, cage, dsvd, ...) or data\n\
         files with coordinates (--coord), and asks per ligand-receptor pair:\n\
         \n\
         \x20 --method contact-effect (default)\n\
         \x20   Do cells touching ligand-carrying neighbours change their response\n\
         \x20   program, compared with similar cells that do not? Adjusted for\n\
         \x20   region, section, cell identity, neighbour make-up, depth and\n\
         \x20   segmentation bleed, with a negative control. Writes {out}.lra.parquet.\n\
         \x20 --method coexpression-test\n\
         \x20   Permutation test of ligand-receptor co-expression within each link\n\
         \x20   community (needs an lc run and --lr-pairs).\n\
         \x20   Writes {out}.lr_activity.parquet and .json.\n\
         \x20 --method coexpression-scores\n\
         \x20   Descriptive co-expression log odds per batch and link community, no\n\
         \x20   test (needs an lc run and --lr-pairs). Writes {out}.lr_scores.parquet.\n\
         \n\
         Reference: contact-effect uses LIANA+ consensus pairs and receptor ->\n\
         signalling -> TF -> target programs (OmniPath, CollecTRI), downloaded\n\
         once into a cache and reused. --lr-pairs and --targets add to it.\n\
         PINTO_REFERENCE_DIR=<dir> moves the cache, PINTO_OFFLINE=1 never\n\
         downloads, PINTO_REFERENCE_REFRESH=1 rebuilds it.\n\
         \n\
         Nothing is judged: each pair's effect, its effect in receptor-negative\n\
         receivers and their contrast are reported with SE, df and p (the effect's\n\
         and the contrast's SE from a tile jackknife, the receptor-negative\n\
         effect's clustered). Every contact-effect table line also carries the\n\
         field methods on its stratum's cells, none needing an lc run, each its\n\
         published tool's algorithm at its defaults. As published\n\
         (--field-methods-read receptor) they read the ligand and receptor,\n\
         never the response, and adjust for nothing:\n\
         \x20 cellphonedb_score, _p   CellPhoneDB 5: mean of the two cluster means,\n\
         \x20   permutation p over 1000 label shuffles (can be 0), clusters the cell\n\
         \x20   types. A sender type -> receiver type line is CellPhoneDB's own result;\n\
         \x20   any other line reports its type pair of smallest p, uncorrected\n\
         \x20   (pinto's reduction, not a calibrated p for the line).\n\
         \x20 spatialdm_moran_i, _p   SpatialDM 0.3.1: global bivariate Moran's I,\n\
         \x20   z-score p (kernel and l: --spatialdm-l, --spatialdm-categories).\n\
         \x20 niches_contact_score    NICHES 1.2 neighbourhood-to-cell value, averaged\n\
         \x20   over the line's receivers (pinto's average); NICHES has no p.\n\
         \x20 coexpression_log_odds, _se, _p   pinto's own: Jeffreys log odds of\n\
         \x20   ligand and receptor detected across contacts, tile-clustered SE, and\n\
         \x20   its local fdr (coexpression_lfdr).\n\
         By default (--field-methods-read response) each reads the receivers'\n\
         response program in the receptor's place instead, an adapted method\n\
         in its own columns, _resp after the method: cellphonedb_resp_score, ...,\n\
         coexpression_resp_lfdr, on the receivers lra reads (those that can\n\
         respond) and the cells in contact with them. CellPhoneDB, SpatialDM\n\
         and co-expression read the response shifted by its least value on\n\
         those cells, detected above its median over the receivers; NICHES\n\
         reads it as it is. It\n\
         tests ligand\n\
         in contact with the program, which composition confounding produces too.\n\
         _se and _df are NaN by definition for the first three. The manifest\n\
         records their settings (field_methods); a table without that record\n\
         predates these methods. They are not --method coexpression-test or\n\
         coexpression-scores, which need an lc run.\n\
         `warnings` names each estimator without an estimate and why.\n\
         Check what this tissue can detect with `pinto lra simulate`.\n\
         \n\
         Example:\n\
         \x20 pinto lra --from out/run1.pinto.json\n\
         \x20 pinto lra data.zarr --coord cells.csv -o out/lra"
        .to_string()
}

/// `pinto lra simulate --help`.
pub fn lra_simulate_long_about() -> String {
    "Power and calibration check: can this tissue detect ligand effects of a\n\
     given size, and does the analysis stay honest under confounding?\n\
     \n\
     Keeps the real tissue (coordinates, contacts, cell identity, depth) and\n\
     plants ligand effects of known size on a few abundant pairs, with and\n\
     without hidden spatial confounders. Then runs the contact-effect\n\
     analysis and reports, per scenario, how often it finds a planted effect\n\
     (power), how often it calls one where none was planted (type I error),\n\
     its bias and its interval coverage, beside the unadjusted difference.\n\
     \n\
     Writes {out}.lra-simulate.parquet and prints the summary; `pinto lra`\n\
     on the same run then notes the check.\n\
     \n\
     A sweep runs one scenario per call instead (--set KEY=VALUE, --pairs,\n\
     --null-pairs or --one): planted and null pairs in one table, scored\n\
     by AUROC and AUPRC, and a sidecar {out}.lra-simulate.json written last.\n\
     \n\
     Examples:\n\
     \x20 pinto lra simulate --from out/run1.pinto.json\n\
     \x20 pinto lra simulate --from out/run1.pinto.json -o sweep/p1 --set effect_pve=0.02"
        .to_string()
}
