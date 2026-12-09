//! The accepted field methods for a ligand–receptor pair, estimated on the
//! same stratum as lra's own estimators and written to the same table line.
//!
//! Terms, used in these senses only:
//! - **cell**: one segmented cell (or spot) of the tissue;
//! - **receiver**: a cell whose response program is modelled;
//! - **sender**: a cell in contact with a receiver;
//! - **stratum** ([`Stratum`]): the receivers one estimate is made on, and
//!   the contacts their exposure is read through: the whole tissue, a
//!   section, a region, a link community, a receiver cell type, or a sender
//!   type → receiver type pair;
//! - **table line**: one ligand–receptor pair on one stratum, holding every
//!   method's [`MethodResult`].
//!
//! Each method is its published tool's algorithm at the tool's defaults,
//! checked against the tool on a fixture (`tests/field_methods_reference`):
//! its score to floating point, its p within its permutations' noise.
//! What pinto adds is stated as its own. [`FIELD_METHODS_VERSION`] is
//! recorded in the manifest; a table without it predates these methods.
//!
//! None adjusts for a confounder. As published, none reads the receiver's
//! response: each scores the co-expression or co-location of ligand and
//! receptor, with a one-sided p (more than chance). Each is also run on
//! the receiver's response in the receptor's place
//! (`--field-methods-read response`, [`FieldMethodsRead`]): an adapted
//! method, the published statistic on lra's response (CellPhoneDB-style
//! score on the target program, and so on), written to its own columns
//! (`cellphonedb_resp_score`, ...). It tests whether the ligand in contact
//! goes with the receivers' program, which a confounder such as cell-type
//! composition produces as well ([`Reading::response`]). Each reads the stratum's
//! **cells** ([`cells_of`]), its receivers and the senders in contact with
//! them (every cell for the whole tissue), as its whole input; the
//! response form reads the receivers that can respond (lra's competent
//! ones, [`field_method_forms`]) and their senders, the population lra's
//! estimators read. The input is the
//! ligand's and the receptor's counts (a complex its subunits) as
//! `log1p(x / sf)`, `sf` a cell's depth over the median depth (scanpy's
//! `normalize_total` then `log1p`, the input CellPhoneDB's and SpatialDM's
//! tutorials use).
//!
//! - **CellPhoneDB** ([`cellphonedb`]; Efremova et al. 2020, its version
//!   5 statistical analysis): per ordered sender cluster → receiver
//!   cluster pair, the mean `(m_L(A) + m_R(B)) / 2`, tested where each is
//!   detected in more than 10% of its cluster, its p the share of 1000
//!   shuffles of the cell-type labels whose mean exceeds the real one.
//!   Clusters are the run's cell types, `unassigned` among them; none
//!   without cell types. A sender type → receiver type stratum reads its
//!   own pair, CellPhoneDB's result exactly. Any other stratum reads every
//!   pair it holds and reports the smallest p (the larger mean among equal
//!   p), uncorrected: pinto's reduction to one number per line, not a
//!   calibrated p for the line ([`cellphonedb_celltype_test`]).
//! - **SpatialDM** ([`spatialdm`]; Li et al. 2023, version 0.3.1's global
//!   test, `method='z-score'`): the global bivariate Moran's I over a
//!   radial basis kernel, its kernel chosen by the pair's CellChatDB
//!   category ([`FieldMethodSetup`]), its p the normal tail of `I / σ`.
//! - **NICHES** ([`niches`]; Raredon et al. 2022, version 1.2's
//!   neighbourhood-to-cell signalling): each receiver's receptor times the
//!   mean ligand over its mutual nearest neighbours and itself. NICHES
//!   gives a value per cell and no test; the line's score is pinto's mean
//!   over the stratum's receivers, its p NaN.
//! - **Co-expression log odds** ([`coexpression`]), pinto's own: the
//!   Jeffreys log odds of ligand detected in the sender and receptor
//!   detected in the receiver over the stratum's contacts, its SE
//!   tile-clustered as every lra SE is, its p on t.

pub mod cellphonedb;
mod nearest;
pub mod niches;
pub mod spatialdm;

use super::contacts::Contacts;
use super::inference::{deletion_shift, t_upper_p, tile_deletion_sd, upper_normal_p, Estimate};
use super::tissue::Tissue;
use crate::lr_activity::edge_scores::jeffreys_log_odds;
use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// A stratum, what every method of a table line is estimated on: its
/// receivers' rows (`receiver_rows`; every cell for the whole tissue), the
/// contacts their exposure is summed over
/// (`exposure_contacts`: the tissue's, or a link community's or cell-type
/// stratum's own), and for a cell-type stratum its (sender, receiver) type
/// codes, the sender `None` for any.
#[derive(Clone, Copy)]
pub struct Stratum<'a> {
    pub exposure_contacts: &'a Contacts,
    pub receiver_rows: &'a [u32],
    pub sender_receiver_type_pair: Option<(Option<u32>, u32)>,
}

/// What a cell is to a stratum ([`Stratum::roles`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CellRole {
    Outside,
    /// In contact with one of the stratum's receivers, not one itself.
    Sender,
    Receiver,
}

impl CellRole {
    /// The role's name in `--export`'s `members.tsv`; `None` outside.
    pub fn name(self) -> Option<&'static str> {
        match self {
            CellRole::Receiver => Some("receiver"),
            CellRole::Sender => Some("sender"),
            CellRole::Outside => None,
        }
    }
}

impl<'a> Stratum<'a> {
    /// Each of the tissue's `n` cells' role in the stratum: one of its
    /// receivers, a sender in contact with one through the exposure contacts,
    /// or outside it. One pass over the receivers' contacts.
    pub fn roles(&self, n: usize) -> Vec<CellRole> {
        let mut roles = vec![CellRole::Outside; n];
        for &r in self.receiver_rows {
            for &s in &self.exposure_contacts.adj[r as usize] {
                roles[s as usize] = CellRole::Sender;
            }
        }
        for &r in self.receiver_rows {
            roles[r as usize] = CellRole::Receiver;
        }
        roles
    }

    /// The same stratum with `responding` (a subset of its receivers) its
    /// receivers: what the response form reads ([`field_method_forms`]).
    pub fn responders(&self, responding: &'a [u32]) -> Self {
        Self {
            receiver_rows: responding,
            ..*self
        }
    }
}

/// The stratum's cells, those `roles` places in it, in row order: its
/// receivers and the senders in contact with them (every cell for the whole
/// tissue). The field methods' nulls move labels and ligand among these
/// cells alone.
pub(super) fn cells_of(roles: &[CellRole]) -> Vec<usize> {
    (roles.iter().enumerate())
        .filter(|(_, &role)| role != CellRole::Outside)
        .map(|(i, _)| i)
        .collect()
}

/// One method's result on one stratum: its statistic, its standard error and
/// that error's degrees of freedom where the method has them (NaN where
/// not: a method tested against its own null has no sampling SE), and its
/// p value (NaN for a method without a test).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct MethodResult {
    pub statistic: f64,
    pub standard_error: f64,
    pub degrees_of_freedom: f64,
    pub p_value: f64,
}

/// An lra estimator's result: its estimate, its SE and df, and its two-sided
/// p on the t reference ([`Estimate::p`]).
impl From<Estimate> for MethodResult {
    fn from(e: Estimate) -> Self {
        Self {
            statistic: e.theta,
            standard_error: e.se,
            degrees_of_freedom: e.df,
            p_value: e.p(),
        }
    }
}

impl MethodResult {
    pub const NONE: Self = Self {
        statistic: f64::NAN,
        standard_error: f64::NAN,
        degrees_of_freedom: f64::NAN,
        p_value: f64::NAN,
    };

    /// A statistic with its p and no SE: a method tested against its own
    /// null (CellPhoneDB's shuffles, SpatialDM's z) has no sampling SE, so
    /// its SE and df are NaN by definition.
    fn statistic_and_p(statistic: f64, p_value: f64) -> Self {
        Self {
            statistic,
            p_value,
            ..Self::NONE
        }
    }
}

/// A complex's subunits' counts on every row, `None` for a single gene.
#[derive(Clone, Copy, Default)]
pub struct SubunitCounts<'a> {
    pub ligand: Option<&'a [Vec<f64>]>,
    pub receptor: Option<&'a [Vec<f64>]>,
}

/// One pair's ligand and receptor as the field methods read them, once per
/// pair: depth-normalized `log1p(x / sf)` per cell (positive exactly where
/// the gene is detected), a complex at its scarcest subunit, and a complex's
/// subunits each.
pub struct PairExpression {
    pub ligand: Vec<f64>,
    pub receptor: Vec<f64>,
    ligand_parts: Option<Vec<Vec<f64>>>,
    receptor_parts: Option<Vec<Vec<f64>>>,
}

impl PairExpression {
    /// From the pair's counts per row (a complex's scarcest subunit's) and,
    /// for a complex, each subunit's.
    pub fn new(
        tissue: &Tissue,
        (ligand_counts, receptor_counts): (&[f64], &[f64]),
        subunits: SubunitCounts<'_>,
    ) -> Self {
        let sf = &tissue.size_factor;
        let log1p =
            |x: &[f64]| -> Vec<f64> { x.iter().zip(sf).map(|(c, s)| (c / s).ln_1p()).collect() };
        let parts = |p: Option<&[Vec<f64>]>| p.map(|p| p.iter().map(|x| log1p(x)).collect());
        Self {
            ligand: log1p(ligand_counts),
            receptor: log1p(receptor_counts),
            ligand_parts: parts(subunits.ligand),
            receptor_parts: parts(subunits.receptor),
        }
    }

    /// The expression as the methods read it.
    pub fn view(&self) -> PairView<'_> {
        PairView {
            ligand: &self.ligand,
            receptor: &self.receptor,
            ligand_parts: self.ligand_parts.as_deref(),
            receptor_parts: self.receptor_parts.as_deref(),
        }
    }

    /// The ligand's subunits (itself for a single gene).
    pub fn ligand_subunits(&self) -> Vec<&[f64]> {
        self.view().ligand_subunits()
    }

    /// The receptor's subunits (itself for a single gene).
    pub fn receptor_subunits(&self) -> Vec<&[f64]> {
        self.view().receptor_subunits()
    }
}

/// One pair's expression as a method reads it, borrowed: the ligand and
/// the receiving side (the receptor, or the response in its place), each
/// a value per row and, for a complex, its subunits'.
#[derive(Clone, Copy)]
pub struct PairView<'e> {
    ligand: &'e [f64],
    receptor: &'e [f64],
    ligand_parts: Option<&'e [Vec<f64>]>,
    receptor_parts: Option<&'e [Vec<f64>]>,
}

impl<'e> PairView<'e> {
    /// The same ligand, `y` (a value per row) the receiving side.
    pub fn receiving(self, y: &'e [f64]) -> Self {
        Self {
            receptor: y,
            receptor_parts: None,
            ..self
        }
    }

    fn ligand_subunits(&self) -> Vec<&'e [f64]> {
        subunits(self.ligand, self.ligand_parts)
    }

    fn receptor_subunits(&self) -> Vec<&'e [f64]> {
        subunits(self.receptor, self.receptor_parts)
    }
}

fn subunits<'a>(whole: &'a [f64], parts: Option<&'a [Vec<f64>]>) -> Vec<&'a [f64]> {
    match parts {
        Some(p) => p.iter().map(Vec::as_slice).collect(),
        None => vec![whole],
    }
}

/// What the field methods read on the receiving side
/// (`--field-methods-read`): the receptor, as their published tools do,
/// and the receiver's response in its place, which makes each an adapted
/// method; at least one of them.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldMethodsRead {
    pub response: bool,
    pub receptor: bool,
}

impl FieldMethodsRead {
    /// The forms `forms` names.
    pub fn of(forms: &[FieldMethodsForm]) -> Self {
        Self {
            response: forms.contains(&FieldMethodsForm::Response),
            receptor: forms.contains(&FieldMethodsForm::Receptor),
        }
    }

    /// Whether `form` is read.
    pub fn reads(self, form: FieldMethodsForm) -> bool {
        match form {
            FieldMethodsForm::Response => self.response,
            FieldMethodsForm::Receptor => self.receptor,
        }
    }

    /// The forms read, in [`FieldMethodsForm::ALL`]'s order.
    pub fn forms(self) -> impl Iterator<Item = FieldMethodsForm> {
        FieldMethodsForm::ALL
            .into_iter()
            .filter(move |&f| self.reads(f))
    }

    /// The default: the response alone.
    pub const RESPONSE: Self = Self {
        response: true,
        receptor: false,
    };
    /// The published methods alone: what a table before the response form
    /// was read with.
    pub const RECEPTOR: Self = Self {
        response: false,
        receptor: true,
    };
    pub const BOTH: Self = Self {
        response: true,
        receptor: true,
    };

    /// The forms read, as `--field-methods-read` names them.
    pub fn names(self) -> Vec<String> {
        self.forms()
            .map(|f| crate::util::cli::value_name(&f))
            .collect()
    }
}

/// One form of the field methods, as `--field-methods-read` names it.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldMethodsForm {
    /// The receiver's response in the receptor's place: adapted methods.
    Response,
    /// The receptor: the methods as published.
    Receptor,
}

impl FieldMethodsForm {
    /// Every form, the default first.
    pub const ALL: [Self; 2] = [Self::Response, Self::Receptor];

    /// The prefix of `method`'s columns in this form: the method's name
    /// (`cellphonedb`) as published, `_resp` after it (`cellphonedb_resp`)
    /// for the response form.
    pub fn method(self, method: &str) -> String {
        match self {
            Self::Receptor => method.into(),
            Self::Response => format!("{method}_resp"),
        }
    }

    /// A field method's column as this form names it ([`Self::method`],
    /// [`response_column`]).
    pub fn column(self, published: &str) -> String {
        match self {
            Self::Receptor => published.into(),
            Self::Response => response_column(published),
        }
    }
}

impl Default for FieldMethodsRead {
    fn default() -> Self {
        Self::RESPONSE
    }
}

/// How the response form reads the response on a stratum: CellPhoneDB,
/// SpatialDM and co-expression read `y - floor`, detected (CellPhoneDB's
/// share, co-expression's table) where it is above `detected_above`;
/// NICHES reads `y`. The receptor form reads the receptor as it is,
/// detected above 0 ([`Reading::RECEPTOR`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub floor: f64,
    pub detected_above: f64,
}

impl Reading {
    pub const RECEPTOR: Self = Self {
        floor: 0.0,
        detected_above: 0.0,
    };

    /// The response `y` (signed, never undetected) on a stratum whose
    /// cells are `cells` and receivers `receivers`: shifted by its least
    /// value over the cells, so CellPhoneDB's means and SpatialDM's sums
    /// are of non-negative values (SpatialDM's I is unchanged by the shift,
    /// CellPhoneDB's p too), and detected above the receivers' median of
    /// the shifted values, so every stratum's receivers split into high and
    /// low halves; NaN without receivers, nothing read. So about half the
    /// receivers count as detected by construction: on a stratum of one
    /// receiver type CellPhoneDB's 10% rule always passes the receiving
    /// side, and co-expression's receiving margin is near one half.
    pub fn response(y: &[f64], cells: &[usize], receivers: &[u32]) -> Self {
        let floor = cells.iter().map(|&i| y[i]).fold(f64::INFINITY, f64::min);
        let mut shifted: Vec<f64> = receivers.iter().map(|&j| y[j as usize] - floor).collect();
        match crate::util::common::median(&mut shifted) {
            Some(detected_above) => Self {
                floor,
                detected_above,
            },
            None => Self {
                floor: f64::NAN,
                detected_above: f64::NAN,
            },
        }
    }
}

/// How one method's result is read off the results.
pub type Pick = fn(&FieldMethodResults) -> MethodResult;

/// Each field method as the tables write it: its name (its columns'
/// prefix: `{name}_se`, `{name}_df`, `{name}_p`), its statistic's column,
/// and its result.
pub const METHOD_COLUMNS: [(&str, &str, Pick); 4] = [
    ("cellphonedb", "cellphonedb_score", |f| {
        f.cellphonedb_celltype_test
    }),
    ("spatialdm", "spatialdm_moran_i", |f| {
        f.spatialdm_bivariate_moran
    }),
    ("niches", "niches_contact_score", |f| f.niches_contact_score),
    ("coexpression", "coexpression_log_odds", |f| {
        f.coexpression_log_odds
    }),
];

/// A field method's column (`cellphonedb_score`, `cellphonedb_p`,
/// `coexpression_lfdr`, ...) as its response form names it: `_resp` after
/// the method's name (`cellphonedb_resp_score`, `cellphonedb_resp_p`,
/// `coexpression_resp_lfdr`). Any other column as it is.
pub fn response_column(column: &str) -> String {
    (METHOD_COLUMNS.iter())
        .find_map(|(method, ..)| {
            let rest = column.strip_prefix(method)?;
            (rest.starts_with('_')).then(|| FieldMethodsForm::Response.method(method) + rest)
        })
        .unwrap_or_else(|| column.into())
}

/// The field methods' results on one stratum ([`field_method_results`]).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct FieldMethodResults {
    /// CellPhoneDB (`cellphonedb_*`, [`cellphonedb_celltype_test`]): the
    /// mean and permutation p of the stratum's own cluster pair, or of its
    /// pair of smallest p; SE and df NaN by definition.
    pub cellphonedb_celltype_test: MethodResult,
    /// Cluster pairs CellPhoneDB tested (passed its detection rule).
    pub cellphonedb_type_pairs_tested: usize,
    /// SpatialDM's global bivariate Moran's I and its z-score p
    /// ([`spatialdm_global`]); SE and df NaN by definition.
    pub spatialdm_bivariate_moran: MethodResult,
    /// NICHES's neighbourhood-to-cell value, its mean over the stratum's
    /// receivers ([`niches_neighborhood_to_cell`]); p, SE and df NaN, NICHES
    /// having no test.
    pub niches_contact_score: MethodResult,
    /// pinto's Jeffreys co-expression log odds, with its tile-clustered SE
    /// and df.
    pub coexpression_log_odds: MethodResult,
}

impl FieldMethodResults {
    /// No method read: a null draw's line, which the null table does not
    /// hold them on ([`super::estimate::LinesFor::NullDraw`]), or a line
    /// built by hand in a test.
    pub const NONE: Self = Self {
        cellphonedb_celltype_test: MethodResult::NONE,
        cellphonedb_type_pairs_tested: 0,
        spatialdm_bivariate_moran: MethodResult::NONE,
        niches_contact_score: MethodResult::NONE,
        coexpression_log_odds: MethodResult::NONE,
    };
}

/// Every field method on one pair's `expression`, read on `stratum` with
/// the cell types `labels`, in each form asked: as published, on the
/// receptor (`receptor`), over the stratum's receivers and their senders;
/// and adapted (`response`, `Some`), on the receivers' response `y` (a
/// value per row) in the receptor's place, over the stratum's receivers
/// that can respond, `responding` (lra's competent ones, a subset of the
/// stratum's), and their senders, read there as [`Reading::response`]
/// says; each `NONE` where not asked. So the adapted methods read the
/// population lra's estimators read: the receivers that cannot respond
/// would only dilute a response. Those in contact with one that can stay
/// as its senders, their ligand part of its exposure: NICHES and
/// co-expression read the receiving side at the receivers alone, but
/// CellPhoneDB (by cluster) and SpatialDM (symmetric) read both sides at
/// every cell they are given, so these senders' response enters them, as
/// a sender's receptor does in the published form. Each form at the cost
/// of its cells and contacts.
pub fn field_method_forms(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    expression: &PairExpression,
    (receptor, response): (bool, Option<ResponseRead<'_, '_>>),
    pair: &PairMethodInputs<'_>,
) -> (FieldMethodResults, FieldMethodResults) {
    let view = expression.view();
    let (mut published, mut adapted) = (FieldMethodResults::NONE, FieldMethodResults::NONE);
    for read in FormRead::each(tissue, stratum, (receptor, response)) {
        match (read.form, response) {
            (FieldMethodsForm::Receptor, _) => {
                published = read.methods(tissue, (view, view), pair);
            }
            // with no receiver able to respond there is nothing to read
            (FieldMethodsForm::Response, Some((y, _))) if !read.cells.is_empty() => {
                let shifted: Vec<f64> = y.iter().map(|x| x - read.reading.floor).collect();
                let values = (view.receiving(&shifted), view.receiving(y));
                adapted = read.methods(tissue, values, pair);
            }
            (FieldMethodsForm::Response, _) => {}
        }
    }
    (published, adapted)
}

/// What the response form reads: the receivers' response (a value per
/// row) and the stratum's receivers that can respond ([`field_method_forms`]).
pub type ResponseRead<'y, 'r> = (&'y [f64], &'r [u32]);

/// What one form of the field methods reads on a stratum: the stratum it
/// reads (the responders' for the response form), its cells' roles there
/// and the cells themselves ([`Stratum::roles`], [`cells_of`]), how the
/// receiving side is read on them, and whether they are the stratum's own
/// cells, which every pair reads (else one receptor's responders').
struct FormRead<'s> {
    form: FieldMethodsForm,
    stratum: Stratum<'s>,
    roles: Vec<CellRole>,
    cells: Vec<usize>,
    reading: Reading,
    own: bool,
}

impl<'s> FormRead<'s> {
    /// Each form asked, in [`FieldMethodsForm::ALL`]'s order: the receptor
    /// form on `stratum` (`receptor`), and the response form on its
    /// receivers that can respond, reading the response `y` there
    /// (`response`, `(y, responding)`; [`field_method_forms`]).
    fn each(
        tissue: &Tissue,
        stratum: &Stratum<'s>,
        (receptor, response): (bool, Option<ResponseRead<'_, 's>>),
    ) -> Vec<Self> {
        let on = |form, read: Stratum<'s>| {
            let roles = read.roles(tissue.n());
            let cells = cells_of(&roles);
            Self {
                form,
                own: read.receiver_rows.len() == stratum.receiver_rows.len(),
                stratum: read,
                roles,
                cells,
                reading: Reading::RECEPTOR,
            }
        };
        let response = response.map(|(y, responding)| {
            let read = on(FieldMethodsForm::Response, stratum.responders(responding));
            let reading = Reading::response(y, &read.cells, responding);
            Self { reading, ..read }
        });
        let receptor = receptor.then(|| on(FieldMethodsForm::Receptor, *stratum));
        response.into_iter().chain(receptor).collect()
    }

    /// Every field method on these cells, reading `values` (CellPhoneDB,
    /// SpatialDM and co-expression, the receiving side detected above the
    /// reading's threshold) and `raw` (NICHES), the geometry kept as
    /// [`FieldMethodSetup::geometry`] says for cells the stratum's own or
    /// not.
    fn methods(
        &self,
        tissue: &Tissue,
        (values, raw): (PairView<'_>, PairView<'_>),
        pair: &PairMethodInputs<'_>,
    ) -> FieldMethodResults {
        let (setup, stratum, cells) = (&tissue.field_methods, &self.stratum, &self.cells);
        let geometry = setup.geometry(tissue, cells, self.own);
        let detected_above = self.reading.detected_above;
        let (cellphonedb_celltype_test, cellphonedb_type_pairs_tested) = cellphonedb_celltype_test(
            pair.labels.as_ref(),
            stratum,
            cells,
            (values, detected_above),
            pair.seed,
        );
        FieldMethodResults {
            cellphonedb_celltype_test,
            cellphonedb_type_pairs_tested,
            spatialdm_bivariate_moran: spatialdm_global(
                setup,
                (&geometry, cells),
                pair.kernel,
                values,
            ),
            niches_contact_score: niches_neighborhood_to_cell((&geometry, cells), &self.roles, raw),
            coexpression_log_odds: coexpression(tissue, stratum, (values, detected_above)),
        }
    }
}

/// What the field methods read on one stratum of one pair: what
/// `lra simulate --export` writes for the published tools to be run on.
pub struct StratumInputs<'a> {
    /// Each form the run reads, with the cells its methods read (rows of
    /// the tissue, in order), each with its role ([`cells_of`]): the
    /// stratum's for the receptor form, its responders' for the response
    /// form ([`field_method_forms`]).
    pub members: Vec<(FieldMethodsForm, Vec<(usize, CellRole)>)>,
    /// A cell-type stratum's (sender, receiver) type codes, the sender
    /// `None` for any; what CellPhoneDB's cluster pairs are read for.
    pub sender_receiver_type_pair: Option<(Option<u32>, u32)>,
    /// The pair's expression and its other inputs (its shuffles' seed and
    /// SpatialDM kernel), the same on every stratum of the pair; where the
    /// run reads the response form, the receivers' response (a value per
    /// row) and how it is read on this stratum's responders
    /// ([`Reading::response`]).
    pub expression: &'a PairExpression,
    pub response: Option<(&'a [f64], Reading)>,
    pub pair: &'a PairMethodInputs<'a>,
}

impl<'a> StratumInputs<'a> {
    /// What [`field_method_forms`] reads given the same arguments, the
    /// receptor form where the run reads it.
    pub fn new(
        tissue: &Tissue,
        stratum: &Stratum<'_>,
        (expression, response): (&'a PairExpression, Option<ResponseRead<'a, '_>>),
        pair: &'a PairMethodInputs<'a>,
    ) -> Self {
        let read = FormRead::each(
            tissue,
            stratum,
            (tissue.field_methods.read.receptor, response),
        );
        let reading = (read.iter())
            .find(|r| r.form == FieldMethodsForm::Response)
            .map(|r| r.reading);
        Self {
            members: (read.into_iter())
                .map(|r| (r.form, r.cells.iter().map(|&i| (i, r.roles[i])).collect()))
                .collect(),
            sender_receiver_type_pair: stratum.sender_receiver_type_pair,
            expression,
            response: response.zip(reading).map(|((y, _), reading)| (y, reading)),
            pair,
        }
    }
}

/// What a pair brings to its field methods beyond its expression: the
/// cell types CellPhoneDB reads as clusters (none without them), the seed
/// of its shuffles, and SpatialDM's kernel for it
/// ([`FieldMethodSetup::kernel`]).
pub struct PairMethodInputs<'a> {
    pub labels: Option<TypeLabels<'a>>,
    pub seed: u64,
    pub kernel: spatialdm::Kernel,
}

/// The cell types CellPhoneDB's clusters are: a code per cell and a name
/// per code, every one a cluster (`unassigned` too, as CellPhoneDB tests
/// every label it is given).
#[derive(Clone, Debug)]
pub struct TypeLabels<'a> {
    pub codes: &'a [u32],
    /// How many codes there are: the named types, and any code past them.
    k: usize,
}

impl<'a> TypeLabels<'a> {
    /// The run's cell types; `None` without them, where CellPhoneDB, which
    /// needs its clusters given, is not run.
    pub fn of(tissue: &'a Tissue) -> Option<Self> {
        let codes = tissue.cell_type.as_deref()?;
        let used = codes.iter().max().map_or(0, |&c| c as usize + 1);
        Some(Self {
            codes,
            k: used.max(tissue.cell_type_names.len()),
        })
    }
}

// * Cell-type test

/// CellPhoneDB's statistical analysis ([`cellphonedb`]) on the stratum's
/// cells `cells` ([`cells_of`]) as its input, its clusters the run's cell
/// types, its cluster pairs those the stratum reads: every ordered pair on
/// the whole tissue, a region, a section or a link community; a sender
/// type → receiver type stratum its own pair; a receiver type's stratum or
/// line every sender type into it ([`Stratum::sender_receiver_type_pair`]).
/// The stratum's result is the pair with the smallest p, the larger mean
/// among equal p, with no correction ([`cellphonedb::smallest_p`]), and how
/// many pairs passed the detection rule. `NONE` without cell types, or
/// where CellPhoneDB would not test the interaction.
fn cellphonedb_celltype_test(
    labels: Option<&TypeLabels<'_>>,
    stratum: &Stratum<'_>,
    cells: &[usize],
    (expression, detected_above): (PairView<'_>, f64),
    seed: u64,
) -> (MethodResult, usize) {
    let Some(labels) = labels else {
        return (MethodResult::NONE, 0);
    };
    let in_pair = |a: u32, b: u32| {
        stratum
            .sender_receiver_type_pair
            .is_none_or(|(sender, receiver)| b == receiver && sender.is_none_or(|s| a == s))
    };
    let (l, r) = (expression.ligand_subunits(), expression.receptor_subunits());
    let pairs = cellphonedb::cluster_pairs(
        labels.codes,
        labels.k,
        cells,
        (&l, &r, detected_above),
        in_pair,
        cellphonedb::PERMUTATIONS,
        seed,
    );
    match pairs.as_deref().and_then(cellphonedb::smallest_p) {
        Some((mean, p, passed)) => (MethodResult::statistic_and_p(mean, p), passed),
        None => (MethodResult::NONE, 0),
    }
}

// * Contact statistics

/// SpatialDM's global test ([`spatialdm`]) on the stratum's cells `cells`
/// as its input: its weights over them (cached per stratum,
/// [`FieldMethodSetup::geometry`]), the pair's kernel, the ligand and
/// receptor (a complex the mean of its subunits) over them. `NONE` where
/// SpatialDM would not test the pair.
fn spatialdm_global(
    setup: &FieldMethodSetup,
    (geometry, cells): (&StratumGeometry, &[usize]),
    kernel: spatialdm::Kernel,
    expression: PairView<'_>,
) -> MethodResult {
    let w = geometry.spatialdm(setup, kernel);
    let l = spatialdm::subunit_mean(&expression.ligand_subunits(), cells);
    let r = spatialdm::subunit_mean(&expression.receptor_subunits(), cells);
    match spatialdm::global_test(w, &l, &r) {
        Some((i, _, p)) => MethodResult::statistic_and_p(i, p),
        None => MethodResult::NONE,
    }
}

/// NICHES's neighbourhood-to-cell values ([`niches`]) over the stratum's
/// cells `cells` as its input (a complex the product of its subunits),
/// summed into one number per stratum as the mean over its receivers: that
/// summary is pinto's, NICHES has none, and no test (p NaN).
fn niches_neighborhood_to_cell(
    (geometry, cells): (&StratumGeometry, &[usize]),
    roles: &[CellRole],
    expression: PairView<'_>,
) -> MethodResult {
    let n = geometry.niches();
    let l = niches::subunit_product(&expression.ligand_subunits(), cells);
    let r = niches::subunit_product(&expression.receptor_subunits(), cells);
    let v = niches::neighborhood_to_cell(n, &l, &r);
    let (mut sum, mut count) = (0.0, 0usize);
    for (k, &i) in cells.iter().enumerate() {
        if roles[i] == CellRole::Receiver {
            sum += v[k];
            count += 1;
        }
    }
    if count == 0 {
        return MethodResult::NONE;
    }
    MethodResult {
        statistic: sum / count as f64,
        ..MethodResult::NONE
    }
}

/// The version of the field methods the manifest records
/// ([`crate::util::metadata::FieldMethodsRecord`]): 2 for CellPhoneDB,
/// SpatialDM and NICHES as their published tools compute them. Tables
/// without the record hold pinto's earlier approximations.
pub const FIELD_METHODS_VERSION: u32 = 2;

/// The run's choices for the field methods: `--spatialdm-l` (`None` for
/// the median contact length), `--spatialdm-categories` (each pair's
/// CellChatDB category, choosing SpatialDM's kernel) and
/// `--spatialdm-spots` (SpatialDM's `single_cell = False`).
#[derive(Clone, Copy, Debug, Default)]
pub struct FieldMethodOptions<'a> {
    pub spatialdm_l: Option<f64>,
    pub spatialdm_categories: Option<&'a str>,
    pub spatialdm_spots: bool,
    /// `--field-methods-read`.
    pub read: FieldMethodsRead,
}

/// SpatialDM's kernel for a CellChatDB category, as its global test
/// chooses it: secreted for "Secreted Signaling", the contact kernel for
/// any other ("Cell-Cell Contact", "ECM-Receptor", "Non-protein
/// Signaling", ...).
fn kernel_of_category(category: &str) -> spatialdm::Kernel {
    if category == "Secreted Signaling" {
        spatialdm::Kernel::Secreted
    } else {
        spatialdm::Kernel::Contact
    }
}

/// Whether the first row of a categories table names its columns.
fn names_columns(cells: &[&str]) -> bool {
    cells.iter().any(|c| {
        let c = c.to_ascii_lowercase();
        c.starts_with("ligand") || c.starts_with("receptor") || c == "annotation" || c == "category"
    })
}

/// SpatialDM's kernel for each (ligand, receptor) pair listed.
pub type Categories = HashMap<(Box<str>, Box<str>), spatialdm::Kernel>;

/// A `--spatialdm-categories` table: (ligand, receptor, category) per row,
/// a first row naming its columns (`ligand`, `receptor`, `annotation`, ...)
/// skipped.
pub fn read_categories(path: &str) -> anyhow::Result<Categories> {
    use legume_numeric::matrix::common_io::{read_lines_of_words_delim, ReadLinesOut};
    let delim = legume_numeric::matrix::membership::detect_delimiter(path);
    let ReadLinesOut { lines, .. } = read_lines_of_words_delim(path, delim, -1)?;
    let mut out = HashMap::new();
    for (k, row) in lines.iter().enumerate() {
        let cells: Vec<&str> = row.iter().map(|s| s.trim()).collect();
        if cells.iter().all(|c| c.is_empty()) {
            continue;
        }
        anyhow::ensure!(
            cells.len() >= 3,
            "{path}, line {}: expected ligand, receptor, category",
            k + 1
        );
        if out.is_empty() && names_columns(&cells) {
            continue;
        }
        out.insert(
            (cells[0].into(), cells[1].into()),
            kernel_of_category(cells[2]),
        );
    }
    Ok(out)
}

/// What the field methods read beyond a pair, set once per run: SpatialDM's
/// length scale `l` (coordinate units), whether its cells are single cells
/// (its diagonal 0), and each pair's CellChatDB category (its kernel;
/// [`spatialdm::Kernel::Secreted`] for a pair not listed); and, built as
/// strata are first read, each stratum's SpatialDM weights and NICHES
/// neighbourhoods, which no pair changes.
pub struct FieldMethodSetup {
    pub spatialdm_l: f64,
    pub spatialdm_single_cell: bool,
    pub spatialdm_categories: Categories,
    /// What the methods read on the receiving side.
    pub read: FieldMethodsRead,
    geometry: Mutex<FxHashMap<Box<[usize]>, Arc<StratumGeometry>>>,
    /// About the most bytes the strata's geometry is kept in
    /// ([`FieldMethodSetup::keep_geometry_within`]).
    geometry_cap: usize,
}

impl FieldMethodSetup {
    /// SpatialDM at length scale `l`, single-cell, every pair secreted;
    /// both forms read until the run's choice is set
    /// ([`FieldMethodSetup::configure`]).
    pub fn new(spatialdm_l: f64) -> Self {
        Self {
            spatialdm_l,
            spatialdm_single_cell: true,
            spatialdm_categories: HashMap::new(),
            read: FieldMethodsRead::BOTH,
            geometry: Mutex::default(),
            geometry_cap: usize::MAX,
        }
    }

    /// The run's choices `opts`: `l` kept (the median contact length)
    /// unless given.
    pub fn configure(&mut self, opts: &FieldMethodOptions<'_>) -> anyhow::Result<()> {
        if let Some(l) = opts.spatialdm_l {
            self.spatialdm_l = l;
        }
        self.spatialdm_single_cell = !opts.spatialdm_spots;
        self.read = opts.read;
        if let Some(path) = opts.spatialdm_categories {
            self.spatialdm_categories = read_categories(path)?;
        }
        Ok(())
    }

    /// The manifest's record of this setup over the run's `pairs` (ligand,
    /// receptor), as `opts` chose it.
    pub fn record<'p>(
        &self,
        opts: &FieldMethodOptions<'_>,
        pairs: impl Iterator<Item = (&'p str, &'p str)>,
    ) -> crate::util::metadata::FieldMethodsRecord {
        let (mut contact, mut unlisted) = (0, 0);
        for (l, r) in pairs {
            match self.spatialdm_categories.get(&(l.into(), r.into())) {
                None => unlisted += 1,
                Some(spatialdm::Kernel::Contact) => contact += 1,
                Some(spatialdm::Kernel::Secreted) => {}
            }
        }
        crate::util::metadata::FieldMethodsRecord {
            version: FIELD_METHODS_VERSION,
            spatialdm_l: self.spatialdm_l,
            spatialdm_l_given: opts.spatialdm_l,
            spatialdm_single_cell: self.spatialdm_single_cell,
            spatialdm_categories: opts
                .spatialdm_categories
                .map(|p| crate::lr_activity::recorded(std::path::Path::new(p))),
            spatialdm_contact_pairs: contact,
            spatialdm_unlisted_pairs: unlisted,
            read: self.read,
        }
    }

    /// The kernel SpatialDM reads for the pair `(ligand, receptor)`.
    pub fn kernel(&self, ligand: &str, receptor: &str) -> spatialdm::Kernel {
        (self.spatialdm_categories)
            .get(&(ligand.into(), receptor.into()))
            .copied()
            .unwrap_or(spatialdm::Kernel::Secreted)
    }

    /// Keep the strata's geometry within an eighth of the pairs' memory
    /// `budget` ([`FieldMethodSetup::geometry`]).
    pub fn keep_geometry_within(&mut self, budget: usize) {
        self.geometry_cap = budget / 8;
    }

    /// The geometry of the stratum whose cells are `cells`, made on first
    /// use and shared after while the cache keeps it. Once the cache holds
    /// its cap, the strata kept stay and a new one is made for its one use:
    /// every pair reads the strata in turn, so letting the oldest go would
    /// rebuild each stratum for every pair. Cells not a stratum's own
    /// (`own` false: the response form's, one receptor's responders, read
    /// by that receptor's pairs alone) are kept only while the cache holds
    /// less than half its cap, so they never crowd out the strata every
    /// pair reads.
    fn geometry(&self, tissue: &Tissue, cells: &[usize], own: bool) -> Arc<StratumGeometry> {
        let lock = || self.geometry.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = lock().get(cells) {
            return Arc::clone(g);
        }
        let made = Arc::new(StratumGeometry {
            points: (cells.iter())
                .map(|&i| (f64::from(tissue.coords[i].0), f64::from(tissue.coords[i].1)))
                .collect(),
            group: cells.iter().map(|&i| tissue.section[i]).collect(),
            secreted: OnceLock::new(),
            contact: OnceLock::new(),
            niches: OnceLock::new(),
        });
        let mut cache = lock();
        // another thread may have made it meanwhile
        if let Some(g) = cache.get(cells) {
            return Arc::clone(g);
        }
        let held: usize = cache
            .iter()
            .map(|(c, g)| size_of_val(&**c) + g.bytes())
            .sum();
        let cap = if own {
            self.geometry_cap
        } else {
            self.geometry_cap / 2
        };
        if held < cap {
            cache.insert(cells.into(), Arc::clone(&made));
        }
        made
    }

    #[cfg(test)]
    pub(super) fn cached_bytes(&self) -> usize {
        (self.geometry.lock().unwrap_or_else(|e| e.into_inner()))
            .iter()
            .map(|(c, g)| size_of_val(&**c) + g.bytes())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn cached_strata(&self) -> usize {
        self.geometry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }
}

/// A stratum's cells' (rows of the tissue, the cache's key) coordinates
/// and sections, and what SpatialDM and NICHES build over them.
struct StratumGeometry {
    points: Vec<(f64, f64)>,
    group: Vec<u32>,
    secreted: OnceLock<spatialdm::Weights>,
    contact: OnceLock<spatialdm::Weights>,
    niches: OnceLock<niches::Neighbourhoods>,
}

impl StratumGeometry {
    /// The bytes it holds, what is built so far.
    fn bytes(&self) -> usize {
        let built = [&self.secreted, &self.contact]
            .iter()
            .filter_map(|w| w.get())
            .map(spatialdm::Weights::bytes)
            .sum::<usize>()
            + self.niches.get().map_or(0, niches::Neighbourhoods::bytes);
        size_of_val(&self.points[..]) + size_of_val(&self.group[..]) + built
    }

    fn spatialdm(
        &self,
        setup: &FieldMethodSetup,
        kernel: spatialdm::Kernel,
    ) -> &spatialdm::Weights {
        let cell = match kernel {
            spatialdm::Kernel::Secreted => &self.secreted,
            spatialdm::Kernel::Contact => &self.contact,
        };
        // built by one thread while any other wanting it waits: no rayon in
        // here, whose waiting thread could take up a pair reaching this
        // same cell and so initialise it within itself
        cell.get_or_init(|| {
            let opts =
                spatialdm::WeightOpts::new(kernel, setup.spatialdm_l, setup.spatialdm_single_cell);
            spatialdm::Weights::new(&self.points, &self.group, opts)
        })
    }

    fn niches(&self) -> &niches::Neighbourhoods {
        (self.niches)
            .get_or_init(|| niches::Neighbourhoods::new(&self.points, &self.group, niches::K))
    }
}

/// The co-expression log odds of the stratum's receivers with their senders,
/// read as their exposure is: through the stratum's contacts, those it is
/// summed over (every contact, or a link community's or cell-type
/// stratum's own, [`Tissue::exposure_contacts`]), one oriented instance per
/// receiver and sender (every contact, both ways, over the whole tissue).
/// The Jeffreys log odds ratio of ligand detected in the sender and
/// receptor detected in the receiver, its SE clustered by the receiver's
/// tile as every lra SE is, and the SE's df (read on t, as they are): the delta method's influence of an
/// instance in cell `ab` is `±1 / (n_ab + ½)` (+ on the diagonal), summed
/// within tiles. With every instance a cluster of its own this is Woolf's
/// variance; contacts sharing a cell, and detection correlated in space,
/// are counted by the clustering instead of assumed away. Its p is on t.
fn coexpression(
    tissue: &Tissue,
    stratum: &Stratum<'_>,
    (expression, detected_above): (PairView<'_>, f64),
) -> MethodResult {
    let contacts = stratum.exposure_contacts;
    let (ligand, receptor) = (expression.ligand, expression.receptor);
    // per tile, its 2 × 2 table: instances in each of [11, 10 (ligand only),
    // 01, 00]; the ligand is detected where its log1p is positive, the
    // receiving side above `detected_above` (the receptor's 0, the shifted
    // response's receivers' median)
    let tiles = tissue.cf.n_clusters();
    let mut tables = vec![[0usize; 4]; tiles];
    for &j in stratum.receiver_rows {
        let j = j as usize;
        let r = receptor[j] > detected_above;
        let tile = &mut tables[tissue.cf.cluster[j] as usize];
        for &i in &contacts.adj[j] {
            // sender i, receiver j
            let l = ligand[i as usize] > 0.0;
            tile[match (l, r) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            }] += 1;
        }
    }
    let (statistic, standard_error, degrees_of_freedom) = tile_clustered_log_odds(&tables);
    MethodResult {
        statistic,
        standard_error,
        degrees_of_freedom,
        p_value: t_upper_p(statistic / standard_error, degrees_of_freedom),
    }
}

/// The Jeffreys log odds of the instances counted per tile in `tiles`
/// (each `[11, 10, 01, 00]`: ligand and receptor detected, ligand only,
/// receptor only, neither), its tile-clustered SE and the SE's df, the
/// effective tiles less one ([`coexpression`]); NaN where the table is
/// refused or empty.
pub(super) fn tile_clustered_log_odds(tiles: &[[usize; 4]]) -> (f64, f64, f64) {
    let total = tiles.iter().fold([0usize; 4], |mut t, c| {
        (0..4).for_each(|k| t[k] += c[k]);
        t
    });
    let n: usize = total.iter().sum();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (n11, nl, nr) = (total[0], total[0] + total[1], total[0] + total[2]);
    let (lor, _) = jeffreys_log_odds(n, n11, nl, nr);
    if !lor.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    // each cell's influence on the log odds, and each tile's sum of them
    // less its share of the total (the shrunk cells leave it near, not at, 0)
    let slope: [f64; 4] = std::array::from_fn(|k| {
        let s = if k == 0 || k == 3 { 1.0 } else { -1.0 };
        s / (total[k] as f64 + 0.5)
    });
    let influence = |c: &[usize; 4]| (0..4).map(|k| slope[k] * c[k] as f64).sum::<f64>();
    let per_instance = influence(&total) / n as f64;
    // each tile's delete-one shift: its sum over one less its share of the
    // instances
    let shifts: Vec<f64> = tiles
        .iter()
        .filter(|c| c.iter().any(|&x| x > 0))
        .map(|c| {
            let m = c.iter().sum::<usize>() as f64;
            deletion_shift(influence(c) - per_instance * m, m / n as f64)
        })
        .collect();
    let (se, df) = tile_deletion_sd(&shifts);
    (lor as f64, se, df)
}
