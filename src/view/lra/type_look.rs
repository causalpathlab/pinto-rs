//! How the lra layer reads a pair's links by cell type: the cell types
//! given to the viewer in place of a table's own, and the type pair the
//! links are left to, held by name and resolved on each pair's own types.

use super::{TypeCodes, NO_TYPE};
use crate::util::metadata::LraOptions;
use std::path::Path;

/// A sender type → receiver type by name, kept across tables whose cell
/// types differ: each pair resolves it on its own ([`focus_codes`]).
pub type TypeFocus = (Box<str>, Box<str>);

/// Why a pair's links cannot be read by cell type.
pub const NO_CELL_TYPES: &str = "no cell types: the run has no lupin round and the table no \
     --cell-types; give a cell-type table (--lra-cell-types; over MCP, view_lra cell_types)";

/// How the pairs' links are read by cell type: the cell types given to the
/// viewer in place of the tables' own, and the type pair the links are
/// left to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TypeLook {
    /// A `cell`, `cell_type` table.
    pub cell_types: Option<String>,
    pub focus: Option<TypeFocus>,
}

impl TypeLook {
    /// A table's `options` as its receivers are read here: with the cell
    /// types given to the viewer in place of the table's (runs keep the
    /// table's own).
    pub fn options_of(&self, table: &LraOptions) -> LraOptions {
        let mut o = table.clone();
        if let Some(f) = &self.cell_types {
            o.cell_types = Some(f.clone());
        }
        o
    }

    /// This look with the cell types of `file` (checked to be there), or
    /// the tables' own with `None`; another file lets the type pair go.
    pub fn with_cell_types(mut self, file: Option<String>) -> anyhow::Result<Self> {
        if let Some(f) = &file {
            anyhow::ensure!(Path::new(f).is_file(), "cell types {f}: no such file");
        }
        if file != self.cell_types {
            self.cell_types = file;
            self.focus = None;
        }
        Ok(self)
    }

    /// The type pair the links are left to, `SENDER > RECEIVER`.
    pub fn focus_label(&self) -> Option<String> {
        let (s, r) = self.focus.as_ref()?;
        Some(format!("{s} > {r}"))
    }
}

/// `focus` by its types' codes in `names`; a type `names` lacks matches no
/// cell, so no link is drawn. `None` without a focus or without types.
pub(super) fn focus_codes(
    focus: Option<&TypeFocus>,
    names: Option<&[Box<str>]>,
) -> Option<TypeCodes> {
    let ((s, r), names) = (focus?, names?);
    let code = |n: &str| {
        names
            .iter()
            .position(|x| **x == *n)
            .map_or(NO_TYPE, |p| p as u32)
    };
    Some((code(s), code(r)))
}
