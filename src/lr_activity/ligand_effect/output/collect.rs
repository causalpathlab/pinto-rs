//! `pinto lra merge` on effect tables rather than shards: the marginal table
//! and the `--link-community` tables of one run, collected into
//! `{out}.lra.by-link-community.parquet`.
//!
//! Every column of the tables is kept, lined up by name (each part's local fdrs were
//! fitted within its own table, which its `q_scope` says), and a
//! `link_community` column is added in front: `all` for the marginal table,
//! `K` for `{prefix}.lra.link-community-K.parquet`. A `K` row's receivers and
//! links are those of community `K`, a membership stage 1 clusters from
//! expression that can include the pair's genes: the contact effect among
//! those links, not an unconfounded effect on the tissue's receivers
//! ([`super::super::link_community_scope`]).

use arrow_array::{ArrayRef, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use std::fs::File;
use std::sync::Arc;

/// The `link_community` value of the marginal table's rows.
pub const MARGINAL_LINK_COMMUNITY: &str = "all";

/// `{out}.lra.by-link-community.parquet`.
pub fn by_link_community_path(out: &str) -> String {
    format!("{out}.lra.by-link-community.parquet")
}

/// Whether `inputs` are effect tables to collect (every one a `.parquet`)
/// rather than shard files to merge.
pub fn are_tables(inputs: &[String]) -> bool {
    !inputs.is_empty() && inputs.iter().all(|path| path.ends_with(".parquet"))
}

/// The link community a table is of, read from its name: `K` for
/// `….lra.link-community-K[.only-TAG].parquet`, `all` for a marginal
/// `….lra[.only-TAG].parquet`; an error for any other table (a curve).
fn link_community_of_table(path: &str) -> anyhow::Result<String> {
    anyhow::ensure!(
        ![".thresholds.parquet", ".curve.parquet", ".null.parquet",]
            .iter()
            .any(|s| path.ends_with(s)),
        "{path}: a curve or null table, not an effect table"
    );
    if let Some(k) = super::super::link_community_scope::link_community_in_name(path) {
        return Ok(k.to_string());
    }
    let marginal = path.ends_with(".lra.parquet")
        || path
            .rsplit_once(".lra.only-")
            .is_some_and(|(_, tag)| tag.ends_with(".parquet") && !tag.contains('/'));
    anyhow::ensure!(
        marginal,
        "{path}: not a contact-effect table of the marginal run ({{prefix}}.lra.parquet) \
         or of a link community ({{prefix}}.lra.link-community-K.parquet)"
    );
    Ok(MARGINAL_LINK_COMMUNITY.to_string())
}

/// Collect `tables` into `{out}.lra.by-link-community.parquet`, each
/// table's rows under its link community ([`collect_tables`]). The path
/// written.
pub fn collect_link_community_tables(tables: &[String], out: &str) -> anyhow::Result<String> {
    let parts = tables
        .iter()
        .map(|table| Ok((vec![link_community_of_table(table)?], table.clone())))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let path = by_link_community_path(out);
    collect_tables(&parts, &["link_community"], &path)?;
    Ok(path)
}

/// Collect effect tables into one long table at `path`: each part's rows
/// under its key values (`keys` the columns they go in, in front). Their
/// columns are lined up by name: one a table lacks is empty on its rows.
pub fn collect_tables(
    parts: &[(Vec<String>, String)],
    keys: &[&str],
    path: &str,
) -> anyhow::Result<()> {
    // every table's batches with its keys, and the columns of them all in
    // order of first appearance after the keys
    let mut fields: Vec<Field> = keys
        .iter()
        .map(|k| Field::new(*k, DataType::Utf8, false))
        .collect();
    let mut batches: Vec<(&[String], RecordBatch)> = Vec::new();
    for (values, table) in parts {
        anyhow::ensure!(
            values.len() == keys.len(),
            "{table}: {} key values for {} keys",
            values.len(),
            keys.len()
        );
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(table)?)?;
        super::refuse_q_value_columns(builder.schema().fields().iter().map(|f| f.name().as_str()))
            .map_err(|e| anyhow::anyhow!("{table}: {e}"))?;
        // the columns were renamed and every method given the same four in
        // 0.17.44: tables of both kinds do not collect into one
        anyhow::ensure!(
            (builder.schema())
                .field_with_name(super::COEXPRESSION_LFDR_BEFORE_0_17_44)
                .is_err(),
            "{table}: made by a pinto lra before 0.17.44, whose columns differ; rerun \
             pinto lra so every table collected is of one version"
        );
        for batch in builder.build()? {
            let batch = batch?;
            for field in batch.schema().fields() {
                match fields.iter().find(|f| f.name() == field.name()) {
                    Some(known) => anyhow::ensure!(
                        known.data_type() == field.data_type(),
                        "{table}: column {} is {} here, {} in an earlier table",
                        field.name(),
                        field.data_type(),
                        known.data_type()
                    ),
                    None => fields.push(field.as_ref().clone().with_nullable(true)),
                }
            }
            batches.push((values, batch));
        }
    }
    anyhow::ensure!(!batches.is_empty(), "no rows in the tables given");
    let schema = Arc::new(Schema::new(fields));
    legume_numeric::matrix::common_io::mkdir_parent(path)?;
    let mut writer = ArrowWriter::try_new(File::create(path)?, schema.clone(), None)?;
    let mut rows = 0;
    for (values, batch) in &batches {
        let key_columns = values.iter().map(|v| -> ArrayRef {
            Arc::new(StringArray::from(vec![v.as_str(); batch.num_rows()]))
        });
        let columns: Vec<ArrayRef> = key_columns
            .chain(schema.fields().iter().skip(keys.len()).map(|field| {
                match batch.column_by_name(field.name()) {
                    Some(column) => column.clone(),
                    None => arrow_array::new_null_array(field.data_type(), batch.num_rows()),
                }
            }))
            .collect();
        writer.write(&RecordBatch::try_new(schema.clone(), columns)?)?;
        rows += batch.num_rows();
    }
    writer.close()?;
    log::info!("Collected {} tables ({rows} rows) into {path}", parts.len());
    Ok(())
}
