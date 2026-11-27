//! Native Excel workbook worksheet extraction.

use crate::documents::elements::{Element, ElementType};
use calamine::{Data, Reader, open_workbook_auto_from_rs};
use std::io::Cursor;
use std::{collections::HashSet, path::Path};

/// Controls worksheet-to-element conversion.
#[derive(Clone, Debug)]
pub struct XlsxOptions {
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
    /// Emit each worksheet as a single table rather than splitting at blank rows.
    pub find_subtable: bool,
    /// Mark the first row of each table as an HTML heading row.
    pub include_header: bool,
    /// Attach table HTML as metadata.
    pub infer_table_structure: bool,
    /// First worksheet page number.
    pub starting_page_number: u32,
}

impl Default for XlsxOptions {
    fn default() -> Self {
        Self {
            metadata_last_modified: None,
            find_subtable: true,
            include_header: false,
            infer_table_structure: true,
            starting_page_number: 1,
        }
    }
}

/// Errors while opening or parsing a workbook.
#[derive(Debug)]
pub enum XlsxPartitionError {
    Io(std::io::Error),
    Workbook(calamine::Error),
}
impl std::fmt::Display for XlsxPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read XLSX document: {error}"),
            Self::Workbook(error) => write!(f, "could not parse XLSX workbook: {error}"),
        }
    }
}
impl std::error::Error for XlsxPartitionError {}

/// Read an XLSX byte buffer into per-sheet tables and standalone text elements.
pub fn partition_xlsx(
    bytes: &[u8],
    options: &XlsxOptions,
) -> Result<Vec<Element>, XlsxPartitionError> {
    let mut workbook =
        open_workbook_auto_from_rs(Cursor::new(bytes)).map_err(XlsxPartitionError::Workbook)?;
    let mut output = Vec::new();
    for (sheet_index, sheet_name) in workbook.sheet_names().into_iter().enumerate() {
        let page = options
            .starting_page_number
            .saturating_add(u32::try_from(sheet_index).unwrap_or(u32::MAX));
        let range = workbook
            .worksheet_range(&sheet_name)
            .map_err(XlsxPartitionError::Workbook)?;
        let rows: Vec<Vec<String>> = range
            .rows()
            .map(|row| row.iter().map(cell_text).collect())
            .collect();
        if options.find_subtable {
            for block in connected_components(&rows) {
                let table_row_indexes: Vec<_> = block
                    .iter()
                    .enumerate()
                    .filter_map(|(i, row)| {
                        (row.iter().filter(|cell| !cell.trim().is_empty()).count() != 1)
                            .then_some(i)
                    })
                    .collect();
                if !table_row_indexes.is_empty() {
                    let first = table_row_indexes[0];
                    let last = *table_row_indexes.last().unwrap_or(&first);
                    for row in block.iter().take(first) {
                        emit_single_cell_text(row, &mut output, &sheet_name, page);
                    }
                    emit_table(
                        &block[first..=last],
                        options,
                        &sheet_name,
                        page,
                        &mut output,
                    );
                    for row in block.iter().skip(last + 1) {
                        emit_single_cell_text(row, &mut output, &sheet_name, page);
                    }
                } else {
                    for row in &block {
                        emit_single_cell_text(row, &mut output, &sheet_name, page);
                    }
                }
            }
        } else if rows
            .iter()
            .any(|row| row.iter().any(|cell| !cell.trim().is_empty()))
        {
            emit_table(&rows, options, &sheet_name, page, &mut output);
        }
    }
    crate::partition::file_metadata::apply_last_modified_override(
        &mut output,
        options.metadata_last_modified.as_deref(),
    );
    Ok(output)
}

/// Read and partition an `.xlsx` file, retaining its source filename.
pub fn partition_xlsx_file(
    path: impl AsRef<Path>,
    options: &XlsxOptions,
) -> Result<Vec<Element>, XlsxPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(XlsxPartitionError::Io)?;
    let mut elements = partition_xlsx(&bytes, options)?;
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    crate::partition::file_metadata::apply_last_modified(&mut elements, path);
    crate::partition::file_metadata::apply_last_modified_override(
        &mut elements,
        options.metadata_last_modified.as_deref(),
    );
    Ok(elements)
}

fn cell_text(cell: &Data) -> String {
    match cell {
        Data::Empty => String::new(),
        Data::String(value) => value.clone(),
        Data::DateTime(value) => value.as_datetime().map_or_else(
            || cell.to_string(),
            |date| date.format("%Y-%m-%d %H:%M:%S").to_string(),
        ),
        Data::DateTimeIso(value) | Data::DurationIso(value) => value.clone(),
        _ => cell.to_string(),
    }
}

fn connected_components(rows: &[Vec<String>]) -> Vec<Vec<Vec<String>>> {
    let mut unvisited: HashSet<(usize, usize)> = rows
        .iter()
        .enumerate()
        .flat_map(|(row, cells)| {
            cells
                .iter()
                .enumerate()
                .filter(|(_, cell)| !cell.trim().is_empty())
                .map(move |(column, _)| (row, column))
        })
        .collect();
    let mut seeds: Vec<_> = unvisited.iter().copied().collect();
    seeds.sort_unstable();
    let mut components = Vec::<HashSet<(usize, usize)>>::new();
    for seed in seeds {
        if !unvisited.remove(&seed) {
            continue;
        }
        let mut component = HashSet::new();
        let mut pending = vec![seed];
        while let Some((row, column)) = pending.pop() {
            component.insert((row, column));
            let neighbors = [
                row.checked_sub(1).map(|r| (r, column)),
                Some((row + 1, column)),
                column.checked_sub(1).map(|c| (row, c)),
                Some((row, column + 1)),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                if unvisited.remove(&neighbor) {
                    pending.push(neighbor);
                }
            }
        }
        components.push(component);
    }
    components.sort_by_key(|component| {
        component
            .iter()
            .map(|(row, _)| *row)
            .min()
            .unwrap_or(usize::MAX)
    });
    let mut merged = Vec::<HashSet<(usize, usize)>>::new();
    for component in components {
        let first_row = component
            .iter()
            .map(|(row, _)| *row)
            .min()
            .unwrap_or(usize::MAX);
        if let Some(previous) = merged.last_mut() {
            let last_row = previous.iter().map(|(row, _)| *row).max().unwrap_or(0);
            if first_row <= last_row {
                previous.extend(component);
                continue;
            }
        }
        merged.push(component);
    }
    merged
        .into_iter()
        .map(|component| {
            let min_row = component.iter().map(|(row, _)| *row).min().unwrap_or(0);
            let max_row = component
                .iter()
                .map(|(row, _)| *row)
                .max()
                .unwrap_or(min_row);
            let min_col = component.iter().map(|(_, col)| *col).min().unwrap_or(0);
            let max_col = component
                .iter()
                .map(|(_, col)| *col)
                .max()
                .unwrap_or(min_col);
            (min_row..=max_row)
                .map(|row| {
                    (min_col..=max_col)
                        .map(|column| {
                            if component.contains(&(row, column)) {
                                rows.get(row)
                                    .and_then(|values| values.get(column))
                                    .cloned()
                                    .unwrap_or_default()
                            } else {
                                String::new()
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn emit_single_cell_text(row: &[String], output: &mut Vec<Element>, sheet: &str, page: u32) {
    let content = row
        .iter()
        .map(|cell| cell.trim())
        .filter(|cell| !cell.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if content.is_empty() {
        return;
    }
    let mut element = crate::partition::text::partition_text(&content)
        .into_iter()
        .next()
        .unwrap_or_else(|| Element::new(ElementType::Text, content));
    metadata(&mut element, sheet, page);
    output.push(element);
}

fn emit_table(
    rows: &[Vec<String>],
    options: &XlsxOptions,
    sheet: &str,
    page: u32,
    output: &mut Vec<Element>,
) {
    let body = rows
        .iter()
        .flat_map(|row| row.iter())
        .map(|cell| cell.trim())
        .filter(|cell| !cell.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if body.is_empty() {
        return;
    }
    let mut element = Element::new(ElementType::Table, body);
    metadata(&mut element, sheet, page);
    if options.infer_table_structure {
        let header_html = if options.include_header {
            rows.first().map_or_else(String::new, |row| {
                let cells = row
                    .iter()
                    .map(|cell| format!("<th>{}</th>", escape_html(cell.trim())))
                    .collect::<String>();
                format!("<thead><tr>{cells}</tr></thead>")
            })
        } else {
            String::new()
        };
        let rows_html = rows
            .iter()
            .skip(usize::from(options.include_header))
            .map(|row| {
                let cells = row
                    .iter()
                    .map(|cell| format!("<td>{}</td>", escape_html(cell.trim())))
                    .collect::<String>();
                format!("<tr>{cells}</tr>")
            })
            .collect::<String>();
        let html = format!("<table>{header_html}<tbody>{rows_html}</tbody></table>");
        set_json(
            element.metadata_mut(),
            "text_as_html",
            &serde_json::json!(html).to_string(),
        );
    }
    output.push(element);
}

fn metadata(element: &mut Element, sheet: &str, page: u32) {
    let metadata = element.metadata_mut();
    set_json(
        metadata,
        "filetype",
        "\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\"",
    );
    set_json(metadata, "detection_origin", "\"xlsx\"");
    set_json(metadata, "page_name", &serde_json::json!(sheet).to_string());
    set_json(metadata, "page_number", &page.to_string());
}
fn set_json(metadata: &mut crate::documents::elements::ElementMetadata, name: &str, value: &str) {
    let _ = metadata.set_json(name, value);
}
fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
