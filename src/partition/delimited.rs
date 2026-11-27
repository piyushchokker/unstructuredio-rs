//! CSV and TSV partitioning.

use crate::documents::elements::Element;
use crate::documents::elements::ElementType;
use csv::ReaderBuilder;
use std::io::{Cursor, Read};
use std::path::Path;

/// Options shared by CSV and TSV partitioners.
#[derive(Clone, Debug)]
pub struct TableOptions {
    /// Field delimiter. `None` sniffs a delimiter from the first non-empty line.
    pub delimiter: Option<u8>,
    /// Treat the first record as table headings.
    pub include_header: bool,
    /// Add sanitized HTML table markup to element metadata.
    pub infer_table_structure: bool,
    /// Debug-only source label.
    pub detection_origin: Option<&'static str>,
    /// Maximum estimated table cells accepted before allocating parsed rows.
    /// Defaults to `CSV_MAX_CELLS` or five million cells.
    pub max_cells: usize,
}

impl Default for TableOptions {
    fn default() -> Self {
        Self {
            delimiter: None,
            include_header: false,
            infer_table_structure: true,
            detection_origin: Some("csv"),
            max_cells: std::env::var("CSV_MAX_CELLS")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(5_000_000),
        }
    }
}

/// Error while parsing delimited text or reading a delimited file.
#[derive(Debug)]
pub enum DelimitedError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
    Parse(csv::Error),
    Compression(String),
    CellLimitExceeded {
        rows: usize,
        columns: usize,
        max_cells: usize,
    },
}

impl std::fmt::Display for DelimitedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read delimited document: {error}"),
            Self::Decode(error) => write!(f, "could not decode delimited document: {error}"),
            Self::Parse(error) => write!(f, "invalid delimited document: {error}"),
            Self::Compression(error) => {
                write!(f, "could not decompress delimited document: {error}")
            }
            Self::CellLimitExceeded {
                rows,
                columns,
                max_cells,
            } => write!(
                f,
                "delimited document exceeds the maximum of {max_cells} cells: at least {rows} rows by {columns} columns"
            ),
        }
    }
}

impl std::error::Error for DelimitedError {}

/// Partition comma-separated data into one table element.
pub fn partition_csv(text: &str, options: &TableOptions) -> Result<Vec<Element>, DelimitedError> {
    let mut options = options.clone();
    if options.detection_origin.is_none() {
        options.detection_origin = Some("csv");
    }
    partition_delimited(text, options)
}

/// Partition tab-separated data into one table element.
pub fn partition_tsv(text: &str, options: &TableOptions) -> Result<Vec<Element>, DelimitedError> {
    let mut options = options.clone();
    options.delimiter = Some(b'\t');
    options.detection_origin = Some("tsv");
    partition_delimited(text, options)
}

/// Read and partition a `.csv` or `.tsv` file. A tab delimiter is selected from
/// the extension unless `options.delimiter` is set explicitly.
pub fn partition_delimited_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
    mut options: TableOptions,
) -> Result<Vec<Element>, DelimitedError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(DelimitedError::Io)?;
    let bytes = decompress_delimited_bytes(path, &bytes)?;
    let text = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(DelimitedError::Decode)?;
    if has_delimited_suffix(path, "tsv") {
        options.delimiter = Some(b'\t');
        options.detection_origin = Some("tsv");
    } else if options.detection_origin.is_none() {
        options.detection_origin = Some("csv");
    }
    let mut elements = partition_delimited(&text, options)?;
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    crate::partition::file_metadata::apply_last_modified(&mut elements, path);
    Ok(elements)
}

fn decompress_delimited_bytes(path: &Path, bytes: &[u8]) -> Result<Vec<u8>, DelimitedError> {
    let compression = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if compression.is_empty() {
        return Ok(bytes.to_vec());
    }
    let mut decoded = Vec::new();
    match compression.as_str() {
        "gz" => flate2::read::MultiGzDecoder::new(bytes).read_to_end(&mut decoded),
        "bz2" => bzip2::read::MultiBzDecoder::new(bytes).read_to_end(&mut decoded),
        "xz" => xz2::read::XzDecoder::new_multi_decoder(bytes).read_to_end(&mut decoded),
        "zst" | "zstd" => zstd::stream::read::Decoder::new(bytes)
            .map_err(|error| DelimitedError::Compression(error.to_string()))?
            .read_to_end(&mut decoded),
        "zip" => {
            let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
                .map_err(|error| DelimitedError::Compression(error.to_string()))?;
            let mut data_index = None;
            for index in 0..archive.len() {
                let file = archive
                    .by_index(index)
                    .map_err(|error| DelimitedError::Compression(error.to_string()))?;
                if !file.is_dir() && data_index.replace(index).is_some() {
                    return Err(DelimitedError::Compression(
                        "ZIP archive contains multiple data files".to_owned(),
                    ));
                }
            }
            let index = data_index.ok_or_else(|| {
                DelimitedError::Compression("ZIP archive contains no data file".to_owned())
            })?;
            archive
                .by_index(index)
                .map_err(|error| DelimitedError::Compression(error.to_string()))?
                .read_to_end(&mut decoded)
        }
        _ => return Ok(bytes.to_vec()),
    }
    .map_err(|error| DelimitedError::Compression(error.to_string()))?;
    Ok(decoded)
}

fn has_delimited_suffix(path: &Path, extension: &str) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    name.ends_with(&format!(".{extension}"))
        || ["gz", "bz2", "zip", "xz", "zst", "zstd"]
            .iter()
            .any(|compression| name.ends_with(&format!(".{extension}.{compression}")))
}

fn partition_delimited(text: &str, options: TableOptions) -> Result<Vec<Element>, DelimitedError> {
    let delimiter = options.delimiter.unwrap_or_else(|| sniff_delimiter(text));
    check_cell_count(text, delimiter, options.include_header, options.max_cells)?;
    let mut reader = ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .flexible(true)
        .from_reader(text.as_bytes());
    let mut rows: Vec<Vec<String>> = reader
        .records()
        .map(|record| record.map(|record| record.iter().map(str::to_owned).collect()))
        .collect::<Result<_, _>>()
        .map_err(DelimitedError::Parse)?;
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    let headers = options.include_header.then(|| rows.remove(0));
    let mut text_rows = Vec::with_capacity(rows.len() + usize::from(headers.is_some()));
    if let Some(header) = &headers {
        text_rows.push(header.join(" "));
    }
    text_rows.extend(rows.iter().map(|row| row.join(" ")));
    let table_text = text_rows
        .iter()
        .flat_map(|row| row.split_whitespace())
        .collect::<Vec<_>>()
        .join(" ");
    let mut element = Element::new(ElementType::Table, table_text);
    let metadata = element.metadata_mut();
    let filetype = if options.detection_origin == Some("tsv") {
        "\"text/tab-separated-values\""
    } else {
        "\"text/csv\""
    };
    let _ = metadata.set_json("filetype", filetype);
    if let Some(origin) = options.detection_origin
        && let Ok(origin) = serde_json::to_string(origin)
    {
        let _ = metadata.set_json("detection_origin", &origin);
    }
    if options.infer_table_structure {
        let html = table_html(headers.as_deref(), &rows);
        if let Ok(html) = serde_json::to_string(&html) {
            let _ = metadata.set_json("text_as_html", &html);
        }
    }
    Ok(vec![element])
}

fn check_cell_count(
    text: &str,
    delimiter: u8,
    has_header: bool,
    max_cells: usize,
) -> Result<(), DelimitedError> {
    let mut offset = 0usize;
    let (mut columns, end) = loop {
        let Some((width, end)) = delimited_record_width(&text[offset..], delimiter) else {
            return Ok(());
        };
        if width > 0 || end == 0 {
            break (width, end);
        }
        offset += end;
    };
    if columns == 0 {
        return Ok(());
    }
    offset += end;
    if columns > max_cells {
        return Err(DelimitedError::CellLimitExceeded {
            rows: 1,
            columns,
            max_cells,
        });
    }

    let mut rows = 1usize;
    if has_header {
        let mut data_records = 0;
        while data_records < 2 && offset < text.len() {
            let Some((width, end)) = delimited_record_width(&text[offset..], delimiter) else {
                break;
            };
            if end == 0 {
                break;
            }
            offset += end;
            if width > 0 {
                rows += 1;
                data_records += 1;
                columns = columns.max(width);
                if rows.saturating_mul(columns) > max_cells {
                    return Err(DelimitedError::CellLimitExceeded {
                        rows,
                        columns,
                        max_cells,
                    });
                }
            }
        }
    }

    let tail = &text[offset..];
    let terminated_rows = tail
        .char_indices()
        .filter(|(index, ch)| {
            *ch == '\n' || (*ch == '\r' && !tail[index + ch.len_utf8()..].starts_with('\n'))
        })
        .count();
    let has_unterminated_row = !tail.is_empty() && !tail.ends_with(['\n', '\r']);
    let rows = rows
        .saturating_add(terminated_rows)
        .saturating_add(usize::from(has_unterminated_row));
    if rows.saturating_mul(columns) > max_cells {
        return Err(DelimitedError::CellLimitExceeded {
            rows,
            columns,
            max_cells,
        });
    }
    Ok(())
}

fn delimited_record_width(text: &str, delimiter: u8) -> Option<(usize, usize)> {
    if text.is_empty() {
        return None;
    }
    let delimiter = char::from(delimiter);
    let mut fields = 1usize;
    let mut offset = 0usize;
    let mut at_field_start = true;
    let mut in_quotes = false;
    let mut has_content = false;
    let mut chars = text.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        offset = index + character.len_utf8();
        if in_quotes {
            if character == '"' {
                if chars.peek().is_some_and(|(_, next)| *next == '"') {
                    if let Some((next_index, next)) = chars.next() {
                        offset = next_index + next.len_utf8();
                    }
                    has_content = true;
                } else {
                    in_quotes = false;
                }
            } else {
                has_content |= !character.is_whitespace();
            }
            continue;
        }
        if at_field_start && character == '"' {
            in_quotes = true;
            at_field_start = false;
            has_content = true;
        } else if character == delimiter {
            fields = fields.saturating_add(1);
            at_field_start = true;
            has_content = true;
        } else if matches!(character, '\n' | '\r') {
            if character == '\r'
                && chars.peek().is_some_and(|(_, next)| *next == '\n')
                && let Some((next_index, next)) = chars.next()
            {
                offset = next_index + next.len_utf8();
            }
            return Some((if has_content { fields } else { 0 }, offset));
        } else {
            has_content |= !character.is_whitespace();
            at_field_start = false;
        }
    }
    Some((if has_content { fields } else { 0 }, offset))
}

fn sniff_delimiter(text: &str) -> u8 {
    let sample = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("");
    b",\t;|"
        .iter()
        .copied()
        .max_by_key(|&delimiter| delimiter_count(sample, delimiter))
        .filter(|&delimiter| delimiter_count(sample, delimiter) > 0)
        .unwrap_or(b',')
}

fn delimiter_count(line: &str, delimiter: u8) -> usize {
    let mut quoted = false;
    let mut count = 0;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
            }
            '"' => quoted = !quoted,
            _ if !quoted && ch as u32 == u32::from(delimiter) => count += 1,
            _ => {}
        }
    }
    count
}

fn table_html(headers: Option<&[String]>, rows: &[Vec<String>]) -> String {
    let mut html = String::from("<table>");
    if let Some(headers) = headers {
        html.push_str("<tr>");
        for value in headers {
            html.push_str("<td>");
            html.push_str(&escape_html(&normalize_cell_text(value)));
            html.push_str("</td>");
        }
        html.push_str("</tr>");
    }
    for row in rows {
        html.push_str("<tr>");
        for value in row {
            html.push_str("<td>");
            html.push_str(&escape_html(&normalize_cell_text(value)));
            html.push_str("</td>");
        }
        html.push_str("</tr>");
    }
    html.push_str("</table>");
    html
}

fn normalize_cell_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
