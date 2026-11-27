//! Native parser for common reStructuredText document blocks.

use crate::documents::elements::{Element, ElementType};
use std::path::Path;

/// Failure while reading or decoding an RST file.
#[derive(Debug)]
pub enum RstError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
}
impl std::fmt::Display for RstError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read RST document: {error}"),
            Self::Decode(error) => write!(f, "could not decode RST document: {error}"),
        }
    }
}
impl std::error::Error for RstError {}

/// Parse common reStructuredText syntax into document elements.
pub fn partition_rst(input: &str) -> Vec<Element> {
    let lines = input.lines().collect::<Vec<_>>();
    let mut output = Vec::new();
    let mut paragraph = Vec::new();
    let mut table = Vec::new();
    let mut index = 0;
    while index < lines.len() {
        let line = lines[index];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            index += 1;
            continue;
        }
        if index + 1 < lines.len() && is_heading_underline(lines[index + 1].trim(), trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            let depth = match lines[index + 1].trim().chars().next().unwrap_or('=') {
                '=' => 1,
                '-' => 2,
                '~' => 3,
                '^' => 4,
                _ => 5,
            };
            let mut heading = Element::new(ElementType::Title, trimmed.to_owned());
            if let Ok(json) = serde_json::to_string(&depth) {
                let _ = heading.metadata_mut().set_json("category_depth", &json);
            }
            output.push(heading);
            index += 2;
            continue;
        }
        if trimmed.starts_with(".. code-block::")
            || trimmed.starts_with(".. sourcecode::")
            || trimmed == "::"
        {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            index += 1;
            if index < lines.len() && lines[index].trim().is_empty() {
                index += 1;
            }
            let mut code = Vec::new();
            while index < lines.len()
                && (lines[index].starts_with(' ') || lines[index].starts_with('\t'))
            {
                code.push(lines[index].trim_start());
                index += 1;
            }
            if !code.is_empty() {
                output.push(Element::new(ElementType::CodeSnippet, code.join("\n")));
            }
            continue;
        }
        if is_table_line(trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            table.push(trimmed.to_owned());
            index += 1;
            continue;
        }
        flush_table(&mut output, &mut table);
        if is_list_item(trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            output.push(Element::new(
                ElementType::ListItem,
                strip_list_marker(trimmed),
            ));
            index += 1;
            continue;
        }
        paragraph.push(trimmed);
        index += 1;
    }
    flush_paragraph(&mut output, &mut paragraph);
    flush_table(&mut output, &mut table);
    output
}

/// Read and parse an RST file using an explicit or detected text encoding.
pub fn partition_rst_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, RstError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(RstError::Io)?;
    let text =
        crate::partition::encoding::decode_bytes(&bytes, encoding).map_err(RstError::Decode)?;
    let mut elements = partition_rst(&text);
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
        let _ = element
            .metadata_mut()
            .set_json("filetype", "\"text/x-rst\"");
        if let Ok(modified) = std::fs::metadata(path).and_then(|meta| meta.modified()) {
            let value = chrono::DateTime::<chrono::Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string();
            if let Ok(json) = serde_json::to_string(&value) {
                let _ = element.metadata_mut().set_json("last_modified", &json);
            }
        }
    }
    Ok(elements)
}

fn is_heading_underline(underline: &str, title: &str) -> bool {
    let Some(marker) = underline.chars().next() else {
        return false;
    };
    matches!(
        marker,
        '=' | '-' | '~' | '^' | '"' | '`' | ':' | '+' | '#' | '*'
    ) && underline.chars().all(|character| character == marker)
        && underline.chars().count() >= title.chars().count()
}

fn is_table_line(line: &str) -> bool {
    line.starts_with('|') && line.ends_with('|')
        || line.starts_with('+') && line.ends_with('+') && line.contains('-')
        || line.starts_with('=') && line.contains('=') && line.contains('+')
}

fn is_list_item(line: &str) -> bool {
    ["- ", "* ", "+ ", "• "]
        .iter()
        .any(|prefix| line.starts_with(prefix))
        || line.split_once(' ').is_some_and(|(marker, _)| {
            let number = marker.trim_end_matches(['.', ')']);
            !number.is_empty()
                && number
                    .chars()
                    .all(|ch| ch.is_ascii_digit() || ch.is_ascii_alphabetic())
                && (marker.ends_with('.') || marker.ends_with(')'))
        })
}

fn strip_list_marker(line: &str) -> String {
    line.split_once(' ')
        .map_or(line, |(_, item)| item)
        .trim()
        .to_owned()
}

fn flush_paragraph(output: &mut Vec<Element>, lines: &mut Vec<&str>) {
    if !lines.is_empty() {
        output.push(Element::new(ElementType::NarrativeText, lines.join(" ")));
        lines.clear();
    }
}

fn flush_table(output: &mut Vec<Element>, rows: &mut Vec<String>) {
    if !rows.is_empty() {
        output.push(Element::new(ElementType::Table, rows.join("\n")));
        rows.clear();
    }
}
