//! Native parser for common Emacs Org-mode blocks.

use crate::documents::elements::{Element, ElementType};
use std::path::Path;

/// Failure while reading or decoding an Org file.
#[derive(Debug)]
pub enum OrgError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
}

impl std::fmt::Display for OrgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read Org document: {error}"),
            Self::Decode(error) => write!(f, "could not decode Org document: {error}"),
        }
    }
}
impl std::error::Error for OrgError {}

/// Parse Org text into titles, paragraphs, list items, code, and table elements.
pub fn partition_org(input: &str) -> Vec<Element> {
    let mut output = Vec::new();
    let mut paragraph: Vec<&str> = Vec::new();
    let mut block: Option<(ElementType, String, String)> = None;
    let mut table: Vec<String> = Vec::new();
    for line in input.lines() {
        let trimmed = line.trim();
        if let Some((kind, terminator, mut content)) = block.take() {
            if trimmed.eq_ignore_ascii_case(&terminator) {
                push_element(&mut output, kind, content.trim_end().to_owned());
            } else {
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(line);
                block = Some((kind, terminator, content));
            }
            continue;
        }
        if let Some((kind, end)) = begin_block(trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            block = Some((kind, end.to_owned(), String::new()));
            continue;
        }
        if trimmed.is_empty() {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            continue;
        }
        if trimmed.starts_with("#+") {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            continue;
        }
        if let Some((depth, title)) = heading(trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            flush_table(&mut output, &mut table);
            let mut element = Element::new(ElementType::Title, title);
            if let Ok(json) = serde_json::to_string(&depth) {
                let _ = element.metadata_mut().set_json("category_depth", &json);
            }
            output.push(element);
            continue;
        }
        if is_table_row(trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            table.push(trimmed.to_owned());
            continue;
        }
        flush_table(&mut output, &mut table);
        if is_list_item(trimmed) {
            flush_paragraph(&mut output, &mut paragraph);
            let text = strip_list_marker(trimmed);
            push_element(&mut output, ElementType::ListItem, text);
        } else {
            paragraph.push(trimmed);
        }
    }
    if let Some((kind, _, content)) = block {
        push_element(&mut output, kind, content.trim_end().to_owned());
    }
    flush_paragraph(&mut output, &mut paragraph);
    flush_table(&mut output, &mut table);
    output
}

/// Read and parse an Org file using BOM-aware or explicit decoding.
pub fn partition_org_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, OrgError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(OrgError::Io)?;
    let text =
        crate::partition::encoding::decode_bytes(&bytes, encoding).map_err(OrgError::Decode)?;
    let mut elements = partition_org(&text);
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
        let _ = element.metadata_mut().set_json("filetype", "\"text/org\"");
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

fn heading(line: &str) -> Option<(usize, String)> {
    let depth = line
        .chars()
        .take_while(|character| *character == '*')
        .count();
    if depth == 0 || !line[depth..].starts_with(' ') {
        return None;
    }
    Some((depth, line[depth..].trim().to_owned()))
}

fn begin_block(line: &str) -> Option<(ElementType, &'static str)> {
    let upper = line.to_ascii_uppercase();
    if upper.starts_with("#+BEGIN_SRC") || upper.starts_with("#+BEGIN_EXAMPLE") {
        Some((
            ElementType::CodeSnippet,
            if upper.starts_with("#+BEGIN_SRC") {
                "#+END_SRC"
            } else {
                "#+END_EXAMPLE"
            },
        ))
    } else {
        None
    }
}

fn is_list_item(line: &str) -> bool {
    line.starts_with("- ")
        || line.starts_with("+ ")
        || line.starts_with("* ")
        || line.split_once(' ').is_some_and(|(marker, _)| {
            marker.strip_suffix('.').is_some_and(|number| {
                !number.is_empty() && number.chars().all(|c| c.is_ascii_digit())
            })
        })
}

fn strip_list_marker(line: &str) -> String {
    line.split_once(' ')
        .map_or(line, |(_, text)| text)
        .trim()
        .to_owned()
}

fn is_table_row(line: &str) -> bool {
    line.starts_with('|') && line.ends_with('|')
}

fn flush_paragraph(output: &mut Vec<Element>, lines: &mut Vec<&str>) {
    if !lines.is_empty() {
        push_element(output, ElementType::NarrativeText, lines.join(" "));
        lines.clear();
    }
}

fn flush_table(output: &mut Vec<Element>, rows: &mut Vec<String>) {
    if !rows.is_empty() {
        push_element(output, ElementType::Table, rows.join("\n"));
        rows.clear();
    }
}

fn push_element(output: &mut Vec<Element>, kind: ElementType, text: String) {
    if !text.trim().is_empty() {
        output.push(Element::new(kind, text));
    }
}
