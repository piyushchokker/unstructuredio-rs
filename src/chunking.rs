//! Character-based chunking of sequential document elements.
//!
//! This module ports the baseline `chunk_elements` strategy. Token budgets,
//! token budgets, separator-aware overlap, explicit section metadata boundaries,
//! and table-aware splits are not implemented yet.

use crate::documents::elements::{ConsolidationStrategy, Element, ElementMetadata, ElementType};
use serde_json::{Map, Value};

/// Limits for baseline character-based chunking.
#[derive(Clone, Copy, Debug)]
pub struct ChunkOptions {
    /// Hard maximum length. Oversized elements are split at this boundary.
    pub max_characters: usize,
    /// Preferred chunk length. Defaults to `max_characters`.
    pub new_after_n_chars: Option<usize>,
    /// Text between adjacent element texts.
    pub text_separator: &'static str,
    /// Keep tables in chunks of their own.
    pub isolate_tables: bool,
    /// Pass table elements through without splitting their content.
    pub skip_table_chunking: bool,
    /// Repeat this many trailing characters at the start of the next split chunk.
    pub overlap: usize,
    /// Apply the overlap at ordinary element boundaries as well.
    pub overlap_all: bool,
    /// Preserve source elements in the compressed `orig_elements` metadata field.
    pub include_orig_elements: bool,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            max_characters: 500,
            new_after_n_chars: None,
            text_separator: "\n\n",
            isolate_tables: true,
            skip_table_chunking: false,
            overlap: 0,
            overlap_all: false,
            include_orig_elements: true,
        }
    }
}

/// Invalid options passed to [`chunk_elements`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkError {
    ZeroMaximum,
    SoftMaximumExceedsHardMaximum,
    OverlapExceedsMaximum,
    SkipTableRequiresIsolation,
}

impl std::fmt::Display for ChunkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroMaximum => f.write_str("max_characters must be greater than zero"),
            Self::SoftMaximumExceedsHardMaximum => {
                f.write_str("new_after_n_chars cannot exceed max_characters")
            }
            Self::OverlapExceedsMaximum => f.write_str("overlap must be less than max_characters"),
            Self::SkipTableRequiresIsolation => {
                f.write_str("skip_table_chunking requires isolate_tables")
            }
        }
    }
}
impl std::error::Error for ChunkError {}

/// Pack elements into composite chunks using Unicode character counts.
pub fn chunk_elements(
    elements: &[Element],
    options: ChunkOptions,
) -> Result<Vec<Element>, ChunkError> {
    if options.max_characters == 0 {
        return Err(ChunkError::ZeroMaximum);
    }
    if options.overlap >= options.max_characters {
        return Err(ChunkError::OverlapExceedsMaximum);
    }
    if options.skip_table_chunking && !options.isolate_tables {
        return Err(ChunkError::SkipTableRequiresIsolation);
    }
    let soft_max = options
        .new_after_n_chars
        .unwrap_or(options.max_characters)
        .min(options.max_characters);
    if options
        .new_after_n_chars
        .is_some_and(|soft| soft > options.max_characters)
    {
        return Err(ChunkError::SoftMaximumExceedsHardMaximum);
    }

    let mut output = Vec::new();
    let mut current: Vec<Element> = Vec::new();
    let mut current_len = 0;
    let mut overlap_prefix = String::new();
    for element in elements {
        let is_table = matches!(element.kind(), ElementType::Table | ElementType::TableChunk);
        if options.isolate_tables && is_table {
            flush(&mut output, &mut current, &mut overlap_prefix, options);
            overlap_prefix.clear();
            if options.skip_table_chunking {
                let mut table = element.clone();
                if options.include_orig_elements {
                    set_orig_elements(&mut table, std::slice::from_ref(element));
                }
                output.push(table);
            } else if element.text().chars().count() > options.max_characters {
                split_element(
                    element,
                    options.max_characters,
                    options.overlap,
                    options.include_orig_elements,
                    &mut output,
                );
            } else {
                let mut table = element.clone();
                if options.include_orig_elements {
                    set_orig_elements(&mut table, std::slice::from_ref(element));
                }
                output.push(table);
            }
            current_len = 0;
            continue;
        }
        if options.isolate_tables
            && current
                .iter()
                .any(|e| matches!(e.kind(), ElementType::Table | ElementType::TableChunk))
        {
            flush(&mut output, &mut current, &mut overlap_prefix, options);
            overlap_prefix.clear();
            current_len = 0;
        }

        let element_len = element.text().chars().count();
        if current.is_empty()
            && !overlap_prefix.is_empty()
            && overlap_prefix.chars().count() + element_len > options.max_characters
        {
            overlap_prefix.clear();
            current_len = 0;
        }
        let sep_len =
            usize::from(current.iter().any(|e| !e.text().is_empty()) && !element.text().is_empty())
                * options.text_separator.chars().count();
        let combined_len = current_len + sep_len + element_len;
        if !current.is_empty() && (current_len >= soft_max || combined_len > options.max_characters)
        {
            flush(&mut output, &mut current, &mut overlap_prefix, options);
            current_len = overlap_prefix.chars().count();
        }
        if element_len > options.max_characters {
            flush(&mut output, &mut current, &mut overlap_prefix, options);
            split_element(
                element,
                options.max_characters,
                options.overlap,
                options.include_orig_elements,
                &mut output,
            );
            if options.overlap_all {
                overlap_prefix = output
                    .last()
                    .map_or_else(String::new, |chunk| tail(chunk.text(), options.overlap));
            }
            current_len = overlap_prefix.chars().count();
        } else {
            let separator = usize::from(
                current.iter().any(|e| !e.text().is_empty()) && !element.text().is_empty(),
            ) * options.text_separator.chars().count();
            current_len += separator + element_len;
            current.push(element.clone());
        }
    }
    flush(&mut output, &mut current, &mut overlap_prefix, options);
    Ok(output)
}

/// Chunk by title sections, optionally ending sections when page numbers advance.
///
/// A title element begins its own section. Small adjacent section chunks can be
/// recombined up to the configured threshold, matching the upstream strategy's
/// default behavior in character-counting mode.
pub fn chunk_by_title(
    elements: &[Element],
    options: ChunkOptions,
    combine_text_under_n_chars: Option<usize>,
    multipage_sections: bool,
) -> Result<Vec<Element>, ChunkError> {
    let soft_max = options
        .new_after_n_chars
        .unwrap_or(options.max_characters)
        .min(options.max_characters);
    let combine_limit = combine_text_under_n_chars
        .unwrap_or(options.max_characters)
        .min(soft_max);
    if combine_text_under_n_chars.is_some_and(|limit| limit > options.max_characters) {
        return Err(ChunkError::SoftMaximumExceedsHardMaximum);
    }
    let mut section_chunks = Vec::new();
    let mut section = Vec::new();
    let mut current_page = 1_i64;
    let mut first = true;
    for element in elements {
        let page = element.metadata().page_number();
        let next_page = if first {
            first = false;
            if let Some(page) = page {
                current_page = page;
            }
            false
        } else if !multipage_sections && let Some(page) = page {
            if page != current_page {
                current_page = page;
                true
            } else {
                false
            }
        } else {
            false
        };
        let title_boundary = element.kind() == ElementType::Title && !section.is_empty();
        if title_boundary || next_page {
            section_chunks.extend(chunk_elements(&section, options)?);
            section.clear();
        }
        section.push(element.clone());
    }
    if !section.is_empty() {
        section_chunks.extend(chunk_elements(&section, options)?);
    }
    if combine_limit == 0 || section_chunks.len() < 2 {
        return Ok(section_chunks);
    }
    let mut combined: Vec<Element> = Vec::new();
    for chunk in section_chunks {
        if let Some(previous) = combined.last_mut() {
            let previous_len = previous.text().chars().count();
            let joined_len = previous_len
                + options.text_separator.chars().count()
                + chunk.text().chars().count();
            let contains_table =
                matches!(
                    previous.kind(),
                    ElementType::Table | ElementType::TableChunk
                ) || matches!(chunk.kind(), ElementType::Table | ElementType::TableChunk);
            if !contains_table
                && previous_len < combine_limit
                && joined_len <= options.max_characters
            {
                let text = format!(
                    "{}{}{}",
                    previous.text(),
                    options.text_separator,
                    chunk.text()
                );
                let metadata = consolidate_metadata(&[previous.clone(), chunk.clone()]);
                let mut original_elements = extract_orig_elements(previous);
                original_elements.extend(extract_orig_elements(&chunk));
                previous.set_text(text);
                previous.metadata_mut().update_from(&metadata);
                if options.include_orig_elements && !original_elements.is_empty() {
                    set_orig_elements(previous, &original_elements);
                }
                continue;
            }
        }
        combined.push(chunk);
    }
    Ok(combined)
}

fn split_element(
    element: &Element,
    max: usize,
    overlap: usize,
    include_orig_elements: bool,
    output: &mut Vec<Element>,
) {
    let chars: Vec<char> = element.text().chars().collect();
    let mut start = 0;
    while start < chars.len() {
        let mut end = (start + max).min(chars.len());
        if end < chars.len()
            && let Some(boundary) = (start..end)
                .rev()
                .find(|index| matches!(chars[*index], '\n' | ' '))
            && boundary > start
        {
            end = boundary;
        }
        let text: String = chars[start..end].iter().collect();
        let mut chunk = Element::new(ElementType::CompositeElement, text.trim().to_owned());
        chunk.metadata_mut().update_from(element.metadata());
        if include_orig_elements && chars.len() <= 1_000_000 {
            set_orig_elements(&mut chunk, std::slice::from_ref(element));
        }
        output.push(chunk);
        if end == chars.len() {
            break;
        }
        let next = (end.saturating_sub(overlap)).max(start + 1);
        start = if next == end && matches!(chars[end], '\n' | ' ') {
            end + 1
        } else {
            next
        };
    }
}

fn flush(
    output: &mut Vec<Element>,
    elements: &mut Vec<Element>,
    prefix: &mut String,
    options: ChunkOptions,
) {
    if elements.is_empty() {
        return;
    }
    let text = elements
        .iter()
        .map(Element::text)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(options.text_separator);
    let text = format!("{}{text}", prefix);
    let mut chunk = Element::new(ElementType::CompositeElement, text);
    chunk
        .metadata_mut()
        .update_from(&consolidate_metadata(elements));
    if options.include_orig_elements
        && elements
            .iter()
            .map(|element| element.text().chars().count())
            .sum::<usize>()
            <= 1_000_000
    {
        set_orig_elements(&mut chunk, elements);
    }
    *prefix = if options.overlap_all {
        tail(chunk.text(), options.overlap)
    } else {
        String::new()
    };
    output.push(chunk);
    elements.clear();
}

fn tail(text: &str, count: usize) -> String {
    let chars = text.chars().collect::<Vec<_>>();
    chars[chars.len().saturating_sub(count)..].iter().collect()
}

fn set_orig_elements(chunk: &mut Element, elements: &[Element]) {
    let _ = chunk.metadata_mut().set_orig_elements(elements);
}

fn extract_orig_elements(chunk: &Element) -> Vec<Element> {
    chunk
        .metadata()
        .orig_elements()
        .ok()
        .flatten()
        .unwrap_or_default()
}

fn consolidate_metadata(elements: &[Element]) -> ElementMetadata {
    let mut output = ElementMetadata::new();
    let mut merged = Map::new();
    let records = elements
        .iter()
        .filter_map(|element| element.metadata().fields_json().ok())
        .filter_map(|json| serde_json::from_str::<Value>(&json).ok())
        .filter_map(|value| value.as_object().cloned())
        .collect::<Vec<_>>();
    for &(field, strategy) in ConsolidationStrategy::field_strategies() {
        let values = records
            .iter()
            .filter_map(|record| record.get(field))
            .collect::<Vec<_>>();
        let value = match strategy {
            ConsolidationStrategy::Drop => None,
            ConsolidationStrategy::First => values.first().map(|value| (*value).clone()),
            ConsolidationStrategy::StringConcatenate => {
                let strings = values
                    .iter()
                    .filter_map(|value| value.as_str())
                    .collect::<Vec<_>>();
                (!strings.is_empty()).then(|| Value::String(strings.join("\n\n")))
            }
            ConsolidationStrategy::ListConcatenate | ConsolidationStrategy::ListUnique => {
                let mut result = Vec::new();
                for value in values.iter().filter_map(|value| value.as_array()) {
                    for item in value {
                        if strategy == ConsolidationStrategy::ListConcatenate
                            || !result.contains(item)
                        {
                            result.push(item.clone());
                        }
                    }
                }
                (!result.is_empty()).then_some(Value::Array(result))
            }
            ConsolidationStrategy::DictListUnique => {
                let mut merged = Map::new();
                for value in values {
                    let Some(fields) = value.as_object() else {
                        continue;
                    };
                    for (name, entries) in fields {
                        let Some(entries) = entries.as_array() else {
                            continue;
                        };
                        let target = merged
                            .entry(name.clone())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        let Some(target) = target.as_array_mut() else {
                            continue;
                        };
                        for entry in entries {
                            if !target.contains(entry) {
                                target.push(entry.clone());
                            }
                        }
                    }
                }
                (!merged.is_empty()).then_some(Value::Object(merged))
            }
        };
        if let Some(value) = value {
            merged.insert(field.to_owned(), value);
        }
    }
    for (field, value) in merged {
        if let Ok(json) = serde_json::to_string(&value) {
            let _ = output.set_json(field, &json);
        }
    }
    output
}
