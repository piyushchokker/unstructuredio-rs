//! Plain text partitioning.
//!
//! This is the first Rust partitioner. Its public input is already decoded text;
//! file decoding and the source package's NLP-backed classifiers are separate
//! parity work.

use crate::documents::elements::{Element, ElementType};
use chrono::{DateTime, Local};
use std::path::Path;

/// An error reading a text document from disk.
#[derive(Debug)]
pub enum TextPartitionError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The source encoding is unknown or the input contains invalid byte sequences.
    Decode(crate::partition::encoding::DecodeError),
}

impl std::fmt::Display for TextPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read text document: {error}"),
            Self::Decode(error) => write!(f, "could not decode text document: {error}"),
        }
    }
}

impl std::error::Error for TextPartitionError {}

/// Read a UTF-8 text file and partition it, recording its path in element metadata.
pub fn partition_text_file(path: impl AsRef<Path>) -> Result<Vec<Element>, TextPartitionError> {
    partition_text_file_with_encoding(path, None)
}

/// Read and partition a text file using an explicit encoding when supplied.
pub fn partition_text_file_with_encoding(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, TextPartitionError> {
    partition_text_file_with_options(path, encoding, &TextOptions::default())
}

/// Read and partition a text file with explicit encoding and grouping options.
pub fn partition_text_file_with_options(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
    options: &TextOptions,
) -> Result<Vec<Element>, TextPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(TextPartitionError::Io)?;
    let text = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(TextPartitionError::Decode)?;
    let mut elements = partition_text_with_options(&text, options);
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
        if let Ok(modified) = std::fs::metadata(path).and_then(|metadata| metadata.modified()) {
            let formatted = DateTime::<Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string();
            if let Ok(value) = serde_json::to_string(&formatted) {
                let _ = element.metadata_mut().set_json("last_modified", &value);
            }
        }
        let _ = element
            .metadata_mut()
            .set_json("filetype", "\"text/plain\"");
    }
    Ok(elements)
}

/// Options controlling plain text partitioning.
#[derive(Clone, Debug)]
pub struct TextOptions {
    /// Debug-only source label retained in metadata in the Python implementation.
    pub detection_origin: Option<String>,
    /// Preserve each non-empty line as its own paragraph instead of joining
    /// adjacent lines within a paragraph.
    pub preserve_lines: bool,
    /// Optional custom function that returns the document's paragraph strings.
    /// When set, this takes precedence over `preserve_lines` and automatic grouping.
    pub paragraph_grouper: Option<fn(&str) -> Vec<String>>,
}

impl Default for TextOptions {
    fn default() -> Self {
        Self {
            detection_origin: Some("text".to_owned()),
            preserve_lines: false,
            paragraph_grouper: None,
        }
    }
}

/// Partition decoded text into document elements.
///
/// Empty or whitespace-only input yields an empty vector. The default grouper
/// chooses between line-wise and broken-paragraph grouping using blank-line
/// frequency. Category selection is a lightweight approximation; the source's
/// tokenizer and POS tagger are not yet ported.
pub fn partition_text(text: &str) -> Vec<Element> {
    partition_text_with_options(text, &TextOptions::default())
}

/// Partition decoded text with explicit grouping and metadata options.
pub fn partition_text_with_options(text: &str, options: &TextOptions) -> Vec<Element> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let paragraphs = if let Some(grouper) = options.paragraph_grouper {
        grouper(text)
    } else if options.preserve_lines {
        nonempty_lines(text)
    } else {
        auto_group(text)
    };
    paragraphs
        .into_iter()
        .filter(|paragraph| !paragraph.is_empty() && !is_empty_bullet(paragraph))
        .map(|paragraph| {
            let mut element = Element::new(classify(&paragraph), clean_bullet(&paragraph));
            if let Some(origin) = options.detection_origin.as_deref()
                && let Ok(json) = serde_json::to_string(origin)
            {
                let _ = element.metadata_mut().set_json("detection_origin", &json);
            }
            let _ = element
                .metadata_mut()
                .set_json("filetype", "\"text/plain\"");
            element
        })
        .collect()
}

fn nonempty_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

fn auto_group(text: &str) -> Vec<String> {
    crate::cleaners::core::auto_paragraph_grouper(text)
        .split("\n\n")
        .map(str::trim)
        .filter(|paragraph| !paragraph.is_empty())
        .map(str::to_owned)
        .collect()
}

fn bullet_start(text: &str) -> Option<usize> {
    let trimmed = text.trim_start();
    let indent = text.len() - trimmed.len();
    let first = trimmed.chars().next()?;
    let remainder = &trimmed[first.len_utf8()..];
    let next = remainder.chars().next();
    if crate::cleaners::core::is_bullet_glyph(first)
        && (!matches!(first, '-' | '–') || next.is_none_or(char::is_whitespace))
        && !next.is_some_and(crate::cleaners::core::is_bullet_glyph)
    {
        return Some(indent + first.len_utf8());
    }
    None
}

fn is_empty_bullet(text: &str) -> bool {
    bullet_start(text).is_some_and(|end| text[end..].trim().is_empty())
}

pub(crate) fn clean_bullet(text: &str) -> String {
    crate::cleaners::core::clean_bullets(text)
}

pub(crate) fn classify(text: &str) -> ElementType {
    classify_with_languages(text, &["eng"])
}

pub(crate) fn classify_with_languages(text: &str, languages: &[&str]) -> ElementType {
    if crate::partition::text_type::is_bulleted_text(text) {
        ElementType::ListItem
    } else if crate::partition::text_type::is_email_address(text) {
        ElementType::EmailAddress
    } else if crate::partition::text_type::is_us_city_state_zip(text) {
        ElementType::Address
    } else if crate::partition::text_type::is_possible_numbered_list(text) {
        ElementType::ListItem
    } else if crate::partition::text_type::is_possible_narrative_text_for_languages(
        text, 0.5, 0.5, languages,
    ) {
        ElementType::NarrativeText
    } else if crate::partition::text_type::is_possible_title_for_languages(text, 12, 0.5, languages)
    {
        ElementType::Title
    } else {
        ElementType::Text
    }
}

pub(crate) fn is_us_city_state_zip(text: &str) -> bool {
    address_regex().is_match(text.trim())
}

fn address_regex() -> &'static regex::Regex {
    static REGEX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    REGEX.get_or_init(|| {
        regex::Regex::new(concat!(
            r"(?i)^(?:[A-Z][a-z.-]{1,15}[ ]?){1,5},\s?",
            r"(?:Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|",
            r"Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|",
            r"Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|",
            r"Nebraska|Nevada|New[ ]Hampshire|New[ ]Jersey|New[ ]Mexico|New[ ]York|",
            r"North[ ]Carolina|North[ ]Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode[ ]Island|",
            r"South[ ]Carolina|South[ ]Dakota|Tennessee|Texas|Utah|Vermont|Virginia|",
            r"Washington|West[ ]Virginia|Wisconsin|Wyoming|AL|AK|AS|AZ|AR|CA|CO|CT|DE|DC|",
            r"FM|FL|GA|GU|HI|ID|IL|IN|IA|KS|KY|LA|ME|MH|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|",
            r"NJ|NM|NY|NC|ND|MP|OH|OK|OR|PW|PA|PR|RI|SC|SD|TN|TX|UT|VT|VI|VA|WA|WV|WI|WY)",
            r"(?:, |\s)?\b\d{5}(?:-\d{4})?\b$"
        ))
        .expect("valid static ZIP address regex")
    })
}
