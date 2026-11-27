//! Markdown partitioning using a native Rust Markdown parser.

use crate::documents::elements::Element;
use chrono::{DateTime, Local};
use pulldown_cmark::{Options, Parser};
use std::path::Path;

/// Error reading a Markdown file.
#[derive(Debug)]
pub enum MarkdownPartitionError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
}

/// Markdown extensions with corresponding support in the Rust renderer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MarkdownExtension {
    /// Parse pipe-delimited tables. Enabled by default.
    Tables,
    /// Enable Python-Markdown's default fenced code extension. Fenced code is
    /// part of CommonMark and is always parsed by the Rust renderer.
    FencedCode,
    /// Parse footnote references and definitions.
    Footnotes,
    /// Parse `~~strikethrough~~` spans.
    Strikethrough,
    /// Parse GitHub-style task list markers.
    TaskLists,
    /// Apply smart punctuation transformations.
    SmartPunctuation,
    /// Parse heading IDs and attributes.
    HeadingAttributes,
}

/// Options for Markdown parsing.
#[derive(Clone, Debug)]
pub struct MarkdownOptions {
    /// Extensions to enable. Defaults to tables and fenced code, matching
    /// Python-Markdown's default extension list.
    pub extensions: Vec<MarkdownExtension>,
}

impl Default for MarkdownOptions {
    fn default() -> Self {
        Self {
            extensions: vec![MarkdownExtension::Tables, MarkdownExtension::FencedCode],
        }
    }
}

impl std::fmt::Display for MarkdownPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read Markdown document: {error}"),
            Self::Decode(error) => write!(f, "could not decode Markdown document: {error}"),
        }
    }
}

impl std::error::Error for MarkdownPartitionError {}

/// Read and partition a UTF-8 Markdown file, recording its path in metadata.
pub fn partition_md_file(path: impl AsRef<Path>) -> Result<Vec<Element>, MarkdownPartitionError> {
    partition_md_file_with_encoding(path, None)
}

/// Read and partition a Markdown file with an optional explicit encoding.
pub fn partition_md_file_with_encoding(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, MarkdownPartitionError> {
    partition_md_file_with_options(path, encoding, &MarkdownOptions::default())
}

/// Read and partition a Markdown file with encoding and extension options.
pub fn partition_md_file_with_options(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
    options: &MarkdownOptions,
) -> Result<Vec<Element>, MarkdownPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(MarkdownPartitionError::Io)?;
    let text = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(MarkdownPartitionError::Decode)?;
    let mut elements = partition_md_with_options(&text, options);
    let modified = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|modified| {
            DateTime::<Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string()
        });
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
        if let Some(modified) = &modified
            && let Ok(value) = serde_json::to_string(modified)
        {
            let _ = element.metadata_mut().set_json("last_modified", &value);
        }
    }
    Ok(elements)
}

/// Convert Markdown text into document elements.
///
/// Markdown is rendered to HTML with the table extension enabled, then sent
/// through the shared HTML partitioner. This preserves table, link, image-alt,
/// and heading metadata in the same way as the Python partitioner pipeline.
pub fn partition_md(markdown: &str) -> Vec<Element> {
    partition_md_with_options(markdown, &MarkdownOptions::default())
}

/// Convert Markdown text to elements using the selected built-in extensions.
pub fn partition_md_with_options(
    markdown: &str,
    markdown_options: &MarkdownOptions,
) -> Vec<Element> {
    let mut options = Options::empty();
    for extension in &markdown_options.extensions {
        match extension {
            MarkdownExtension::Tables => {
                options.insert(Options::ENABLE_TABLES);
            }
            MarkdownExtension::FencedCode => {}
            MarkdownExtension::Footnotes => {
                options.insert(Options::ENABLE_FOOTNOTES);
            }
            MarkdownExtension::Strikethrough => {
                options.insert(Options::ENABLE_STRIKETHROUGH);
            }
            MarkdownExtension::TaskLists => {
                options.insert(Options::ENABLE_TASKLISTS);
            }
            MarkdownExtension::SmartPunctuation => {
                options.insert(Options::ENABLE_SMART_PUNCTUATION);
            }
            MarkdownExtension::HeadingAttributes => {
                options.insert(Options::ENABLE_HEADING_ATTRIBUTES);
            }
        }
    }
    let mut html = String::new();
    pulldown_cmark::html::push_html(&mut html, Parser::new_ext(markdown, options));
    let mut output = crate::partition::html::partition_html_with_options(
        &html,
        &crate::partition::html::HtmlOptions {
            detection_origin: Some("md".to_owned()),
            ..crate::partition::html::HtmlOptions::default()
        },
    );
    for element in &mut output {
        let _ = element
            .metadata_mut()
            .set_json("filetype", "\"text/markdown\"");
    }
    output
}
