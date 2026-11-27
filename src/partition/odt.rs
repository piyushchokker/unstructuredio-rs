//! Native OpenDocument Text (ODT) XML extraction.

use crate::documents::elements::{Element, ElementType};
use quick_xml::events::Event;
use quick_xml::{Reader, escape::resolve_predefined_entity};
use std::io::Read;
use std::path::Path;

/// ODT extraction settings.
#[derive(Clone, Debug, Default)]
pub struct OdtOptions {
    /// Attach a basic HTML representation to extracted tables.
    pub infer_table_structure: bool,
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
}

/// Error reading or parsing an ODT package.
#[derive(Debug)]
pub enum OdtPartitionError {
    Io(std::io::Error),
    Zip(zip::result::ZipError),
    Xml(String),
    MissingContent,
}
impl std::fmt::Display for OdtPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read ODT document: {error}"),
            Self::Zip(error) => write!(f, "invalid ODT package: {error}"),
            Self::Xml(error) => write!(f, "invalid ODT XML: {error}"),
            Self::MissingContent => f.write_str("ODT package has no content.xml part"),
        }
    }
}
impl std::error::Error for OdtPartitionError {}

/// Extract text and table elements from ODT bytes.
pub fn partition_odt(
    bytes: &[u8],
    options: &OdtOptions,
) -> Result<Vec<Element>, OdtPartitionError> {
    let mut archive =
        zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(OdtPartitionError::Zip)?;
    let mut content = archive
        .by_name("content.xml")
        .map_err(|error| match error {
            zip::result::ZipError::FileNotFound => OdtPartitionError::MissingContent,
            other => OdtPartitionError::Zip(other),
        })?;
    let mut source = String::new();
    content
        .read_to_string(&mut source)
        .map_err(OdtPartitionError::Io)?;
    drop(content);
    let root = parse_xml(&source)?;
    let mut elements = Vec::new();
    if let Some(body) = root.descendant("text") {
        extract_blocks(body, false, options, &mut elements);
    }
    for element in &mut elements {
        let metadata = element.metadata_mut();
        set_string(
            metadata,
            "filetype",
            "application/vnd.oasis.opendocument.text",
        );
        set_string(metadata, "detection_origin", "odt");
        if let Some(value) = options
            .metadata_last_modified
            .as_deref()
            .filter(|value| !value.is_empty())
        {
            set_string(metadata, "last_modified", value);
        }
    }
    Ok(elements)
}

/// Read and partition an `.odt` file, setting source and modification metadata.
pub fn partition_odt_file(
    path: impl AsRef<Path>,
    options: &OdtOptions,
) -> Result<Vec<Element>, OdtPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(OdtPartitionError::Io)?;
    let mut elements = partition_odt(&bytes, options)?;
    let modified = options
        .metadata_last_modified
        .as_deref()
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::fs::metadata(path)
                .ok()
                .and_then(|metadata| metadata.modified().ok())
                .map(|time| {
                    chrono::DateTime::<chrono::Utc>::from(time)
                        .to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
                })
        });
    for element in &mut elements {
        let metadata = element.metadata_mut();
        metadata.set_filename(Some(path));
        if let Some(value) = &modified {
            set_string(metadata, "last_modified", value);
        }
    }
    Ok(elements)
}

#[derive(Debug, Default)]
struct Node {
    name: String,
    attrs: Vec<(String, String)>,
    text: String,
    children: Vec<Node>,
}
impl Node {
    fn local(&self) -> &str {
        self.name.rsplit(':').next().unwrap_or(&self.name)
    }
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(key, _)| key.rsplit(':').next() == Some(name))
            .map(|(_, value)| value.as_str())
    }
    fn descendants<'a>(&'a self, name: &str) -> Vec<&'a Node> {
        let mut found = Vec::new();
        for child in &self.children {
            if child.local() == name {
                found.push(child);
            }
            found.extend(child.descendants(name));
        }
        found
    }
    fn descendant<'a>(&'a self, name: &str) -> Option<&'a Node> {
        self.descendants(name).into_iter().next()
    }
}

fn parse_xml(source: &str) -> Result<Node, OdtPartitionError> {
    let mut reader = Reader::from_str(source);
    let mut stack = Vec::<Node>::new();
    let mut root = Node::default();
    loop {
        match reader
            .read_event()
            .map_err(|error| OdtPartitionError::Xml(error.to_string()))?
        {
            Event::Start(start) => {
                let mut node = Node {
                    name: start.name().as_ref().to_owned(),
                    ..Node::default()
                };
                for attribute in start.attributes().with_checks(false) {
                    let attribute =
                        attribute.map_err(|error| OdtPartitionError::Xml(error.to_string()))?;
                    node.attrs.push((
                        attribute.key.as_ref().to_owned(),
                        attribute.value.as_ref().to_owned(),
                    ));
                }
                stack.push(node);
            }
            Event::Empty(start) => {
                let mut node = Node {
                    name: start.name().as_ref().to_owned(),
                    ..Node::default()
                };
                for attribute in start.attributes().with_checks(false) {
                    let attribute =
                        attribute.map_err(|error| OdtPartitionError::Xml(error.to_string()))?;
                    node.attrs.push((
                        attribute.key.as_ref().to_owned(),
                        attribute.value.as_ref().to_owned(),
                    ));
                }
                append(&mut stack, &mut root, node);
            }
            Event::End(_) => {
                let node = stack
                    .pop()
                    .ok_or_else(|| OdtPartitionError::Xml("unexpected closing tag".into()))?;
                append(&mut stack, &mut root, node);
            }
            Event::Text(text) => {
                if let Some(node) = stack.last_mut() {
                    node.text.push_str(text.xml10_content().as_ref());
                }
            }
            Event::CData(text) => {
                if let Some(node) = stack.last_mut() {
                    node.text.push_str(text.xml10_content().as_ref());
                }
            }
            Event::GeneralRef(reference) => {
                if let Some(node) = stack.last_mut() {
                    let value = reference
                        .resolve_char_ref()
                        .ok()
                        .flatten()
                        .map(|c| c.to_string())
                        .or_else(|| {
                            resolve_predefined_entity(reference.as_ref()).map(str::to_owned)
                        })
                        .unwrap_or_else(|| format!("&{};", reference.as_ref()));
                    node.text.push_str(&value);
                }
            }
            Event::Eof => break,
            _ => (),
        }
    }
    if !stack.is_empty() {
        return Err(OdtPartitionError::Xml("unclosed XML element".into()));
    }
    Ok(root)
}
fn append(stack: &mut [Node], root: &mut Node, node: Node) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    } else {
        root.children.push(node);
    }
}

fn extract_blocks(parent: &Node, in_list: bool, options: &OdtOptions, output: &mut Vec<Element>) {
    for child in &parent.children {
        match child.local() {
            "p" | "h" => {
                let text = paragraph_text(child).trim().to_owned();
                if text.is_empty() {
                    continue;
                }
                let mut element = if child.local() == "h" {
                    Element::new(ElementType::Title, text)
                } else if in_list
                    || child
                        .attr("style-name")
                        .is_some_and(|style| style.to_ascii_lowercase().contains("list"))
                {
                    Element::new(ElementType::ListItem, text)
                } else {
                    crate::partition::text::partition_text(&text)
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| Element::new(ElementType::Text, text))
                };
                if child.local() == "h" {
                    let depth = child
                        .attr("outline-level")
                        .and_then(|value| value.parse::<u32>().ok())
                        .map(|level| level.saturating_sub(1))
                        .unwrap_or(0);
                    set_json(element.metadata_mut(), "category_depth", &depth.to_string());
                }
                output.push(element);
            }
            "list" => extract_blocks(child, true, options, output),
            "table" => output.push(table_element(child, options.infer_table_structure)),
            _ => extract_blocks(child, in_list, options, output),
        }
    }
}

fn paragraph_text(node: &Node) -> String {
    fn collect(node: &Node, output: &mut String) {
        match node.local() {
            "s" => {
                let count = node
                    .attr("c")
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(1)
                    .min(1000);
                output.extend(std::iter::repeat_n(' ', count));
            }
            "tab" => output.push('\t'),
            "line-break" => output.push('\n'),
            _ if node.children.is_empty() => output.push_str(&node.text),
            _ => {
                for child in &node.children {
                    collect(child, output);
                }
            }
        }
    }
    let mut text = String::new();
    collect(node, &mut text);
    text
}

fn table_element(table: &Node, include_html: bool) -> Element {
    fn collect_rows<'a>(node: &'a Node, rows: &mut Vec<&'a Node>) {
        for child in &node.children {
            if child.local() == "table-row" {
                rows.push(child);
            } else if child.local() != "table" {
                collect_rows(child, rows);
            }
        }
    }
    let mut table_rows = Vec::new();
    collect_rows(table, &mut table_rows);
    let rows: Vec<Vec<String>> = table_rows
        .into_iter()
        .map(|row| {
            row.children
                .iter()
                .filter(|child| matches!(child.local(), "table-cell" | "covered-table-cell"))
                .map(|cell| {
                    cell.descendants("p")
                        .into_iter()
                        .map(|paragraph| paragraph_text(paragraph).trim().to_owned())
                        .filter(|text| !text.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .collect()
        })
        .collect();
    let text = rows
        .iter()
        .flatten()
        .filter(|cell| !cell.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let mut element = Element::new(ElementType::Table, text);
    if include_html {
        let rows_html = rows
            .iter()
            .map(|row| {
                let cells = row
                    .iter()
                    .map(|cell| format!("<td>{}</td>", escape_html(cell)))
                    .collect::<String>();
                format!("<tr>{cells}</tr>")
            })
            .collect::<String>();
        set_json(
            element.metadata_mut(),
            "text_as_html",
            &serde_json::json!(format!("<table>{rows_html}</table>")).to_string(),
        );
    }
    element
}
fn set_string(metadata: &mut crate::documents::elements::ElementMetadata, name: &str, value: &str) {
    let _ = metadata.set_json(name, &serde_json::json!(value).to_string());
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
