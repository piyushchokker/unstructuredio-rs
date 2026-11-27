//! XML text extraction with a streaming event reader.

use crate::documents::elements::{Element, ElementType};
use quick_xml::events::Event;
use quick_xml::{Reader, escape::resolve_predefined_entity};
use std::path::Path;
use sxd_document::dom::{ChildOfElement, Document};
use sxd_document::{Package, QName};
use sxd_xpath::{Value as XPathValue, evaluate_xpath};

/// Options for XML text extraction.
#[derive(Clone, Debug, Default)]
pub struct XmlOptions {
    /// Return the original XML source as one uncategorized text element.
    pub keep_tags: bool,
    /// XPath 1.0 expression selecting elements to extract.
    pub xml_path: Option<String>,
}

/// Error raised while reading or parsing XML.
#[derive(Debug)]
pub enum XmlPartitionError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
    Parse(String),
    UnsupportedPath(String),
}

impl std::fmt::Display for XmlPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read XML document: {error}"),
            Self::Decode(error) => write!(f, "could not decode XML document: {error}"),
            Self::Parse(error) => write!(f, "invalid XML: {error}"),
            Self::UnsupportedPath(path) => write!(f, "unsupported XML path expression: {path}"),
        }
    }
}

impl std::error::Error for XmlPartitionError {}

/// Parse XML text and extract leaf and mixed-content text runs.
pub fn partition_xml(
    source: &str,
    options: &XmlOptions,
) -> Result<Vec<Element>, XmlPartitionError> {
    if source.trim().is_empty() {
        return Ok(Vec::new());
    }
    if options.keep_tags {
        return Ok(vec![with_xml_metadata(Element::new(
            ElementType::Text,
            source,
        ))]);
    }
    if let Some(expression) = options.xml_path.as_deref() {
        return partition_xml_xpath(source, expression);
    }
    let mut reader = Reader::from_str(source);
    let mut stack: Vec<Frame> = Vec::new();
    let mut output = Vec::new();

    loop {
        let event = reader
            .read_event()
            .map_err(|error| XmlPartitionError::Parse(error.to_string()))?;
        match event {
            Event::Start(_) => {
                if let Some(parent) = stack.last_mut() {
                    parent.has_children = true;
                }
                stack.push(Frame::new());
            }
            Event::Empty(_) => {
                if let Some(parent) = stack.last_mut() {
                    parent.has_children = true;
                }
            }
            Event::End(_) => {
                if let Some(mut frame) = stack.pop() {
                    if !frame.structural
                        && frame.has_children
                        && !frame.run.has_text
                        && frame.run.items > 1
                    {
                        flush_ancestors(&mut stack, &mut output);
                        frame.structural = true;
                    }
                    if frame.structural || stack.is_empty() {
                        emit_run(frame.run, &mut output);
                    } else if let Some(parent) = stack.last_mut() {
                        parent.run.add_inline(frame.run);
                    }
                } else {
                    return Err(XmlPartitionError::Parse(
                        "unexpected closing element".to_owned(),
                    ));
                }
            }
            Event::Text(text) => {
                if let Some(frame) = stack.last_mut() {
                    frame.run.add_text(text.xml10_content().as_ref());
                }
            }
            Event::CData(text) => {
                if let Some(frame) = stack.last_mut() {
                    frame.run.add_text(text.xml10_content().as_ref());
                }
            }
            Event::GeneralRef(reference) => {
                if let Some(frame) = stack.last_mut() {
                    let value = reference
                        .resolve_char_ref()
                        .ok()
                        .flatten()
                        .map(|character| character.to_string())
                        .or_else(|| {
                            resolve_predefined_entity(reference.as_ref()).map(str::to_owned)
                        })
                        .unwrap_or_else(|| format!("&{};", reference.as_ref()));
                    frame.run.add_text(&value);
                }
            }
            Event::Eof => break,
            Event::Comment(_) | Event::Decl(_) | Event::PI(_) | Event::DocType(_) => {}
        }
    }
    if !stack.is_empty() {
        return Err(XmlPartitionError::Parse(
            "document ended before all elements were closed".to_owned(),
        ));
    }
    Ok(output)
}

fn partition_xml_xpath(source: &str, expression: &str) -> Result<Vec<Element>, XmlPartitionError> {
    let package = sxd_document::parser::parse(source)
        .map_err(|error| XmlPartitionError::Parse(error.to_string()))?;
    let document = package.as_document();
    let value = evaluate_xpath(&document, expression)
        .map_err(|error| XmlPartitionError::UnsupportedPath(format!("{expression}: {error}")))?;
    let XPathValue::Nodeset(nodes) = value else {
        return Err(XmlPartitionError::UnsupportedPath(format!(
            "{expression}: expression did not select nodes"
        )));
    };
    let selected = nodes.document_order();
    let mut output = Vec::new();
    for node in selected.iter().copied() {
        let Some(element) = node.element() else {
            continue;
        };
        let mut parent = node.parent();
        let mut nested_under_match = false;
        while let Some(ancestor) = parent {
            if nodes.contains(ancestor) {
                nested_under_match = true;
                break;
            }
            parent = ancestor.parent();
        }
        if nested_under_match {
            continue;
        }

        // Re-serialize just the selected subtree, then reuse the exact streaming
        // text grouping path used for unfiltered XML input.
        let selected_package = Package::new();
        let selected_document = selected_package.as_document();
        let wrapper = selected_document.create_element("selected");
        selected_document.root().append_child(wrapper);
        wrapper.append_child(clone_xpath_element(element, selected_document));
        let mut serialized = Vec::new();
        sxd_document::writer::format_document(&selected_document, &mut serialized)
            .map_err(|error| XmlPartitionError::Parse(error.to_string()))?;
        let serialized = String::from_utf8(serialized)
            .map_err(|error| XmlPartitionError::Parse(error.to_string()))?;
        output.extend(partition_xml(&serialized, &XmlOptions::default())?);
    }
    Ok(output)
}

fn clone_xpath_element<'d>(
    source: sxd_document::dom::Element<'_>,
    document: Document<'d>,
) -> sxd_document::dom::Element<'d> {
    let source_name = source.name();
    let name = QName::with_namespace_uri(source_name.namespace_uri(), source_name.local_part());
    let element = document.create_element(name);
    element.set_preferred_prefix(source.preferred_prefix());
    for namespace in source.namespaces_in_scope() {
        element.register_prefix(namespace.prefix(), namespace.uri());
    }
    for source_attribute in source.attributes() {
        let source_name = source_attribute.name();
        let name = QName::with_namespace_uri(source_name.namespace_uri(), source_name.local_part());
        let attribute = element.set_attribute_value(name, source_attribute.value());
        attribute.set_preferred_prefix(source_attribute.preferred_prefix());
    }
    for child in source.children() {
        match child {
            ChildOfElement::Element(child) => {
                element.append_child(clone_xpath_element(child, document));
            }
            ChildOfElement::Text(text) => {
                element.append_child(document.create_text(text.text()));
            }
            ChildOfElement::Comment(comment) => {
                element.append_child(document.create_comment(comment.text()));
            }
            ChildOfElement::ProcessingInstruction(instruction) => {
                element.append_child(
                    document
                        .create_processing_instruction(instruction.target(), instruction.value()),
                );
            }
        }
    }
    element
}

/// Read and partition an XML file with optional explicit character encoding.
pub fn partition_xml_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
    options: &XmlOptions,
) -> Result<Vec<Element>, XmlPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(XmlPartitionError::Io)?;
    let source = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(XmlPartitionError::Decode)?;
    let mut elements = partition_xml(&source, options)?;
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    Ok(elements)
}

#[derive(Debug)]
struct Frame {
    run: Run,
    has_children: bool,
    structural: bool,
}

impl Frame {
    fn new() -> Self {
        Self {
            run: Run::default(),
            has_children: false,
            structural: false,
        }
    }
}

#[derive(Debug, Default)]
struct Run {
    pieces: Vec<Piece>,
    has_text: bool,
    items: usize,
}

#[derive(Debug)]
enum Piece {
    Text(String),
    Inline(Box<Run>),
}

impl Run {
    fn add_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.has_text |= !text.trim().is_empty();
        self.pieces.push(Piece::Text(text.to_owned()));
    }

    fn add_inline(&mut self, child: Run) {
        let nonblank = child.has_text || child.items > 0;
        self.items += usize::from(nonblank);
        self.pieces.push(Piece::Inline(Box::new(child)));
    }

    fn blocks(&self) -> Vec<String> {
        if self.has_text {
            let text = flatten(&self.pieces);
            return (!text.trim().is_empty())
                .then_some(text)
                .into_iter()
                .collect();
        }
        self.pieces
            .iter()
            .filter_map(|piece| match piece {
                Piece::Text(_) => None,
                Piece::Inline(child) if child.has_text || child.items > 0 => {
                    let pieces = if !child.has_text && child.items == 1 {
                        child
                            .pieces
                            .iter()
                            .find(|piece| matches!(piece, Piece::Inline(run) if run.has_text || run.items > 0))
                            .map(|piece| match piece {
                                Piece::Inline(run) => flatten(&run.pieces),
                                Piece::Text(text) => text.clone(),
                            })
                            .unwrap_or_default()
                    } else {
                        flatten(&child.pieces)
                    };
                    (!pieces.trim().is_empty()).then_some(pieces)
                }
                Piece::Inline(_) => None,
            })
            .collect()
    }
}

fn flatten(pieces: &[Piece]) -> String {
    let mut result = String::new();
    let mut stack: Vec<std::slice::Iter<'_, Piece>> = vec![pieces.iter()];
    while let Some(iter) = stack.last_mut() {
        if let Some(piece) = iter.next() {
            match piece {
                Piece::Text(text) => result.push_str(text),
                Piece::Inline(run) => stack.push(run.pieces.iter()),
            }
        } else {
            stack.pop();
        }
    }
    result
}

fn flush_ancestors(stack: &mut [Frame], output: &mut Vec<Element>) {
    for frame in stack.iter_mut() {
        let run = std::mem::take(&mut frame.run);
        emit_run(run, output);
        frame.structural = true;
    }
}

fn emit_run(run: Run, output: &mut Vec<Element>) {
    for text in run.blocks() {
        if text.trim().is_empty() {
            continue;
        }
        let kind = crate::partition::text::classify(&text);
        let text = crate::partition::text::clean_bullet(&text);
        output.push(with_xml_metadata(Element::new(kind, text)));
    }
}

fn with_xml_metadata(mut element: Element) -> Element {
    let metadata = element.metadata_mut();
    let _ = metadata.set_json("filetype", "\"application/xml\"");
    let _ = metadata.set_json("detection_origin", "\"xml\"");
    element
}
