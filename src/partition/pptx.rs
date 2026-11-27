//! Native PowerPoint slide text and table extraction.

use crate::documents::elements::{Element, ElementType};
use base64::Engine;
use quick_xml::events::Event;
use quick_xml::{Reader, escape::resolve_predefined_entity};
use std::io::Read;
use std::path::Path;

/// Options for PowerPoint extraction.
#[derive(Clone, Debug)]
pub struct PptxOptions {
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
    /// Add a `PageBreak` between slides.
    pub include_page_breaks: bool,
    /// Add HTML table markup to table metadata.
    pub infer_table_structure: bool,
    /// First slide page number.
    pub starting_page_number: u32,
    /// Attach Base64 payloads for slide pictures.
    pub extract_image_payloads: bool,
}

impl Default for PptxOptions {
    fn default() -> Self {
        Self {
            metadata_last_modified: None,
            include_page_breaks: true,
            infer_table_structure: true,
            starting_page_number: 1,
            extract_image_payloads: false,
        }
    }
}

/// Errors while reading or parsing a PPTX package.
#[derive(Debug)]
pub enum PptxPartitionError {
    Io(std::io::Error),
    Zip(zip::result::ZipError),
    MissingPresentation,
    Xml(String),
}
impl std::fmt::Display for PptxPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read PPTX document: {error}"),
            Self::Zip(error) => write!(f, "invalid PPTX package: {error}"),
            Self::MissingPresentation => f.write_str("PPTX package has no presentation.xml part"),
            Self::Xml(error) => write!(f, "invalid PPTX XML: {error}"),
        }
    }
}
impl std::error::Error for PptxPartitionError {}

/// Extract slide text and tables from PPTX bytes in presentation order.
pub fn partition_pptx(
    bytes: &[u8],
    options: &PptxOptions,
) -> Result<Vec<Element>, PptxPartitionError> {
    let mut archive =
        zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(PptxPartitionError::Zip)?;
    let presentation = read_part(&mut archive, "ppt/presentation.xml")?
        .ok_or(PptxPartitionError::MissingPresentation)?;
    let presentation = parse_xml(&presentation)?;
    let relationships =
        read_part(&mut archive, "ppt/_rels/presentation.xml.rels")?.unwrap_or_default();
    let relationships = parse_xml(&relationships)?;
    let targets: std::collections::HashMap<String, String> = relationships
        .descendants("Relationship")
        .into_iter()
        .filter_map(|rel| Some((rel.attr("Id")?.to_owned(), rel.attr("Target")?.to_owned())))
        .collect();
    let mut slide_paths = Vec::new();
    for slide_id in presentation.descendants("sldId") {
        let Some(id) = slide_id.attr("id") else {
            continue;
        };
        let Some(target) = targets.get(id) else {
            continue;
        };
        let path = if target.starts_with('/') {
            target.trim_start_matches('/').to_owned()
        } else {
            format!("ppt/{target}")
        };
        if !path.split('/').any(|part| part == "..") {
            slide_paths.push(path);
        }
    }
    let mut elements = Vec::new();
    let mut page = options.starting_page_number;
    for (index, path) in slide_paths.iter().enumerate() {
        if index > 0 {
            if options.include_page_breaks {
                let mut marker = Element::new(ElementType::PageBreak, "");
                metadata(&mut marker, page.saturating_sub(1));
                elements.push(marker);
            }
            page = page.saturating_add(1);
        }
        let Some(source) = read_part(&mut archive, path)? else {
            continue;
        };
        let slide = parse_xml(&source)?;
        let image_targets = if options.extract_image_payloads {
            slide_image_targets(&mut archive, path)?
        } else {
            std::collections::HashMap::new()
        };
        let mut shapes = slide_objects(&slide);
        shapes.sort_by_key(|shape| shape.position);
        let title_index = shapes.iter().position(|shape| {
            let shape = shape.node;
            shape.local() == "sp"
                && shape
                    .descendant("ph")
                    .and_then(|ph| ph.attr("type"))
                    .is_some_and(|kind| matches!(kind, "title" | "ctrTitle"))
        });
        for (shape_index, object) in shapes.iter().enumerate() {
            let shape = object.node;
            match shape.local() {
                "sp" => {
                    let is_title = Some(shape_index) == title_index;
                    for paragraph in shape.descendants("p") {
                        let text = paragraph_text(paragraph);
                        if text.trim().is_empty() {
                            continue;
                        }
                        let kind = if is_title {
                            ElementType::Title
                        } else if is_bulleted(paragraph) {
                            ElementType::ListItem
                        } else {
                            crate::partition::text::partition_text(&text)
                                .first()
                                .map_or(ElementType::Text, Element::kind)
                        };
                        let mut element = Element::new(kind, text);
                        metadata(&mut element, page);
                        if is_title {
                            set_json(element.metadata_mut(), "category_depth", "0");
                        } else if is_bulleted(paragraph)
                            && let Some(level) = paragraph
                                .descendant("pPr")
                                .and_then(|props| props.attr("lvl"))
                                .and_then(|value| value.parse::<u32>().ok())
                        {
                            set_json(element.metadata_mut(), "category_depth", &level.to_string());
                        }
                        elements.push(element);
                    }
                }
                "pic" if options.extract_image_payloads => {
                    let Some(relationship_id) =
                        shape.descendant("blip").and_then(|blip| blip.attr("embed"))
                    else {
                        continue;
                    };
                    let Some(image_path) = image_targets.get(relationship_id) else {
                        continue;
                    };
                    let Some(mut element) = read_picture(&mut archive, image_path)? else {
                        continue;
                    };
                    metadata(&mut element, page);
                    elements.push(element);
                }
                "graphicFrame" => {
                    if let Some(table) = shape.descendant("tbl") {
                        let mut element = table_element(table, options.infer_table_structure);
                        if !element.text().is_empty() {
                            metadata(&mut element, page);
                            elements.push(element);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    crate::partition::file_metadata::apply_last_modified_override(
        &mut elements,
        options.metadata_last_modified.as_deref(),
    );
    Ok(elements)
}

#[derive(Clone, Copy)]
struct SlideTransform {
    scale_x: f64,
    scale_y: f64,
    offset_x: f64,
    offset_y: f64,
}

impl SlideTransform {
    const IDENTITY: Self = Self {
        scale_x: 1.0,
        scale_y: 1.0,
        offset_x: 0.0,
        offset_y: 0.0,
    };

    fn nested(self, group: &Node) -> Self {
        let Some((off_x, off_y, scale_x, scale_y, child_x, child_y)) = group_transform(group)
        else {
            return self;
        };
        Self {
            scale_x: self.scale_x * scale_x,
            scale_y: self.scale_y * scale_y,
            offset_x: self.offset_x + self.scale_x * (off_x - child_x * scale_x),
            offset_y: self.offset_y + self.scale_y * (off_y - child_y * scale_y),
        }
    }

    fn map(self, x: f64, y: f64) -> (i64, i64) {
        (
            (self.offset_y + y * self.scale_y).round() as i64,
            (self.offset_x + x * self.scale_x).round() as i64,
        )
    }
}

struct SlideObject<'a> {
    node: &'a Node,
    position: (i64, i64),
}

fn slide_objects(slide: &Node) -> Vec<SlideObject<'_>> {
    fn collect<'a>(node: &'a Node, transform: SlideTransform, output: &mut Vec<SlideObject<'a>>) {
        for child in &node.children {
            match child.local() {
                "sp" | "pic" | "graphicFrame" => {
                    let (x, y) = shape_coordinates(child);
                    output.push(SlideObject {
                        node: child,
                        position: transform.map(x, y),
                    });
                }
                "grpSp" => collect(child, transform.nested(child), output),
                _ => collect(child, transform, output),
            }
        }
    }
    let mut objects = Vec::new();
    collect(slide, SlideTransform::IDENTITY, &mut objects);
    objects
}

fn group_transform(group: &Node) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let transform = group.child("grpSpPr")?.child("xfrm")?;
    if transform
        .attr("rot")
        .is_some_and(|rotation| rotation != "0")
        || ["flipH", "flipV"].iter().any(|flip| {
            transform
                .attr(flip)
                .is_some_and(|value| matches!(value.trim(), "1" | "true"))
        })
    {
        return None;
    }
    let read = |node_name: &str, attr: &str| -> Option<f64> {
        transform.child(node_name)?.attr(attr)?.parse().ok()
    };
    let off_x = read("off", "x")?;
    let off_y = read("off", "y")?;
    let width = read("ext", "cx")?;
    let height = read("ext", "cy")?;
    let child_x = read("chOff", "x")?;
    let child_y = read("chOff", "y")?;
    let child_width = read("chExt", "cx")?;
    let child_height = read("chExt", "cy")?;
    (child_width > 0.0 && child_height > 0.0).then_some((
        off_x,
        off_y,
        width / child_width,
        height / child_height,
        child_x,
        child_y,
    ))
}

fn shape_coordinates(shape: &Node) -> (f64, f64) {
    shape
        .descendant("off")
        .map(|offset| {
            (
                offset
                    .attr("x")
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0.0),
                offset
                    .attr("y")
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0.0),
            )
        })
        .unwrap_or((0.0, 0.0))
}

fn slide_image_targets<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    slide_path: &str,
) -> Result<std::collections::HashMap<String, String>, PptxPartitionError> {
    let Some((directory, filename)) = slide_path.rsplit_once('/') else {
        return Ok(Default::default());
    };
    let relationships_path = format!("{directory}/_rels/{filename}.rels");
    let Some(source) = read_part(archive, &relationships_path)? else {
        return Ok(Default::default());
    };
    let relationships = parse_xml(&source)?;
    Ok(relationships
        .descendants("Relationship")
        .into_iter()
        .filter(|relationship| relationship.attr("TargetMode") != Some("External"))
        .filter(|relationship| {
            relationship
                .attr("Type")
                .is_some_and(|kind| kind.ends_with("/image"))
        })
        .filter_map(|relationship| {
            let id = relationship.attr("Id")?;
            let target = relationship.attr("Target")?;
            super::package::resolve_internal_target(directory, target)
                .map(|path| (id.to_owned(), path))
        })
        .collect())
}

fn read_picture<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    path: &str,
) -> Result<Option<Element>, PptxPartitionError> {
    let mut file = match archive.by_name(path) {
        Ok(file) => file,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(error) => return Err(PptxPartitionError::Zip(error)),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(PptxPartitionError::Io)?;
    let mime = match Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "tif" | "tiff" => "image/tiff",
        "bmp" => "image/bmp",
        "emf" => "image/emf",
        "wmf" => "image/wmf",
        _ => "application/octet-stream",
    };
    let mut element = Element::new(ElementType::Image, "");
    let metadata = element.metadata_mut();
    set_json(
        metadata,
        "image_base64",
        &serde_json::json!(base64::engine::general_purpose::STANDARD.encode(bytes)).to_string(),
    );
    set_json(
        metadata,
        "image_mime_type",
        &serde_json::json!(mime).to_string(),
    );
    Ok(Some(element))
}

/// Read and partition a `.pptx` file.
pub fn partition_pptx_file(
    path: impl AsRef<Path>,
    options: &PptxOptions,
) -> Result<Vec<Element>, PptxPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(PptxPartitionError::Io)?;
    let mut elements = partition_pptx(&bytes, options)?;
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

fn read_part<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    name: &str,
) -> Result<Option<String>, PptxPartitionError> {
    match archive.by_name(name) {
        Ok(mut file) => {
            let mut text = String::new();
            file.read_to_string(&mut text)
                .map_err(PptxPartitionError::Io)?;
            Ok(Some(text))
        }
        Err(zip::result::ZipError::FileNotFound) => Ok(None),
        Err(error) => Err(PptxPartitionError::Zip(error)),
    }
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
    fn child(&self, name: &str) -> Option<&Self> {
        self.children.iter().find(|node| node.local() == name)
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

fn parse_xml(source: &str) -> Result<Node, PptxPartitionError> {
    let mut reader = Reader::from_str(source);
    let mut stack = Vec::<Node>::new();
    let mut root = Node::default();
    loop {
        match reader
            .read_event()
            .map_err(|error| PptxPartitionError::Xml(error.to_string()))?
        {
            Event::Start(start) => {
                let mut node = Node {
                    name: start.name().as_ref().to_owned(),
                    ..Node::default()
                };
                for attr in start.attributes().with_checks(false) {
                    let attr = attr.map_err(|error| PptxPartitionError::Xml(error.to_string()))?;
                    node.attrs
                        .push((attr.key.as_ref().to_owned(), attr.value.as_ref().to_owned()));
                }
                stack.push(node);
            }
            Event::Empty(start) => {
                let mut node = Node {
                    name: start.name().as_ref().to_owned(),
                    ..Node::default()
                };
                for attr in start.attributes().with_checks(false) {
                    let attr = attr.map_err(|error| PptxPartitionError::Xml(error.to_string()))?;
                    node.attrs
                        .push((attr.key.as_ref().to_owned(), attr.value.as_ref().to_owned()));
                }
                append(&mut stack, &mut root, node);
            }
            Event::End(_) => {
                let node = stack
                    .pop()
                    .ok_or_else(|| PptxPartitionError::Xml("unexpected closing tag".into()))?;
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
                        .unwrap_or_default();
                    node.text.push_str(&value);
                }
            }
            Event::Eof => break,
            _ => (),
        }
    }
    if !stack.is_empty() {
        return Err(PptxPartitionError::Xml("unclosed XML element".into()));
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

fn paragraph_text(paragraph: &Node) -> String {
    fn collect(node: &Node, output: &mut String) {
        match node.local() {
            "t" => output.push_str(&node.text),
            "br" => output.push('\n'),
            _ => {
                for child in &node.children {
                    collect(child, output);
                }
            }
        }
    }
    let mut text = String::new();
    collect(paragraph, &mut text);
    text.replace('\u{b}', "\n").trim().to_owned()
}
fn is_bulleted(paragraph: &Node) -> bool {
    paragraph.descendant("buChar").is_some() || paragraph.descendant("buAutoNum").is_some()
}
fn table_element(table: &Node, include_html: bool) -> Element {
    let rows: Vec<Vec<String>> = table
        .children
        .iter()
        .filter(|row| row.local() == "tr")
        .map(|row| {
            row.children
                .iter()
                .filter(|cell| cell.local() == "tc")
                .map(paragraph_text)
                .collect()
        })
        .collect();
    let text = rows
        .iter()
        .flatten()
        .filter(|cell| !cell.trim().is_empty())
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
fn metadata(element: &mut Element, page: u32) {
    let meta = element.metadata_mut();
    set_json(
        meta,
        "filetype",
        "\"application/vnd.openxmlformats-officedocument.presentationml.presentation\"",
    );
    set_json(meta, "detection_origin", "\"pptx\"");
    set_json(meta, "page_number", &page.to_string());
}
fn set_json(metadata: &mut crate::documents::elements::ElementMetadata, key: &str, value: &str) {
    let _ = metadata.set_json(key, value);
}
fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
