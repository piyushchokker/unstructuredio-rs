//! Native DOCX text, table, and page-break extraction.

use crate::documents::elements::{Element, ElementType};
use base64::Engine;
use quick_xml::events::Event;
use quick_xml::{Reader, escape::resolve_predefined_entity};
use std::io::Read;
use std::path::Path;

/// Controls optional DOCX extraction behavior.
#[derive(Clone, Debug)]
pub struct DocxOptions {
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
    /// Include a `PageBreak` after paragraphs with explicit page-break markers.
    pub include_page_breaks: bool,
    /// Add a serialized HTML table to table metadata.
    pub infer_table_structure: bool,
    /// Page number assigned to the first page.
    pub starting_page_number: u32,
    /// Attach Base64 payloads for inline and floating pictures found in the body.
    pub extract_image_payloads: bool,
}

impl Default for DocxOptions {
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

/// Errors encountered while opening or parsing a DOCX document.
#[derive(Debug)]
pub enum DocxPartitionError {
    Io(std::io::Error),
    Zip(zip::result::ZipError),
    MissingDocument,
    Xml(String),
}

impl std::fmt::Display for DocxPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read DOCX document: {error}"),
            Self::Zip(error) => write!(f, "invalid DOCX package: {error}"),
            Self::MissingDocument => f.write_str("DOCX package has no word/document.xml part"),
            Self::Xml(error) => write!(f, "invalid DOCX document XML: {error}"),
        }
    }
}
impl std::error::Error for DocxPartitionError {}

/// Extract paragraphs, basic list items, tables, and explicit page breaks from DOCX bytes.
pub fn partition_docx(
    bytes: &[u8],
    options: &DocxOptions,
) -> Result<Vec<Element>, DocxPartitionError> {
    let mut archive =
        zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(DocxPartitionError::Zip)?;
    let mut document = archive
        .by_name("word/document.xml")
        .map_err(|error| match error {
            zip::result::ZipError::FileNotFound => DocxPartitionError::MissingDocument,
            other => DocxPartitionError::Zip(other),
        })?;
    let mut xml = String::new();
    document
        .read_to_string(&mut xml)
        .map_err(DocxPartitionError::Io)?;
    drop(document);
    let root = parse_xml(&xml)?;
    let hyperlink_targets = extract_hyperlink_targets(&mut archive)?;
    let mut numbering = NumberingLabels::load(&mut archive)?;
    let image_targets = if options.extract_image_payloads {
        extract_image_targets(&mut archive)?
    } else {
        std::collections::HashMap::new()
    };
    let Some(body) = root.descendant("body") else {
        return Ok(Vec::new());
    };
    let mut elements = extract_section_parts(&mut archive, &root, true)?;
    let mut page = options.starting_page_number;
    for child in &body.children {
        match child.local_name() {
            "p" => {
                let label = numbering.label(child.child("pPr"));
                let fragments = paragraph_fragments(child);
                let mut label_used = false;
                for (fragment_index, fragment) in fragments.iter().enumerate() {
                    if fragment_index > 0 {
                        if options.include_page_breaks {
                            let mut marker = Element::new(ElementType::PageBreak, "");
                            add_metadata(&mut marker, page);
                            elements.push(marker);
                        }
                        page = page.saturating_add(1);
                    }
                    if let Some(mut element) = paragraph_element(
                        fragment,
                        &hyperlink_targets,
                        &numbering,
                        if label_used { "" } else { &label },
                    ) {
                        add_metadata(&mut element, page);
                        elements.push(element);
                        label_used = true;
                    }
                }
                if options.extract_image_payloads {
                    for (relationship_id, image_page) in picture_relationships_by_page(
                        child,
                        page.saturating_sub(rendered_page_breaks(child)),
                    ) {
                        let Some(path) = image_targets.get(&relationship_id) else {
                            continue;
                        };
                        let mut image = read_image_element(&mut archive, path)?;
                        add_metadata(&mut image, image_page);
                        elements.push(image);
                    }
                }
                if has_explicit_page_break(child) {
                    if options.include_page_breaks {
                        let mut marker = Element::new(ElementType::PageBreak, "");
                        add_metadata(&mut marker, page);
                        elements.push(marker);
                    }
                    page = page.saturating_add(1);
                }
            }
            "tbl" => {
                let mut table = table_element(child, options.infer_table_structure);
                add_metadata(&mut table, page);
                elements.push(table);
            }
            _ => {}
        }
    }
    elements.extend(extract_section_parts(&mut archive, &root, false)?);
    crate::partition::file_metadata::apply_last_modified_override(
        &mut elements,
        options.metadata_last_modified.as_deref(),
    );
    Ok(elements)
}

fn extract_image_targets(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
) -> Result<std::collections::HashMap<String, String>, DocxPartitionError> {
    let mut source = String::new();
    match archive.by_name("word/_rels/document.xml.rels") {
        Ok(mut file) => {
            file.read_to_string(&mut source)
                .map_err(DocxPartitionError::Io)?;
        }
        Err(zip::result::ZipError::FileNotFound) => return Ok(Default::default()),
        Err(error) => return Err(DocxPartitionError::Zip(error)),
    }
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
            super::package::resolve_internal_target("word", target)
                .map(|path| (id.to_owned(), path))
        })
        .collect())
}

fn read_image_element(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    path: &str,
) -> Result<Element, DocxPartitionError> {
    let mut file = match archive.by_name(path) {
        Ok(file) => file,
        Err(error) => return Err(DocxPartitionError::Zip(error)),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(DocxPartitionError::Io)?;
    let mime = match Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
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
    let _ = metadata.set_json(
        "image_base64",
        &serde_json::json!(base64::engine::general_purpose::STANDARD.encode(bytes)).to_string(),
    );
    let _ = metadata.set_json("image_mime_type", &serde_json::json!(mime).to_string());
    let _ = metadata.set_json(
        "filetype",
        "\"application/vnd.openxmlformats-officedocument.wordprocessingml.document\"",
    );
    Ok(element)
}

fn extract_hyperlink_targets(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
) -> Result<std::collections::HashMap<String, String>, DocxPartitionError> {
    let mut source = String::new();
    match archive.by_name("word/_rels/document.xml.rels") {
        Ok(mut file) => {
            file.read_to_string(&mut source)
                .map_err(DocxPartitionError::Io)?;
        }
        Err(zip::result::ZipError::FileNotFound) => return Ok(Default::default()),
        Err(error) => return Err(DocxPartitionError::Zip(error)),
    }
    let relationships = parse_xml(&source)?;
    Ok(relationships
        .descendants("Relationship")
        .into_iter()
        .filter(|relationship| relationship.attr("TargetMode") == Some("External"))
        .filter_map(|relationship| {
            Some((
                relationship.attr("Id")?.to_owned(),
                relationship.attr("Target")?.to_owned(),
            ))
        })
        .collect())
}

fn extract_section_parts(
    archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    document: &XmlNode,
    headers: bool,
) -> Result<Vec<Element>, DocxPartitionError> {
    let rels = match archive.by_name("word/_rels/document.xml.rels") {
        Ok(mut file) => {
            let mut source = String::new();
            file.read_to_string(&mut source)
                .map_err(DocxPartitionError::Io)?;
            parse_xml(&source)?
        }
        Err(zip::result::ZipError::FileNotFound) => return Ok(Vec::new()),
        Err(error) => return Err(DocxPartitionError::Zip(error)),
    };
    let rels_by_id: std::collections::HashMap<_, _> = rels
        .descendants("Relationship")
        .into_iter()
        .filter_map(|rel| {
            Some((
                rel.attr("Id")?.to_owned(),
                (rel.attr("Type")?.to_owned(), rel.attr("Target")?.to_owned()),
            ))
        })
        .collect();
    let ref_name = if headers {
        "headerReference"
    } else {
        "footerReference"
    };
    let kind_name = if headers { "header" } else { "footer" };
    let element_type = if headers {
        ElementType::Header
    } else {
        ElementType::Footer
    };
    let mut seen = std::collections::HashSet::new();
    let mut output = Vec::new();
    for reference in document.descendants(ref_name) {
        let Some(id) = reference.attr("id") else {
            continue;
        };
        let Some((relation_type, target)) = rels_by_id.get(id) else {
            continue;
        };
        if !relation_type.ends_with(kind_name) || !seen.insert(target.clone()) {
            continue;
        }
        let path = if target.starts_with('/') {
            target.trim_start_matches('/').to_owned()
        } else {
            format!("word/{target}")
        };
        if path.split('/').any(|segment| segment == "..") {
            continue;
        }
        let mut part = match archive.by_name(&path) {
            Ok(part) => part,
            Err(zip::result::ZipError::FileNotFound) => continue,
            Err(error) => return Err(DocxPartitionError::Zip(error)),
        };
        let mut source = String::new();
        part.read_to_string(&mut source)
            .map_err(DocxPartitionError::Io)?;
        let part = parse_xml(&source)?;
        let content = section_text(&part);
        if content.trim().is_empty() {
            continue;
        }
        let mut element = Element::new(element_type, content);
        set_json(
            element.metadata_mut(),
            "filetype",
            "\"application/vnd.openxmlformats-officedocument.wordprocessingml.document\"",
        );
        set_json(element.metadata_mut(), "detection_origin", "\"docx\"");
        set_json(
            element.metadata_mut(),
            "header_footer_type",
            &serde_json::json!(match reference.attr("type").unwrap_or("default") {
                "first" => "first_page",
                "even" => "even_page",
                _ => "primary",
            })
            .to_string(),
        );
        set_json(element.metadata_mut(), "category_depth", "0");
        output.push(element);
    }
    Ok(output)
}

fn section_text(section: &XmlNode) -> String {
    section
        .children
        .iter()
        .filter_map(|node| match node.local_name() {
            "p" => Some(paragraph_text(node).trim().to_owned()),
            "tbl" => Some(table_element(node, false).text().to_owned()),
            _ => None,
        })
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Read and partition a DOCX file, assigning its source path to each element.
pub fn partition_docx_file(
    path: impl AsRef<Path>,
    options: &DocxOptions,
) -> Result<Vec<Element>, DocxPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(DocxPartitionError::Io)?;
    let mut elements = partition_docx(&bytes, options)?;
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

#[derive(Clone, Debug, Default)]
struct XmlNode {
    name: String,
    attributes: Vec<(String, String)>,
    text: String,
    children: Vec<XmlNode>,
}

impl XmlNode {
    fn local_name(&self) -> &str {
        self.name.rsplit(':').next().unwrap_or(&self.name)
    }
    fn child(&self, name: &str) -> Option<&Self> {
        self.children.iter().find(|node| node.local_name() == name)
    }
    fn descendants<'a>(&'a self, name: &str) -> Vec<&'a Self> {
        let mut found = Vec::new();
        for child in &self.children {
            if child.local_name() == name {
                found.push(child);
            }
            found.extend(child.descendants(name));
        }
        found
    }
    fn descendant<'a>(&'a self, name: &str) -> Option<&'a Self> {
        self.descendants(name).into_iter().next()
    }
    fn attr(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| key.rsplit(':').next() == Some(name))
            .map(|(_, value)| value.as_str())
    }
}

fn parse_xml(source: &str) -> Result<XmlNode, DocxPartitionError> {
    let mut reader = Reader::from_str(source);
    let mut stack: Vec<XmlNode> = Vec::new();
    let mut root = XmlNode::default();
    loop {
        match reader
            .read_event()
            .map_err(|error| DocxPartitionError::Xml(error.to_string()))?
        {
            Event::Start(start) => {
                let mut node = XmlNode {
                    name: start.name().as_ref().to_owned(),
                    ..XmlNode::default()
                };
                for attr in start.attributes().with_checks(false) {
                    let attr = attr.map_err(|error| DocxPartitionError::Xml(error.to_string()))?;
                    let key = attr.key.as_ref().to_owned();
                    let value = attr.value.as_ref().to_owned();
                    node.attributes.push((key, value));
                }
                stack.push(node);
            }
            Event::Empty(start) => {
                let mut node = XmlNode {
                    name: start.name().as_ref().to_owned(),
                    ..XmlNode::default()
                };
                for attr in start.attributes().with_checks(false) {
                    let attr = attr.map_err(|error| DocxPartitionError::Xml(error.to_string()))?;
                    node.attributes
                        .push((attr.key.as_ref().to_owned(), attr.value.as_ref().to_owned()));
                }
                push_node(&mut stack, &mut root, node);
            }
            Event::End(_) => {
                let node = stack
                    .pop()
                    .ok_or_else(|| DocxPartitionError::Xml("unexpected closing element".into()))?;
                push_node(&mut stack, &mut root, node);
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
            _ => {}
        }
    }
    if !stack.is_empty() {
        return Err(DocxPartitionError::Xml(
            "document ended before all elements were closed".into(),
        ));
    }
    Ok(root)
}

fn push_node(stack: &mut [XmlNode], root: &mut XmlNode, node: XmlNode) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    } else {
        root.children.push(node);
    }
}

fn paragraph_fragments(paragraph: &XmlNode) -> Vec<XmlNode> {
    type TextToken = (String, Option<String>);

    fn collect(node: &XmlNode, hyperlink: Option<&str>, fragments: &mut Vec<Vec<TextToken>>) {
        match node.local_name() {
            "lastRenderedPageBreak" => fragments.push(Vec::new()),
            "pPr" | "rPr" | "sdtPr" => {}
            "hyperlink" => {
                let relationship_id = node.attr("id");
                for child in &node.children {
                    collect(child, relationship_id.or(hyperlink), fragments);
                }
            }
            "t" | "delText" => fragments
                .last_mut()
                .expect("one fragment always exists")
                .push((node.text.clone(), hyperlink.map(str::to_owned))),
            "tab" => fragments
                .last_mut()
                .expect("one fragment always exists")
                .push(("\t".to_owned(), hyperlink.map(str::to_owned))),
            "br" | "cr" => fragments
                .last_mut()
                .expect("one fragment always exists")
                .push(("\n".to_owned(), hyperlink.map(str::to_owned))),
            _ => {
                for child in &node.children {
                    collect(child, hyperlink, fragments);
                }
            }
        }
    }

    let mut content = vec![Vec::new()];
    for child in &paragraph.children {
        collect(child, None, &mut content);
    }
    if content.len() == 1 {
        return vec![paragraph.clone()];
    }
    content
        .into_iter()
        .map(|tokens| {
            let mut fragment = XmlNode {
                name: paragraph.name.clone(),
                attributes: paragraph.attributes.clone(),
                ..XmlNode::default()
            };
            if let Some(properties) = paragraph.child("pPr") {
                fragment.children.push(properties.clone());
            }
            for (text, relationship_id) in tokens {
                let run = XmlNode {
                    name: "w:r".to_owned(),
                    children: vec![XmlNode {
                        name: "w:t".to_owned(),
                        text,
                        ..XmlNode::default()
                    }],
                    ..XmlNode::default()
                };
                if let Some(relationship_id) = relationship_id {
                    let existing = fragment.children.last_mut().filter(|node| {
                        node.local_name() == "hyperlink"
                            && node.attr("id") == Some(relationship_id.as_str())
                    });
                    if let Some(existing) = existing {
                        existing.children.push(run);
                    } else {
                        fragment.children.push(XmlNode {
                            name: "w:hyperlink".to_owned(),
                            attributes: vec![("r:id".to_owned(), relationship_id)],
                            children: vec![run],
                            ..XmlNode::default()
                        });
                    }
                } else {
                    fragment.children.push(run);
                }
            }
            fragment
        })
        .collect()
}

fn rendered_page_breaks(paragraph: &XmlNode) -> u32 {
    paragraph
        .descendants("lastRenderedPageBreak")
        .len()
        .try_into()
        .unwrap_or(u32::MAX)
}

fn picture_relationships_by_page(paragraph: &XmlNode, starting_page: u32) -> Vec<(String, u32)> {
    fn collect(node: &XmlNode, page: &mut u32, output: &mut Vec<(String, u32)>) {
        if node.local_name() == "lastRenderedPageBreak" {
            *page = page.saturating_add(1);
            return;
        }
        if node.local_name() == "blip"
            && let Some(relationship_id) = node.attr("embed")
        {
            output.push((relationship_id.to_owned(), *page));
        }
        for child in &node.children {
            collect(child, page, output);
        }
    }
    let mut output = Vec::new();
    let mut page = starting_page;
    collect(paragraph, &mut page, &mut output);
    output
}

fn paragraph_element(
    paragraph: &XmlNode,
    hyperlink_targets: &std::collections::HashMap<String, String>,
    numbering: &NumberingLabels,
    label: &str,
) -> Option<Element> {
    let text = paragraph_text(paragraph).trim().to_owned();
    if text.is_empty() {
        return None;
    }
    let properties = paragraph.child("pPr");
    let style_id = properties
        .and_then(|properties| properties.child("pStyle"))
        .and_then(|style| style.attr("val"))
        .unwrap_or("Normal");
    let style = numbering.style_name(style_id);
    let style_kind = paragraph_style_kind(&style);
    let has_explicit_numbering =
        properties.is_some_and(|properties| properties.child("numPr").is_some());
    let has_style_numbering = numbering.has_style_numbering(properties);
    let kind = if style_kind == Some(ElementType::Title) {
        ElementType::Title
    } else if has_explicit_numbering
        || (has_style_numbering && style_kind.is_none())
        || style_kind == Some(ElementType::ListItem)
    {
        ElementType::ListItem
    } else if let Some(kind) = style_kind {
        kind
    } else {
        crate::partition::text::partition_text(&text)
            .first()
            .map_or(ElementType::Text, Element::kind)
    };
    let link_offset = if label.is_empty() {
        0
    } else {
        label.chars().count() + 1
    };
    let element_text = if label.is_empty() {
        text
    } else {
        format!("{label} {text}")
    };
    let mut element = Element::new(kind, element_text);
    let links = paragraph_links(paragraph, hyperlink_targets);
    if !links.is_empty() {
        let texts = links
            .iter()
            .map(|(text, _, _)| text.as_str())
            .collect::<Vec<_>>();
        let urls = links
            .iter()
            .map(|(_, url, _)| url.as_str())
            .collect::<Vec<_>>();
        let link_starts = links
            .iter()
            .map(|(_, _, start)| start + link_offset)
            .collect::<Vec<_>>();
        let link_values = links
            .iter()
            .map(|(text, url, start_index)| {
                serde_json::json!({
                    "text": text,
                    "url": url,
                    "start_index": start_index + link_offset,
                })
            })
            .collect::<Vec<_>>();
        set_json(
            element.metadata_mut(),
            "link_texts",
            &serde_json::json!(texts).to_string(),
        );
        set_json(
            element.metadata_mut(),
            "link_urls",
            &serde_json::json!(urls).to_string(),
        );
        set_json(
            element.metadata_mut(),
            "link_start_indexes",
            &serde_json::json!(link_starts).to_string(),
        );
        set_json(
            element.metadata_mut(),
            "links",
            &serde_json::json!(link_values).to_string(),
        );
    }
    if kind == ElementType::Title {
        let depth = style_category_depth(&style);
        set_json(element.metadata_mut(), "category_depth", &depth.to_string());
    } else if let Some(level) = properties
        .and_then(|properties| properties.child("numPr"))
        .and_then(|num| num.child("ilvl"))
        .and_then(|level| level.attr("val"))
        .and_then(|value| value.parse::<u32>().ok())
    {
        set_json(element.metadata_mut(), "category_depth", &level.to_string());
    } else if kind == ElementType::ListItem {
        let depth = style_category_depth(&style);
        set_json(element.metadata_mut(), "category_depth", &depth.to_string());
    }
    set_json(
        element.metadata_mut(),
        "style_name",
        &serde_json::json!(style).to_string(),
    );
    Some(element)
}

#[derive(Default)]
struct NumberingLabels {
    nums: std::collections::HashMap<String, String>,
    levels: std::collections::HashMap<(String, u32), NumberingLevel>,
    overrides: std::collections::HashMap<(String, u32), NumberingOverride>,
    styles: std::collections::HashMap<String, StyleNumbering>,
    counters: std::collections::HashMap<(String, u32), u32>,
    restarted: std::collections::HashSet<(String, u32)>,
}

#[derive(Clone)]
struct NumberingLevel {
    start: u32,
    format: String,
    text: String,
    style: Option<String>,
}

#[derive(Default)]
struct NumberingOverride {
    start: Option<u32>,
    level: Option<NumberingLevel>,
}

#[derive(Default)]
struct StyleNumbering {
    name: Option<String>,
    num_id: Option<String>,
    level: Option<u32>,
    based_on: Option<String>,
}

impl NumberingLabels {
    fn load(
        archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>,
    ) -> Result<Self, DocxPartitionError> {
        let mut source = String::new();
        match archive.by_name("word/numbering.xml") {
            Ok(mut file) => {
                file.read_to_string(&mut source)
                    .map_err(DocxPartitionError::Io)?;
            }
            Err(zip::result::ZipError::FileNotFound) => {}
            Err(error) => return Err(DocxPartitionError::Zip(error)),
        }
        let mut labels = Self::default();
        if !source.is_empty() {
            let root = parse_xml(&source)?;
            for abstract_num in root
                .children
                .iter()
                .filter(|node| node.local_name() == "abstractNum")
            {
                let Some(abstract_id) = abstract_num.attr("abstractNumId") else {
                    continue;
                };
                for level in abstract_num
                    .children
                    .iter()
                    .filter(|node| node.local_name() == "lvl")
                {
                    let (Some(index), Some(text)) = (
                        level
                            .attr("ilvl")
                            .and_then(|value| value.parse::<u32>().ok()),
                        level.child("lvlText").and_then(|node| node.attr("val")),
                    ) else {
                        continue;
                    };
                    let config = NumberingLevel {
                        start: level
                            .child("start")
                            .and_then(|node| node.attr("val"))
                            .and_then(|value| value.parse().ok())
                            .unwrap_or(1),
                        format: level
                            .child("numFmt")
                            .and_then(|node| node.attr("val"))
                            .unwrap_or("decimal")
                            .to_owned(),
                        text: text.to_owned(),
                        style: level
                            .child("pStyle")
                            .and_then(|node| node.attr("val"))
                            .map(str::to_owned),
                    };
                    labels
                        .levels
                        .insert((abstract_id.to_owned(), index), config);
                }
            }
            for num in root
                .children
                .iter()
                .filter(|node| node.local_name() == "num")
            {
                let (Some(num_id), Some(abstract_id)) = (
                    num.attr("numId"),
                    num.child("abstractNumId").and_then(|node| node.attr("val")),
                ) else {
                    continue;
                };
                labels
                    .nums
                    .insert(num_id.to_owned(), abstract_id.to_owned());
                for level_override in num
                    .children
                    .iter()
                    .filter(|node| node.local_name() == "lvlOverride")
                {
                    let Some(level) = level_override
                        .attr("ilvl")
                        .and_then(|value| value.parse::<u32>().ok())
                    else {
                        continue;
                    };
                    let mut override_value = NumberingOverride {
                        start: level_override
                            .child("startOverride")
                            .and_then(|node| node.attr("val"))
                            .and_then(|value| value.parse().ok()),
                        level: None,
                    };
                    if let Some(level_definition) = level_override.child("lvl") {
                        override_value.level = parse_numbering_level(level_definition);
                    }
                    labels
                        .overrides
                        .insert((num_id.to_owned(), level), override_value);
                }
            }
        }
        let mut source = String::new();
        match archive.by_name("word/styles.xml") {
            Ok(mut file) => {
                file.read_to_string(&mut source)
                    .map_err(DocxPartitionError::Io)?;
                let root = parse_xml(&source)?;
                for style in root
                    .children
                    .iter()
                    .filter(|node| node.local_name() == "style")
                {
                    let Some(style_id) = style.attr("styleId") else {
                        continue;
                    };
                    let num_pr = style.child("pPr").and_then(|node| node.child("numPr"));
                    labels.styles.insert(
                        style_id.to_owned(),
                        StyleNumbering {
                            name: style
                                .child("name")
                                .and_then(|node| node.attr("val"))
                                .map(str::to_owned),
                            num_id: num_pr
                                .and_then(|node| node.child("numId"))
                                .and_then(|node| node.attr("val"))
                                .map(str::to_owned),
                            level: num_pr
                                .and_then(|node| node.child("ilvl"))
                                .and_then(|node| node.attr("val"))
                                .and_then(|value| value.parse().ok()),
                            based_on: style
                                .child("basedOn")
                                .and_then(|node| node.attr("val"))
                                .map(str::to_owned),
                        },
                    );
                }
            }
            Err(zip::result::ZipError::FileNotFound) => {}
            Err(error) => return Err(DocxPartitionError::Zip(error)),
        }
        Ok(labels)
    }

    fn style_name(&self, style_id: &str) -> String {
        self.styles
            .get(style_id)
            .and_then(|style| style.name.clone())
            .unwrap_or_else(|| builtin_style_name(style_id))
    }

    fn has_style_numbering(&self, properties: Option<&XmlNode>) -> bool {
        let mut style_id = properties
            .and_then(|node| node.child("pStyle"))
            .and_then(|node| node.attr("val"))
            .map(str::to_owned);
        let mut visited = std::collections::HashSet::new();
        while let Some(current_style) = style_id {
            if !visited.insert(current_style.clone()) {
                return false;
            }
            let Some(style) = self.styles.get(&current_style) else {
                return false;
            };
            if let Some(num_id) = &style.num_id {
                return num_id != "0";
            }
            style_id = style.based_on.clone();
        }
        false
    }

    fn level_config(&self, num_id: &str, abstract_id: &str, level: u32) -> Option<NumberingLevel> {
        let base = self.levels.get(&(abstract_id.to_owned(), level))?;
        let override_value = self.overrides.get(&(num_id.to_owned(), level));
        let mut config = override_value
            .and_then(|override_value| override_value.level.clone())
            .unwrap_or_else(|| base.clone());
        if let Some(start) = override_value.and_then(|override_value| override_value.start) {
            config.start = start;
        }
        Some(config)
    }

    fn level_for_style(&self, abstract_id: &str, style_id: &str) -> Option<u32> {
        self.levels
            .iter()
            .find_map(|((candidate_abstract, level), config)| {
                (candidate_abstract == abstract_id && config.style.as_deref() == Some(style_id))
                    .then_some(*level)
            })
    }

    fn label(&mut self, properties: Option<&XmlNode>) -> String {
        let num_pr = properties.and_then(|node| node.child("numPr"));
        let mut num_id = num_pr
            .and_then(|node| node.child("numId"))
            .and_then(|node| node.attr("val"))
            .map(str::to_owned);
        let mut level = num_pr
            .and_then(|node| node.child("ilvl"))
            .and_then(|node| node.attr("val"))
            .and_then(|value| value.parse::<u32>().ok());
        let mut style_id = properties
            .and_then(|node| node.child("pStyle"))
            .and_then(|node| node.attr("val"))
            .map(str::to_owned);
        let mut visited = std::collections::HashSet::new();
        let mut numbering_style = None;
        while let Some(current_style) = style_id.clone() {
            if !visited.insert(current_style.clone()) {
                break;
            }
            let Some(style) = self.styles.get(&current_style) else {
                break;
            };
            if num_id.is_none()
                && let Some(style_num_id) = &style.num_id
            {
                num_id = Some(style_num_id.clone());
                numbering_style = Some(current_style.clone());
            }
            if level.is_none() {
                level = style.level;
            }
            style_id = style.based_on.clone();
        }
        let Some(num_id) = num_id else {
            return String::new();
        };
        if num_id == "0" {
            return String::new();
        }
        let Some(abstract_id) = self.nums.get(&num_id).cloned() else {
            return String::new();
        };
        let level = level.unwrap_or_else(|| {
            numbering_style
                .as_ref()
                .and_then(|style_id| self.level_for_style(&abstract_id, style_id))
                .unwrap_or(0)
        });
        let Some(config) = self.level_config(&num_id, &abstract_id, level) else {
            return String::new();
        };
        let key = (abstract_id.clone(), level);
        let restart_at = self
            .overrides
            .get(&(num_id.clone(), level))
            .and_then(|override_value| override_value.start);
        let value = if let Some(start) = restart_at
            && self.restarted.insert((num_id.clone(), level))
        {
            self.counters.insert(key.clone(), start);
            start
        } else {
            match self.counters.entry(key) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    *entry.get_mut() = entry.get().saturating_add(1);
                    *entry.get()
                }
                std::collections::hash_map::Entry::Vacant(entry) => *entry.insert(config.start),
            }
        };
        for deeper_level in level.saturating_add(1)..9 {
            self.counters.remove(&(abstract_id.clone(), deeper_level));
        }
        if matches!(config.format.as_str(), "bullet" | "none") {
            return String::new();
        }
        let mut rendered = String::new();
        let mut characters = config.text.chars().peekable();
        while let Some(character) = characters.next() {
            if character == '%'
                && let Some(digit) = characters
                    .peek()
                    .and_then(|character| character.to_digit(10))
            {
                characters.next();
                let reference_level = digit.saturating_sub(1);
                if let Some(reference) = self.level_config(&num_id, &abstract_id, reference_level) {
                    let number = if reference_level == level {
                        value
                    } else {
                        *self
                            .counters
                            .get(&(abstract_id.clone(), reference_level))
                            .unwrap_or(&reference.start)
                    };
                    rendered.push_str(&format_number(number, &reference.format));
                }
                continue;
            }
            rendered.push(character);
        }
        rendered.trim().to_owned()
    }
}

fn builtin_style_name(style_id: &str) -> String {
    if let Some(level) = style_id
        .strip_prefix("Heading")
        .and_then(|value| value.parse::<u8>().ok())
        .filter(|level| (1..=9).contains(level))
    {
        return format!("Heading {level}");
    }
    match style_id {
        "ListParagraph" => "List Paragraph".to_owned(),
        "ListBullet" => "List Bullet".to_owned(),
        "ListBullet2" => "List Bullet 2".to_owned(),
        "ListBullet3" => "List Bullet 3".to_owned(),
        "ListNumber" => "List Number".to_owned(),
        "ListNumber2" => "List Number 2".to_owned(),
        "ListNumber3" => "List Number 3".to_owned(),
        "ListContinue" => "List Continue".to_owned(),
        "ListContinue2" => "List Continue 2".to_owned(),
        "ListContinue3" => "List Continue 3".to_owned(),
        "MacroText" => "Macro Text".to_owned(),
        "NoSpacing" => "No Spacing".to_owned(),
        "IntenseQuote" => "Intense Quote".to_owned(),
        "Normal" | "Title" | "Subtitle" | "Caption" | "Quote" | "List" => style_id.to_owned(),
        _ => style_id.to_owned(),
    }
}

fn paragraph_style_kind(style: &str) -> Option<ElementType> {
    match style {
        "Title" | "Subtitle" | "TOCHeading" => Some(ElementType::Title),
        "Heading 1" | "Heading 2" | "Heading 3" | "Heading 4" | "Heading 5" | "Heading 6"
        | "Heading 7" | "Heading 8" | "Heading 9" => Some(ElementType::Title),
        "List" | "List 2" | "List 3" | "List Bullet" | "List Bullet 2" | "List Bullet 3"
        | "List Continue" | "List Continue 2" | "List Continue 3" | "List Number"
        | "List Number 2" | "List Number 3" | "List Paragraph" => Some(ElementType::ListItem),
        "Caption" | "Intense Quote" | "Macro Text" | "No Spacing" | "Quote" => {
            Some(ElementType::Text)
        }
        _ => None,
    }
}

fn style_category_depth(style: &str) -> u32 {
    if style == "Subtitle" {
        return 1;
    }
    if style.starts_with("Heading")
        || style.starts_with("List")
        || style.starts_with("List Bullet")
        || style.starts_with("List Continue")
        || style.starts_with("List Number")
    {
        return style
            .split_whitespace()
            .last()
            .and_then(|value| value.parse::<u32>().ok())
            .map_or(0, |number| number.saturating_sub(1));
    }
    0
}

fn parse_numbering_level(level: &XmlNode) -> Option<NumberingLevel> {
    Some(NumberingLevel {
        start: level
            .child("start")
            .and_then(|node| node.attr("val"))
            .and_then(|value| value.parse().ok())
            .unwrap_or(1),
        format: level
            .child("numFmt")
            .and_then(|node| node.attr("val"))
            .unwrap_or("decimal")
            .to_owned(),
        text: level.child("lvlText")?.attr("val")?.to_owned(),
        style: level
            .child("pStyle")
            .and_then(|node| node.attr("val"))
            .map(str::to_owned),
    })
}

fn format_number(number: u32, format: &str) -> String {
    match format {
        "decimalZero" => format!("{number:02}"),
        "upperLetter" => alphabetic_number(number, true),
        "lowerLetter" => alphabetic_number(number, false),
        "upperRoman" => roman_number(number, true),
        "lowerRoman" => roman_number(number, false),
        _ => number.to_string(),
    }
}

fn alphabetic_number(mut number: u32, uppercase: bool) -> String {
    if number == 0 {
        return "0".to_owned();
    }
    let mut letters = Vec::new();
    while number > 0 {
        number -= 1;
        let letter = char::from(b'a' + (number % 26) as u8);
        letters.push(if uppercase {
            letter.to_ascii_uppercase()
        } else {
            letter
        });
        number /= 26;
    }
    letters.into_iter().rev().collect()
}

fn roman_number(mut number: u32, uppercase: bool) -> String {
    const ROMAN: [(u32, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut output = String::new();
    for (value, symbol) in ROMAN {
        while number >= value {
            output.push_str(symbol);
            number -= value;
        }
    }
    if uppercase {
        output
    } else {
        output.to_ascii_lowercase()
    }
}

fn paragraph_links(
    paragraph: &XmlNode,
    hyperlink_targets: &std::collections::HashMap<String, String>,
) -> Vec<(String, String, usize)> {
    fn walk(
        node: &XmlNode,
        targets: &std::collections::HashMap<String, String>,
        offset: &mut usize,
        links: &mut Vec<(String, String, usize)>,
    ) {
        match node.local_name() {
            "pPr" | "rPr" | "sdtPr" => {}
            "hyperlink" => {
                let text = paragraph_text(node);
                let start = *offset;
                if let Some(url) = node
                    .attr("id")
                    .and_then(|id| targets.get(id))
                    .filter(|url| !url.is_empty())
                    && !text.is_empty()
                {
                    links.push((text.clone(), url.clone(), start));
                }
                *offset += text.chars().count();
            }
            "r" => *offset += paragraph_text(node).chars().count(),
            _ => {
                for child in &node.children {
                    walk(child, targets, offset, links);
                }
            }
        }
    }

    let mut offset = 0;
    let mut links = Vec::new();
    walk(paragraph, hyperlink_targets, &mut offset, &mut links);
    links
}

fn paragraph_text(node: &XmlNode) -> String {
    fn collect(node: &XmlNode, output: &mut String) {
        match node.local_name() {
            "pPr" | "rPr" | "sdtPr" => (),
            "t" | "delText" => output.push_str(&node.text),
            "tab" => output.push('\t'),
            "br" | "cr" => output.push('\n'),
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

fn table_element(table: &XmlNode, include_html: bool) -> Element {
    let rows: Vec<Vec<String>> = table
        .children
        .iter()
        .filter(|node| node.local_name() == "tr")
        .map(|row| {
            row.children
                .iter()
                .filter(|node| node.local_name() == "tc")
                .map(|cell| {
                    cell.descendants("p")
                        .into_iter()
                        .map(paragraph_text)
                        .map(|text| text.trim().to_owned())
                        .filter(|text| !text.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .collect()
        })
        .collect();
    let body = rows
        .iter()
        .flatten()
        .filter(|cell| !cell.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let mut element = Element::new(ElementType::Table, body);
    if include_html {
        let html = rows
            .iter()
            .map(|row| {
                format!(
                    "<tr>{}</tr>",
                    row.iter()
                        .map(|cell| format!("<td>{}</td>", escape_html(cell)))
                        .collect::<String>()
                )
            })
            .collect::<String>();
        set_json(
            element.metadata_mut(),
            "text_as_html",
            &serde_json::json!(format!("<table>{html}</table>")).to_string(),
        );
    }
    element
}

fn has_explicit_page_break(paragraph: &XmlNode) -> bool {
    paragraph
        .descendants("br")
        .into_iter()
        .any(|node| node.attr("type") == Some("page"))
}

fn add_metadata(element: &mut Element, page: u32) {
    let metadata = element.metadata_mut();
    set_json(
        metadata,
        "filetype",
        "\"application/vnd.openxmlformats-officedocument.wordprocessingml.document\"",
    );
    set_json(metadata, "detection_origin", "\"docx\"");
    set_json(metadata, "page_number", &page.to_string());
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
