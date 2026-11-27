//! HTML document partitioning with an HTML5 tree parser.

use crate::documents::elements::{Element, ElementMetadata, ElementType};
use scraper::{ElementRef, Html, Node};
use std::collections::BTreeMap;
use std::path::Path;

/// HTML partitioning options supported by this implementation.
#[derive(Clone, Debug, Default)]
pub struct HtmlOptions {
    /// Ignore content inside `header` and `footer` elements.
    pub skip_headers_and_footers: bool,
    /// Record the originating partitioner in debug metadata.
    pub detection_origin: Option<String>,
    /// Base64 payloads keyed by the exact source value in an image's `src` or
    /// `data-src` attribute. Used by container formats that embed image assets.
    pub image_payloads: BTreeMap<String, HtmlImagePayload>,
}

/// An embedded image payload supplied to the HTML partitioner.
#[derive(Clone, Debug)]
pub struct HtmlImagePayload {
    /// Image media type, such as `image/png`.
    pub mime_type: String,
    /// Standard Base64-encoded image bytes.
    pub base64: String,
}

/// Error while loading HTML from a local file.
#[derive(Debug)]
pub enum HtmlPartitionError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
}

impl std::fmt::Display for HtmlPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read HTML document: {error}"),
            Self::Decode(error) => write!(f, "could not decode HTML document: {error}"),
        }
    }
}

impl std::error::Error for HtmlPartitionError {}

/// Parse and partition a local HTML file.
pub fn partition_html_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, HtmlPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(HtmlPartitionError::Io)?;
    let source = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(HtmlPartitionError::Decode)?;
    let mut elements = partition_html_with_options(&source, &HtmlOptions::default());
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    Ok(elements)
}

/// Parse an HTML document and return its visible block content as elements.
pub fn partition_html(source: &str) -> Vec<Element> {
    partition_html_with_options(source, &HtmlOptions::default())
}

/// Parse an HTML document with header and footer filtering options.
///
/// This parser preserves block boundaries, headings, list items, code blocks,
/// tables, image alternatives, and link text/URL annotations. Nested flow
/// behavior, full table normalization, and the ontology parser path remain
/// parity work.
pub fn partition_html_with_options(source: &str, options: &HtmlOptions) -> Vec<Element> {
    if source.trim().is_empty() {
        return Vec::new();
    }
    let document = Html::parse_document(source);
    let mut elements = Vec::new();
    walk_flow(document.root_element(), options, &mut elements);
    for element in &mut elements {
        let _ = element.metadata_mut().set_json("filetype", "\"text/html\"");
        if let Some(origin) = options.detection_origin.as_deref()
            && let Ok(value) = serde_json::to_string(origin)
        {
            let _ = element.metadata_mut().set_json("detection_origin", &value);
        }
    }
    elements
}

fn walk_flow(element: ElementRef<'_>, options: &HtmlOptions, output: &mut Vec<Element>) {
    let tag = element.value().name();
    if is_removed(tag) || options.skip_headers_and_footers && matches!(tag, "header" | "footer") {
        return;
    }
    if tag == "img" {
        image_element(element, options, output);
        return;
    }
    if tag == "table" {
        table_element(element, output);
        return;
    }
    if let Some(kind) = block_kind(tag) {
        let content = if tag == "pre" {
            raw_text(element).trim_matches('\n').to_owned()
        } else {
            normalize(&raw_text(element))
        };
        if !content.is_empty() {
            let mut item = Element::new(kind, content);
            apply_link_annotations(&mut item, link_annotations(element));
            if matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6") {
                let depth = tag[1..].parse::<u8>().unwrap_or(1).saturating_sub(1);
                let _ = item
                    .metadata_mut()
                    .set_json("category_depth", &depth.to_string());
            }
            output.push(item);
        }
        // Nested flow children are separate source paragraphs. Avoid emitting a
        // block's flattened descendant text twice.
        for child in element.children() {
            if let Some(child) = ElementRef::wrap(child)
                && is_block(child.value().name())
            {
                walk_flow(child, options, output);
            }
        }
        return;
    }

    let mut inline_text = String::new();
    let mut inline_links = Vec::new();
    for child in element.children() {
        match child.value() {
            Node::Text(text) => inline_text.push_str(text),
            Node::Element(_) => {
                if let Some(child_element) = ElementRef::wrap(child) {
                    let child_tag = child_element.value().name();
                    if is_removed(child_tag)
                        || options.skip_headers_and_footers
                            && matches!(child_tag, "header" | "footer")
                    {
                        continue;
                    }
                    if is_block(child_tag) {
                        emit_flow_text(&inline_text, std::mem::take(&mut inline_links), output);
                        inline_text.clear();
                        walk_flow(child_element, options, output);
                    } else {
                        inline_text.push_str(&raw_text(child_element));
                        inline_links.extend(link_annotations(child_element));
                    }
                }
            }
            _ => {}
        }
    }
    emit_flow_text(&inline_text, inline_links, output);
}

fn block_kind(tag: &str) -> Option<ElementType> {
    match tag {
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => Some(ElementType::Title),
        "p" => None,
        "li" | "dt" | "dd" => Some(ElementType::ListItem),
        "pre" => Some(ElementType::CodeSnippet),
        _ => None,
    }
}

fn is_block(tag: &str) -> bool {
    block_kind(tag).is_some()
        || matches!(
            tag,
            "address"
                | "article"
                | "aside"
                | "blockquote"
                | "body"
                | "div"
                | "footer"
                | "header"
                | "main"
                | "section"
                | "ul"
                | "ol"
                | "dl"
                | "p"
                | "img"
                | "table"
        )
}

fn is_removed(tag: &str) -> bool {
    matches!(
        tag,
        "script"
            | "style"
            | "head"
            | "title"
            | "nav"
            | "form"
            | "input"
            | "button"
            | "label"
            | "iframe"
            | "svg"
            | "canvas"
            | "video"
            | "audio"
            | "template"
            | "details"
            | "figure"
            | "hr"
    )
}

fn raw_text(element: ElementRef<'_>) -> String {
    let mut text = String::new();
    append_visible_text(element, &mut text);
    text
}

fn append_visible_text(element: ElementRef<'_>, output: &mut String) {
    for child in element.children() {
        match child.value() {
            Node::Text(text) => output.push_str(text),
            Node::Element(_) => {
                if let Some(child) = ElementRef::wrap(child) {
                    let tag = child.value().name();
                    if tag == "br" {
                        output.push('\n');
                    } else if !is_removed(tag) {
                        append_visible_text(child, output);
                    }
                }
            }
            _ => {}
        }
    }
}

fn normalize(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn emit_flow_text(text: &str, links: Vec<(String, String)>, output: &mut Vec<Element>) {
    let text = normalize(text);
    if !text.is_empty() {
        let mut element = Element::new(
            crate::partition::text::classify(&text),
            crate::partition::text::clean_bullet(&text),
        );
        apply_link_annotations(&mut element, links);
        output.push(element);
    }
}

fn link_annotations(element: ElementRef<'_>) -> Vec<(String, String)> {
    fn collect(element: ElementRef<'_>, output: &mut Vec<(String, String)>) {
        if element.value().name() == "a"
            && let Some(href) = element.attr("href")
        {
            let text = normalize(&raw_text(element));
            if !href.is_empty() && !text.is_empty() {
                output.push((text, href.to_owned()));
            }
        }
        for child in element.child_elements() {
            if !is_removed(child.value().name()) {
                collect(child, output);
            }
        }
    }

    let mut links = Vec::new();
    collect(element, &mut links);
    links
}

fn apply_link_annotations(element: &mut Element, links: Vec<(String, String)>) {
    if links.is_empty() {
        return;
    }
    let (texts, urls): (Vec<_>, Vec<_>) = links.into_iter().unzip();
    set_json_value(element.metadata_mut(), "link_texts", &texts);
    set_json_value(element.metadata_mut(), "link_urls", &urls);
}

fn set_json_value(metadata: &mut ElementMetadata, key: &str, value: &impl serde::Serialize) {
    if let Ok(json) = serde_json::to_string(value) {
        let _ = metadata.set_json(key, &json);
    }
}

fn image_element(element: ElementRef<'_>, options: &HtmlOptions, output: &mut Vec<Element>) {
    let src = element
        .attr("data-src")
        .or_else(|| element.attr("src"))
        .unwrap_or("")
        .trim();
    if src.is_empty() {
        return;
    }
    let alt = element.attr("alt").unwrap_or("").trim();
    let mut image = Element::new(ElementType::Image, alt);
    if let Some(payload) = options.image_payloads.get(src) {
        set_json_string(image.metadata_mut(), "image_mime_type", &payload.mime_type);
        set_json_string(image.metadata_mut(), "image_base64", &payload.base64);
    } else if let Some(data) = src.strip_prefix("data:") {
        if let Some((mime, body)) = data.split_once(";base64,") {
            set_json_string(image.metadata_mut(), "image_mime_type", mime);
            set_json_string(image.metadata_mut(), "image_base64", body);
        } else {
            set_json_string(image.metadata_mut(), "image_url", src);
        }
    } else {
        set_json_string(image.metadata_mut(), "image_url", src);
    }
    output.push(image);
}

fn table_element(table: ElementRef<'_>, output: &mut Vec<Element>) {
    let Ok(row_selector) = scraper::Selector::parse("tr") else {
        return;
    };
    let mut rows = Vec::new();
    for row in table.select(&row_selector) {
        let cells: Vec<String> = row
            .child_elements()
            .filter(|cell| matches!(cell.value().name(), "td" | "th"))
            .map(|cell| normalize(&raw_text(cell)))
            .collect();
        if !cells.is_empty() {
            rows.push(
                cells
                    .into_iter()
                    .filter(|cell| !cell.is_empty())
                    .collect::<Vec<_>>()
                    .join(" "),
            );
        }
    }
    let value = rows.join(" ").trim().to_owned();
    if value.is_empty() {
        return;
    }
    let mut element = Element::new(ElementType::Table, value);
    let html = crate::documents::html_sanitization::sanitize_html_fragment(&table.html());
    set_json_string(element.metadata_mut(), "text_as_html", &html);
    output.push(element);
}

fn set_json_string(metadata: &mut ElementMetadata, key: &str, value: &str) {
    if let Ok(json) = serde_json::to_string(value) {
        let _ = metadata.set_json(key, &json);
    }
}
