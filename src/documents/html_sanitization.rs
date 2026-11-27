//! HTML and attribute sanitization compatible with Unstructured's HTML policy.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

const TAGS: &[&str] = &[
    "body",
    "div",
    "section",
    "header",
    "footer",
    "aside",
    "nav",
    "figure",
    "figcaption",
    "hr",
    "br",
    "span",
    "p",
    "blockquote",
    "pre",
    "address",
    "time",
    "mark",
    "ins",
    "del",
    "cite",
    "sub",
    "sup",
    "b",
    "i",
    "s",
    "code",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "ul",
    "ol",
    "li",
    "dl",
    "table",
    "caption",
    "thead",
    "tbody",
    "tfoot",
    "tr",
    "td",
    "th",
    "a",
    "img",
    "svg",
    "audio",
    "video",
    "form",
    "input",
    "label",
    "button",
    "math",
    "meta",
];
const GLOBAL_ATTRS: &[&str] = &[
    "class", "id", "style", "title", "dir", "lang", "role", "name", "align",
];
const URL_ATTRS: &[&str] = &[
    "action",
    "cite",
    "data-src",
    "formaction",
    "href",
    "poster",
    "src",
    "srcset",
    "xlink:href",
];
const CSS_PROPERTIES: &[&str] = &[
    "background-color",
    "border",
    "border-bottom",
    "border-collapse",
    "border-color",
    "border-left",
    "border-right",
    "border-style",
    "border-top",
    "border-width",
    "color",
    "font-style",
    "font-weight",
    "text-align",
    "text-decoration",
    "vertical-align",
    "white-space",
];

/// An attribute value accepted by [`sanitize_attributes`].
#[derive(Clone, Debug, PartialEq)]
pub enum AttributeValue {
    String(String),
    Strings(Vec<String>),
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
}

impl AttributeValue {
    fn as_text(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::String(v) => Some(Cow::Borrowed(v)),
            Self::Strings(v) => v.first().map(|s| Cow::Borrowed(s.as_str())),
            Self::Null => Some(Cow::Borrowed("")),
            Self::Bool(v) => Some(Cow::Owned(v.to_string())),
            Self::Integer(v) => Some(Cow::Owned(v.to_string())),
            Self::Float(v) => Some(Cow::Owned(v.to_string())),
        }
    }
}

fn tag_attrs(tag: &str) -> &'static [&'static str] {
    match tag {
        "a" => &["href", "target", "rel"],
        "img" => &["src", "alt", "width", "height"],
        "svg" => &["src", "alt", "width", "height", "xlink:href"],
        "audio" => &["src", "controls"],
        "video" => &["src", "controls", "poster", "width", "height"],
        "input" => &["type", "checked", "value", "placeholder"],
        "td" | "th" => &["colspan", "rowspan", "headers", "scope"],
        "ol" => &["start", "type"],
        "label" => &["for"],
        "meta" => &["charset", "content"],
        "time" => &["datetime"],
        _ => &[],
    }
}

fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || matches!(first, '_' | ':'))
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'))
}

fn event_name(name: &str) -> bool {
    name.trim().to_ascii_lowercase().starts_with("on")
}

fn attr_allowed(tag: &str, name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    GLOBAL_ATTRS.contains(&name.as_str())
        || tag_attrs(tag).contains(&name.as_str())
        || name.starts_with("data-")
        || name.starts_with("aria-")
}

fn normalized_url(value: &str) -> String {
    value
        .chars()
        .filter(|c| !c.is_ascii() || !c.is_ascii_control() && !c.is_ascii_whitespace())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn url_allowed(tag: &str, attr: &str, value: &str) -> bool {
    let normalized = normalized_url(value);
    let colon = normalized.find(':');
    let scheme = colon
        .filter(|&i| {
            let prefix = &normalized[..i];
            !prefix.is_empty()
                && prefix.as_bytes()[0].is_ascii_alphabetic()
                && prefix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-'))
        })
        .map(|i| &normalized[..i]);
    let Some(scheme) = scheme else { return true };
    if !matches!(scheme, "http" | "https" | "mailto" | "tel" | "data") {
        return false;
    }
    if scheme != "data" {
        return true;
    }
    if tag != "img" || attr != "src" {
        return false;
    }
    let Some((mime, _)) = normalized
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(','))
    else {
        return false;
    };
    let mime = mime.split(';').next().unwrap_or("");
    matches!(
        mime,
        "image/avif"
            | "image/bmp"
            | "image/gif"
            | "image/jpeg"
            | "image/jpg"
            | "image/png"
            | "image/webp"
            | "image/x-icon"
    )
}

/// Retain only attributes permitted for an element, dropping event handlers and unsafe URLs.
pub fn sanitize_attributes(
    tag: &str,
    attrs: &[(String, AttributeValue)],
) -> Vec<(String, AttributeValue)> {
    let tag = tag.to_ascii_lowercase();
    attrs
        .iter()
        .filter_map(|(raw_name, value)| {
            let name = raw_name.trim();
            let lower = name.to_ascii_lowercase();
            if !valid_name(name) || event_name(name) || !attr_allowed(&tag, &lower) {
                return None;
            }
            if URL_ATTRS.contains(&lower.as_str())
                && let Some(text) = value.as_text()
                && !url_allowed(&tag, &lower, &text)
            {
                return None;
            }
            if lower == "style" {
                let text = value.as_text()?;
                let safe = sanitize_style(&text);
                if safe.is_empty() {
                    return None;
                }
                return Some((name.to_owned(), AttributeValue::String(safe)));
            }
            Some((name.to_owned(), value.clone()))
        })
        .collect()
}

fn sanitize_style(style: &str) -> String {
    let style = style.replace("/*", "").replace("*/", "");
    style
        .split(';')
        .filter_map(|declaration| {
            let (key, value) = declaration.split_once(':')?;
            let key = key.trim().to_ascii_lowercase();
            let value = value.split_whitespace().collect::<Vec<_>>().join(" ");
            if value.is_empty() || !CSS_PROPERTIES.contains(&key.as_str()) {
                return None;
            }
            let lower = value.to_ascii_lowercase();
            if [
                "@import",
                "expression(",
                "url(",
                "javascript:",
                "vbscript:",
                "data:",
                "-moz-binding",
                "behavior:",
            ]
            .iter()
            .any(|needle| lower.contains(needle))
            {
                return None;
            }
            Some(format!("{key}: {value}"))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn add_blank_target_rel(html: &str) -> String {
    let mut output = String::with_capacity(html.len());
    let mut cursor = 0;
    while let Some(offset) = html[cursor..].to_ascii_lowercase().find("<a ") {
        let start = cursor + offset;
        output.push_str(&html[cursor..start]);
        let Some(end_rel) = html[start..].find('>') else {
            output.push_str(&html[start..]);
            return output;
        };
        let end = start + end_rel;
        let tag = &html[start..=end];
        let lower = tag.to_ascii_lowercase();
        let target_blank = lower.split_whitespace().any(|part| {
            part.trim_end_matches(['>', '/', '"', '\''])
                .trim_start_matches(['"', '\''])
                .strip_prefix("target=")
                .is_some_and(|v| v == "_blank")
        });
        let has_rel = lower
            .split_whitespace()
            .any(|part| part.starts_with("rel="));
        if target_blank && !has_rel {
            let insertion = if tag.ends_with(" />") { end - 2 } else { end };
            output.push_str(&html[start..insertion]);
            output.push_str(" rel=\"noopener noreferrer\"");
            output.push_str(&html[insertion..=end]);
        } else {
            output.push_str(tag);
        }
        cursor = end + 1;
    }
    output.push_str(&html[cursor..]);
    output
}

/// Sanitize an HTML fragment using the package's tag, attribute, URL, and CSS allowlists.
pub fn sanitize_html_fragment(html: &str) -> String {
    let tags: HashSet<&str> = TAGS.iter().copied().collect();
    let generic: HashSet<&str> = GLOBAL_ATTRS.iter().copied().collect();
    let mut tag_attrs_map: HashMap<&str, HashSet<&str>> = HashMap::new();
    for tag in TAGS {
        let attrs = tag_attrs(tag);
        if !attrs.is_empty() {
            tag_attrs_map.insert(tag, attrs.iter().copied().collect());
        }
    }
    let css: HashSet<&str> = CSS_PROPERTIES.iter().copied().collect();
    let mut builder = ammonia::Builder::default();
    builder
        .tags(tags)
        .generic_attributes(generic)
        .tag_attributes(tag_attrs_map)
        .url_schemes(
            ["http", "https", "mailto", "tel", "data"]
                .into_iter()
                .collect(),
        )
        .generic_attribute_prefixes(["data-", "aria-"].into_iter().collect())
        .clean_content_tags(HashSet::new())
        .link_rel(None)
        .strip_comments(true)
        .filter_style_properties(css);
    builder.attribute_filter(|element, attribute, value| {
        if event_name(attribute)
            || URL_ATTRS.contains(&attribute.to_ascii_lowercase().as_str())
                && !url_allowed(element, &attribute.to_ascii_lowercase(), value)
        {
            return None;
        }
        if attribute.eq_ignore_ascii_case("style") {
            let safe = sanitize_style(value);
            return (!safe.is_empty()).then_some(Cow::Owned(safe));
        }
        Some(Cow::Borrowed(value))
    });
    add_blank_target_rel(&builder.clean(html).to_string())
}
