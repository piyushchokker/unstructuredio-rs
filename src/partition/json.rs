//! JSON partitioning and serialized-element rehydration.

use crate::documents::elements::{
    Element, ElementParseError, ElementType, assign_and_map_hash_ids,
};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Errors raised while reading or partitioning a JSON document.
#[derive(Debug)]
pub enum JsonPartitionError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
    InvalidJson(String),
    InvalidElements(ElementParseError),
}

impl std::fmt::Display for JsonPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read JSON document: {error}"),
            Self::Decode(error) => write!(f, "could not decode JSON document: {error}"),
            Self::InvalidJson(error) => write!(f, "not valid JSON: {error}"),
            Self::InvalidElements(error) => write!(f, "invalid serialized elements: {error}"),
        }
    }
}

impl std::error::Error for JsonPartitionError {}

/// Partition JSON text. Arrays of serialized Unstructured elements are restored;
/// other JSON values become pretty-printed text elements.
pub fn partition_json(text: &str) -> Result<Vec<Element>, JsonPartitionError> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let value: Value = serde_json::from_str(text)
        .map_err(|error| JsonPartitionError::InvalidJson(error.to_string()))?;
    let rehydrated = is_element_array(&value);
    let mut elements = if rehydrated {
        Element::elements_from_json(text).map_err(JsonPartitionError::InvalidElements)?
    } else {
        let values: Vec<&Value> = match &value {
            Value::Array(items) if items.is_empty() => return Ok(Vec::new()),
            Value::Array(items) if items.iter().all(Value::is_object) => items.iter().collect(),
            _ => vec![&value],
        };
        let mut elements: Vec<_> = values
            .into_iter()
            .map(|value| pretty_json(value).map(|text| Element::new(ElementType::Text, text)))
            .collect::<Result<_, _>>()?;
        for element in &mut elements {
            let _ = element
                .metadata_mut()
                .set_json("filetype", "\"application/json\"");
        }
        elements
    };
    crate::partition::language::apply_document_language_metadata(&mut elements, None);
    if !rehydrated {
        assign_and_map_hash_ids(&mut elements);
    }
    Ok(elements)
}

/// Read and partition a UTF-8 JSON file, recording its source path.
pub fn partition_json_file(path: impl AsRef<Path>) -> Result<Vec<Element>, JsonPartitionError> {
    partition_json_file_with_encoding(path, None)
}

/// Read and partition a JSON file with an optional explicit encoding.
pub fn partition_json_file_with_encoding(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, JsonPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(JsonPartitionError::Io)?;
    let text = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(JsonPartitionError::Decode)?;
    let mut elements = partition_json(&text)?;
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    crate::partition::file_metadata::apply_last_modified(&mut elements, path);
    Ok(elements)
}

fn is_element_array(value: &Value) -> bool {
    let Some(items) = value.as_array() else {
        return false;
    };
    !items.is_empty() && items.iter().all(is_element_shaped)
}

pub(crate) fn is_element_shaped(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    let Some(type_name) = object.get("type").and_then(Value::as_str) else {
        return false;
    };
    if object
        .get("metadata")
        .is_some_and(|metadata| !metadata.is_null() && !metadata.is_object())
    {
        return false;
    }
    if type_name == "CheckBox" {
        return object.get("checked").is_some_and(Value::is_boolean);
    }
    // Keep this list aligned with Python's TYPE_TO_TEXT_ELEMENT_MAP. The
    // general element deserializer recognizes a few additional aliases (for
    // example "Text" and "List") that the JSON rehydration predicate does
    // not; accepting those here changes arbitrary JSON into elements.
    matches!(
        type_name,
        "Title"
            | "Section-header"
            | "Headline"
            | "Subheadline"
            | "Field-Name"
            | "UncategorizedText"
            | "CompositeElement"
            | "NarrativeText"
            | "Paragraph"
            | "Abstract"
            | "Threading"
            | "Form"
            | "Value"
            | "Link"
            | "ListItem"
            | "BulletedText"
            | "List-item"
            | "Header"
            | "Page-header"
            | "Footer"
            | "Page-footer"
            | "Footnote"
            | "FigureCaption"
            | "Caption"
            | "Image"
            | "Figure"
            | "Picture"
            | "Table"
            | "Address"
            | "EmailAddress"
            | "Formula"
            | "PageBreak"
            | "CodeSnippet"
            | "PageNumber"
            | "FormKeysValues"
            | "DocumentData"
            | "TableChunk"
    ) && object.get("text").is_some_and(Value::is_string)
}

pub(crate) fn pretty_json(value: &Value) -> Result<String, JsonPartitionError> {
    let ordered = sorted(value);
    let mut output = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b"  ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut output, formatter);
    ordered
        .serialize(&mut serializer)
        .map_err(|error| JsonPartitionError::InvalidJson(error.to_string()))?;
    String::from_utf8(output).map_err(|error| {
        JsonPartitionError::InvalidJson(format!("JSON serializer emitted invalid UTF-8: {error}"))
    })
}

fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let sorted: BTreeMap<_, _> = object
                .iter()
                .map(|(key, value)| (key, sorted(value)))
                .collect();
            let mut map = Map::new();
            for (key, value) in sorted {
                map.insert(key.clone(), value);
            }
            Value::Object(map)
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

use serde::Serialize;
