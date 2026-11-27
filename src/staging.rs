//! Serialization and restoration helpers for element collections.

use crate::documents::elements::{Element, ElementParseError, MetadataError};
use serde::Serialize;
use serde_json::{Map, Value};

/// Restore elements from a Python-compatible JSON array.
pub fn elements_from_json(json: &str) -> Result<Vec<Element>, ElementParseError> {
    Element::elements_from_json(json)
}

/// Serialize elements as a sorted, four-space-indented JSON array.
pub fn elements_to_json(elements: &[Element]) -> Result<String, MetadataError> {
    elements_to_json_with_indent(elements, 4)
}

/// Serialize elements as a sorted JSON array with the requested indentation width.
pub fn elements_to_json_with_indent(
    elements: &[Element],
    indent: usize,
) -> Result<String, MetadataError> {
    let values = elements
        .iter()
        .map(Element::to_staging_value)
        .collect::<Result<Vec<_>, _>>()?;
    let mut value = Value::Array(values);
    sort_object_keys(&mut value);

    let spaces = vec![b' '; indent];
    let formatter = serde_json::ser::PrettyFormatter::with_indent(&spaces);
    let mut output = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut output, formatter);
    value
        .serialize(&mut serializer)
        .map_err(|error| MetadataError::InvalidJson(error.to_string()))?;
    String::from_utf8(output).map_err(|error| MetadataError::InvalidJson(error.to_string()))
}

fn sort_object_keys(value: &mut Value) {
    match value {
        Value::Array(values) => values.iter_mut().for_each(sort_object_keys),
        Value::Object(object) => {
            for value in object.values_mut() {
                sort_object_keys(value);
            }
            let mut entries: Vec<_> = std::mem::take(object).into_iter().collect();
            entries.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
            *object = entries.into_iter().collect::<Map<_, _>>();
        }
        _ => {}
    }
}
