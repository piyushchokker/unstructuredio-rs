//! Newline-delimited JSON partitioning.

use crate::documents::elements::{Element, ElementParseError, ElementType};
use crate::partition::json::{is_element_shaped, pretty_json};
use serde_json::Value;
use std::path::Path;

/// Error raised while reading or partitioning NDJSON.
#[derive(Debug)]
pub enum NdjsonPartitionError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
    InvalidJson(String),
    InvalidElements(ElementParseError),
}

impl std::fmt::Display for NdjsonPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read NDJSON document: {error}"),
            Self::Decode(error) => write!(f, "could not decode NDJSON document: {error}"),
            Self::InvalidJson(error) => write!(f, "not valid NDJSON: {error}"),
            Self::InvalidElements(error) => write!(f, "invalid serialized elements: {error}"),
        }
    }
}

impl std::error::Error for NdjsonPartitionError {}

/// Partition NDJSON into restored Unstructured elements or one text element
/// per nonblank JSON line.
pub fn partition_ndjson(text: &str) -> Result<Vec<Element>, NdjsonPartitionError> {
    let mut values = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        values.push(
            serde_json::from_str::<Value>(line)
                .map_err(|error| NdjsonPartitionError::InvalidJson(error.to_string()))?,
        );
    }
    if values.is_empty() {
        return Ok(Vec::new());
    }

    let rehydrated = values.iter().all(is_element_shaped);
    let mut elements = if rehydrated {
        let json = serde_json::to_string(&values)
            .map_err(|error| NdjsonPartitionError::InvalidJson(error.to_string()))?;
        Element::elements_from_json(&json).map_err(NdjsonPartitionError::InvalidElements)?
    } else {
        values
            .iter()
            .map(|value| {
                pretty_json(value)
                    .map(|pretty| Element::new(ElementType::Text, pretty))
                    .map_err(|error| NdjsonPartitionError::InvalidJson(error.to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    for element in &mut elements {
        let _ = element
            .metadata_mut()
            .set_json("filetype", "\"application/x-ndjson\"");
    }
    crate::partition::language::apply_document_language_metadata(&mut elements, None);
    if !rehydrated {
        crate::documents::elements::assign_and_map_hash_ids(&mut elements);
    }
    Ok(elements)
}

/// Read and partition an NDJSON file with optional explicit text encoding.
pub fn partition_ndjson_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, NdjsonPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(NdjsonPartitionError::Io)?;
    let text = crate::partition::encoding::decode_bytes(&bytes, encoding)
        .map_err(NdjsonPartitionError::Decode)?;
    let mut elements = partition_ndjson(&text)?;
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    crate::partition::file_metadata::apply_last_modified(&mut elements, path);
    Ok(elements)
}
