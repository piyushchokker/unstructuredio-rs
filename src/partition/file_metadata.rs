//! Metadata shared by file-backed partitioners.

use crate::documents::elements::Element;
use chrono::{DateTime, Local};
use std::path::Path;

/// Attach the local-timezone modification timestamp used by the Python metadata decorator.
pub(crate) fn apply_last_modified(elements: &mut [Element], path: &Path) {
    let last_modified = std::fs::metadata(path)
        .ok()
        .and_then(|metadata| metadata.modified().ok())
        .map(|modified| {
            DateTime::<Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string()
        });
    if let Some(value) = last_modified {
        let Ok(value) = serde_json::to_string(&value) else {
            return;
        };
        for element in elements {
            let _ = element.metadata_mut().set_json("last_modified", &value);
        }
    }
}

/// Override element timestamps, matching the shared Python metadata decorator.
pub(crate) fn apply_last_modified_override(elements: &mut [Element], value: Option<&str>) {
    if let Some(value) = value.filter(|value| !value.is_empty())
        && let Ok(value) = serde_json::to_string(value)
    {
        for element in elements {
            let attached_to_filename = element
                .metadata()
                .get_json("attached_to_filename")
                .and_then(|attached| serde_json::from_str::<String>(&attached).ok())
                .is_some_and(|attached| !attached.is_empty());
            if !attached_to_filename {
                let _ = element.metadata_mut().set_json("last_modified", &value);
            }
        }
    }
}
