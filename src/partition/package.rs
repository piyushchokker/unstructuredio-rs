//! Helpers for resolving relationship targets inside OOXML ZIP packages.

/// Resolve an internal OPC relationship target relative to its source directory.
///
/// Percent escapes are decoded before path normalization so encoded parent
/// segments cannot bypass the package-root boundary check.
pub(crate) fn resolve_internal_target(base_directory: &str, target: &str) -> Option<String> {
    let decoded = decode_uri_path(target)?;
    if decoded.contains(['\\', '?', '#']) {
        return None;
    }
    let mut components = if decoded.starts_with('/') {
        Vec::new()
    } else {
        base_directory
            .split('/')
            .filter(|component| !component.is_empty())
            .map(str::to_owned)
            .collect()
    };
    for component in decoded.trim_start_matches('/').split('/') {
        match component {
            "" | "." => {}
            ".." => {
                components.pop()?;
            }
            value => components.push(value.to_owned()),
        }
    }
    (!components.is_empty()).then(|| components.join("/"))
}

fn decode_uri_path(path: &str) -> Option<String> {
    let bytes = path.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = *bytes.get(index + 1)?;
            let low = *bytes.get(index + 2)?;
            decoded.push(hex_value(high)? * 16 + hex_value(low)?);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).ok()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
