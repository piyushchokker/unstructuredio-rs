//! Strict byte-to-text decoding shared by file partitioners.

use encoding_rs::{Encoding, UTF_8};

/// A decoding failure.
#[derive(Debug)]
pub enum DecodeError {
    UnknownEncoding(String),
    InvalidSequence(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownEncoding(label) => write!(f, "unknown text encoding: {label}"),
            Self::InvalidSequence(label) => {
                write!(f, "input contains invalid {label} byte sequences")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// Decode bytes strictly using an explicit encoding or UTF-8/BOM detection.
///
/// The source uses charset-normalizer for statistical fallback; this function
/// intentionally reports invalid UTF-8 when no encoding is supplied rather
/// than guessing a legacy codec.
pub fn decode_bytes(bytes: &[u8], encoding: Option<&str>) -> Result<String, DecodeError> {
    if let Some(label) = encoding {
        let normalized = label.trim().to_ascii_lowercase().replace('_', "-");
        let strip_utf8_bom = normalized == "utf-8-sig";
        let label = if strip_utf8_bom {
            "utf-8"
        } else {
            normalized.as_str()
        };
        let Some(codec) = Encoding::for_label(label.as_bytes()) else {
            return Err(DecodeError::UnknownEncoding(label.to_owned()));
        };
        let bytes = if strip_utf8_bom {
            bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes)
        } else {
            bytes
        };
        if matches!(label, "ascii" | "us-ascii" | "ansi-x3.4-1968") && !bytes.is_ascii() {
            return Err(DecodeError::InvalidSequence(label.to_owned()));
        }
        return strict_decode(codec, bytes, label);
    }
    if let Some((codec, bom_len)) = Encoding::for_bom(bytes) {
        return strict_decode(codec, &bytes[bom_len..], codec.name());
    }
    strict_decode(UTF_8, bytes, "utf-8")
}

fn strict_decode(
    codec: &'static Encoding,
    bytes: &[u8],
    label: &str,
) -> Result<String, DecodeError> {
    let (decoded, had_errors) = codec.decode_without_bom_handling(bytes);
    if had_errors {
        return Err(DecodeError::InvalidSequence(label.to_owned()));
    }
    Ok(decoded.into_owned())
}
