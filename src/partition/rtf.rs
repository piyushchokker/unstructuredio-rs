//! Basic native RTF text extraction without a Python or Pandoc runtime.

use crate::documents::elements::Element;
use std::path::Path;

/// Failure while reading or decoding an RTF file.
#[derive(Debug)]
pub enum RtfError {
    Io(std::io::Error),
    Decode(crate::partition::encoding::DecodeError),
}
impl std::fmt::Display for RtfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read RTF document: {error}"),
            Self::Decode(error) => write!(f, "could not decode RTF document: {error}"),
        }
    }
}
impl std::error::Error for RtfError {}

/// Extract visible text from RTF and partition it into document elements.
pub fn partition_rtf(input: &str) -> Vec<Element> {
    let decoded = decode_rtf(input);
    crate::partition::text::partition_text(&decoded)
}

/// Read and partition an RTF file.
pub fn partition_rtf_file(
    path: impl AsRef<Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, RtfError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(RtfError::Io)?;
    let text = if let Some(label) = encoding {
        crate::partition::encoding::decode_bytes(&bytes, Some(label)).map_err(RtfError::Decode)?
    } else if let Some((codec, bom_len)) = encoding_rs::Encoding::for_bom(&bytes) {
        let (decoded, had_errors) = codec.decode_without_bom_handling(&bytes[bom_len..]);
        if had_errors {
            return Err(RtfError::Decode(
                crate::partition::encoding::DecodeError::InvalidSequence(codec.name().to_owned()),
            ));
        }
        decoded.into_owned()
    } else {
        let (decoded, had_errors) = encoding_rs::WINDOWS_1252.decode_without_bom_handling(&bytes);
        if had_errors {
            return Err(RtfError::Decode(
                crate::partition::encoding::DecodeError::InvalidSequence("windows-1252".to_owned()),
            ));
        }
        decoded.into_owned()
    };
    let mut elements = partition_rtf(&text);
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
        let _ = element
            .metadata_mut()
            .set_json("filetype", "\"application/rtf\"");
        if let Ok(modified) = std::fs::metadata(path).and_then(|meta| meta.modified()) {
            let value = chrono::DateTime::<chrono::Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string();
            if let Ok(json) = serde_json::to_string(&value) {
                let _ = element.metadata_mut().set_json("last_modified", &json);
            }
        }
    }
    Ok(elements)
}

fn decode_rtf(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut output = String::new();
    let mut index = 0;
    let mut skip_fallback_chars = 0_u8;
    let mut fallback_count = 1_u8;
    let mut codec = encoding_rs::WINDOWS_1252;
    while index < bytes.len() {
        match bytes[index] {
            b'{' => {
                if let Some(end) = skipped_destination_end(bytes, index) {
                    index = end;
                } else {
                    index += 1;
                }
            }
            b'}' => index += 1,
            b'\\' if index + 1 < bytes.len() => {
                index += 1;
                match bytes[index] {
                    b'\\' | b'{' | b'}' => {
                        output.push(bytes[index] as char);
                        index += 1;
                    }
                    b'\'' if index + 2 < bytes.len() => {
                        if let (Some(high), Some(low)) =
                            (hex(bytes[index + 1]), hex(bytes[index + 2]))
                        {
                            if skip_fallback_chars > 0 {
                                skip_fallback_chars -= 1;
                            } else {
                                let byte = (high << 4) | low;
                                let one_byte = [byte];
                                let (decoded, _, _) = codec.decode(&one_byte);
                                output.push_str(&decoded);
                            }
                            index += 3;
                        } else {
                            index += 1;
                        }
                    }
                    b'~' => {
                        output.push('\u{00a0}');
                        index += 1;
                    }
                    b'_' => {
                        output.push('\u{2011}');
                        index += 1;
                    }
                    b'-' => {
                        index += 1;
                    }
                    byte if byte.is_ascii_alphabetic() => {
                        let start = index;
                        while index < bytes.len() && bytes[index].is_ascii_alphabetic() {
                            index += 1;
                        }
                        let word = &input[start..index];
                        let number_start = index;
                        if index < bytes.len() && bytes[index] == b'-' {
                            index += 1;
                        }
                        while index < bytes.len() && bytes[index].is_ascii_digit() {
                            index += 1;
                        }
                        let number = std::str::from_utf8(&bytes[number_start..index])
                            .ok()
                            .and_then(|value| value.parse::<i32>().ok());
                        if index < bytes.len() && bytes[index] == b' ' {
                            index += 1;
                        }
                        match word {
                            "uc" => {
                                if let Some(number) =
                                    number.and_then(|value| u8::try_from(value).ok())
                                {
                                    fallback_count = number;
                                }
                            }
                            "ansicpg" => {
                                if let Some(number) = number {
                                    let label = format!("windows-{number}");
                                    if let Some(encoding) =
                                        encoding_rs::Encoding::for_label(label.as_bytes())
                                    {
                                        codec = encoding;
                                    }
                                }
                            }
                            "par" | "line" => output.push('\n'),
                            "tab" => output.push('\t'),
                            "u" => {
                                if let Some(value) = number {
                                    let code = if value < 0 {
                                        (value + 65_536) as u32
                                    } else {
                                        value as u32
                                    };
                                    if let Some(character) = char::from_u32(code) {
                                        output.push(character);
                                    }
                                    skip_fallback_chars = fallback_count;
                                }
                            }
                            "'" | "emdash" => output.push('—'),
                            "endash" => output.push('–'),
                            "bullet" => output.push('•'),
                            "lquote" => output.push('‘'),
                            "rquote" => output.push('’'),
                            "ldblquote" => output.push('“'),
                            "rdblquote" => output.push('”'),
                            "page" | "column" => output.push('\n'),
                            _ => {}
                        }
                    }
                    _ => index += 1,
                }
            }
            byte if skip_fallback_chars > 0 && byte.is_ascii() => {
                skip_fallback_chars -= 1;
                index += 1;
            }
            byte if byte.is_ascii() => {
                output.push(byte as char);
                index += 1;
            }
            _ => {
                let start = index;
                let width = utf8_width(bytes[index]);
                index = (index + width).min(bytes.len());
                output.push_str(std::str::from_utf8(&bytes[start..index]).unwrap_or("�"));
            }
        }
    }
    output
}

fn skipped_destination_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut cursor = start + 1;
    if cursor < bytes.len()
        && bytes[cursor] == b'\\'
        && cursor + 1 < bytes.len()
        && bytes[cursor + 1] == b'*'
    {
        cursor += 2;
    }
    if cursor < bytes.len() && bytes[cursor] == b'\\' {
        cursor += 1;
    }
    let word_start = cursor;
    while cursor < bytes.len() && bytes[cursor].is_ascii_alphabetic() {
        cursor += 1;
    }
    if word_start == cursor {
        return None;
    }
    let destination = std::str::from_utf8(&bytes[word_start..cursor])
        .ok()?
        .to_ascii_lowercase();
    const SKIP: &[&str] = &[
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "object",
        "header",
        "footer",
        "headerl",
        "headerr",
        "footerl",
        "footerr",
        "xmlopen",
        "xmlattrname",
        "xmlattrvalue",
        "listtable",
        "listoverridetable",
        "generator",
    ];
    if !SKIP.contains(&destination.as_str()) {
        return None;
    }
    let mut depth = 0_usize;
    let mut escaped = false;
    for (offset, byte) in bytes.iter().enumerate().skip(start) {
        if escaped {
            escaped = false;
            continue;
        }
        if *byte == b'\\' {
            escaped = true;
            continue;
        }
        if *byte == b'{' {
            depth += 1;
        }
        if *byte == b'}' {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(offset + 1);
            }
        }
    }
    Some(bytes.len())
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn utf8_width(byte: u8) -> usize {
    match byte {
        0x00..=0x7f => 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 1,
    }
}
