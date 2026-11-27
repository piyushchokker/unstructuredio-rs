//! Text cleaners used by document partitioners.

use encoding_rs::{EncoderResult, Encoding};
use regex::{Regex, RegexBuilder};
use std::sync::OnceLock;

/// Remove every non-ASCII character.
pub fn clean_non_ascii_chars(text: &str) -> String {
    text.chars().filter(char::is_ascii).collect()
}

/// Remove a recognized leading bullet marker and trim surrounding whitespace.
pub fn clean_bullets(text: &str) -> String {
    let trimmed = text.trim_start();
    let first = trimmed.chars().next();
    let Some(marker) = first else {
        return text.to_owned();
    };
    let remainder = &trimmed[marker.len_utf8()..];
    let next = remainder.chars().next();
    let ambiguous = matches!(marker, '-' | '–');
    let recognized = is_bullet_glyph(marker)
        && (!ambiguous || next.is_none_or(char::is_whitespace))
        && !next.is_some_and(is_bullet_glyph);
    if recognized {
        remainder.trim().to_owned()
    } else {
        text.to_owned()
    }
}

pub(crate) fn is_bullet_glyph(marker: char) -> bool {
    matches!(
        marker,
        '\u{0095}'
            | '\u{2022}'
            | '\u{2023}'
            | '\u{2043}'
            | '\u{3164}'
            | '\u{204c}'
            | '\u{204d}'
            | '\u{2219}'
            | '\u{25cb}'
            | '\u{25cf}'
            | '\u{25d8}'
            | '\u{25e6}'
            | '\u{2619}'
            | '\u{2765}'
            | '\u{2767}'
            | '\u{29be}'
            | '\u{29bf}'
            | '\u{002d}'
            | '\u{2013}'
            | '\u{00b7}'
            | '*'
    )
}

/// Replace common Unicode ligatures with their letter sequences.
pub fn clean_ligatures(text: &str) -> String {
    [
        ("æ", "ae"),
        ("Æ", "AE"),
        ("ﬀ", "ff"),
        ("ﬁ", "fi"),
        ("ﬂ", "fl"),
        ("ﬃ", "ffi"),
        ("ﬄ", "ffl"),
        ("ﬅ", "ft"),
        ("œ", "oe"),
        ("Œ", "OE"),
        ("ﬆ", "st"),
    ]
    .into_iter()
    .fold(text.to_owned(), |value, (from, to)| value.replace(from, to))
    .replace("\u{ca}\u{aa}", "ls")
    .replace("\u{c8}\u{b9}", "qp")
    .replace("\u{ca}\u{a6}", "ts")
}

/// Replace common Windows-1252 and UTF-8 mojibake quote sequences.
pub fn replace_unicode_quotes(text: &str) -> String {
    [
        ("\u{91}", "‘"),
        ("\u{92}", "’"),
        ("\u{93}", "“"),
        ("\u{94}", "”"),
        ("&apos;", "'"),
        ("\u{e2}\u{80}\u{99}", "'"),
        ("\u{e2}\u{80}\u{201c}", "–"),
        ("\u{e2}\u{80}\u{201d}", "—"),
        ("\u{e2}\u{80}\u{2dc}", "‘"),
        ("\u{e2}\u{80}\u{a6}", "…"),
        ("\u{e2}\u{80}\u{2122}", "’"),
        ("\u{e2}\u{80}\u{153}", "“"),
        ("\u{e2}\u{80}?", "”"),
        ("\u{e2}\u{80}\u{165}", "”"),
        ("\u{e2}\u{80}\u{15b}", "“"),
        ("\u{e2}\u{80}\u{a8}", "—"),
        ("\u{e2}\u{80}\u{142}", "″"),
        ("\u{e2}\u{80}\u{17d}", ""),
        ("\u{e2}\u{80}\u{201a}", ""),
        ("\u{e2}\u{80}\u{2030}", ""),
        ("\u{e2}\u{80}\u{2039}", ""),
        ("\u{e2}\u{80}", ""),
        ("\u{e2}\u{80}s'", ""),
    ]
    .into_iter()
    .fold(text.to_owned(), |value, (from, to)| value.replace(from, to))
}

/// Remove an initial dotted numeric or alphanumeric list marker.
pub fn clean_ordered_bullets(text: &str) -> String {
    let mut words = text.split_whitespace();
    let Some(marker) = words.next() else {
        return text.to_owned();
    };
    if !marker.contains('.') || marker.contains("..") {
        return text.to_owned();
    }
    if marker.split('.').next().unwrap_or_default().chars().count() > 2 {
        return text.to_owned();
    }
    words.collect::<Vec<_>>().join(" ")
}

/// Remove every Unicode punctuation character.
pub fn remove_punctuation(text: &str) -> String {
    punctuation_regex().map_or_else(
        |_| text.to_owned(),
        |regex| regex.replace_all(text, "").into_owned(),
    )
}

/// Remove Unicode punctuation except for explicitly retained characters.
pub fn remove_sentence_punctuation(text: &str, excluded: &[char]) -> String {
    text.chars()
        .filter(|character| !is_punctuation(*character) || excluded.contains(character))
        .collect()
}

/// Remove a regex-matched prefix. `pattern` is interpreted as a regular expression.
pub fn clean_prefix(
    text: &str,
    pattern: &str,
    ignore_case: bool,
    strip: bool,
) -> Result<String, regex::Error> {
    let regex = RegexBuilder::new(&format!("^(?:{pattern})"))
        .case_insensitive(ignore_case)
        .build()?;
    let cleaned = regex.replace(text, "").into_owned();
    Ok(if strip {
        cleaned.trim_start().to_owned()
    } else {
        cleaned
    })
}

/// Remove a regex-matched suffix. `pattern` is interpreted as a regular expression.
pub fn clean_postfix(
    text: &str,
    pattern: &str,
    ignore_case: bool,
    strip: bool,
) -> Result<String, regex::Error> {
    let regex = RegexBuilder::new(&format!("(?:{pattern})$"))
        .case_insensitive(ignore_case)
        .build()?;
    let cleaned = regex.replace(text, "").into_owned();
    Ok(if strip {
        cleaned.trim_end().to_owned()
    } else {
        cleaned
    })
}

fn punctuation_regex() -> Result<&'static Regex, regex::Error> {
    static REGEX: OnceLock<Result<Regex, regex::Error>> = OnceLock::new();
    REGEX
        .get_or_init(|| Regex::new(r"\p{P}"))
        .as_ref()
        .map_err(Clone::clone)
}

fn is_punctuation(character: char) -> bool {
    punctuation_regex().is_ok_and(|regex| regex.is_match(character.encode_utf8(&mut [0; 4])))
}

/// Failure while converting text between a byte-oriented encoding and UTF-8.
#[derive(Debug)]
pub enum CleanerEncodingError {
    UnknownEncoding(String),
    UnmappableCharacter(char),
    InvalidByteSequence(String),
    InvalidByteCharacter(char),
    QuotedPrintable(quoted_printable::QuotedPrintableError),
}

impl std::fmt::Display for CleanerEncodingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownEncoding(label) => write!(f, "unknown text encoding: {label}"),
            Self::UnmappableCharacter(character) => write!(
                f,
                "character {character:?} cannot be represented in the selected encoding"
            ),
            Self::InvalidByteSequence(label) => {
                write!(f, "input contains invalid {label} byte sequences")
            }
            Self::InvalidByteCharacter(character) => {
                write!(f, "character {character:?} is outside the byte range")
            }
            Self::QuotedPrintable(error) => write!(f, "invalid quoted-printable text: {error}"),
        }
    }
}
impl std::error::Error for CleanerEncodingError {}

/// Decode quoted-printable MIME text using the specified character encoding.
pub fn replace_mime_encodings(text: &str) -> Result<String, CleanerEncodingError> {
    replace_mime_encodings_with_encoding(text, "utf-8")
}

/// Decode quoted-printable MIME text using a named character encoding.
pub fn replace_mime_encodings_with_encoding(
    text: &str,
    encoding: &str,
) -> Result<String, CleanerEncodingError> {
    let codec = encoding_for_label(encoding)?;
    let encoded = encode_strict(text, codec)?;
    let decoded = quoted_printable::decode(&encoded, quoted_printable::ParseMode::Robust)
        .map_err(CleanerEncodingError::QuotedPrintable)?;
    decode_strict(&decoded, codec)
}

/// Decode a string whose Unicode scalar values represent individual byte values.
pub fn bytes_string_to_string(text: &str) -> Result<String, CleanerEncodingError> {
    bytes_string_to_string_with_encoding(text, "utf-8")
}

/// Decode a byte-string representation with a named character encoding.
pub fn bytes_string_to_string_with_encoding(
    text: &str,
    encoding: &str,
) -> Result<String, CleanerEncodingError> {
    let bytes = text
        .chars()
        .map(|character| {
            u8::try_from(u32::from(character))
                .map_err(|_| CleanerEncodingError::InvalidByteCharacter(character))
        })
        .collect::<Result<Vec<_>, _>>()?;
    decode_strict(&bytes, encoding_for_label(encoding)?)
}

fn encoding_for_label(label: &str) -> Result<&'static Encoding, CleanerEncodingError> {
    let normalized = label.trim().to_ascii_lowercase().replace('_', "-");
    let normalized = match normalized.as_str() {
        "iso-8859-6-i" | "iso-8859-6-e" => "iso-8859-6",
        "iso-8859-8-i" | "iso-8859-8-e" => "iso-8859-8",
        _ => normalized.as_str(),
    };
    Encoding::for_label(normalized.as_bytes())
        .ok_or_else(|| CleanerEncodingError::UnknownEncoding(normalized.to_owned()))
}

fn encode_strict(text: &str, codec: &'static Encoding) -> Result<Vec<u8>, CleanerEncodingError> {
    let mut encoder = codec.new_encoder();
    let mut output = Vec::with_capacity(
        encoder
            .max_buffer_length_from_utf8_without_replacement(text.len())
            .unwrap_or(text.len().saturating_mul(4)),
    );
    let (result, _) = encoder.encode_from_utf8_to_vec_without_replacement(text, &mut output, true);
    match result {
        EncoderResult::InputEmpty => Ok(output),
        EncoderResult::Unmappable(character) => {
            Err(CleanerEncodingError::UnmappableCharacter(character))
        }
        EncoderResult::OutputFull => Err(CleanerEncodingError::InvalidByteSequence(
            codec.name().to_owned(),
        )),
    }
}

fn decode_strict(bytes: &[u8], codec: &'static Encoding) -> Result<String, CleanerEncodingError> {
    let (text, had_errors) = codec.decode_without_bom_handling(bytes);
    if had_errors {
        return Err(CleanerEncodingError::InvalidByteSequence(
            codec.name().to_owned(),
        ));
    }
    Ok(text.into_owned())
}

/// Clean whitespace while recording the original-to-cleaned offset at every index.
///
/// Both the output text and offset vector use Unicode scalar-value indices, as
/// Python strings do. Indices after the cleaned text repeat the final offset.
pub fn clean_extra_whitespace_with_index_run(text: &str) -> (String, Vec<f64>) {
    let original: Vec<char> = text.chars().collect();
    let mut collapsed: Vec<(char, usize)> = Vec::with_capacity(original.len());
    let mut previous_ascii_space = false;
    for (index, character) in original.iter().copied().enumerate() {
        let character = if matches!(character, '\u{00a0}' | '\n') {
            ' '
        } else {
            character
        };
        if character == ' ' {
            if !previous_ascii_space {
                collapsed.push((character, index));
            }
            previous_ascii_space = true;
        } else {
            collapsed.push((character, index));
            previous_ascii_space = false;
        }
    }
    let start = collapsed
        .iter()
        .position(|(character, _)| !character.is_whitespace())
        .unwrap_or(collapsed.len());
    let end = collapsed
        .iter()
        .rposition(|(character, _)| !character.is_whitespace())
        .map_or(start, |index| index + 1);
    let retained = &collapsed[start..end];
    let cleaned: String = retained.iter().map(|(character, _)| character).collect();
    let mut offsets = vec![0.0; original.len()];
    let mut final_offset = 0.0;
    for (cleaned_index, (_, original_index)) in retained.iter().enumerate() {
        final_offset = original_index.saturating_sub(cleaned_index) as f64;
        offsets[cleaned_index] = final_offset;
    }
    offsets[retained.len()..].fill(final_offset);
    (cleaned, offsets)
}

/// Map an index in the original string to the cleaned-string index.
pub fn index_adjustment_after_clean_extra_whitespace(
    index: usize,
    moved_indices: &[f64],
) -> Option<isize> {
    let movement = *moved_indices.get(index)?;
    isize::try_from(index)
        .ok()
        .map(|index| index - movement as isize)
}

/// Replace non-breaking spaces and line breaks with spaces, collapse repeated
/// ASCII spaces, and trim the result.
pub fn clean_extra_whitespace(text: &str) -> String {
    let mapped: String = text
        .chars()
        .map(|c| {
            if matches!(c, '\u{00a0}' | '\n') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let mut result = String::with_capacity(mapped.len());
    let mut previous_space = false;
    for c in mapped.chars() {
        if c == ' ' {
            if !previous_space {
                result.push(c);
            }
            previous_space = true;
        } else {
            result.push(c);
            previous_space = false;
        }
    }
    result.trim().to_owned()
}

/// Join visually wrapped lines while preserving blank-line paragraph breaks.
pub fn new_line_grouper(text: &str) -> String {
    text.split_inclusive('\n')
        .filter(|paragraph| !paragraph.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Group wrapped paragraphs separated by blank lines.
pub fn blank_line_grouper(text: &str) -> String {
    group_broken_paragraphs(text)
}

/// Group line-wrapped paragraphs, keeping short standalone lines separate.
pub fn group_broken_paragraphs(text: &str) -> String {
    let line_split = Regex::new(r"\s*\n\s*").expect("static regex");
    let paragraph_split = Regex::new(r"(?:\s*\n\s*){2}").expect("static regex");
    group_paragraphs(text, &line_split, &paragraph_split, true)
}

/// Group paragraphs using caller-supplied line and paragraph separators.
pub fn group_broken_paragraphs_with_patterns(
    text: &str,
    line_split: &Regex,
    paragraph_split: &Regex,
) -> String {
    group_paragraphs(text, line_split, paragraph_split, false)
}

fn group_paragraphs(
    text: &str,
    line_split: &Regex,
    paragraph_split: &Regex,
    split_lead_in_lists: bool,
) -> String {
    let mut cleaned = Vec::new();
    for paragraph in paragraph_split
        .split(text)
        .filter(|part| !part.trim().is_empty())
    {
        let parts = if split_lead_in_lists {
            split_off_bullet_lists(paragraph)
        } else {
            vec![paragraph.to_owned()]
        };
        for paragraph in parts {
            let first = paragraph.trim_start().chars().next();
            if first.is_some_and(is_bullet_glyph) || paragraph.trim_start().starts_with("e ") {
                cleaned.extend(group_bullet_paragraph(&paragraph));
                continue;
            }
            let lines = line_split.split(&paragraph).collect::<Vec<_>>();
            if lines.iter().all(|line| line.trim().split(' ').count() < 5) {
                cleaned.extend(
                    lines
                        .into_iter()
                        .filter(|line| !line.trim().is_empty())
                        .map(str::to_owned),
                );
            } else {
                cleaned.push(line_split.replace_all(&paragraph, " ").trim().to_owned());
            }
        }
    }
    cleaned.join("\n\n")
}

fn split_off_bullet_lists(paragraph: &str) -> Vec<String> {
    let trimmed = paragraph.trim();
    if trimmed.starts_with(['•', '●', '○'])
        || trimmed
            .lines()
            .any(|line| line.trim_start().starts_with("e "))
    {
        return vec![paragraph.to_owned()];
    }
    let lines = paragraph.lines().collect::<Vec<_>>();
    let starts_item = |line: &str| line.trim().starts_with(['•', '●', '○']);
    let has_inline_marker = |line: &str| {
        let body = if starts_item(line) {
            &line.trim()[1..]
        } else {
            line
        };
        body.chars()
            .any(|c| matches!(c, '•' | '‣' | '⁃' | '◦' | '∙' | '▪' | '▫' | '·' | '*'))
    };
    if lines.iter().any(|line| has_inline_marker(line)) {
        return vec![paragraph.to_owned()];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_list = false;
    for (index, line) in lines.iter().enumerate() {
        let line_text = line.trim();
        if starts_item(line) {
            if !(in_list || index > 0 && lines[index - 1].trim().ends_with(':')) {
                return vec![paragraph.to_owned()];
            }
            if !in_list {
                parts.push(lines[start..index].join("\n"));
                start = index;
                in_list = true;
            }
        } else if in_list && !line_text.is_empty() {
            if !(line_text.ends_with(':')
                && lines.get(index + 1).is_some_and(|next| starts_item(next)))
            {
                return vec![paragraph.to_owned()];
            }
            parts.push(lines[start..index].join("\n"));
            start = index;
            in_list = false;
        }
    }
    parts.push(lines[start..].join("\n"));
    parts
}

/// Group wrapped lines inside bullet items while retaining their markers.
pub fn group_bullet_paragraph(paragraph: &str) -> Vec<String> {
    let mut items: Vec<String> = Vec::new();
    for line in paragraph.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let line = line
            .strip_prefix("e ")
            .map_or_else(|| line.to_owned(), |rest| format!("\u{00b7} {rest}"));
        let marker = line.chars().next();
        let starts_bullet = marker.is_some_and(is_bullet_glyph);
        if starts_bullet || items.is_empty() {
            items.push(line);
        } else if let Some(item) = items.last_mut() {
            item.push(' ');
            item.push_str(&line);
        }
    }
    items
}

/// Choose newline or blank-line grouping based on the proportion of empty lines.
pub fn auto_paragraph_grouper(text: &str) -> String {
    auto_paragraph_grouper_with_options(text, 2000, 0.1)
}

/// Choose paragraph grouping with a configurable sample size and empty-line threshold.
pub fn auto_paragraph_grouper_with_options(
    text: &str,
    max_line_count: usize,
    threshold: f64,
) -> String {
    // Python's line-break regex split retains a trailing empty item for a final
    // newline, which participates in the sampled empty-line ratio.
    let lines = text.split('\n').collect::<Vec<_>>();
    let sample = &lines[..lines.len().min(max_line_count)];
    let empty_count = sample.iter().filter(|line| line.trim().is_empty()).count();
    let ratio = if sample.is_empty() {
        0.0
    } else {
        empty_count as f64 / sample.len() as f64
    };
    if ratio < threshold {
        new_line_grouper(text)
    } else {
        blank_line_grouper(text)
    }
}

/// Replace hyphen-minus and en dash characters with spaces, then trim.
pub fn clean_dashes(text: &str) -> String {
    text.replace(['-', '–'], " ").trim().to_owned()
}

/// Remove trailing periods, commas, colons, and semicolons after trimming.
pub fn clean_trailing_punctuation(text: &str) -> String {
    text.trim()
        .trim_end_matches(['.', ',', ':', ';'])
        .to_owned()
}

/// Options for [`clean`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CleanOptions {
    pub extra_whitespace: bool,
    pub dashes: bool,
    pub bullets: bool,
    pub trailing_punctuation: bool,
    pub lowercase: bool,
}

/// Apply the selected cleaners in the same order as Python's `clean` helper.
pub fn clean(text: &str, options: CleanOptions) -> String {
    let mut value = if options.lowercase {
        text.to_lowercase()
    } else {
        text.to_owned()
    };
    if options.trailing_punctuation {
        value = clean_trailing_punctuation(&value);
    }
    if options.dashes {
        value = clean_dashes(&value);
    }
    if options.extra_whitespace {
        value = clean_extra_whitespace(&value);
    }
    if options.bullets {
        value = clean_bullets(&value);
    }
    value.trim().to_owned()
}
