//! Shared text predicates used to classify extracted document text.

use regex::Regex;
use std::sync::OnceLock;

/// Check whether text can plausibly be a narrative paragraph.
pub fn is_possible_narrative_text(
    text: &str,
    cap_threshold: f64,
    non_alpha_threshold: f64,
) -> bool {
    is_possible_narrative_text_for_languages(text, cap_threshold, non_alpha_threshold, &["eng"])
}

/// Check narrative text using the supplied ISO 639-3 document languages.
pub fn is_possible_narrative_text_for_languages(
    text: &str,
    cap_threshold: f64,
    non_alpha_threshold: f64,
    languages: &[&str],
) -> bool {
    let cap_threshold = std::env::var("UNSTRUCTURED_NARRATIVE_TEXT_CAP_THRESHOLD")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(cap_threshold);
    let non_alpha_threshold = std::env::var("UNSTRUCTURED_NARRATIVE_TEXT_NON_ALPHA_THRESHOLD")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(non_alpha_threshold);
    let check_english = language_checks_enabled() && languages.contains(&"eng");
    if text.is_empty()
        || text.chars().all(char::is_numeric)
        || (check_english && !contains_english_word(text))
        || exceeds_cap_ratio(text, cap_threshold)
        || under_non_alpha_ratio(text, non_alpha_threshold)
    {
        return false;
    }
    !languages.contains(&"eng") || sentence_count(text, 3) >= 2 || contains_verb(text)
}

/// Check whether text can plausibly be a short heading.
pub fn is_possible_title(text: &str, max_words: usize, non_alpha_threshold: f64) -> bool {
    is_possible_title_for_languages(text, max_words, non_alpha_threshold, &["eng"])
}

/// Check a possible title using the supplied ISO 639-3 document languages.
pub fn is_possible_title_for_languages(
    text: &str,
    max_words: usize,
    non_alpha_threshold: f64,
    languages: &[&str],
) -> bool {
    let max_words = std::env::var("UNSTRUCTURED_TITLE_MAX_WORD_LENGTH")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(max_words);
    let non_alpha_threshold = std::env::var("UNSTRUCTURED_TITLE_NON_ALPHA_THRESHOLD")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(non_alpha_threshold);
    !(text.is_empty()
        || (is_unicode_uppercase(text) && text.chars().last().is_some_and(is_terminal_punctuation))
        || text.split(' ').count() > max_words
        || under_non_alpha_ratio(text, non_alpha_threshold)
        || text.ends_with(',')
        || (language_checks_enabled()
            && languages.contains(&"eng")
            && !contains_english_word(text))
        || text.chars().all(char::is_numeric)
        || sentence_count(text, 5) > 1)
}

fn language_checks_enabled() -> bool {
    std::env::var("UNSTRUCTURED_LANGUAGE_CHECKS").is_ok_and(|value| value.to_lowercase() == "true")
}

fn is_unicode_uppercase(text: &str) -> bool {
    let mut cased_characters = text
        .chars()
        .filter(|character| character.is_lowercase() || character.is_uppercase())
        .peekable();
    cased_characters.peek().is_some() && cased_characters.all(char::is_uppercase)
}

/// Determine whether a section begins with a recognized bullet marker.
pub fn is_bulleted_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    let Some(marker) = trimmed.chars().next() else {
        return false;
    };
    let remainder = &trimmed[marker.len_utf8()..];
    let next = remainder.chars().next();
    crate::cleaners::core::is_bullet_glyph(marker)
        && (!matches!(marker, '-' | '\u{2013}') || next.is_none_or(char::is_whitespace))
        && !next.is_some_and(crate::cleaners::core::is_bullet_glyph)
}

/// Search for a US-style telephone number.
pub fn contains_us_phone_number(text: &str) -> bool {
    phone_regex().is_match(text.trim())
}

/// Approximate the upstream POS-tag check using a compact common-verb lexicon.
pub fn contains_verb(text: &str) -> bool {
    if is_unicode_uppercase(text) {
        return true;
    }
    const VERBS: &[&str] = &[
        "am",
        "are",
        "be",
        "been",
        "being",
        "can",
        "could",
        "did",
        "do",
        "does",
        "done",
        "get",
        "gets",
        "got",
        "have",
        "has",
        "had",
        "is",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "was",
        "were",
        "will",
        "would",
        "work",
        "works",
        "worked",
        "use",
        "uses",
        "used",
        "make",
        "makes",
        "made",
        "go",
        "goes",
        "went",
        "come",
        "comes",
        "came",
        "say",
        "says",
        "said",
        "see",
        "sees",
        "saw",
        "know",
        "knows",
        "knew",
        "think",
        "thinks",
        "thought",
        "take",
        "takes",
        "took",
        "give",
        "gives",
        "gave",
        "find",
        "finds",
        "found",
        "show",
        "shows",
        "shown",
        "provide",
        "provides",
        "provided",
        "include",
        "includes",
        "included",
        "contain",
        "contains",
        "contained",
        "create",
        "creates",
        "created",
        "allow",
        "allows",
        "allowed",
        "require",
        "requires",
        "required",
        "appear",
        "appears",
        "appeared",
        "occur",
        "occurs",
        "occurred",
        "increase",
        "increases",
        "increased",
        "decrease",
        "decreases",
        "decreased",
        "remain",
        "remains",
        "remained",
        "result",
        "results",
        "resulted",
        "become",
        "becomes",
        "became",
        "indicate",
        "indicates",
        "indicated",
        "report",
        "reports",
        "reported",
    ];
    text.split(|c: char| !c.is_alphabetic())
        .map(str::to_lowercase)
        .any(|word| {
            VERBS.contains(&word.as_str())
                || (word.len() > 4 && ["ing", "ed"].iter().any(|suffix| word.ends_with(suffix)))
        })
}

/// Check whether a string contains at least one common English word.
pub fn contains_english_word(text: &str) -> bool {
    text.split(|character: char| {
        character.is_whitespace() || matches!(character, '-' | ',' | '.' | '!' | '?' | '_' | '/')
    })
    .any(|word| {
        let normalized = word
            .to_lowercase()
            .chars()
            .filter(|character| character.is_ascii_lowercase())
            .collect::<String>();
        normalized.len() > 1 && english_words().binary_search(&normalized.as_str()).is_ok()
    })
}

fn english_words() -> &'static [&'static str] {
    static WORDS: OnceLock<Vec<&str>> = OnceLock::new();
    WORDS.get_or_init(|| {
        // Keep the upstream package's sorted English lexicon bundled with the crate.
        include_str!("../../resources/english-words.txt")
            .lines()
            .collect()
    })
}

/// Count sentence-like spans, optionally ignoring spans shorter than `min_words`.
pub fn sentence_count(text: &str, min_words: usize) -> usize {
    text.split(['.', '?', '!'])
        .map(str::trim)
        .filter(|sentence| !sentence.is_empty())
        .filter(|sentence| min_words == 0 || sentence.split_whitespace().count() >= min_words)
        .count()
}

/// Check whether fewer than `threshold` of non-whitespace characters are letters.
pub fn under_non_alpha_ratio(text: &str, threshold: f64) -> bool {
    let characters = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<Vec<_>>();
    !characters.is_empty()
        && (characters.iter().filter(|c| c.is_alphabetic()).count() as f64
            / characters.len() as f64)
            < threshold
}

/// Check whether a high proportion of words are capitalized.
pub fn exceeds_cap_ratio(text: &str, threshold: f64) -> bool {
    if sentence_count(text, 3) > 1 {
        return false;
    }
    let words = text
        .split_whitespace()
        .filter(|word| word.chars().any(char::is_alphabetic))
        .collect::<Vec<_>>();
    if words.is_empty() {
        return true;
    }
    let capitalized = words
        .iter()
        .filter(|word| {
            let letters = word
                .chars()
                .filter(|c| c.is_alphabetic())
                .collect::<Vec<_>>();
            !letters.is_empty()
                && (letters.iter().all(|character| character.is_uppercase())
                    || letters.first().is_some_and(|c| c.is_uppercase())
                        && letters
                            .iter()
                            .skip(1)
                            .all(|character| character.is_lowercase()))
        })
        .count();
    capitalized as f64 / words.len() as f64 > threshold
}

/// Match a US city, state, and ZIP string.
pub fn is_us_city_state_zip(text: &str) -> bool {
    crate::partition::text::is_us_city_state_zip(text)
}

/// Match a complete email address.
pub fn is_email_address(text: &str) -> bool {
    email_regex().is_match(text.trim())
}

/// Match a numbered-list prefix such as `3. item` or `4) item`.
pub fn is_possible_numbered_list(text: &str) -> bool {
    numbered_list_regex().is_match(text.trim())
}

fn is_terminal_punctuation(character: char) -> bool {
    !character.is_alphanumeric() && !character.is_whitespace() && character != '_'
}

fn email_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"^[a-z0-9.\-+_]+@[a-z0-9.\-+_]+\.[a-z]+$").expect("static email regex")
    })
}
fn numbered_list_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"^\d+(?:\.|\))\s.+").expect("static numbered list regex"))
}
fn phone_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| {
        Regex::new(r"^(?:\+?(\d{1,3}))?[-. (]*(\d{3})?[-. )]*(\d{3})[-. ]*(\d{4})(?: *x(\d+))?\s*$")
            .expect("static phone regex")
    })
}
