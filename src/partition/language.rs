//! Shared language metadata inference compatible with the Python package defaults.

use crate::documents::elements::{Element, ElementType};
use langdetect::{DetectorFactory, Seed};
use std::sync::OnceLock;

static DETECTOR: OnceLock<DetectorFactory> = OnceLock::new();

/// Apply explicit language metadata or infer it from the document's text.
pub(crate) fn apply_document_language_metadata(
    elements: &mut [Element],
    declared_languages: Option<&[String]>,
) {
    let explicit = declared_languages.map(normalize_declared_languages);
    let explicit = explicit.filter(|languages| !languages.is_empty());
    if let Some(languages) = &explicit {
        let has_text = elements
            .iter()
            .any(|element| !element.text().trim().is_empty());
        if !has_text {
            return;
        }
        if languages.len() == 1 {
            set_languages(elements, languages);
        } else {
            for element in elements {
                if !element.text().trim().is_empty() {
                    set_languages(std::slice::from_mut(element), languages);
                }
            }
        }
        return;
    }

    let document_text = elements
        .iter()
        .map(Element::text)
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let detected = detect_languages(&document_text);
    if detected
        .as_ref()
        .is_some_and(|languages| languages.len() == 1)
    {
        set_languages(elements, detected.as_deref().unwrap_or_default());
        return;
    }

    for element in elements {
        if let Some(languages) = detect_languages(element.text()) {
            set_languages(std::slice::from_mut(element), &languages);
        }
    }
}

fn set_languages(elements: &mut [Element], languages: &[String]) {
    let Ok(value) = serde_json::to_string(languages) else {
        return;
    };
    for element in elements {
        if element.kind() != ElementType::PageBreak {
            let _ = element.metadata_mut().set_json("languages", &value);
        }
    }
}

fn detect_languages(text: &str) -> Option<Vec<String>> {
    if text.trim().is_empty() {
        return None;
    }
    if text.is_ascii() && text.split_whitespace().count() < 5 {
        return Some(vec!["eng".to_owned()]);
    }
    let detector = DETECTOR.get_or_init(|| {
        let mut factory = DetectorFactory::builtin().clone();
        factory.seed = Seed::Int(0);
        factory
    });
    let languages = detector
        .detect_langs(text)
        .ok()?
        .into_iter()
        .filter_map(|language| iso639_code_to_3(&language.lang).map(str::to_owned))
        .fold(Vec::new(), |mut languages, language| {
            if !languages.contains(&language) {
                languages.push(language);
            }
            languages
        });
    (!languages.is_empty()).then_some(languages)
}

pub(crate) fn normalize_declared_languages(languages: &[String]) -> Vec<String> {
    if languages
        .iter()
        .any(|language| language.trim().eq_ignore_ascii_case("auto"))
    {
        return Vec::new();
    }
    languages
        .iter()
        .filter_map(|language| normalize_language_code(language))
        .fold(Vec::new(), |mut normalized, language| {
            if !normalized.contains(&language) {
                normalized.push(language);
            }
            normalized
        })
}

fn normalize_language_code(language: &str) -> Option<String> {
    let language = language.trim().to_ascii_lowercase();
    let language = match language.as_str() {
        "auto" => return None,
        "chinese"
        | "chinese - simplified"
        | "chinese - traditional"
        | "chi_sim"
        | "chi_tra"
        | "chi"
        | "zh"
        | "zh-cn"
        | "zh-tw" => "zho",
        "azerbaijani - cyrilic" => "aze",
        "catalan; valencian" => "cat",
        "danish - fraktur" => "dan",
        "english, middle" => "enm",
        "flemish" => "nld",
        "filipino (old - tagalog)" | "filipino" => "fil",
        "german - fraktur (contrib)" => "deu",
        "german - fraktur" => "frk",
        "greek, ancient" => "grc",
        "greek, modern" => "ell",
        "french, middle" => "frm",
        "italian - old" => "ita",
        "korean (vertical)" => "kor",
        "kurmanji (kurdish - latin script)" => "kmr",
        "kurdish (arabic script)" => "kur",
        "math / equation detection module" | "orientation and script detection module" => {
            return None;
        }
        "moldavian" | "moldovan" => "ron",
        "pashto" | "pushto" => "pus",
        "panjabi" | "punjabi" => "pan",
        "sinhalese" => "sin",
        "spanish - old" | "castilian" | "castilian - old" => "spa",
        "serbian - latin" => "srp",
        "uzbek - cyrilic" => "uzb",
        "uighur" | "uyghur" => "uig",
        other => other,
    };

    if let Some(code) = iso639_code_to_3(language) {
        return Some(code.to_owned());
    }
    if let Some(language) = isolang::Language::from_name_lowercase(language) {
        return Some(language.to_639_3().to_owned());
    }
    let base_code = language.split('_').next().unwrap_or(language);
    iso639_code_to_3(base_code).map(str::to_owned)
}

const TESSERACT_LANGUAGE_ALIASES: &[(&str, &str)] = &[
    ("afrikaans", "afr"),
    ("amharic", "amh"),
    ("arabic", "ara"),
    ("assamese", "asm"),
    ("azerbaijani", "aze"),
    ("azerbaijani - cyrilic", "aze_cyrl"),
    ("belarusian", "bel"),
    ("bengali", "ben"),
    ("tibetan", "bod"),
    ("bosnian", "bos"),
    ("breton", "bre"),
    ("bulgarian", "bul"),
    ("catalan; valencian", "cat"),
    ("cebuano", "ceb"),
    ("czech", "ces"),
    ("chinese - simplified", "chi_sim"),
    ("chinese", "chi_sim"),
    ("chinese - traditional", "chi_tra"),
    ("cherokee", "chr"),
    ("corsican", "cos"),
    ("welsh", "cym"),
    ("danish", "dan"),
    ("danish - fraktur", "dan_frak"),
    ("german", "deu"),
    ("german - fraktur (contrib)", "deu_frak"),
    ("dzongkha", "dzo"),
    ("greek, modern", "ell"),
    ("greek", "ell"),
    ("english", "eng"),
    ("english, middle", "enm"),
    ("esperanto", "epo"),
    ("math / equation detection module", "equ"),
    ("estonian", "est"),
    ("basque", "eus"),
    ("faroese", "fao"),
    ("persian", "fas"),
    ("filipino (old - tagalog)", "fil"),
    ("filipino", "fil"),
    ("finnish", "fin"),
    ("french", "fra"),
    ("german - fraktur", "frk"),
    ("french, middle", "frm"),
    ("western frisian", "fry"),
    ("scottish gaelic", "gla"),
    ("irish", "gle"),
    ("galician", "glg"),
    ("greek, ancient", "grc"),
    ("gujarati", "guj"),
    ("haitian", "hat"),
    ("haitian creole", "hat"),
    ("hebrew", "heb"),
    ("hindi", "hin"),
    ("croatian", "hrv"),
    ("hungarian", "hun"),
    ("armenian", "hye"),
    ("inuktitut", "iku"),
    ("indonesian", "ind"),
    ("icelandic", "isl"),
    ("italian", "ita"),
    ("italian - old", "ita_old"),
    ("javanese", "jav"),
    ("japanese", "jpn"),
    ("kannada", "kan"),
    ("georgian", "kat"),
    ("georgian - old", "kat_old"),
    ("kazakh", "kaz"),
    ("central khmer", "khm"),
    ("kirghiz", "kir"),
    ("kyrgyz", "kir"),
    ("kurmanji (kurdish - latin script)", "kmr"),
    ("korean", "kor"),
    ("korean (vertical)", "kor_vert"),
    ("kurdish (arabic script)", "kur"),
    ("lao", "lao"),
    ("latin", "lat"),
    ("latvian", "lav"),
    ("lithuanian", "lit"),
    ("luxembourgish", "ltz"),
    ("malayalam", "mal"),
    ("marathi", "mar"),
    ("macedonian", "mkd"),
    ("maltese", "mlt"),
    ("mongolian", "mon"),
    ("maori", "mri"),
    ("malay", "msa"),
    ("burmese", "mya"),
    ("nepali", "nep"),
    ("dutch", "nld"),
    ("flemish", "nld"),
    ("norwegian", "nor"),
    ("occitan", "oci"),
    ("oriya", "ori"),
    ("orientation and script detection module", "osd"),
    ("panjabi", "pan"),
    ("punjabi", "pan"),
    ("polish", "pol"),
    ("portuguese", "por"),
    ("pushto", "pus"),
    ("pashto", "pus"),
    ("quechua", "que"),
    ("romanian", "ron"),
    ("moldavian", "ron"),
    ("moldovan", "ron"),
    ("russian", "rus"),
    ("sanskrit", "san"),
    ("sinhala", "sin"),
    ("sinhalese", "sin"),
    ("slovak", "slk"),
    ("slovak - fraktur", "slk_frak"),
    ("slovenian", "slv"),
    ("sindhi", "snd"),
    ("spanish", "spa"),
    ("castilian", "spa"),
    ("spanish - old", "spa_old"),
    ("castilian - old", "spa_old"),
    ("albanian", "sqi"),
    ("serbian", "srp"),
    ("serbian - latin", "srp_latn"),
    ("sundanese", "sun"),
    ("swahili", "swa"),
    ("swedish", "swe"),
    ("syriac", "syr"),
    ("tamil", "tam"),
    ("tatar", "tat"),
    ("telugu", "tel"),
    ("tajik", "tgk"),
    ("tagalog", "tgl"),
    ("thai", "tha"),
    ("tigrinya", "tir"),
    ("tonga", "ton"),
    ("turkish", "tur"),
    ("uighur", "uig"),
    ("uyghur", "uig"),
    ("ukrainian", "ukr"),
    ("urdu", "urd"),
    ("uzbek", "uzb"),
    ("uzbek - cyrilic", "uzb_cyrl"),
    ("vietnamese", "vie"),
    ("yiddish", "yid"),
    ("yoruba", "yor"),
];

const TESSERACT_LANGUAGE_CODES: &[&str] = &[
    "afr",
    "amh",
    "ara",
    "asm",
    "aze",
    "aze_cyrl",
    "bel",
    "ben",
    "bod",
    "bos",
    "bre",
    "bul",
    "cat",
    "ceb",
    "ces",
    "chi_sim",
    "chi_sim_vert",
    "chi_tra",
    "chi_tra_vert",
    "chr",
    "cos",
    "cym",
    "dan",
    "deu",
    "div",
    "dzo",
    "ell",
    "eng",
    "enm",
    "epo",
    "equ",
    "est",
    "eus",
    "fao",
    "fas",
    "fil",
    "fin",
    "fra",
    "frk",
    "frm",
    "fry",
    "gla",
    "gle",
    "glg",
    "grc",
    "guj",
    "hat",
    "heb",
    "hin",
    "hrv",
    "hun",
    "hye",
    "iku",
    "ind",
    "isl",
    "ita",
    "ita_old",
    "jav",
    "jpn",
    "jpn_vert",
    "kan",
    "kat",
    "kat_old",
    "kaz",
    "khm",
    "kir",
    "kmr",
    "kor",
    "kor_vert",
    "lao",
    "lat",
    "lav",
    "lit",
    "ltz",
    "mal",
    "mar",
    "mkd",
    "mlt",
    "mon",
    "mri",
    "msa",
    "mya",
    "nep",
    "nld",
    "nor",
    "oci",
    "ori",
    "osd",
    "pan",
    "pol",
    "por",
    "pus",
    "que",
    "ron",
    "rus",
    "san",
    "sin",
    "slk",
    "slv",
    "snd",
    "snum",
    "spa",
    "spa_old",
    "sqi",
    "srp",
    "srp_latn",
    "sun",
    "swa",
    "swe",
    "syr",
    "tam",
    "tat",
    "tel",
    "tgk",
    "tha",
    "tir",
    "ton",
    "tur",
    "uig",
    "ukr",
    "urd",
    "uzb",
    "uzb_cyrl",
    "vie",
    "yid",
    "yor",
];

/// Normalize language names and ISO codes to Tesseract's installed-data naming scheme.
pub(crate) fn normalize_tesseract_languages(languages: &str) -> String {
    let mut normalized = Vec::new();
    for raw_language in languages.split('+') {
        let language = raw_language
            .trim()
            .trim_matches(['\"', '\'', '[', ']'])
            .to_ascii_lowercase();
        if language.is_empty() || language == "auto" {
            continue;
        }
        if matches!(language.as_str(), "chi" | "zh") {
            for code in TESSERACT_LANGUAGE_CODES
                .iter()
                .filter(|code| code.starts_with("chi"))
            {
                let code = (*code).to_owned();
                if !normalized.contains(&code) {
                    normalized.push(code);
                }
            }
            continue;
        }
        if let Some((_, code)) = TESSERACT_LANGUAGE_ALIASES
            .iter()
            .find(|(alias, _)| *alias == language)
        {
            let code = (*code).to_owned();
            if TESSERACT_LANGUAGE_CODES.contains(&code.as_str()) && !normalized.contains(&code) {
                normalized.push(code);
            }
            continue;
        }
        if TESSERACT_LANGUAGE_CODES.contains(&language.as_str()) {
            if !normalized.contains(&language) {
                normalized.push(language);
            }
            continue;
        }
        let Some(code) = normalize_language_code(&language) else {
            continue;
        };
        for tesseract_code in TESSERACT_LANGUAGE_CODES
            .iter()
            .filter(|code_variant| code_variant.starts_with(&code))
        {
            let tesseract_code = (*tesseract_code).to_owned();
            if !normalized.contains(&tesseract_code) {
                normalized.push(tesseract_code);
            }
        }
    }
    if normalized.is_empty() {
        "eng".to_owned()
    } else {
        normalized.join("+")
    }
}

fn iso639_code_to_3(language: &str) -> Option<&'static str> {
    match language {
        "zh-cn" | "zh-tw" | "chi" => Some("zho"),
        "alb" => Some("sqi"),
        "arm" => Some("hye"),
        "baq" => Some("eus"),
        "bur" => Some("mya"),
        "cze" => Some("ces"),
        "dut" => Some("nld"),
        "fre" => Some("fra"),
        "geo" => Some("kat"),
        "ger" => Some("deu"),
        "gre" => Some("ell"),
        "ice" => Some("isl"),
        "mac" => Some("mkd"),
        "mao" => Some("mri"),
        "may" => Some("msa"),
        "per" => Some("fas"),
        "rum" => Some("ron"),
        "slo" => Some("slk"),
        "tib" => Some("bod"),
        "wel" => Some("cym"),
        code => {
            let language = isolang::Language::from_639_1(code)
                .or_else(|| isolang::Language::from_639_3(code))?;
            Some(language.to_639_3())
        }
    }
}
