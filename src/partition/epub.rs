//! Native EPUB spine extraction through the HTML partitioner.

use crate::documents::elements::Element;
use base64::Engine;
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};

/// Errors encountered while opening an EPUB package.
#[derive(Debug)]
pub enum EpubPartitionError {
    Io(std::io::Error),
    Zip(zip::result::ZipError),
    Xml(String),
    MissingRootfile,
    MissingPackage,
}
impl std::fmt::Display for EpubPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read EPUB document: {error}"),
            Self::Zip(error) => write!(f, "invalid EPUB package: {error}"),
            Self::Xml(error) => write!(f, "invalid EPUB XML: {error}"),
            Self::MissingRootfile => f.write_str("EPUB container has no rootfile"),
            Self::MissingPackage => f.write_str("EPUB package document is missing"),
        }
    }
}
impl std::error::Error for EpubPartitionError {}

/// Options for EPUB partitioning.
#[derive(Clone, Debug, Default)]
pub struct EpubOptions {
    /// Explicit document languages to write to each text element's metadata.
    /// When absent or empty, language metadata is inferred from the content.
    pub document_languages: Option<Vec<String>>,
    /// Embed local image resources referenced by spine documents as Base64
    /// `image_base64`/`image_mime_type` metadata on their Image elements.
    pub extract_image_payloads: bool,
}

/// Extract XHTML/HTML documents in EPUB spine order.
pub fn partition_epub(bytes: &[u8]) -> Result<Vec<Element>, EpubPartitionError> {
    partition_epub_with_options(bytes, &EpubOptions::default())
}

/// Extract XHTML/HTML documents in spine order with explicit metadata options.
pub fn partition_epub_with_options(
    bytes: &[u8],
    options: &EpubOptions,
) -> Result<Vec<Element>, EpubPartitionError> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(EpubPartitionError::Zip)?;
    let container = read_part(&mut archive, "META-INF/container.xml")?
        .ok_or(EpubPartitionError::MissingRootfile)?;
    let opf_path = parse_rootfile(&container)?.ok_or(EpubPartitionError::MissingRootfile)?;
    let opf = read_part(&mut archive, &opf_path)?.ok_or(EpubPartitionError::MissingPackage)?;
    let (manifest, spine) = parse_package(&opf)?;
    let base = Path::new(&opf_path)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let mut output = Vec::new();
    for id in spine {
        let Some(item) = manifest.get(&id) else {
            continue;
        };
        let Some(media_type) = item.media_type.as_deref() else {
            continue;
        };
        if !matches!(media_type, "application/xhtml+xml" | "text/html") {
            continue;
        }
        let Some(path) = normalize_archive_path(&base.join(&item.href)) else {
            continue;
        };
        let Some(source) = read_part(&mut archive, &path)? else {
            continue;
        };
        let mut html_options = crate::partition::html::HtmlOptions {
            detection_origin: Some("epub".to_owned()),
            ..crate::partition::html::HtmlOptions::default()
        };
        if options.extract_image_payloads {
            html_options.image_payloads =
                image_payloads_for_chapter(&source, &path, base, &manifest, &mut archive)?;
        }
        output.extend(crate::partition::html::partition_html_with_options(
            &source,
            &html_options,
        ));
    }
    for element in &mut output {
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filetype", "\"application/epub+zip\"");
        let _ = metadata.set_json("detection_origin", "\"epub\"");
    }
    crate::partition::language::apply_document_language_metadata(
        &mut output,
        options.document_languages.as_deref(),
    );
    Ok(output)
}

/// Read and partition an `.epub` file while preserving its filename metadata.
pub fn partition_epub_file(path: impl AsRef<Path>) -> Result<Vec<Element>, EpubPartitionError> {
    partition_epub_file_with_options(path, &EpubOptions::default())
}

/// Read and partition an `.epub` file with explicit metadata options.
pub fn partition_epub_file_with_options(
    path: impl AsRef<Path>,
    options: &EpubOptions,
) -> Result<Vec<Element>, EpubPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(EpubPartitionError::Io)?;
    let mut elements = partition_epub_with_options(&bytes, options)?;
    for element in &mut elements {
        element.metadata_mut().set_filename(Some(path));
    }
    crate::partition::file_metadata::apply_last_modified(&mut elements, path);
    Ok(elements)
}

fn read_part<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    path: &str,
) -> Result<Option<String>, EpubPartitionError> {
    match archive.by_name(path) {
        Ok(mut file) => {
            let mut source = String::new();
            file.read_to_string(&mut source)
                .map_err(EpubPartitionError::Io)?;
            Ok(Some(source))
        }
        Err(zip::result::ZipError::FileNotFound) => Ok(None),
        Err(error) => Err(EpubPartitionError::Zip(error)),
    }
}

fn read_binary_part<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    path: &str,
) -> Result<Option<Vec<u8>>, EpubPartitionError> {
    match archive.by_name(path) {
        Ok(mut file) => {
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)
                .map_err(EpubPartitionError::Io)?;
            Ok(Some(bytes))
        }
        Err(zip::result::ZipError::FileNotFound) => Ok(None),
        Err(error) => Err(EpubPartitionError::Zip(error)),
    }
}

fn image_payloads_for_chapter<R: Read + std::io::Seek>(
    source: &str,
    chapter_path: &str,
    package_base: &Path,
    manifest: &std::collections::HashMap<String, ManifestItem>,
    archive: &mut zip::ZipArchive<R>,
) -> Result<BTreeMap<String, crate::partition::html::HtmlImagePayload>, EpubPartitionError> {
    let mut payloads = BTreeMap::new();
    let document = scraper::Html::parse_document(source);
    let Ok(selector) = scraper::Selector::parse("img[src], img[data-src]") else {
        return Ok(payloads);
    };
    let chapter_dir = Path::new(chapter_path)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    for image in document.select(&selector) {
        let Some(reference) = image
            .attr("data-src")
            .or_else(|| image.attr("src"))
            .map(str::trim)
            .filter(|reference| !reference.is_empty())
        else {
            continue;
        };
        if reference.starts_with("data:")
            || reference.starts_with("//")
            || reference.contains("://")
            || payloads.contains_key(reference)
        {
            continue;
        }
        let encoded_path = reference
            .split(['?', '#'])
            .next()
            .unwrap_or(reference)
            .replace('\\', "/");
        let Some(path_component) = percent_decode_path(&encoded_path) else {
            continue;
        };
        if path_component.is_empty() {
            continue;
        }
        let requested_path = if let Some(root_relative) = path_component.strip_prefix('/') {
            PathBuf::from(root_relative)
        } else {
            chapter_dir.join(path_component)
        };
        let Some(requested_path) = normalize_archive_path(&requested_path) else {
            continue;
        };
        let declared_media_type = manifest.values().find_map(|item| {
            let item_path = normalize_archive_path(&package_base.join(&item.href))?;
            (item_path == requested_path)
                .then_some(item.media_type.as_deref())
                .flatten()
        });
        let mime_type = declared_media_type
            .filter(|mime_type| mime_type.starts_with("image/"))
            .or_else(|| mime_type_from_path(&requested_path));
        let Some(mime_type) = mime_type else {
            continue;
        };
        let Some(bytes) = read_binary_part(archive, &requested_path)? else {
            continue;
        };
        let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
        payloads.insert(
            reference.to_owned(),
            crate::partition::html::HtmlImagePayload {
                mime_type: mime_type.to_owned(),
                base64: encoded,
            },
        );
    }
    Ok(payloads)
}

fn percent_decode_path(path: &str) -> Option<String> {
    let bytes = path.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = *bytes.get(index + 1)?;
            let low = *bytes.get(index + 2)?;
            decoded.push((hex_value(high)? << 4) | hex_value(low)?);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).ok()
}

fn hex_value(value: u8) -> Option<u8> {
    match value {
        b'0'..=b'9' => Some(value - b'0'),
        b'a'..=b'f' => Some(value - b'a' + 10),
        b'A'..=b'F' => Some(value - b'A' + 10),
        _ => None,
    }
}

fn mime_type_from_path(path: &str) -> Option<&'static str> {
    match Path::new(path)
        .extension()?
        .to_str()?
        .to_ascii_lowercase()
        .as_str()
    {
        "avif" => Some("image/avif"),
        "bmp" => Some("image/bmp"),
        "gif" => Some("image/gif"),
        "jpeg" | "jpg" => Some("image/jpeg"),
        "png" => Some("image/png"),
        "svg" => Some("image/svg+xml"),
        "tif" | "tiff" => Some("image/tiff"),
        "webp" => Some("image/webp"),
        _ => None,
    }
}

fn parse_rootfile(source: &str) -> Result<Option<String>, EpubPartitionError> {
    let mut reader = Reader::from_str(source);
    loop {
        match reader
            .read_event()
            .map_err(|error| EpubPartitionError::Xml(error.to_string()))?
        {
            Event::Start(start) | Event::Empty(start)
                if start.name().as_ref().ends_with("rootfile") =>
            {
                return Ok(attr_value(&start, "full-path"));
            }
            Event::Eof => return Ok(None),
            _ => (),
        }
    }
}

#[derive(Default)]
struct ManifestItem {
    href: String,
    media_type: Option<String>,
}

fn parse_package(
    source: &str,
) -> Result<(std::collections::HashMap<String, ManifestItem>, Vec<String>), EpubPartitionError> {
    let mut reader = Reader::from_str(source);
    let mut manifest = std::collections::HashMap::new();
    let mut spine = Vec::new();
    let mut in_spine = false;
    loop {
        match reader
            .read_event()
            .map_err(|error| EpubPartitionError::Xml(error.to_string()))?
        {
            Event::Start(start) if start.name().as_ref().ends_with("spine") => in_spine = true,
            Event::End(end) if end.name().as_ref().ends_with("spine") => in_spine = false,
            Event::Empty(start) | Event::Start(start)
                if start.name().as_ref().ends_with("item") =>
            {
                if let (Some(id), Some(href)) =
                    (attr_value(&start, "id"), attr_value(&start, "href"))
                {
                    manifest.insert(
                        id,
                        ManifestItem {
                            href,
                            media_type: attr_value(&start, "media-type"),
                        },
                    );
                }
            }
            Event::Empty(start) if in_spine && start.name().as_ref().ends_with("itemref") => {
                if let Some(id) = attr_value(&start, "idref") {
                    spine.push(id);
                }
            }
            Event::Eof => return Ok((manifest, spine)),
            _ => (),
        }
    }
}

fn attr_value(start: &quick_xml::events::BytesStart<'_>, name: &str) -> Option<String> {
    start
        .attributes()
        .with_checks(false)
        .filter_map(Result::ok)
        .find(|attribute| attribute.key.as_ref().rsplit(':').next() == Some(name))
        .map(|attribute| attribute.value.as_ref().to_owned())
}

fn normalize_archive_path(path: &Path) -> Option<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => parts.push(part.to_string_lossy().into_owned()),
            Component::CurDir => (),
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(
        PathBuf::from_iter(parts)
            .to_string_lossy()
            .replace('\\', "/"),
    )
}
