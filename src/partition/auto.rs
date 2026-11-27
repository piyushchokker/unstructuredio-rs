//! Unified entry point for the currently supported document formats.

use crate::chunking::{self, ChunkError, ChunkOptions};
use crate::documents::elements::{Element, assign_and_map_hash_ids, set_element_hierarchy};
use crate::partition::{
    audio, delimited, docx, email, epub, html, image, json, language, legacy_office, markdown, msg,
    ndjson, odt, org, pdf, pptx, rst, rtf, text, xlsx, xml,
};
use std::path::{Path, PathBuf};

/// A format supported by the unified partitioner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Text,
    Markdown,
    Json,
    Ndjson,
    Html,
    Csv,
    Tsv,
    Xml,
    Pdf,
    Email,
    Doc,
    Docx,
    Ppt,
    Pptx,
    Xlsx,
    Epub,
    Odt,
    Org,
    Rst,
    Rtf,
    Image,
    Audio,
    Msg,
}

impl Format {
    /// Resolve a known filename extension or short format name.
    pub fn from_extension(extension: &str) -> Option<Self> {
        match extension.to_ascii_lowercase().as_str() {
            "txt" | "text" => Some(Self::Text),
            "md" | "markdown" | "mdown" => Some(Self::Markdown),
            "json" => Some(Self::Json),
            "ndjson" | "jsonl" => Some(Self::Ndjson),
            "html" | "htm" => Some(Self::Html),
            "csv" => Some(Self::Csv),
            "tab" | "tsv" => Some(Self::Tsv),
            "xml" => Some(Self::Xml),
            "pdf" => Some(Self::Pdf),
            "eml" | "p7s" => Some(Self::Email),
            "doc" => Some(Self::Doc),
            "docx" => Some(Self::Docx),
            "ppt" => Some(Self::Ppt),
            "pptx" => Some(Self::Pptx),
            "xlsx" => Some(Self::Xlsx),
            "xls" => Some(Self::Xlsx),
            "epub" => Some(Self::Epub),
            "odt" => Some(Self::Odt),
            "org" => Some(Self::Org),
            "rst" | "rest" => Some(Self::Rst),
            "rtf" => Some(Self::Rtf),
            "image" | "png" | "jpg" | "jpeg" | "jpe" | "tif" | "tiff" | "bmp" | "gif" | "webp"
            | "pbm" | "pgm" | "ppm" | "pnm" => Some(Self::Image),
            "audio" | "wav" | "mp3" | "flac" | "ogg" | "opus" | "m4a" | "aac" | "webm" => {
                Some(Self::Audio)
            }
            "msg" | "outlook" => Some(Self::Msg),
            _ => None,
        }
    }

    /// Resolve a filename extension, including gzip-compressed CSV and TSV.
    pub fn from_path(path: impl AsRef<Path>) -> Option<Self> {
        let path = path.as_ref();
        let name = path.file_name()?.to_str()?.to_ascii_lowercase();
        for compression in ["gz", "bz2", "zip", "xz", "zst", "zstd"] {
            if name.ends_with(&format!(".csv.{compression}")) {
                return Some(Self::Csv);
            }
            if name.ends_with(&format!(".tsv.{compression}")) {
                return Some(Self::Tsv);
            }
        }
        path.extension()
            .and_then(|extension| extension.to_str())
            .and_then(Self::from_extension)
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Text => "txt",
            Self::Markdown => "md",
            Self::Json => "json",
            Self::Ndjson => "ndjson",
            Self::Html => "html",
            Self::Csv => "csv",
            Self::Tsv => "tsv",
            Self::Xml => "xml",
            Self::Pdf => "pdf",
            Self::Email => "eml",
            Self::Doc => "doc",
            Self::Docx => "docx",
            Self::Ppt => "ppt",
            Self::Pptx => "pptx",
            Self::Xlsx => "xlsx",
            Self::Epub => "epub",
            Self::Odt => "odt",
            Self::Org => "org",
            Self::Rst => "rst",
            Self::Rtf => "rtf",
            Self::Image => "png",
            Self::Audio => "wav",
            Self::Msg => "msg",
        }
    }
}

/// Input for the unified partitioner.
#[derive(Clone, Copy, Debug)]
pub enum PartitionInput<'a> {
    /// Decoded text with an explicit format.
    Text { content: &'a str, format: Format },
    /// A local file whose extension identifies its format.
    File(&'a Path),
    /// A local file decoded with an explicit character encoding.
    FileWithEncoding { path: &'a Path, encoding: &'a str },
    /// A local file with an explicit format and optional text encoding.
    FileWithFormat {
        path: &'a Path,
        format: Format,
        encoding: Option<&'a str>,
    },
    /// In-memory file bytes, with an explicit format and optional source filename.
    Bytes {
        data: &'a [u8],
        format: Format,
        filename: Option<&'a Path>,
        encoding: Option<&'a str>,
    },
}

/// Options applied after an input has been partitioned.
#[derive(Clone, Debug)]
pub struct PartitionOptions {
    /// Keep UUID element IDs instead of replacing them with deterministic hashes.
    /// This corresponds to Python's `unique_element_ids=true` option.
    pub unique_element_ids: bool,
    /// Declared document languages to attach to partitioned elements. `None`
    /// enables automatic language inference. When set, these values take
    /// precedence over the PDF- and image-specific language metadata options.
    pub document_languages: Option<Vec<String>>,
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
    /// PDF text/OCR preprocessing configuration used when the selected format is PDF.
    pub pdf: pdf::PdfOptions,
    /// OCR configuration used for standalone image inputs.
    pub image_ocr: image::ImageOptions,
    /// DOCX body picture extraction configuration.
    pub docx: docx::DocxOptions,
    /// XLSX worksheet extraction and page-number configuration.
    pub xlsx: xlsx::XlsxOptions,
    /// PPTX slide picture extraction configuration.
    pub pptx: pptx::PptxOptions,
    /// EPUB image-resource extraction and document metadata configuration.
    pub epub: epub::EpubOptions,
    /// Markdown parser and built-in extension configuration.
    pub markdown: markdown::MarkdownOptions,
    /// Header, HTML-structure, and cell-limit options for CSV/TSV inputs.
    pub delimited: delimited::TableOptions,
    /// Optional YOLOX layout analysis for standalone images (`layout-onnx` feature).
    /// Defaults from `UNSTRUCTURED_LAYOUT_MODEL` when that path is configured.
    #[cfg(feature = "layout-onnx")]
    pub image_layout: Option<super::layout::LayoutOptions>,
}

// The optional layout feature reads its environment-backed model path here;
// deriving `Default` would silently disable automatic layout configuration.
#[allow(clippy::derivable_impls)]
impl Default for PartitionOptions {
    fn default() -> Self {
        #[cfg(feature = "layout-onnx")]
        let image_layout = {
            let layout = super::layout::LayoutOptions::default();
            (!layout.model_path.as_os_str().is_empty()).then_some(layout)
        };

        Self {
            unique_element_ids: false,
            document_languages: None,
            metadata_last_modified: None,
            pdf: pdf::PdfOptions::default(),
            image_ocr: image::ImageOptions::default(),
            docx: docx::DocxOptions::default(),
            xlsx: xlsx::XlsxOptions::default(),
            pptx: pptx::PptxOptions::default(),
            epub: epub::EpubOptions::default(),
            markdown: markdown::MarkdownOptions::default(),
            delimited: delimited::TableOptions::default(),
            #[cfg(feature = "layout-onnx")]
            image_layout,
        }
    }
}

/// Chunking strategy used by [`partition_and_chunk`].
#[derive(Clone, Copy, Debug)]
pub enum ChunkStrategy {
    /// Pack consecutive elements within the configured size limits.
    Basic,
    /// Respect title and optional page boundaries.
    ByTitle {
        combine_text_under_n_chars: Option<usize>,
        multipage_sections: bool,
    },
}

/// Error from the combined partition-and-chunk pipeline.
#[derive(Debug)]
pub enum PartitionAndChunkError {
    Partition(PartitionError),
    Chunk(ChunkError),
}

impl std::fmt::Display for PartitionAndChunkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Partition(error) => error.fmt(f),
            Self::Chunk(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PartitionAndChunkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Partition(error) => Some(error),
            Self::Chunk(error) => Some(error),
        }
    }
}

/// Error returned by the unified partitioner.
#[derive(Debug)]
pub enum PartitionError {
    UnsupportedFormat(String),
    Io(std::io::Error),
    Text(text::TextPartitionError),
    Markdown(markdown::MarkdownPartitionError),
    Json(json::JsonPartitionError),
    Ndjson(ndjson::NdjsonPartitionError),
    Html(html::HtmlPartitionError),
    Delimited(delimited::DelimitedError),
    Xml(xml::XmlPartitionError),
    Pdf(pdf::PdfPartitionError),
    Email(email::EmailPartitionError),
    LegacyOffice(legacy_office::LegacyOfficeError),
    Docx(docx::DocxPartitionError),
    Pptx(pptx::PptxPartitionError),
    Xlsx(xlsx::XlsxPartitionError),
    Epub(epub::EpubPartitionError),
    Odt(odt::OdtPartitionError),
    Org(org::OrgError),
    Rst(rst::RstError),
    Rtf(rtf::RtfError),
    Image(image::ImagePartitionError),
    Audio(audio::AudioPartitionError),
    Msg(msg::MsgPartitionError),
}

impl std::fmt::Display for PartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedFormat(format) => write!(f, "unsupported document format: {format}"),
            Self::Io(error) => error.fmt(f),
            Self::Text(error) => error.fmt(f),
            Self::Markdown(error) => error.fmt(f),
            Self::Json(error) => error.fmt(f),
            Self::Ndjson(error) => error.fmt(f),
            Self::Html(error) => error.fmt(f),
            Self::Delimited(error) => error.fmt(f),
            Self::Xml(error) => error.fmt(f),
            Self::Pdf(error) => error.fmt(f),
            Self::Email(error) => error.fmt(f),
            Self::LegacyOffice(error) => error.fmt(f),
            Self::Docx(error) => error.fmt(f),
            Self::Pptx(error) => error.fmt(f),
            Self::Xlsx(error) => error.fmt(f),
            Self::Epub(error) => error.fmt(f),
            Self::Odt(error) => error.fmt(f),
            Self::Org(error) => error.fmt(f),
            Self::Rst(error) => error.fmt(f),
            Self::Rtf(error) => error.fmt(f),
            Self::Image(error) => error.fmt(f),
            Self::Audio(error) => error.fmt(f),
            Self::Msg(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PartitionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnsupportedFormat(_) => None,
            Self::Io(error) => Some(error),
            Self::Text(error) => Some(error),
            Self::Markdown(error) => Some(error),
            Self::Json(error) => Some(error),
            Self::Ndjson(error) => Some(error),
            Self::Html(error) => Some(error),
            Self::Delimited(error) => Some(error),
            Self::Xml(error) => Some(error),
            Self::Pdf(error) => Some(error),
            Self::Email(error) => Some(error),
            Self::LegacyOffice(error) => Some(error),
            Self::Docx(error) => Some(error),
            Self::Pptx(error) => Some(error),
            Self::Xlsx(error) => Some(error),
            Self::Epub(error) => Some(error),
            Self::Odt(error) => Some(error),
            Self::Org(error) => Some(error),
            Self::Rst(error) => Some(error),
            Self::Rtf(error) => Some(error),
            Self::Image(error) => Some(error),
            Self::Audio(error) => Some(error),
            Self::Msg(error) => Some(error),
        }
    }
}

/// Partition decoded text or a local file through one public entry point.
///
/// File support currently routes the formats listed by [`Format`]. The
/// `FileWithEncoding` variant supplies a strict explicit decoder label.
pub fn partition(input: PartitionInput<'_>) -> Result<Vec<Element>, PartitionError> {
    partition_with_options(input, &PartitionOptions::default())
}

/// Partition decoded text or a local file with explicit post-processing options.
pub fn partition_with_options(
    input: PartitionInput<'_>,
    options: &PartitionOptions,
) -> Result<Vec<Element>, PartitionError> {
    let input_format = partition_input_format(input);
    let mut configured_options = options.clone();
    if let Some(languages) = &options.document_languages {
        match input_format {
            Some(Format::Pdf) => {
                configured_options.pdf.document_languages = Some(languages.clone());
            }
            Some(Format::Image) => {
                configured_options.image_ocr.document_languages = Some(languages.clone());
            }
            _ => {}
        }
    }
    let options = &configured_options;
    let mut elements = (|| match input {
        PartitionInput::Text { content, format } => Ok(match format {
            Format::Text => text::partition_text(content),
            Format::Markdown => markdown::partition_md_with_options(content, &options.markdown),
            Format::Json => json::partition_json(content).map_err(PartitionError::Json)?,
            Format::Ndjson => ndjson::partition_ndjson(content).map_err(PartitionError::Ndjson)?,
            Format::Html => html::partition_html(content),
            Format::Csv => delimited::partition_csv(content, &options.delimited)
                .map_err(PartitionError::Delimited)?,
            Format::Tsv => delimited::partition_tsv(content, &options.delimited)
                .map_err(PartitionError::Delimited)?,
            Format::Xml => xml::partition_xml(content, &xml::XmlOptions::default())
                .map_err(PartitionError::Xml)?,
            Format::Pdf => {
                return Err(PartitionError::UnsupportedFormat(
                    "PDF requires binary input".to_owned(),
                ));
            }
            Format::Email => {
                return Err(PartitionError::UnsupportedFormat(
                    "email requires binary input".to_owned(),
                ));
            }
            Format::Doc => {
                return Err(PartitionError::UnsupportedFormat(
                    "DOC requires binary input".to_owned(),
                ));
            }
            Format::Docx => {
                return Err(PartitionError::UnsupportedFormat(
                    "DOCX requires binary input".to_owned(),
                ));
            }
            Format::Pptx => {
                return Err(PartitionError::UnsupportedFormat(
                    "PPTX requires binary input".to_owned(),
                ));
            }
            Format::Ppt => {
                return Err(PartitionError::UnsupportedFormat(
                    "PPT requires binary input".to_owned(),
                ));
            }
            Format::Xlsx => {
                return Err(PartitionError::UnsupportedFormat(
                    "XLSX requires binary input".to_owned(),
                ));
            }
            Format::Epub => {
                return Err(PartitionError::UnsupportedFormat(
                    "EPUB requires binary input".to_owned(),
                ));
            }
            Format::Odt => {
                return Err(PartitionError::UnsupportedFormat(
                    "ODT requires binary input".to_owned(),
                ));
            }
            Format::Org => org::partition_org(content),
            Format::Rst => rst::partition_rst(content),
            Format::Rtf => rtf::partition_rtf(content),
            Format::Image => {
                return Err(PartitionError::UnsupportedFormat(
                    "image OCR requires binary input".to_owned(),
                ));
            }
            Format::Audio => {
                return Err(PartitionError::UnsupportedFormat(
                    "audio transcription requires binary input".to_owned(),
                ));
            }
            Format::Msg => {
                return Err(PartitionError::UnsupportedFormat(
                    "Outlook MSG requires binary input".to_owned(),
                ));
            }
        }),
        PartitionInput::File(path) => partition_file_with_options(path, None, None, options),
        PartitionInput::FileWithEncoding { path, encoding } => {
            partition_file_with_options(path, None, Some(encoding), options)
        }
        PartitionInput::FileWithFormat {
            path,
            format,
            encoding,
        } => partition_file_with_options(path, Some(format), encoding, options),
        PartitionInput::Bytes {
            data,
            format,
            filename,
            encoding,
        } => partition_bytes_with_options(data, format, filename, encoding, options),
    })()?;
    if !matches!(input_format, Some(Format::Pdf | Format::Image)) {
        language::apply_document_language_metadata(
            &mut elements,
            options.document_languages.as_deref(),
        );
    }
    crate::partition::file_metadata::apply_last_modified_override(
        &mut elements,
        options.metadata_last_modified.as_deref(),
    );
    if !options.unique_element_ids {
        assign_and_map_hash_ids(&mut elements);
    }
    set_element_hierarchy(&mut elements);
    Ok(elements)
}

fn partition_input_format(input: PartitionInput<'_>) -> Option<Format> {
    match input {
        PartitionInput::Text { format, .. }
        | PartitionInput::Bytes { format, .. }
        | PartitionInput::FileWithFormat { format, .. } => Some(format),
        PartitionInput::File(path) | PartitionInput::FileWithEncoding { path, .. } => {
            Format::from_path(path)
        }
    }
}

fn partition_bytes_with_options(
    data: &[u8],
    format: Format,
    filename: Option<&Path>,
    encoding: Option<&str>,
    options: &PartitionOptions,
) -> Result<Vec<Element>, PartitionError> {
    if format == Format::Image {
        #[cfg(feature = "layout-onnx")]
        if let Some(layout) = &options.image_layout {
            return image::partition_image_with_layout(data, filename, &options.image_ocr, layout)
                .map_err(PartitionError::Image);
        }
    }
    partition_bytes_with_pdf_options(data, format, filename, encoding, options)
}

struct TemporaryInput(PathBuf);
impl Drop for TemporaryInput {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(crate) fn partition_bytes(
    data: &[u8],
    format: Format,
    filename: Option<&Path>,
    encoding: Option<&str>,
) -> Result<Vec<Element>, PartitionError> {
    partition_bytes_with_pdf_options(
        data,
        format,
        filename,
        encoding,
        &PartitionOptions::default(),
    )
}

fn partition_bytes_with_pdf_options(
    data: &[u8],
    format: Format,
    filename: Option<&Path>,
    encoding: Option<&str>,
    options: &PartitionOptions,
) -> Result<Vec<Element>, PartitionError> {
    if format == Format::Msg {
        return msg::partition_msg(data, filename, &msg::MsgOptions::default())
            .map_err(PartitionError::Msg);
    }
    if format == Format::Image {
        return image::partition_image(data, filename, &options.image_ocr)
            .map_err(PartitionError::Image);
    }
    let extension = if matches!(format, Format::Csv | Format::Tsv) {
        compressed_delimited_temp_extension(format, filename)
            .unwrap_or_else(|| format.extension().to_owned())
    } else if matches!(format, Format::Image | Format::Audio) {
        filename
            .and_then(Path::extension)
            .and_then(|value| value.to_str())
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                (format == Format::Audio)
                    .then(|| detect_audio_extension(data))
                    .flatten()
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| format.extension().to_owned())
    } else {
        format.extension().to_owned()
    };
    let temporary_path = std::env::temp_dir().join(format!(
        "unstructured-rs-{}.{}",
        uuid::Uuid::new_v4(),
        extension,
    ));
    std::fs::write(&temporary_path, data).map_err(PartitionError::Io)?;
    let _cleanup = TemporaryInput(temporary_path.clone());
    let mut elements = partition_file_format(&temporary_path, format, encoding, options)?;
    for element in &mut elements {
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filename", "null");
        let _ = metadata.set_json("file_directory", "null");
        if !matches!(format, Format::Email | Format::Msg) {
            // The temporary staging file's modification time is not source metadata.
            let _ = metadata.set_json("last_modified", "null");
        }
        if let Some(filename) = filename {
            metadata.set_filename(Some(filename));
        }
    }
    if format == Format::Pdf
        && let Some(value) = options
            .pdf
            .metadata_last_modified
            .as_deref()
            .filter(|value| !value.is_empty())
        && let Ok(value) = serde_json::to_string(value)
    {
        for element in &mut elements {
            let _ = element.metadata_mut().set_json("last_modified", &value);
        }
    }
    Ok(elements)
}

fn compressed_delimited_temp_extension(format: Format, filename: Option<&Path>) -> Option<String> {
    let file_name = filename?.file_name()?.to_str()?.to_ascii_lowercase();
    let extension = format.extension();
    ["gz", "bz2", "zip", "xz", "zst", "zstd"]
        .iter()
        .find(|compression| file_name.ends_with(&format!(".{extension}.{compression}")))
        .map(|compression| format!("{extension}.{compression}"))
}

fn detect_audio_extension(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WAVE") {
        Some("wav")
    } else if data.starts_with(b"fLaC") {
        Some("flac")
    } else if data.starts_with(b"OggS") {
        if data.windows(4).any(|window| window == b"Opus") {
            Some("opus")
        } else {
            Some("ogg")
        }
    } else if data.starts_with(b"ID3")
        || data
            .get(..2)
            .is_some_and(|header| header[0] == 0xff && header[1] & 0xe0 == 0xe0)
    {
        Some("mp3")
    } else if data.get(4..8) == Some(b"ftyp") {
        Some("m4a")
    } else if data.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        Some("webm")
    } else {
        None
    }
}

/// Partition an input and immediately apply one of the native Rust chunking strategies.
pub fn partition_and_chunk(
    input: PartitionInput<'_>,
    strategy: ChunkStrategy,
    options: ChunkOptions,
) -> Result<Vec<Element>, PartitionAndChunkError> {
    partition_and_chunk_with_options(input, strategy, options, &PartitionOptions::default())
}

/// Partition and chunk with explicit partitioning and chunking options.
pub fn partition_and_chunk_with_options(
    input: PartitionInput<'_>,
    strategy: ChunkStrategy,
    options: ChunkOptions,
    partition_options: &PartitionOptions,
) -> Result<Vec<Element>, PartitionAndChunkError> {
    let elements = partition_with_options(input, partition_options)
        .map_err(PartitionAndChunkError::Partition)?;
    match strategy {
        ChunkStrategy::Basic => chunking::chunk_elements(&elements, options),
        ChunkStrategy::ByTitle {
            combine_text_under_n_chars,
            multipage_sections,
        } => chunking::chunk_by_title(
            &elements,
            options,
            combine_text_under_n_chars,
            multipage_sections,
        ),
    }
    .map_err(PartitionAndChunkError::Chunk)
}

fn partition_file_with_options(
    path: &Path,
    format: Option<Format>,
    encoding: Option<&str>,
    options: &PartitionOptions,
) -> Result<Vec<Element>, PartitionError> {
    let format = format.or_else(|| Format::from_path(path));
    if format == Some(Format::Image) {
        #[cfg(feature = "layout-onnx")]
        if let Some(layout) = &options.image_layout {
            return image::partition_image_file_with_layout(path, &options.image_ocr, layout)
                .map_err(PartitionError::Image);
        }
    }
    match format {
        Some(Format::Image) => {
            image::partition_image_file(path, &options.image_ocr).map_err(PartitionError::Image)
        }
        Some(format) => partition_file_format(path, format, encoding, options),
        None => Err(PartitionError::UnsupportedFormat(
            path.extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or("")
                .to_owned(),
        )),
    }
}

fn partition_file_format(
    path: &Path,
    format: Format,
    encoding: Option<&str>,
    options: &PartitionOptions,
) -> Result<Vec<Element>, PartitionError> {
    match format {
        Format::Text => {
            text::partition_text_file_with_encoding(path, encoding).map_err(PartitionError::Text)
        }
        Format::Markdown => {
            markdown::partition_md_file_with_options(path, encoding, &options.markdown)
                .map_err(PartitionError::Markdown)
        }
        Format::Json => {
            json::partition_json_file_with_encoding(path, encoding).map_err(PartitionError::Json)
        }
        Format::Ndjson => {
            ndjson::partition_ndjson_file(path, encoding).map_err(PartitionError::Ndjson)
        }
        Format::Html => html::partition_html_file(path, encoding).map_err(PartitionError::Html),
        Format::Csv => {
            delimited::partition_delimited_file(path, encoding, options.delimited.clone())
                .map_err(PartitionError::Delimited)
        }
        Format::Tsv => {
            let mut table_options = options.delimited.clone();
            table_options.delimiter = Some(b'\t');
            table_options.detection_origin = Some("tsv");
            delimited::partition_delimited_file(path, encoding, table_options)
                .map_err(PartitionError::Delimited)
        }
        Format::Xml => xml::partition_xml_file(path, encoding, &xml::XmlOptions::default())
            .map_err(PartitionError::Xml),
        Format::Pdf => pdf::partition_pdf_file(path, &options.pdf).map_err(PartitionError::Pdf),
        Format::Email => email::partition_email_file(path, &email::EmailOptions::default())
            .map_err(PartitionError::Email),
        Format::Doc => {
            legacy_office::partition_doc_file(path).map_err(PartitionError::LegacyOffice)
        }
        Format::Docx => {
            docx::partition_docx_file(path, &options.docx).map_err(PartitionError::Docx)
        }
        Format::Ppt => {
            legacy_office::partition_ppt_file(path).map_err(PartitionError::LegacyOffice)
        }
        Format::Pptx => {
            pptx::partition_pptx_file(path, &options.pptx).map_err(PartitionError::Pptx)
        }
        Format::Xlsx => {
            xlsx::partition_xlsx_file(path, &options.xlsx).map_err(PartitionError::Xlsx)
        }
        Format::Epub => epub::partition_epub_file_with_options(path, &options.epub)
            .map_err(PartitionError::Epub),
        Format::Odt => odt::partition_odt_file(
            path,
            &odt::OdtOptions {
                infer_table_structure: true,
                ..odt::OdtOptions::default()
            },
        )
        .map_err(PartitionError::Odt),
        Format::Org => org::partition_org_file(path, encoding).map_err(PartitionError::Org),
        Format::Rst => rst::partition_rst_file(path, encoding).map_err(PartitionError::Rst),
        Format::Rtf => rtf::partition_rtf_file(path, encoding).map_err(PartitionError::Rtf),
        Format::Image => {
            image::partition_image_file(path, &options.image_ocr).map_err(PartitionError::Image)
        }
        Format::Audio => audio::partition_audio_file(path, &audio::AudioOptions::default())
            .map_err(PartitionError::Audio),
        Format::Msg => {
            msg::partition_msg_file(path, &msg::MsgOptions::default()).map_err(PartitionError::Msg)
        }
    }
}
