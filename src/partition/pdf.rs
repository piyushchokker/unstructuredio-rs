//! PDF preprocessing with native text extraction and raster OCR fallback.

use crate::documents::coordinates::Dimension;
use crate::documents::coordinates::{CoordinateSystem, Orientation};
use crate::documents::elements::{
    CoordinatesMetadata, Element, ElementType, FormKeyOrValue, FormKeyValuePair,
};
use crate::partition::image::{
    ImageOptions, OcrEngine as ImageOcrEngine, OcrsSession, partition_image_file_with_session,
};
use crate::partition::text::{TextOptions, partition_text_with_options};
use base64::Engine;
use quick_xml::{Reader, events::Event};
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(feature = "layout-onnx")]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "layout-onnx")]
use std::sync::mpsc;
#[cfg(feature = "layout-onnx")]
use std::time::Instant;

/// PDF processing path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PdfStrategy {
    /// Use native PDF text when present and OCR only pages without extractable text.
    #[default]
    Auto,
    /// Extract only selectable PDF text.
    Fast,
    /// Render and OCR every page.
    OcrOnly,
    /// Detect page layout with the optional YOLOX ONNX feature, then OCR each region.
    HiRes,
}

/// PDF page rasterizer used by the HiRes strategy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PdfRenderer {
    /// Use Poppler's `pdftoppm` executable.
    #[default]
    Poppler,
    /// Use the optional in-process RasterRocket renderer.
    RasterRocket,
}

/// Options controlling PDF preprocessing.
#[derive(Clone, Debug)]
pub struct PdfOptions {
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
    /// Append a `PageBreak` element after each page, including the last.
    pub include_page_breaks: bool,
    /// Number assigned to the first page.
    pub starting_page_number: u32,
    /// Select native text extraction, per-page OCR fallback, or OCR-only.
    pub strategy: PdfStrategy,
    /// Raster resolution for OCR, in dots per inch.
    pub render_dpi: u16,
    /// Maximum rendered pixel count for any single page. Values less than or
    /// equal to zero disable the limit; defaults from
    /// `PDF_RENDER_MAX_PIXELS_PER_PAGE` or to one billion pixels.
    pub max_render_pixels_per_page: i64,
    /// Optional page-count limit for layout analysis; `None` or zero disables it.
    pub hi_res_max_pages: Option<usize>,
    /// Tesseract languages, such as `eng` or `eng+deu`; supported names and
    /// ISO codes are normalized before invoking Tesseract.
    pub ocr_languages: String,
    /// Explicitly declared document languages to serialize in element metadata.
    /// OCR engine configuration alone does not imply declared language metadata.
    pub document_languages: Option<Vec<String>>,
    /// OCR implementation for rendered pages and layout regions.
    pub ocr_engine: ImageOcrEngine,
    /// Ocrs ONNX text-detection model when `ocr_engine` is `Ocrs`.
    pub ocrs_detection_model: Option<PathBuf>,
    /// Ocrs ONNX text-recognition model when `ocr_engine` is `Ocrs`.
    pub ocrs_recognition_model: Option<PathBuf>,
    /// Path or executable name for Poppler's `pdftoppm` renderer.
    pub renderer_executable: std::ffi::OsString,
    /// Rasterizer to use for HiRes PDF pages. RasterRocket requires the
    /// `pdf-rasterrocket` Cargo feature; Poppler remains the default.
    pub renderer: PdfRenderer,
    /// Path or executable name for `pdfinfo`.
    pub pdfinfo_executable: std::ffi::OsString,
    /// Attach text bounding boxes using Poppler's `pdftotext -bbox-layout` output.
    pub include_pdf_coordinates: bool,
    /// Path or executable name for Poppler's `pdftotext`.
    pub pdftotext_executable: std::ffi::OsString,
    /// Tesseract executable or path.
    pub ocr_executable: std::ffi::OsString,
    /// Password for an encrypted PDF, when supported by Poppler.
    pub password: Option<String>,
    /// Extract embedded raster images as Image elements with Base64 payloads.
    pub extract_embedded_images: bool,
    /// Path or executable name for Poppler's `pdftohtml`, used for image placement boxes.
    pub pdftohtml_executable: std::ffi::OsString,
    /// Attach crops of YOLOX-detected picture regions as Base64 PNG payloads.
    pub extract_layout_pictures: bool,
    /// Save YOLOX-detected picture crops as PNG files and attach their paths.
    /// Base64 payload extraction is used instead when `extract_layout_pictures`
    /// is also enabled.
    pub extract_layout_picture_output_dir: Option<PathBuf>,
    /// YOLOX layout categories whose crops should be extracted as payloads or files.
    pub extract_image_block_types: Vec<ElementType>,
    /// Attach selected layout image blocks as Base64 PNG payloads.
    pub extract_image_block_to_payload: bool,
    /// Output directory for selected layout image blocks. Defaults to `figures/`
    /// when image block types are selected and payload output is disabled.
    pub extract_image_block_output_dir: Option<PathBuf>,
    /// Include inferred table row/cell objects in `table_as_cells` metadata.
    pub extract_table_as_cells: bool,
    /// Emit reconstructed table HTML in `text_as_html` metadata.
    pub infer_table_structure: bool,
    /// Emit structured key/value elements for named AcroForm fields and
    /// conservative inline `label: value` / `label=value` text pairs.
    pub extract_forms: bool,
    /// Skip visual form parsing inside detected table regions (default true).
    pub form_extraction_skip_tables: bool,
    /// Path or executable name for Poppler's `pdfimages`.
    pub pdfimages_executable: std::ffi::OsString,
    /// Optional local ONNX layout model. Defaults from `UNSTRUCTURED_LAYOUT_MODEL`;
    /// otherwise the pinned default model downloads on first HiRes use.
    pub layout_model_path: Option<PathBuf>,
    /// Optional local ONNX Table Transformer model for table rows, columns, and
    /// cells. Defaults from `UNSTRUCTURED_TABLE_MODEL`; otherwise a pinned
    /// compatible model downloads on first requested table extraction.
    pub table_structure_model_path: Option<PathBuf>,
    /// Minimum YOLOX objectness Ã— class confidence for a layout region.
    pub layout_score_threshold: f32,
}

impl Default for PdfOptions {
    fn default() -> Self {
        Self {
            metadata_last_modified: None,
            include_page_breaks: false,
            starting_page_number: 1,
            strategy: PdfStrategy::Auto,
            render_dpi: std::env::var("PDF_RENDER_DPI")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(350),
            max_render_pixels_per_page: std::env::var("PDF_RENDER_MAX_PIXELS_PER_PAGE")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(1_000_000_000),
            hi_res_max_pages: None,
            ocr_languages: "eng".to_owned(),
            document_languages: None,
            ocr_engine: ImageOcrEngine::Tesseract,
            ocrs_detection_model: None,
            ocrs_recognition_model: None,
            renderer_executable: "pdftoppm".into(),
            renderer: PdfRenderer::default(),
            pdfinfo_executable: "pdfinfo".into(),
            include_pdf_coordinates: true,
            pdftotext_executable: "pdftotext".into(),
            ocr_executable: "tesseract".into(),
            password: None,
            extract_embedded_images: false,
            pdftohtml_executable: "pdftohtml".into(),
            extract_layout_pictures: false,
            extract_layout_picture_output_dir: None,
            extract_image_block_types: Vec::new(),
            extract_image_block_to_payload: false,
            extract_image_block_output_dir: None,
            extract_table_as_cells: false,
            infer_table_structure: false,
            extract_forms: false,
            form_extraction_skip_tables: true,
            pdfimages_executable: "pdfimages".into(),
            layout_model_path: std::env::var_os("UNSTRUCTURED_LAYOUT_MODEL").map(PathBuf::from),
            table_structure_model_path: std::env::var_os("UNSTRUCTURED_TABLE_MODEL")
                .map(PathBuf::from),
            layout_score_threshold: 0.25,
        }
    }
}

/// Error while reading, rendering, or extracting a PDF.
#[derive(Debug)]
pub enum PdfPartitionError {
    Io(std::io::Error),
    Parse(pdf_extract::OutputError),
    PdfInfoUnavailable(std::io::Error),
    PdfInfoFailed(String),
    RendererUnavailable(std::io::Error),
    RendererFailed(String),
    InvalidPageCount,
    PdfPageSizeUnavailable,
    RenderTooLarge {
        page_number: usize,
        pixel_count: u128,
        maximum: i64,
    },
    PageLimitExceeded {
        page_count: usize,
        maximum: usize,
    },
    Ocr(crate::partition::image::ImagePartitionError),
    Layout(String),
    PageWorkerFailed(String),
    LayoutFeatureDisabled,
    RasterRocketFeatureDisabled,
    PdfImagesUnavailable(std::io::Error),
    PdfImagesFailed(String),
}

impl std::fmt::Display for PdfPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read PDF document: {error}"),
            Self::Parse(error) => write!(f, "could not extract PDF text: {error}"),
            Self::PdfInfoUnavailable(error) => {
                write!(f, "could not start pdfinfo (install Poppler): {error}")
            }
            Self::PdfInfoFailed(message) => write!(f, "pdfinfo failed: {message}"),
            Self::RendererUnavailable(error) => {
                write!(f, "could not start pdftoppm (install Poppler): {error}")
            }
            Self::RendererFailed(message) => write!(f, "PDF page rendering failed: {message}"),
            Self::InvalidPageCount => f.write_str("pdfinfo returned an invalid page count"),
            Self::PdfPageSizeUnavailable => {
                f.write_str("pdfinfo returned an invalid PDF page size")
            }
            Self::RenderTooLarge {
                page_number,
                pixel_count,
                maximum,
            } => write!(
                f,
                "PDF page would render to too many pixels for safe processing: page={page_number}, pixels={pixel_count}, maximum={maximum}. Try splitting the PDF, reducing the page dimensions, or using a lower render DPI."
            ),
            Self::PageLimitExceeded {
                page_count,
                maximum,
            } => write!(
                f,
                "Maximum number of PDF file pages exceeded - pages={page_count}, maximum={maximum}."
            ),
            Self::Ocr(error) => write!(f, "PDF page OCR failed: {error}"),
            Self::Layout(error) => write!(f, "PDF layout analysis failed: {error}"),
            Self::PageWorkerFailed(message) => write!(f, "PDF page worker failed: {message}"),
            Self::LayoutFeatureDisabled => f.write_str(
                "PDF strategy 'hi-res' requires compiling with the layout-onnx Cargo feature",
            ),
            Self::RasterRocketFeatureDisabled => f.write_str(
                "RasterRocket PDF rendering requires compiling with the pdf-rasterrocket Cargo feature",
            ),
            Self::PdfImagesUnavailable(error) => {
                write!(f, "could not start pdfimages (install Poppler): {error}")
            }
            Self::PdfImagesFailed(message) => write!(f, "pdfimages failed: {message}"),
        }
    }
}

impl std::error::Error for PdfPartitionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error)
            | Self::PdfInfoUnavailable(error)
            | Self::RendererUnavailable(error) => Some(error),
            Self::Parse(error) => Some(error),
            Self::Ocr(error) => Some(error),
            Self::PdfInfoFailed(_)
            | Self::RendererFailed(_)
            | Self::InvalidPageCount
            | Self::PdfPageSizeUnavailable
            | Self::RenderTooLarge { .. }
            | Self::PageLimitExceeded { .. }
            | Self::Layout(_)
            | Self::PageWorkerFailed(_)
            | Self::LayoutFeatureDisabled
            | Self::RasterRocketFeatureDisabled
            | Self::PdfImagesFailed(_) => None,
            Self::PdfImagesUnavailable(error) => Some(error),
        }
    }
}

/// Extract PDF text, using page-level OCR when selected or needed.
pub fn partition_pdf(
    bytes: &[u8],
    options: &PdfOptions,
) -> Result<Vec<Element>, PdfPartitionError> {
    let mut elements = partition_pdf_with_source(bytes, None, options)?;
    crate::partition::language::apply_document_language_metadata(
        &mut elements,
        options.document_languages.as_deref(),
    );
    apply_metadata_last_modified(&mut elements, options.metadata_last_modified.as_deref());
    Ok(elements)
}

fn apply_metadata_last_modified(elements: &mut [Element], value: Option<&str>) {
    if let Some(value) = value.filter(|value| !value.is_empty())
        && let Ok(value) = serde_json::to_string(value)
    {
        for element in elements {
            if element.kind() != ElementType::PageBreak {
                let _ = element.metadata_mut().set_json("last_modified", &value);
            }
        }
    }
}

fn partition_pdf_with_source(
    bytes: &[u8],
    source_path: Option<&Path>,
    options: &PdfOptions,
) -> Result<Vec<Element>, PdfPartitionError> {
    #[cfg(not(feature = "pdf-rasterrocket"))]
    if options.renderer == PdfRenderer::RasterRocket {
        return Err(PdfPartitionError::RasterRocketFeatureDisabled);
    }
    let link_annotations =
        if options.include_pdf_coordinates && options.strategy != PdfStrategy::OcrOnly {
            extract_pdf_link_annotations(bytes, options.password.as_deref())
        } else {
            Vec::new()
        };
    #[cfg(feature = "layout-onnx")]
    if let Some(maximum) = options.hi_res_max_pages.filter(|maximum| *maximum > 0)
        && (options.strategy == PdfStrategy::HiRes || options.strategy == PdfStrategy::Auto)
    {
        let mut staged_input = None;
        let path = match source_path {
            Some(path) => path.to_owned(),
            None => {
                let temp = TemporaryDirectory::new()?;
                let path = temp.path.join("input.pdf");
                std::fs::write(&path, bytes).map_err(PdfPartitionError::Io)?;
                staged_input = Some(temp);
                path
            }
        };
        let page_count = pdf_page_count(&path, options)?;
        drop(staged_input);
        if page_count > maximum {
            return Err(PdfPartitionError::PageLimitExceeded {
                page_count,
                maximum,
            });
        }
    }
    if options.extract_layout_pictures
        || options.extract_layout_picture_output_dir.is_some()
        || !options.extract_image_block_types.is_empty()
        || options.extract_table_as_cells
        || options.infer_table_structure
    {
        if matches!(options.strategy, PdfStrategy::Fast | PdfStrategy::OcrOnly) {
            return Err(PdfPartitionError::Layout(
                "layout picture and table structure extraction requires the auto or hi-res PDF strategy"
                    .to_owned(),
            ));
        }
        #[cfg(not(feature = "layout-onnx"))]
        return Err(PdfPartitionError::LayoutFeatureDisabled);
    }
    if options.strategy == PdfStrategy::Fast {
        let pages = extract_pdf_text_pages(bytes, options.password.as_deref())
            .map_err(PdfPartitionError::Parse)?;
        let mut input_temp = None;
        let pdf_path = if options.include_pdf_coordinates || options.extract_embedded_images {
            let pdf_path = match source_path {
                Some(path) => path.to_owned(),
                None => {
                    let temp = TemporaryDirectory::new()?;
                    let path = temp.path.join("input.pdf");
                    std::fs::write(&path, bytes).map_err(PdfPartitionError::Io)?;
                    input_temp = Some(temp);
                    path
                }
            };
            Some(pdf_path)
        } else {
            None
        };
        let image_dir = options
            .extract_embedded_images
            .then(TemporaryDirectory::new)
            .transpose()?;
        let context = pdf_path.as_deref().map(|pdf_path| PdfAuxContext {
            pdf_path,
            image_scratch: image_dir.as_ref().map(|dir| dir.path.as_path()),
            link_annotations: &link_annotations,
        });
        let result = elements_from_native_pages(
            pages,
            options,
            extract_form_widgets(bytes, options.password.as_deref()),
            if options.extract_forms {
                extract_acroform_fields(bytes, options.password.as_deref())
            } else {
                Vec::new()
            },
            context,
        );
        drop(input_temp);
        return result;
    }
    if options.strategy == PdfStrategy::HiRes {
        #[cfg(feature = "layout-onnx")]
        return partition_pdf_hires(bytes, source_path, options, &link_annotations);
        #[cfg(not(feature = "layout-onnx"))]
        return Err(PdfPartitionError::LayoutFeatureDisabled);
    }
    let native_pages = if options.strategy == PdfStrategy::OcrOnly {
        None
    } else {
        match extract_pdf_text_pages(bytes, options.password.as_deref()) {
            Ok(pages) => Some(pages),
            Err(error) if options.strategy == PdfStrategy::Fast => {
                return Err(PdfPartitionError::Parse(error));
            }
            Err(_) => None,
        }
    };
    let has_native_text = native_pages
        .as_ref()
        .is_some_and(|pages| pages.iter().any(|page| !page.trim().is_empty()));
    if options.strategy == PdfStrategy::Auto && !has_native_text {
        #[cfg(feature = "layout-onnx")]
        return partition_pdf_hires(bytes, source_path, options, &link_annotations);
    }
    if options.strategy == PdfStrategy::Auto && has_native_text {
        let mut input_temp = None;
        let path = match source_path {
            Some(path) => path.to_owned(),
            None => {
                let temp = TemporaryDirectory::new()?;
                let path = temp.path.join("input.pdf");
                std::fs::write(&path, bytes).map_err(PdfPartitionError::Io)?;
                input_temp = Some(temp);
                path
            }
        };
        let pages = native_pages.unwrap_or_default();
        #[cfg(feature = "layout-onnx")]
        let render_required = pages.iter().any(|page| page.trim().is_empty())
            || (options.extract_layout_pictures
                || options.extract_layout_picture_output_dir.is_some()
                || !options.extract_image_block_types.is_empty()
                || options.extract_table_as_cells
                || options.infer_table_structure
                || options.infer_table_structure);
        #[cfg(not(feature = "layout-onnx"))]
        let render_required = pages.iter().any(|page| page.trim().is_empty());
        #[cfg(feature = "layout-onnx")]
        let mut layout_detector = if pages.iter().any(|page| page.trim().is_empty())
            || options.extract_layout_pictures
            || options.extract_layout_picture_output_dir.is_some()
            || !options.extract_image_block_types.is_empty()
            || options.extract_table_as_cells
        {
            let model_path = options.layout_model_path.clone().unwrap_or_default();
            Some(
                crate::partition::layout::LayoutDetector::load(
                    crate::partition::layout::LayoutOptions {
                        model_path,
                        table_structure_model_path: options.table_structure_model_path.clone(),
                        score_threshold: options.layout_score_threshold,
                        extract_picture_payloads: options.extract_layout_pictures,
                        extract_picture_output_dir: options
                            .extract_layout_picture_output_dir
                            .clone(),
                        extract_image_block_types: options.extract_image_block_types.clone(),
                        extract_image_block_to_payload: options.extract_image_block_to_payload,
                        extract_image_block_output_dir: options
                            .extract_image_block_output_dir
                            .clone(),
                        extract_table_as_cells: options.extract_table_as_cells,
                        infer_table_structure: options.infer_table_structure
                            || options.extract_table_as_cells,
                        ..crate::partition::layout::LayoutOptions::default()
                    },
                )
                .map_err(|error| PdfPartitionError::Layout(error.to_string()))?,
            )
        } else {
            None
        };
        let page_sizes = (options.max_render_pixels_per_page > 0 && render_required)
            .then(|| pdf_page_sizes(&path, pages.len(), options))
            .transpose()?;
        let form_widgets = extract_form_widgets(bytes, options.password.as_deref());
        let form_fields = if options.extract_forms {
            extract_acroform_fields(bytes, options.password.as_deref())
        } else {
            Vec::new()
        };
        let image_dir = options
            .extract_embedded_images
            .then(TemporaryDirectory::new)
            .transpose()?;
        let render_dir = TemporaryDirectory::new()?;
        let render_context = PdfRenderContext {
            pdf_path: &path,
            render_dir: &render_dir.path,
            page_sizes: page_sizes.as_deref(),
            options,
        };
        #[cfg(feature = "pdf-rasterrocket")]
        if render_required && options.renderer == PdfRenderer::RasterRocket {
            rasterrocket_render_pdf(&render_context, pages.len())?;
        }
        let mut output = Vec::new();
        let mut ocr_session = OcrsSession::default();
        for (index, page) in pages.into_iter().enumerate() {
            let page_number = options
                .starting_page_number
                .saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
            let page_start = output.len();
            if page.trim().is_empty() {
                #[cfg(feature = "layout-onnx")]
                if let Some(detector) = layout_detector.as_mut() {
                    let (elements, _) = pdf_page_layout_elements(
                        &render_context,
                        index + 1,
                        page_number,
                        detector,
                        &mut ocr_session,
                        false,
                    )?;
                    output.extend(elements);
                } else {
                    output.extend(ocr_pdf_page(
                        &render_context,
                        index + 1,
                        page_number,
                        &mut ocr_session,
                    )?);
                }
                #[cfg(not(feature = "layout-onnx"))]
                output.extend(ocr_pdf_page(
                    &render_context,
                    index + 1,
                    page_number,
                    &mut ocr_session,
                )?);
            } else {
                let native_elements = elements_from_pdf_page(
                    &path,
                    index + 1,
                    &page,
                    page_number,
                    options,
                    link_annotations
                        .get(index)
                        .map(Vec::as_slice)
                        .unwrap_or_default(),
                );
                #[cfg(feature = "layout-onnx")]
                if let Some(detector) = layout_detector.as_mut()
                    && (options.extract_layout_pictures
                        || options.extract_layout_picture_output_dir.is_some()
                        || !options.extract_image_block_types.is_empty()
                        || options.extract_table_as_cells
                        || options.infer_table_structure)
                {
                    let (layout_elements, pixel_size) = pdf_page_layout_elements(
                        &render_context,
                        index + 1,
                        page_number,
                        detector,
                        &mut ocr_session,
                        true,
                    )?;
                    output.extend(merge_native_and_layout(
                        native_elements,
                        layout_elements,
                        pixel_size,
                    ));
                } else {
                    output.extend(native_elements);
                }
                #[cfg(not(feature = "layout-onnx"))]
                output.extend(native_elements);
            }
            if options.extract_forms {
                let visual_forms = crate::partition::forms::elements_from_visual_form_pairs(
                    &output[page_start..],
                    page_number,
                    options.form_extraction_skip_tables,
                );
                output.extend(visual_forms);
            }
            output.extend(
                form_widgets
                    .iter()
                    .filter(|widget| widget.page_index == index)
                    .flat_map(|widget| elements_from_form_widget(widget, page_number)),
            );
            extend_acroform_page(&mut output, &form_fields, index, page_number);
            if let Some(image_dir) = &image_dir {
                let mut images = extract_page_embedded_images(
                    &path,
                    &image_dir.path,
                    index + 1,
                    page_number,
                    options,
                )?;
                prepare_embedded_images_for_page(&mut output, page_start, &mut images);
                output.extend(images);
            }
            append_page_break(&mut output, options);
        }
        drop(input_temp);
        return Ok(output);
    }

    let mut input_temp = None;
    let path = match source_path {
        Some(path) => path.to_owned(),
        None => {
            let temp = TemporaryDirectory::new()?;
            let path = temp.path.join("input.pdf");
            std::fs::write(&path, bytes).map_err(PdfPartitionError::Io)?;
            input_temp = Some(temp);
            path
        }
    };
    let page_count = pdf_page_count(&path, options)?;
    let page_sizes = (options.max_render_pixels_per_page > 0)
        .then(|| pdf_page_sizes(&path, page_count, options))
        .transpose()?;
    let form_fields = if options.extract_forms {
        extract_acroform_fields(bytes, options.password.as_deref())
    } else {
        Vec::new()
    };
    let render_dir = TemporaryDirectory::new()?;
    let render_context = PdfRenderContext {
        pdf_path: &path,
        render_dir: &render_dir.path,
        page_sizes: page_sizes.as_deref(),
        options,
    };
    #[cfg(feature = "pdf-rasterrocket")]
    if options.renderer == PdfRenderer::RasterRocket {
        let render_started = Instant::now();
        rasterrocket_render_pdf(&render_context, page_count)?;
        hires_timing(format!(
            "rasterrocket_render pages={page_count} ms={}",
            render_started.elapsed().as_millis()
        ));
    }
    let mut output = Vec::new();
    let mut ocr_session = OcrsSession::default();
    for index in 0..page_count {
        let page_number = options
            .starting_page_number
            .saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
        let page_start = output.len();
        output.extend(ocr_pdf_page(
            &render_context,
            index + 1,
            page_number,
            &mut ocr_session,
        )?);
        if options.extract_forms {
            let visual_forms = crate::partition::forms::elements_from_visual_form_pairs(
                &output[page_start..],
                page_number,
                options.form_extraction_skip_tables,
            );
            output.extend(visual_forms);
        }
        extend_acroform_page(&mut output, &form_fields, index, page_number);
        if options.extract_embedded_images {
            let mut images = extract_page_embedded_images(
                &path,
                &render_dir.path,
                index + 1,
                page_number,
                options,
            )?;
            prepare_embedded_images_for_page(&mut output, page_start, &mut images);
            output.extend(images);
        }
        append_page_break(&mut output, options);
    }
    drop(input_temp);
    Ok(output)
}

fn elements_from_native_pages(
    pages: Vec<String>,
    options: &PdfOptions,
    form_widgets: Vec<FormWidget>,
    form_fields: Vec<FormField>,
    aux_context: Option<PdfAuxContext<'_>>,
) -> Result<Vec<Element>, PdfPartitionError> {
    let mut output = Vec::new();
    for (index, page) in pages.into_iter().enumerate() {
        let page_number = options
            .starting_page_number
            .saturating_add(u32::try_from(index).unwrap_or(u32::MAX));
        let page_start = output.len();
        output.extend(match &aux_context {
            Some(context) => elements_from_pdf_page(
                context.pdf_path,
                index + 1,
                &page,
                page_number,
                options,
                context
                    .link_annotations
                    .get(index)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            ),
            None => elements_from_page_text(&page, page_number),
        });
        if options.extract_forms {
            let visual_forms = crate::partition::forms::elements_from_visual_form_pairs(
                &output[page_start..],
                page_number,
                options.form_extraction_skip_tables,
            );
            output.extend(visual_forms);
        }
        output.extend(
            form_widgets
                .iter()
                .filter(|widget| widget.page_index == index)
                .flat_map(|widget| elements_from_form_widget(widget, page_number)),
        );
        extend_acroform_page(&mut output, &form_fields, index, page_number);
        if let Some(context) = &aux_context
            && let Some(scratch_dir) = context.image_scratch
        {
            let mut images = extract_page_embedded_images(
                context.pdf_path,
                scratch_dir,
                index + 1,
                page_number,
                options,
            )?;
            prepare_embedded_images_for_page(&mut output, page_start, &mut images);
            output.extend(images);
        }
        append_page_break(&mut output, options);
    }
    Ok(output)
}

struct PdfAuxContext<'a> {
    pdf_path: &'a Path,
    image_scratch: Option<&'a Path>,
    link_annotations: &'a [Vec<PdfLinkAnnotation>],
}

fn extract_page_embedded_images(
    pdf_path: &Path,
    scratch_dir: &Path,
    page_index: usize,
    page_number: u32,
    options: &PdfOptions,
) -> Result<Vec<Element>, PdfPartitionError> {
    if let Some(elements) = extract_placed_images_with_pdftohtml(
        pdf_path,
        scratch_dir,
        page_index,
        page_number,
        options,
    )
    .filter(|elements| !elements.is_empty())
    {
        return Ok(elements);
    }
    let root_name = format!("pdf-image-page-{page_index}");
    let root = scratch_dir.join(&root_name);
    let mut command = Command::new(&options.pdfimages_executable);
    command
        .arg("-f")
        .arg(page_index.to_string())
        .arg("-l")
        .arg(page_index.to_string())
        .arg("-all");
    if let Some(password) = &options.password {
        command.arg("-upw").arg(password);
    }
    let result = command
        .arg(pdf_path)
        .arg(&root)
        .output()
        .map_err(PdfPartitionError::PdfImagesUnavailable)?;
    if !result.status.success() {
        return Err(PdfPartitionError::PdfImagesFailed(process_message(
            &result.status,
            &result.stderr,
        )));
    }
    let mut paths = std::fs::read_dir(scratch_dir)
        .map_err(PdfPartitionError::Io)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(&root_name))
        })
        .collect::<Vec<_>>();
    paths.sort();
    let mut elements = Vec::new();
    for path in paths {
        let bytes = std::fs::read(&path).map_err(PdfPartitionError::Io)?;
        let Some(mime_type) = embedded_image_mime_type(&path, &bytes) else {
            continue;
        };
        let mut element = Element::new(ElementType::Image, "");
        let metadata = element.metadata_mut();
        let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
        if let Ok(value) = serde_json::to_string(&payload) {
            let _ = metadata.set_json("image_base64", &value);
        }
        if let Ok(value) = serde_json::to_string(mime_type) {
            let _ = metadata.set_json("image_mime_type", &value);
        }
        let _ = metadata.set_json("filetype", "\"application/pdf\"");
        let _ = metadata.set_json("page_number", &page_number.to_string());
        let _ = metadata.set_json("detection_origin", "\"pdfimages\"");
        elements.push(element);
    }
    Ok(elements)
}

fn extract_placed_images_with_pdftohtml(
    pdf_path: &Path,
    scratch_dir: &Path,
    page_index: usize,
    page_number: u32,
    options: &PdfOptions,
) -> Option<Vec<Element>> {
    let placed_layout =
        read_placed_image_layout_with_pdftohtml(pdf_path, scratch_dir, page_index, options)?;
    placed_layout
        .images
        .into_iter()
        .map(|image| {
            let bytes = std::fs::read(&image.path).ok()?;
            let mime_type = embedded_image_mime_type(&image.path, &bytes)?;
            let mut element = Element::new(ElementType::Image, "");
            element.set_coordinates(CoordinatesMetadata::Present {
                points: rectangle_points(image.bounds),
                system: placed_layout.coordinate_system,
            });
            let metadata = element.metadata_mut();
            let payload = base64::engine::general_purpose::STANDARD.encode(bytes);
            if let Ok(value) = serde_json::to_string(&payload) {
                let _ = metadata.set_json("image_base64", &value);
            }
            if let Ok(value) = serde_json::to_string(mime_type) {
                let _ = metadata.set_json("image_mime_type", &value);
            }
            let _ = metadata.set_json("filetype", "\"application/pdf\"");
            let _ = metadata.set_json("page_number", &page_number.to_string());
            let _ = metadata.set_json("detection_origin", "\"pdftohtml\"");
            Some(element)
        })
        .collect()
}

#[cfg(feature = "layout-onnx")]
fn extract_placed_image_regions_with_pdftohtml(
    pdf_path: &Path,
    scratch_dir: &Path,
    page_index: usize,
    options: &PdfOptions,
) -> Option<Vec<Element>> {
    let placed_layout =
        read_placed_image_layout_with_pdftohtml(pdf_path, scratch_dir, page_index, options)?;
    Some(
        placed_layout
            .images
            .into_iter()
            .map(|image| {
                let mut element = Element::new(ElementType::Image, "");
                element.set_coordinates(CoordinatesMetadata::Present {
                    points: rectangle_points(image.bounds),
                    system: placed_layout.coordinate_system,
                });
                element
            })
            .collect(),
    )
}

struct PlacedPdfImage {
    bounds: [f64; 4],
    path: PathBuf,
}

struct PlacedPdfImageLayout {
    coordinate_system: CoordinateSystem,
    images: Vec<PlacedPdfImage>,
}

fn read_placed_image_layout_with_pdftohtml(
    pdf_path: &Path,
    scratch_dir: &Path,
    page_index: usize,
    options: &PdfOptions,
) -> Option<PlacedPdfImageLayout> {
    let output_path = scratch_dir.join(format!("pdf-image-layout-page-{page_index}.xml"));
    let mut command = Command::new(&options.pdftohtml_executable);
    command
        .arg("-q")
        .arg("-xml")
        .arg("-noroundcoord")
        .arg("-zoom")
        .arg("1.0")
        .arg("-f")
        .arg(page_index.to_string())
        .arg("-l")
        .arg(page_index.to_string());
    if let Some(password) = &options.password {
        command.arg("-upw").arg(password);
    }
    let result = command.arg(pdf_path).arg(&output_path).output().ok()?;
    if !result.status.success() {
        return None;
    }
    let xml = std::fs::read(&output_path).ok()?;
    let mut reader = Reader::from_reader(xml.as_slice());
    reader.config_mut().trim_text(true);
    let mut buffer = Vec::new();
    let mut page_size = None;
    let mut current_page = None;
    let mut images = Vec::<PlacedPdfImage>::new();
    loop {
        match reader.read_event_into(&mut buffer).ok()? {
            Event::Start(start) if start.name().as_ref() == "page" => {
                current_page = Some(number_attribute(&start, b"number")? as usize);
                page_size = Some((
                    number_attribute(&start, b"width")?,
                    number_attribute(&start, b"height")?,
                ));
            }
            Event::Empty(start) | Event::Start(start)
                if start.name().as_ref() == "image" && current_page == Some(page_index) =>
            {
                let left = number_attribute(&start, b"left")?;
                let top = number_attribute(&start, b"top")?;
                let width = number_attribute(&start, b"width")?;
                let height = number_attribute(&start, b"height")?;
                let src = start
                    .attributes()
                    .with_checks(false)
                    .filter_map(Result::ok)
                    .find(|attribute| attribute.key.as_ref() == "src")?
                    .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                    .ok()?;
                let src = PathBuf::from(src.into_owned());
                let src = if src.is_absolute() {
                    src
                } else {
                    scratch_dir.join(src)
                };
                images.push(PlacedPdfImage {
                    bounds: [left, top, left + width, top + height],
                    path: src,
                });
            }
            Event::End(end) if end.name().as_ref() == "page" => current_page = None,
            Event::Eof => break,
            _ => {}
        }
        buffer.clear();
    }
    let (page_width, page_height) = page_size?;
    Some(PlacedPdfImageLayout {
        coordinate_system: CoordinateSystem::with_orientation(
            page_width,
            page_height,
            Orientation::Screen,
        ),
        images,
    })
}

fn rectangle_points(bounds: [f64; 4]) -> Vec<(Dimension, Dimension)> {
    let [left, top, right, bottom] = bounds;
    vec![
        (left.into(), top.into()),
        (left.into(), bottom.into()),
        (right.into(), bottom.into()),
        (right.into(), top.into()),
    ]
}

fn embedded_image_mime_type(path: &Path, bytes: &[u8]) -> Option<&'static str> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let extension_type = match extension.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "tif" | "tiff" => Some("image/tiff"),
        "jp2" => Some("image/jp2"),
        "gif" => Some("image/gif"),
        "bmp" => Some("image/bmp"),
        "pbm" => Some("image/x-portable-bitmap"),
        "pgm" => Some("image/x-portable-graymap"),
        "ppm" => Some("image/x-portable-pixmap"),
        "pam" => Some("image/x-portable-arbitrarymap"),
        "pnm" => Some("image/x-portable-anymap"),
        "ccitt" => Some("image/ccitt"),
        "jb2" | "jbig2" => Some("image/jbig2"),
        _ => None,
    };
    extension_type.or_else(|| {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some("image/png")
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            Some("image/jpeg")
        } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            Some("image/gif")
        } else if bytes.starts_with(b"BM") {
            Some("image/bmp")
        } else if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
            Some("image/tiff")
        } else if bytes.starts_with(b"\0\0\0\x0cjP  \r\n\x87\n") {
            Some("image/jp2")
        } else if bytes.len() >= 3
            && bytes[0] == b'P'
            && matches!(bytes[1], b'1'..=b'7')
            && bytes[2].is_ascii_whitespace()
        {
            match bytes[1] {
                b'1' | b'4' => Some("image/x-portable-bitmap"),
                b'2' | b'5' => Some("image/x-portable-graymap"),
                b'3' | b'6' => Some("image/x-portable-pixmap"),
                _ => Some("image/x-portable-arbitrarymap"),
            }
        } else {
            None
        }
    })
}

fn extract_pdf_text_pages(
    bytes: &[u8],
    password: Option<&str>,
) -> Result<Vec<String>, pdf_extract::OutputError> {
    if let Some(password) = password
        && lopdf::Document::load_mem(bytes).is_ok_and(|document| document.is_encrypted())
    {
        pdf_extract::extract_text_from_mem_by_pages_encrypted(bytes, password)
    } else {
        pdf_extract::extract_text_from_mem_by_pages(bytes)
    }
}

fn load_pdf_document(bytes: &[u8], password: Option<&str>) -> Option<lopdf::Document> {
    let mut document = lopdf::Document::load_mem(bytes).ok()?;
    if document.is_encrypted() {
        document.decrypt(password.unwrap_or_default()).ok()?;
    }
    Some(document)
}

struct FormWidget {
    page_index: usize,
    text: String,
    bounds: [f64; 4],
    page_size: (f64, f64),
}

fn extract_form_widgets(bytes: &[u8], password: Option<&str>) -> Vec<FormWidget> {
    let Some(document) = load_pdf_document(bytes, password) else {
        return Vec::new();
    };
    document
        .get_pages()
        .into_iter()
        .enumerate()
        .flat_map(|(index, (_, page_id))| {
            let Some(page_geometry) = page_geometry(&document, page_id) else {
                return Vec::new();
            };
            document
                .get_page_annotations(page_id)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|annotation| {
                    if annotation
                        .get(b"Subtype")
                        .and_then(lopdf::Object::as_name)
                        .ok()
                        != Some(b"Widget".as_slice())
                    {
                        return None;
                    }
                    let (field_type, value) = inherited_field_values(&document, annotation);
                    if !matches!(field_type, Some(b"Tx" | b"Ch")) {
                        return None;
                    }
                    let text = decode_form_value(&document, value?).trim().to_owned();
                    if text.is_empty() {
                        return None;
                    }
                    let rect = annotation
                        .get_deref(b"Rect", &document)
                        .ok()?
                        .as_array()
                        .ok()?;
                    if rect.len() != 4 {
                        return None;
                    }
                    let rect = rect
                        .iter()
                        .map(|value| pdf_number(&document, value))
                        .collect::<Option<Vec<_>>>()?;
                    let [x1, y1, x2, y2]: [f64; 4] = rect.try_into().ok()?;
                    let bounds = page_geometry.to_screen_bounds([x1, y1, x2, y2]);
                    if bounds.iter().any(|coordinate| !coordinate.is_finite()) {
                        return None;
                    }
                    let (page_width, page_height) = page_geometry.display_size();
                    Some(FormWidget {
                        page_index: index,
                        text,
                        bounds,
                        page_size: (page_width, page_height),
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[derive(Clone)]
struct FormField {
    page_index: usize,
    name: String,
    value: Option<String>,
}

fn extract_acroform_fields(bytes: &[u8], password: Option<&str>) -> Vec<FormField> {
    let Some(document) = load_pdf_document(bytes, password) else {
        return Vec::new();
    };
    document
        .get_pages()
        .into_iter()
        .enumerate()
        .flat_map(|(page_index, (_, page_id))| {
            document
                .get_page_annotations(page_id)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|annotation| {
                    if annotation
                        .get(b"Subtype")
                        .and_then(lopdf::Object::as_name)
                        .ok()
                        != Some(b"Widget".as_slice())
                    {
                        return None;
                    }
                    let (field_type, raw_value) = inherited_field_values(&document, annotation);
                    if !matches!(field_type, Some(b"Tx" | b"Ch" | b"Btn")) {
                        return None;
                    }
                    let name = inherited_field_name(annotation, &document)?;
                    let value = raw_value
                        .map(|value| decode_form_value(&document, value).trim().to_owned())
                        .filter(|value| !value.is_empty() && value != "Off");
                    Some(FormField {
                        page_index,
                        name,
                        value,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn inherited_field_name(
    annotation: &lopdf::Dictionary,
    document: &lopdf::Document,
) -> Option<String> {
    let mut names = Vec::new();
    let mut current = Some(annotation);
    for _ in 0..32 {
        let Some(dictionary) = current else { break };
        if let Ok(value) = dictionary.get_deref(b"T", document)
            && let lopdf::Object::String(_, _) = value
        {
            let name = lopdf::decode_text_string(value).unwrap_or_default();
            if !name.is_empty() {
                names.push(name);
            }
        }
        current = dictionary
            .get(b"Parent")
            .ok()
            .and_then(|object| object.as_reference().ok())
            .and_then(|id| document.get_dictionary(id).ok());
    }
    names.reverse();
    (!names.is_empty()).then(|| names.join("."))
}

fn elements_from_acroform_fields(fields: &[FormField], page_number: u32) -> Vec<Element> {
    if fields.is_empty() {
        return Vec::new();
    }
    let mut element = Element::new(ElementType::FormKeysValues, "");
    let pairs = fields
        .iter()
        .map(|field| FormKeyValuePair {
            key: FormKeyOrValue {
                text: field.name.clone(),
                layout_element_id: None,
                custom_element: None,
            },
            value: field.value.as_ref().map(|value| FormKeyOrValue {
                text: value.clone(),
                layout_element_id: None,
                custom_element: None,
            }),
            confidence: 1.0,
        })
        .collect::<Vec<_>>();
    let _ = element.metadata_mut().set_key_value_pairs(&pairs);
    let _ = element
        .metadata_mut()
        .set_json("filetype", "\"application/pdf\"");
    let _ = element
        .metadata_mut()
        .set_json("page_number", &page_number.to_string());
    vec![element]
}

fn extend_acroform_page(
    output: &mut Vec<Element>,
    fields: &[FormField],
    page_index: usize,
    page_number: u32,
) {
    let page_fields = fields
        .iter()
        .filter(|field| field.page_index == page_index)
        .cloned()
        .collect::<Vec<_>>();
    output.extend(elements_from_acroform_fields(&page_fields, page_number));
}

fn inherited_field_values<'a>(
    document: &'a lopdf::Document,
    annotation: &'a lopdf::Dictionary,
) -> (Option<&'a [u8]>, Option<&'a lopdf::Object>) {
    let mut field_type = None;
    let mut value = None;
    let mut current = Some(annotation);
    for _ in 0..32 {
        let Some(dictionary) = current else { break };
        if field_type.is_none() {
            field_type = dictionary
                .get(b"FT")
                .ok()
                .and_then(|object| document.dereference(object).ok())
                .and_then(|(_, object)| object.as_name().ok());
        }
        if value.is_none() {
            value = dictionary
                .get(b"V")
                .ok()
                .and_then(|object| document.dereference(object).ok())
                .map(|(_, object)| object);
        }
        current = dictionary
            .get(b"Parent")
            .ok()
            .and_then(|object| object.as_reference().ok())
            .and_then(|id| document.get_dictionary(id).ok());
        if field_type.is_some() && value.is_some() {
            break;
        }
    }
    (field_type, value)
}

fn decode_form_value(document: &lopdf::Document, value: &lopdf::Object) -> String {
    let Ok((_, value)) = document.dereference(value) else {
        return String::new();
    };
    match value {
        lopdf::Object::Array(values) => values
            .iter()
            .map(|value| decode_form_scalar(document, value))
            .filter(|value| !value.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        value => decode_form_scalar(document, value),
    }
}

fn decode_form_scalar(document: &lopdf::Document, value: &lopdf::Object) -> String {
    let Ok((_, value)) = document.dereference(value) else {
        return String::new();
    };
    match value {
        lopdf::Object::Name(name) => String::from_utf8_lossy(name).into_owned(),
        lopdf::Object::String(_, _) => lopdf::decode_text_string(value).unwrap_or_default(),
        _ => String::new(),
    }
}

#[derive(Clone, Copy)]
struct PdfPageGeometry {
    crop_box: [f64; 4],
    rotation: i32,
}

impl PdfPageGeometry {
    fn display_size(self) -> (f64, f64) {
        let width = self.crop_box[2] - self.crop_box[0];
        let height = self.crop_box[3] - self.crop_box[1];
        if self.rotation.rem_euclid(180) == 90 {
            (height, width)
        } else {
            (width, height)
        }
    }

    fn to_screen_bounds(self, [x1, y1, x2, y2]: [f64; 4]) -> [f64; 4] {
        let [left, bottom, right, top] = self.crop_box;
        let (width, height) = (right - left, top - bottom);
        let bounds = [
            x1.min(x2) - left,
            top - y1.max(y2),
            x1.max(x2) - left,
            top - y1.min(y2),
        ];
        match self.rotation.rem_euclid(360) {
            90 => [height - bounds[3], bounds[0], height - bounds[1], bounds[2]],
            180 => [
                width - bounds[2],
                height - bounds[3],
                width - bounds[0],
                height - bounds[1],
            ],
            270 => [bounds[1], width - bounds[2], bounds[3], width - bounds[0]],
            _ => bounds,
        }
    }
}

fn page_geometry(document: &lopdf::Document, page_id: lopdf::ObjectId) -> Option<PdfPageGeometry> {
    let mut current = document.get_dictionary(page_id).ok()?;
    let mut media_box = None;
    let mut crop_box = None;
    let mut rotation = None;
    for _ in 0..32 {
        if media_box.is_none() {
            media_box = box_attribute(current, b"MediaBox", document);
        }
        if crop_box.is_none() {
            crop_box = box_attribute(current, b"CropBox", document);
        }
        if rotation.is_none() {
            rotation = current
                .get_deref(b"Rotate", document)
                .ok()
                .and_then(|value| pdf_number(document, value))
                .map(|value| value.round() as i32);
        }
        if media_box.is_some() && (crop_box.is_some() || rotation.is_some()) {
            break;
        }
        let Some(parent) = current
            .get(b"Parent")
            .ok()
            .and_then(|object| object.as_reference().ok())
        else {
            break;
        };
        current = document.get_dictionary(parent).ok()?;
    }
    let media_box = media_box?;
    let crop_box = crop_box.unwrap_or(media_box);
    let crop_box = [
        crop_box[0].max(media_box[0]),
        crop_box[1].max(media_box[1]),
        crop_box[2].min(media_box[2]),
        crop_box[3].min(media_box[3]),
    ];
    let rotation = rotation.unwrap_or_default().rem_euclid(360);
    if crop_box.iter().any(|value| !value.is_finite())
        || media_box.iter().any(|value| !value.is_finite())
        || crop_box[2] <= crop_box[0]
        || crop_box[3] <= crop_box[1]
        || !matches!(rotation, 0 | 90 | 180 | 270)
    {
        return None;
    }
    Some(PdfPageGeometry { crop_box, rotation })
}

fn box_attribute(
    dictionary: &lopdf::Dictionary,
    key: &[u8],
    document: &lopdf::Document,
) -> Option<[f64; 4]> {
    let values = dictionary.get_deref(key, document).ok()?.as_array().ok()?;
    if values.len() != 4 {
        return None;
    }
    values
        .iter()
        .map(|value| pdf_number(document, value))
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()
}

fn pdf_number(document: &lopdf::Document, object: &lopdf::Object) -> Option<f64> {
    let (_, object) = document.dereference(object).ok()?;
    match object {
        lopdf::Object::Integer(value) => Some(*value as f64),
        lopdf::Object::Real(value) => Some(f64::from(*value)),
        _ => None,
    }
}

fn elements_from_form_widget(widget: &FormWidget, page_number: u32) -> Vec<Element> {
    crate::partition::text::partition_text(&widget.text)
        .into_iter()
        .map(|mut element| {
            let [x1, y1, x2, y2] = widget.bounds;
            element.set_coordinates(CoordinatesMetadata::Present {
                points: vec![
                    (x1.into(), y1.into()),
                    (x1.into(), y2.into()),
                    (x2.into(), y2.into()),
                    (x2.into(), y1.into()),
                ],
                system: CoordinateSystem::with_orientation(
                    widget.page_size.0,
                    widget.page_size.1,
                    Orientation::Screen,
                ),
            });
            let metadata = element.metadata_mut();
            let _ = metadata.set_json("filetype", "\"application/pdf\"");
            let _ = metadata.set_json("page_number", &page_number.to_string());
            let _ = metadata.set_json("detection_origin", "\"pdfminer\"");
            element
        })
        .collect()
}

#[cfg(feature = "layout-onnx")]
fn partition_pdf_hires(
    bytes: &[u8],
    source_path: Option<&Path>,
    options: &PdfOptions,
    link_annotations: &[Vec<PdfLinkAnnotation>],
) -> Result<Vec<Element>, PdfPartitionError> {
    let started = Instant::now();
    let mut input_temp = None;
    let pdf_path = match source_path {
        Some(path) => path.to_owned(),
        None => {
            let temp = TemporaryDirectory::new()?;
            let path = temp.path.join("input.pdf");
            std::fs::write(&path, bytes).map_err(PdfPartitionError::Io)?;
            input_temp = Some(temp);
            path
        }
    };
    let page_count = pdf_page_count(&pdf_path, options)?;
    let page_sizes = (options.max_render_pixels_per_page > 0)
        .then(|| pdf_page_sizes(&pdf_path, page_count, options))
        .transpose()?;
    let native_pages = extract_pdf_text_pages(bytes, options.password.as_deref()).ok();
    let form_widgets = extract_form_widgets(bytes, options.password.as_deref());
    let form_fields = if options.extract_forms {
        extract_acroform_fields(bytes, options.password.as_deref())
    } else {
        Vec::new()
    };
    let render_dir = TemporaryDirectory::new()?;
    let render_context = PdfRenderContext {
        pdf_path: &pdf_path,
        render_dir: &render_dir.path,
        page_sizes: page_sizes.as_deref(),
        options,
    };
    #[cfg(feature = "pdf-rasterrocket")]
    if options.renderer == PdfRenderer::RasterRocket {
        let render_started = Instant::now();
        rasterrocket_render_pdf(&render_context, page_count)?;
        hires_timing(format!(
            "rasterrocket_render pages={page_count} ms={}",
            render_started.elapsed().as_millis()
        ));
    }
    let model_path = options.layout_model_path.clone().unwrap_or_default();
    let layout_options = crate::partition::layout::LayoutOptions {
        model_path,
        table_structure_model_path: options.table_structure_model_path.clone(),
        score_threshold: options.layout_score_threshold,
        extract_picture_payloads: options.extract_layout_pictures,
        extract_picture_output_dir: options.extract_layout_picture_output_dir.clone(),
        extract_image_block_types: options.extract_image_block_types.clone(),
        extract_image_block_to_payload: options.extract_image_block_to_payload,
        extract_image_block_output_dir: options.extract_image_block_output_dir.clone(),
        extract_table_as_cells: options.extract_table_as_cells,
        infer_table_structure: options.infer_table_structure || options.extract_table_as_cells,
        ..crate::partition::layout::LayoutOptions::default()
    };
    let ort_environment = ort::init()
        .build()
        .map_err(|error| PdfPartitionError::Layout(error.to_string()))?;
    let (worker_count, intra_threads) = hi_res_worker_config(page_count);
    hires_timing(format!(
        "setup pages={page_count} workers={worker_count} threads_per_session={intra_threads} ms={}",
        started.elapsed().as_millis()
    ));
    let next_page = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::sync_channel(worker_count);
    let page_context = HiResPdfPageContext {
        render_context: &render_context,
        native_pages: native_pages.as_deref(),
        link_annotations,
        form_widgets: &form_widgets,
        form_fields: &form_fields,
        image_scratch: options
            .extract_embedded_images
            .then_some(render_dir.path.as_path()),
    };
    let mut page_results = std::thread::scope(|scope| {
        let mut workers = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let sender = sender.clone();
            let layout_options = layout_options.clone();
            let ort_environment = ort_environment.clone();
            let page_context = &page_context;
            let next_page = &next_page;
            workers.push(scope.spawn(move || {
                let loading = Instant::now();
                let mut detector = crate::partition::layout::LayoutDetector::load_with_environment(
                    layout_options,
                    ort_environment,
                    intra_threads,
                )
                .map_err(|error| error.to_string());
                hires_timing(format!("model_load ms={}", loading.elapsed().as_millis()));
                let mut ocr_session = OcrsSession::default();
                loop {
                    let page_index = next_page.fetch_add(1, Ordering::Relaxed);
                    if page_index >= page_count {
                        break;
                    }
                    let result = match detector.as_mut() {
                        Ok(detector) => process_hires_pdf_page(
                            page_index,
                            page_context,
                            detector,
                            &mut ocr_session,
                        ),
                        Err(message) => Err(PdfPartitionError::Layout(message.clone())),
                    };
                    if sender.send((page_index, result)).is_err() {
                        break;
                    }
                }
            }));
        }
        drop(sender);
        let mut ordered = (0..page_count)
            .map(|_| None)
            .collect::<Vec<Option<Result<Vec<Element>, PdfPartitionError>>>>();
        let mut receive_error = None;
        for _ in 0..page_count {
            match receiver.recv() {
                Ok((page_index, result)) => ordered[page_index] = Some(result),
                Err(error) => {
                    receive_error = Some(error.to_string());
                    break;
                }
            }
        }
        let mut worker_error = None;
        for worker in workers {
            if worker.join().is_err() {
                worker_error = Some("a PDF page worker panicked".to_owned());
            }
        }
        if let Some(message) = worker_error.or(receive_error) {
            return Err(PdfPartitionError::PageWorkerFailed(message));
        }
        ordered
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| {
                    PdfPartitionError::PageWorkerFailed(
                        "a PDF page worker returned no result".to_owned(),
                    )
                })?
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    let output = page_results.drain(..).flatten().collect();
    hires_timing(format!("total ms={}", started.elapsed().as_millis()));
    drop(input_temp);
    Ok(output)
}

#[cfg(feature = "layout-onnx")]
fn hires_timing(message: String) {
    if std::env::var_os("UNSTRUCTURED_HI_RES_TIMING").is_some() {
        eprintln!("hires_timing {message}");
    }
}

#[cfg(feature = "layout-onnx")]
fn hi_res_worker_config(page_count: usize) -> (usize, usize) {
    let available_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let requested_workers = std::env::var("UNSTRUCTURED_HI_RES_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0);
    let default_workers = page_count.min(available_threads).clamp(1, 3);
    let worker_count = requested_workers
        .unwrap_or(default_workers)
        .min(page_count.max(1))
        .min(available_threads.max(1));
    let intra_threads = available_threads.div_ceil(worker_count).max(1);
    (worker_count, intra_threads)
}

#[cfg(feature = "layout-onnx")]
struct HiResPdfPageContext<'a, 'b> {
    render_context: &'a PdfRenderContext<'b>,
    native_pages: Option<&'a [String]>,
    link_annotations: &'a [Vec<PdfLinkAnnotation>],
    form_widgets: &'a [FormWidget],
    form_fields: &'a [FormField],
    image_scratch: Option<&'a Path>,
}

#[cfg(feature = "layout-onnx")]
fn process_hires_pdf_page(
    page_index: usize,
    context: &HiResPdfPageContext<'_, '_>,
    detector: &mut crate::partition::layout::LayoutDetector,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, PdfPartitionError> {
    let started = Instant::now();
    let render_context = context.render_context;
    let page_number = render_context
        .options
        .starting_page_number
        .saturating_add(u32::try_from(page_index).unwrap_or(u32::MAX));
    let page_index = page_index + 1;
    let (layout_elements, pixel_size) = pdf_page_layout_elements(
        render_context,
        page_index,
        page_number,
        detector,
        ocr_session,
        false,
    )?;
    hires_timing(format!(
        "page={page_index} layout_and_ocr ms={}",
        started.elapsed().as_millis()
    ));
    let native_elements = context
        .native_pages
        .and_then(|pages| pages.get(page_index - 1))
        .filter(|page| !page.trim().is_empty())
        .map(|page| {
            elements_from_pdf_page(
                render_context.pdf_path,
                page_index,
                page,
                page_number,
                render_context.options,
                context
                    .link_annotations
                    .get(page_index - 1)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
            )
        })
        .unwrap_or_default();
    let mut output = if native_elements.is_empty() {
        layout_elements
    } else {
        merge_native_and_layout(native_elements, layout_elements, pixel_size)
    };
    if render_context.options.extract_forms {
        let visual_forms = crate::partition::forms::elements_from_visual_form_pairs(
            &output,
            page_number,
            render_context.options.form_extraction_skip_tables,
        );
        output.extend(visual_forms);
    }
    output.extend(
        context
            .form_widgets
            .iter()
            .filter(|widget| widget.page_index == page_index - 1)
            .flat_map(|widget| elements_from_form_widget(widget, page_number)),
    );
    extend_acroform_page(
        &mut output,
        context.form_fields,
        page_index - 1,
        page_number,
    );
    if let Some(image_scratch) = context.image_scratch {
        let mut images = extract_page_embedded_images(
            render_context.pdf_path,
            image_scratch,
            page_index,
            page_number,
            render_context.options,
        )?;
        prepare_embedded_images_for_page(&mut output, 0, &mut images);
        output.extend(images);
    }
    append_page_break(&mut output, render_context.options);
    hires_timing(format!(
        "page={page_index} total ms={}",
        started.elapsed().as_millis()
    ));
    Ok(output)
}

#[cfg(feature = "layout-onnx")]
fn pdf_page_layout_elements(
    render_context: &PdfRenderContext<'_>,
    page_index: usize,
    page_number: u32,
    detector: &mut crate::partition::layout::LayoutDetector,
    ocr_session: &mut OcrsSession,
    structural_only: bool,
) -> Result<(Vec<Element>, (u32, u32)), PdfPartitionError> {
    let started = Instant::now();
    let image_path = render_pdf_page(render_context, page_index)?;
    hires_timing(format!(
        "page={page_index} render ms={}",
        started.elapsed().as_millis()
    ));
    let page_scratch_dir = render_context
        .render_dir
        .join(format!("hires-page-{page_index}"));
    std::fs::create_dir_all(&page_scratch_dir).map_err(PdfPartitionError::Io)?;
    let page_image =
        image::open(&image_path).map_err(|error| PdfPartitionError::Layout(error.to_string()))?;
    let pixel_size = (page_image.width(), page_image.height());
    let table_extraction_requested = render_context.options.infer_table_structure
        || render_context.options.extract_table_as_cells
        || render_context
            .options
            .extract_image_block_types
            .contains(&ElementType::Table);
    // Selectable PDFs already contain the original table text and word boxes;
    // use those whenever table structure is requested, including HiRes. Scanned
    // pages have no Poppler word boxes and fall back to regional OCR below.
    let native_words = table_extraction_requested.then(|| {
        extract_pdf_page_word_boxes(
            render_context.pdf_path,
            page_index,
            pixel_size,
            render_context.options,
        )
    });
    let native_words = native_words.flatten();
    let (elements, page_ocr) = std::thread::scope(|scope| {
        let ocr_task = (!structural_only).then(|| {
            scope.spawn(|| {
                let started = Instant::now();
                let result = ocr_pdf_page(render_context, page_index, page_number, ocr_session);
                hires_timing(format!(
                    "page={page_index} whole_page_ocr ms={}",
                    started.elapsed().as_millis()
                ));
                result
            })
        });
        let layout_started = Instant::now();
        let elements =
            crate::partition::layout::partition_layout_image_filtered(
                &page_image,
                detector,
                &ImageOptions {
                    engine: render_context.options.ocr_engine,
                    languages: render_context.options.ocr_languages.clone(),
                    document_languages: render_context.options.document_languages.clone(),
                    metadata_last_modified: render_context.options.metadata_last_modified.clone(),
                    starting_page_number: 1,
                    include_page_breaks: false,
                    extract_forms: false,
                    form_extraction_skip_tables: true,
                    executable: render_context.options.ocr_executable.clone(),
                    ocrs_detection_model: render_context.options.ocrs_detection_model.clone(),
                    ocrs_recognition_model: render_context.options.ocrs_recognition_model.clone(),
                },
                &page_scratch_dir,
                "application/pdf",
                Some(page_number),
                crate::partition::layout::LayoutFilter {
                    structural_only,
                    include_tables: render_context.options.infer_table_structure
                        || render_context.options.extract_table_as_cells
                        || render_context
                            .options
                            .extract_image_block_types
                            .contains(&ElementType::Table),
                    include_pictures: render_context.options.extract_layout_pictures
                        || render_context
                            .options
                            .extract_layout_picture_output_dir
                            .is_some()
                        || render_context.options.extract_image_block_types.iter().any(
                            |category| {
                                matches!(category, ElementType::Picture | ElementType::Image)
                            },
                        ),
                    native_words: native_words.as_deref(),
                    supplement_with_full_page_ocr: !structural_only,
                },
            )
            .map_err(|error| PdfPartitionError::Layout(error.to_string()));
        hires_timing(format!(
            "page={page_index} layout_regions ms={}",
            layout_started.elapsed().as_millis()
        ));
        let page_ocr = match ocr_task {
            Some(task) => Some(task.join().map_err(|_| {
                PdfPartitionError::PageWorkerFailed("a PDF OCR worker panicked".to_owned())
            })??),
            None => None,
        };
        Ok::<_, PdfPartitionError>((elements?, page_ocr))
    })?;
    let mut elements = match page_ocr {
        Some(page_ocr) => merge_native_and_layout(page_ocr, elements, pixel_size),
        None => elements,
    };
    if !render_context.options.extract_embedded_images
        && let Some(mut embedded_regions) = extract_placed_image_regions_with_pdftohtml(
            render_context.pdf_path,
            render_context.render_dir,
            page_index,
            render_context.options,
        )
    {
        prepare_embedded_images_for_page(&mut elements, 0, &mut embedded_regions);
    }
    Ok((elements, pixel_size))
}

#[cfg(feature = "layout-onnx")]
pub(crate) fn merge_native_and_layout(
    mut native_elements: Vec<Element>,
    layout_elements: Vec<Element>,
    pixel_size: (u32, u32),
) -> Vec<Element> {
    let pixel_system = CoordinateSystem::pixel(pixel_size.0, pixel_size.1);
    let table_bounds = layout_elements
        .iter()
        .filter(|element| element.kind() == ElementType::Table)
        .filter_map(|element| element_pixel_bounds(element, pixel_system))
        .collect::<Vec<_>>();
    let mut retained_native = vec![true; native_elements.len()];
    let mut best_layout_match = vec![None::<(usize, f64, bool)>; native_elements.len()];
    let mut matched_layout = vec![false; layout_elements.len()];
    let subregion_threshold = layout_subregion_threshold();
    let same_region_threshold = layout_same_region_threshold();
    for (native_index, native) in native_elements.iter().enumerate() {
        let Some(native_bounds) = element_pixel_bounds(native, pixel_system) else {
            continue;
        };
        if table_bounds
            .iter()
            .any(|table| bounds_is_almost_subregion(native_bounds, *table, subregion_threshold))
        {
            retained_native[native_index] = false;
            continue;
        }
        for (layout_index, layout) in layout_elements.iter().enumerate() {
            if layout.kind() == ElementType::Table {
                continue;
            }
            let Some(layout_bounds) = element_pixel_bounds(layout, pixel_system) else {
                continue;
            };
            let overlap = bounds_overlap_fraction(native_bounds, layout_bounds);
            let same_region =
                bounds_are_same_region(native_bounds, layout_bounds, same_region_threshold);
            let native_is_subregion =
                bounds_is_almost_subregion(native_bounds, layout_bounds, subregion_threshold);
            let layout_is_subregion =
                bounds_is_almost_subregion(layout_bounds, native_bounds, subregion_threshold);
            if native_is_subregion || layout_is_subregion || same_region {
                matched_layout[layout_index] = true;
                let inferred_category_wins =
                    same_region || native_is_subregion && layout.kind() != ElementType::Picture;
                if !inferred_category_wins {
                    continue;
                }
                if best_layout_match[native_index]
                    .is_none_or(|(_, current_overlap, _)| overlap > current_overlap)
                {
                    best_layout_match[native_index] = Some((layout_index, overlap, same_region));
                }
            }
        }
    }
    for (native_index, best_match) in best_layout_match.into_iter().enumerate() {
        let Some((layout_index, _, same_region)) = best_match else {
            continue;
        };
        if !retained_native[native_index] {
            continue;
        }
        let layout = &layout_elements[layout_index];
        let native = &mut native_elements[native_index];
        native.set_kind(layout.kind());
        if same_region {
            expand_element_bounds_to_union(native, layout, pixel_system);
        }
        let native_metadata = native.metadata_mut();
        let layout_metadata = layout.metadata();
        let _ = native_metadata.set_json("detection_origin", "\"yolox\"");
        for field in [
            "detection_class_prob",
            "languages",
            "image_base64",
            "image_mime_type",
            "image_path",
        ] {
            if let Some(value) = layout_metadata.get_json(field) {
                let _ = native_metadata.set_json(field, &value);
            }
        }
    }
    let mut elements = native_elements
        .into_iter()
        .zip(retained_native)
        .filter_map(|(element, keep)| keep.then_some(element))
        .collect::<Vec<_>>();
    for (index, layout) in layout_elements.into_iter().enumerate() {
        if matched_layout[index] {
            continue;
        }
        if !matches!(layout.kind(), ElementType::Table | ElementType::Picture)
            && element_pixel_bounds(&layout, pixel_system).is_some_and(|bounds| {
                table_bounds
                    .iter()
                    .any(|table| bounds_is_almost_subregion(bounds, *table, subregion_threshold))
            })
        {
            continue;
        }
        elements.push(layout);
    }
    order_elements_xy_cut(elements, pixel_system)
}

#[cfg(feature = "layout-onnx")]
fn element_pixel_bounds(element: &Element, pixel_system: CoordinateSystem) -> Option<[f64; 4]> {
    element_bounds_in_system(element, pixel_system)
}

fn element_bounds_in_system(
    element: &Element,
    target_system: CoordinateSystem,
) -> Option<[f64; 4]> {
    let CoordinatesMetadata::Present { points, system } =
        element.metadata().coordinates().ok()??
    else {
        return None;
    };
    let converted = points
        .iter()
        .map(|(x, y)| {
            system
                .convert_to(target_system, x.as_f64(), y.as_f64())
                .ok()
        })
        .collect::<Option<Vec<_>>>()?;
    let left = converted
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::INFINITY, f64::min);
    let top = converted
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::INFINITY, f64::min);
    let right = converted
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::NEG_INFINITY, f64::max);
    let bottom = converted
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    (left.is_finite() && top.is_finite() && right.is_finite() && bottom.is_finite())
        .then_some([left, top, right, bottom])
}

fn prepare_embedded_images_for_page(
    elements: &mut Vec<Element>,
    page_start: usize,
    embedded_images: &mut Vec<Element>,
) {
    embedded_images.retain(|element| {
        let Some(CoordinatesMetadata::Present { system, .. }) =
            element.metadata().coordinates().ok().flatten()
        else {
            return true;
        };
        let Some(bounds) = element_bounds_in_system(element, system) else {
            return true;
        };
        let (width, height) = system.size();
        bounds_iou(bounds, [0.0, 0.0, width, height]) <= 0.99
    });
    #[cfg(feature = "layout-onnx")]
    suppress_duplicate_layout_images(elements, page_start, embedded_images);
    #[cfg(not(feature = "layout-onnx"))]
    let _ = (elements, page_start);
}

#[cfg(feature = "layout-onnx")]
fn suppress_duplicate_layout_images(
    elements: &mut Vec<Element>,
    page_start: usize,
    embedded_images: &[Element],
) {
    let same_region_threshold = layout_same_region_threshold();
    let embedded_regions = embedded_images
        .iter()
        .filter_map(|element| {
            let CoordinatesMetadata::Present { system, .. } =
                element.metadata().coordinates().ok()??
            else {
                return None;
            };
            let bounds = element_bounds_in_system(element, system)?;
            Some((bounds, system))
        })
        .collect::<Vec<_>>();
    if embedded_regions.is_empty() {
        return;
    }

    let mut page_elements = elements.split_off(page_start);
    page_elements.retain(|element| {
        if element.metadata().get_json("detection_origin").as_deref() != Some("\"yolox\"")
            || !matches!(
                element.metadata().coordinates().ok().flatten(),
                Some(CoordinatesMetadata::Present {
                    system: CoordinateSystem::Pixel { .. },
                    ..
                })
            )
        {
            return true;
        }
        !embedded_regions.iter().any(|(embedded_bounds, system)| {
            element_bounds_in_system(element, *system)
                .is_some_and(|bounds| bounds_iou(bounds, *embedded_bounds) > same_region_threshold)
        })
    });
    elements.extend(page_elements);
}

#[cfg(feature = "layout-onnx")]
fn expand_element_bounds_to_union(
    element: &mut Element,
    layout: &Element,
    pixel_system: CoordinateSystem,
) {
    let Ok(Some(CoordinatesMetadata::Present {
        points: native_points,
        system,
    })) = element.metadata().coordinates()
    else {
        return;
    };
    let Some(layout_bounds) = element_pixel_bounds(layout, pixel_system) else {
        return;
    };
    let Some(layout_points) = [
        (layout_bounds[0], layout_bounds[1]),
        (layout_bounds[2], layout_bounds[1]),
        (layout_bounds[2], layout_bounds[3]),
        (layout_bounds[0], layout_bounds[3]),
    ]
    .into_iter()
    .map(|(x, y)| pixel_system.convert_to(system, x, y).ok())
    .collect::<Option<Vec<_>>>() else {
        return;
    };
    let mut left = f64::INFINITY;
    let mut top = f64::INFINITY;
    let mut right = f64::NEG_INFINITY;
    let mut bottom = f64::NEG_INFINITY;
    for (x, y) in native_points
        .iter()
        .map(|(x, y)| (x.as_f64(), y.as_f64()))
        .chain(layout_points)
    {
        left = left.min(x);
        top = top.min(y);
        right = right.max(x);
        bottom = bottom.max(y);
    }
    if [left, top, right, bottom].into_iter().all(f64::is_finite) {
        element.set_coordinates(CoordinatesMetadata::Present {
            points: vec![
                (Dimension::from(left), Dimension::from(top)),
                (Dimension::from(left), Dimension::from(bottom)),
                (Dimension::from(right), Dimension::from(bottom)),
                (Dimension::from(right), Dimension::from(top)),
            ],
            system,
        });
    }
}

#[cfg(feature = "layout-onnx")]
fn layout_subregion_threshold() -> f64 {
    std::env::var("LAYOUT_SUBREGION_THRESHOLD")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|threshold| threshold.is_finite() && (0.0..=1.0).contains(threshold))
        .unwrap_or(0.75)
}

#[cfg(feature = "layout-onnx")]
fn layout_same_region_threshold() -> f64 {
    std::env::var("LAYOUT_SAME_REGION_THRESHOLD")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|threshold| threshold.is_finite() && (0.0..=1.0).contains(threshold))
        .unwrap_or(0.75)
}

#[cfg(feature = "layout-onnx")]
fn bounds_is_almost_subregion(inner: [f64; 4], outer: [f64; 4], threshold: f64) -> bool {
    let inner_area = inclusive_bounds_area(inner);
    let outer_area = inclusive_bounds_area(outer);
    inner_area <= outer_area && bounds_overlap_fraction(inner, outer) > threshold
}

#[cfg(feature = "layout-onnx")]
fn bounds_are_same_region(left: [f64; 4], right: [f64; 4], threshold: f64) -> bool {
    bounds_iou(left, right) > threshold
}

fn bounds_iou(left: [f64; 4], right: [f64; 4]) -> f64 {
    let intersection = inclusive_bounds_area([
        left[0].max(right[0]),
        left[1].max(right[1]),
        left[2].min(right[2]),
        left[3].min(right[3]),
    ]);
    let union = inclusive_bounds_area(left) + inclusive_bounds_area(right) - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

#[cfg(feature = "layout-onnx")]
fn bounds_overlap_fraction(left: [f64; 4], right: [f64; 4]) -> f64 {
    let intersection = [
        left[0].max(right[0]),
        left[1].max(right[1]),
        left[2].min(right[2]),
        left[3].min(right[3]),
    ];
    inclusive_bounds_area(intersection) / inclusive_bounds_area(left)
}

fn inclusive_bounds_area(bounds: [f64; 4]) -> f64 {
    (bounds[2] - bounds[0] + 1.0).max(0.0) * (bounds[3] - bounds[1] + 1.0).max(0.0)
}

#[cfg(feature = "layout-onnx")]
pub(crate) fn order_elements_xy_cut(
    elements: Vec<Element>,
    pixel_system: CoordinateSystem,
) -> Vec<Element> {
    let Some(boxes) = elements
        .iter()
        .map(|element| element_pixel_bounds(element, pixel_system))
        .collect::<Option<Vec<_>>>()
    else {
        return elements;
    };
    if boxes
        .iter()
        .flatten()
        .any(|coordinate| !coordinate.is_finite() || *coordinate < 0.0)
    {
        return elements;
    }
    // Python's document_to_element_list performs a stable basic (top, left)
    // sort before its final XY-Cut pass. Preserve that deterministic input
    // order because overlapping/equal-start boxes can otherwise inherit the
    // detector or OCR emission order.
    let mut element_boxes = elements.into_iter().zip(boxes).collect::<Vec<_>>();
    element_boxes.sort_by(|left, right| {
        left.1[1]
            .total_cmp(&right.1[1])
            .then_with(|| left.1[0].total_cmp(&right.1[0]))
    });
    let (elements, boxes): (Vec<_>, Vec<_>) = element_boxes.into_iter().unzip();
    let shrink_factor = std::env::var("UNSTRUCTURED_XY_CUT_BBOX_SHRINK_FACTOR")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite())
        .unwrap_or(0.9);
    let boxes = boxes
        .into_iter()
        .map(|[left, top, right, bottom]| {
            let left = left.trunc() as i64;
            let top = top.trunc() as i64;
            let right = right.trunc() as i64;
            let bottom = bottom.trunc() as i64;
            let right = (left as f64 + (right - left) as f64 * shrink_factor).trunc() as i64;
            let bottom = (top as f64 + (bottom - top) as f64 * shrink_factor).trunc() as i64;
            [left, top, right.max(left + 1), bottom.max(top + 1)]
        })
        .collect::<Vec<_>>();
    let mut indices = Vec::with_capacity(elements.len());
    let all_indices = (0..elements.len()).collect::<Vec<_>>();
    let primary_direction =
        std::env::var("UNSTRUCTURED_XY_CUT_PRIMARY_DIRECTION").unwrap_or_else(|_| "x".to_owned());
    let sort = if primary_direction == "x" {
        xy_cut_swapped
    } else {
        xy_cut
    };
    sort(&all_indices, &boxes, &mut indices);
    if indices.len() != elements.len() {
        return elements;
    }
    let mut slots = elements.into_iter().map(Some).collect::<Vec<_>>();
    indices
        .into_iter()
        .filter_map(|index| slots[index].take())
        .collect()
}

#[cfg(feature = "layout-onnx")]
fn xy_cut_swapped(indices: &[usize], boxes: &[[i64; 4]], output: &mut Vec<usize>) {
    if indices.len() <= 1 {
        output.extend_from_slice(indices);
        return;
    }
    for (left, right) in projection_groups(indices, boxes, 0) {
        let mut x_group = indices
            .iter()
            .copied()
            .filter(|&index| boxes[index][0] >= left && boxes[index][0] < right)
            .collect::<Vec<_>>();
        x_group.sort_by_key(|&index| boxes[index][0]);
        let y_groups = projection_groups(&x_group, boxes, 1);
        if y_groups.len() == 1 {
            x_group.sort_by_key(|&index| boxes[index][1]);
            output.extend(x_group);
            continue;
        }
        for (top, bottom) in y_groups {
            let y_group = x_group
                .iter()
                .copied()
                .filter(|&index| boxes[index][1] >= top && boxes[index][1] < bottom)
                .collect::<Vec<_>>();
            xy_cut_swapped(&y_group, boxes, output);
        }
    }
}

#[cfg(feature = "layout-onnx")]
fn xy_cut(indices: &[usize], boxes: &[[i64; 4]], output: &mut Vec<usize>) {
    if indices.len() <= 1 {
        output.extend_from_slice(indices);
        return;
    }
    for (top, bottom) in projection_groups(indices, boxes, 1) {
        let mut y_group = indices
            .iter()
            .copied()
            .filter(|&index| boxes[index][1] >= top && boxes[index][1] < bottom)
            .collect::<Vec<_>>();
        y_group.sort_by_key(|&index| boxes[index][1]);
        let x_groups = projection_groups(&y_group, boxes, 0);
        if x_groups.len() == 1 {
            y_group.sort_by_key(|&index| boxes[index][0]);
            output.extend(y_group);
            continue;
        }
        for (left, right) in x_groups {
            let x_group = y_group
                .iter()
                .copied()
                .filter(|&index| boxes[index][0] >= left && boxes[index][0] < right)
                .collect::<Vec<_>>();
            xy_cut(&x_group, boxes, output);
        }
    }
}

#[cfg(feature = "layout-onnx")]
fn projection_groups(indices: &[usize], boxes: &[[i64; 4]], axis: usize) -> Vec<(i64, i64)> {
    let mut intervals = indices
        .iter()
        .map(|&index| (boxes[index][axis], boxes[index][axis + 2]))
        .filter(|(start, end)| end > start)
        .collect::<Vec<_>>();
    intervals.sort_unstable();
    let mut groups = Vec::<(i64, i64)>::new();
    for (start, end) in intervals {
        if let Some(last) = groups.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            groups.push((start, end));
        }
    }
    groups
}

fn check_pdf_render_size(
    page_number: usize,
    page_sizes: Option<&[Option<(f64, f64)>]>,
    options: &PdfOptions,
) -> Result<(), PdfPartitionError> {
    let maximum = options.max_render_pixels_per_page;
    if maximum <= 0 {
        return Ok(());
    }

    let (page_width, page_height) = page_sizes
        .and_then(|sizes| sizes.get(page_number.saturating_sub(1)))
        .copied()
        .flatten()
        .ok_or(PdfPartitionError::PdfPageSizeUnavailable)?;
    let scale = f64::from(options.render_dpi) / 72.0;
    let rendered_width = (page_width * scale).ceil();
    let rendered_height = (page_height * scale).ceil();
    if !rendered_width.is_finite() || !rendered_height.is_finite() {
        return Err(PdfPartitionError::PdfPageSizeUnavailable);
    }
    let pixel_count = (rendered_width as u128).saturating_mul(rendered_height as u128);
    if pixel_count > maximum as u128 {
        return Err(PdfPartitionError::RenderTooLarge {
            page_number,
            pixel_count,
            maximum,
        });
    }
    Ok(())
}

fn render_pdf_page(
    render_context: &PdfRenderContext<'_>,
    page_index: usize,
) -> Result<PathBuf, PdfPartitionError> {
    check_pdf_render_size(
        page_index,
        render_context.page_sizes,
        render_context.options,
    )?;
    if render_context.options.renderer == PdfRenderer::RasterRocket {
        #[cfg(feature = "pdf-rasterrocket")]
        {
            let path = render_context
                .render_dir
                .join(format!("page-{page_index}.pgm"));
            if path.is_file() {
                return Ok(path);
            }
            return Err(PdfPartitionError::RendererFailed(format!(
                "RasterRocket did not produce page {page_index}"
            )));
        }
        #[cfg(not(feature = "pdf-rasterrocket"))]
        return Err(PdfPartitionError::RasterRocketFeatureDisabled);
    }
    let prefix = render_context.render_dir.join(format!("page-{page_index}"));
    let rendered_path = prefix.with_extension("ppm");
    if rendered_path.is_file() {
        return Ok(rendered_path);
    }
    let mut command = Command::new(&render_context.options.renderer_executable);
    command
        .arg("-f")
        .arg(page_index.to_string())
        .arg("-l")
        .arg(page_index.to_string())
        .arg("-singlefile")
        .arg("-r")
        .arg(render_context.options.render_dpi.to_string());
    if let Some(password) = &render_context.options.password {
        command.arg("-upw").arg(password);
    }
    let result = command
        .arg(render_context.pdf_path)
        .arg(&prefix)
        .output()
        .map_err(PdfPartitionError::RendererUnavailable)?;
    if !result.status.success() {
        return Err(PdfPartitionError::RendererFailed(process_message(
            &result.status,
            &result.stderr,
        )));
    }
    Ok(rendered_path)
}

#[cfg(feature = "pdf-rasterrocket")]
fn rasterrocket_render_pdf(
    render_context: &PdfRenderContext<'_>,
    page_count: usize,
) -> Result<(), PdfPartitionError> {
    let mut raster_options =
        rasterrocket::RasterOptions::new(f32::from(render_context.options.render_dpi));
    raster_options.first_page = 1;
    raster_options.last_page = u32::try_from(page_count).map_err(|_| {
        PdfPartitionError::RendererFailed("PDF page count exceeds RasterRocket limits".to_owned())
    })?;
    if let Some(password) = &render_context.options.password {
        raster_options.decrypt_authorized = true;
        raster_options.password = Some(password.as_str().into());
    }

    for (page_number, result) in rasterrocket::raster_pdf(render_context.pdf_path, &raster_options)
    {
        let page = result.map_err(|error| {
            PdfPartitionError::RendererFailed(format!(
                "RasterRocket failed on page {page_number}: {error}"
            ))
        })?;
        check_pdf_render_size(
            page_number as usize,
            render_context.page_sizes,
            render_context.options,
        )?;
        let pixels = page.pixels.as_u8().ok_or_else(|| {
            PdfPartitionError::RendererFailed(format!(
                "RasterRocket returned a non-8-bit page {page_number}"
            ))
        })?;
        let output_path = render_context
            .render_dir
            .join(format!("page-{page_number}.pgm"));
        image::save_buffer_with_format(
            &output_path,
            pixels,
            page.width,
            page.height,
            image::ColorType::L8,
            image::ImageFormat::Pnm,
        )
        .map_err(|error| {
            PdfPartitionError::RendererFailed(format!(
                "could not write RasterRocket page {page_number}: {error}"
            ))
        })?;
    }
    Ok(())
}

fn elements_from_page_text(page: &str, page_number: u32) -> Vec<Element> {
    let text_options = TextOptions {
        detection_origin: None,
        preserve_lines: false,
        paragraph_grouper: None,
    };
    let mut elements = partition_text_with_options(page, &text_options);
    for element in &mut elements {
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filename", "null");
        let _ = metadata.set_json("file_directory", "null");
        let _ = metadata.set_json("last_modified", "null");
        let _ = metadata.set_json("filetype", "\"application/pdf\"");
        let _ = metadata.set_json("page_number", &page_number.to_string());
    }
    elements
}

fn elements_from_pdf_page(
    pdf_path: &Path,
    page_index: usize,
    page_text: &str,
    page_number: u32,
    options: &PdfOptions,
    annotations: &[PdfLinkAnnotation],
) -> Vec<Element> {
    if options.include_pdf_coordinates
        && let Some(elements) =
            extract_pdf_page_coordinates(pdf_path, page_index, page_number, options, annotations)
        && (!elements.is_empty() || page_text.trim().is_empty())
    {
        return elements;
    }
    elements_from_page_text(page_text, page_number)
}

fn extract_pdf_page_coordinates(
    pdf_path: &Path,
    page_index: usize,
    page_number: u32,
    options: &PdfOptions,
    annotations: &[PdfLinkAnnotation],
) -> Option<Vec<Element>> {
    let mut command = Command::new(&options.pdftotext_executable);
    command
        .arg("-bbox-layout")
        .arg("-f")
        .arg(page_index.to_string())
        .arg("-l")
        .arg(page_index.to_string());
    if let Some(password) = &options.password {
        command.arg("-upw").arg(password);
    }
    let result = command.arg(pdf_path).arg("-").output().ok()?;
    if !result.status.success() {
        return None;
    }

    let mut reader = Reader::from_reader(result.stdout.as_slice());
    reader.config_mut().trim_text(true);
    let mut buffer = Vec::new();
    let mut page_size = None;
    let mut blocks = Vec::<(String, [f64; 4], Vec<(String, [f64; 4])>)>::new();
    let mut block_lines = Vec::<(String, [f64; 4], Vec<(String, [f64; 4])>)>::new();
    let mut line_words = Vec::<String>::new();
    let mut line_word_bounds = Vec::<(String, [f64; 4])>::new();
    let mut line_bounds = None;
    let mut current_word: Option<(String, [f64; 4])> = None;
    loop {
        match reader.read_event_into(&mut buffer).ok()? {
            Event::Start(start) if start.name().as_ref() == "page" => {
                page_size = Some((
                    number_attribute(&start, b"width")?,
                    number_attribute(&start, b"height")?,
                ));
            }
            Event::Start(start) if start.name().as_ref() == "block" => {
                block_lines.clear();
            }
            Event::Start(start) if start.name().as_ref() == "line" => {
                line_words.clear();
                line_word_bounds.clear();
                line_bounds = None;
            }
            Event::Start(start) if start.name().as_ref() == "word" => {
                current_word = Some((
                    String::new(),
                    [
                        number_attribute(&start, b"xMin")?,
                        number_attribute(&start, b"yMin")?,
                        number_attribute(&start, b"xMax")?,
                        number_attribute(&start, b"yMax")?,
                    ],
                ));
            }
            Event::Text(text) if current_word.is_some() => {
                let decoded = text.xml_content(quick_xml::XmlVersion::Implicit1_0);
                let decoded = quick_xml::escape::unescape(&decoded)
                    .map(|value| value.into_owned())
                    .unwrap_or_else(|_| decoded.into_owned());
                if let Some((word, _)) = &mut current_word {
                    word.push_str(&decoded);
                }
            }
            Event::End(end) if end.name().as_ref() == "word" => {
                if let Some((word, bounds)) = current_word.take()
                    && !word.trim().is_empty()
                {
                    line_bounds = Some(union_bounds(line_bounds, bounds));
                    line_words.push(word.clone());
                    line_word_bounds.push((word, bounds));
                }
            }
            Event::End(end) if end.name().as_ref() == "line" => {
                if let (Some(bounds), false) = (line_bounds, line_words.is_empty()) {
                    block_lines.push((line_words.join(" "), bounds, line_word_bounds.clone()));
                }
            }
            Event::End(end) if end.name().as_ref() == "block" => {
                if !block_lines.is_empty() {
                    let bounds = block_lines
                        .iter()
                        .fold(None, |bounds, (_, line_bounds, _)| {
                            Some(union_bounds(bounds, *line_bounds))
                        })?;
                    let text = block_lines
                        .iter()
                        .map(|(line, _, _)| line.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    let words = block_lines
                        .iter()
                        .flat_map(|(_, _, words)| words.iter().cloned())
                        .collect();
                    blocks.push((text, bounds, words));
                }
            }
            Event::Eof => break,
            _ => {}
        }
        buffer.clear();
    }
    let (page_width, page_height) = page_size?;
    let coordinate_system =
        CoordinateSystem::with_orientation(page_width, page_height, Orientation::Screen);
    let language_codes = options
        .document_languages
        .as_deref()
        .map(crate::partition::language::normalize_declared_languages)
        .unwrap_or_else(|| vec!["eng".to_owned()]);
    let languages = language_codes
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut elements = Vec::new();
    for (raw_text, [left, top, right, bottom], words) in blocks {
        let text = raw_text
            .replace(['\u{00a0}', '\n'], " ")
            .trim()
            .split(' ')
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        if text.is_empty() {
            continue;
        }
        let vertical_center = (top + bottom) / 2.0;
        let kind = if vertical_center / page_height < 0.07 {
            ElementType::Header
        } else if vertical_center / page_height > 0.93 {
            ElementType::Footer
        } else {
            crate::partition::text::classify_with_languages(&text, &languages)
        };
        let text = if kind == ElementType::ListItem {
            let cleaned = crate::partition::text::clean_bullet(&text);
            if cleaned.is_empty() {
                continue;
            }
            cleaned
        } else {
            text
        };
        let mut element = Element::new(kind, text.clone());
        if kind != ElementType::EmailAddress {
            element.set_coordinates(CoordinatesMetadata::Present {
                points: vec![
                    (left.into(), top.into()),
                    (left.into(), bottom.into()),
                    (right.into(), bottom.into()),
                    (right.into(), top.into()),
                ],
                system: coordinate_system,
            });
        }
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filetype", "\"application/pdf\"");
        let _ = metadata.set_json("page_number", &page_number.to_string());
        let _ = metadata.set_json("detection_origin", "\"pdfminer\"");
        let links = annotations
            .iter()
            .filter_map(|(url, bounds)| {
                map_pdf_link_to_words(*bounds, &words, [left, top, right, bottom], &text, url)
            })
            .collect::<Vec<_>>();
        if !links.is_empty() {
            let texts = links
                .iter()
                .map(|(text, _, _)| text.clone())
                .collect::<Vec<_>>();
            let urls = links
                .iter()
                .map(|(_, url, _)| url.clone())
                .collect::<Vec<_>>();
            let indexes = links.iter().map(|(_, _, index)| *index).collect::<Vec<_>>();
            let link_values = links
                .iter()
                .map(|(text, url, start_index)| {
                    serde_json::json!({
                        "text": text,
                        "url": url,
                        "start_index": start_index,
                    })
                })
                .collect::<Vec<_>>();
            let _ = metadata.set_json(
                "link_texts",
                &serde_json::to_string(&texts).unwrap_or_default(),
            );
            let _ = metadata.set_json(
                "link_urls",
                &serde_json::to_string(&urls).unwrap_or_default(),
            );
            let _ = metadata.set_json(
                "link_start_indexes",
                &serde_json::to_string(&indexes).unwrap_or_default(),
            );
            let _ = metadata.set_json(
                "links",
                &serde_json::to_string(&link_values).unwrap_or_default(),
            );
        }
        elements.push(element);
    }
    Some(combine_pdf_list_elements(elements))
}

type PdfLinkAnnotation = (String, [f64; 4]);

fn extract_pdf_link_annotations(
    bytes: &[u8],
    password: Option<&str>,
) -> Vec<Vec<PdfLinkAnnotation>> {
    let Some(document) = load_pdf_document(bytes, password) else {
        return Vec::new();
    };
    document
        .get_pages()
        .into_values()
        .map(|page_id| {
            let Some(geometry) = page_geometry(&document, page_id) else {
                return Vec::new();
            };
            document
                .get_page_annotations(page_id)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|annotation| {
                    if annotation
                        .get(b"Subtype")
                        .and_then(lopdf::Object::as_name)
                        .ok()
                        != Some(b"Link".as_slice())
                    {
                        return None;
                    }
                    let action = annotation.get_deref(b"A", &document).ok()?.as_dict().ok()?;
                    let destination =
                        match action.get(b"S").and_then(lopdf::Object::as_name).ok()? {
                            b"URI" => {
                                let uri = action.get_deref(b"URI", &document).ok()?;
                                lopdf::decode_text_string(uri).ok()?
                            }
                            b"GoTo" => {
                                let value = action.get_deref(b"D", &document).ok()?;
                                match document.dereference(value).ok()?.1 {
                                    lopdf::Object::String(_, _) => {
                                        lopdf::decode_text_string(value).ok()?
                                    }
                                    lopdf::Object::Name(name) => {
                                        String::from_utf8_lossy(name).into_owned()
                                    }
                                    _ => return None,
                                }
                            }
                            _ => return None,
                        };
                    let rect = annotation
                        .get_deref(b"Rect", &document)
                        .ok()?
                        .as_array()
                        .ok()?;
                    if rect.len() != 4 {
                        return None;
                    }
                    let values = rect
                        .iter()
                        .map(|value| pdf_number(&document, value))
                        .collect::<Option<Vec<_>>>()?;
                    let bounds =
                        geometry.to_screen_bounds([values[0], values[1], values[2], values[3]]);
                    (bounds.iter().all(|value| value.is_finite())).then_some((destination, bounds))
                })
                .collect()
        })
        .collect()
}

fn map_pdf_link_to_words(
    annotation: [f64; 4],
    words: &[(String, [f64; 4])],
    element_bounds: [f64; 4],
    element_text: &str,
    url: &str,
) -> Option<(String, String, i64)> {
    let area = (annotation[2] - annotation[0]).max(0.0) * (annotation[3] - annotation[1]).max(0.0);
    if area == 0.0 {
        return None;
    }
    let intersection = (element_bounds[2].min(annotation[2])
        - element_bounds[0].max(annotation[0]))
    .max(0.0)
        * (element_bounds[3].min(annotation[3]) - element_bounds[1].max(annotation[1])).max(0.0);
    if intersection / area <= 0.9 {
        return None;
    }
    if words.is_empty() {
        return Some((String::new(), url.to_owned(), -1));
    }
    let closest = |x: f64, y: f64, end: bool| {
        words
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let ax = if end { a.1[2] } else { a.1[0] };
                let ay = if end { a.1[3] } else { a.1[1] };
                let bx = if end { b.1[2] } else { b.1[0] };
                let by = if end { b.1[3] } else { b.1[1] };
                ((ax - x).powi(2) + (ay - y).powi(2))
                    .total_cmp(&((bx - x).powi(2) + (by - y).powi(2)))
            })
            .map(|(index, _)| index)
            .unwrap_or(0)
    };
    let start = closest(annotation[0], annotation[1], false);
    let end = closest(annotation[2], annotation[3], true).max(start);
    let text = words[start..=end]
        .iter()
        .map(|(word, _)| word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let mut search_from = 0;
    let mut start_byte = None;
    for (index, (word, _)) in words.iter().enumerate() {
        let Some(relative_index) = element_text[search_from..].find(word) else {
            continue;
        };
        let byte_index = search_from + relative_index;
        if index == start {
            start_byte = Some(byte_index);
            break;
        }
        search_from = byte_index + word.len();
    }
    let start_index = start_byte
        .map(|byte_index| element_text[..byte_index].chars().count() as i64)
        .unwrap_or(-1);
    Some((text, url.to_owned(), start_index))
}

fn combine_pdf_list_elements(mut elements: Vec<Element>) -> Vec<Element> {
    let mut combined = Vec::with_capacity(elements.len());
    let mut active_list_item = None::<(usize, [f64; 4], CoordinateSystem, String)>;

    for element in elements.drain(..) {
        let geometry = pdf_element_geometry(&element);
        if element.kind() == ElementType::ListItem {
            active_list_item = geometry.map(|(bounds, system)| {
                (combined.len(), bounds, system, element.text().to_owned())
            });
            combined.push(element);
            continue;
        }

        if let (
            Some((list_index, boundary, coordinate_system, initial_text)),
            Some((current_bounds, _)),
        ) = (&active_list_item, geometry)
        {
            let width = boundary[2] - boundary[0];
            let height = boundary[3] - boundary[1];
            let is_wrapped_list_text = current_bounds[0] > boundary[0] - 0.2 * width
                && current_bounds[2] < boundary[2] + 0.2 * width
                && current_bounds[0] >= boundary[0]
                && current_bounds[1] < boundary[3] + 0.3 * height
                && current_bounds[1] > boundary[1] - 0.3 * height;
            if is_wrapped_list_text {
                let list_item = &mut combined[*list_index];
                let original_bounds = pdf_element_bounds(list_item).unwrap_or(*boundary);
                let text = format!("{initial_text} {}", element.text());
                list_item.set_text(text);
                let left = original_bounds[0].min(current_bounds[0]);
                let top = original_bounds[1].min(current_bounds[1]);
                let right = original_bounds[2].max(current_bounds[2]);
                let bottom = original_bounds[3].max(current_bounds[3]);
                list_item.set_coordinates(CoordinatesMetadata::Present {
                    points: vec![
                        (left.into(), top.into()),
                        (left.into(), bottom.into()),
                        (right.into(), bottom.into()),
                        (right.into(), top.into()),
                    ],
                    system: *coordinate_system,
                });
                continue;
            }
        }
        combined.push(element);
    }
    combined.sort_by(
        |left, right| match (pdf_element_bounds(left), pdf_element_bounds(right)) {
            (Some(left), Some(right)) => left[1]
                .total_cmp(&right[1])
                .then_with(|| left[0].total_cmp(&right[0])),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        },
    );
    combined
}

fn pdf_element_bounds(element: &Element) -> Option<[f64; 4]> {
    pdf_element_geometry(element).map(|(bounds, _)| bounds)
}

fn pdf_element_geometry(element: &Element) -> Option<([f64; 4], CoordinateSystem)> {
    let CoordinatesMetadata::Present { points, system } =
        element.metadata().coordinates().ok()??
    else {
        return None;
    };
    if points.len() != 4 {
        return None;
    }
    let left = points
        .iter()
        .map(|(x, _)| x.as_f64())
        .fold(f64::INFINITY, f64::min);
    let top = points
        .iter()
        .map(|(_, y)| y.as_f64())
        .fold(f64::INFINITY, f64::min);
    let right = points
        .iter()
        .map(|(x, _)| x.as_f64())
        .fold(f64::NEG_INFINITY, f64::max);
    let bottom = points
        .iter()
        .map(|(_, y)| y.as_f64())
        .fold(f64::NEG_INFINITY, f64::max);
    (left.is_finite() && top.is_finite() && right.is_finite() && bottom.is_finite())
        .then_some(([left, top, right, bottom], system))
}

#[cfg(feature = "layout-onnx")]
fn extract_pdf_page_word_boxes(
    pdf_path: &Path,
    page_index: usize,
    pixel_size: (u32, u32),
    options: &PdfOptions,
) -> Option<Vec<crate::partition::layout::OcrWord>> {
    let mut command = Command::new(&options.pdftotext_executable);
    command
        .arg("-bbox-layout")
        .arg("-f")
        .arg(page_index.to_string())
        .arg("-l")
        .arg(page_index.to_string());
    if let Some(password) = &options.password {
        command.arg("-upw").arg(password);
    }
    let result = command.arg(pdf_path).arg("-").output().ok()?;
    if !result.status.success() {
        return None;
    }

    let mut reader = Reader::from_reader(result.stdout.as_slice());
    reader.config_mut().trim_text(true);
    let mut buffer = Vec::new();
    let mut page_size = None;
    let mut current_word: Option<(String, [f64; 4])> = None;
    let mut words = Vec::new();
    loop {
        match reader.read_event_into(&mut buffer).ok()? {
            Event::Start(start) if start.name().as_ref() == "page" => {
                page_size = Some((
                    number_attribute(&start, b"width")?,
                    number_attribute(&start, b"height")?,
                ));
            }
            Event::Start(start) if start.name().as_ref() == "word" => {
                current_word = Some((
                    String::new(),
                    [
                        number_attribute(&start, b"xMin")?,
                        number_attribute(&start, b"yMin")?,
                        number_attribute(&start, b"xMax")?,
                        number_attribute(&start, b"yMax")?,
                    ],
                ));
            }
            Event::Text(text) if current_word.is_some() => {
                let decoded = text.xml_content(quick_xml::XmlVersion::Implicit1_0);
                let decoded = quick_xml::escape::unescape(&decoded)
                    .map(|value| value.into_owned())
                    .unwrap_or_else(|_| decoded.into_owned());
                if let Some((word, _)) = &mut current_word {
                    word.push_str(&decoded);
                }
            }
            Event::End(end) if end.name().as_ref() == "word" => {
                if let Some((text, bounds)) = current_word.take()
                    && !text.trim().is_empty()
                {
                    words.push((text, bounds));
                }
            }
            Event::Eof => break,
            _ => {}
        }
        buffer.clear();
    }
    let (page_width, page_height) = page_size?;
    if page_width <= 0.0 || page_height <= 0.0 || pixel_size.0 == 0 || pixel_size.1 == 0 {
        return None;
    }
    let scale_x = f64::from(pixel_size.0) / page_width;
    let scale_y = f64::from(pixel_size.1) / page_height;
    Some(
        words
            .into_iter()
            .map(|(text, [left, top, right, bottom])| {
                let left = (left * scale_x).round() as i64;
                let top = (top * scale_y).round() as i64;
                let right = (right * scale_x).round() as i64;
                let bottom = (bottom * scale_y).round() as i64;
                crate::partition::layout::OcrWord {
                    left,
                    top,
                    width: right.saturating_sub(left).max(1),
                    height: bottom.saturating_sub(top).max(1),
                    text,
                }
            })
            .collect(),
    )
}

fn number_attribute(start: &quick_xml::events::BytesStart<'_>, key: &[u8]) -> Option<f64> {
    let key = std::str::from_utf8(key).ok()?;
    start
        .attributes()
        .with_checks(false)
        .filter_map(Result::ok)
        .find(|attribute| attribute.key.as_ref() == key)
        .and_then(|attribute| attribute.value.as_ref().parse::<f64>().ok())
}

fn union_bounds(left: Option<[f64; 4]>, right: [f64; 4]) -> [f64; 4] {
    let Some(left) = left else { return right };
    [
        left[0].min(right[0]),
        left[1].min(right[1]),
        left[2].max(right[2]),
        left[3].max(right[3]),
    ]
}

fn append_page_break(elements: &mut Vec<Element>, options: &PdfOptions) {
    if options.include_page_breaks {
        elements.push(Element::new(ElementType::PageBreak, ""));
    }
}

fn ocr_pdf_page(
    render_context: &PdfRenderContext<'_>,
    page_index: usize,
    page_number: u32,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, PdfPartitionError> {
    let image_path = render_pdf_page(render_context, page_index)?;
    let mut elements = partition_image_file_with_session(
        &image_path,
        &ImageOptions {
            engine: render_context.options.ocr_engine,
            languages: render_context.options.ocr_languages.clone(),
            document_languages: render_context.options.document_languages.clone(),
            metadata_last_modified: render_context.options.metadata_last_modified.clone(),
            starting_page_number: 1,
            include_page_breaks: false,
            extract_forms: false,
            form_extraction_skip_tables: true,
            executable: render_context.options.ocr_executable.clone(),
            ocrs_detection_model: render_context.options.ocrs_detection_model.clone(),
            ocrs_recognition_model: render_context.options.ocrs_recognition_model.clone(),
        },
        ocr_session,
    )
    .map_err(PdfPartitionError::Ocr)?;
    for element in &mut elements {
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filetype", "\"application/pdf\"");
        let _ = metadata.set_json("page_number", &page_number.to_string());
    }
    Ok(elements)
}

fn pdf_page_count(path: &Path, options: &PdfOptions) -> Result<usize, PdfPartitionError> {
    let mut command = Command::new(&options.pdfinfo_executable);
    if let Some(password) = &options.password {
        command.arg("-upw").arg(password);
    }
    let result = command
        .arg(path)
        .output()
        .map_err(PdfPartitionError::PdfInfoUnavailable)?;
    if !result.status.success() {
        return Err(PdfPartitionError::PdfInfoFailed(process_message(
            &result.status,
            &result.stderr,
        )));
    }
    let output = String::from_utf8_lossy(&result.stdout);
    let page_count = output
        .lines()
        .find_map(|line| {
            line.strip_prefix("Pages:")
                .and_then(|count| count.trim().parse::<usize>().ok())
        })
        .filter(|count| *count > 0)
        .ok_or(PdfPartitionError::InvalidPageCount)?;
    Ok(page_count)
}

fn pdf_page_sizes(
    path: &Path,
    page_count: usize,
    options: &PdfOptions,
) -> Result<Vec<Option<(f64, f64)>>, PdfPartitionError> {
    let mut command = Command::new(&options.pdfinfo_executable);
    command
        .arg("-box")
        .arg("-f")
        .arg("1")
        .arg("-l")
        .arg(page_count.to_string());
    if let Some(password) = &options.password {
        command.arg("-upw").arg(password);
    }
    let result = command
        .arg(path)
        .output()
        .map_err(PdfPartitionError::PdfInfoUnavailable)?;
    if !result.status.success() {
        return Err(PdfPartitionError::PdfInfoFailed(process_message(
            &result.status,
            &result.stderr,
        )));
    }

    let mut page_sizes = vec![None; page_count];
    for line in String::from_utf8_lossy(&result.stdout).lines() {
        let Some((page_label, dimensions)) = line.split_once("size:") else {
            continue;
        };
        let Some(page_number) = page_label
            .trim()
            .strip_prefix("Page")
            .and_then(|page| page.trim().parse::<usize>().ok())
            .filter(|page| (1..=page_count).contains(page))
        else {
            continue;
        };
        let mut fields = dimensions.split_whitespace();
        let Some(width) = fields.next().and_then(|value| value.parse::<f64>().ok()) else {
            continue;
        };
        if fields.next() != Some("x") {
            continue;
        }
        let Some(height) = fields.next().and_then(|value| value.parse::<f64>().ok()) else {
            continue;
        };
        if width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0 {
            page_sizes[page_number - 1] = Some((width, height));
        }
    }
    Ok(page_sizes)
}

struct PdfRenderContext<'a> {
    pdf_path: &'a Path,
    render_dir: &'a Path,
    page_sizes: Option<&'a [Option<(f64, f64)>]>,
    options: &'a PdfOptions,
}

fn process_message(status: &std::process::ExitStatus, stderr: &[u8]) -> String {
    let stderr = String::from_utf8_lossy(stderr).trim().to_owned();
    if stderr.is_empty() {
        format!("process exited with {status}")
    } else {
        stderr
    }
}

struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new() -> Result<Self, PdfPartitionError> {
        for _ in 0..4 {
            let path =
                std::env::temp_dir().join(format!("unstructured-rs-pdf-{}", uuid::Uuid::new_v4()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(PdfPartitionError::Io(error)),
            }
        }
        Err(PdfPartitionError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique temporary PDF directory",
        )))
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Read and partition a PDF file.
pub fn partition_pdf_file(
    path: impl AsRef<Path>,
    options: &PdfOptions,
) -> Result<Vec<Element>, PdfPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(PdfPartitionError::Io)?;
    let mut elements = partition_pdf_with_source(&bytes, Some(path), options)?;
    let modified = options
        .metadata_last_modified
        .as_ref()
        .filter(|value| !value.is_empty())
        .cloned()
        .or_else(|| {
            std::fs::metadata(path)
                .and_then(|metadata| metadata.modified())
                .ok()
                .map(|modified| {
                    chrono::DateTime::<chrono::Local>::from(modified)
                        .format("%Y-%m-%dT%H:%M:%S%z")
                        .to_string()
                })
        });
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        element.metadata_mut().set_filename(Some(path));
        if let Some(modified) = &modified
            && let Ok(value) = serde_json::to_string(modified)
        {
            let _ = element.metadata_mut().set_json("last_modified", &value);
        }
    }
    crate::partition::language::apply_document_language_metadata(
        &mut elements,
        options.document_languages.as_deref(),
    );
    Ok(elements)
}
