//! Optional YOLOX layout detection through ONNX Runtime.
//!
//! Enable the `layout-onnx` Cargo feature and configure `ORT_DYLIB_PATH` before
//! constructing a detector. The default `yolox_l0.05.onnx` model downloads on
//! first use unless a local model path is configured.

use crate::documents::coordinates::CoordinateSystem;
use crate::documents::elements::{CoordinatesMetadata, Element, ElementType};
use base64::Engine;
use image::{DynamicImage, imageops::FilterType};
use ort::{session::Session, value::Tensor};
use std::path::Path;

const INPUT_HEIGHT: usize = 1024;
const INPUT_WIDTH: usize = 768;
const CLASS_COUNT: usize = 11;
const LABELS: [ElementType; CLASS_COUNT] = [
    ElementType::Caption,
    ElementType::Footnote,
    ElementType::Formula,
    ElementType::ListItem,
    ElementType::PageFooter,
    ElementType::PageHeader,
    ElementType::Picture,
    ElementType::SectionHeader,
    ElementType::Table,
    ElementType::Text,
    ElementType::Title,
];

/// A single YOLOX layout prediction in page pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutDetection {
    /// Top-left and bottom-right coordinates `(x1, y1, x2, y2)`.
    pub bounds: [f32; 4],
    /// Upstream Unstructured category for this detection.
    pub category: ElementType,
    /// Model confidence after objectness and class confidence are combined.
    pub confidence: f32,
}

/// Configuration for the upstream Unstructured YOLOX ONNX model.
#[derive(Clone, Debug)]
pub struct LayoutOptions {
    /// Optional path to `yolox_l0.05.onnx` or a compatible 11-class YOLOX
    /// model. An empty path selects the pinned, automatically downloaded model.
    pub model_path: std::path::PathBuf,
    /// Optional local ONNX Table Transformer structure model. Used only when
    /// table HTML or cell extraction is requested and a table is detected; an
    /// absent path selects the pinned, automatically downloaded model.
    pub table_structure_model_path: Option<std::path::PathBuf>,
    /// Minimum objectness × class confidence retained after inference. Model
    /// paths containing `quantized` use the upstream fixed threshold of 0.07.
    pub score_threshold: f32,
    /// IoU threshold used by class-agnostic non-maximum suppression. Model
    /// paths containing `quantized` use the upstream fixed threshold of 0.0.
    pub nms_threshold: f32,
    /// Attach cropped PNG payloads to detected `Picture` elements.
    pub extract_picture_payloads: bool,
    /// Save detected picture crops as PNG files in this directory. When set,
    /// elements receive an `image_path` metadata field. Payload extraction takes
    /// precedence when both this and `extract_picture_payloads` are enabled.
    pub extract_picture_output_dir: Option<std::path::PathBuf>,
    /// YOLOX layout categories whose detected crops should be extracted as image
    /// blocks. `Image` and `Picture` select the same detected category.
    pub extract_image_block_types: Vec<ElementType>,
    /// Attach selected image-block crops as Base64 PNG payloads.
    pub extract_image_block_to_payload: bool,
    /// Directory for selected image-block crops when payload output is disabled.
    /// Defaults to `figures/`, matching the Python partitioner's convention.
    pub extract_image_block_output_dir: Option<std::path::PathBuf>,
    /// Include the inferred row and cell grid in `table_as_cells` metadata.
    pub extract_table_as_cells: bool,
    /// Emit reconstructed table HTML in `text_as_html` metadata.
    pub infer_table_structure: bool,
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            model_path: std::env::var_os("UNSTRUCTURED_LAYOUT_MODEL")
                .map(Into::into)
                .unwrap_or_default(),
            table_structure_model_path: std::env::var_os("UNSTRUCTURED_TABLE_MODEL")
                .map(Into::into),
            score_threshold: 0.25,
            nms_threshold: 0.1,
            extract_picture_payloads: false,
            extract_picture_output_dir: None,
            extract_image_block_types: Vec::new(),
            extract_image_block_to_payload: false,
            extract_image_block_output_dir: None,
            extract_table_as_cells: false,
            infer_table_structure: false,
        }
    }
}

/// Errors while initializing or running the optional ONNX layout model.
#[derive(Debug)]
pub enum LayoutError {
    MissingModelPath,
    InvalidImage(image::ImageError),
    InvalidCropDimensions,
    Runtime(ort::Error),
    RuntimeConfiguration(String),
    ModelDownload(String),
    InvalidModel(String),
    Ocr(crate::partition::image::ImagePartitionError),
    Io(std::io::Error),
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingModelPath => write!(
                f,
                "layout model path is missing; set UNSTRUCTURED_LAYOUT_MODEL or PdfOptions.layout_model_path"
            ),
            Self::InvalidImage(error) => write!(f, "could not decode layout image: {error}"),
            Self::InvalidCropDimensions => {
                f.write_str("configured image crop padding produced invalid dimensions")
            }
            Self::Runtime(error) => write!(f, "ONNX Runtime inference failed: {error}"),
            Self::RuntimeConfiguration(error) => {
                write!(f, "ONNX Runtime thread configuration failed: {error}")
            }
            Self::ModelDownload(error) => write!(f, "could not download layout model: {error}"),
            Self::InvalidModel(message) => write!(f, "incompatible ONNX model: {message}"),
            Self::Ocr(error) => write!(f, "layout-region OCR failed: {error}"),
            Self::Io(error) => write!(f, "could not read cropped layout image: {error}"),
        }
    }
}

impl std::error::Error for LayoutError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidImage(error) => Some(error),
            Self::Runtime(error) => Some(error),
            Self::Ocr(error) => Some(error),
            Self::Io(error) => Some(error),
            Self::MissingModelPath
            | Self::RuntimeConfiguration(_)
            | Self::ModelDownload(_)
            | Self::InvalidModel(_)
            | Self::InvalidCropDimensions => None,
        }
    }
}

/// Detect regions, OCR their crops, and construct ordered elements with pixel boxes.
pub fn partition_layout_image(
    image: &DynamicImage,
    detector: &mut LayoutDetector,
    ocr_options: &crate::partition::image::ImageOptions,
    scratch_dir: &Path,
    filetype: &str,
    page_number: Option<u32>,
) -> Result<Vec<Element>, LayoutError> {
    partition_layout_image_filtered(
        image,
        detector,
        ocr_options,
        scratch_dir,
        filetype,
        page_number,
        LayoutFilter::default(),
    )
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LayoutFilter<'a> {
    pub structural_only: bool,
    pub include_tables: bool,
    pub include_pictures: bool,
    pub native_words: Option<&'a [OcrWord]>,
    pub supplement_with_full_page_ocr: bool,
}

pub(crate) fn partition_layout_image_filtered(
    image: &DynamicImage,
    detector: &mut LayoutDetector,
    ocr_options: &crate::partition::image::ImageOptions,
    scratch_dir: &Path,
    filetype: &str,
    page_number: Option<u32>,
    filter: LayoutFilter<'_>,
) -> Result<Vec<Element>, LayoutError> {
    let detections = detector.detect(image)?;
    let needs_ocrs = detections.iter().any(|detection| {
        let table_crop_padding = if detection.category == ElementType::Table {
            crop_padding_from_environment("TABLE_IMAGE_CROP_PAD")
        } else {
            0
        };
        let included_by_filter = !filter.structural_only
            || (detection.category == ElementType::Table
                && (filter.include_tables
                    || detector.extracts_image_block_category(ElementType::Table)))
            || (detection.category == ElementType::Picture
                && (filter.include_pictures
                    || detector.extracts_image_block_category(ElementType::Picture)))
            || detector.extracts_image_block_category(detection.category);
        included_by_filter
            && !(filter.supplement_with_full_page_ocr && detection.category != ElementType::Table)
            && !(filter.structural_only && detection.category == ElementType::Picture)
            && !(detection.category == ElementType::Table
                && native_words_from_bounds(
                    detection.bounds,
                    table_crop_padding,
                    filter.native_words,
                )
                .is_some())
    });
    #[cfg(feature = "ocr-ocrs")]
    if matches!(
        ocr_options.engine,
        crate::partition::image::OcrEngine::Ocrs | crate::partition::image::OcrEngine::Paddle
    ) && needs_ocrs
    {
        let requested_paths = ocr_options
            .ocrs_detection_model
            .clone()
            .zip(ocr_options.ocrs_recognition_model.clone());
        if detector.ocr_engine.is_none() || detector.ocr_model_paths != requested_paths {
            detector.ocr_engine = Some(
                crate::partition::image::OcrsEngine::load(ocr_options).map_err(LayoutError::Ocr)?,
            );
            detector.ocr_model_paths = requested_paths;
        }
    }
    #[cfg(not(feature = "ocr-ocrs"))]
    if matches!(
        ocr_options.engine,
        crate::partition::image::OcrEngine::Ocrs | crate::partition::image::OcrEngine::Paddle
    ) && needs_ocrs
    {
        return Err(LayoutError::Ocr(
            crate::partition::image::ImagePartitionError::OcrsFeatureDisabled,
        ));
    }
    let (page_width, page_height) = (image.width(), image.height());
    let mut elements = Vec::new();
    let mut figure_number = 0usize;
    let mut table_number = 0usize;
    let horizontal_padding =
        crop_padding_from_environment("EXTRACT_IMAGE_BLOCK_CROP_HORIZONTAL_PAD");
    let vertical_padding = crop_padding_from_environment("EXTRACT_IMAGE_BLOCK_CROP_VERTICAL_PAD");
    let image_crop_padding = crop_padding_from_environment("IMAGE_CROP_PAD");
    for (index, detection) in detections.into_iter().enumerate() {
        if filter.structural_only
            && !(detection.category == ElementType::Table
                && (filter.include_tables
                    || detector.extracts_image_block_category(ElementType::Table))
                || detection.category == ElementType::Picture
                    && (filter.include_pictures
                        || detector.extracts_image_block_category(ElementType::Picture))
                || detector.extracts_image_block_category(detection.category))
        {
            continue;
        }
        let left = detection.bounds[0].floor().max(0.0) as u32;
        let top = detection.bounds[1].floor().max(0.0) as u32;
        let right = detection.bounds[2].ceil().max(0.0).min(page_width as f32) as u32;
        let bottom = detection.bounds[3].ceil().max(0.0).min(page_height as f32) as u32;
        if right <= left || bottom <= top {
            continue;
        }
        let is_table = detection.category == ElementType::Table;
        let table_crop_padding = if is_table {
            crop_padding_from_environment("TABLE_IMAGE_CROP_PAD")
        } else {
            0
        };
        let crop = if is_table {
            crop_with_padding(
                image,
                detection.bounds,
                table_crop_padding,
                table_crop_padding,
            )?
            .ok_or(LayoutError::InvalidCropDimensions)?
        } else {
            crop_with_padding(
                image,
                detection.bounds,
                image_crop_padding,
                image_crop_padding,
            )?
            .ok_or(LayoutError::InvalidCropDimensions)?
        };
        let crop_path = scratch_dir.join(format!("layout-region-{index}.png"));
        crop.save(&crop_path).map_err(LayoutError::InvalidImage)?;
        let use_tesseract = ocr_options.engine == crate::partition::image::OcrEngine::Tesseract;
        let native_table_words = is_table
            .then(|| {
                native_words_from_bounds(detection.bounds, table_crop_padding, filter.native_words)
            })
            .flatten();
        let has_native_table_words = native_table_words.is_some();
        #[cfg(feature = "ocr-ocrs")]
        let mut ocrs_table_words = Vec::new();
        let mut hocr_zoom = 1.0;
        let stdout = if filter.supplement_with_full_page_ocr && !is_table
            || filter.structural_only && detection.category == ElementType::Picture
            || native_table_words.is_some()
        {
            String::new()
        } else if use_tesseract {
            let (hocr, zoom) = tesseract_region_output(ocr_options, &crop_path)?;
            hocr_zoom = zoom;
            hocr
        } else {
            #[cfg(feature = "ocr-ocrs")]
            {
                let engine = detector.ocr_engine.as_ref().ok_or_else(|| {
                    LayoutError::Ocr(
                        crate::partition::image::ImagePartitionError::OcrsModelsRequired,
                    )
                })?;
                let lines = engine.recognize(&crop).map_err(LayoutError::Ocr)?;
                if is_table {
                    ocrs_table_words = lines
                        .iter()
                        .flat_map(|line| line.words.iter())
                        .filter(|word| !word.text.trim().is_empty())
                        .map(|word| OcrWord {
                            left: word.left,
                            top: word.top,
                            width: word.right.saturating_sub(word.left),
                            height: word.bottom.saturating_sub(word.top),
                            text: word.text.clone(),
                        })
                        .collect();
                }
                lines
                    .into_iter()
                    .map(|line| line.text)
                    .collect::<Vec<_>>()
                    .join("\n")
            }
            #[cfg(not(feature = "ocr-ocrs"))]
            {
                return Err(LayoutError::Ocr(
                    crate::partition::image::ImagePartitionError::OcrsFeatureDisabled,
                ));
            }
        };
        let table_words = if let Some(words) = native_table_words {
            words
        } else if is_table {
            if use_tesseract {
                words_from_hocr(&stdout, hocr_zoom)?
            } else {
                #[cfg(feature = "ocr-ocrs")]
                {
                    ocrs_table_words
                }
                #[cfg(not(feature = "ocr-ocrs"))]
                {
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        let table = if is_table {
            if detector.infers_table_structure() {
                Some(
                    detector
                        .infer_table_structure(&crop, &table_words)?
                        .unwrap_or_else(|| TableOcr {
                            html: String::new(),
                            cells: Vec::new(),
                            method: "tatr",
                        }),
                )
            } else {
                table_from_words(table_words.clone())
            }
        } else {
            None
        };
        let block_selected = detector.extracts_image_block_type(detection.category);
        let fallback_text = if is_table && use_tesseract {
            if table_words.is_empty() {
                text_from_hocr_lines(&stdout)?
            } else {
                table_text_from_words(&table_words)
            }
        } else if is_table && has_native_table_words {
            table_text_from_words(&table_words)
        } else if use_tesseract {
            text_from_hocr_lines(&stdout)?
        } else {
            stdout
        };
        let text = fallback_text.trim().to_owned();
        if text.is_empty()
            && detection.category != ElementType::Picture
            && !block_selected
            && table.is_none()
            && !filter.supplement_with_full_page_ocr
        {
            continue;
        }
        let mut element = Element::new(detection.category, text);
        element.set_coordinates(CoordinatesMetadata::Present {
            points: vec![
                (left.into(), top.into()),
                (left.into(), bottom.into()),
                (right.into(), bottom.into()),
                (right.into(), top.into()),
            ],
            system: CoordinateSystem::pixel(page_width, page_height),
        });
        let metadata = element.metadata_mut();
        if let Ok(value) = serde_json::to_string(filetype) {
            let _ = metadata.set_json("filetype", &value);
        }
        let _ = metadata.set_json("detection_origin", "\"yolox\"");
        if let Ok(value) = serde_json::to_string(&detection.confidence) {
            let _ = metadata.set_json("detection_class_prob", &value);
        }
        if let Some(page_number) = page_number {
            let _ = metadata.set_json("page_number", &page_number.to_string());
        }
        let legacy_picture_selected = detection.category == ElementType::Picture
            && (detector.extracts_picture_payloads() || detector.picture_output_dir().is_some());
        let crop_needs_padding = block_selected || legacy_picture_selected;
        let extracted_crop = if crop_needs_padding {
            crop_with_padding(
                image,
                detection.bounds,
                horizontal_padding,
                vertical_padding,
            )?
        } else {
            None
        };
        let can_extract_crop = !crop_needs_padding || extracted_crop.is_some();
        let crop_for_extraction = extracted_crop.as_ref().unwrap_or(&crop);
        if block_selected && can_extract_crop {
            let jpeg_bytes = encode_crop_as_jpeg(crop_for_extraction)?;
            if detector.extracts_image_block_payloads() {
                let payload = base64::engine::general_purpose::STANDARD.encode(jpeg_bytes);
                if let Ok(value) = serde_json::to_string(&payload) {
                    let _ = metadata.set_json("image_base64", &value);
                }
                let _ = metadata.set_json("image_mime_type", "\"image/jpeg\"");
            } else if let Some(output_dir) = detector.image_block_output_dir() {
                std::fs::create_dir_all(output_dir).map_err(LayoutError::Io)?;
                let page = page_number.unwrap_or(1);
                let (basename, image_number) = if detection.category == ElementType::Table {
                    table_number += 1;
                    ("table", table_number)
                } else {
                    figure_number += 1;
                    ("figure", figure_number)
                };
                let output_path = output_dir.join(format!("{basename}-{page}-{image_number}.jpg"));
                std::fs::write(&output_path, jpeg_bytes).map_err(LayoutError::Io)?;
                if let Ok(value) = serde_json::to_string(&output_path.to_string_lossy()) {
                    let _ = metadata.set_json("image_path", &value);
                }
            }
        } else if legacy_picture_selected && can_extract_crop {
            if detector.extracts_picture_payloads() {
                let payload = if extracted_crop.is_some() {
                    encode_crop_as_png(crop_for_extraction)?
                } else {
                    std::fs::read(&crop_path).map_err(LayoutError::Io)?
                };
                let payload = base64::engine::general_purpose::STANDARD.encode(payload);
                if let Ok(value) = serde_json::to_string(&payload) {
                    let _ = metadata.set_json("image_base64", &value);
                }
                let _ = metadata.set_json("image_mime_type", "\"image/png\"");
            } else if let Some(output_dir) = detector.picture_output_dir() {
                std::fs::create_dir_all(output_dir).map_err(LayoutError::Io)?;
                let page = page_number.unwrap_or(1);
                figure_number += 1;
                let output_path = output_dir.join(format!("figure-{page}-{figure_number}.png"));
                if extracted_crop.is_some() {
                    crop_for_extraction
                        .save(&output_path)
                        .map_err(LayoutError::InvalidImage)?;
                } else {
                    std::fs::copy(&crop_path, &output_path).map_err(LayoutError::Io)?;
                }
                if let Ok(value) = serde_json::to_string(&output_path.to_string_lossy()) {
                    let _ = metadata.set_json("image_path", &value);
                }
            }
        }
        if let Some(table) = table {
            if detector.infers_table_structure()
                && let Ok(value) = serde_json::to_string(&table.html)
            {
                let _ = metadata.set_json("text_as_html", &value);
            }
            if detector.extracts_table_as_cells()
                && let Ok(value) = serde_json::to_string(&table.cells)
            {
                let _ = metadata.set_json("table_as_cells", &value);
            }
            if let Ok(value) = serde_json::to_string(table.method) {
                let _ = metadata.set_json("table_extraction_method", &value);
            }
        }
        elements.push(element);
    }
    Ok(crate::partition::pdf::order_elements_xy_cut(
        elements,
        CoordinateSystem::pixel(page_width, page_height),
    ))
}

fn tesseract_region_output(
    options: &crate::partition::image::ImageOptions,
    crop_path: &Path,
) -> Result<(String, f64), LayoutError> {
    crate::partition::image::tesseract_hocr_with_resize(crop_path, options, "6")
        .map_err(LayoutError::Ocr)
}

fn crop_padding_from_environment(name: &str) -> i64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

fn crop_with_padding(
    image: &DynamicImage,
    bounds: [f32; 4],
    horizontal_padding: i64,
    vertical_padding: i64,
) -> Result<Option<DynamicImage>, LayoutError> {
    let left =
        truncated_crop_coordinate(f64::from(bounds[0].min(bounds[2])) - horizontal_padding as f64)?;
    let top =
        truncated_crop_coordinate(f64::from(bounds[1].min(bounds[3])) - vertical_padding as f64)?;
    let right =
        truncated_crop_coordinate(f64::from(bounds[0].max(bounds[2])) + horizontal_padding as f64)?;
    let bottom =
        truncated_crop_coordinate(f64::from(bounds[1].max(bounds[3])) + vertical_padding as f64)?;
    let Some(width) = right.checked_sub(left).filter(|width| *width > 0) else {
        return Ok(None);
    };
    let Some(height) = bottom.checked_sub(top).filter(|height| *height > 0) else {
        return Ok(None);
    };
    let width = u32::try_from(width).map_err(|_| LayoutError::InvalidCropDimensions)?;
    let height = u32::try_from(height).map_err(|_| LayoutError::InvalidCropDimensions)?;
    let byte_count = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(usize::try_from(height).ok()?))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(LayoutError::InvalidCropDimensions)?;
    let has_alpha = image.color().has_alpha();
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(byte_count)
        .map_err(|_| LayoutError::InvalidCropDimensions)?;
    pixels.resize(byte_count, 0);
    if !has_alpha {
        pixels
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|pixel| pixel[3] = u8::MAX);
    }
    let mut padded = image::RgbaImage::from_raw(width, height, pixels)
        .ok_or(LayoutError::InvalidCropDimensions)?;

    let source_left = left.max(0).min(i64::from(image.width()));
    let source_top = top.max(0).min(i64::from(image.height()));
    let source_right = right.max(0).min(i64::from(image.width()));
    let source_bottom = bottom.max(0).min(i64::from(image.height()));
    if source_right > source_left && source_bottom > source_top {
        let source = image
            .crop_imm(
                source_left as u32,
                source_top as u32,
                (source_right - source_left) as u32,
                (source_bottom - source_top) as u32,
            )
            .to_rgba8();
        image::imageops::replace(&mut padded, &source, source_left - left, source_top - top);
    }
    let padded = DynamicImage::ImageRgba8(padded);
    Ok(Some(if has_alpha {
        padded
    } else {
        DynamicImage::ImageRgb8(padded.to_rgb8())
    }))
}

fn truncated_crop_coordinate(value: f64) -> Result<i64, LayoutError> {
    if !value.is_finite() || value <= i64::MIN as f64 || value >= i64::MAX as f64 {
        return Err(LayoutError::InvalidCropDimensions);
    }
    Ok(value.trunc() as i64)
}

fn encode_crop_as_jpeg(crop: &DynamicImage) -> Result<Vec<u8>, LayoutError> {
    let mut output = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(crop.to_rgb8())
        .write_to(&mut output, image::ImageFormat::Jpeg)
        .map_err(LayoutError::InvalidImage)?;
    Ok(output.into_inner())
}

fn encode_crop_as_png(crop: &DynamicImage) -> Result<Vec<u8>, LayoutError> {
    let mut output = std::io::Cursor::new(Vec::new());
    crop.clone()
        .write_to(&mut output, image::ImageFormat::Png)
        .map_err(LayoutError::InvalidImage)?;
    Ok(output.into_inner())
}

struct TableOcr {
    html: String,
    cells: Vec<serde_json::Value>,
    method: &'static str,
}

#[derive(Clone, Debug)]
pub(crate) struct OcrWord {
    pub(crate) left: i64,
    pub(crate) top: i64,
    pub(crate) width: i64,
    pub(crate) height: i64,
    pub(crate) text: String,
}

struct TableTransformerModel {
    session: Session,
    input_name: String,
    logits_name: String,
    boxes_name: String,
}

#[derive(Clone, Copy)]
struct TablePrediction {
    class: usize,
    score: f32,
    bounds: [f32; 4],
}

struct TableSpan {
    rows: Vec<usize>,
    columns: Vec<usize>,
    score: f32,
    header: bool,
}

struct TableTransformerOutput<'a> {
    logits_shape: &'a [i64],
    logits: &'a [f32],
    boxes_shape: &'a [i64],
    boxes: &'a [f32],
}

impl TableTransformerModel {
    fn load(
        environment: &ort::environment::Environment,
        model_path: &Path,
        intra_threads: usize,
    ) -> Result<Self, LayoutError> {
        let mut builder = Session::builder(environment).map_err(LayoutError::Runtime)?;
        if intra_threads > 0 {
            builder = builder
                .with_intra_threads(intra_threads)
                .map_err(|error| LayoutError::RuntimeConfiguration(error.to_string()))?;
        }
        let session = builder
            .commit_from_file(model_path)
            .map_err(LayoutError::Runtime)?;
        let input_name = session
            .inputs()
            .first()
            .map(|value| value.name().to_owned())
            .ok_or_else(|| LayoutError::InvalidModel("table model has no inputs".to_owned()))?;
        let outputs = session.outputs();
        let output_names = outputs
            .iter()
            .map(|value| value.name().to_owned())
            .collect::<Vec<_>>();
        let logits_name = output_names
            .iter()
            .find(|name| name.to_ascii_lowercase().contains("logit"))
            .cloned()
            .ok_or_else(|| {
                LayoutError::InvalidModel("table model has no logits output".to_owned())
            })?;
        let boxes_name = output_names
            .iter()
            .find(|name| name.to_ascii_lowercase().contains("box"))
            .cloned()
            .ok_or_else(|| {
                LayoutError::InvalidModel("table model has no boxes output".to_owned())
            })?;
        Ok(Self {
            session,
            input_name,
            logits_name,
            boxes_name,
        })
    }

    fn infer(
        &mut self,
        image: &DynamicImage,
        words: &[OcrWord],
    ) -> Result<Option<TableOcr>, LayoutError> {
        let (input, resized_width, resized_height, padded_width, padded_height) =
            preprocess_table_image(image);
        let input = Tensor::from_array((
            [1, 3, resized_height, resized_width],
            input.into_boxed_slice(),
        ))
        .map_err(LayoutError::Runtime)?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(LayoutError::Runtime)?;
        let logits = outputs
            .get(self.logits_name.as_str())
            .ok_or_else(|| LayoutError::InvalidModel("table logits output is missing".to_owned()))?
            .try_extract_tensor::<f32>()
            .map_err(LayoutError::Runtime)?;
        let boxes = outputs
            .get(self.boxes_name.as_str())
            .ok_or_else(|| LayoutError::InvalidModel("table boxes output is missing".to_owned()))?
            .try_extract_tensor::<f32>()
            .map_err(LayoutError::Runtime)?;
        table_transformer_cells(
            (image.width(), image.height()),
            (padded_width, padded_height),
            TableTransformerOutput {
                logits_shape: logits.0,
                logits: logits.1,
                boxes_shape: boxes.0,
                boxes: boxes.1,
            },
            words,
        )
    }
}

fn preprocess_table_image(image: &DynamicImage) -> (Vec<f32>, usize, usize, u32, u32) {
    let padding = table_integer_setting("TABLE_IMAGE_BACKGROUND_PAD", 20);
    let shortest_edge = table_integer_setting("IMG_PROCESSOR_SHORTEST_EDGE", 800).max(1);
    let longest_edge = table_integer_setting("IMG_PROCESSOR_LONGEST_EDGE", 1333).max(1);
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let rgb = image.to_rgb8();
    let padded_width = rgb.width().saturating_add(padding.saturating_mul(2));
    let padded_height = rgb.height().saturating_add(padding.saturating_mul(2));
    let mut padded = image::RgbImage::from_pixel(padded_width, padded_height, image::Rgb([255; 3]));
    image::imageops::replace(&mut padded, &rgb, i64::from(padding), i64::from(padding));
    let scale = (shortest_edge as f32 / padded_width.min(padded_height) as f32)
        .min(longest_edge as f32 / padded_width.max(padded_height) as f32);
    let resized_width = (padded_width as f32 * scale).round().max(1.0) as u32;
    let resized_height = (padded_height as f32 * scale).round().max(1.0) as u32;
    let resized =
        image::imageops::resize(&padded, resized_width, resized_height, FilterType::Triangle);
    let plane_size = resized_width as usize * resized_height as usize;
    let mut input = vec![0.0; plane_size * 3];
    for (index, pixel) in resized.pixels().enumerate() {
        for channel in 0..3 {
            input[channel * plane_size + index] =
                (f32::from(pixel[channel]) / 255.0 - MEAN[channel]) / STD[channel];
        }
    }
    (
        input,
        resized_width as usize,
        resized_height as usize,
        padded_width,
        padded_height,
    )
}

fn table_transformer_cells(
    image_size: (u32, u32),
    padded_size: (u32, u32),
    output: TableTransformerOutput<'_>,
    words: &[OcrWord],
) -> Result<Option<TableOcr>, LayoutError> {
    let TableTransformerOutput {
        logits_shape,
        logits,
        boxes_shape,
        boxes,
    } = output;
    let (image_width, image_height) = image_size;
    let (padded_width, padded_height) = padded_size;
    let padding = padded_width.saturating_sub(image_width) as f32 / 2.0;
    if logits_shape.len() != 3
        || boxes_shape.len() != 3
        || logits_shape[0] != 1
        || boxes_shape[0] != 1
        || logits_shape[1] != boxes_shape[1]
        || logits_shape[2] != 7
        || boxes_shape[2] != 4
    {
        return Err(LayoutError::InvalidModel(format!(
            "expected Table Transformer outputs [1, queries, 7] and [1, queries, 4], got {logits_shape:?} and {boxes_shape:?}"
        )));
    }
    let queries = usize::try_from(logits_shape[1])
        .map_err(|_| LayoutError::InvalidModel("invalid table query count".to_owned()))?;
    if logits.len() != queries * 7 || boxes.len() != queries * 4 {
        return Err(LayoutError::InvalidModel(
            "table output tensor sizes do not match their shapes".to_owned(),
        ));
    }
    let mut predictions = Vec::new();
    let (logit_rows, _) = logits.as_chunks::<7>();
    for (query, scores) in logit_rows.iter().enumerate() {
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denominator = scores
            .iter()
            .map(|score| (*score - max_score).exp())
            .sum::<f32>();
        if !denominator.is_finite() || denominator <= 0.0 {
            continue;
        }
        let (class, probability) = scores
            .iter()
            .enumerate()
            .map(|(class, score)| (class, (*score - max_score).exp() / denominator))
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .unwrap_or((6, 0.0));
        if class == 6 || probability < table_score_threshold(class) {
            continue;
        }
        let box_values = &boxes[query * 4..query * 4 + 4];
        let (center_x, center_y, width, height) =
            (box_values[0], box_values[1], box_values[2], box_values[3]);
        let left = (center_x - width / 2.0) * padded_width as f32 - padding;
        let top = (center_y - height / 2.0) * padded_height as f32 - padding;
        let right = (center_x + width / 2.0) * padded_width as f32 - padding;
        let bottom = (center_y + height / 2.0) * padded_height as f32 - padding;
        let bounds = [
            left.max(0.0),
            top.max(0.0),
            right.min(image_width as f32),
            bottom.min(image_height as f32),
        ];
        if bounds.iter().any(|coordinate| !coordinate.is_finite())
            || bounds[2] <= bounds[0]
            || bounds[3] <= bounds[1]
        {
            continue;
        }
        predictions.push(TablePrediction {
            class,
            score: probability,
            bounds,
        });
    }
    build_table_from_predictions(predictions, words)
}

fn table_integer_setting(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .unwrap_or(default)
}

fn table_score_threshold(class: usize) -> f32 {
    let name = match class {
        0 => "TT_TABLE_CONF",
        1 => "TABLE_COLUMN_CONF",
        2 => "TABLE_ROW_CONF",
        3 => "TABLE_COLUMN_HEADER_CONF",
        4 => "TABLE_PROJECTED_ROW_HEADER_CONF",
        5 => "TABLE_SPANNING_CELL_CONF",
        _ => return 0.5,
    };
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .unwrap_or(0.5)
}

fn table_iob_threshold() -> f32 {
    std::env::var("TABLE_IOB_THRESHOLD")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .unwrap_or(0.5)
}

fn build_table_from_predictions(
    predictions: Vec<TablePrediction>,
    words: &[OcrWord],
) -> Result<Option<TableOcr>, LayoutError> {
    let iob_threshold = table_iob_threshold();
    let table_bounds = predictions
        .iter()
        .filter(|prediction| prediction.class == 0)
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .map(|prediction| prediction.bounds);
    let Some(table_bounds) = table_bounds else {
        return Ok(None);
    };
    let table_words = words
        .iter()
        .filter(|word| word_overlap_fraction(word, table_bounds) >= iob_threshold)
        .cloned()
        .collect::<Vec<_>>();
    let mut rows = predictions
        .iter()
        .copied()
        .filter(|prediction| prediction.class == 2)
        .collect::<Vec<_>>();
    let mut columns = predictions
        .iter()
        .copied()
        .filter(|prediction| prediction.class == 1)
        .collect::<Vec<_>>();
    rows.retain(|row| bounds_overlap_fraction(row.bounds, table_bounds) >= iob_threshold);
    columns.retain(|column| bounds_overlap_fraction(column.bounds, table_bounds) >= iob_threshold);
    rows = suppress_table_predictions(rows, 0.5, &table_words, 0.5);
    columns = suppress_table_predictions(columns, 0.25, &table_words, 0.5);
    rows.sort_by(|left, right| {
        (left.bounds[1] + left.bounds[3]).total_cmp(&(right.bounds[1] + right.bounds[3]))
    });
    columns.sort_by(|left, right| {
        (left.bounds[0] + left.bounds[2]).total_cmp(&(right.bounds[0] + right.bounds[2]))
    });
    if rows.is_empty() || columns.is_empty() {
        return Ok(None);
    }
    columns = refine_columns_from_text_gutters(columns, &rows, &table_words);
    let table_left = columns
        .iter()
        .map(|column| column.bounds[0])
        .fold(f32::INFINITY, f32::min);
    let table_right = columns
        .iter()
        .map(|column| column.bounds[2])
        .fold(f32::NEG_INFINITY, f32::max);
    let table_top = rows
        .iter()
        .map(|row| row.bounds[1])
        .fold(f32::INFINITY, f32::min);
    let table_bottom = rows
        .iter()
        .map(|row| row.bounds[3])
        .fold(f32::NEG_INFINITY, f32::max);
    for row in &mut rows {
        row.bounds[0] = table_left;
        row.bounds[2] = table_right;
    }
    for column in &mut columns {
        column.bounds[1] = table_top;
        column.bounds[3] = table_bottom;
    }
    let mut detected_header_rows = vec![false; rows.len()];
    for header in predictions
        .iter()
        .filter(|prediction| prediction.class == 3)
    {
        for (index, row) in rows.iter().enumerate() {
            let row_height = row.bounds[3] - row.bounds[1];
            let overlap_height = (row.bounds[3].min(header.bounds[3])
                - row.bounds[1].max(header.bounds[1]))
            .max(0.0);
            if row_height > 0.0 && overlap_height / row_height >= 0.5 {
                detected_header_rows[index] = true;
            }
        }
    }
    let mut header_rows = vec![false; rows.len()];
    if let Some(first_header_row) = detected_header_rows.iter().position(|is_header| *is_header) {
        let first_gap = detected_header_rows
            .iter()
            .enumerate()
            .skip(first_header_row)
            .find_map(|(index, is_header)| (!is_header).then_some(index))
            .unwrap_or(rows.len());
        header_rows[..first_gap].fill(true);
    }
    let spans = predictions
        .iter()
        .copied()
        .filter(|prediction| matches!(prediction.class, 4 | 5))
        .collect::<Vec<_>>();
    let mut cell_spans = vec![None::<(usize, usize)>; rows.len() * columns.len()];
    let spans = align_table_spans(spans, &rows, &columns, &header_rows);
    let spans = suppress_overlapping_table_spans(spans);
    let spans = retain_nested_header_spans(spans);
    for span in &spans {
        let first_row = span.rows[0];
        let first_column = span.columns[0];
        for row in &span.rows {
            for column in &span.columns {
                cell_spans[row * columns.len() + column] = Some((first_row, first_column));
            }
        }
    }
    let mut cell_bounds = vec![[0.0; 4]; rows.len() * columns.len()];
    for row in 0..rows.len() {
        for column in 0..columns.len() {
            cell_bounds[row * columns.len() + column] =
                intersect_bounds(rows[row].bounds, columns[column].bounds);
        }
    }
    let mut assigned_words = vec![Vec::<&OcrWord>::new(); cell_bounds.len()];
    let mut ordered_table_words = table_words.iter().collect::<Vec<_>>();
    ordered_table_words.sort_by_key(|word| (word.top, word.left));
    let mut previous_word = None::<(&OcrWord, usize)>;
    for word in ordered_table_words {
        if word.text.starts_with('[')
            && word.text.ends_with(']')
            && let Some((previous, cell_index)) = previous_word
        {
            let previous_bottom = previous.top.saturating_add(previous.height.max(1));
            let word_bottom = word.top.saturating_add(word.height.max(1));
            let overlap = previous_bottom
                .min(word_bottom)
                .saturating_sub(previous.top.max(word.top));
            let smaller_height = previous.height.min(word.height).max(1);
            if previous.left < word.left && overlap as f32 / smaller_height as f32 >= 0.5 {
                assigned_words[cell_index].push(word);
                continue;
            }
        }
        let best = cell_bounds
            .iter()
            .enumerate()
            .map(|(index, bounds)| (index, word_overlap_fraction(word, *bounds)))
            .fold(None, |best, candidate| match best {
                Some((_, best_overlap)) if best_overlap >= candidate.1 => best,
                _ => Some(candidate),
            })
            .filter(|(_, overlap)| *overlap >= 0.001)
            .map(|(index, _)| index)
            .map(|index| {
                cell_spans[index]
                    .map(|(row, column)| row * columns.len() + column)
                    .unwrap_or(index)
            });
        if let Some(index) = best {
            assigned_words[index].push(word);
            previous_word = Some((word, index));
        }
    }
    let mut contents = assigned_words
        .into_iter()
        .map(|mut words| {
            words.sort_by_key(|word| (word.top, word.left));
            words
                .into_iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>();
    let mut covered = vec![false; cell_bounds.len()];
    let mut output_cells = Vec::new();
    for row in 0..rows.len() {
        for column in 0..columns.len() {
            let index = row * columns.len() + column;
            if cell_spans[index].is_none() {
                output_cells.push((
                    row,
                    column,
                    serde_json::json!({
                        "x": column,
                        "y": row,
                        "w": 1,
                        "h": 1,
                        "content": contents[index],
                    }),
                ));
            }
        }
    }
    for span in &spans {
        let (Some(&row), Some(&column)) = (span.rows.first(), span.columns.first()) else {
            continue;
        };
        let index = row * columns.len() + column;
        output_cells.push((
            row,
            column,
            serde_json::json!({
                "x": column,
                "y": row,
                "w": span.columns.len(),
                "h": span.rows.len(),
                "content": contents[index],
            }),
        ));
    }
    output_cells.sort_by_key(|(row, column, _)| (*row, *column));
    let mut html_head_rows = Vec::new();
    let mut html_body_rows = Vec::new();
    for row in 0..rows.len() {
        let mut html_cells = String::new();
        for column in 0..columns.len() {
            let index = row * columns.len() + column;
            if covered[index] {
                continue;
            }
            let (start_row, start_column) = cell_spans[index].unwrap_or((row, column));
            let (end_row, end_column) = cell_spans
                .iter()
                .enumerate()
                .filter_map(|(slot, span)| {
                    span.filter(|span| span.0 == start_row && span.1 == start_column)
                        .map(|_| (slot / columns.len(), slot % columns.len()))
                })
                .fold((start_row, start_column), |bounds, cell| {
                    (bounds.0.max(cell.0), bounds.1.max(cell.1))
                });
            for covered_row in start_row..=end_row {
                for covered_column in start_column..=end_column {
                    let covered_index = covered_row * columns.len() + covered_column;
                    if covered_index != index {
                        covered[covered_index] = true;
                    }
                }
            }
            let content = std::mem::take(&mut contents[index]);
            let is_header = (start_row..=end_row).all(|header_row| header_rows[header_row]);
            let row_span = end_row - start_row + 1;
            let column_span = end_column - start_column + 1;
            let cell_tag = if is_header { "th" } else { "td" };
            let mut attributes = String::new();
            if column_span > 1 {
                attributes.push_str(&format!(" colspan=\"{column_span}\""));
            }
            if row_span > 1 {
                attributes.push_str(&format!(" rowspan=\"{row_span}\""));
            }
            html_cells.push_str(&format!(
                "<{cell_tag}{attributes}>{}</{cell_tag}>",
                escape_html(&content)
            ));
        }
        let html_row = format!("<tr>{html_cells}</tr>");
        if header_rows[row] {
            html_head_rows.push(html_row);
        } else {
            html_body_rows.push(html_row);
        }
    }
    let has_header = !html_head_rows.is_empty();
    let thead = if has_header {
        format!("<thead>{}</thead>", html_head_rows.join(""))
    } else {
        String::new()
    };
    Ok(
        (has_header || !html_body_rows.is_empty()).then(|| TableOcr {
            html: format!(
                "<table>{thead}<tbody>{}</tbody></table>",
                html_body_rows.join("")
            ),
            cells: output_cells.into_iter().map(|(_, _, cell)| cell).collect(),
            method: "tatr",
        }),
    )
}

fn suppress_table_predictions(
    mut predictions: Vec<TablePrediction>,
    threshold: f32,
    words: &[OcrWord],
    word_overlap_threshold: f32,
) -> Vec<TablePrediction> {
    predictions.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut selected = Vec::<(TablePrediction, Vec<usize>)>::new();
    if words.is_empty() {
        for prediction in predictions {
            let overlaps_selected = selected.iter().any(|(existing, _)| {
                bounds_overlap_fraction(prediction.bounds, existing.bounds) >= threshold
            });
            if !overlaps_selected {
                selected.push((prediction, Vec::new()));
            }
        }
    } else {
        let mut words_by_prediction = vec![Vec::new(); predictions.len()];
        for (word_index, word) in words.iter().enumerate() {
            let best_prediction = predictions
                .iter()
                .enumerate()
                .map(|(index, prediction)| (index, word_overlap_fraction(word, prediction.bounds)))
                .fold(None, |best, candidate| match best {
                    Some((_, best_overlap)) if best_overlap >= candidate.1 => best,
                    _ => Some(candidate),
                });
            if let Some((index, overlap)) = best_prediction
                && overlap >= word_overlap_threshold
            {
                words_by_prediction[index].push(word_index);
            }
        }
        for (prediction, assigned_words) in predictions.into_iter().zip(words_by_prediction) {
            if assigned_words.is_empty() {
                continue;
            }
            selected.push((prediction, assigned_words));
        }
    }
    selected
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect()
}

fn refine_columns_from_text_gutters(
    columns: Vec<TablePrediction>,
    rows: &[TablePrediction],
    words: &[OcrWord],
) -> Vec<TablePrediction> {
    if columns.is_empty() || rows.len() < 2 || words.len() < 4 {
        return columns;
    }
    let mut heights = words
        .iter()
        .map(|word| word.height)
        .filter(|height| *height > 0)
        .collect::<Vec<_>>();
    heights.sort_unstable();
    let median_height = heights.get(heights.len() / 2).copied().unwrap_or(1) as f32;
    let minimum_gap = median_height * 1.25;
    let cluster_tolerance = median_height * 1.5;
    let mut gaps = Vec::<(f32, f32, usize)>::new();
    let mut ordered_words = words.iter().collect::<Vec<_>>();
    ordered_words.sort_by_key(|word| (word.top, word.left));
    let mut word_rows = Vec::<(i64, i64, Vec<&OcrWord>)>::new();
    for word in ordered_words {
        let word_top = word.top;
        let word_bottom = word.top.saturating_add(word.height.max(1));
        let best_row = word_rows
            .iter()
            .enumerate()
            .filter_map(|(index, (top, bottom, _))| {
                let overlap = word_bottom.min(*bottom).saturating_sub(word_top.max(*top));
                let smaller_height = (word_bottom - word_top).min(bottom - top).max(1);
                let fraction = overlap as f32 / smaller_height as f32;
                (fraction >= 0.5).then_some((index, fraction))
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(index, _)| index);
        if let Some(index) = best_row {
            let (top, bottom, row_words) = &mut word_rows[index];
            *top = (*top).min(word_top);
            *bottom = (*bottom).max(word_bottom);
            row_words.push(word);
        } else {
            word_rows.push((word_top, word_bottom, vec![word]));
        }
    }
    for (row_index, (_, _, mut row_words)) in word_rows.into_iter().enumerate() {
        row_words.sort_by_key(|word| word.left);
        for pair in row_words.windows(2) {
            let right = pair[0].left.saturating_add(pair[0].width) as f32;
            let gap = pair[1].left as f32 - right;
            if gap < minimum_gap {
                continue;
            }
            let midpoint = right + gap / 2.0;
            gaps.push((midpoint, gap, row_index));
        }
    }
    gaps.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut clusters = Vec::<Vec<(f32, f32, usize)>>::new();
    for gap in gaps {
        if let Some(cluster) = clusters.last_mut()
            && gap.0 - cluster[0].0 <= cluster_tolerance
        {
            cluster.push(gap);
        } else {
            clusters.push(vec![gap]);
        }
    }
    let split_position = clusters
        .into_iter()
        .filter_map(|cluster| {
            let support = cluster
                .iter()
                .map(|(_, _, row)| *row)
                .collect::<std::collections::HashSet<_>>()
                .len();
            if support < 2 {
                return None;
            }
            let mut widths = cluster.iter().map(|(_, gap, _)| *gap).collect::<Vec<_>>();
            widths.sort_by(f32::total_cmp);
            Some((
                cluster.iter().map(|(x, _, _)| *x).sum::<f32>() / cluster.len() as f32,
                widths[widths.len() / 2],
                support,
            ))
        })
        .max_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.2.cmp(&right.2))
        });
    let mut refined = columns;
    if let Some((split, _, _)) = split_position {
        if let Some(index) = refined
            .iter()
            .position(|column| split > column.bounds[0] && split < column.bounds[2])
        {
            let mut left = refined[index];
            let mut right = refined[index];
            left.bounds[2] = split;
            right.bounds[0] = split;
            refined.splice(index..=index, [left, right]);
        } else if let Some(index) = refined.windows(2).position(|pair| {
            pair[0].bounds[2] <= split
                && split < pair[1].bounds[0]
                && pair[1].bounds[0] - pair[0].bounds[2] > median_height * 1.5
        }) {
            let mut left = refined[index];
            let right = refined[index + 1];
            left.bounds[2] = split;
            let inserted = TablePrediction {
                class: 1,
                score: left.score.min(right.score),
                bounds: [split, left.bounds[1], right.bounds[0], right.bounds[3]],
            };
            refined[index] = left;
            refined.insert(index + 1, inserted);
        }
    }
    refined
}

fn align_table_spans(
    predictions: Vec<TablePrediction>,
    rows: &[TablePrediction],
    columns: &[TablePrediction],
    header_rows: &[bool],
) -> Vec<TableSpan> {
    let mut aligned = Vec::new();
    for span in predictions {
        let intersecting_rows = rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| {
                let row_height = row.bounds[3] - row.bounds[1];
                let overlap_height = (row.bounds[3].min(span.bounds[3])
                    - row.bounds[1].max(span.bounds[1]))
                .max(0.0);
                (row_height > 0.0 && overlap_height / row_height >= 0.5).then_some(index)
            })
            .collect::<Vec<_>>();
        let header_intersections = intersecting_rows
            .iter()
            .copied()
            .filter(|index| header_rows[*index])
            .collect::<Vec<_>>();
        let data_intersections = intersecting_rows
            .iter()
            .copied()
            .filter(|index| !header_rows[*index])
            .collect::<Vec<_>>();
        let (span_rows, is_header) = match (
            header_intersections.is_empty(),
            data_intersections.is_empty(),
        ) {
            (false, false) if data_intersections.len() > header_intersections.len() => {
                (data_intersections, false)
            }
            (false, _) => (header_intersections, true),
            (_, false) => (data_intersections, false),
            (true, true) => continue,
        };
        let span_columns = columns
            .iter()
            .enumerate()
            .filter_map(|(index, column)| {
                let column_width = column.bounds[2] - column.bounds[0];
                let overlap_width = (column.bounds[2].min(span.bounds[2])
                    - column.bounds[0].max(span.bounds[0]))
                .max(0.0);
                (column_width > 0.0 && overlap_width / column_width >= 0.5).then_some(index)
            })
            .collect::<Vec<_>>();
        if span_rows.is_empty()
            || span_columns.is_empty()
            || (span_rows.len() == 1 && span_columns.len() == 1)
        {
            continue;
        }
        aligned.push(TableSpan {
            rows: span_rows,
            columns: span_columns,
            score: span.score,
            header: is_header,
        });
    }
    aligned
}

fn suppress_overlapping_table_spans(mut spans: Vec<TableSpan>) -> Vec<TableSpan> {
    spans.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut processed = Vec::<TableSpan>::new();
    for mut candidate in spans {
        for earlier in &processed {
            shrink_table_span_overlap(earlier, &mut candidate);
        }
        processed.push(candidate);
    }
    processed
        .into_iter()
        .filter(|span| {
            (span.rows.len() > 1 || span.columns.len() > 1)
                && !span.rows.is_empty()
                && !span.columns.is_empty()
        })
        .collect()
}

fn shrink_table_span_overlap(stronger: &TableSpan, weaker: &mut TableSpan) {
    loop {
        let common_rows = weaker.rows.iter().any(|row| stronger.rows.contains(row));
        let common_columns = weaker
            .columns
            .iter()
            .any(|column| stronger.columns.contains(column));
        if !common_rows || !common_columns {
            return;
        }
        if weaker.rows.len() < weaker.columns.len() {
            let (Some(&min_column), Some(&max_column)) =
                (weaker.columns.first(), weaker.columns.last())
            else {
                return;
            };
            let remove_column = if stronger.columns.contains(&max_column) {
                Some(max_column)
            } else if stronger.columns.contains(&min_column) {
                Some(min_column)
            } else {
                None
            };
            if let Some(remove_column) = remove_column {
                weaker.columns.retain(|column| *column != remove_column);
            } else {
                weaker.columns.clear();
                return;
            }
        } else {
            let (Some(&min_row), Some(&max_row)) = (weaker.rows.first(), weaker.rows.last()) else {
                return;
            };
            let remove_row = if stronger.rows.contains(&max_row) {
                Some(max_row)
            } else if stronger.rows.contains(&min_row) {
                Some(min_row)
            } else {
                None
            };
            if let Some(remove_row) = remove_row {
                weaker.rows.retain(|row| *row != remove_row);
            } else {
                weaker.rows.clear();
                return;
            }
        }
    }
}

fn retain_nested_header_spans(spans: Vec<TableSpan>) -> Vec<TableSpan> {
    let mut retain = vec![true; spans.len()];
    for (index, span) in spans.iter().enumerate().filter(|(_, span)| span.header) {
        let Some(&first_row) = span.rows.first() else {
            retain[index] = false;
            continue;
        };
        let mut ancestors_per_row = vec![0_u8; first_row];
        for ancestor in spans.iter().filter(|ancestor| {
            ancestor.header
                && ancestor
                    .rows
                    .last()
                    .is_some_and(|last_row| *last_row < first_row)
                && span
                    .columns
                    .iter()
                    .all(|column| ancestor.columns.contains(column))
        }) {
            for row in ancestor.rows.iter().copied().filter(|row| *row < first_row) {
                ancestors_per_row[row] = ancestors_per_row[row].saturating_add(1);
            }
        }
        if ancestors_per_row.iter().any(|count| *count != 1) {
            retain[index] = false;
        }
    }
    spans
        .into_iter()
        .zip(retain)
        .filter_map(|(span, retain)| retain.then_some(span))
        .collect()
}

fn word_overlap_fraction(word: &OcrWord, bounds: [f32; 4]) -> f32 {
    let word_bounds = [
        word.left as f32,
        word.top as f32,
        word.left.saturating_add(word.width) as f32,
        word.top.saturating_add(word.height) as f32,
    ];
    let word_area = bounds_area(word_bounds);
    if word_area > 0.0 {
        intersection_area(word_bounds, bounds) / word_area
    } else {
        0.0
    }
}

fn intersect_bounds(left: [f32; 4], right: [f32; 4]) -> [f32; 4] {
    [
        left[0].max(right[0]),
        left[1].max(right[1]),
        left[2].min(right[2]),
        left[3].min(right[3]),
    ]
}

fn bounds_area(bounds: [f32; 4]) -> f32 {
    (bounds[2] - bounds[0]).max(0.0) * (bounds[3] - bounds[1]).max(0.0)
}

fn intersection_area(left: [f32; 4], right: [f32; 4]) -> f32 {
    bounds_area(intersect_bounds(left, right))
}

fn bounds_overlap_fraction(inner: [f32; 4], outer: [f32; 4]) -> f32 {
    let area = bounds_area(inner);
    if area > 0.0 {
        intersection_area(inner, outer) / area
    } else {
        0.0
    }
}

fn native_words_from_bounds(
    bounds: [f32; 4],
    crop_padding: i64,
    native_words: Option<&[OcrWord]>,
) -> Option<Vec<OcrWord>> {
    let native_words = native_words?;
    let left = f64::from(bounds[0]);
    let top = f64::from(bounds[1]);
    let right = f64::from(bounds[2]);
    let bottom = f64::from(bounds[3]);
    let crop_left =
        truncated_crop_coordinate(f64::from(bounds[0].min(bounds[2])) - crop_padding as f64)
            .ok()?;
    let crop_top =
        truncated_crop_coordinate(f64::from(bounds[1].min(bounds[3])) - crop_padding as f64)
            .ok()?;
    let words = native_words
        .iter()
        .filter_map(|word| {
            let center_x = word.left as f64 + word.width as f64 / 2.0;
            let center_y = word.top as f64 + word.height as f64 / 2.0;
            (center_x >= left && center_x <= right && center_y >= top && center_y <= bottom).then(
                || OcrWord {
                    left: word.left.saturating_sub(crop_left),
                    top: word.top.saturating_sub(crop_top),
                    width: word.width,
                    height: word.height,
                    text: word.text.clone(),
                },
            )
        })
        .collect::<Vec<_>>();
    (!words.is_empty()).then_some(words)
}

fn words_from_hocr(hocr: &str, zoom: f64) -> Result<Vec<OcrWord>, LayoutError> {
    let document = scraper::Html::parse_document(hocr);
    let word_selector = scraper::Selector::parse(".ocrx_word").expect("static hOCR selector");
    let character_selector = scraper::Selector::parse(".ocrx_cinfo").expect("static hOCR selector");
    let confidence_threshold = tesseract_confidence_threshold()?;
    Ok(document
        .select(&word_selector)
        .filter_map(|word| {
            let [left, top, right, bottom] = crate::partition::image::scale_hocr_bounds(
                layout_hocr_bbox(word.value().attr("title"))?,
                zoom,
            );
            let text = hocr_word_text(word, &character_selector, confidence_threshold);
            (!text.is_empty()).then_some(OcrWord {
                left,
                top,
                width: right.saturating_sub(left),
                height: bottom.saturating_sub(top),
                text,
            })
        })
        .collect())
}

fn text_from_hocr_lines(hocr: &str) -> Result<String, LayoutError> {
    let document = scraper::Html::parse_document(hocr);
    let line_selector =
        scraper::Selector::parse(".ocr_line, .ocrx_line").expect("static hOCR selector");
    let word_selector = scraper::Selector::parse(".ocrx_word").expect("static hOCR selector");
    let character_selector = scraper::Selector::parse(".ocrx_cinfo").expect("static hOCR selector");
    let confidence_threshold = tesseract_confidence_threshold()?;
    Ok(document
        .select(&line_selector)
        .map(|line| {
            line.select(&word_selector)
                .map(|word| hocr_word_text(word, &character_selector, confidence_threshold))
                .filter(|word| !word.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n"))
}

fn hocr_word_text(
    word: scraper::ElementRef<'_>,
    character_selector: &scraper::Selector,
    confidence_threshold: f32,
) -> String {
    word.select(character_selector)
        .filter_map(|character| {
            let confidence = layout_hocr_confidence(character.value().attr("title")?)?;
            (confidence >= confidence_threshold).then(|| character.text().collect::<String>())
        })
        .collect()
}

fn tesseract_confidence_threshold() -> Result<f32, LayoutError> {
    crate::partition::image::tesseract_character_confidence_threshold().map_err(LayoutError::Ocr)
}

fn layout_hocr_bbox(title: Option<&str>) -> Option<[i64; 4]> {
    let tokens = title?.split_whitespace().collect::<Vec<_>>();
    let bbox_index = tokens.iter().position(|token| *token == "bbox")?;
    let coordinates = tokens.get(bbox_index + 1..bbox_index + 5)?;
    let coordinates = coordinates
        .iter()
        .map(|coordinate| coordinate.trim_end_matches(';').parse::<i64>())
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    Some([
        coordinates[0],
        coordinates[1],
        coordinates[2],
        coordinates[3],
    ])
}

fn layout_hocr_confidence(title: &str) -> Option<f32> {
    title
        .split_whitespace()
        .collect::<Vec<_>>()
        .windows(2)
        .find(|pair| pair[0] == "x_conf")?
        .get(1)?
        .trim_end_matches(';')
        .parse::<f32>()
        .ok()
        .filter(|confidence| confidence.is_finite())
        .map(|confidence| confidence / 100.0)
}

fn table_text_from_words(words: &[OcrWord]) -> String {
    let mut ordered_words = words.iter().collect::<Vec<_>>();
    ordered_words.sort_by_key(|word| (word.top, word.left));
    let mut lines = Vec::<(i64, i64, Vec<&OcrWord>)>::new();
    for word in ordered_words {
        let top = word.top;
        let bottom = word.top.saturating_add(word.height.max(1));
        let matching_line = lines
            .iter()
            .enumerate()
            .filter_map(|(index, (line_top, line_bottom, _))| {
                let overlap = bottom.min(*line_bottom).saturating_sub(top.max(*line_top));
                let smaller_height = (bottom - top).min(line_bottom - line_top).max(1);
                let overlap_fraction = overlap as f64 / smaller_height as f64;
                (overlap_fraction >= 0.5).then_some((index, overlap_fraction))
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(index, _)| index);
        if let Some(index) = matching_line {
            let (line_top, line_bottom, line_words) = &mut lines[index];
            *line_top = (*line_top).min(top);
            *line_bottom = (*line_bottom).max(bottom);
            line_words.push(word);
        } else {
            lines.push((top, bottom, vec![word]));
        }
    }
    lines.sort_by_key(|(top, _, _)| *top);
    lines
        .into_iter()
        .map(|(_, _, mut line)| {
            line.sort_by_key(|word| word.left);
            line.into_iter()
                .map(|word| word.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn table_from_words(mut words: Vec<OcrWord>) -> Option<TableOcr> {
    if words.is_empty() {
        return None;
    }
    let mut median_word_height = words
        .iter()
        .map(|word| word.height)
        .filter(|height| *height > 0)
        .collect::<Vec<_>>();
    median_word_height.sort_unstable();
    let column_tolerance = median_word_height
        .get(median_word_height.len() / 2)
        .copied()
        .unwrap_or(12)
        .saturating_div(2)
        .max(5);
    words.sort_by_key(|word| (word.top, word.left));
    let mut rows = Vec::<Vec<OcrWord>>::new();
    let mut row_bounds = Vec::<(i64, i64)>::new();
    for word in words {
        let word_top = word.top;
        let word_bottom = word.top.saturating_add(word.height.max(1));
        let best_row = row_bounds
            .iter()
            .enumerate()
            .filter_map(|(index, &(row_top, row_bottom))| {
                let overlap = word_bottom
                    .min(row_bottom)
                    .saturating_sub(word_top.max(row_top));
                let smaller_height = (word_bottom - word_top).min(row_bottom - row_top).max(1);
                let overlap_ratio = overlap as f64 / smaller_height as f64;
                (overlap_ratio >= 0.5).then_some((index, overlap_ratio))
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(index, _)| index);
        if let Some(index) = best_row {
            rows[index].push(word);
            row_bounds[index].0 = row_bounds[index].0.min(word_top);
            row_bounds[index].1 = row_bounds[index].1.max(word_bottom);
        } else {
            rows.push(vec![word]);
            row_bounds.push((word_top, word_bottom));
        }
    }
    let mut rows = rows
        .into_iter()
        .map(|mut row| {
            row.sort_by_key(|word| word.left);
            row
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|row| row.iter().map(|word| word.top).min().unwrap_or(i64::MAX));
    let rows = rows
        .into_iter()
        .filter_map(|row| {
            let average_height =
                row.iter().map(|word| word.height.max(1)).sum::<i64>() / row.len() as i64;
            let gap_threshold = average_height.saturating_mul(5).saturating_div(4).max(14);
            let mut cells = Vec::<(i64, String)>::new();
            let mut cell = String::new();
            let mut cell_left = None;
            let mut right = None;
            for word in row {
                if right.is_some_and(|previous_right| {
                    word.left.saturating_sub(previous_right) > gap_threshold
                }) && let Some(left) = cell_left.take()
                {
                    cells.push((left, std::mem::take(&mut cell)));
                }
                if !cell.is_empty() {
                    cell.push(' ');
                }
                cell_left.get_or_insert(word.left);
                cell.push_str(&word.text);
                right = Some(word.left.saturating_add(word.width));
            }
            if let Some(left) = cell_left {
                cells.push((left, cell));
            }
            (!cells.is_empty()).then_some(cells)
        })
        .collect::<Vec<_>>();
    if rows.is_empty() {
        return None;
    }
    let mut starts = rows
        .iter()
        .flatten()
        .map(|(left, _)| *left)
        .collect::<Vec<_>>();
    starts.sort_unstable();
    let mut clustered_starts = Vec::<(i64, usize)>::new();
    for start in starts {
        if let Some((sum, count)) = clustered_starts.last_mut() {
            let center = *sum / *count as i64;
            if start.saturating_sub(center) <= column_tolerance {
                *sum += start;
                *count += 1;
                continue;
            }
        }
        clustered_starts.push((start, 1));
    }
    let anchors = clustered_starts
        .into_iter()
        .map(|(sum, count)| sum / count as i64)
        .collect::<Vec<_>>();
    let mut html_rows = Vec::new();
    let mut table_cells = Vec::new();
    for (row_index, row) in rows.into_iter().enumerate() {
        let mut aligned = vec![String::new(); anchors.len()];
        let mut next_column = 0;
        for (left, content) in row {
            let column =
                (next_column..anchors.len()).min_by_key(|column| left.abs_diff(anchors[*column]));
            let Some(column) = column else {
                continue;
            };
            aligned[column] = content;
            next_column = column + 1;
        }
        table_cells.extend(aligned.iter().enumerate().map(|(column_index, content)| {
            serde_json::json!({
                "x": column_index,
                "y": row_index,
                "w": 1,
                "h": 1,
                "content": content,
            })
        }));
        let html_cells = aligned
            .iter()
            .map(|cell| format!("<td>{}</td>", escape_html(cell)))
            .collect::<String>();
        html_rows.push(format!("<tr>{html_cells}</tr>"));
    }
    (!html_rows.is_empty()).then(|| TableOcr {
        html: format!("<table><tbody>{}</tbody></table>", html_rows.join("")),
        cells: table_cells,
        method: "grid",
    })
}

fn escape_html(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '&' => "&amp;".to_owned(),
            '<' => "&lt;".to_owned(),
            '>' => "&gt;".to_owned(),
            character => character.to_string(),
        })
        .collect()
}

/// Loaded YOLOX model. A session is mutable while inference runs, as required
/// by ONNX Runtime's session API.
pub struct LayoutDetector {
    _environment: ort::environment::Environment,
    session: Session,
    intra_threads: usize,
    input_name: String,
    output_name: String,
    options: LayoutOptions,
    table_model: Option<TableTransformerModel>,
    #[cfg(feature = "ocr-ocrs")]
    ocr_engine: Option<crate::partition::image::OcrsEngine>,
    #[cfg(feature = "ocr-ocrs")]
    ocr_model_paths: Option<(std::path::PathBuf, std::path::PathBuf)>,
}

impl LayoutDetector {
    /// Load the configured ONNX model once for reuse across pages.
    pub fn load(options: LayoutOptions) -> Result<Self, LayoutError> {
        let environment = ort::init().build().map_err(LayoutError::Runtime)?;
        Self::load_with_environment(options, environment, 0)
    }

    pub(crate) fn load_with_environment(
        mut options: LayoutOptions,
        environment: ort::environment::Environment,
        intra_threads: usize,
    ) -> Result<Self, LayoutError> {
        if options.model_path.as_os_str().is_empty() {
            options.model_path =
                super::model_cache::default_layout_model().map_err(LayoutError::ModelDownload)?;
        }
        let mut builder = Session::builder(&environment).map_err(LayoutError::Runtime)?;
        if intra_threads > 0 {
            builder = builder
                .with_intra_threads(intra_threads)
                .map_err(|error| LayoutError::RuntimeConfiguration(error.to_string()))?;
        }
        let session = builder
            .commit_from_file(&options.model_path)
            .map_err(LayoutError::Runtime)?;
        let input = session
            .inputs()
            .first()
            .ok_or_else(|| LayoutError::InvalidModel("model has no inputs".to_owned()))?;
        let output = session
            .outputs()
            .first()
            .ok_or_else(|| LayoutError::InvalidModel("model has no outputs".to_owned()))?;
        let input_name = input.name().to_owned();
        let output_name = output.name().to_owned();
        Ok(Self {
            _environment: environment,
            session,
            intra_threads,
            input_name,
            output_name,
            options,
            table_model: None,
            #[cfg(feature = "ocr-ocrs")]
            ocr_engine: None,
            #[cfg(feature = "ocr-ocrs")]
            ocr_model_paths: None,
        })
    }

    /// Whether detected picture crops should be attached to their elements.
    pub fn extracts_picture_payloads(&self) -> bool {
        self.options.extract_picture_payloads
    }

    /// Directory configured for saving detected picture crops.
    pub fn picture_output_dir(&self) -> Option<&Path> {
        self.options.extract_picture_output_dir.as_deref()
    }

    fn extracts_image_block_type(&self, category: ElementType) -> bool {
        self.options
            .extract_image_block_types
            .iter()
            .any(|requested| {
                *requested == category
                    || matches!(
                        (*requested, category),
                        (ElementType::Image, ElementType::Picture)
                    )
                    || matches!(
                        (*requested, category),
                        (ElementType::Picture, ElementType::Image)
                    )
                    || matches!(
                        (*requested, category),
                        (ElementType::UncategorizedText, ElementType::Text)
                            | (ElementType::Text, ElementType::UncategorizedText)
                    )
            })
    }

    fn extracts_image_block_payloads(&self) -> bool {
        self.options.extract_image_block_to_payload
    }

    fn image_block_output_dir(&self) -> Option<&Path> {
        if self.options.extract_image_block_to_payload {
            None
        } else {
            Some(
                self.options
                    .extract_image_block_output_dir
                    .as_deref()
                    .unwrap_or_else(|| Path::new("figures")),
            )
        }
    }

    pub(crate) fn extracts_image_block_category(&self, category: ElementType) -> bool {
        self.extracts_image_block_type(category)
    }

    /// Whether detected tables should include their row/cell grid metadata.
    pub fn extracts_table_as_cells(&self) -> bool {
        self.options.extract_table_as_cells
    }

    /// Whether reconstructed table HTML should be exposed as element metadata.
    pub fn infers_table_structure(&self) -> bool {
        self.options.infer_table_structure || self.options.extract_table_as_cells
    }

    fn infer_table_structure(
        &mut self,
        image: &DynamicImage,
        words: &[OcrWord],
    ) -> Result<Option<TableOcr>, LayoutError> {
        let model_path = match self.options.table_structure_model_path.clone() {
            Some(path) => path,
            None => {
                super::model_cache::default_table_model().map_err(LayoutError::ModelDownload)?
            }
        };
        if self.table_model.is_none() {
            self.table_model = Some(TableTransformerModel::load(
                &self._environment,
                &model_path,
                self.intra_threads,
            )?);
        }
        self.table_model
            .as_mut()
            .map(|model| model.infer(image, words))
            .transpose()
            .map(Option::flatten)
    }

    /// Run YOLOX inference on an image file and return ordered layout boxes.
    pub fn detect_file(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<Vec<LayoutDetection>, LayoutError> {
        let image = image::open(path).map_err(LayoutError::InvalidImage)?;
        self.detect(&image)
    }

    /// Run YOLOX inference on a decoded image.
    pub fn detect(&mut self, image: &DynamicImage) -> Result<Vec<LayoutDetection>, LayoutError> {
        let (input, ratio) = preprocess(image);
        let tensor =
            Tensor::from_array(([1, 3, INPUT_HEIGHT, INPUT_WIDTH], input.into_boxed_slice()))
                .map_err(LayoutError::Runtime)?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(LayoutError::Runtime)?;
        let output = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| LayoutError::InvalidModel("model has no outputs".to_owned()))?;
        let (shape, values) = output
            .try_extract_tensor::<f32>()
            .map_err(LayoutError::Runtime)?;
        let Some(&features) = shape.last() else {
            return Err(LayoutError::InvalidModel(
                "output is not a rank-3 tensor".to_owned(),
            ));
        };
        if shape.len() != 3 || shape[0] != 1 || features != (5 + CLASS_COUNT) as i64 {
            return Err(LayoutError::InvalidModel(format!(
                "expected [1, candidates, {}] output, received {shape:?}",
                5 + CLASS_COUNT
            )));
        }
        let candidate_count = usize::try_from(shape[1])
            .map_err(|_| LayoutError::InvalidModel("negative candidate dimension".to_owned()))?;
        let expected_candidates = [8usize, 16, 32]
            .into_iter()
            .map(|stride| (INPUT_HEIGHT / stride) * (INPUT_WIDTH / stride))
            .sum::<usize>();
        if candidate_count != expected_candidates {
            return Err(LayoutError::InvalidModel(format!(
                "expected {expected_candidates} candidates for the 1024×768 YOLOX input, received {candidate_count}"
            )));
        }
        if values.len() != candidate_count.saturating_mul(features as usize) {
            return Err(LayoutError::InvalidModel(
                "output tensor size does not match shape".to_owned(),
            ));
        }
        let is_quantized_model = self
            .options
            .model_path
            .to_string_lossy()
            .contains("quantized");
        let score_threshold = if is_quantized_model {
            0.07
        } else {
            self.options.score_threshold
        };
        let nms_threshold = if is_quantized_model {
            0.0
        } else {
            self.options.nms_threshold
        };
        let mut candidates = Vec::new();
        for (index, row) in values.chunks_exact(features as usize).enumerate() {
            let (class_id, class_score) = row[5..].iter().copied().enumerate().fold(
                (0, f32::NEG_INFINITY),
                |best, (class_id, score)| {
                    if score > best.1 {
                        (class_id, score)
                    } else {
                        best
                    }
                },
            );
            let confidence = row[4] * class_score;
            if !confidence.is_finite() || confidence <= score_threshold {
                continue;
            }
            let (center_x, center_y, width, height) = decode_yolox(index, row);
            if !center_x.is_finite()
                || !center_y.is_finite()
                || !width.is_finite()
                || !height.is_finite()
                || width <= 0.0
                || height <= 0.0
            {
                continue;
            }
            let bounds = [
                (center_x - width / 2.0) / ratio,
                (center_y - height / 2.0) / ratio,
                (center_x + width / 2.0) / ratio,
                (center_y + height / 2.0) / ratio,
            ];
            if bounds.iter().any(|coordinate| !coordinate.is_finite()) {
                continue;
            }
            candidates.push(LayoutDetection {
                bounds,
                category: LABELS[class_id],
                confidence,
            });
        }
        let mut detections = suppress_overlaps(candidates, nms_threshold);
        detections.sort_by(|left, right| left.bounds[1].total_cmp(&right.bounds[1]));
        Ok(detections)
    }
}

fn preprocess(image: &DynamicImage) -> (Vec<f32>, f32) {
    let rgb = image.to_rgb8();
    let (width, height) = rgb.dimensions();
    let ratio = (INPUT_HEIGHT as f32 / height as f32).min(INPUT_WIDTH as f32 / width as f32);
    let resized_width = (width as f32 * ratio) as u32;
    let resized_height = (height as f32 * ratio) as u32;
    let resized =
        image::imageops::resize(&rgb, resized_width, resized_height, FilterType::Triangle);
    let mut tensor = vec![114.0; 3 * INPUT_HEIGHT * INPUT_WIDTH];
    for y in 0..resized_height as usize {
        for x in 0..resized_width as usize {
            let pixel = resized.get_pixel(x as u32, y as u32).0;
            let position = y * INPUT_WIDTH + x;
            for (channel, value) in pixel.into_iter().enumerate() {
                tensor[channel * INPUT_HEIGHT * INPUT_WIDTH + position] = f32::from(value);
            }
        }
    }
    (tensor, ratio)
}

fn decode_yolox(index: usize, prediction: &[f32]) -> (f32, f32, f32, f32) {
    let mut offset = index;
    for stride in [8usize, 16, 32] {
        let grid_width = INPUT_WIDTH / stride;
        let grid_height = INPUT_HEIGHT / stride;
        let size = grid_width * grid_height;
        if offset < size {
            let grid_x = offset % grid_width;
            let grid_y = offset / grid_width;
            return (
                (prediction[0] + grid_x as f32) * stride as f32,
                (prediction[1] + grid_y as f32) * stride as f32,
                prediction[2].exp() * stride as f32,
                prediction[3].exp() * stride as f32,
            );
        }
        offset -= size;
    }
    (prediction[0], prediction[1], prediction[2], prediction[3])
}

fn suppress_overlaps(candidates: Vec<LayoutDetection>, threshold: f32) -> Vec<LayoutDetection> {
    let mut candidates = candidates;
    candidates.sort_by(|left, right| right.confidence.total_cmp(&left.confidence));
    let mut selected: Vec<LayoutDetection> = Vec::new();
    'candidate: for detection in candidates {
        for kept in &selected {
            if intersection_over_union(detection.bounds, kept.bounds) > threshold {
                continue 'candidate;
            }
        }
        selected.push(detection);
    }
    selected
}

fn intersection_over_union(left: [f32; 4], right: [f32; 4]) -> f32 {
    let width = (left[2].min(right[2]) - left[0].max(right[0]) + 1.0).max(0.0);
    let height = (left[3].min(right[3]) - left[1].max(right[1]) + 1.0).max(0.0);
    let intersection = width * height;
    let area_left = (left[2] - left[0] + 1.0) * (left[3] - left[1] + 1.0);
    let area_right = (right[2] - right[0] + 1.0) * (right[3] - right[1] + 1.0);
    intersection / (area_left + area_right - intersection).max(f32::EPSILON)
}
