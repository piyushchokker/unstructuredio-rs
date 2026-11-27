//! Image partitioning through OCR, with optional YOLOX layout analysis.
//!
//! The parser and metadata handling are implemented in Rust. OCR requires a
//! system Tesseract installation and its language data files.

use crate::documents::coordinates::CoordinateSystem;
use crate::documents::elements::{CoordinatesMetadata, Element, ElementType};
use crate::partition::text::partition_text;
use chrono::{DateTime, Local};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::process::Command;

/// Options for image OCR.
#[derive(Clone, Debug)]
pub struct ImageOptions {
    /// OCR implementation. Tesseract remains the default; `Ocrs` is enabled by
    /// the optional `ocr-ocrs` feature.
    pub engine: OcrEngine,
    /// Tesseract languages, for example `eng` or `eng+deu`; supported names
    /// and ISO codes are normalized before invoking Tesseract.
    pub languages: String,
    /// Explicitly declared document languages to serialize in element metadata.
    /// OCR engine configuration alone does not imply declared language metadata.
    pub document_languages: Option<Vec<String>>,
    /// Override the source modification timestamp written to element metadata.
    pub metadata_last_modified: Option<String>,
    /// Page number assigned to the first page or image frame.
    pub starting_page_number: u32,
    /// Append a `PageBreak` element after each page or image frame with OCR output.
    pub include_page_breaks: bool,
    /// Extract inline `label: value` or `label=value` pairs from OCR lines.
    pub extract_forms: bool,
    /// Exclude detected table regions from visual form extraction.
    pub form_extraction_skip_tables: bool,
    /// Executable name or path. Defaults to `tesseract` on `PATH`.
    pub executable: std::ffi::OsString,
    /// Ocrs RTen text-detection model override; otherwise downloaded on first use.
    pub ocrs_detection_model: Option<std::path::PathBuf>,
    /// Ocrs RTen text-recognition model override; otherwise downloaded on first use.
    pub ocrs_recognition_model: Option<std::path::PathBuf>,
}

/// OCR implementation used for image and rendered PDF pages.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum OcrEngine {
    /// Invoke Tesseract and use hOCR character boxes and confidence scores.
    #[default]
    Tesseract,
    /// Run the Latin-script Ocrs models through RTen without Python or Tesseract.
    Ocrs,
    /// Run PaddleOCR models through a native Rust ONNX inference engine.
    Paddle,
}

impl Default for ImageOptions {
    fn default() -> Self {
        Self {
            engine: OcrEngine::Tesseract,
            languages: "eng".to_owned(),
            document_languages: None,
            metadata_last_modified: None,
            starting_page_number: 1,
            include_page_breaks: false,
            extract_forms: false,
            form_extraction_skip_tables: true,
            executable: "tesseract".into(),
            ocrs_detection_model: None,
            ocrs_recognition_model: None,
        }
    }
}

/// Errors from image OCR.
#[derive(Debug)]
pub enum ImagePartitionError {
    Io(std::io::Error),
    UnsupportedImage,
    EngineUnavailable(std::io::Error),
    EngineFailed(String),
    OcrsFeatureDisabled,
    OcrsModelsRequired,
    OcrsFailed(String),
    PaddleFeatureDisabled,
    PaddleFailed(String),
    InvalidConfiguration(String),
    InvalidImage(String),
    InvalidOutput,
    Layout(String),
}

impl std::fmt::Display for ImagePartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not inspect image file: {error}"),
            Self::UnsupportedImage => f.write_str("could not identify a supported image format"),
            Self::EngineUnavailable(error) => write!(
                f,
                "could not start Tesseract OCR (install Tesseract and its language data): {error}"
            ),
            Self::EngineFailed(message) => write!(f, "Tesseract OCR failed: {message}"),
            Self::OcrsFeatureDisabled => write!(
                f,
                "Ocrs OCR requires compiling with the ocr-ocrs Cargo feature"
            ),
            Self::OcrsModelsRequired => {
                write!(f, "Ocrs OCR requires detection and recognition RTen models")
            }
            Self::OcrsFailed(message) => write!(f, "Ocrs OCR failed: {message}"),
            Self::PaddleFeatureDisabled => {
                f.write_str("Paddle OCR requires compiling with the ocr-paddle Cargo feature")
            }
            Self::PaddleFailed(message) => write!(f, "Paddle OCR failed: {message}"),
            Self::InvalidConfiguration(message) => {
                write!(f, "invalid image OCR configuration: {message}")
            }
            Self::InvalidImage(message) => write!(f, "could not decode image for OCR: {message}"),
            Self::InvalidOutput => f.write_str("Tesseract returned non-UTF-8 output"),
            Self::Layout(error) => write!(f, "image layout analysis failed: {error}"),
        }
    }
}

/// Run YOLOX layout detection before OCR on a raster image file.
///
/// Requires the crate's `layout-onnx` feature and the configured ONNX Runtime
/// shared library.
#[cfg(feature = "layout-onnx")]
pub fn partition_image_file_with_layout(
    path: impl AsRef<Path>,
    ocr_options: &ImageOptions,
    layout_options: &crate::partition::layout::LayoutOptions,
) -> Result<Vec<Element>, ImagePartitionError> {
    let path = path.as_ref();
    let mut detector = crate::partition::layout::LayoutDetector::load(layout_options.clone())
        .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
    let mut full_page_ocr_session = OcrsSession::default();
    let scratch = TemporaryImageDirectory::new().map_err(ImagePartitionError::Io)?;
    let modified = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|value| {
            DateTime::<Local>::from(value)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string()
        });

    let mut elements = if matches!(image_extension_for_file(path), Some("tif" | "tiff")) {
        partition_tiff_file_with_layout(
            path,
            ocr_options,
            &mut detector,
            &mut full_page_ocr_session,
            &scratch.0,
        )?
    } else {
        match image_extension_for_file(path) {
            Some("gif") => {
                use image::AnimationDecoder;
                use std::io::BufReader;
                let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
                let decoder = image::codecs::gif::GifDecoder::new(BufReader::new(file))
                    .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
                partition_animation_frames(
                    decoder.into_frames(),
                    &mut detector,
                    ocr_options,
                    &scratch.0,
                    image_mime_type(path),
                    &mut full_page_ocr_session,
                )?
            }
            Some("png" | "apng") => {
                use std::io::BufReader;
                let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
                let decoder = image::codecs::png::PngDecoder::new(BufReader::new(file))
                    .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
                if decoder
                    .is_apng()
                    .map_err(|error| ImagePartitionError::Layout(error.to_string()))?
                {
                    use image::AnimationDecoder;
                    partition_animation_frames(
                        decoder
                            .apng()
                            .map_err(|error| ImagePartitionError::Layout(error.to_string()))?
                            .into_frames(),
                        &mut detector,
                        ocr_options,
                        &scratch.0,
                        image_mime_type(path),
                        &mut full_page_ocr_session,
                    )?
                } else {
                    let image = image::DynamicImage::from_decoder(decoder)
                        .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
                    partition_single_layout_image(
                        &image,
                        &mut detector,
                        ocr_options,
                        &scratch.0,
                        image_mime_type(path),
                        &mut full_page_ocr_session,
                    )?
                }
            }
            Some("webp") => {
                use image::AnimationDecoder;
                use std::io::BufReader;
                let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
                let decoder = image::codecs::webp::WebPDecoder::new(BufReader::new(file))
                    .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
                if decoder.has_animation() {
                    partition_animation_frames(
                        decoder.into_frames(),
                        &mut detector,
                        ocr_options,
                        &scratch.0,
                        image_mime_type(path),
                        &mut full_page_ocr_session,
                    )?
                } else {
                    let image = open_image_file(path)
                        .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
                    partition_single_layout_image(
                        &image,
                        &mut detector,
                        ocr_options,
                        &scratch.0,
                        image_mime_type(path),
                        &mut full_page_ocr_session,
                    )?
                }
            }
            _ => {
                let image = open_image_file(path)
                    .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
                partition_single_layout_image(
                    &image,
                    &mut detector,
                    ocr_options,
                    &scratch.0,
                    image_mime_type(path),
                    &mut full_page_ocr_session,
                )?
            }
        }
    };
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        element.metadata_mut().set_filename(Some(path));
        set_image_last_modified(element, modified.as_deref());
    }
    if ocr_options.extract_forms {
        let forms = crate::partition::forms::elements_from_visual_form_pairs_by_page(
            &elements,
            ocr_options.form_extraction_skip_tables,
        );
        elements.extend(forms);
    }
    elements = finalize_image_pages(
        elements,
        ocr_options.starting_page_number,
        ocr_options.include_page_breaks,
    );
    apply_metadata_last_modified(&mut elements, ocr_options.metadata_last_modified.as_deref());
    crate::partition::language::apply_document_language_metadata(
        &mut elements,
        ocr_options.document_languages.as_deref(),
    );
    Ok(elements)
}

#[cfg(feature = "layout-onnx")]
fn partition_single_layout_image(
    image: &image::DynamicImage,
    detector: &mut crate::partition::layout::LayoutDetector,
    ocr_options: &ImageOptions,
    scratch_dir: &Path,
    filetype: &str,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    partition_layout_and_full_page_ocr(
        image,
        detector,
        ocr_options,
        scratch_dir,
        filetype,
        1,
        ocr_session,
    )
}

#[cfg(feature = "layout-onnx")]
fn partition_layout_and_full_page_ocr(
    image: &image::DynamicImage,
    detector: &mut crate::partition::layout::LayoutDetector,
    ocr_options: &ImageOptions,
    scratch_dir: &Path,
    filetype: &str,
    page_number: u32,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    let layout_elements = crate::partition::layout::partition_layout_image_filtered(
        image,
        detector,
        ocr_options,
        scratch_dir,
        filetype,
        Some(page_number),
        crate::partition::layout::LayoutFilter {
            supplement_with_full_page_ocr: true,
            ..crate::partition::layout::LayoutFilter::default()
        },
    )
    .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
    let page_path = scratch_dir.join(format!("full-page-ocr-{page_number}.png"));
    image.save(&page_path).map_err(|error| {
        ImagePartitionError::Layout(format!("could not save page for OCR: {error}"))
    })?;
    let mut page_ocr_options = ocr_options.clone();
    page_ocr_options.starting_page_number = 1;
    page_ocr_options.include_page_breaks = false;
    page_ocr_options.extract_forms = false;
    page_ocr_options.metadata_last_modified = None;
    let mut page_elements =
        partition_image_file_with_session(&page_path, &page_ocr_options, ocr_session)?;
    for element in &mut page_elements {
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filename", "null");
        let _ = metadata.set_json("file_directory", "null");
        let _ = metadata.set_json("last_modified", "null");
        if let Ok(value) = serde_json::to_string(filetype) {
            let _ = metadata.set_json("filetype", &value);
        }
        let _ = metadata.set_json("page_number", &page_number.to_string());
    }
    let mut elements = crate::partition::pdf::merge_native_and_layout(
        page_elements,
        layout_elements,
        (image.width(), image.height()),
    );
    push_image_page_sentinel(&mut elements, page_number, ocr_options.include_page_breaks);
    Ok(elements)
}

#[cfg(feature = "layout-onnx")]
fn partition_animation_frames(
    frames: impl Iterator<Item = image::ImageResult<image::Frame>>,
    detector: &mut crate::partition::layout::LayoutDetector,
    ocr_options: &ImageOptions,
    scratch_dir: &Path,
    filetype: &str,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    let mut elements = Vec::new();
    for (index, frame) in frames.enumerate() {
        let frame = frame.map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
        let image = image::DynamicImage::ImageRgba8(frame.into_buffer());
        let page_number = u32::try_from(index).unwrap_or(u32::MAX).saturating_add(1);
        elements.extend(partition_layout_and_full_page_ocr(
            &image,
            detector,
            ocr_options,
            scratch_dir,
            filetype,
            page_number,
            ocr_session,
        )?);
    }
    Ok(elements)
}

#[cfg(feature = "layout-onnx")]
fn partition_tiff_file_with_layout(
    path: &Path,
    ocr_options: &ImageOptions,
    detector: &mut crate::partition::layout::LayoutDetector,
    ocr_session: &mut OcrsSession,
    scratch_dir: &Path,
) -> Result<Vec<Element>, ImagePartitionError> {
    use std::io::BufReader;
    let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
    let mut decoder = tiff::decoder::Decoder::new(BufReader::new(file))
        .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
    let mut elements = Vec::new();
    let mut page_number = 1u32;
    loop {
        let (width, height) = decoder
            .dimensions()
            .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
        let color_type = decoder
            .colortype()
            .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
        let mut decoded = tiff::decoder::DecodingResult::U8(Vec::new());
        let layout = decoder
            .read_image_to_buffer(&mut decoded)
            .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
        if decoded_buffer_bytes(&mut decoded) < layout.complete_len {
            return Err(ImagePartitionError::Layout(
                "TIFF decoder returned an incomplete planar image".to_owned(),
            ));
        }
        let decoded = interleave_tiff_planes(width, height, layout, decoded)?;
        let image = tiff_frame_to_image(width, height, color_type, decoded)?;
        elements.extend(partition_layout_and_full_page_ocr(
            &image,
            detector,
            ocr_options,
            scratch_dir,
            image_mime_type(path),
            page_number,
            ocr_session,
        )?);
        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|error| ImagePartitionError::Layout(error.to_string()))?;
        page_number = page_number.saturating_add(1);
    }
    Ok(elements)
}

#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
fn decoded_buffer_bytes(decoded: &mut tiff::decoder::DecodingResult) -> usize {
    decoded.as_buffer(0).byte_len()
}

#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
fn interleave_tiff_planes(
    width: u32,
    height: u32,
    layout: tiff::decoder::BufferLayoutPreference,
    decoded: tiff::decoder::DecodingResult,
) -> Result<tiff::decoder::DecodingResult, ImagePartitionError> {
    use tiff::decoder::DecodingResult;
    if layout.planes <= 1 {
        return Ok(decoded);
    }
    let invalid = || ImagePartitionError::InvalidImage("unsupported planar TIFF layout".to_owned());
    let channels = layout.planes;
    let width = usize::try_from(width).map_err(|_| invalid())?;
    let height = usize::try_from(height).map_err(|_| invalid())?;
    let pixels = width.checked_mul(height).ok_or_else(invalid)?;
    match decoded {
        DecodingResult::U8(data) => {
            let row_stride = layout.row_stride.map_or(width, |stride| stride.get());
            let plane_stride = layout.plane_stride.map_or(pixels, |stride| stride.get());
            let data =
                interleave_plane_samples(&data, width, height, channels, row_stride, plane_stride)
                    .ok_or_else(invalid)?;
            Ok(DecodingResult::U8(data))
        }
        DecodingResult::U16(data) => {
            let row_stride = layout.row_stride.map_or(width * 2, |stride| stride.get());
            let plane_stride = layout
                .plane_stride
                .map_or(pixels * 2, |stride| stride.get());
            if !row_stride.is_multiple_of(2) || !plane_stride.is_multiple_of(2) {
                return Err(invalid());
            }
            let data = interleave_plane_samples(
                &data,
                width,
                height,
                channels,
                row_stride / 2,
                plane_stride / 2,
            )
            .ok_or_else(invalid)?;
            Ok(DecodingResult::U16(data))
        }
        _ => Err(invalid()),
    }
}

#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
fn interleave_plane_samples<T: Copy>(
    data: &[T],
    width: usize,
    height: usize,
    channels: usize,
    row_stride: usize,
    plane_stride: usize,
) -> Option<Vec<T>> {
    let mut interleaved = Vec::with_capacity(width.checked_mul(height)?.checked_mul(channels)?);
    for y in 0..height {
        for x in 0..width {
            for plane in 0..channels {
                let index = plane
                    .checked_mul(plane_stride)?
                    .checked_add(y.checked_mul(row_stride)?)?
                    .checked_add(x)?;
                interleaved.push(*data.get(index)?);
            }
        }
    }
    Some(interleaved)
}

#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
fn tiff_frame_to_image(
    width: u32,
    height: u32,
    color_type: tiff::ColorType,
    decoded: tiff::decoder::DecodingResult,
) -> Result<image::DynamicImage, ImagePartitionError> {
    use image::{DynamicImage, ImageBuffer};
    let invalid =
        || ImagePartitionError::InvalidImage("unsupported TIFF frame pixel format".to_owned());
    match (color_type, decoded) {
        (tiff::ColorType::Gray(8), tiff::decoder::DecodingResult::U8(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageLuma8)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::Gray(16), tiff::decoder::DecodingResult::U16(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageLuma16)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::GrayA(8), tiff::decoder::DecodingResult::U8(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageLumaA8)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::GrayA(16), tiff::decoder::DecodingResult::U16(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageLumaA16)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::RGB(8), tiff::decoder::DecodingResult::U8(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageRgb8)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::RGB(16), tiff::decoder::DecodingResult::U16(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageRgb16)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::RGBA(8), tiff::decoder::DecodingResult::U8(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageRgba8)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::RGBA(16), tiff::decoder::DecodingResult::U16(data)) => {
            ImageBuffer::from_raw(width, height, data)
                .map(DynamicImage::ImageRgba16)
                .ok_or_else(invalid)
        }
        (tiff::ColorType::CMYK(8), tiff::decoder::DecodingResult::U8(data)) => {
            cmyk_tiff_image(width, height, data, None, 255, invalid)
        }
        (tiff::ColorType::CMYK(16), tiff::decoder::DecodingResult::U16(data)) => {
            cmyk_tiff_image(width, height, data, None, 65_535, invalid)
        }
        (tiff::ColorType::CMYKA(8), tiff::decoder::DecodingResult::U8(data)) => {
            cmyk_tiff_image(width, height, data, Some(4), 255, invalid)
        }
        (tiff::ColorType::CMYKA(16), tiff::decoder::DecodingResult::U16(data)) => {
            cmyk_tiff_image(width, height, data, Some(4), 65_535, invalid)
        }
        _ => Err(invalid()),
    }
}

#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
fn cmyk_tiff_image<T>(
    width: u32,
    height: u32,
    data: Vec<T>,
    alpha_channel: Option<usize>,
    channel_max: u32,
    invalid: impl Fn() -> ImagePartitionError,
) -> Result<image::DynamicImage, ImagePartitionError>
where
    T: Copy + Into<u32>,
{
    use image::{DynamicImage, ImageBuffer, Rgb, Rgba};
    let channel_count = if alpha_channel.is_some() { 5 } else { 4 };
    if !data.len().is_multiple_of(channel_count) {
        return Err(invalid());
    }
    let mut rgb = if alpha_channel.is_none() {
        Vec::with_capacity(data.len() / channel_count * 3)
    } else {
        Vec::new()
    };
    let mut rgba = alpha_channel.map(|_| Vec::with_capacity(data.len() / channel_count * 4));
    for pixel in data.chunks_exact(channel_count) {
        let cyan = pixel[0].into().min(channel_max);
        let magenta = pixel[1].into().min(channel_max);
        let yellow = pixel[2].into().min(channel_max);
        let black = pixel[3].into().min(channel_max);
        let convert = |value: u32| -> u8 {
            let channel = (u64::from(channel_max - value) * u64::from(channel_max - black))
                / u64::from(channel_max);
            (channel * 255 / u64::from(channel_max)) as u8
        };
        let channels = [convert(cyan), convert(magenta), convert(yellow)];
        if let Some(rgba) = &mut rgba {
            rgb.extend(channels);
            let alpha = u64::from(pixel[4].into().min(channel_max)) * 255 / u64::from(channel_max);
            rgba.extend([channels[0], channels[1], channels[2], alpha as u8]);
        } else {
            rgb.extend(channels);
        }
    }
    if let Some(rgba) = rgba {
        ImageBuffer::<Rgba<u8>, _>::from_raw(width, height, rgba)
            .map(DynamicImage::ImageRgba8)
            .ok_or_else(invalid)
    } else {
        ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
            .map(DynamicImage::ImageRgb8)
            .ok_or_else(invalid)
    }
}

#[cfg(feature = "layout-onnx")]
fn set_image_last_modified(element: &mut Element, modified: Option<&str>) {
    if let Some(modified) = modified
        && let Ok(value) = serde_json::to_string(modified)
    {
        let _ = element.metadata_mut().set_json("last_modified", &value);
    }
}

/// Run optional YOLOX layout detection on in-memory raster image bytes.
#[cfg(feature = "layout-onnx")]
pub fn partition_image_with_layout(
    data: &[u8],
    filename: Option<&Path>,
    ocr_options: &ImageOptions,
    layout_options: &crate::partition::layout::LayoutOptions,
) -> Result<Vec<Element>, ImagePartitionError> {
    let extension = image_extension(data).ok_or(ImagePartitionError::UnsupportedImage)?;
    let path = std::env::temp_dir().join(format!(
        "unstructured-rs-image-{}.{}",
        uuid::Uuid::new_v4(),
        extension
    ));
    let _cleanup = TemporaryImage(path.clone());
    std::fs::write(&path, data).map_err(ImagePartitionError::Io)?;
    let mut elements = partition_image_file_with_layout(&path, ocr_options, layout_options)?;
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filename", "null");
        let _ = metadata.set_json("file_directory", "null");
        let _ = metadata.set_json("last_modified", "null");
        if let Some(filename) = filename {
            metadata.set_filename(Some(filename));
        }
    }
    apply_metadata_last_modified(&mut elements, ocr_options.metadata_last_modified.as_deref());
    Ok(elements)
}

impl std::error::Error for ImagePartitionError {}

/// Partition image bytes without requiring the caller to create a temporary file.
///
/// When built with `layout-onnx`, this uses layout detection automatically,
/// downloading the pinned default model on first use when no local model is
/// configured. The temporary file is removed before this function returns.
pub fn partition_image(
    data: &[u8],
    filename: Option<&Path>,
    options: &ImageOptions,
) -> Result<Vec<Element>, ImagePartitionError> {
    let extension = image_extension(data).ok_or(ImagePartitionError::UnsupportedImage)?;
    let path = std::env::temp_dir().join(format!(
        "unstructured-rs-image-{}.{}",
        uuid::Uuid::new_v4(),
        extension
    ));
    let _cleanup = TemporaryImage(path.clone());
    std::fs::write(&path, data).map_err(ImagePartitionError::Io)?;
    let mut elements = partition_image_file(&path, options)?;
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filename", "null");
        let _ = metadata.set_json("file_directory", "null");
        let _ = metadata.set_json("last_modified", "null");
        if let Some(filename) = filename {
            metadata.set_filename(Some(filename));
        }
    }
    apply_metadata_last_modified(&mut elements, options.metadata_last_modified.as_deref());
    Ok(elements)
}

/// OCR image bytes without running layout detection.
pub fn partition_image_ocr_only(
    data: &[u8],
    filename: Option<&Path>,
    options: &ImageOptions,
) -> Result<Vec<Element>, ImagePartitionError> {
    let extension = image_extension(data).ok_or(ImagePartitionError::UnsupportedImage)?;
    let path = std::env::temp_dir().join(format!(
        "unstructured-rs-image-{}.{}",
        uuid::Uuid::new_v4(),
        extension
    ));
    let _cleanup = TemporaryImage(path.clone());
    std::fs::write(&path, data).map_err(ImagePartitionError::Io)?;
    let mut elements = partition_image_file_ocr_only(&path, options)?;
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        let metadata = element.metadata_mut();
        let _ = metadata.set_json("filename", "null");
        let _ = metadata.set_json("file_directory", "null");
        let _ = metadata.set_json("last_modified", "null");
        if let Some(filename) = filename {
            metadata.set_filename(Some(filename));
        }
    }
    apply_metadata_last_modified(&mut elements, options.metadata_last_modified.as_deref());
    Ok(elements)
}

struct TemporaryImage(std::path::PathBuf);

impl Drop for TemporaryImage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(feature = "layout-onnx")]
struct TemporaryImageDirectory(std::path::PathBuf);

#[cfg(feature = "layout-onnx")]
impl TemporaryImageDirectory {
    fn new() -> std::io::Result<Self> {
        for _ in 0..4 {
            let path = std::env::temp_dir().join(format!(
                "unstructured-rs-image-layout-{}",
                uuid::Uuid::new_v4()
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique temporary image directory",
        ))
    }
}

#[cfg(feature = "layout-onnx")]
impl Drop for TemporaryImageDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn image_extension(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("jpg")
    } else if data.starts_with(b"II*\0") || data.starts_with(b"MM\0*") {
        Some("tiff")
    } else if data.starts_with(b"BM") {
        Some("bmp")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("gif")
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("webp")
    } else if data.first() == Some(&b'P')
        && data.get(1).is_some_and(|kind| matches!(*kind, b'1'..=b'7'))
        && data.get(2).is_some_and(u8::is_ascii_whitespace)
    {
        match data[1] {
            b'1' | b'4' => Some("pbm"),
            b'2' | b'5' => Some("pgm"),
            b'3' | b'6' => Some("ppm"),
            b'7' => Some("pam"),
            _ => Some("pnm"),
        }
    } else {
        None
    }
}

fn hocr_bbox(title: Option<&str>) -> Option<[i64; 4]> {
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

fn hocr_confidence(title: &str) -> Option<f32> {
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

pub(crate) fn tesseract_character_confidence_threshold() -> Result<f32, ImagePartitionError> {
    match std::env::var("TESSERACT_CHARACTER_CONFIDENCE_THRESHOLD") {
        Ok(value) => value.parse::<f32>().map_err(|_| {
            ImagePartitionError::InvalidConfiguration(
                "TESSERACT_CHARACTER_CONFIDENCE_THRESHOLD must be a number".to_owned(),
            )
        }),
        Err(std::env::VarError::NotPresent) => Ok(0.0),
        Err(std::env::VarError::NotUnicode(_)) => Err(ImagePartitionError::InvalidConfiguration(
            "TESSERACT_CHARACTER_CONFIDENCE_THRESHOLD must be valid Unicode".to_owned(),
        )),
    }
}

pub(crate) fn scale_hocr_bounds(bounds: [i64; 4], zoom: f64) -> [i64; 4] {
    if zoom <= 0.0 || zoom == 1.0 {
        return bounds;
    }
    bounds.map(|coordinate| (coordinate as f64 / zoom).round_ties_even() as i64)
}

#[cfg(any(feature = "layout-onnx", feature = "tesseract-resize"))]
pub(crate) fn tesseract_hocr_with_resize(
    path: &Path,
    options: &ImageOptions,
    page_segmentation_mode: &str,
) -> Result<(String, f64), ImagePartitionError> {
    let initial_hocr = run_tesseract_hocr(path, options, page_segmentation_mode)?;
    let document = scraper::Html::parse_document(&initial_hocr);
    let page_selector = scraper::Selector::parse(".ocr_page").expect("static hOCR selector");
    if document.select(&page_selector).count() != 1 {
        return Ok((initial_hocr, 1.0));
    }
    let word_selector = scraper::Selector::parse(".ocrx_word").expect("static hOCR selector");
    let character_selector = scraper::Selector::parse(".ocrx_cinfo").expect("static hOCR selector");
    let confidence_threshold = tesseract_character_confidence_threshold()?;
    let mut text_heights = document
        .select(&word_selector)
        .filter_map(|word| {
            let has_retained_character = word.select(&character_selector).any(|character| {
                character
                    .value()
                    .attr("title")
                    .and_then(hocr_confidence)
                    .is_some_and(|confidence| confidence >= confidence_threshold)
                    && !character.text().collect::<String>().is_empty()
            });
            if !has_retained_character {
                return None;
            }
            let [_, top, _, bottom] = hocr_bbox(word.value().attr("title"))?;
            (bottom > top).then_some((bottom - top) as f64)
        })
        .collect::<Vec<_>>();
    if text_heights.is_empty() {
        return Ok((initial_hocr, 1.0));
    }
    text_heights.sort_by(f64::total_cmp);
    let quantile = float_setting("TESSERACT_TEXT_HEIGHT_QUANTILE", 0.5)?;
    if !(0.0..=1.0).contains(&quantile) {
        return Err(ImagePartitionError::InvalidConfiguration(
            "TESSERACT_TEXT_HEIGHT_QUANTILE must be between 0 and 1".to_owned(),
        ));
    }
    let text_height = interpolated_quantile(&text_heights, quantile);
    let min_height = integer_setting("TESSERACT_MIN_TEXT_HEIGHT", 12)? as f64;
    let max_height = integer_setting("TESSERACT_MAX_TEXT_HEIGHT", 100)? as f64;
    if text_height >= min_height && text_height <= max_height {
        return Ok((initial_hocr, 1.0));
    }

    let image =
        image::open(path).map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
    let pixels = f64::from(image.width()) * f64::from(image.height()) * 32.0;
    let max_zoom = ((2_147_483_647.0 / pixels).sqrt() * 10.0).round_ties_even() / 10.0;
    let desired_zoom =
        ((integer_setting("TESSERACT_OPTIMUM_TEXT_HEIGHT", 20)? as f64 / text_height) * 10.0)
            .round_ties_even()
            / 10.0;
    let zoom = desired_zoom.min(max_zoom).max(0.0);
    let resize_zoom = if zoom > 0.0 { zoom } else { 1.0 };
    let width = (f64::from(image.width()) * resize_zoom)
        .round()
        .clamp(1.0, f64::from(u32::MAX)) as u32;
    let height = (f64::from(image.height()) * resize_zoom)
        .round()
        .clamp(1.0, f64::from(u32::MAX)) as u32;
    let resized = image.resize_exact(width, height, image::imageops::FilterType::CatmullRom);
    let resized_path = std::env::temp_dir().join(format!(
        "unstructured-rs-tesseract-resize-{}.png",
        uuid::Uuid::new_v4()
    ));
    let _cleanup = TemporaryImage(resized_path.clone());
    resized
        .save(&resized_path)
        .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
    let hocr = run_tesseract_hocr(&resized_path, options, page_segmentation_mode)?;
    Ok((hocr, resize_zoom))
}

#[cfg(not(any(feature = "layout-onnx", feature = "tesseract-resize")))]
pub(crate) fn tesseract_hocr_with_resize(
    path: &Path,
    options: &ImageOptions,
    page_segmentation_mode: &str,
) -> Result<(String, f64), ImagePartitionError> {
    Ok((
        run_tesseract_hocr(path, options, page_segmentation_mode)?,
        1.0,
    ))
}

fn run_tesseract_hocr(
    path: &Path,
    options: &ImageOptions,
    page_segmentation_mode: &str,
) -> Result<String, ImagePartitionError> {
    let mut command = Command::new(&options.executable);
    let languages = crate::partition::language::normalize_tesseract_languages(&options.languages);
    command
        .arg(path)
        .arg("stdout")
        .arg("--psm")
        .arg(page_segmentation_mode)
        .arg("-l")
        .arg(languages)
        .arg("-c")
        .arg("hocr_char_boxes=1")
        .arg("hocr");
    if std::env::var_os("OMP_THREAD_LIMIT").is_none() {
        command.env("OMP_THREAD_LIMIT", "1");
    }
    let result = command
        .output()
        .map_err(ImagePartitionError::EngineUnavailable)?;
    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr).trim().to_owned();
        return Err(ImagePartitionError::EngineFailed(if stderr.is_empty() {
            format!("process exited with {}", result.status)
        } else {
            stderr
        }));
    }
    String::from_utf8(result.stdout).map_err(|_| ImagePartitionError::InvalidOutput)
}

#[cfg(any(feature = "layout-onnx", feature = "tesseract-resize"))]
fn float_setting(name: &str, default: f64) -> Result<f64, ImagePartitionError> {
    let value = match std::env::var(name) {
        Ok(value) => value.parse::<f64>().map_err(|_| {
            ImagePartitionError::InvalidConfiguration(format!("{name} must be a number"))
        })?,
        Err(std::env::VarError::NotPresent) => return Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(ImagePartitionError::InvalidConfiguration(format!(
                "{name} must be valid Unicode"
            )));
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ImagePartitionError::InvalidConfiguration(format!(
            "{name} must be finite"
        )))
    }
}

#[cfg(any(feature = "layout-onnx", feature = "tesseract-resize"))]
fn integer_setting(name: &str, default: i64) -> Result<i64, ImagePartitionError> {
    match std::env::var(name) {
        Ok(value) => value.parse::<i64>().map_err(|_| {
            ImagePartitionError::InvalidConfiguration(format!("{name} must be an integer"))
        }),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => Err(ImagePartitionError::InvalidConfiguration(
            format!("{name} must be valid Unicode"),
        )),
    }
}

#[cfg(any(feature = "layout-onnx", feature = "tesseract-resize"))]
fn interpolated_quantile(sorted_values: &[f64], quantile: f64) -> f64 {
    let position = quantile.clamp(0.0, 1.0) * (sorted_values.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction
}

/// Extract line-grouped text and pixel bounding boxes with the selected OCR engine.
///
/// When compiled with `layout-onnx`, layout analysis runs automatically using
/// the pinned downloaded model unless a local model path is configured. Call
/// [`partition_image_file_ocr_only`] to force OCR without layout analysis.
pub fn partition_image_file(
    path: impl AsRef<Path>,
    options: &ImageOptions,
) -> Result<Vec<Element>, ImagePartitionError> {
    let path = path.as_ref();
    #[cfg(feature = "layout-onnx")]
    if let Some(layout_options) = configured_layout_options() {
        return partition_image_file_with_layout(path, options, &layout_options);
    }
    partition_image_file_ocr_only(path, options)
}

/// Extract text and pixel bounding boxes using OCR without layout detection.
pub fn partition_image_file_ocr_only(
    path: impl AsRef<Path>,
    options: &ImageOptions,
) -> Result<Vec<Element>, ImagePartitionError> {
    let mut ocr_session = OcrsSession::default();
    let mut elements = partition_image_file_with_session(path, options, &mut ocr_session)?;
    if options.extract_forms {
        let forms = crate::partition::forms::elements_from_visual_form_pairs_by_page(
            &elements,
            options.form_extraction_skip_tables,
        );
        elements.extend(forms);
    }
    let mut elements = finalize_image_pages(
        elements,
        options.starting_page_number,
        options.include_page_breaks,
    );
    apply_metadata_last_modified(&mut elements, options.metadata_last_modified.as_deref());
    crate::partition::language::apply_document_language_metadata(
        &mut elements,
        options.document_languages.as_deref(),
    );
    Ok(elements)
}

fn finalize_image_pages(
    elements: Vec<Element>,
    starting_page_number: u32,
    include_page_breaks: bool,
) -> Vec<Element> {
    let offset = i64::from(starting_page_number) - 1;
    let mut pages = BTreeMap::<i64, Vec<Element>>::new();
    let mut unpaged = Vec::new();
    for mut element in elements {
        let Some(page_number) = element.metadata().page_number() else {
            unpaged.push(element);
            continue;
        };
        let page_number = page_number.saturating_add(offset);
        let _ = element
            .metadata_mut()
            .set_json("page_number", &page_number.to_string());
        let page_elements = pages.entry(page_number).or_default();
        if element.kind() != ElementType::PageBreak {
            page_elements.push(element);
        }
    }
    let mut output = unpaged;
    for (_page_number, page_elements) in pages {
        output.extend(page_elements);
        if include_page_breaks {
            push_image_page_break(&mut output);
        }
    }
    output
}

fn push_image_page_break(elements: &mut Vec<Element>) {
    elements.push(Element::new(ElementType::PageBreak, ""));
}

fn push_image_page_sentinel(elements: &mut Vec<Element>, page_number: u32, enabled: bool) {
    if enabled {
        let mut element = Element::new(ElementType::PageBreak, "");
        let _ = element
            .metadata_mut()
            .set_json("page_number", &page_number.to_string());
        elements.push(element);
    }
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

#[cfg(feature = "layout-onnx")]
fn configured_layout_options() -> Option<crate::partition::layout::LayoutOptions> {
    Some(crate::partition::layout::LayoutOptions::default())
}

pub(crate) fn partition_image_file_with_session(
    path: impl AsRef<Path>,
    options: &ImageOptions,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    let path = path.as_ref();
    #[cfg(not(feature = "ocr-ocrs"))]
    let _ = ocr_session;
    if matches!(options.engine, OcrEngine::Ocrs | OcrEngine::Paddle) {
        #[cfg(feature = "ocr-ocrs")]
        return partition_image_file_ocrs(path, options, ocr_session);
        #[cfg(not(feature = "ocr-ocrs"))]
        return Err(if options.engine == OcrEngine::Paddle {
            ImagePartitionError::PaddleFeatureDisabled
        } else {
            ImagePartitionError::OcrsFeatureDisabled
        });
    }
    let (hocr, zoom) = tesseract_hocr_with_resize(path, options, "3")?;
    let document = scraper::Html::parse_document(&hocr);
    let page_selector = scraper::Selector::parse(".ocr_page").expect("static hOCR selector");
    let line_selector =
        scraper::Selector::parse(".ocr_line, .ocrx_line").expect("static hOCR selector");
    let paragraph_selector = scraper::Selector::parse(".ocr_par").expect("static hOCR selector");
    let word_selector = scraper::Selector::parse(".ocrx_word").expect("static hOCR selector");
    let character_selector = scraper::Selector::parse(".ocrx_cinfo").expect("static hOCR selector");
    let mut lines = BTreeMap::<(u32, i32, i32, i32), OcrLine>::new();
    let mut page_sizes = BTreeMap::<u32, (i64, i64)>::new();
    let confidence_threshold = tesseract_character_confidence_threshold()?;
    for (page_index, page_element) in document.select(&page_selector).enumerate() {
        let page = u32::try_from(page_index + 1).unwrap_or(u32::MAX);
        if let Some(bounds) = hocr_bbox(page_element.value().attr("title")) {
            let [left, top, right, bottom] = scale_hocr_bounds(bounds, zoom);
            page_sizes.insert(
                page,
                (right.saturating_sub(left), bottom.saturating_sub(top)),
            );
        }
        let paragraph_lines = page_element
            .select(&paragraph_selector)
            .map(|paragraph| paragraph.select(&line_selector).collect::<Vec<_>>())
            .filter(|lines| !lines.is_empty())
            .collect::<Vec<_>>();
        let paragraph_lines = if paragraph_lines.is_empty() {
            page_element
                .select(&line_selector)
                .map(|line| vec![line])
                .collect::<Vec<_>>()
        } else {
            paragraph_lines
        };
        let paragraph_lines = if paragraph_lines.is_empty() {
            let words = page_element.select(&word_selector).collect::<Vec<_>>();
            vec![words]
        } else {
            paragraph_lines
        };
        for (paragraph_index, paragraph) in paragraph_lines.into_iter().enumerate() {
            let paragraph_words_by_line = paragraph
                .into_iter()
                .map(|line_element| {
                    let nested_words = line_element.select(&word_selector).collect::<Vec<_>>();
                    let word_elements = if nested_words.is_empty()
                        && line_element
                            .value()
                            .classes()
                            .any(|class| class == "ocrx_word")
                    {
                        vec![line_element]
                    } else {
                        nested_words
                    };
                    word_elements
                        .into_iter()
                        .filter_map(|word| {
                            let bounds =
                                scale_hocr_bounds(hocr_bbox(word.value().attr("title"))?, zoom);
                            let text = word
                                .select(&character_selector)
                                .filter_map(|character| {
                                    let confidence =
                                        hocr_confidence(character.value().attr("title")?)?;
                                    (confidence >= confidence_threshold)
                                        .then(|| character.text().collect::<String>())
                                })
                                .collect::<String>();
                            (!text.is_empty()).then_some((text, bounds))
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let words = paragraph_words_by_line.iter().flatten().collect::<Vec<_>>();
            let text = paragraph_words_by_line
                .iter()
                .map(|line| {
                    line.iter()
                        .map(|(text, _)| text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            if !text.is_empty() {
                let left = words.iter().map(|(_, bounds)| bounds[0]).min().unwrap_or(0);
                let top = words.iter().map(|(_, bounds)| bounds[1]).min().unwrap_or(0);
                let right = words.iter().map(|(_, bounds)| bounds[2]).max().unwrap_or(0);
                let bottom = words.iter().map(|(_, bounds)| bounds[3]).max().unwrap_or(0);
                let paragraph_index = i32::try_from(paragraph_index).unwrap_or(i32::MAX);
                lines.insert(
                    (page, 0, paragraph_index, 0),
                    OcrLine {
                        text,
                        left,
                        top,
                        right,
                        bottom,
                        #[cfg(all(feature = "layout-onnx", feature = "ocr-ocrs"))]
                        words: Vec::new(),
                    },
                );
            }
        }
    }
    let mut elements = Vec::new();
    for ((page, _, _, _), line) in lines {
        // Tesseract's hOCR paragraph is already the grouping boundary. The
        // generic text partitioner's automatic grouper may interpret its line
        // breaks as paragraph boundaries, so flatten wrapped OCR lines here
        // and keep the hOCR paragraph as one element.
        let paragraph = line.text.split_whitespace().collect::<Vec<_>>().join(" ");
        for mut element in partition_text(&paragraph) {
            if let Some((width, height)) = page_sizes.get(&page).copied() {
                element.set_coordinates(CoordinatesMetadata::Present {
                    points: vec![
                        (line.left.into(), line.top.into()),
                        (line.left.into(), line.bottom.into()),
                        (line.right.into(), line.bottom.into()),
                        (line.right.into(), line.top.into()),
                    ],
                    system: CoordinateSystem::pixel(width, height),
                });
            }
            let _ = element
                .metadata_mut()
                .set_json("page_number", &page.to_string());
            elements.push(element);
        }
    }
    let filetype = image_mime_type(path);
    let modified = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|value| {
            DateTime::<Local>::from(value)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string()
        });
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        element.metadata_mut().set_filename(Some(path));
        let _ = element.metadata_mut().set_json(
            "filetype",
            &serde_json::to_string(filetype).unwrap_or_else(|_| "\"image/unknown\"".to_owned()),
        );
        if let Some(modified) = &modified
            && let Ok(json) = serde_json::to_string(modified)
        {
            let _ = element.metadata_mut().set_json("last_modified", &json);
        }
    }
    if options.include_page_breaks {
        for page_number in page_sizes.keys().copied() {
            push_image_page_sentinel(&mut elements, page_number, true);
        }
    }
    Ok(elements)
}

#[cfg(feature = "ocr-ocrs")]
fn partition_image_file_ocrs(
    path: &Path,
    options: &ImageOptions,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    let mut elements = if matches!(image_extension_for_file(path), Some("tif" | "tiff")) {
        partition_tiff_file_with_ocrs(path, options, ocr_session)?
    } else {
        match partition_animated_file_with_ocrs(path, options, ocr_session)? {
            Some(elements) => elements,
            None => {
                let image = open_image_file(path)
                    .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
                let dimensions = (image.width(), image.height());
                let lines = ocr_session.recognize(options, &image)?;
                let mut elements = ocrs_lines_to_elements(lines, dimensions, 1);
                push_image_page_sentinel(&mut elements, 1, options.include_page_breaks);
                elements
            }
        }
    };
    let filetype = image_mime_type(path);
    let modified = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|value| {
            DateTime::<Local>::from(value)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string()
        });
    for element in &mut elements {
        if element.kind() == ElementType::PageBreak {
            continue;
        }
        let metadata = element.metadata_mut();
        metadata.set_filename(Some(path));
        if let Ok(value) = serde_json::to_string(filetype) {
            let _ = metadata.set_json("filetype", &value);
        }
        if let Some(modified) = &modified
            && let Ok(value) = serde_json::to_string(modified)
        {
            let _ = metadata.set_json("last_modified", &value);
        }
    }
    Ok(elements)
}

#[cfg(feature = "ocr-ocrs")]
fn partition_animated_file_with_ocrs(
    path: &Path,
    options: &ImageOptions,
    ocr_session: &mut OcrsSession,
) -> Result<Option<Vec<Element>>, ImagePartitionError> {
    use image::AnimationDecoder;
    use std::io::BufReader;

    let elements = match image_extension_for_file(path) {
        Some("gif") => {
            let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
            let decoder = image::codecs::gif::GifDecoder::new(BufReader::new(file))
                .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
            partition_animation_frames_with_ocrs(decoder.into_frames(), options, ocr_session)?
        }
        Some("webp") => {
            let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
            let decoder = image::codecs::webp::WebPDecoder::new(BufReader::new(file))
                .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
            partition_animation_frames_with_ocrs(decoder.into_frames(), options, ocr_session)?
        }
        Some("png") => {
            let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
            let decoder = image::codecs::png::PngDecoder::new(BufReader::new(file))
                .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
            if decoder
                .is_apng()
                .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?
            {
                let decoder = decoder
                    .apng()
                    .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
                partition_animation_frames_with_ocrs(decoder.into_frames(), options, ocr_session)?
            } else {
                return Ok(None);
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(elements))
}

#[cfg(feature = "ocr-ocrs")]
fn partition_animation_frames_with_ocrs(
    frames: impl Iterator<Item = image::ImageResult<image::Frame>>,
    options: &ImageOptions,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    let mut elements = Vec::new();
    for (index, frame) in frames.enumerate() {
        let frame = frame.map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
        let image = image::DynamicImage::ImageRgba8(frame.into_buffer());
        let dimensions = (image.width(), image.height());
        let page_number = u32::try_from(index).unwrap_or(u32::MAX).saturating_add(1);
        let lines = ocr_session.recognize(options, &image)?;
        elements.extend(ocrs_lines_to_elements(lines, dimensions, page_number));
        push_image_page_sentinel(&mut elements, page_number, options.include_page_breaks);
    }
    Ok(elements)
}

#[cfg(feature = "ocr-ocrs")]
fn partition_tiff_file_with_ocrs(
    path: &Path,
    options: &ImageOptions,
    ocr_session: &mut OcrsSession,
) -> Result<Vec<Element>, ImagePartitionError> {
    use std::io::BufReader;

    let file = std::fs::File::open(path).map_err(ImagePartitionError::Io)?;
    let mut decoder = tiff::decoder::Decoder::new(BufReader::new(file))
        .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
    let mut elements = Vec::new();
    let mut page_number = 1u32;
    loop {
        let (width, height) = decoder
            .dimensions()
            .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
        let color_type = decoder
            .colortype()
            .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
        let mut decoded = tiff::decoder::DecodingResult::U8(Vec::new());
        let layout = decoder
            .read_image_to_buffer(&mut decoded)
            .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
        if decoded_buffer_bytes(&mut decoded) < layout.complete_len {
            return Err(ImagePartitionError::InvalidImage(
                "TIFF decoder returned an incomplete planar image".to_owned(),
            ));
        }
        let decoded = interleave_tiff_planes(width, height, layout, decoded)?;
        let image = tiff_frame_to_image(width, height, color_type, decoded)?;
        let lines = ocr_session.recognize(options, &image)?;
        elements.extend(ocrs_lines_to_elements(lines, (width, height), page_number));
        push_image_page_sentinel(&mut elements, page_number, options.include_page_breaks);
        if !decoder.more_images() {
            break;
        }
        decoder
            .next_image()
            .map_err(|error| ImagePartitionError::InvalidImage(error.to_string()))?;
        page_number = page_number.saturating_add(1);
    }
    Ok(elements)
}

#[cfg(feature = "ocr-ocrs")]
fn ocrs_lines_to_elements(
    lines: Vec<OcrLine>,
    dimensions: (u32, u32),
    page_number: u32,
) -> Vec<Element> {
    lines
        .into_iter()
        .flat_map(|line| {
            partition_text(&line.text)
                .into_iter()
                .map(move |mut element| {
                    element.set_coordinates(CoordinatesMetadata::Present {
                        points: vec![
                            (line.left.into(), line.top.into()),
                            (line.left.into(), line.bottom.into()),
                            (line.right.into(), line.bottom.into()),
                            (line.right.into(), line.top.into()),
                        ],
                        system: CoordinateSystem::pixel(dimensions.0, dimensions.1),
                    });
                    let _ = element
                        .metadata_mut()
                        .set_json("page_number", &page_number.to_string());
                    element
                })
        })
        .collect()
}

#[cfg(feature = "ocr-ocrs")]
pub(crate) struct OcrsEngine {
    engine: NativeOcrEngine,
}

#[cfg(feature = "ocr-ocrs")]
enum NativeOcrEngine {
    Ocrs(ocrs::OcrEngine),
    #[cfg(feature = "ocr-paddle")]
    Paddle(std::sync::Arc<ocr_rs::OcrEngine>),
}

#[cfg(feature = "ocr-paddle")]
static PADDLE_ENGINES: std::sync::OnceLock<
    std::sync::Mutex<
        std::collections::HashMap<
            super::model_cache::PaddleScript,
            std::sync::Arc<ocr_rs::OcrEngine>,
        >,
    >,
> = std::sync::OnceLock::new();

#[derive(Default)]
pub(crate) struct OcrsSession {
    #[cfg(feature = "ocr-ocrs")]
    engine: Option<OcrsEngine>,
    #[cfg(feature = "ocr-ocrs")]
    model_paths: Option<(std::path::PathBuf, std::path::PathBuf)>,
    #[cfg(feature = "ocr-ocrs")]
    engine_kind: Option<OcrEngine>,
    #[cfg(feature = "ocr-paddle")]
    paddle_script: Option<super::model_cache::PaddleScript>,
}

impl OcrsSession {
    #[cfg(feature = "ocr-ocrs")]
    pub(crate) fn recognize(
        &mut self,
        options: &ImageOptions,
        image: &image::DynamicImage,
    ) -> Result<Vec<OcrLine>, ImagePartitionError> {
        #[cfg(feature = "ocr-ocrs")]
        {
            #[cfg(feature = "ocr-paddle")]
            let paddle_script = if options.engine == OcrEngine::Paddle {
                Some(paddle_script_from_languages(&options.languages)?)
            } else {
                None
            };
            let requested_paths = options
                .ocrs_detection_model
                .clone()
                .zip(options.ocrs_recognition_model.clone());
            if self.engine.is_none()
                || self.model_paths != requested_paths
                || self.engine_kind != Some(options.engine)
                || {
                    #[cfg(feature = "ocr-paddle")]
                    {
                        self.paddle_script != paddle_script
                    }
                    #[cfg(not(feature = "ocr-paddle"))]
                    {
                        false
                    }
                }
            {
                #[cfg(feature = "ocr-paddle")]
                let engine = OcrsEngine::load(options)?;
                #[cfg(not(feature = "ocr-paddle"))]
                let engine = OcrsEngine::load(options)?;
                self.engine = Some(engine);
                self.model_paths = requested_paths;
                self.engine_kind = Some(options.engine);
                #[cfg(feature = "ocr-paddle")]
                {
                    self.paddle_script = paddle_script;
                }
            }
            let engine = self
                .engine
                .as_ref()
                .ok_or(ImagePartitionError::OcrsModelsRequired)?;
            engine.recognize(image)
        }
        #[cfg(not(feature = "ocr-ocrs"))]
        {
            let _ = (options, image);
            Err(ImagePartitionError::OcrsFeatureDisabled)
        }
    }
}

#[cfg(feature = "ocr-ocrs")]
impl OcrsEngine {
    #[cfg(feature = "ocr-paddle")]
    pub(crate) fn load(options: &ImageOptions) -> Result<Self, ImagePartitionError> {
        if options.engine == OcrEngine::Paddle {
            let paddle_script = paddle_script_from_languages(&options.languages)?;
            let mut engines = PADDLE_ENGINES
                .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
                .lock()
                .map_err(|error| ImagePartitionError::PaddleFailed(error.to_string()))?;
            if let std::collections::hash_map::Entry::Vacant(entry) = engines.entry(paddle_script) {
                let (detection, recognition, dictionary) =
                    super::model_cache::default_paddle_models(paddle_script)
                        .map_err(ImagePartitionError::PaddleFailed)?;
                let thread_count = paddle_mnn_thread_count();
                let config = ocr_rs::OcrEngineConfig::new()
                    .with_threads(thread_count)
                    .with_precision(ocr_rs::PrecisionMode::Low)
                    .with_parallel(true)
                    .with_min_result_confidence(0.65)
                    .with_det_options(ocr_rs::DetOptions::new().with_max_side_len(960));
                let engine =
                    ocr_rs::OcrEngine::new(detection, recognition, dictionary, Some(config))
                        .map_err(|error| ImagePartitionError::PaddleFailed(error.to_string()))?;
                entry.insert(std::sync::Arc::new(engine));
            }
            let engine = engines.get(&paddle_script).cloned().ok_or_else(|| {
                ImagePartitionError::PaddleFailed(
                    "MNN PaddleOCR model initialization returned no engine".to_owned(),
                )
            })?;
            return Ok(Self {
                engine: NativeOcrEngine::Paddle(engine),
            });
        }
        Self::load_ocrs(options)
    }

    #[cfg(not(feature = "ocr-paddle"))]
    pub(crate) fn load(options: &ImageOptions) -> Result<Self, ImagePartitionError> {
        if options.engine == OcrEngine::Paddle {
            return Err(ImagePartitionError::PaddleFeatureDisabled);
        }
        Self::load_ocrs(options)
    }

    fn load_ocrs(options: &ImageOptions) -> Result<Self, ImagePartitionError> {
        let defaults =
            if options.ocrs_detection_model.is_none() || options.ocrs_recognition_model.is_none() {
                Some(
                    super::model_cache::default_ocrs_models()
                        .map_err(ImagePartitionError::OcrsFailed)?,
                )
            } else {
                None
            };
        let detection_path = options
            .ocrs_detection_model
            .as_deref()
            .or_else(|| defaults.as_ref().map(|models| models.0.as_path()))
            .ok_or(ImagePartitionError::OcrsModelsRequired)?;
        let recognition_path = options
            .ocrs_recognition_model
            .as_deref()
            .or_else(|| defaults.as_ref().map(|models| models.1.as_path()))
            .ok_or(ImagePartitionError::OcrsModelsRequired)?;
        let detection_model = rten::Model::load_file(detection_path)
            .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        let recognition_model = rten::Model::load_file(recognition_path)
            .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        let engine = ocrs::OcrEngine::new(ocrs::OcrEngineParams {
            detection_model: Some(detection_model),
            recognition_model: Some(recognition_model),
            ..Default::default()
        })
        .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        Ok(Self {
            engine: NativeOcrEngine::Ocrs(engine),
        })
    }

    pub(crate) fn recognize(
        &self,
        image: &image::DynamicImage,
    ) -> Result<Vec<OcrLine>, ImagePartitionError> {
        #[cfg(feature = "ocr-paddle")]
        if let NativeOcrEngine::Paddle(engine) = &self.engine {
            return engine
                .recognize(image)
                .map_err(|error| ImagePartitionError::PaddleFailed(error.to_string()))
                .map(|results| {
                    results
                        .into_iter()
                        .filter_map(|result| {
                            let text = result.text.trim().to_owned();
                            if text.is_empty() {
                                return None;
                            }
                            let bounds = result.bbox.rect;
                            Some(OcrLine {
                                text,
                                left: i64::from(bounds.left().max(0)),
                                top: i64::from(bounds.top().max(0)),
                                right: i64::from(bounds.right().max(0)),
                                bottom: i64::from(bounds.bottom().max(0)),
                                #[cfg(all(feature = "layout-onnx", feature = "ocr-ocrs"))]
                                words: Vec::new(),
                            })
                        })
                        .collect()
                });
        }
        let NativeOcrEngine::Ocrs(engine) = &self.engine else {
            unreachable!()
        };
        use ocrs::TextItem;
        let rgb_image = image.to_rgb8();
        let source = ocrs::ImageSource::from_bytes(rgb_image.as_raw(), rgb_image.dimensions())
            .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        let input = engine
            .prepare_input(source)
            .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        let words = engine
            .detect_words(&input)
            .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        let lines = engine.find_text_lines(&input, &words);
        let recognized = engine
            .recognize_text(&input, &lines)
            .map_err(|error| ImagePartitionError::OcrsFailed(error.to_string()))?;
        Ok(recognized
            .into_iter()
            .flatten()
            .filter_map(|line| {
                let text = line.to_string();
                let text = text.trim();
                if text.is_empty() {
                    return None;
                }
                let bounds = line.bounding_rect();
                #[cfg(all(feature = "layout-onnx", feature = "ocr-ocrs"))]
                let word_boxes = line
                    .words()
                    .map(|word| {
                        let bounds = word.bounding_rect();
                        OcrWord {
                            text: word.to_string(),
                            left: i64::from(bounds.left().max(0)),
                            top: i64::from(bounds.top().max(0)),
                            right: i64::from(bounds.right().max(0)),
                            bottom: i64::from(bounds.bottom().max(0)),
                        }
                    })
                    .collect();
                Some(OcrLine {
                    text: text.to_owned(),
                    left: i64::from(bounds.left().max(0)),
                    top: i64::from(bounds.top().max(0)),
                    right: i64::from(bounds.right().max(0)),
                    bottom: i64::from(bounds.bottom().max(0)),
                    #[cfg(all(feature = "layout-onnx", feature = "ocr-ocrs"))]
                    words: word_boxes,
                })
            })
            .collect())
    }
}

#[cfg(feature = "ocr-paddle")]
fn paddle_script_from_languages(
    languages: &str,
) -> Result<super::model_cache::PaddleScript, ImagePartitionError> {
    use super::model_cache::PaddleScript;

    let languages = languages
        .split(['+', ','])
        .map(|language| language.trim().to_ascii_lowercase().replace('_', "-"))
        .filter(|language| !language.is_empty())
        .collect::<Vec<_>>();
    if languages.is_empty()
        || languages
            .iter()
            .all(|language| matches!(language.as_str(), "en" | "eng" | "english"))
    {
        return Ok(PaddleScript::English);
    }
    if languages.iter().all(|language| {
        matches!(
            language.as_str(),
            "hi" | "hin"
                | "hindi"
                | "devanagari"
                | "mr"
                | "mar"
                | "marathi"
                | "ne"
                | "nep"
                | "nepali"
                | "sa"
                | "san"
                | "sanskrit"
                | "bh"
                | "bho"
                | "bhojpuri"
                | "mai"
                | "new"
                | "gom"
        )
    }) {
        return Ok(PaddleScript::Devanagari);
    }
    let has_english = languages
        .iter()
        .any(|language| matches!(language.as_str(), "en" | "eng" | "english"));
    let has_devanagari = languages.iter().any(|language| {
        matches!(
            language.as_str(),
            "hi" | "hin"
                | "hindi"
                | "devanagari"
                | "mr"
                | "mar"
                | "ne"
                | "nep"
                | "sa"
                | "san"
                | "bh"
                | "bho"
                | "mai"
                | "new"
                | "gom"
        )
    });
    let message = if has_english && has_devanagari {
        "the MNN backend uses one recognition script per run; choose eng or a Devanagari language"
    } else {
        "the MNN backend currently supports English (eng) and Devanagari (hin, mr, ne, or sa)"
    };
    Err(ImagePartitionError::InvalidConfiguration(
        message.to_owned(),
    ))
}

#[cfg(feature = "ocr-paddle")]
fn paddle_mnn_thread_count() -> i32 {
    if let Some(threads) = std::env::var("UNSTRUCTURED_PADDLE_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .and_then(|threads| i32::try_from(threads).ok())
    {
        return threads;
    }
    let available_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let default_workers = {
        #[cfg(feature = "layout-onnx")]
        {
            available_threads.min(3)
        }
        #[cfg(not(feature = "layout-onnx"))]
        {
            1
        }
    };
    let worker_count = std::env::var("UNSTRUCTURED_HI_RES_WORKERS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default_workers)
        .min(available_threads)
        .max(1);
    i32::try_from((available_threads / worker_count).max(1)).unwrap_or(i32::MAX)
}

pub(crate) struct OcrLine {
    pub(crate) text: String,
    pub(crate) left: i64,
    pub(crate) top: i64,
    pub(crate) right: i64,
    pub(crate) bottom: i64,
    #[cfg(all(feature = "layout-onnx", feature = "ocr-ocrs"))]
    pub(crate) words: Vec<OcrWord>,
}

#[cfg(all(feature = "layout-onnx", feature = "ocr-ocrs"))]
pub(crate) struct OcrWord {
    pub(crate) text: String,
    pub(crate) left: i64,
    pub(crate) top: i64,
    pub(crate) right: i64,
    pub(crate) bottom: i64,
}

fn image_mime_type(path: &Path) -> &'static str {
    match image_extension_for_file(path).unwrap_or("") {
        "png" => "image/png",
        "jpg" | "jpeg" | "jpe" => "image/jpeg",
        "tif" | "tiff" => "image/tiff",
        "bmp" => "image/bmp",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "pbm" => "image/x-portable-bitmap",
        "pgm" => "image/x-portable-graymap",
        "ppm" => "image/x-portable-pixmap",
        "pam" => "image/x-portable-arbitrarymap",
        "pnm" => "image/x-portable-anymap",
        _ => "image/unknown",
    }
}

fn image_extension_for_file(path: &Path) -> Option<&'static str> {
    let mut signature = [0; 32];
    let detected = std::fs::File::open(path)
        .ok()
        .and_then(|mut file| file.read(&mut signature).ok())
        .and_then(|length| image_extension(&signature[..length]));
    detected.or_else(|| {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        match extension.as_str() {
            "png" | "apng" => Some("png"),
            "jpg" | "jpeg" | "jpe" => Some("jpg"),
            "tif" | "tiff" => Some("tiff"),
            "bmp" => Some("bmp"),
            "gif" => Some("gif"),
            "webp" => Some("webp"),
            "pbm" => Some("pbm"),
            "pgm" => Some("pgm"),
            "ppm" => Some("ppm"),
            "pam" => Some("pam"),
            "pnm" => Some("pnm"),
            _ => None,
        }
    })
}

#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
fn open_image_file(path: &Path) -> Result<image::DynamicImage, image::ImageError> {
    image::ImageReader::open(path)?
        .with_guessed_format()?
        .decode()
}
