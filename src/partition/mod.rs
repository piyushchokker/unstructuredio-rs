//! Document format partitioners.

pub mod audio;
pub mod auto;
pub mod delimited;
pub mod docx;
pub mod email;
pub mod encoding;
pub mod epub;
pub(crate) mod file_metadata;
pub(crate) mod forms;
pub mod html;
pub mod image;
pub mod json;
pub(crate) mod language;
#[cfg(feature = "layout-onnx")]
pub mod layout;
pub mod legacy_office;
pub mod markdown;
#[cfg(any(feature = "layout-onnx", feature = "ocr-ocrs"))]
mod model_cache;
pub mod msg;
pub mod ndjson;
pub mod odt;
pub mod org;
mod package;
pub mod pdf;
pub mod pptx;
pub mod rst;
pub mod rtf;
pub mod text;
pub mod text_type;
pub mod xlsx;
pub mod xml;
