//! Legacy Microsoft Office conversion through the same LibreOffice seam as upstream.

use crate::documents::elements::Element;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Errors while converting a legacy Office document and parsing its modern form.
#[derive(Debug)]
pub enum LegacyOfficeError {
    Io(std::io::Error),
    ConverterUnavailable,
    ConversionFailed(String),
    Docx(crate::partition::docx::DocxPartitionError),
    Pptx(crate::partition::pptx::PptxPartitionError),
}

impl std::fmt::Display for LegacyOfficeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not prepare legacy Office conversion: {error}"),
            Self::ConverterUnavailable => f.write_str("LibreOffice `soffice` was not found; install LibreOffice to read legacy .doc/.ppt files"),
            Self::ConversionFailed(message) => write!(f, "LibreOffice conversion failed: {message}"),
            Self::Docx(error) => error.fmt(f),
            Self::Pptx(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for LegacyOfficeError {}

/// Convert a legacy Word `.doc` file to DOCX and parse it.
pub fn partition_doc_file(path: impl AsRef<Path>) -> Result<Vec<Element>, LegacyOfficeError> {
    let path = path.as_ref();
    let (_temporary_directory, converted) =
        convert_with_libreoffice(path, "docx", "MS Word 2007 XML")?;
    let mut elements = crate::partition::docx::partition_docx_file(
        &converted,
        &crate::partition::docx::DocxOptions::default(),
    )
    .map_err(LegacyOfficeError::Docx)?;
    apply_source_metadata(&mut elements, path, "application/msword");
    Ok(elements)
}

/// Convert a legacy PowerPoint `.ppt` file to PPTX and parse it.
pub fn partition_ppt_file(path: impl AsRef<Path>) -> Result<Vec<Element>, LegacyOfficeError> {
    let path = path.as_ref();
    let (_temporary_directory, converted) =
        convert_with_libreoffice(path, "pptx", "Impress MS PowerPoint 2007 XML")?;
    let mut elements = crate::partition::pptx::partition_pptx_file(
        &converted,
        &crate::partition::pptx::PptxOptions::default(),
    )
    .map_err(LegacyOfficeError::Pptx)?;
    apply_source_metadata(&mut elements, path, "application/vnd.ms-powerpoint");
    Ok(elements)
}

struct TempDirectory(PathBuf);
impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn convert_with_libreoffice(
    input: &Path,
    target_extension: &str,
    target_filter: &str,
) -> Result<(TempDirectory, PathBuf), LegacyOfficeError> {
    if !input.is_file() {
        return Err(LegacyOfficeError::ConversionFailed(format!(
            "input file does not exist: {}",
            input.display()
        )));
    }
    let temp = std::env::temp_dir().join(format!("unstructured-rs-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&temp).map_err(LegacyOfficeError::Io)?;
    let cleanup = TempDirectory(temp.clone());
    let target = temp.join(format!(
        "{}.{}",
        input
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("document"),
        target_extension
    ));
    let target_format = format!("{target_extension}:{target_filter}");
    let mut last_error = None;
    for executable in converter_candidates() {
        let result = Command::new(executable)
            .arg("--headless")
            .arg("--convert-to")
            .arg(&target_format)
            .arg("--outdir")
            .arg(&temp)
            .arg(input)
            .output();
        match result {
            Ok(output) => {
                if output.status.success() && target.is_file() {
                    return Ok((cleanup, target));
                }
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                last_error = Some(format!(
                    "{} {} (exit {})",
                    stdout.trim(),
                    stderr.trim(),
                    output.status
                ));
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(LegacyOfficeError::Io(error)),
        }
    }
    match last_error {
        Some(message) => Err(LegacyOfficeError::ConversionFailed(message)),
        None => Err(LegacyOfficeError::ConverterUnavailable),
    }
}

fn converter_candidates() -> Vec<&'static str> {
    if cfg!(windows) {
        vec!["soffice.com", "soffice.exe", "soffice"]
    } else {
        vec!["soffice", "libreoffice"]
    }
}

fn apply_source_metadata(elements: &mut [Element], path: &Path, filetype: &str) {
    for element in elements {
        let metadata = element.metadata_mut();
        metadata.set_filename(Some(path));
        if let Ok(value) = serde_json::to_string(filetype) {
            let _ = metadata.set_json("filetype", &value);
        }
        if let Ok(modified) = std::fs::metadata(path).and_then(|metadata| metadata.modified()) {
            let value = chrono::DateTime::<chrono::Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string();
            if let Ok(value) = serde_json::to_string(&value) {
                let _ = metadata.set_json("last_modified", &value);
            }
        }
    }
}
