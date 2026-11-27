//! Audio transcription through the native `whisper.cpp` command-line backend.
//!
//! Audio preprocessing and result handling are Rust. Transcription requires
//! `ffmpeg`, the `whisper-cli` executable, and a compatible GGML Whisper model.

use crate::documents::elements::{Element, ElementType};
use chrono::{DateTime, Local};
use serde_json::Value;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Options for audio transcription.
#[derive(Clone, Debug)]
pub struct AudioOptions {
    /// Path to a whisper.cpp GGML model. Defaults to `WHISPER_MODEL_PATH`.
    pub model_path: Option<PathBuf>,
    /// whisper.cpp executable. Defaults to `whisper-cli` on `PATH`.
    pub whisper_executable: OsString,
    /// ffmpeg executable. Defaults to `ffmpeg` on `PATH`.
    pub ffmpeg_executable: OsString,
    /// Optional language code, such as `en`.
    pub language: Option<String>,
}

impl Default for AudioOptions {
    fn default() -> Self {
        Self {
            model_path: std::env::var_os("WHISPER_MODEL_PATH").map(PathBuf::from),
            whisper_executable: "whisper-cli".into(),
            ffmpeg_executable: "ffmpeg".into(),
            language: None,
        }
    }
}

/// Errors from audio decoding or transcription.
#[derive(Debug)]
pub enum AudioPartitionError {
    Io(std::io::Error),
    MissingModel,
    BackendUnavailable {
        backend: &'static str,
        source: std::io::Error,
    },
    BackendFailed {
        backend: &'static str,
        message: String,
    },
    MissingOutput,
    InvalidOutput(String),
}

impl std::fmt::Display for AudioPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not inspect audio file: {error}"),
            Self::MissingModel => f.write_str(
                "set WHISPER_MODEL_PATH to a whisper.cpp GGML model file before transcribing audio",
            ),
            Self::BackendUnavailable { backend, source } => {
                write!(f, "could not start {backend}: {source}")
            }
            Self::BackendFailed { backend, message } => {
                write!(f, "{backend} failed: {message}")
            }
            Self::MissingOutput => {
                f.write_str("whisper-cli completed without creating JSON output")
            }
            Self::InvalidOutput(message) => write!(f, "invalid whisper-cli JSON output: {message}"),
        }
    }
}

impl std::error::Error for AudioPartitionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::BackendUnavailable { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Transcribe audio into one narrative element per Whisper segment.
pub fn partition_audio_file(
    path: impl AsRef<Path>,
    options: &AudioOptions,
) -> Result<Vec<Element>, AudioPartitionError> {
    let path = path.as_ref();
    let model = options
        .model_path
        .as_deref()
        .ok_or(AudioPartitionError::MissingModel)?;
    let id = uuid::Uuid::new_v4();
    let wav_path = std::env::temp_dir().join(format!("unstructured-rs-{id}.wav"));
    let output_base = std::env::temp_dir().join(format!("unstructured-rs-{id}-transcript"));
    let output_path = output_base.with_extension("json");
    let _cleanup = TemporaryOutputs(vec![wav_path.clone(), output_path.clone()]);

    let decoded = Command::new(&options.ffmpeg_executable)
        .arg("-v")
        .arg("error")
        .arg("-y")
        .arg("-i")
        .arg(path)
        .arg("-ar")
        .arg("16000")
        .arg("-ac")
        .arg("1")
        .arg("-c:a")
        .arg("pcm_s16le")
        .arg(&wav_path)
        .output()
        .map_err(|source| AudioPartitionError::BackendUnavailable {
            backend: "ffmpeg",
            source,
        })?;
    ensure_success("ffmpeg", decoded.status, &decoded.stderr)?;

    let mut command = Command::new(&options.whisper_executable);
    command
        .arg("--model")
        .arg(model)
        .arg("--file")
        .arg(&wav_path)
        .arg("--output-json")
        .arg("--output-file")
        .arg(&output_base)
        .arg("--no-prints");
    command
        .arg("--language")
        .arg(options.language.as_deref().unwrap_or("auto"));
    let transcription =
        command
            .output()
            .map_err(|source| AudioPartitionError::BackendUnavailable {
                backend: "whisper-cli",
                source,
            })?;
    ensure_success("whisper-cli", transcription.status, &transcription.stderr)?;

    let json = std::fs::read_to_string(&output_path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => AudioPartitionError::MissingOutput,
        _ => AudioPartitionError::Io(error),
    })?;
    let value: Value = serde_json::from_str(&json)
        .map_err(|error| AudioPartitionError::InvalidOutput(error.to_string()))?;
    let segments = parse_segments(&value)?;

    let filetype = audio_mime_type(path);
    let modified = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .map(|modified| {
            DateTime::<Local>::from(modified)
                .format("%Y-%m-%dT%H:%M:%S%z")
                .to_string()
        });
    let mut elements = Vec::new();
    for (text, start, end) in segments {
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let mut element = Element::new(ElementType::NarrativeText, text);
        element.metadata_mut().set_filename(Some(path));
        let _ = element
            .metadata_mut()
            .set_json("filetype", &format!("\"{filetype}\""));
        let _ = element
            .metadata_mut()
            .set_json("segment_start_seconds", &start.to_string());
        let _ = element
            .metadata_mut()
            .set_json("segment_end_seconds", &end.to_string());
        if let Some(modified) = &modified
            && let Ok(json) = serde_json::to_string(modified)
        {
            let _ = element.metadata_mut().set_json("last_modified", &json);
        }
        elements.push(element);
    }
    Ok(elements)
}

fn parse_segments(value: &Value) -> Result<Vec<(String, f64, f64)>, AudioPartitionError> {
    let Some(segments) = value.get("transcription").and_then(Value::as_array) else {
        return Err(AudioPartitionError::InvalidOutput(
            "missing transcription array".to_owned(),
        ));
    };
    let mut parsed = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let text = segment
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let offsets = segment.get("offsets");
        let timestamps = segment.get("timestamps");
        let start = offsets
            .and_then(|value| value.get("from"))
            .and_then(Value::as_f64)
            // whisper.cpp stores offsets in centiseconds (10 ms ticks).
            .map(|centiseconds| centiseconds / 100.0)
            .or_else(|| {
                timestamps
                    .and_then(|value| value.get("from"))
                    .and_then(Value::as_str)
                    .and_then(parse_timestamp)
            })
            .unwrap_or(0.0);
        let end = offsets
            .and_then(|value| value.get("to"))
            .and_then(Value::as_f64)
            .map(|centiseconds| centiseconds / 100.0)
            .or_else(|| {
                timestamps
                    .and_then(|value| value.get("to"))
                    .and_then(Value::as_str)
                    .and_then(parse_timestamp)
            })
            .unwrap_or(start);
        if !start.is_finite() || !end.is_finite() || end < start {
            return Err(AudioPartitionError::InvalidOutput(format!(
                "invalid timestamps in segment {index}"
            )));
        }
        parsed.push((text, start, end));
    }
    Ok(parsed)
}

fn parse_timestamp(value: &str) -> Option<f64> {
    let mut parts = value.split(':');
    let hours = parts.next()?.parse::<f64>().ok()?;
    let minutes = parts.next()?.parse::<f64>().ok()?;
    let seconds = parts.next()?.parse::<f64>().ok()?;
    if parts.next().is_some() || !hours.is_finite() || !minutes.is_finite() || !seconds.is_finite()
    {
        return None;
    }
    Some(hours * 3600.0 + minutes * 60.0 + seconds)
}

fn ensure_success(
    backend: &'static str,
    status: std::process::ExitStatus,
    stderr: &[u8],
) -> Result<(), AudioPartitionError> {
    if status.success() {
        return Ok(());
    }
    let message = String::from_utf8_lossy(stderr).trim().to_owned();
    Err(AudioPartitionError::BackendFailed {
        backend,
        message: if message.is_empty() {
            format!("process exited with {status}")
        } else {
            message
        },
    })
}

fn audio_mime_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "ogg" | "opus" => "audio/ogg",
        "m4a" => "audio/mp4",
        "aac" => "audio/aac",
        "webm" => "audio/webm",
        _ => "audio/wav",
    }
}

struct TemporaryOutputs(Vec<PathBuf>);

impl Drop for TemporaryOutputs {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}
