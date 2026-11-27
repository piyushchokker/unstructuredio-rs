//! Runtime model downloads for optional ONNX document models.

use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "layout-onnx")]
const LAYOUT_REVISION: &str = "93b9da53a08c90ff497c9aa1d4a3f7f4ae268e72";
#[cfg(feature = "layout-onnx")]
const LAYOUT_SHA256: &str = "134301ca94fb0df8027be9a6dad1908fe6218af8ffa4d34f0819c7c2226195f3";
#[cfg(feature = "layout-onnx")]
const TABLE_REVISION: &str = "5387550de655512721e1b88e4e42117001ba4813";
#[cfg(feature = "layout-onnx")]
const TABLE_MODEL_SHA256: &str = "2c90a63298df61006a45267932f47b345a8b104ce53fd504eacf11aee3c05a41";
#[cfg(feature = "ocr-ocrs")]
const OCRS_REVISION: &str = "df0edd170279ab971b53e094c627255a87e1a503";
#[cfg(feature = "ocr-paddle")]
const PADDLE_MNN_REVISION: &str = "v3.10.0";

#[cfg(feature = "ocr-paddle")]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum PaddleScript {
    English,
    Devanagari,
}

// Cache verified artifacts for this process so repeated partition calls don't
// reread hundreds of megabytes to recheck an unchanged model.
static VALIDATED_MODELS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
    std::sync::OnceLock::new();

#[cfg(feature = "layout-onnx")]
pub(crate) fn default_layout_model() -> Result<PathBuf, String> {
    let path = model_cache_dir()?
        .join("unstructuredio-yolo-x-layout")
        .join(LAYOUT_REVISION)
        .join("yolox_l0.05.onnx");
    download_verified(
        &format!(
            "https://huggingface.co/unstructuredio/yolo_x_layout/resolve/{LAYOUT_REVISION}/yolox_l0.05.onnx"
        ),
        &path,
        LAYOUT_SHA256,
    )?;
    Ok(path)
}

#[cfg(feature = "layout-onnx")]
pub(crate) fn default_table_model() -> Result<PathBuf, String> {
    let directory = model_cache_dir()?
        .join("Xenova-table-transformer-structure-recognition")
        .join(TABLE_REVISION)
        .join("onnx");
    let model_path = directory.join("model.onnx");
    download_verified(
        &format!(
            "https://huggingface.co/Xenova/table-transformer-structure-recognition/resolve/{TABLE_REVISION}/onnx/model.onnx"
        ),
        &model_path,
        TABLE_MODEL_SHA256,
    )?;
    Ok(model_path)
}

#[cfg(feature = "ocr-ocrs")]
pub(crate) fn default_ocrs_models() -> Result<(PathBuf, PathBuf), String> {
    let directory = model_cache_dir()?
        .join("robertknight-ocrs")
        .join(OCRS_REVISION);
    let detection = directory.join("text-detection-ssfbcj81.rten");
    let recognition = directory.join("text-rec-checkpoint-s52qdbqt.rten");
    download_verified(
        &format!(
            "https://huggingface.co/robertknight/ocrs/resolve/{OCRS_REVISION}/text-detection-ssfbcj81.rten"
        ),
        &detection,
        "614aafabf27c94d386f7aa036c967c2e47e4b9938fa11531ca8f5698c1ca4c36",
    )?;
    download_verified(
        &format!(
            "https://huggingface.co/robertknight/ocrs/resolve/{OCRS_REVISION}/text-rec-checkpoint-s52qdbqt.rten"
        ),
        &recognition,
        "606d9a0414c6b73c99df75b707c11c70d1c8b12e1d4f900922e185fc37bfca65",
    )?;
    Ok((detection, recognition))
}

#[cfg(feature = "ocr-paddle")]
pub(crate) fn default_paddle_models(
    script: PaddleScript,
) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let root = model_cache_dir()?
        .join("paddle-ppocrv5-mnn")
        .join(PADDLE_MNN_REVISION);
    let detection = root.join("PP-OCRv5_mobile_det.mnn");
    let (recognizer_name, dictionary_name, recognizer_hash, dictionary_hash) = match script {
        PaddleScript::English => (
            "en_PP-OCRv5_rec_mobile.mnn",
            "ppocrv5_en_dict.txt",
            "f3b9c63beee5a6c823bd350943882b7edd09aa3bc610dab230aad124a36dffb5",
            "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6",
        ),
        PaddleScript::Devanagari => (
            "devanagari_PP-OCRv5_rec_mobile.mnn",
            "ppocrv5_devanagari_dict.txt",
            "58b0e768777b7f396815a6732654535c524cebe1a5019846040c10a9bca3dc3e",
            "09c7440bfc5477e5c41052304b6b185aff8c4a5e8b2b4c23c1c706f6fe1ee9fc",
        ),
    };
    let recognition = root.join(recognizer_name);
    let dictionary = root.join(dictionary_name);
    for (filename, hash) in [
        (
            "ch_PP-OCRv5_det_mobile.mnn",
            "945745e4ee741fca2cce057c1f900132516425120b6d62e2d76a8e7fda0d8018",
        ),
        (recognizer_name, recognizer_hash),
        (dictionary_name, dictionary_hash),
    ] {
        let destination = root.join(if filename == "ch_PP-OCRv5_det_mobile.mnn" {
            "PP-OCRv5_mobile_det.mnn"
        } else {
            filename
        });
        download_verified(
            &format!(
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/{PADDLE_MNN_REVISION}/{}",
                match filename {
                    "ch_PP-OCRv5_det_mobile.mnn" =>
                        "mnn/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.mnn".to_owned(),
                    name if name.ends_with(".mnn") => format!("mnn/PP-OCRv5/rec/{name}"),
                    name => {
                        let recognition_folder = recognizer_name.trim_end_matches(".mnn");
                        format!("paddle/PP-OCRv5/rec/{recognition_folder}/{name}")
                    }
                }
            ),
            &destination,
            hash,
        )?;
    }
    Ok((detection, recognition, dictionary))
}

fn model_cache_dir() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("UNSTRUCTURED_MODEL_CACHE") {
        return Ok(PathBuf::from(path));
    }
    if let Some(path) = std::env::var_os("HF_HOME") {
        return Ok(PathBuf::from(path).join("unstructured").join("models"));
    }
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")));
    base.map(|path| path.join("unstructured").join("models"))
        .ok_or_else(|| {
            "could not resolve model cache directory; set UNSTRUCTURED_MODEL_CACHE".to_owned()
        })
}

fn download_verified(url: &str, destination: &Path, expected_sha256: &str) -> Result<(), String> {
    if is_valid_model(destination, expected_sha256) {
        return Ok(());
    }
    let parent = destination
        .parent()
        .ok_or_else(|| "model cache path has no parent directory".to_owned())?;
    fs::create_dir_all(parent).map_err(|error| format!("could not create model cache: {error}"))?;
    let lock_path = destination.with_file_name(format!(
        "{}.lock",
        destination
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model")
    ));
    let start = Instant::now();
    let lock_file = loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(file) => break file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                if is_valid_model(destination, expected_sha256) {
                    return Ok(());
                }
                if start.elapsed() >= Duration::from_secs(300) {
                    return Err(format!(
                        "timed out waiting for another process to download {}",
                        destination.display()
                    ));
                }
                thread::sleep(Duration::from_millis(200));
            }
            Err(error) => return Err(format!("could not lock model cache: {error}")),
        }
    };
    let _lock = CacheLock {
        path: lock_path,
        file: Some(lock_file),
    };
    if is_valid_model(destination, expected_sha256) {
        return Ok(());
    }
    if destination.exists() {
        fs::remove_file(destination)
            .map_err(|error| format!("could not remove invalid cached model: {error}"))?;
    }

    let temporary_path = destination.with_file_name(format!(
        "{}.{}.part",
        destination
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model"),
        uuid::Uuid::new_v4()
    ));
    let download = (|| {
        let response = ureq::get(url)
            .call()
            .map_err(|error| format!("model download failed: {error}"))?;
        if response
            .body()
            .content_length()
            .is_some_and(|length| length > 512 * 1024 * 1024)
        {
            return Err("model download exceeds the 512 MiB safety limit".to_owned());
        }
        let mut reader = response.into_body().into_reader();
        let mut file = File::create(&temporary_path)
            .map_err(|error| format!("could not create model cache file: {error}"))?;
        io::copy(&mut reader, &mut file)
            .map_err(|error| format!("could not save downloaded model: {error}"))?;
        file.flush()
            .map_err(|error| format!("could not flush downloaded model: {error}"))?;
        if !is_valid_model(&temporary_path, expected_sha256) {
            return Err("downloaded model failed its SHA-256 integrity check".to_owned());
        }
        fs::rename(&temporary_path, destination)
            .map_err(|error| format!("could not install downloaded model: {error}"))?;
        if let Ok(mut paths) = VALIDATED_MODELS.get_or_init(Default::default).lock() {
            paths.insert(destination.to_owned());
        }
        Ok(())
    })();
    if download.is_err() {
        let _ = fs::remove_file(&temporary_path);
    }
    download
}

fn is_valid_model(path: &Path, expected_sha256: &str) -> bool {
    let validated = VALIDATED_MODELS.get_or_init(Default::default);
    if validated.lock().is_ok_and(|paths| paths.contains(path)) {
        return path.is_file();
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let Ok(read) = file.read(&mut buffer) else {
            return false;
        };
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let valid = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
        == expected_sha256;
    if valid && let Ok(mut paths) = validated.lock() {
        paths.insert(path.to_owned());
    }
    valid
}

struct CacheLock {
    path: PathBuf,
    file: Option<File>,
}

impl Drop for CacheLock {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = fs::remove_file(&self.path);
    }
}
