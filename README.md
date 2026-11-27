# unstructured (Rust)

This crate is a native Rust port of the `unstructured` document preprocessing
library. The Rust library and command-line binary do not start or embed a
Python runtime. The checked-out `unstructured/` directory is retained as a
behavior reference during the migration. Legacy `.doc` and `.ppt` conversion
uses the system LibreOffice `soffice` executable, as the upstream package does.
Raster image OCR uses the system Tesseract executable and installed language data. Build with `cargo build --features tesseract-resize` to enable text-height-based rescaling retries; this uses the optional Rust image decoder and maps hOCR boxes back to original image coordinates.
The optional `ocr-ocrs` feature adds a Rust/RTen OCR engine for Latin-script text;
it does not require Python, Tesseract, or ONNX Runtime, but uses separate RTen
text-detection and text-recognition models. The pinned models download on first
use with SHA-256 verification, or can be supplied as local files. The upstream
models are licensed CC BY-SA 4.0. The `ocr-ocrs` feature currently
requires Rust 1.94 through its RTen dependency.
The optional `ocr-paddle` feature adds a Rust PaddleOCR backend using the
PP-OCRv5 mobile detector and MNN recognition models through `ocr-rs`. It
downloads the Apache-2.0 models and matching character dictionaries on first
use into the model cache, with SHA-256 verification; model weights are not
bundled in the crate. `--ocr-languages eng` (the default) selects the English
recognizer, while `--ocr-languages hin` selects the Devanagari recognizer.
Other supported Devanagari language tags include `mr`, `ne`, and `sa`. Each
run can select one recognition script. PaddleOCR remains opt-in because its
paragraph and table behavior differs from Tesseract.
The optional `layout-onnx` feature provides YOLOX layout inference for the PDF
`hi-res` strategy and for standalone images configured through
`PartitionOptions.image_layout`. It requires an ONNX Runtime shared library configured through
`ORT_DYLIB_PATH`. The pinned default `yolox_l0.05.onnx` downloads from
Hugging Face on first use; `UNSTRUCTURED_LAYOUT_MODEL` or `--layout-model`
selects a local override. Downloads are SHA-256 checked and cached in the
platform cache directory; `UNSTRUCTURED_MODEL_CACHE` overrides that location.
With `layout-onnx`, the direct `partition_image` and `partition_image_file`
APIs use layout-aware parsing; the corresponding
`partition_image_ocr_only` and `partition_image_file_ocr_only` APIs force the
OCR-only route.
Audio transcription uses `ffmpeg`, `whisper-cli`, and a GGML model whose path is
provided through `WHISPER_MODEL_PATH`.
Outlook `.msg` parsing is handled by the Rust `msg_parser` dependency.
Local CSV/TSV files compressed as gzip, bzip2, xz, zstd, or a ZIP archive with exactly one data file are decompressed before parsing.
Delimited partitioning rejects documents whose estimated table span exceeds
five million cells by default. Set `CSV_MAX_CELLS` or `TableOptions::max_cells`
to change that bound. Unified partitioning exposes the same settings through
`PartitionOptions::delimited`; the CLI accepts `--include-header`,
`--no-table-html`, and `--max-table-cells N`.

## Command line

The binary reads a local document and writes a JSON array of elements to stdout:

```text
cargo run --release -- document.pdf
cargo run --release -- --format md document.txt
cargo run --release -- --chunk --max-chars 800 document.docx
cargo run --release -- --chunk-by-title document.pdf
Get-Content document.md | cargo run --release -- --format md -
```

Use `--encoding LABEL` for an explicit text encoding and `--compact` for
single-line JSON. Stdin requires `--format` and supports binary formats as well.
`--ocr-engine tesseract|ocrs|paddle` selects the OCR engine (Tesseract by default).
Build with `cargo build --features ocr-ocrs` to select Ocrs. Optional
`--ocrs-detection-model PATH` and `--ocrs-recognition-model PATH` override the
cached defaults. Ocrs currently
recognizes Latin script; it processes multipage TIFF and GIF, APNG, and animated
WebP frames sequentially.
On the bundled seven-page `Naac_appLetter.pdf` at 350 DPI, this native OCR path
was slower and recognized less text than Tesseract; select it for Rust-native OCR
when its output quality is suitable, not as a guaranteed speed improvement.
Build with `--features layout-onnx,ocr-paddle` and pass both
`--pdf-strategy hi-res` and `--ocr-engine paddle` to use MNN PaddleOCR on a
PDF. For a Devanagari document, also pass `--ocr-languages hin`. MNN inference
threads are divided across HiRes page workers; override with
`UNSTRUCTURED_PADDLE_THREADS`. The current detector limit is 960 pixels and
low-confidence regions are filtered at 0.65. A prior
960-pixel run took 36.94 seconds and returned 259 elements with 8,740
characters at the default 0.5 cutoff. A 1280-pixel accuracy trial took 44.10
seconds and returned 263 elements with 8,991 characters; that slower setting
was reverted. Higher resolution recovered small printed contact details but
also picked up tiny logo text. These counts are not a ground-truth accuracy
score. The MNN runtime also writes a CPU capability line
to stdout after the JSON on this platform; filter that line when redirecting
CLI output to a JSON file.
Layout-detected table structure uses word-level boxes from the selected OCR engine (Tesseract hOCR with per-character confidence filtering by default; Ocrs when selected).
`--ocr-languages LANG` configures the OCR engine (Tesseract defaults to `eng`). `--languages LANGS` separately declares document languages for element metadata; separate values with `+` or commas. If omitted, the built-in langdetect profiles infer metadata automatically, with exact Python metadata parity still under verification. Ocrs currently uses its fixed Latin alphabet.
`--help` lists all options. The supported input formats are
maintained in [`PORTING.md`](PORTING.md).

Build the optional PDF layout path with `cargo build --features layout-onnx` and
run it with `--pdf-strategy hi-res`. The default YOLOX layout model downloads
from Hugging Face on first use and is cached locally; `--layout-model PATH` or
`UNSTRUCTURED_LAYOUT_MODEL` selects a local model instead. Set
`UNSTRUCTURED_MODEL_CACHE` to choose the download cache directory. ONNX Runtime
must also be available through `ORT_DYLIB_PATH`. Without the feature, `hi-res`
returns an explicit feature requirement error.
HiRes PDF pages run in parallel using up to three model workers by default, with
each ONNX session assigned a share of the available logical processors. Set
`UNSTRUCTURED_HI_RES_WORKERS` to raise the worker count when memory permits;
each worker loads its own layout session, so memory use grows with that value.
Within each page, full-page OCR runs concurrently with layout analysis after
rendering; both consume the same rendered page image.
Set `UNSTRUCTURED_HI_RES_TIMING=1` to print per-page render, layout, OCR, and
total timings to stderr while profiling PDF runs.

To try the in-process Rust PDF renderer, build with
`cargo build --release --features pdf-rasterrocket` and pass
`--pdf-renderer rasterrocket`. It renders all pages in one batch, then the
existing HiRes OCR/layout workers consume grayscale page images. Poppler stays
the default (`--pdf-renderer poppler`) and is still used for PDF metadata,
selectable-text coordinates, and embedded-image placement. RasterRocket is
pinned to an upstream Git revision, adds build time and binary dependencies,
and may render unsupported PDF features differently; review output before
switching production documents. Its first build downloads and compiles the
renderer, while later runs use the compiled binary.

Use `--extract-pdf-images` to emit embedded PDF raster images as Base64-backed
`Image` elements with placement coordinates when Poppler's `pdftohtml` is
available. If that tool cannot produce usable XML, extraction falls back to
Poppler's `pdfimages` output without placement coordinates.

Use `--extract-epub-images` to embed local EPUB image resources as Base64
payloads on their `Image` elements. Remote image URLs remain references.
Use `--extract-docx-images` to emit body-embedded DOCX pictures as `Image`
elements with Base64 payloads. The default DOCX picture partitioner remains
disabled, matching the checked-out Python default.
Use `--extract-pptx-images` to emit slide pictures as Base64 `Image` elements;
this is opt-in because the checked-out Python picture partitioner is also a
disabled no-op by default.
Use `--extract-forms` to emit named PDF AcroForm fields and detect simple
inline `label: value` or `label=value` pairs in PDF/image text or OCR output.
Semicolons and vertical bars can separate multiple inline pairs. The detector
uses simple field-label rules; spatial pairing accepts same-row or directly-below
boxes and skips ambiguous matches. The checked-out Python visual form extractor
is currently unimplemented, so these OCR-based heuristics are Rust-specific.
Detected table regions are skipped by default, matching Python's option default;
use `--include-table-forms` to include their text in the heuristic pass.
Use `--page-breaks` to append a `PageBreak` element after each PDF page or parsed image page. `--starting-page-number N` sets the first page number for PDF, image, DOCX, XLSX, and PPTX inputs. `--metadata-last-modified VALUE` overrides `last_modified` metadata.
With `layout-onnx` and a configured model, `--extract-layout-pictures` attaches
cropped PNG payloads to detected `Picture` regions with their detected bounds.
Use `--layout-picture-output-dir PATH` to save those detected picture crops as
PNG files and attach each path in `image_path` metadata instead. If both options
are set, the Base64 payload option takes precedence. The library exposes the same
choice through `LayoutOptions::extract_picture_output_dir` for images and
`PdfOptions::extract_layout_picture_output_dir` for PDFs.
Crop any of the 11 YOLOX layout classes with repeatable `--extract-image-block-type TYPE` flags: Caption, Footnote, Formula, ListItem, PageFooter, PageHeader, Image/Picture, SectionHeader, Table, Text, or Title.
Selected blocks are saved to `figures/` by default, or embedded with
`--extract-image-block-to-payload`; `--extract-image-block-output-dir PATH`
selects a different directory. Generic block crops use JPEG files or Base64
JPEG payloads with `image/jpeg` metadata, matching the Python extraction helper.
The library exposes these choices through the corresponding
`extract_image_block_*` options.
Set `EXTRACT_IMAGE_BLOCK_CROP_HORIZONTAL_PAD` and
`EXTRACT_IMAGE_BLOCK_CROP_VERTICAL_PAD` to add or remove pixel padding around
selected image/table crops; both default to `0`. OCR continues to use the
unmodified detected region.
`--infer-table-structure` opts into reconstructed `text_as_html`; `--extract-table-cells` independently includes the row/column cell grid in `table_as_cells`. Both require the `layout-onnx` feature and use the downloaded default or a configured local layout model. In `auto` mode, native text outside detected table regions is retained.
The Table Transformer ONNX model downloads on first use when table structure or
cell extraction is requested. `--table-model PATH` or `UNSTRUCTURED_TABLE_MODEL`
selects a local model instead. It infers rows, columns, headers, and spanning cells.
Table reconstruction also requires `layout-onnx`, a configured YOLOX layout model
(`--layout-model PATH` or `UNSTRUCTURED_LAYOUT_MODEL`), and a detected table region.
The model runs with `--infer-table-structure` or `--extract-table-cells`; if its
predictions do not produce a usable grid, Rust falls back to geometric word-box
grouping. The default model is a pinned ONNX export of Microsoft's
`table-transformer-structure-recognition` checkpoint. Downloaded models are
SHA-256 checked and cached; custom models remain the caller's responsibility.
OCR text for cell assignment still depends on the selected OCR engine and its
configured models or language data.
Table image preprocessing can be tuned with `TABLE_IMAGE_BACKGROUND_PAD`,
`IMG_PROCESSOR_SHORTEST_EDGE`, and `IMG_PROCESSOR_LONGEST_EDGE`; confidence and
intersection thresholds accept the upstream `TT_TABLE_CONF`, `TABLE_*_CONF`, and
`TABLE_IOB_THRESHOLD` environment settings. The model uses the same ONNX Runtime
shared library configuration as YOLOX.
Selectable PDF text receives page-point bounding boxes through Poppler's
`pdftotext -bbox-layout` when that executable is available. Missing Poppler text
tools fall back to native extraction without coordinates; pass
`--no-pdf-coordinates` to skip the coordinate pass.

PDF page rendering defaults to 350 DPI (`PDF_RENDER_DPI`). Before rendering,
the CLI checks the page's estimated pixel count against
`PDF_RENDER_MAX_PIXELS_PER_PAGE` (one billion by default); use
`--max-render-pixels N` to change the limit or pass `0` to disable it.
Layout analysis can also be limited with `--max-pdf-pages N`; the default is unlimited and `0` disables the limit.

## Library

```rust,no_run
use std::path::Path;
use unstructured::chunking::ChunkOptions;
use unstructured::partition::auto::{
    partition_and_chunk, ChunkStrategy, PartitionInput,
};

let elements = partition_and_chunk(
    PartitionInput::File(Path::new("document.pdf")),
    ChunkStrategy::Basic,
    ChunkOptions::default(),
)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

The port is still in progress. `PORTING.md` tracks implemented modules,
known behavior gaps, and the verification status.
