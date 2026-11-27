use std::path::PathBuf;
use unstructured::chunking::ChunkOptions;
use unstructured::documents::elements::{Element, ElementType};
use unstructured::partition::auto::{
    self, ChunkStrategy, Format, PartitionInput, PartitionOptions,
};
use unstructured::partition::image::OcrEngine;
use unstructured::partition::markdown::{MarkdownExtension, MarkdownOptions};
use unstructured::partition::pdf::{PdfRenderer, PdfStrategy};

#[derive(Default)]
struct Args {
    file: Option<PathBuf>,
    stdin: bool,
    format: Option<Format>,
    encoding: Option<String>,
    chunk: Option<ChunkStrategy>,
    max_characters: Option<usize>,
    pretty: bool,
    unique_element_ids: bool,
    pdf_strategy: Option<PdfStrategy>,
    pdf_renderer: Option<PdfRenderer>,
    render_dpi: Option<u16>,
    max_render_pixels_per_page: Option<i64>,
    hi_res_max_pages: Option<usize>,
    ocr_languages: Option<String>,
    document_languages: Option<String>,
    ocr_engine: Option<OcrEngine>,
    ocrs_detection_model: Option<PathBuf>,
    ocrs_recognition_model: Option<PathBuf>,
    layout_model: Option<PathBuf>,
    table_model: Option<PathBuf>,
    extract_pdf_images: bool,
    no_pdf_coordinates: bool,
    extract_layout_pictures: bool,
    layout_picture_output_dir: Option<PathBuf>,
    extract_image_block_types: Vec<ElementType>,
    extract_image_block_to_payload: bool,
    extract_image_block_output_dir: Option<PathBuf>,
    extract_table_as_cells: bool,
    infer_table_structure: bool,
    extract_forms: bool,
    include_table_forms: bool,
    include_page_breaks: bool,
    starting_page_number: Option<u32>,
    metadata_last_modified: Option<String>,
    extract_epub_image_payloads: bool,
    extract_docx_image_payloads: bool,
    extract_pptx_image_payloads: bool,
    markdown_extensions: Option<Vec<MarkdownExtension>>,
    include_table_header: bool,
    no_table_html: bool,
    max_table_cells: Option<usize>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("unstructured: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let file = args.file.as_deref();
    if file.is_none() && !args.stdin {
        return Err("missing input file".to_owned());
    }
    let format = args
        .format
        .or_else(|| file.and_then(Format::from_path))
        .ok_or_else(|| match file {
            Some(path) => format!("cannot infer input format from {}", path.display()),
            None => "stdin requires --format".to_owned(),
        })?;
    #[cfg(not(feature = "pdf-rasterrocket"))]
    if args.pdf_renderer == Some(PdfRenderer::RasterRocket) {
        return Err(
            "RasterRocket rendering requires compiling with --features pdf-rasterrocket".to_owned(),
        );
    }
    #[cfg(not(feature = "layout-onnx"))]
    if matches!(format, Format::Image)
        && (args.infer_table_structure
            || args.extract_table_as_cells
            || !args.extract_image_block_types.is_empty()
            || args.extract_layout_pictures
            || args.layout_picture_output_dir.is_some())
    {
        return Err(
            "image table structure extraction requires compiling with the layout-onnx feature"
                .to_owned(),
        );
    }
    let stdin_content = if args.stdin {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut std::io::stdin(), &mut bytes)
            .map_err(|error| format!("could not read stdin: {error}"))?;
        Some(bytes)
    } else {
        None
    };
    let input = if let Some(data) = stdin_content.as_deref() {
        PartitionInput::Bytes {
            data,
            format,
            filename: None,
            encoding: args.encoding.as_deref(),
        }
    } else {
        PartitionInput::FileWithFormat {
            path: file.expect("validated file input"),
            format,
            encoding: args.encoding.as_deref(),
        }
    };
    let layout_model = args
        .layout_model
        .or_else(|| std::env::var_os("UNSTRUCTURED_LAYOUT_MODEL").map(PathBuf::from));
    let table_model = args
        .table_model
        .or_else(|| std::env::var_os("UNSTRUCTURED_TABLE_MODEL").map(PathBuf::from));
    let document_languages = args.document_languages.as_deref().and_then(|languages| {
        let languages = languages
            .split(['+', ','])
            .map(str::trim)
            .filter(|language| !language.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        (!languages.is_empty()).then_some(languages)
    });
    let ocr_languages = args.ocr_languages.unwrap_or_else(|| "eng".to_owned());
    let ocr_engine = args.ocr_engine.unwrap_or_default();
    let partition_options = PartitionOptions {
        unique_element_ids: args.unique_element_ids,
        document_languages: document_languages.clone(),
        metadata_last_modified: args.metadata_last_modified.clone(),
        pdf: unstructured::partition::pdf::PdfOptions {
            metadata_last_modified: args.metadata_last_modified.clone(),
            strategy: args.pdf_strategy.unwrap_or_default(),
            renderer: args.pdf_renderer.unwrap_or_default(),
            render_dpi: args
                .render_dpi
                .unwrap_or_else(|| unstructured::partition::pdf::PdfOptions::default().render_dpi),
            max_render_pixels_per_page: args.max_render_pixels_per_page.unwrap_or_else(|| {
                unstructured::partition::pdf::PdfOptions::default().max_render_pixels_per_page
            }),
            hi_res_max_pages: args.hi_res_max_pages,
            ocr_languages: ocr_languages.clone(),
            document_languages: document_languages.clone(),
            ocr_engine,
            include_page_breaks: args.include_page_breaks,
            starting_page_number: args.starting_page_number.unwrap_or_else(|| {
                unstructured::partition::pdf::PdfOptions::default().starting_page_number
            }),
            ocrs_detection_model: args.ocrs_detection_model.clone(),
            ocrs_recognition_model: args.ocrs_recognition_model.clone(),
            layout_model_path: layout_model.clone(),
            table_structure_model_path: table_model.clone(),
            extract_embedded_images: args.extract_pdf_images,
            extract_layout_pictures: args.extract_layout_pictures,
            extract_layout_picture_output_dir: args.layout_picture_output_dir.clone(),
            extract_image_block_types: args.extract_image_block_types.clone(),
            extract_image_block_to_payload: args.extract_image_block_to_payload,
            extract_image_block_output_dir: args.extract_image_block_output_dir.clone(),
            extract_table_as_cells: args.extract_table_as_cells,
            infer_table_structure: args.infer_table_structure || args.extract_table_as_cells,
            extract_forms: args.extract_forms,
            form_extraction_skip_tables: !args.include_table_forms,
            include_pdf_coordinates: !args.no_pdf_coordinates,
            ..unstructured::partition::pdf::PdfOptions::default()
        },
        image_ocr: unstructured::partition::image::ImageOptions {
            engine: ocr_engine,
            languages: ocr_languages,
            document_languages,
            metadata_last_modified: args.metadata_last_modified.clone(),
            starting_page_number: args.starting_page_number.unwrap_or(1),
            include_page_breaks: args.include_page_breaks,
            extract_forms: args.extract_forms,
            form_extraction_skip_tables: !args.include_table_forms,
            ocrs_detection_model: args.ocrs_detection_model,
            ocrs_recognition_model: args.ocrs_recognition_model,
            ..unstructured::partition::image::ImageOptions::default()
        },
        docx: unstructured::partition::docx::DocxOptions {
            extract_image_payloads: args.extract_docx_image_payloads,
            starting_page_number: args.starting_page_number.unwrap_or(1),
            ..unstructured::partition::docx::DocxOptions::default()
        },
        xlsx: unstructured::partition::xlsx::XlsxOptions {
            starting_page_number: args.starting_page_number.unwrap_or(1),
            ..unstructured::partition::xlsx::XlsxOptions::default()
        },
        pptx: unstructured::partition::pptx::PptxOptions {
            extract_image_payloads: args.extract_pptx_image_payloads,
            starting_page_number: args.starting_page_number.unwrap_or(1),
            ..unstructured::partition::pptx::PptxOptions::default()
        },
        markdown: MarkdownOptions {
            extensions: args
                .markdown_extensions
                .unwrap_or_else(|| MarkdownOptions::default().extensions),
        },
        epub: unstructured::partition::epub::EpubOptions {
            extract_image_payloads: args.extract_epub_image_payloads,
            ..unstructured::partition::epub::EpubOptions::default()
        },
        delimited: unstructured::partition::delimited::TableOptions {
            include_header: args.include_table_header,
            infer_table_structure: !args.no_table_html,
            max_cells: args.max_table_cells.unwrap_or_else(|| {
                unstructured::partition::delimited::TableOptions::default().max_cells
            }),
            ..unstructured::partition::delimited::TableOptions::default()
        },
        #[cfg(feature = "layout-onnx")]
        image_layout: layout_model
            .clone()
            .or_else(|| {
                (!args.extract_image_block_types.is_empty()
                    || args.extract_layout_pictures
                    || args.layout_picture_output_dir.is_some()
                    || args.infer_table_structure
                    || args.extract_table_as_cells)
                    .then(PathBuf::new)
            })
            .map(
                |model_path| unstructured::partition::layout::LayoutOptions {
                    model_path,
                    table_structure_model_path: table_model.clone(),
                    extract_picture_payloads: args.extract_layout_pictures,
                    extract_picture_output_dir: args.layout_picture_output_dir,
                    extract_image_block_types: args.extract_image_block_types,
                    extract_image_block_to_payload: args.extract_image_block_to_payload,
                    extract_image_block_output_dir: args.extract_image_block_output_dir,
                    extract_table_as_cells: args.extract_table_as_cells,
                    infer_table_structure: args.infer_table_structure
                        || args.extract_table_as_cells,
                    ..unstructured::partition::layout::LayoutOptions::default()
                },
            ),
    };
    let elements = if let Some(strategy) = args.chunk {
        let options = ChunkOptions {
            max_characters: args.max_characters.unwrap_or(500),
            ..ChunkOptions::default()
        };
        auto::partition_and_chunk_with_options(input, strategy, options, &partition_options)
            .map_err(|error| error.to_string())?
    } else {
        auto::partition_with_options(input, &partition_options)
            .map_err(|error| error.to_string())?
    };
    let values = elements
        .iter()
        .map(Element::to_json)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?
        .into_iter()
        .map(|json| {
            serde_json::from_str::<serde_json::Value>(&json).map_err(|error| error.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let output = if args.pretty {
        serde_json::to_string_pretty(&values)
    } else {
        serde_json::to_string(&values)
    }
    .map_err(|error| error.to_string())?;
    println!("{output}");
    Ok(())
}

fn parse_args() -> Result<Args, String> {
    let mut parsed = Args {
        pretty: true,
        ..Args::default()
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: unstructured [OPTIONS] <FILE|->\n\nOptions:\n  --format FORMAT       Override extension detection; required for stdin\n  --encoding LABEL      Decode input using a named character encoding\n  --markdown-extension NAME  Enable a Markdown extension (repeatable): tables,\n                        fenced-code, footnotes, strikethrough, task-lists,\n                        smart-punctuation, heading-attributes\n  --pdf-strategy MODE   Select auto, fast, ocr-only, or hi-res processing\n  --pdf-renderer NAME   Select poppler (default) or rasterrocket\n  --layout-model PATH   ONNX YOLOX model path (also UNSTRUCTURED_LAYOUT_MODEL)\n  --table-model PATH    ONNX Table Transformer model (also UNSTRUCTURED_TABLE_MODEL)\n  --ocr-engine ENGINE   Select tesseract (default), ocrs, or paddle\n  --ocrs-detection-model PATH  Ocrs text-detection RTen model override\n  --ocrs-recognition-model PATH  Ocrs text-recognition RTen model override\n  --extract-pdf-images  Emit embedded PDF raster images with Base64 payloads\n  --extract-layout-pictures  Attach YOLOX picture crops as PNG payloads\n  --layout-picture-output-dir PATH  Save detected picture crops as PNG files\n  --extract-image-block-type TYPE  Extract a YOLOX class crop (repeatable)\n  --extract-image-block-to-payload  Embed selected block crops as Base64 JPEGs\n  --extract-image-block-output-dir PATH  Save selected blocks (default: figures/)\n  --infer-table-structure  Emit reconstructed table HTML (layout-onnx + model)\n  --extract-table-cells  Include inferred table cells in metadata\n  --include-header      Use the first CSV/TSV row as a header\n  --no-table-html       Omit CSV/TSV text_as_html metadata\n  --max-table-cells N   Maximum estimated CSV/TSV table cells (default: 5000000)\n  --extract-forms        Emit AcroForm fields and inline OCR/text key-value pairs\n  --include-table-forms  Include detected table regions in visual form parsing\n  --page-breaks          Append a PageBreak after each PDF page or image page\n  --starting-page-number N  Set the first page number for PDF, image, DOCX, XLSX, and PPTX\n  --metadata-last-modified VALUE  Override last-modified metadata\n  --extract-epub-images  Embed EPUB image resources in Image elements\n  --extract-docx-images  Embed DOCX body pictures in Image elements\n  --extract-pptx-images  Embed PPTX slide pictures in Image elements\n  --no-pdf-coordinates  Skip Poppler text bounding-box extraction\n  --render-dpi N        Set PDF OCR rendering resolution (default: 350; PDF_RENDER_DPI)\n  --max-render-pixels N Maximum rendered pixels per page (default: 1000000000; PDF_RENDER_MAX_PIXELS_PER_PAGE; 0 disables)\n  --max-pdf-pages N    Reject layout analysis above this page count (0 disables)\n  --languages LANGS    Declare document languages (use + or comma separators)\n  --ocr-languages LANG  OCR languages (Paddle: eng or hin for Devanagari)\n  --chunk               Apply basic character-based chunking\n  --chunk-by-title      Apply title and page-boundary chunking\n  --max-chars N         Set chunk hard maximum (default: 500)\n  --unique-element-ids  Preserve UUID element IDs instead of deterministic hashes\n  --compact             Emit compact JSON\n  -h, --help            Show this help\n  -V, --version         Show version"
                );
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("{}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--format" => {
                let name = args.next().ok_or("--format requires a value")?;
                parsed.format = Some(
                    Format::from_extension(&name)
                        .ok_or_else(|| format!("unsupported format: {name}"))?,
                );
            }
            "--encoding" => {
                parsed.encoding = Some(args.next().ok_or("--encoding requires a value")?)
            }
            "--markdown-extension" => {
                let name = args.next().ok_or("--markdown-extension requires a value")?;
                let extension = match name.as_str() {
                    "tables" => MarkdownExtension::Tables,
                    "fenced-code" => MarkdownExtension::FencedCode,
                    "footnotes" => MarkdownExtension::Footnotes,
                    "strikethrough" => MarkdownExtension::Strikethrough,
                    "task-lists" => MarkdownExtension::TaskLists,
                    "smart-punctuation" => MarkdownExtension::SmartPunctuation,
                    "heading-attributes" => MarkdownExtension::HeadingAttributes,
                    _ => return Err(format!("unsupported Markdown extension: {name}")),
                };
                parsed
                    .markdown_extensions
                    .get_or_insert_with(Vec::new)
                    .push(extension);
            }
            "--pdf-strategy" => {
                let strategy = args.next().ok_or("--pdf-strategy requires a value")?;
                parsed.pdf_strategy = Some(match strategy.as_str() {
                    "auto" => PdfStrategy::Auto,
                    "fast" => PdfStrategy::Fast,
                    "ocr-only" => PdfStrategy::OcrOnly,
                    "hi-res" => PdfStrategy::HiRes,
                    _ => return Err(format!("unsupported PDF strategy: {strategy}")),
                });
            }
            "--pdf-renderer" => {
                let name = args.next().ok_or("--pdf-renderer requires a value")?;
                parsed.pdf_renderer = Some(match name.as_str() {
                    "poppler" => PdfRenderer::Poppler,
                    "rasterrocket" => PdfRenderer::RasterRocket,
                    _ => return Err(format!("unsupported PDF renderer: {name}")),
                });
            }
            "--render-dpi" => {
                let value = args.next().ok_or("--render-dpi requires a value")?;
                parsed.render_dpi = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid render DPI: {value}"))?,
                );
            }
            "--max-render-pixels" => {
                let value = args.next().ok_or("--max-render-pixels requires a value")?;
                parsed.max_render_pixels_per_page = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid maximum rendered pixel count: {value}"))?,
                );
            }
            "--max-pdf-pages" => {
                let value = args.next().ok_or("--max-pdf-pages requires a value")?;
                parsed.hi_res_max_pages = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid maximum PDF page count: {value}"))?,
                );
            }
            "--ocr-languages" => {
                parsed.ocr_languages = Some(args.next().ok_or("--ocr-languages requires a value")?);
            }
            "--languages" => {
                parsed.document_languages =
                    Some(args.next().ok_or("--languages requires a value")?);
            }
            "--ocr-engine" => {
                let name = args.next().ok_or("--ocr-engine requires a value")?;
                parsed.ocr_engine = Some(match name.as_str() {
                    "tesseract" => OcrEngine::Tesseract,
                    "ocrs" => OcrEngine::Ocrs,
                    "paddle" => OcrEngine::Paddle,
                    _ => return Err(format!("unsupported OCR engine: {name}")),
                });
            }
            "--ocrs-detection-model" => {
                parsed.ocrs_detection_model = Some(PathBuf::from(
                    args.next()
                        .ok_or("--ocrs-detection-model requires a path")?,
                ));
            }
            "--ocrs-recognition-model" => {
                parsed.ocrs_recognition_model = Some(PathBuf::from(
                    args.next()
                        .ok_or("--ocrs-recognition-model requires a path")?,
                ));
            }
            "--layout-model" => {
                parsed.layout_model = Some(PathBuf::from(
                    args.next().ok_or("--layout-model requires a path")?,
                ));
            }
            "--table-model" => {
                parsed.table_model = Some(PathBuf::from(
                    args.next().ok_or("--table-model requires a path")?,
                ));
            }
            "--extract-pdf-images" => parsed.extract_pdf_images = true,
            "--no-pdf-coordinates" => parsed.no_pdf_coordinates = true,
            "--extract-layout-pictures" => parsed.extract_layout_pictures = true,
            "--layout-picture-output-dir" => {
                parsed.layout_picture_output_dir = Some(PathBuf::from(
                    args.next()
                        .ok_or("--layout-picture-output-dir requires a path")?,
                ));
            }
            "--extract-image-block-type" => {
                let value = args
                    .next()
                    .ok_or("--extract-image-block-type requires Image, Picture, or Table")?;
                let category = match value.to_ascii_lowercase().as_str() {
                    "image" => ElementType::Image,
                    "picture" => ElementType::Picture,
                    "table" => ElementType::Table,
                    "caption" => ElementType::Caption,
                    "footnote" => ElementType::Footnote,
                    "formula" => ElementType::Formula,
                    "listitem" | "list-item" => ElementType::ListItem,
                    "pagefooter" | "page-footer" => ElementType::PageFooter,
                    "pageheader" | "page-header" => ElementType::PageHeader,
                    "sectionheader" | "section-header" => ElementType::SectionHeader,
                    "text" | "uncategorizedtext" => ElementType::Text,
                    "title" => ElementType::Title,
                    _ => return Err(format!("unsupported YOLOX layout class: {value}")),
                };
                parsed.extract_image_block_types.push(category);
            }
            "--extract-image-block-to-payload" => {
                parsed.extract_image_block_to_payload = true;
            }
            "--extract-image-block-output-dir" => {
                parsed.extract_image_block_output_dir = Some(PathBuf::from(
                    args.next()
                        .ok_or("--extract-image-block-output-dir requires a path")?,
                ));
            }
            "--extract-table-cells" => parsed.extract_table_as_cells = true,
            "--infer-table-structure" => parsed.infer_table_structure = true,
            "--include-header" => parsed.include_table_header = true,
            "--no-table-html" => parsed.no_table_html = true,
            "--max-table-cells" => {
                let value = args.next().ok_or("--max-table-cells requires a value")?;
                parsed.max_table_cells = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid maximum table cell count: {value}"))?,
                );
            }
            "--extract-forms" => parsed.extract_forms = true,
            "--include-table-forms" => parsed.include_table_forms = true,
            "--page-breaks" => parsed.include_page_breaks = true,
            "--metadata-last-modified" => {
                parsed.metadata_last_modified = Some(
                    args.next()
                        .ok_or("--metadata-last-modified requires a value")?,
                );
            }
            "--starting-page-number" => {
                let value = args
                    .next()
                    .ok_or("--starting-page-number requires a value")?;
                parsed.starting_page_number = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid starting page number: {value}"))?,
                );
            }
            "--extract-epub-images" => parsed.extract_epub_image_payloads = true,
            "--extract-docx-images" => parsed.extract_docx_image_payloads = true,
            "--extract-pptx-images" => parsed.extract_pptx_image_payloads = true,
            "--max-chars" => {
                let value = args.next().ok_or("--max-chars requires a value")?;
                parsed.max_characters = Some(
                    value
                        .parse()
                        .map_err(|_| format!("invalid character limit: {value}"))?,
                );
            }
            "--chunk" => parsed.chunk = Some(ChunkStrategy::Basic),
            "--chunk-by-title" => {
                parsed.chunk = Some(ChunkStrategy::ByTitle {
                    combine_text_under_n_chars: None,
                    multipage_sections: true,
                })
            }
            "--compact" => parsed.pretty = false,
            "--unique-element-ids" => parsed.unique_element_ids = true,
            "-" => parsed.stdin = true,
            value if value.starts_with('-') => return Err(format!("unknown option: {value}")),
            value => {
                if parsed.file.replace(PathBuf::from(value)).is_some() {
                    return Err("only one input file can be specified".to_owned());
                }
            }
        }
    }
    if parsed.stdin && parsed.file.is_some() {
        return Err("stdin marker '-' cannot be combined with a file path".to_owned());
    }
    Ok(parsed)
}
