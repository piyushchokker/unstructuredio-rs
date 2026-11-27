//! Elements and metadata shared by document partitioners.

use super::coordinates::{CoordinateError, CoordinateSystem, Dimension};
use base64::Engine;
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::io::{Read, Write};
use uuid::Uuid;

/// Categories emitted by the Python package's document element model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ElementType {
    Title,
    Text,
    UncategorizedText,
    NarrativeText,
    BulletedText,
    Paragraph,
    Abstract,
    Threading,
    Form,
    FieldName,
    Value,
    Link,
    CompositeElement,
    Image,
    Picture,
    FigureCaption,
    Figure,
    Caption,
    List,
    ListItem,
    ListItemOther,
    Checked,
    Unchecked,
    CheckBoxChecked,
    CheckBoxUnchecked,
    RadioButtonChecked,
    RadioButtonUnchecked,
    Address,
    EmailAddress,
    PageBreak,
    Formula,
    Table,
    Header,
    Headline,
    Subheadline,
    PageHeader,
    SectionHeader,
    Footer,
    Footnote,
    PageFooter,
    PageNumber,
    CodeSnippet,
    FormKeysValues,
    DocumentData,
    TableChunk,
    CheckBox,
}

/// Rule used to merge one metadata field when adjacent text elements are chunked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConsolidationStrategy {
    Drop,
    First,
    StringConcatenate,
    ListConcatenate,
    ListUnique,
    DictListUnique,
}

impl ConsolidationStrategy {
    /// Return the strategy's Python-compatible string value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Drop => "drop",
            Self::First => "first",
            Self::StringConcatenate => "string_concatenate",
            Self::ListConcatenate => "LIST_CONCATENATE",
            Self::ListUnique => "list_unique",
            Self::DictListUnique => "dict_list_unique",
        }
    }

    /// Return the field merge rules used by the Python chunker.
    pub fn field_strategies() -> &'static [(&'static str, Self)] {
        use ConsolidationStrategy::{
            DictListUnique, Drop, First, ListConcatenate, ListUnique, StringConcatenate,
        };
        &[
            ("attached_to_filename", First),
            ("cc_recipient", First),
            ("bcc_recipient", First),
            ("category_depth", Drop),
            ("coordinates", Drop),
            ("data_source", First),
            ("detection_class_prob", Drop),
            ("detection_origin", Drop),
            ("enrichment_origins", DictListUnique),
            ("emphasized_text_contents", ListConcatenate),
            ("emphasized_text_tags", ListConcatenate),
            ("file_directory", First),
            ("filename", First),
            ("filetype", First),
            ("header_footer_type", Drop),
            ("image_url", Drop),
            ("image_path", Drop),
            ("image_base64", Drop),
            ("image_mime_type", Drop),
            ("is_continuation", Drop),
            ("is_extracted", Drop),
            ("languages", ListUnique),
            ("last_modified", First),
            ("link_texts", ListConcatenate),
            ("link_urls", ListConcatenate),
            ("link_start_indexes", Drop),
            ("links", Drop),
            ("email_message_id", First),
            ("max_characters", Drop),
            ("orig_elements", Drop),
            ("page_name", First),
            ("page_number", First),
            ("parent_id", Drop),
            ("routing", Drop),
            ("routing_score", Drop),
            ("sent_from", First),
            ("sent_to", First),
            ("signature", First),
            ("style_name", Drop),
            ("subject", First),
            ("text_as_html", StringConcatenate),
            ("table_as_cells", First),
            ("table_extraction_method", First),
            ("table_id", Drop),
            ("chunk_index", Drop),
            ("num_carried_over_header_rows", Drop),
            ("url", First),
            ("segment_start_seconds", Drop),
            ("segment_end_seconds", Drop),
            ("key_value_pairs", Drop),
        ]
    }
}

impl ElementType {
    /// Return the exact category string used by Python serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Title => "Title",
            Self::Text => "UncategorizedText",
            Self::UncategorizedText => "UncategorizedText",
            Self::NarrativeText => "NarrativeText",
            Self::BulletedText => "BulletedText",
            Self::Paragraph => "Paragraph",
            Self::Abstract => "Abstract",
            Self::Threading => "Threading",
            Self::Form => "Form",
            Self::FieldName => "Field-Name",
            Self::Value => "Value",
            Self::Link => "Link",
            Self::CompositeElement => "CompositeElement",
            Self::Image => "Image",
            Self::Picture => "Picture",
            Self::FigureCaption => "FigureCaption",
            Self::Figure => "Figure",
            Self::Caption => "Caption",
            Self::List => "List",
            Self::ListItem => "ListItem",
            Self::ListItemOther => "List-item",
            Self::Checked => "Checked",
            Self::Unchecked => "Unchecked",
            Self::CheckBoxChecked => "CheckBoxChecked",
            Self::CheckBoxUnchecked => "CheckBoxUnchecked",
            Self::RadioButtonChecked => "RadioButtonChecked",
            Self::RadioButtonUnchecked => "RadioButtonUnchecked",
            Self::Address => "Address",
            Self::EmailAddress => "EmailAddress",
            Self::PageBreak => "PageBreak",
            Self::Formula => "Formula",
            Self::Table => "Table",
            Self::Header => "Header",
            Self::Headline => "Headline",
            Self::Subheadline => "Subheadline",
            Self::PageHeader => "Page-header",
            Self::SectionHeader => "Section-header",
            Self::Footer => "Footer",
            Self::Footnote => "Footnote",
            Self::PageFooter => "Page-footer",
            Self::PageNumber => "PageNumber",
            Self::CodeSnippet => "CodeSnippet",
            Self::FormKeysValues => "FormKeysValues",
            Self::DocumentData => "DocumentData",
            Self::TableChunk => "TableChunk",
            Self::CheckBox => "CheckBox",
        }
    }

    pub(crate) fn from_serialized_type(value: &str) -> Option<Self> {
        Some(match value {
            "Title" | "Section-header" | "Headline" | "Subheadline" | "Field-Name" => Self::Title,
            "UncategorizedText" => Self::Text,
            "CompositeElement" => Self::CompositeElement,
            "Text" | "NarrativeText" | "Paragraph" | "Abstract" | "Threading" | "Value"
            | "Link" => Self::NarrativeText,
            "Form" => Self::Form,
            "ListItem" | "BulletedText" | "List-item" => Self::ListItem,
            "Header" | "Page-header" => Self::Header,
            "Footer" | "Page-footer" | "Footnote" => Self::Footer,
            "FigureCaption" | "Caption" => Self::FigureCaption,
            "Image" | "Figure" | "Picture" => Self::Image,
            "Table" => Self::Table,
            "Address" => Self::Address,
            "EmailAddress" => Self::EmailAddress,
            "Formula" => Self::Formula,
            "PageBreak" => Self::PageBreak,
            "CodeSnippet" => Self::CodeSnippet,
            "PageNumber" => Self::PageNumber,
            "FormKeysValues" => Self::FormKeysValues,
            "DocumentData" => Self::DocumentData,
            "TableChunk" => Self::TableChunk,
            "CheckBox" => Self::CheckBox,
            _ => return None,
        })
    }
}

/// An invariant-preserving pair of points and a coordinate system.
#[derive(Clone, Debug, PartialEq)]
pub enum CoordinatesMetadata {
    /// No geometric information is present.
    Empty,
    /// Points expressed in the given coordinate system.
    Present {
        points: Vec<(Dimension, Dimension)>,
        system: CoordinateSystem,
    },
}

/// A form key or value, optionally linked to a source layout element.
#[derive(Clone, Debug)]
pub struct FormKeyOrValue {
    /// The extracted key or value text.
    pub text: String,
    /// ID of the originating layout element, when one is available.
    pub layout_element_id: Option<String>,
    /// The restored source element, when the payload contains one.
    pub custom_element: Option<Box<Element>>,
}

/// One extracted key/value form pair.
#[derive(Clone, Debug)]
pub struct FormKeyValuePair {
    /// The key side of the pair.
    pub key: FormKeyOrValue,
    /// The value side, which may be absent for an unfilled field.
    pub value: Option<FormKeyOrValue>,
    /// Confidence reported by the form extractor.
    pub confidence: f64,
}

/// Errors while constructing or decoding document metadata.
#[derive(Debug)]
pub enum MetadataError {
    /// Points and their coordinate system must be supplied together.
    IncompleteCoordinates,
    /// A metadata JSON string could not be parsed.
    InvalidJson(String),
    /// A coordinate payload is missing or contains invalid fields.
    InvalidCoordinates,
    /// Metadata must be a JSON object.
    InvalidMetadataShape,
    /// Data source metadata must be an object when present.
    InvalidDataSourceShape,
    /// Compressed original elements could not be encoded or decoded.
    InvalidOrigElements(String),
    /// Key/value form metadata could not be restored or serialized.
    InvalidKeyValuePairs(String),
}

impl fmt::Display for MetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IncompleteCoordinates => {
                f.write_str("coordinates points and system must be present together")
            }
            Self::InvalidJson(error) => write!(f, "invalid metadata JSON: {error}"),
            Self::InvalidCoordinates => f.write_str("invalid coordinate metadata"),
            Self::InvalidMetadataShape => f.write_str("metadata JSON must be an object"),
            Self::InvalidDataSourceShape => f.write_str("data_source metadata must be an object"),
            Self::InvalidOrigElements(error) => {
                write!(f, "invalid orig_elements metadata: {error}")
            }
            Self::InvalidKeyValuePairs(error) => {
                write!(f, "invalid key_value_pairs metadata: {error}")
            }
        }
    }
}

impl std::error::Error for MetadataError {}

/// Errors encountered while restoring serialized elements.
#[derive(Debug)]
pub enum ElementParseError {
    /// The input was not valid JSON.
    InvalidJson(String),
    /// The root value must be an array of element objects.
    InvalidElementList,
    /// A recognized element omitted a required field.
    MissingField(&'static str),
    /// Element IDs must be strings or null.
    InvalidElementId,
    /// Metadata could not be restored.
    Metadata(MetadataError),
}

impl fmt::Display for ElementParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(error) => write!(f, "invalid element JSON: {error}"),
            Self::InvalidElementList => f.write_str("element JSON must be an array of objects"),
            Self::MissingField(field) => write!(f, "element is missing required field '{field}'"),
            Self::InvalidElementId => f.write_str("element_id must be a string or null"),
            Self::Metadata(error) => write!(f, "invalid element metadata: {error}"),
        }
    }
}

impl std::error::Error for ElementParseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Metadata(error) => Some(error),
            _ => None,
        }
    }
}

impl CoordinatesMetadata {
    /// Build coordinate metadata, rejecting an incomplete pair.
    pub fn new(
        points: Option<Vec<(Dimension, Dimension)>>,
        system: Option<CoordinateSystem>,
    ) -> Result<Self, MetadataError> {
        match (points, system) {
            (None, None) => Ok(Self::Empty),
            (Some(points), Some(system)) => Ok(Self::Present { points, system }),
            _ => Err(MetadataError::IncompleteCoordinates),
        }
    }

    /// Read coordinate metadata from Python-compatible JSON.
    pub fn from_json(json: &str) -> Result<Self, MetadataError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))?;
        Self::from_value(&value)
    }

    /// Return the coordinate points, if present.
    pub fn points(&self) -> Option<&[(Dimension, Dimension)]> {
        match self {
            Self::Empty => None,
            Self::Present { points, .. } => Some(points),
        }
    }

    /// Return the coordinate system, if present.
    pub const fn system(&self) -> Option<CoordinateSystem> {
        match self {
            Self::Empty => None,
            Self::Present { system, .. } => Some(*system),
        }
    }

    /// Serialize in the shape used by `ElementMetadata.to_dict()`.
    pub fn to_json(&self) -> Result<String, MetadataError> {
        serde_json::to_string(&self.to_value())
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))
    }

    fn to_value(&self) -> Value {
        match self {
            Self::Empty => {
                let mut value = Map::new();
                value.insert("points".into(), Value::Null);
                value.insert("system".into(), Value::Null);
                value.insert("layout_width".into(), Value::Null);
                value.insert("layout_height".into(), Value::Null);
                Value::Object(value)
            }
            Self::Present { points, system } => {
                let (width, height) = system.dimensions_as_json();
                let mut value = Map::new();
                value.insert(
                    "points".into(),
                    Value::Array(
                        points
                            .iter()
                            .map(|(x, y)| Value::Array(vec![x.to_json_value(), y.to_json_value()]))
                            .collect(),
                    ),
                );
                value.insert("system".into(), Value::String(system.type_name().into()));
                value.insert("layout_width".into(), width);
                value.insert("layout_height".into(), height);
                Value::Object(value)
            }
        }
    }

    fn from_value(value: &Value) -> Result<Self, MetadataError> {
        if value.is_null() {
            return Err(MetadataError::InvalidCoordinates);
        }
        let object = value.as_object().ok_or(MetadataError::InvalidCoordinates)?;
        let points_value = object.get("points").filter(|item| !item.is_null());
        let points = points_value
            .map(|points| {
                points
                    .as_array()
                    .ok_or(MetadataError::InvalidCoordinates)?
                    .iter()
                    .map(|point| {
                        let pair = point.as_array().ok_or(MetadataError::InvalidCoordinates)?;
                        if pair.len() != 2 {
                            return Err(MetadataError::InvalidCoordinates);
                        }
                        let x = dimension_from_value(&pair[0])
                            .ok_or(MetadataError::InvalidCoordinates)?;
                        let y = dimension_from_value(&pair[1])
                            .ok_or(MetadataError::InvalidCoordinates)?;
                        Ok((x, y))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let system_name = object.get("system").and_then(Value::as_str);
        let width = object.get("layout_width").and_then(dimension_from_value);
        let height = object.get("layout_height").and_then(dimension_from_value);
        let system = match system_name {
            Some("RelativeCoordinateSystem") => Some(CoordinateSystem::relative()),
            Some("PixelSpace") => match (width, height) {
                (Some(width), Some(height)) => Some(CoordinateSystem::pixel(width, height)),
                _ => None,
            },
            Some("PointSpace") => match (width, height) {
                (Some(width), Some(height)) => Some(CoordinateSystem::point(width, height)),
                _ => None,
            },
            Some("CoordinateSystem") => match (width, height) {
                (Some(width), Some(height)) => Some(CoordinateSystem::new(width, height)),
                _ => None,
            },
            Some(_) | None => None,
        };
        Self::new(points, system)
    }
}

/// Metadata fields describing where a document originated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DataSourceMetadata {
    fields: Map<String, Value>,
}

impl DataSourceMetadata {
    /// Parse data source metadata, ignoring keys unknown to the Python data model.
    pub fn from_json(json: &str) -> Result<Self, MetadataError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))?;
        if !value.is_object() {
            return Err(MetadataError::InvalidDataSourceShape);
        }
        let Value::Object(fields) = data_source_value(&value) else {
            return Err(MetadataError::InvalidDataSourceShape);
        };
        Ok(Self { fields })
    }

    /// Serialize populated data source fields in insertion order.
    pub fn to_json(&self) -> Result<String, MetadataError> {
        serde_json::to_string(&self.to_value())
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))
    }

    /// Set a supported data source field using a JSON value.
    pub fn set_json(&mut self, name: &str, json: &str) -> Result<(), MetadataError> {
        const FIELDS: &[&str] = &[
            "url",
            "version",
            "record_locator",
            "date_created",
            "date_modified",
            "date_processed",
            "permissions_data",
        ];
        if !FIELDS.contains(&name) {
            return Ok(());
        }
        let value: Value = serde_json::from_str(json)
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))?;
        if value.is_null() {
            self.fields.remove(name);
        } else {
            self.fields.insert(name.to_owned(), value);
        }
        Ok(())
    }

    /// Get one data source field as compact JSON.
    pub fn get_json(&self, name: &str) -> Option<String> {
        self.fields
            .get(name)
            .and_then(|value| serde_json::to_string(value).ok())
    }

    fn to_value(&self) -> Value {
        Value::Object(self.fields.clone())
    }
}

/// Dynamic, sparse metadata attached to an element.
#[derive(Clone, Debug, Default)]
pub struct ElementMetadata {
    fields: Map<String, Value>,
}

impl PartialEq for ElementMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.fields
            .iter()
            .filter(|(name, _)| name.as_str() != "detection_origin")
            .eq(other
                .fields
                .iter()
                .filter(|(name, _)| name.as_str() != "detection_origin"))
    }
}

const KNOWN_METADATA_FIELDS: &[&str] = &[
    "attached_to_filename",
    "category_depth",
    "coordinates",
    "data_source",
    "detection_class_prob",
    "detection_origin",
    "enrichment_origins",
    "emphasized_text_contents",
    "emphasized_text_tags",
    "file_directory",
    "filename",
    "filetype",
    "image_url",
    "image_path",
    "image_base64",
    "image_mime_type",
    "header_footer_type",
    "is_continuation",
    "key_value_pairs",
    "languages",
    "last_modified",
    "link_texts",
    "link_urls",
    "link_start_indexes",
    "links",
    "orig_elements",
    "page_name",
    "page_number",
    "parent_id",
    "routing",
    "routing_score",
    "bcc_recipient",
    "cc_recipient",
    "email_message_id",
    "sent_from",
    "sent_to",
    "subject",
    "signature",
    "style_name",
    "text_as_html",
    "is_extracted",
    "table_as_cells",
    "table_extraction_method",
    "table_id",
    "chunk_index",
    "num_carried_over_header_rows",
    "url",
    "segment_end_seconds",
    "segment_start_seconds",
];

impl ElementMetadata {
    /// Create empty metadata.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a JSON-compatible metadata field. A null value removes the field.
    pub fn set_json(&mut self, name: impl Into<String>, json: &str) -> Result<(), MetadataError> {
        let name = name.into();
        let value: Value = serde_json::from_str(json)
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))?;
        if name == "coordinates" && !value.is_null() {
            CoordinatesMetadata::from_value(&value)?;
        }
        let value = if name == "data_source" && !value.is_null() {
            if !value.is_object() {
                return Err(MetadataError::InvalidDataSourceShape);
            }
            data_source_value(&value)
        } else {
            value
        };
        self.set_value(name, value);
        Ok(())
    }

    /// Return a metadata field as compact JSON, when present.
    pub fn get_json(&self, name: &str) -> Option<String> {
        self.fields
            .get(name)
            .and_then(|value| serde_json::to_string(value).ok())
    }

    /// Store original elements in Python-compatible Base64/zlib JSON form.
    pub fn set_orig_elements(&mut self, elements: &[Element]) -> Result<(), MetadataError> {
        let values = elements
            .iter()
            .map(Element::to_staging_value)
            .collect::<Result<Vec<_>, _>>()?;
        let json = serde_json::to_vec(&values)
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))?;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(&json)
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))?;
        let compressed = encoder
            .finish()
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(compressed);
        self.set_value("orig_elements", Value::String(encoded));
        Ok(())
    }

    /// Restore original elements from Python-compatible Base64/zlib JSON metadata.
    pub fn orig_elements(&self) -> Result<Option<Vec<Element>>, MetadataError> {
        let Some(value) = self.fields.get("orig_elements") else {
            return Ok(None);
        };
        let encoded = value.as_str().ok_or_else(|| {
            MetadataError::InvalidOrigElements("expected a Base64 string".to_owned())
        })?;
        let compressed = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))?;
        let decoder = ZlibDecoder::new(compressed.as_slice());
        let mut json = Vec::new();
        decoder
            .take(200 * 1024 * 1024 + 1)
            .read_to_end(&mut json)
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))?;
        if json.len() > 200 * 1024 * 1024 {
            return Err(MetadataError::InvalidOrigElements(
                "decompressed data exceeds 200 MiB".to_owned(),
            ));
        }
        let json = String::from_utf8(json)
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))?;
        Element::elements_from_json(&json)
            .map(Some)
            .map_err(|error| MetadataError::InvalidOrigElements(error.to_string()))
    }

    /// Store typed key/value form data in Python-compatible metadata shape.
    pub fn set_key_value_pairs(&mut self, pairs: &[FormKeyValuePair]) -> Result<(), MetadataError> {
        let values = pairs
            .iter()
            .map(form_pair_to_value)
            .collect::<Result<Vec<_>, _>>()?;
        self.set_value("key_value_pairs", Value::Array(values));
        Ok(())
    }

    /// Restore form key/value pairs, including their nested custom elements.
    pub fn key_value_pairs(&self) -> Result<Option<Vec<FormKeyValuePair>>, MetadataError> {
        let Some(value) = self.fields.get("key_value_pairs") else {
            return Ok(None);
        };
        let pairs = value
            .as_array()
            .ok_or_else(|| MetadataError::InvalidKeyValuePairs("expected an array".to_owned()))?;
        pairs
            .iter()
            .map(form_pair_from_value)
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// Serialize populated fields except debug-only metadata.
    pub fn fields_json(&self) -> Result<String, MetadataError> {
        let mut fields = self.fields.clone();
        fields.remove("detection_origin");
        serde_json::to_string(&Value::Object(fields))
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))
    }

    /// Serialize populated declared metadata fields, excluding ad hoc fields.
    pub fn known_fields_json(&self) -> Result<String, MetadataError> {
        let mut fields = Map::new();
        for name in KNOWN_METADATA_FIELDS {
            if *name != "detection_origin"
                && let Some(value) = self.fields.get(*name)
            {
                fields.insert((*name).to_owned(), value.clone());
            }
        }
        serde_json::to_string(&Value::Object(fields))
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))
    }

    /// Merge populated fields from another metadata value into this one.
    pub fn update_from(&mut self, other: &Self) {
        for (name, value) in &other.fields {
            if name != "detection_origin" {
                self.fields.insert(name.clone(), value.clone());
            }
        }
    }

    /// Set a filename path and split it into `file_directory` and `filename`.
    pub fn set_filename(&mut self, filename: Option<&std::path::Path>) {
        let Some(filename) = filename else { return };
        if let Some(parent) = filename
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        {
            self.set_value(
                "file_directory",
                Value::String(parent.to_string_lossy().into_owned()),
            );
        }
        if let Some(name) = filename.file_name() {
            self.set_value(
                "filename",
                Value::String(name.to_string_lossy().into_owned()),
            );
        }
    }

    /// Return the optional filename metadata field.
    pub fn filename(&self) -> Option<&str> {
        self.fields.get("filename").and_then(Value::as_str)
    }

    /// Return the optional page number metadata field.
    pub fn page_number(&self) -> Option<i64> {
        self.fields.get("page_number").and_then(Value::as_i64)
    }

    fn page_number_json(&self) -> Option<&Value> {
        self.fields.get("page_number")
    }

    fn parent_id(&self) -> Option<&str> {
        self.fields.get("parent_id").and_then(Value::as_str)
    }

    fn set_parent_id(&mut self, value: &str) {
        self.fields
            .insert("parent_id".into(), Value::String(value.to_owned()));
    }

    /// Replace the coordinate metadata attached to this record.
    pub fn set_coordinates(&mut self, coordinates: CoordinatesMetadata) {
        self.fields
            .insert("coordinates".into(), coordinates.to_value());
    }

    /// Read and validate the coordinate metadata attached to this record.
    pub fn coordinates(&self) -> Result<Option<CoordinatesMetadata>, MetadataError> {
        self.fields
            .get("coordinates")
            .map(CoordinatesMetadata::from_value)
            .transpose()
    }

    /// Set or clear data source metadata.
    pub fn set_data_source(&mut self, data_source: Option<DataSourceMetadata>) {
        match data_source {
            Some(data_source) => {
                self.fields
                    .insert("data_source".into(), data_source.to_value());
            }
            None => {
                self.fields.remove("data_source");
            }
        }
    }

    /// Read typed data source metadata when present.
    pub fn data_source(&self) -> Result<Option<DataSourceMetadata>, MetadataError> {
        self.fields
            .get("data_source")
            .map(|value| {
                serde_json::to_string(value)
                    .map_err(|error| MetadataError::InvalidJson(error.to_string()))
                    .and_then(|serialized| DataSourceMetadata::from_json(&serialized))
            })
            .transpose()
    }

    /// Add or replace a field from a JSON string, preserving object key order.
    pub(crate) fn set_value(&mut self, name: impl Into<String>, value: Value) {
        let name = name.into();
        if value.is_null() {
            self.fields.remove(&name);
        } else if name != "detection_origin" || debug_metadata_enabled() {
            self.fields.insert(name, value);
        }
    }

    /// Serialize sparse metadata in insertion order.
    pub fn to_json(&self) -> Result<String, MetadataError> {
        serde_json::to_string(&self.to_value())
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))
    }

    fn to_value(&self) -> Value {
        let mut fields = self.fields.clone();
        fields.remove("detection_origin");
        fields.retain(|name, value| match value {
            Value::Array(values) => {
                !values.is_empty() || matches!(name.as_str(), "orig_elements" | "key_value_pairs")
            }
            Value::Object(values) => !values.is_empty() || name == "data_source",
            _ => true,
        });
        Value::Object(fields)
    }

    /// Parse metadata produced by this crate or the Python package.
    pub fn from_json(json: &str) -> Result<Self, MetadataError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))?;
        let fields = value
            .as_object()
            .ok_or(MetadataError::InvalidMetadataShape)?;
        let mut metadata = Self::default();
        for (name, value) in fields {
            if name == "detection_origin" && !debug_metadata_enabled() {
                continue;
            }
            if name == "coordinates" {
                let coordinates = CoordinatesMetadata::from_value(value)?;
                metadata.fields.insert(name.clone(), coordinates.to_value());
            } else if name == "data_source" {
                if !value.is_object() {
                    return Err(MetadataError::InvalidDataSourceShape);
                }
                metadata
                    .fields
                    .insert(name.clone(), data_source_value(value));
            } else if value.is_null() {
                continue;
            } else {
                metadata.fields.insert(name.clone(), value.clone());
            }
        }
        Ok(metadata)
    }
}

fn form_pair_from_value(value: &Value) -> Result<FormKeyValuePair, MetadataError> {
    let object = value.as_object().ok_or_else(|| {
        MetadataError::InvalidKeyValuePairs("each pair must be an object".to_owned())
    })?;
    let key = object
        .get("key")
        .ok_or_else(|| MetadataError::InvalidKeyValuePairs("pair is missing key".to_owned()))
        .and_then(form_key_or_value_from_value)?;
    let value = match object.get("value") {
        None | Some(Value::Null) => None,
        Some(value) => Some(form_key_or_value_from_value(value)?),
    };
    let confidence = object
        .get("confidence")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            MetadataError::InvalidKeyValuePairs("confidence must be a number".to_owned())
        })?;
    if !confidence.is_finite() {
        return Err(MetadataError::InvalidKeyValuePairs(
            "confidence must be finite".to_owned(),
        ));
    }
    Ok(FormKeyValuePair {
        key,
        value,
        confidence,
    })
}

fn form_key_or_value_from_value(value: &Value) -> Result<FormKeyOrValue, MetadataError> {
    let object = value.as_object().ok_or_else(|| {
        MetadataError::InvalidKeyValuePairs("key and value entries must be objects".to_owned())
    })?;
    let text = object
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            MetadataError::InvalidKeyValuePairs("key/value text must be a string".to_owned())
        })?
        .to_owned();
    let layout_element_id = match object.get("layout_element_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => Some(value.clone()),
        Some(_) => {
            return Err(MetadataError::InvalidKeyValuePairs(
                "layout_element_id must be a string or null".to_owned(),
            ));
        }
    };
    let custom_element = match object.get("custom_element") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let json = serde_json::to_string(&Value::Array(vec![value.clone()]))
                .map_err(|error| MetadataError::InvalidKeyValuePairs(error.to_string()))?;
            let mut elements = Element::elements_from_json(&json)
                .map_err(|error| MetadataError::InvalidKeyValuePairs(error.to_string()))?;
            if elements.len() != 1 {
                return Err(MetadataError::InvalidKeyValuePairs(
                    "custom_element must contain a supported element".to_owned(),
                ));
            }
            Some(Box::new(elements.remove(0)))
        }
    };
    Ok(FormKeyOrValue {
        text,
        layout_element_id,
        custom_element,
    })
}

fn form_pair_to_value(pair: &FormKeyValuePair) -> Result<Value, MetadataError> {
    if !pair.confidence.is_finite() {
        return Err(MetadataError::InvalidKeyValuePairs(
            "confidence must be finite".to_owned(),
        ));
    }
    let mut value = Map::new();
    value.insert("key".to_owned(), form_key_or_value_to_value(&pair.key)?);
    value.insert(
        "value".to_owned(),
        pair.value
            .as_ref()
            .map(form_key_or_value_to_value)
            .transpose()?
            .unwrap_or(Value::Null),
    );
    value.insert("confidence".to_owned(), json_number(pair.confidence));
    Ok(Value::Object(value))
}

fn form_key_or_value_to_value(value: &FormKeyOrValue) -> Result<Value, MetadataError> {
    let mut object = Map::new();
    object.insert("text".to_owned(), Value::String(value.text.clone()));
    object.insert(
        "layout_element_id".to_owned(),
        value
            .layout_element_id
            .as_ref()
            .map_or(Value::Null, |id| Value::String(id.clone())),
    );
    object.insert(
        "custom_element".to_owned(),
        value
            .custom_element
            .as_ref()
            .map(|element| element.to_value())
            .unwrap_or(Value::Null),
    );
    Ok(Value::Object(object))
}

fn debug_metadata_enabled() -> bool {
    std::env::var_os("UNSTRUCTURED_INCLUDE_DEBUG_METADATA").is_some_and(|value| !value.is_empty())
}

fn data_source_value(value: &Value) -> Value {
    const FIELDS: &[&str] = &[
        "url",
        "version",
        "record_locator",
        "date_created",
        "date_modified",
        "date_processed",
        "permissions_data",
    ];
    let Some(object) = value.as_object() else {
        return Value::Object(Map::new());
    };
    Value::Object(
        object
            .iter()
            .filter(|(key, item)| FIELDS.contains(&key.as_str()) && !item.is_null())
            .map(|(key, item)| (key.clone(), item.clone()))
            .collect(),
    )
}

/// One semantically coherent component of a document.
#[derive(Clone, Debug)]
pub struct Element {
    kind: ElementType,
    element_id: String,
    text: String,
    metadata: ElementMetadata,
    embeddings: Option<Vec<f64>>,
    checked: Option<Value>,
}

impl Element {
    /// Construct an element with a newly generated UUID.
    pub fn new(kind: ElementType, text: impl Into<String>) -> Self {
        Self {
            kind,
            element_id: Uuid::new_v4().to_string(),
            text: text.into(),
            metadata: ElementMetadata::default(),
            embeddings: None,
            checked: (kind == ElementType::CheckBox).then_some(Value::Bool(false)),
        }
    }

    /// Construct an element with an existing serialized ID.
    pub fn with_id(kind: ElementType, text: impl Into<String>, id: impl Into<String>) -> Self {
        let mut element = Self::new(kind, text);
        element.element_id = id.into();
        element
    }

    /// Return the element category.
    pub const fn kind(&self) -> ElementType {
        self.kind
    }

    /// Change the element category while keeping its text and metadata.
    pub fn set_kind(&mut self, kind: ElementType) {
        self.kind = kind;
        if kind == ElementType::CheckBox {
            self.checked.get_or_insert(Value::Bool(false));
        } else {
            self.checked = None;
        }
    }

    /// Return the category emitted in a Python-compatible element dictionary.
    pub const fn category(&self) -> &'static str {
        match self.kind {
            ElementType::CheckBox => ElementType::UncategorizedText.as_str(),
            other => other.as_str(),
        }
    }

    /// Return the element's stable ID.
    pub fn id(&self) -> &str {
        &self.element_id
    }

    /// Return the element text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Replace the element text.
    pub fn set_text(&mut self, text: impl Into<String>) {
        self.text = text.into();
    }

    /// Borrow the element metadata.
    pub fn metadata(&self) -> &ElementMetadata {
        &self.metadata
    }

    /// Mutably borrow the element metadata.
    pub fn metadata_mut(&mut self) -> &mut ElementMetadata {
        &mut self.metadata
    }

    /// Restore a sequence of elements from Python-compatible JSON.
    ///
    /// Element types not supported by the Python `elements_from_dicts` factory
    /// are skipped, matching that factory's behavior.
    pub fn elements_from_json(json: &str) -> Result<Vec<Self>, ElementParseError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| ElementParseError::InvalidJson(error.to_string()))?;
        let items = value
            .as_array()
            .ok_or(ElementParseError::InvalidElementList)?;
        let mut elements = Vec::new();
        for item in items {
            let object = item
                .as_object()
                .ok_or(ElementParseError::InvalidElementList)?;
            let Some(type_name) = object.get("type").and_then(Value::as_str) else {
                continue;
            };
            let Some(kind) = ElementType::from_serialized_type(type_name) else {
                continue;
            };
            let metadata = match object.get("metadata") {
                None | Some(Value::Null) => ElementMetadata::default(),
                Some(value) => {
                    let serialized = serde_json::to_string(value)
                        .map_err(|error| ElementParseError::InvalidJson(error.to_string()))?;
                    ElementMetadata::from_json(&serialized).map_err(ElementParseError::Metadata)?
                }
            };
            let element_id = object
                .get("element_id")
                .map(|value| {
                    if value.is_null() {
                        Ok(None)
                    } else {
                        value
                            .as_str()
                            .map(|id| Some(id.to_owned()))
                            .ok_or(ElementParseError::InvalidElementId)
                    }
                })
                .transpose()?
                .flatten();
            let mut element = if kind == ElementType::CheckBox {
                let checked = object
                    .get("checked")
                    .cloned()
                    .ok_or(ElementParseError::MissingField("checked"))?;
                let mut element = Self::new(kind, "");
                element.checked = Some(checked);
                element
            } else {
                let text = object
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or(ElementParseError::MissingField("text"))?;
                Self::new(kind, text)
            };
            if let Some(id) = element_id {
                element.element_id = id;
            }
            element.metadata = metadata;
            elements.push(element);
        }
        Ok(elements)
    }

    /// Set the element's optional geometry.
    pub fn set_coordinates(&mut self, coordinates: CoordinatesMetadata) {
        self.metadata.set_coordinates(coordinates);
    }

    /// Set an optional embedding vector.
    pub fn set_embeddings(&mut self, embeddings: Option<Vec<f64>>) {
        self.embeddings = embeddings;
    }

    /// Set the checked state for a checkbox element.
    pub fn set_checked(&mut self, checked: bool) {
        if self.kind == ElementType::CheckBox {
            self.checked = Some(Value::Bool(checked));
        }
    }

    /// Return the checkbox state when it is represented as a boolean.
    pub fn checked(&self) -> Option<bool> {
        self.checked.as_ref().and_then(Value::as_bool)
    }

    /// Apply a text transformation.
    pub fn apply(&mut self, cleaner: impl FnOnce(&str) -> String) {
        self.text = cleaner(&self.text);
    }

    /// Set a deterministic element ID derived from text and source metadata.
    pub fn id_to_hash(&mut self, sequence_number: usize) -> String {
        let filename = self.metadata.filename().unwrap_or("None");
        let page_number = self.metadata.page_number_json().map_or_else(
            || "None".to_owned(),
            |value| match value {
                Value::String(value) => value.clone(),
                Value::Number(value) => value.to_string(),
                Value::Bool(value) => if *value { "True" } else { "False" }.to_owned(),
                Value::Null => "None".to_owned(),
                _ => value.to_string(),
            },
        );
        let input = format!("{filename}{}{page_number}{sequence_number}", self.text);
        let digest = Sha256::digest(input.as_bytes());
        self.element_id = digest[..16]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        self.element_id.clone()
    }

    /// Convert the element's coordinates to another coordinate system.
    pub fn convert_coordinates(
        &mut self,
        new_system: CoordinateSystem,
        in_place: bool,
    ) -> Result<Option<Vec<(f64, f64)>>, CoordinateError> {
        let Some(coordinates_json) = self.metadata.fields.get("coordinates") else {
            return Ok(None);
        };
        let Ok(CoordinatesMetadata::Present { points, system }) =
            CoordinatesMetadata::from_value(coordinates_json)
        else {
            return Ok(None);
        };
        let numeric_points: Vec<_> = points
            .iter()
            .map(|(x, y)| (x.as_f64(), y.as_f64()))
            .collect();
        let converted = system.convert_many(new_system, &numeric_points)?;
        if in_place {
            let coordinates = CoordinatesMetadata::Present {
                points: converted
                    .iter()
                    .map(|(x, y)| (Dimension::Float(*x), Dimension::Float(*y)))
                    .collect(),
                system: new_system,
            };
            self.metadata
                .fields
                .insert("coordinates".into(), coordinates.to_value());
        }
        Ok(Some(converted))
    }

    /// Serialize this element with Python-compatible top-level field names.
    pub fn to_json(&self) -> Result<String, MetadataError> {
        serde_json::to_string(&self.to_value())
            .map_err(|error| MetadataError::InvalidJson(error.to_string()))
    }

    pub(crate) fn to_staging_value(&self) -> Result<Value, MetadataError> {
        let mut element = self.to_value();
        let Some(metadata) = element.get_mut("metadata").and_then(Value::as_object_mut) else {
            return Ok(element);
        };
        if let Some(coordinates_value) = metadata.get("coordinates") {
            let coordinates = CoordinatesMetadata::from_value(coordinates_value)?;
            let CoordinatesMetadata::Present { points, system } = coordinates else {
                return Err(MetadataError::InvalidCoordinates);
            };
            let precision = if system.type_name() == "PixelSpace" {
                1
            } else {
                2
            };
            let multiplier = 10_f64.powi(precision);
            let points = points
                .into_iter()
                .map(|(x, y)| {
                    (
                        rounded_dimension(x, multiplier),
                        rounded_dimension(y, multiplier),
                    )
                })
                .collect();
            let rounded = CoordinatesMetadata::Present { points, system }.to_value();
            metadata.insert("coordinates".into(), rounded);
        }
        if let Some(probability) = metadata
            .get("detection_class_prob")
            .and_then(Value::as_f64)
            .filter(|probability| *probability != 0.0)
        {
            metadata.insert(
                "detection_class_prob".into(),
                json_number((probability * 100_000.0).round_ties_even() / 100_000.0),
            );
        }
        Ok(element)
    }

    fn to_value(&self) -> Value {
        let mut value = Map::new();
        let type_name = if self.kind == ElementType::CheckBox {
            "CheckBox"
        } else {
            self.kind.as_str()
        };
        value.insert("type".into(), Value::String(type_name.into()));
        value.insert("element_id".into(), Value::String(self.element_id.clone()));
        value.insert("text".into(), Value::String(self.text.clone()));
        value.insert("metadata".into(), self.metadata.to_value());
        if let Some(checked) = &self.checked {
            value.insert("checked".into(), checked.clone());
        }
        if let Some(embeddings) = self.embeddings.as_ref().filter(|items| !items.is_empty()) {
            value.insert(
                "embeddings".into(),
                Value::Array(embeddings.iter().map(|item| json_number(*item)).collect()),
            );
        }
        Value::Object(value)
    }
}

/// Replace element UUIDs with stable content hashes and remap linked parent IDs.
pub fn assign_and_map_hash_ids(elements: &mut [Element]) {
    let mut page_sequence: HashMap<Option<Value>, usize> = HashMap::new();
    let mut old_to_new = HashMap::with_capacity(elements.len());
    for element in elements.iter_mut() {
        let page_number = element.metadata.page_number_json().cloned();
        let sequence = page_sequence.entry(page_number).or_default();
        let old_id = element.element_id.clone();
        let new_id = element.id_to_hash(*sequence);
        *sequence += 1;
        old_to_new.insert(old_id, new_id);
    }
    for element in elements {
        if let Some(parent_id) = element.metadata.parent_id()
            && !parent_id.is_empty()
            && let Some(mapped_id) = old_to_new.get(parent_id)
        {
            element.metadata.set_parent_id(mapped_id);
        }
    }
}

/// Assign hierarchy parent IDs using the Python partition metadata rules.
///
/// Headings may parent lower category types. Within one category, an element
/// may parent a deeper element of that category, such as a nested heading.
pub fn set_element_hierarchy(elements: &mut [Element]) {
    let mut stack: Vec<usize> = Vec::new();
    for index in 0..elements.len() {
        if elements[index].metadata.parent_id().is_some() {
            continue;
        }
        let category = elements[index].category();
        let depth = elements[index]
            .metadata
            .fields
            .get("category_depth")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let mut parent = None;
        while let Some(&ancestor_index) = stack.last() {
            let ancestor = &elements[ancestor_index];
            let ancestor_category = ancestor.category();
            let ancestor_depth = ancestor
                .metadata
                .fields
                .get("category_depth")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            if (ancestor_category == category && ancestor_depth < depth)
                || (ancestor_category != category
                    && hierarchy_children(ancestor_category).contains(&category))
            {
                parent = Some(ancestor.id().to_owned());
                break;
            }
            stack.pop();
        }
        match parent {
            Some(parent_id) => elements[index].metadata.set_parent_id(&parent_id),
            None => {
                elements[index].metadata.fields.remove("parent_id");
            }
        };
        stack.push(index);
    }
}

fn hierarchy_children(category: &str) -> &'static [&'static str] {
    match category {
        "Title" => &[
            "Text",
            "UncategorizedText",
            "NarrativeText",
            "ListItem",
            "BulletedText",
            "Table",
            "FigureCaption",
            "CheckBox",
            "Image",
            "PageBreak",
            "Formula",
            "CodeSnippet",
            "Address",
            "EmailAddress",
            "PageNumber",
            "Footer",
        ],
        "Header" => &[
            "Title",
            "Text",
            "UncategorizedText",
            "NarrativeText",
            "ListItem",
            "BulletedText",
            "Table",
            "FigureCaption",
            "CheckBox",
            "Image",
            "PageBreak",
            "Formula",
            "CodeSnippet",
            "Address",
            "EmailAddress",
            "PageNumber",
            "Footer",
        ],
        _ => &[],
    }
}

impl PartialEq for Element {
    fn eq(&self, other: &Self) -> bool {
        let same_coordinates = coordinates_are_equal(&self.metadata, &other.metadata);
        match (self.kind, other.kind) {
            (ElementType::CheckBox, ElementType::CheckBox) => {
                self.checked.as_ref() == other.checked.as_ref() && same_coordinates
            }
            (ElementType::CheckBox, _) | (_, ElementType::CheckBox) => false,
            (left, right) => {
                left.as_str() == right.as_str()
                    && self.text == other.text
                    && same_coordinates
                    && self.embeddings == other.embeddings
            }
        }
    }
}

fn coordinates_are_equal(left: &ElementMetadata, right: &ElementMetadata) -> bool {
    match (left.coordinates(), right.coordinates()) {
        (Ok(None), Ok(None)) => true,
        (Ok(Some(left)), Ok(Some(right))) => left == right,
        _ => false,
    }
}

fn json_number(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

fn rounded_dimension(value: Dimension, multiplier: f64) -> Dimension {
    match value {
        Dimension::Float(value) => {
            Dimension::Float((value * multiplier).round_ties_even() / multiplier)
        }
        integer => integer,
    }
}

fn dimension_from_value(value: &Value) -> Option<Dimension> {
    value
        .as_i64()
        .map(Dimension::Signed)
        .or_else(|| value.as_u64().map(Dimension::Unsigned))
        .or_else(|| value.as_f64().map(Dimension::Float))
}
