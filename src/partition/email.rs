//! Native MIME email (`.eml`) partitioning.

use crate::documents::elements::Element;
use mailparse::{DispositionType, MailHeaderMap, ParsedMail, parse_mail};
use std::path::Path;

/// Options controlling email body selection.
#[derive(Clone, Debug)]
pub struct EmailOptions {
    /// Preferred body MIME type (`text/html` or `text/plain`).
    pub content_source: String,
    /// Whether supported attachment parts should also be partitioned.
    pub process_attachments: bool,
}

impl Default for EmailOptions {
    fn default() -> Self {
        Self {
            content_source: "text/html".into(),
            process_attachments: true,
        }
    }
}

/// Errors raised while reading or parsing an email.
#[derive(Debug)]
pub enum EmailPartitionError {
    Io(std::io::Error),
    Mime(mailparse::MailParseError),
    InvalidContentSource(String),
}

impl std::fmt::Display for EmailPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read email: {error}"),
            Self::Mime(error) => write!(f, "could not parse email: {error}"),
            Self::InvalidContentSource(source) => {
                write!(f, "invalid email content source: {source}")
            }
        }
    }
}
impl std::error::Error for EmailPartitionError {}

/// Partition a local `.eml` file, extracting its preferred text or HTML body.
pub fn partition_email_file(
    path: impl AsRef<Path>,
    options: &EmailOptions,
) -> Result<Vec<Element>, EmailPartitionError> {
    validate_source(&options.content_source)?;
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(EmailPartitionError::Io)?;
    let message = parse_mail(&bytes).map_err(EmailPartitionError::Mime)?;
    let fallback = if options.content_source == "text/html" {
        "text/plain"
    } else {
        "text/html"
    };
    let body = find_exact_body(&message, &options.content_source)
        .or_else(|| find_exact_body(&message, fallback));
    let mut elements = match body {
        Some((mime, body)) if mime == "text/html" => crate::partition::html::partition_html(&body),
        Some((_, body)) => crate::partition::text::partition_text(&body),
        None => Vec::new(),
    };
    if options.process_attachments {
        for part in message.parts().skip(1) {
            let disposition = part.get_content_disposition();
            let filename = disposition
                .params
                .get("filename")
                .or_else(|| part.ctype.params.get("name"));
            if disposition.disposition != DispositionType::Attachment && filename.is_none() {
                continue;
            }
            let Some(filename) = filename else { continue };
            if let Some(mut attachment) = partition_attachment(
                part,
                filename,
                path.file_name().and_then(|name| name.to_str()),
            ) {
                elements.append(&mut attachment);
            }
        }
    }
    let headers = &message.headers;
    let from = header(headers, "From")
        .and_then(|value| parse_addresses(&value))
        .and_then(|items| items.into_iter().next());
    let to = header(headers, "To").and_then(|value| parse_addresses(&value));
    let cc = header(headers, "Cc").and_then(|value| parse_addresses(&value));
    let bcc = header(headers, "Bcc").and_then(|value| parse_addresses(&value));
    let message_id =
        header(headers, "Message-ID").map(|s| s.trim().trim_matches(['<', '>']).to_owned());
    let subject = header(headers, "Subject");
    let last_modified = header(headers, "Date")
        .and_then(|date| chrono::DateTime::parse_from_rfc2822(&date).ok())
        .map(|date| {
            date.with_timezone(&chrono::Utc)
                .to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
        })
        .or_else(|| {
            std::fs::metadata(path)
                .ok()?
                .modified()
                .ok()
                .map(|modified| {
                    chrono::DateTime::<chrono::Utc>::from(modified)
                        .to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
                })
        });
    for element in &mut elements {
        let metadata = element.metadata_mut();
        if metadata.get_json("attached_to_filename").is_none() {
            metadata.set_filename(Some(path));
            set(metadata, "filetype", "message/rfc822");
        }
        if let Some(value) = &from {
            set(
                metadata,
                "sent_from",
                &serde_json::json!([value]).to_string(),
            );
        }
        if let Some(value) = &to {
            set(metadata, "sent_to", &serde_json::json!(value).to_string());
        }
        if let Some(value) = &cc {
            set(
                metadata,
                "cc_recipient",
                &serde_json::json!(value).to_string(),
            );
        }
        if let Some(value) = &bcc {
            set(
                metadata,
                "bcc_recipient",
                &serde_json::json!(value).to_string(),
            );
        }
        if let Some(value) = &message_id {
            set(
                metadata,
                "email_message_id",
                &serde_json::json!(value).to_string(),
            );
        }
        if let Some(value) = &subject {
            set(metadata, "subject", &serde_json::json!(value).to_string());
        }
        if let Some(value) = &last_modified {
            set(
                metadata,
                "last_modified",
                &serde_json::json!(value).to_string(),
            );
        }
    }
    Ok(elements)
}

fn partition_attachment(
    part: &ParsedMail<'_>,
    filename: &str,
    parent_filename: Option<&str>,
) -> Option<Vec<Element>> {
    let extension = Path::new(filename).extension()?.to_str()?;
    let format = crate::partition::auto::Format::from_extension(extension)?;
    // Nested emails require their own attachment recursion policy. Leave them
    // to the caller's explicit email partitioning options instead of recursing
    // without a depth limit here.
    if format == crate::partition::auto::Format::Email {
        return None;
    }
    let bytes = part.get_body_raw().ok()?;
    let source_path = Path::new(filename);
    let mut elements = crate::partition::auto::partition_bytes(
        &bytes,
        format,
        Some(source_path),
        part.ctype.params.get("charset").map(String::as_str),
    )
    .ok()?;
    for element in &mut elements {
        let metadata = element.metadata_mut();
        set(
            metadata,
            "filename",
            &serde_json::json!(filename).to_string(),
        );
        if let Some(parent_filename) = parent_filename {
            set(
                metadata,
                "attached_to_filename",
                &serde_json::json!(parent_filename).to_string(),
            );
        }
    }
    Some(elements)
}

fn validate_source(source: &str) -> Result<(), EmailPartitionError> {
    if matches!(source, "text/html" | "text/plain") {
        Ok(())
    } else {
        Err(EmailPartitionError::InvalidContentSource(source.into()))
    }
}

fn find_exact_body<'a>(message: &'a ParsedMail<'a>, desired: &str) -> Option<(String, String)> {
    if message.get_content_disposition().disposition == DispositionType::Attachment {
        return None;
    }
    if message.subparts.is_empty() {
        let mime = message.ctype.mimetype.to_ascii_lowercase();
        if mime == desired {
            return message.get_body().ok().map(|body| (mime, body));
        }
        return None;
    }
    for part in &message.subparts {
        if let Some(body) = find_exact_body(part, desired) {
            return Some(body);
        }
    }
    None
}

fn header(headers: &[mailparse::MailHeader<'_>], name: &str) -> Option<String> {
    headers
        .get_first_value(name)
        .filter(|value| !value.trim().is_empty())
}

fn parse_addresses(value: &str) -> Option<Vec<String>> {
    let addresses = mailparse::addrparse(value)
        .ok()?
        .iter()
        .flat_map(|item| match item {
            mailparse::MailAddr::Single(address) => vec![format_address(
                address.display_name.as_deref(),
                &address.addr,
            )],
            mailparse::MailAddr::Group(group) => group
                .addrs
                .iter()
                .map(|address| format_address(address.display_name.as_deref(), &address.addr))
                .collect(),
        })
        .collect::<Vec<_>>();
    (!addresses.is_empty()).then_some(addresses)
}

fn format_address(name: Option<&str>, address: &str) -> String {
    match name.filter(|name| !name.is_empty()) {
        Some(name) => format!("{name} <{address}>"),
        None => address.to_owned(),
    }
}

fn set(metadata: &mut crate::documents::elements::ElementMetadata, key: &str, json: &str) {
    let _ = metadata.set_json(key, json);
}
