//! Outlook `.msg` partitioning and attachment dispatch.

use crate::documents::elements::Element;
use crate::partition::auto::Format;
use msg_parser::Outlook;
use std::path::{Path, PathBuf};

/// Options controlling Outlook message partitioning.
#[derive(Clone, Debug)]
pub struct MsgOptions {
    /// Parse supported file attachments recursively.
    pub process_attachments: bool,
    /// Maximum depth for nested `.msg` attachments.
    pub max_attachment_depth: usize,
}

impl Default for MsgOptions {
    fn default() -> Self {
        Self {
            process_attachments: true,
            max_attachment_depth: 5,
        }
    }
}

/// Errors raised while parsing an Outlook message.
#[derive(Debug)]
pub enum MsgPartitionError {
    Io(std::io::Error),
    Parse(msg_parser::Error),
}

impl std::fmt::Display for MsgPartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read Outlook message: {error}"),
            Self::Parse(error) => write!(f, "could not parse Outlook message: {error}"),
        }
    }
}

impl std::error::Error for MsgPartitionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Parse(error) => Some(error),
        }
    }
}

/// Partition an Outlook message file.
pub fn partition_msg_file(
    path: impl AsRef<Path>,
    options: &MsgOptions,
) -> Result<Vec<Element>, MsgPartitionError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(MsgPartitionError::Io)?;
    partition_msg(&bytes, Some(path), options)
}

/// Partition Outlook message bytes with an optional source filename.
pub fn partition_msg(
    bytes: &[u8],
    filename: Option<&Path>,
    options: &MsgOptions,
) -> Result<Vec<Element>, MsgPartitionError> {
    partition_msg_at_depth(bytes, filename, None, options, 0)
}

fn partition_msg_at_depth(
    bytes: &[u8],
    filename: Option<&Path>,
    parent_filename: Option<&str>,
    options: &MsgOptions,
    depth: usize,
) -> Result<Vec<Element>, MsgPartitionError> {
    let message = Outlook::from_slice(bytes).map_err(MsgPartitionError::Parse)?;
    if message
        .headers
        .content_type
        .to_ascii_lowercase()
        .contains("encrypted")
    {
        return Ok(Vec::new());
    }

    let html = if !message.html.is_empty() {
        Some(message.html.clone())
    } else {
        message.html_from_rtf()
    };
    let mut elements = match html {
        Some(html) if !html.is_empty() => crate::partition::html::partition_html(&html),
        _ if !message.body.is_empty() => crate::partition::text::partition_text(&message.body),
        _ => Vec::new(),
    };
    let sent_from = person_address(&message.sender);
    let sent_to = people_addresses(&message.to);
    let cc = people_addresses(&message.cc);
    let bcc = people_addresses(&message.bcc);
    let message_id = (!message.headers.message_id.is_empty()).then(|| {
        message
            .headers
            .message_id
            .trim()
            .trim_matches(['<', '>'])
            .to_owned()
    });
    let subject = (!message.subject.is_empty()).then_some(message.subject.as_str());
    let last_modified = if !message.client_submit_time.is_empty() {
        Some(message.client_submit_time.clone())
    } else if !message.message_delivery_time.is_empty() {
        Some(message.message_delivery_time.clone())
    } else {
        filename
            .and_then(|path| std::fs::metadata(path).ok())
            .and_then(|metadata| metadata.modified().ok())
            .map(|modified| {
                chrono::DateTime::<chrono::Utc>::from(modified)
                    .to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
            })
    };
    for element in &mut elements {
        let metadata = element.metadata_mut();
        metadata.set_filename(filename);
        set(metadata, "filetype", "application/vnd.ms-outlook");
        if let Some(parent_filename) = parent_filename {
            set(metadata, "attached_to_filename", parent_filename);
        }
        if let Some(value) = &sent_from {
            set_array(metadata, "sent_from", std::slice::from_ref(value));
        }
        if !sent_to.is_empty() {
            set_array(metadata, "sent_to", &sent_to);
        }
        if !cc.is_empty() {
            set_array(metadata, "cc_recipient", &cc);
        }
        if !bcc.is_empty() {
            set_array(metadata, "bcc_recipient", &bcc);
        }
        if let Some(value) = &message_id {
            set(metadata, "email_message_id", value);
        }
        if let Some(value) = subject {
            set(metadata, "subject", value);
        }
        if let Some(value) = &last_modified {
            set(metadata, "last_modified", value);
        }
    }

    if !options.process_attachments || depth >= options.max_attachment_depth {
        return Ok(elements);
    }
    let parent_name = filename
        .and_then(Path::file_name)
        .and_then(|name| name.to_str());
    for attachment in &message.attachments {
        if attachment.payload_bytes.is_empty() {
            continue;
        }
        let raw_name = if attachment.long_file_name.is_empty() {
            &attachment.file_name
        } else {
            &attachment.long_file_name
        };
        let safe_name = sanitize_filename(raw_name);
        if safe_name == "unknown" && attachment.attach_method != 5 {
            continue;
        }
        let path = PathBuf::from(&safe_name);
        let format = if attachment.attach_method == 5 {
            Some(Format::Msg)
        } else {
            path.extension()
                .and_then(|extension| extension.to_str())
                .and_then(Format::from_extension)
        };
        let Some(format) = format else { continue };
        if format == Format::Msg {
            let mut children = partition_msg_at_depth(
                &attachment.payload_bytes,
                Some(&path),
                parent_name,
                options,
                depth + 1,
            )
            .unwrap_or_default();
            for child in &mut children {
                if child.metadata().get_json("last_modified").is_none()
                    && let Some(last_modified) = &last_modified
                {
                    set(child.metadata_mut(), "last_modified", last_modified);
                }
            }
            elements.append(&mut children);
        } else {
            let mut children = crate::partition::auto::partition_bytes(
                &attachment.payload_bytes,
                format,
                Some(&path),
                None,
            )
            .unwrap_or_default();
            for child in &mut children {
                let metadata = child.metadata_mut();
                metadata.set_filename(Some(&path));
                if let Some(parent_name) = parent_name {
                    set(metadata, "attached_to_filename", parent_name);
                }
                if let Some(last_modified) = &last_modified {
                    set(metadata, "last_modified", last_modified);
                }
            }
            elements.append(&mut children);
        }
    }
    Ok(elements)
}

fn person_address(person: &msg_parser::Person) -> Option<String> {
    if person.email.is_empty() {
        return None;
    }
    Some(if person.name.is_empty() {
        person.email.clone()
    } else {
        format!("{} <{}>", person.name, person.email)
    })
}

fn people_addresses(people: &[msg_parser::Person]) -> Vec<String> {
    people
        .iter()
        .filter(|person| !person.email.is_empty())
        .map(|person| person.email.clone())
        .collect()
}

fn sanitize_filename(filename: &str) -> String {
    let name = filename.replace('\\', "/");
    let basename = name.rsplit('/').next().unwrap_or_default();
    let safe = basename
        .chars()
        .filter(|character| !character.is_control() && *character != '\0')
        .collect::<String>();
    if safe.is_empty() || matches!(safe.as_str(), "." | "..") {
        "unknown".to_owned()
    } else {
        safe
    }
}

fn set(metadata: &mut crate::documents::elements::ElementMetadata, key: &str, value: &str) {
    let Ok(json) = serde_json::to_string(value) else {
        return;
    };
    let _ = metadata.set_json(key, &json);
}

fn set_array(
    metadata: &mut crate::documents::elements::ElementMetadata,
    key: &str,
    values: &[String],
) {
    if let Ok(json) = serde_json::to_string(values) {
        let _ = metadata.set_json(key, &json);
    }
}
