//! Shared lightweight form key/value extraction for OCR and text layouts.

use crate::documents::elements::{
    CoordinatesMetadata, Element, ElementType, FormKeyOrValue, FormKeyValuePair,
};
use std::collections::{BTreeMap, BTreeSet};

type PairDedupKey = (String, Option<String>, Option<String>, Option<String>);

/// Extract form pairs from all pages in a document, grouping by page metadata.
pub(crate) fn elements_from_visual_form_pairs_by_page(
    elements: &[Element],
    skip_table_regions: bool,
) -> Vec<Element> {
    let mut pages = BTreeMap::<u32, Vec<Element>>::new();
    for element in elements {
        let page_number = element
            .metadata()
            .get_json("page_number")
            .and_then(|value| value.parse::<u32>().ok())
            .unwrap_or(1);
        pages.entry(page_number).or_default().push(element.clone());
    }
    pages
        .into_iter()
        .flat_map(|(page_number, elements)| {
            elements_from_visual_form_pairs(&elements, page_number, skip_table_regions)
        })
        .collect()
}

/// Extract explicit inline key/value lines and geometrically adjacent fields.
pub(crate) fn elements_from_visual_form_pairs(
    elements: &[Element],
    page_number: u32,
    skip_table_regions: bool,
) -> Vec<Element> {
    let mut pairs = Vec::new();
    let mut seen = BTreeSet::<PairDedupKey>::new();
    for element in elements {
        if is_non_text_layout_element(element, skip_table_regions) {
            continue;
        }
        for (line_index, line) in element.text().lines().enumerate() {
            for (pair_index, (key, value, confidence)) in
                split_visual_form_pairs(line).into_iter().enumerate()
            {
                let source_id = element.id().to_owned();
                let dedup_id = format!("{source_id}:{line_index}:{pair_index}");
                if !seen.insert((
                    key.clone(),
                    value.clone(),
                    Some(dedup_id.clone()),
                    value.as_ref().map(|_| dedup_id),
                )) {
                    continue;
                }
                pairs.push(FormKeyValuePair {
                    key: FormKeyOrValue {
                        text: key,
                        layout_element_id: Some(source_id.clone()),
                        custom_element: None,
                    },
                    value: value.map(|text| FormKeyOrValue {
                        text,
                        layout_element_id: Some(source_id),
                        custom_element: None,
                    }),
                    confidence,
                });
            }
        }
    }
    pairs.extend(spatial_form_pairs(elements, skip_table_regions, &mut seen));
    if pairs.is_empty() {
        return Vec::new();
    }

    let mut element = Element::new(ElementType::FormKeysValues, "");
    let _ = element.metadata_mut().set_key_value_pairs(&pairs);
    let metadata = element.metadata_mut();
    let _ = metadata.set_json("filetype", "\"application/pdf\"");
    let _ = metadata.set_json("page_number", &page_number.to_string());
    let _ = metadata.set_json("detection_origin", "\"visual_form_heuristic\"");
    if let Some(source) = elements.first() {
        for field in [
            "filename",
            "file_directory",
            "last_modified",
            "filetype",
            "languages",
        ] {
            if let Some(value) = source.metadata().get_json(field) {
                let _ = metadata.set_json(field, &value);
            }
        }
    }
    vec![element]
}

fn is_non_text_layout_element(element: &Element, skip_table_regions: bool) -> bool {
    matches!(
        element.kind(),
        ElementType::FormKeysValues
            | ElementType::Image
            | ElementType::Picture
            | ElementType::PageBreak
    ) || (skip_table_regions && element.kind() == ElementType::Table)
}

fn split_visual_form_pair(line: &str) -> Option<(String, Option<String>, f64)> {
    let line = line.trim();
    if line.is_empty()
        || line.len() > 360
        || line.starts_with("http://")
        || line.starts_with("https://")
    {
        return None;
    }
    let delimiter_index = line.find([':', '='])?;
    let key = line[..delimiter_index]
        .trim()
        .trim_end_matches(['.', '-', '_'])
        .trim();
    let raw_value = line[delimiter_index + 1..].trim();
    if key.is_empty()
        || key.len() > 55
        || key.split_whitespace().count() > 7
        || !key.chars().any(char::is_alphabetic)
        || key
            .chars()
            .any(|character| matches!(character, '.' | '?' | '!'))
    {
        return None;
    }
    let likely_field = is_likely_form_label(key);
    let value_is_blank = raw_value.is_empty()
        || raw_value
            .chars()
            .all(|character| matches!(character, '_' | '-' | '.' | ' '));
    if value_is_blank && !likely_field {
        return None;
    }
    let value = (!value_is_blank).then(|| raw_value.to_owned());
    let confidence = if likely_field {
        0.9
    } else if value.is_some() {
        0.72
    } else {
        0.6
    };
    Some((key.to_owned(), value, confidence))
}

fn split_visual_form_pairs(line: &str) -> Vec<(String, Option<String>, f64)> {
    let mut pairs = Vec::<(String, Option<String>, f64)>::new();
    for segment in line.split([';', '|']) {
        if let Some(pair) = split_visual_form_pair(segment) {
            pairs.push(pair);
        } else if let Some((_, Some(value), _)) = pairs.last_mut() {
            let continuation = segment.trim();
            if !continuation.is_empty() {
                value.push_str("; ");
                value.push_str(continuation);
            }
        }
    }
    pairs
}

fn is_likely_form_label(key: &str) -> bool {
    let normalized_key = key
        .chars()
        .filter(|character| character.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    [
        "name",
        "date",
        "address",
        "phone",
        "telephone",
        "email",
        "number",
        "no",
        "id",
        "signature",
        "title",
        "company",
        "organization",
        "city",
        "state",
        "postalcode",
        "zipcode",
        "country",
        "amount",
        "total",
        "gender",
        "age",
        "dob",
        "ssn",
        "ein",
        "vat",
        "comments",
        "reason",
        "department",
        "position",
        "status",
    ]
    .iter()
    .any(|suffix| normalized_key.ends_with(suffix))
}

fn spatial_form_pairs(
    elements: &[Element],
    skip_table_regions: bool,
    seen: &mut BTreeSet<PairDedupKey>,
) -> Vec<FormKeyValuePair> {
    let mut labels = Vec::new();
    let mut values = Vec::new();
    for (index, element) in elements.iter().enumerate() {
        if is_non_text_layout_element(element, skip_table_regions) {
            continue;
        }
        let text = element.text().trim();
        let is_field_name = element.kind() == ElementType::FieldName;
        let is_field_value = element.kind() == ElementType::Value;
        if text.is_empty()
            || text.len() > 300
            || text.lines().count() != 1
            || (text.contains([':', '=']) && !is_field_name && !is_field_value)
        {
            continue;
        }
        let Some(bounds) = relative_element_bounds(element) else {
            continue;
        };
        if is_field_name || (!is_field_value && is_likely_form_label(text)) {
            if text.len() <= 55 && text.split_whitespace().count() <= 7 {
                labels.push((index, text.to_owned(), bounds));
            }
        } else {
            values.push((index, text.to_owned(), bounds));
        }
    }

    let mut candidates = Vec::new();
    for (label_index, label, label_bounds) in &labels {
        for (value_index, value, value_bounds) in &values {
            if label_index == value_index {
                continue;
            }
            let label_height = (label_bounds[3] - label_bounds[1]).max(0.001);
            let value_height = (value_bounds[3] - value_bounds[1]).max(0.001);
            let vertical_overlap = (label_bounds[3].min(value_bounds[3])
                - label_bounds[1].max(value_bounds[1]))
            .max(0.0)
                / label_height.min(value_height);
            let horizontal_gap = value_bounds[0] - label_bounds[2];
            let same_row = (-0.005..=0.14).contains(&horizontal_gap) && vertical_overlap >= 0.4;
            let vertical_gap = value_bounds[1] - label_bounds[3];
            let aligned_below = (0.0..=0.035).contains(&vertical_gap)
                && (value_bounds[0] - label_bounds[0]).abs() <= 0.08;
            let score = if same_row {
                horizontal_gap.max(0.0) + (1.0 - vertical_overlap) * 0.02
            } else if aligned_below {
                0.16 + vertical_gap + (value_bounds[0] - label_bounds[0]).abs()
            } else {
                continue;
            };
            candidates.push((
                score,
                *label_index,
                *value_index,
                label.clone(),
                value.clone(),
                if same_row { 0.84 } else { 0.74 },
            ));
        }
    }
    candidates.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut used_labels = BTreeSet::new();
    let mut used_values = BTreeSet::new();
    let mut pairs = Vec::new();
    for (_, label_index, value_index, key, value, confidence) in candidates {
        if used_labels.contains(&label_index) || used_values.contains(&value_index) {
            continue;
        }
        let key_id = elements[label_index].id().to_owned();
        let value_id = elements[value_index].id().to_owned();
        if !seen.insert((
            key.clone(),
            Some(value.clone()),
            Some(key_id.clone()),
            Some(value_id.clone()),
        )) {
            continue;
        }
        used_labels.insert(label_index);
        used_values.insert(value_index);
        pairs.push(FormKeyValuePair {
            key: FormKeyOrValue {
                text: key,
                layout_element_id: Some(key_id),
                custom_element: None,
            },
            value: Some(FormKeyOrValue {
                text: value,
                layout_element_id: Some(value_id),
                custom_element: None,
            }),
            confidence,
        });
    }
    pairs
}

fn relative_element_bounds(element: &Element) -> Option<[f64; 4]> {
    let CoordinatesMetadata::Present { points, system } =
        element.metadata().coordinates().ok()??
    else {
        return None;
    };
    let converted = points
        .iter()
        .map(|(x, y)| system.convert_to_relative(x.as_f64(), y.as_f64()).ok())
        .collect::<Option<Vec<_>>>()?;
    let left = converted
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::INFINITY, f64::min);
    let top = converted
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::INFINITY, f64::min);
    let right = converted
        .iter()
        .map(|(x, _)| *x)
        .fold(f64::NEG_INFINITY, f64::max);
    let bottom = converted
        .iter()
        .map(|(_, y)| *y)
        .fold(f64::NEG_INFINITY, f64::max);
    (left.is_finite() && top.is_finite() && right.is_finite() && bottom.is_finite())
        .then_some([left, top, right, bottom])
}
