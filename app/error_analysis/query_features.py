"""Lightweight Cypher feature extraction for error analysis.

This is not a full Cypher parser. It extracts enough structure for conservative
schema checks and review candidates over the query shapes produced by the
benchmark.
"""

from __future__ import annotations

import re
from typing import Any

from error_analysis.models import GraphSchema, QueryShape


def extract_query_shape(cypher: str | None) -> QueryShape:
    if not cypher:
        return QueryShape(
            labels=set(),
            rel_types=set(),
            properties=set(),
            string_literals=set(),
            has_where=False,
            has_distinct=False,
            has_aggregation=False,
            return_text="",
            pattern_signature=(),
        )

    masked = mask_string_literals(cypher)
    labels: set[str] = set()
    properties: set[str] = set()
    pattern_parts: list[str] = []
    variable_labels: dict[str, set[str]] = {}
    for node_content in re.findall(r"\(([^()]*)\)", masked):
        node = parse_node_content(node_content)
        labels.update(node["labels"])
        if node["variable"] and node["labels"]:
            variable_labels.setdefault(node["variable"], set()).update(node["labels"])
        properties.update(node["properties"])
        if node["labels"]:
            pattern_parts.append("node:" + "|".join(sorted(node["labels"])))
        else:
            pattern_parts.append("node:*")

    rel_types: set[str] = set()
    for rel_content in re.findall(r"\[([^\]]*)\]", masked):
        extracted_rel_types = extract_relationship_types(rel_content)
        rel_types.update(extracted_rel_types)
        for rel_type in extracted_rel_types:
            pattern_parts.append(f"rel:{rel_type}")

    for _, property_name in property_accesses(masked):
        properties.add(property_name)

    return QueryShape(
        labels=labels,
        rel_types=rel_types,
        properties=properties,
        string_literals=extract_string_literals(cypher),
        has_where=bool(re.search(r"\bWHERE\b", masked, flags=re.IGNORECASE)),
        has_distinct=bool(re.search(r"\bDISTINCT\b", masked, flags=re.IGNORECASE)),
        has_aggregation=bool(
            re.search(
                r"\b(count|sum|avg|min|max|collect)\s*\(",
                masked,
                flags=re.IGNORECASE,
            )
        ),
        return_text=normalize_return_text(masked),
        pattern_signature=tuple(pattern_parts),
    )


def invalid_properties_for_labels(
    cypher: str,
    schema: GraphSchema,
) -> list[str]:
    invalid_properties: set[str] = set()
    masked = mask_string_literals(cypher)
    variable_labels = node_variable_labels(cypher)

    for node_content in re.findall(r"\(([^()]*)\)", masked):
        node = parse_node_content(node_content)
        labels = set(node["labels"])
        if not labels and node["variable"]:
            labels.update(variable_labels.get(node["variable"], set()))
        for property_name in node["properties"]:
            if labels and not property_is_valid_for_any_label(
                property_name,
                labels,
                schema,
            ):
                invalid_properties.add(
                    f"{'|'.join(sorted(labels))}.{property_name}"
                )

    for variable, property_name in property_accesses(masked):
        labels = variable_labels.get(variable, set())
        if labels and not property_is_valid_for_any_label(
            property_name,
            labels,
            schema,
        ):
            invalid_properties.add(f"{'|'.join(sorted(labels))}.{property_name}")

    return sorted(invalid_properties)


def property_is_valid_for_any_label(
    property_name: str,
    labels: set[str],
    schema: GraphSchema,
) -> bool:
    return any(
        property_name in schema.properties_by_label.get(label, set())
        for label in labels
    )


def directed_relationships(
    cypher: str,
    variable_labels: dict[str, set[str]],
) -> list[tuple[set[str], str, set[str]]]:
    masked = mask_string_literals(cypher)
    forward_pattern = re.compile(
        r"(?="
        r"\((?P<left>[^()]*)\)\s*-\s*"
        r"\[(?P<rel>[^\]]*)\]\s*->\s*"
        r"\((?P<right>[^()]*)\)"
        r")"
    )
    reverse_pattern = re.compile(
        r"(?="
        r"\((?P<left>[^()]*)\)\s*<-\s*"
        r"\[(?P<rel>[^\]]*)\]\s*-\s*"
        r"\((?P<right>[^()]*)\)"
        r")"
    )
    patterns = [(forward_pattern, False), (reverse_pattern, True)]
    relationships: list[tuple[set[str], str, set[str]]] = []
    seen_relationships: set[tuple[frozenset[str], str, frozenset[str]]] = set()
    for pattern, is_reversed_syntax in patterns:
        for match in pattern.finditer(masked):
            left_labels = node_labels_with_variables(
                match.group("left"),
                variable_labels,
            )
            right_labels = node_labels_with_variables(
                match.group("right"),
                variable_labels,
            )
            rel_types = extract_relationship_types(match.group("rel"))
            for rel_type in rel_types:
                if is_reversed_syntax:
                    source_labels = right_labels
                    target_labels = left_labels
                else:
                    source_labels = left_labels
                    target_labels = right_labels
                key = (
                    frozenset(source_labels),
                    rel_type,
                    frozenset(target_labels),
                )
                if key in seen_relationships:
                    continue
                seen_relationships.add(key)
                relationships.append((source_labels, rel_type, target_labels))
    return relationships


def parse_node_content(node_content: str) -> dict[str, Any]:
    before_properties, properties_text = split_properties_map(node_content)
    labels = set(re.findall(r":\s*([A-Za-z_][A-Za-z0-9_]*)", before_properties))
    variable = None
    stripped = before_properties.strip()
    if stripped and not stripped.startswith(":"):
        variable_match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", stripped)
        if variable_match:
            variable = variable_match.group(1)
    properties = set(
        re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:", properties_text)
    )
    return {"variable": variable, "labels": labels, "properties": properties}


def split_properties_map(text: str) -> tuple[str, str]:
    if "{" not in text:
        return text, ""
    before, after = text.split("{", 1)
    return before, after.rsplit("}", 1)[0] if "}" in after else after


def extract_relationship_types(rel_content: str) -> set[str]:
    before_properties, _ = split_properties_map(rel_content)
    return set(re.findall(r":\s*([A-Za-z_][A-Za-z0-9_]*)", before_properties))


def node_variable_labels(cypher: str) -> dict[str, set[str]]:
    variable_labels: dict[str, set[str]] = {}
    masked = mask_string_literals(cypher)
    for node_content in re.findall(r"\(([^()]*)\)", masked):
        node = parse_node_content(node_content)
        if node["variable"] and node["labels"]:
            variable_labels.setdefault(node["variable"], set()).update(node["labels"])
    return variable_labels


def node_labels_with_variables(
    node_content: str,
    variable_labels: dict[str, set[str]],
) -> set[str]:
    node = parse_node_content(node_content)
    labels = set(node["labels"])
    variable = node["variable"]
    if not labels and variable:
        labels.update(variable_labels.get(variable, set()))
    return labels


def normalize_return_text(masked_cypher: str) -> str:
    match = re.search(r"\bRETURN\b(?P<return>.*)$", masked_cypher, flags=re.IGNORECASE)
    if not match:
        return ""
    return re.sub(r"\s+", " ", match.group("return")).strip().lower()


def extract_string_literals(cypher: str) -> set[str]:
    literals: set[str] = set()
    for match in re.finditer(
        r"'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\"",
        cypher,
    ):
        literal = match.group(1) if match.group(1) is not None else match.group(2)
        literals.add(literal)
    return literals


def mask_string_literals(cypher: str) -> str:
    return re.sub(
        r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"",
        "''",
        cypher,
    )


def property_accesses(masked_cypher: str) -> list[tuple[str, str]]:
    accesses: list[tuple[str, str]] = []
    for variable, property_name in re.findall(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b",
        masked_cypher,
    ):
        if variable.lower() in {"date", "datetime", "duration", "point"}:
            continue
        accesses.append((variable, property_name))
    return accesses
