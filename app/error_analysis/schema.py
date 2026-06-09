"""Graph schema loading and schema-based error labels."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from error_analysis.models import GraphSchema
from error_analysis.query_features import (
    directed_relationships,
    extract_query_shape,
    invalid_properties_for_labels,
    node_variable_labels,
)


def load_graph_schema(schema_dir: Path, graph: str) -> GraphSchema:
    graph_dir = schema_dir / graph
    nodes_path = graph_dir / f"{graph}_nodes_schema_llm.txt"
    relationships_path = graph_dir / f"{graph}_relationships_schema_llm.txt"
    labels: set[str] = set()
    properties_by_label: dict[str, set[str]] = defaultdict(set)
    rel_types: set[str] = set()
    valid_relationships: set[tuple[str, str, str]] = set()

    if nodes_path.exists():
        current_label: str | None = None
        for line in nodes_path.read_text(encoding="utf-8").splitlines():
            label_match = re.match(r"Node Type:\s*([A-Za-z_][A-Za-z0-9_]*)", line)
            if label_match:
                current_label = label_match.group(1)
                labels.add(current_label)
                properties_by_label.setdefault(current_label, set())
                continue
            property_match = re.match(r"\s*\.([A-Za-z_][A-Za-z0-9_]*)\s*:", line)
            if property_match and current_label:
                properties_by_label[current_label].add(property_match.group(1))

    if relationships_path.exists():
        for line in relationships_path.read_text(encoding="utf-8").splitlines():
            rel_match = re.match(r"Type:\s*([A-Za-z_][A-Za-z0-9_]*)", line)
            if rel_match:
                rel_types.add(rel_match.group(1))
            triple_match = re.search(
                r"\(:([A-Za-z_][A-Za-z0-9_]*)\)-"
                r"\[:([A-Za-z_][A-Za-z0-9_]*)\]->"
                r"\(:([A-Za-z_][A-Za-z0-9_]*)\)",
                line,
            )
            if triple_match:
                source, rel_type, target = triple_match.groups()
                valid_relationships.add((source, rel_type, target))
                rel_types.add(rel_type)

    return GraphSchema(
        labels=labels,
        rel_types=rel_types,
        properties_by_label=dict(properties_by_label),
        valid_relationships=valid_relationships,
    )


def schema_based_labels(
    predicted_code: str,
    schema: GraphSchema,
) -> tuple[set[str], list[str]]:
    labels: set[str] = set()
    notes: set[str] = set()
    shape = extract_query_shape(predicted_code)
    invalid_labels = sorted(shape.labels - schema.labels)
    invalid_relationships = sorted(shape.rel_types - schema.rel_types)
    invalid_properties = sorted(shape.properties - schema.all_properties)
    invalid_label_properties = invalid_properties_for_labels(predicted_code, schema)
    if invalid_labels or invalid_relationships or invalid_properties:
        labels.add("Schema Violation")
        notes.add(
            "Invalid schema tokens: "
            f"labels={invalid_labels}, rels={invalid_relationships}, "
            f"properties={invalid_properties}."
        )
    if invalid_label_properties:
        labels.add("Schema Violation")
        notes.add(
            "Properties used on invalid node types: "
            f"{invalid_label_properties}."
        )

    direction_labels, direction_notes = relationship_direction_labels(
        predicted_code,
        schema,
    )
    labels.update(direction_labels)
    notes.update(direction_notes)
    return labels, sorted(notes)


def relationship_direction_labels(
    predicted_code: str,
    schema: GraphSchema,
) -> tuple[set[str], list[str]]:
    labels: set[str] = set()
    notes: set[str] = set()
    variable_labels = node_variable_labels(predicted_code)

    for source_labels, rel_type, target_labels in directed_relationships(
        predicted_code,
        variable_labels,
    ):
        if rel_type not in schema.rel_types:
            continue
        if not source_labels or not target_labels:
            continue
        for source_label in source_labels:
            for target_label in target_labels:
                triple = (source_label, rel_type, target_label)
                reversed_triple = (target_label, rel_type, source_label)
                if triple in schema.valid_relationships:
                    continue
                if reversed_triple in schema.valid_relationships:
                    labels.add("Reversed Direction")
                    notes.add(
                        f"Relationship {source_label}-[:{rel_type}]->{target_label} "
                        "is reversed relative to schema."
                    )
                else:
                    labels.add("Schema Violation")
                    notes.add(
                        f"Relationship {source_label}-[:{rel_type}]->{target_label} "
                        "does not match any schema edge."
                    )
    return labels, sorted(notes)


def format_schema_for_prompt(schema: GraphSchema | None) -> str:
    if schema is None:
        return "No graph schema was available."

    lines: list[str] = ["Node types and properties:"]
    for label in sorted(schema.labels):
        properties = ", ".join(sorted(schema.properties_by_label.get(label, set())))
        lines.append(f"- {label}: {properties or '(no properties listed)'}")

    lines.append("\nRelationship types:")
    for source, rel_type, target in sorted(schema.valid_relationships):
        lines.append(f"- (:{source})-[:{rel_type}]->(:{target})")
    return "\n".join(lines)
