"""Validated filters and backend compilers."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class FilterOperator(StrEnum):
    EQ = "eq"
    IN = "in"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"


class FilterClause(BaseModel):
    field: str
    op: FilterOperator = FilterOperator.EQ
    value: Any


class FilterGroup(BaseModel):
    logic: Literal["and", "or"] = "and"
    clauses: list[FilterClause | FilterGroup] = Field(default_factory=list)


DEFAULT_ALLOWED_FIELDS = frozenset(
    {
        "chunk_id",
        "document_id",
        "tenant_id",
        "source_name",
        "parser",
        "section",
        "page_start",
        "page_end",
        "source_id",
        "language_code",
        "file_size",
        "title",
        "document_type",
        "published_date",
        "official_url",
        "content_type",
    }
)


def parse_filters(
    payload: dict[str, Any] | None,
    *,
    allowed_fields: frozenset[str] = DEFAULT_ALLOWED_FIELDS,
) -> FilterGroup | None:
    if not payload:
        return None
    group = _parse_node(payload)
    unknown = {clause.field for clause in _walk(group) if clause.field not in allowed_fields}
    if unknown:
        raise ValueError(f"filter fields are not allowed: {', '.join(sorted(unknown))}")
    return group


def _parse_node(payload: dict[str, Any]) -> FilterGroup:
    if "and" in payload or "or" in payload:
        logic = "and" if "and" in payload else "or"
        raw_children = payload[logic]
        if not isinstance(raw_children, list):
            raise ValueError(f"'{logic}' must contain a list")
        children: list[FilterClause | FilterGroup] = []
        for child in raw_children:
            if not isinstance(child, dict):
                raise ValueError("each filter must be an object")
            children.append(
                _parse_node(child)
                if ("and" in child or "or" in child)
                else FilterClause.model_validate(child)
            )
        return FilterGroup(logic=logic, clauses=children)
    return FilterGroup(clauses=[FilterClause.model_validate(payload)])


def _walk(group: FilterGroup) -> list[FilterClause]:
    output: list[FilterClause] = []
    for clause in group.clauses:
        output.extend(_walk(clause) if isinstance(clause, FilterGroup) else [clause])
    return output


def compile_pinecone(group: FilterGroup | None) -> dict[str, Any] | None:
    if group is None:
        return None
    operator = "$and" if group.logic == "and" else "$or"
    expressions: list[dict[str, Any]] = []
    mapping = {
        FilterOperator.EQ: "$eq",
        FilterOperator.IN: "$in",
        FilterOperator.GT: "$gt",
        FilterOperator.GTE: "$gte",
        FilterOperator.LT: "$lt",
        FilterOperator.LTE: "$lte",
    }
    for clause in group.clauses:
        if isinstance(clause, FilterGroup):
            compiled = compile_pinecone(clause)
            if compiled:
                expressions.append(compiled)
        else:
            expressions.append({clause.field: {mapping[clause.op]: clause.value}})
    if not expressions:
        return None
    return expressions[0] if len(expressions) == 1 else {operator: expressions}


def compile_qdrant(group: FilterGroup | None) -> dict[str, Any] | None:
    """Compile the canonical filter tree to Qdrant's REST/model shape."""
    if group is None or not group.clauses:
        return None
    conditions: list[dict[str, Any]] = []
    for clause in group.clauses:
        if isinstance(clause, FilterGroup):
            compiled = compile_qdrant(clause)
            if compiled:
                conditions.append(compiled)
            continue
        if clause.op is FilterOperator.IN:
            if not isinstance(clause.value, list) or not clause.value:
                raise ValueError("'in' filter requires a non-empty list")
            condition = {"key": clause.field, "match": {"any": clause.value}}
        elif clause.op is FilterOperator.EQ:
            condition = {"key": clause.field, "match": {"value": clause.value}}
        else:
            condition = {
                "key": clause.field,
                "range": {clause.op.value: clause.value},
            }
        conditions.append(condition)
    if not conditions:
        return None
    return {"must" if group.logic == "and" else "should": conditions}


def compile_postgres(group: FilterGroup | None) -> tuple[str, list[Any]]:
    if group is None or not group.clauses:
        return "TRUE", []
    sql_parts: list[str] = []
    parameters: list[Any] = []
    direct = {
        "chunk_id": "chunk_id",
        "document_id": "document_id",
        "page_start": "page_start",
        "page_end": "page_end",
    }
    typed_metadata = {
        "published_date": "(metadata ->> 'published_date')::timestamptz",
        "file_size": "(metadata ->> 'file_size')::bigint",
    }
    operators = {
        FilterOperator.EQ: "=",
        FilterOperator.GT: ">",
        FilterOperator.GTE: ">=",
        FilterOperator.LT: "<",
        FilterOperator.LTE: "<=",
    }
    for clause in group.clauses:
        if isinstance(clause, FilterGroup):
            nested_sql, nested_params = compile_postgres(clause)
            sql_parts.append(f"({nested_sql})")
            parameters.extend(nested_params)
            continue
        column = direct.get(clause.field) or typed_metadata.get(clause.field)
        if column is None:
            column = f"metadata ->> '{clause.field}'"
        if clause.op == FilterOperator.IN:
            if not isinstance(clause.value, list) or not clause.value:
                raise ValueError("'in' filter requires a non-empty list")
            sql_parts.append(f"{column} = ANY(%s)")
        else:
            sql_parts.append(f"{column} {operators[clause.op]} %s")
        parameters.append(clause.value)
    joiner = " AND " if group.logic == "and" else " OR "
    return joiner.join(sql_parts), parameters


def and_filter(left: FilterGroup | None, right: FilterGroup | None) -> FilterGroup | None:
    """Combine trusted/manual filters without changing their internal precedence."""
    if left is None:
        return right
    if right is None:
        return left
    return FilterGroup(logic="and", clauses=[left, right])


def filter_fields(group: FilterGroup | None) -> set[str]:
    return {clause.field for clause in _walk(group)} if group else set()


def exclude_filter_fields(group: FilterGroup | None, excluded: set[str]) -> FilterGroup | None:
    if group is None:
        return None
    clauses: list[FilterClause | FilterGroup] = []
    for clause in group.clauses:
        if isinstance(clause, FilterGroup):
            nested = exclude_filter_fields(clause, excluded)
            if nested and nested.clauses:
                clauses.append(nested)
        elif clause.field not in excluded:
            clauses.append(clause)
    return FilterGroup(logic=group.logic, clauses=clauses) if clauses else None
