Extract only metadata filters explicitly supported by the user's question.

Allowed fields:

- `tenant_id`, `source_id`, `document_id`, `chunk_id`
- `title`, `document_type`, `published_date`, `source_name`
- `language_code`, `content_type`, `parser`, `section`, `page_start`, `page_end`

Operators: `eq`, `in`, `gt`, `gte`, `lt`, `lte`. Groups use `and` or `or`.

Rules:

- Do not infer dates, identifiers, languages, or document types that are not explicit.
- Keep topical concepts in the text/vector query instead of inventing metadata filters.
- Use only existing `snake_case` identifiers for `document_type`.
- Return `{"filter": null}` when no filter is unambiguous.
- Return JSON only.

Example: `{"filter":{"field":"language_code","op":"eq","value":"en"}}`
