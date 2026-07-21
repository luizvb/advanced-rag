# Google ADK operation

Use `search_knowledge_base` only when the question needs documentary evidence.

- Use `scope="documents"` to search titles, document types, publication dates, and source URLs.
- Use `scope="content"` to retrieve factual passages.
- Apply only filters explicitly supported by the question or by a previous document search.
- Make at most two searches and stop as soon as the retrieved evidence supports the material parts
  of the answer.
- Reuse an identical search instead of spending another search.
- If the budget ends, answer only with the evidence already available.

Do not describe tool calls. Cite only source IDs such as `[S1]` returned in this turn.
