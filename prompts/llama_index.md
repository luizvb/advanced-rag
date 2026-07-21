# LlamaIndex operation

The native retriever has already selected the sources. Nodes with `node_level=document` contain
document metadata; nodes with `node_level=content` contain evidence passages.

Use document nodes to understand source identity and content nodes to support factual claims. Do not
request tools or describe internal retrieval. Cite only source IDs present in the supplied evidence.
