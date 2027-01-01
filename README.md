# mcp-docs

Search and manage documents from the `docs` CLI or an MCP client. Both interfaces use the same document registry, extraction pipeline, and vector index.

Supports stateless MCP `2026-07-28` requests and legacy MCP clients from the same stdio server through the official Python SDK v2.

## Prerequisites

- **Python 3.12+**
- **Linux or macOS** (uses POSIX file locking via vector-core; not compatible with Windows)
- [Qdrant](https://qdrant.tech/) 1.16+ vector database (default: `localhost:6333`)
- An OpenAI-compatible embedding API (e.g., llama.cpp, Ollama, or any `/v1/embeddings` endpoint; default: `localhost:8080`)
- **Vision endpoint** *(optional)* — OpenAI-compatible vision model for automatic OCR fallback on scanned PDFs
- **poppler** *(optional, for OCR)* — `apt install poppler-utils` (Linux) or `brew install poppler` (macOS)

## Installation

Requires [vector-core](https://github.com/michaelkrauty/vector-core).

```bash
pip install git+https://github.com/michaelkrauty/vector-core.git@v3.0.2
pip install git+https://github.com/michaelkrauty/mcp-docs.git
```

Or clone both repos and install locally:

```bash
git clone https://github.com/michaelkrauty/vector-core.git
git clone https://github.com/michaelkrauty/mcp-docs.git
pip install -e vector-core/
pip install -e mcp-docs/
```

## Quick Start

With Qdrant and your embedding endpoint configured, register a file or directory and search it:

```bash
export VECTOR_COLLECTION_NAME=my-documents
docs add report.pdf --tag finance
docs root add ./reports --name reports
docs "tax return" -T pdf -t finance -n 5
docs grep annual report --name-only --files
docs show report.pdf --chunks
docs root scan --all
docs status --json
```

`docs QUERY` is shorthand for `docs search QUERY`. Use `docs -- status` to search for a command name. Search results include passages by default; add `--no-chunks` for one hit per document. `-t` filters by tag, `-T` by document type, and `--files` prints just the paths. Use `--similar TARGET` instead of a query to find related documents. Run `docs skill` to print the short [bundled guide](skills/docs/SKILL.md) for agents.

| Command | Purpose |
|---------|---------|
| `docs [search] QUERY` | Search by meaning, by image (`--image`) or by similarity (`--similar`) |
| `docs grep QUERY` | Match a whole word or phrase in names and content |
| `docs ls` | List registered documents, with filters |
| `docs show TARGET...` | Show metadata, text (`--from CHAR`), passages (`--chunks`) or a page image (`--page N`); `--hash SHA256` finds a document by content |
| `docs add FILE...` | Register, extract and index files, or retry failed ones. `-t` also adds tags to registered files. |
| `docs tag TARGET TAG...` | Replace a document's tags, or remove them all with `--clear` |
| `docs rm TARGET...` | Unregister documents, keeping their files. The next scan of a root adds its files again, unless `DOCS_SCAN_EXCLUDE` leaves them out. |
| `docs root [ls\|add\|rm\|scan]` | Manage scanned directories |
| `docs index TARGET...` or `--all` | Reindex documents, or only their images with `--visuals` |
| `docs repair-vocabulary` | Count indexed documents and text points. Add `--apply` to rebuild their keyword statistics. |
| `docs status` | Show embedding, queue and visual status, and documents missing from the index |
| `docs mcp`, `docs skill` | Start the MCP server, print the bundled guide |

PDFs that were indexed by a version before 3.6.0 get their page numbers from `docs index --all`. It reads these files once more, and embeds the text of those of which that version missed something, such as the values of form fields. Files that a version before 1.5.0 indexed are extracted and embedded again, for which scans need OCR.

A `TARGET` is a document ID or the path of a registered file. `ls` also answers to `list`. Run `docs COMMAND --help` for options. Move, rename or delete files with ordinary shell tools, then run `docs root scan`: moved and renamed files are matched by content hash and keep their document ID and tags. New and changed files are found by scans only, so let cron or a systemd timer run `docs root scan --all` to keep the index up to date.

Search and `grep` results show an excerpt of up to 800 characters around the match, with the length of the whole passage in `content_chars`. In a passage from a PDF whose pages can be told apart, `page_number` is the page of the match, or of the first word if only the meaning matches. `docs show ID --page N` saves an image of it. `--full` prints whole passages, which can hold 80,000 characters each. To read the text around a result, run `docs show ID --from CHAR` with a number somewhat below its `char_start`. It prints up to 8,000 characters. While `truncated` is true, continue at `char_end`. `docs show TARGET --chunks` prints the beginnings of the first 10 chunks; page through the rest with `--chunk-offset` and `--chunk-limit`, and add `--full` for their complete text.

If the embedding service is unavailable or refuses a query, text queries can still rank passages by their indexed keywords. The CLI reports the fallback on stderr. JSON and MCP results describe it in `notes`. This requires a published index and a nonzero sparse weight. Image queries and `--modality visual` still require the embedding service. `grep`, `show`, `--similar` and `rm` never do once there is an index.

If keyword statistics have drifted after an interrupted update, preview `docs repair-vocabulary` on the collection used for indexing. `docs repair-vocabulary --apply` replaces the documents' contribution to the shared vocabulary from stored text points, including documents still searchable while queued for a refresh. Neither command opens the source files, runs OCR, embeds text or changes the vector index. They hold the collection's writer lock while scanning it. Use this to repair counts, not to recreate missing vectors or a lost token mapping.

`add`, `root add` and `root scan` wait for the documents they submit, with progress on stderr. Running `docs add` again retries a file whose extraction or indexing failed, and updates the document of a file that has changed. If a command is interrupted, scanning the root again continues where it stopped. `--no-wait` leaves the documents queued in SQLite, and an MCP server processes them in the background when it next starts. `docs status` counts documents in each processing state and `docs ls --extraction-status queued` lists the waiting ones. CLI commands never recover unrelated work from earlier runs.

Documents of deleted files are left out of `docs ls`, unless `--status deleted` is given, and counted as `deleted_documents` in `docs status`. Its `unindexed` lists documents that count as indexed, but are missing from the index or only partly in it, for example after the vector database was restored from a backup. `docs index ID...` repairs them.

An incomplete scan still processes readable files. It leaves unseen documents registered and preserves the last complete scan time. Correct the reported errors and scan again before treating a missing file as deleted. If the initial scan failed, repeating `docs root add DIR` retries it with the saved options.

A file within several roots belongs to the innermost of them. `docs root rm DIR` keeps the directory's documents. With `--delete-documents` it lists the documents that would be unregistered, and does so only with `--apply`. This and `docs rm` fail for a document that cannot be removed from the index. It then stays registered, so that you can try again.

Use `--json` before or after a command for one JSON value on stdout. Lists, and commands given several targets, return `{"results": [...], "truncated": false, "notes": []}`, where `truncated` tells that there are more results than were asked for. An error is `{"error": {"code": "...", "message": "..."}}` on stdout; without `--json` it goes to stderr. A command with several targets goes on after a failure and reports it in place of that target's result. Scans and index runs go on as well, and then fail with the code `incomplete`: the message names what failed, and the `details` of the error hold the result. `-q` hides progress and notes, `-v` enables logging, and `-vv` enables debug logs. Exit codes are `0` for success, `1` for runtime failure, `2` for invalid arguments or configuration and `130` for interruption.

### Visual search

Standalone PNG, JPEG and WebP files can be registered and searched alongside selectively indexed PDF pages. Install the `media` extra for image normalization; PDF rendering also needs the `ocr` extra and Poppler. Configure an image-capable vector-core embedding profile and a compatible endpoint. A text-only profile cannot index standalone images or perform visual searches. OCR is separate. Reading new pages requires a vision endpoint, but a finished OCR result in the cache does not.

```bash
docs add photo.png
docs index --all --visuals
docs index DOC_ID --visuals --force
docs search "a mountain" --modality visual
docs search "sunset" --image photo.png --modality all
docs --image photo.png
docs show DOC_ID --page 1 --out page.jpg
docs status --json
```

`--modality` selects `text` (default), `visual`, or `all` (fused rankings). An image query searches visuals by default; an optional query supplies its caption. `--modality all` also searches text. `docs show DOC_ID --page N` saves the page image to `--out`, or to a file in the vector-core cache directory, and prints its path. Pages are numbered from 1; standalone images have one page. The MCP equivalents are `search_documents`, `index_documents(visuals=True)` and `get_document_page_image`, which returns image content. The indexed image is used when available; otherwise the source is rendered. `docs status` reports visual counts in addition to document and queue counts.

PDF visual selection and scanned PDF processing are configurable below. `auto` selects leading pages of scanned, text-thin or image-bearing PDFs, not individual illustrated pages. Standalone images are not affected by the PDF page policy.

### MCP server

`docs mcp`, `mcp-docs` and `python -m mcp_docs` start the same stdio server. When it starts, it processes in the background what was left queued, interrupted or unindexed, except for documents that another running process has taken. It retries failed extractions once a day.

```bash
# Register with Claude Code (set env vars to match your setup):
claude mcp add docs \
  -e VECTOR_QDRANT_URL=http://localhost:6333 \
  -e VECTOR_EMBEDDING_URL=http://localhost:8080 \
  -e VECTOR_EMBEDDING_MODEL=your-model-name \
  -e VECTOR_COLLECTION_NAME=my-documents \
  -- mcp-docs

# Or add to your MCP client config (e.g., claude_desktop_config.json):
# {
#   "mcpServers": {
#     "docs": {
#       "command": "mcp-docs",
#       "env": {
#         "VECTOR_QDRANT_URL": "http://localhost:6333",
#         "VECTOR_EMBEDDING_URL": "http://localhost:8080",
#         "VECTOR_EMBEDDING_MODEL": "your-model-name",
#         "VECTOR_COLLECTION_NAME": "my-documents"
#       }
#     }
#   }
# }
```

## Features

- **Multi-Format Extraction**: PDF, DOCX, PPTX, XLSX, CSV, EPUB, XML, TXT, Markdown, Jupyter (`.ipynb`), HTML, RTF
- **Directory Scanning**: Register root directories for automatic discovery
- **Semantic Search**: Hybrid dense + sparse vector search via Qdrant
- **Keyword Search**: Case-insensitive whole-word and phrase matching in filenames and content
- **Hash Deduplication**: SHA-256 content hashes prevent duplicate ingestion
- **Source Tracking**: Unregistering a document marks the facts that cite it as having a deleted source
- **Relocation**: Scans follow moved and renamed files by content hash
- **Background Processing**: Async extraction/indexing with worker queue

## MCP tools (11)

| Tool | Description |
|------|-------------|
| `search_documents` | Hybrid search by text or image, or by similarity to a document (`similar_to`) |
| `keyword_search` | Case-insensitive whole-word and phrase matching in filenames and content |
| `list_documents` | List documents with tag, status, type and root filters |
| `get_document` | Get a document by `document_id` or `content_hash`, and read its text from `start_char` on, or its indexed chunks |
| `get_document_page_image` | View a PDF page or standalone image |
| `register_document` | Register a file for indexing, with deduplication, or retry a failed one |
| `update_document_tags` | Replace a document's tags |
| `delete_document` | Remove a document from the registry and index, keeping its file |
| `manage_roots` | List, add, remove or scan document roots (`action`); `delete_documents` only previews without `apply` |
| `index_documents` | Reindex one document or all, or only their visuals |
| `get_status` | Embedding configuration, index generations, document, queue and visual counts, and documents missing from the index |

Results are the same as those of the CLI with `--json`, bounded unless `include_full_content` is set. Only registrations and scans do not wait for the documents that they submit: whether these could be processed is in their `extraction_status` and `extraction_error`. A `document_id` can also be the path of a registered file. Errors are marked as such (`isError`) and hold the same `error` object, also for a scan or an index run that is `incomplete`. A call with invalid arguments, or with one that the tool does not have, is refused with the code `invalid_input`. The tools carry annotations that tell read-only from destructive ones.

## Supported Formats

| Format | Extensions | Notes |
|--------|------------|-------|
| PDF | `.pdf` | Text, tables, form fields and comments, with optional OCR and selective page image indexing |
| Image | `.png`, `.jpg`, `.jpeg`, `.webp` | Visual indexing with an image-capable profile |
| Word | `.docx` | Text, tables, headers, footers and comments |
| Word (legacy) | `.doc` | RTF-disguised files only; true DOC requires conversion |
| PowerPoint | `.pptx` | Slide text via MarkItDown + metadata via python-pptx |
| PowerPoint (legacy) | `.ppt` | Best-effort via MarkItDown; may require conversion |
| Excel | `.xlsx`, `.xls` | Markdown table or large-table profile per sheet; XLSX preserves text cells such as `00123` and `NA` |
| CSV | `.csv` | Markdown table or large-table profile, with encoding fallback for UTF-8, UTF-16, Windows-1252 and Latin-1 |
| EPUB | `.epub` | Metadata and local chapters in reading order; missing chapters are logged and skipped, external resources are not fetched |
| XML | `.xml` | XML content extraction via MarkItDown |
| Text | `.txt`, `.md` | Direct text / markdown with title extraction |
| Jupyter | `.ipynb` | Markdown cells as prose, code cells as language-tagged fenced blocks; outputs and raw cells skipped; title from first H1 |
| HTML | `.html`, `.htm` | Markdown conversion via MarkItDown |
| RTF | `.rtf` | Rich text via striprtf |
| OpenDocument | `.odt` | Not supported; raises error advising conversion to DOCX |

A CSV or sheet over `DOCS_TABLE_MAX_CHARS` is searchable by profile instead of by every row. The profile names the file and sheet, counts data rows and columns, and describes the first 64 columns. It includes empty counts, ranges for ISO dates and numbers, and up to four frequent text values with counts. Leading zeros, long digit strings and identifier headers such as `Account` keep codes as text. The first and last three rows show up to 12 columns. Long values are shortened and rare values can be absent, so open the original file for row lookups.

`docs add`, `docs index`, `docs show` and `docs status` report `profiled_tables` and `coverage` when applicable. Changing the limit does not rewrite indexed files. Use `docs index ID` to extract one again.

## Document Status

| Status | Meaning |
|--------|---------|
| `Active` | Path exists, hash matches |
| `Modified` | Path exists, different hash |
| `Relocated` | Found at different path (same hash) |
| `Deleted` | File not found anywhere, or now with the content of another document |

## Extraction Pipeline

```
Queued → Processing → Extracted → Indexed
                  ↘ Failed (with error message)
```

A document whose indexing failed stays extracted, with the error message.

## Data Model

### Document
```python
id: UUID
path: "/path/to/document.pdf"
content_hash: "sha256:..."
doc_type: "pdf"
status: "active"
extraction_status: "indexed"
tags: ["research", "2024"]
created_at: datetime
indexed_at: datetime
```

### DocumentRoot
```python
path: "/home/user/documents"
name: "My Documents"
recursive: True
enabled: True
added_at: datetime
last_scanned: datetime
file_count: 42
```

## Storage

| Data | Location |
|------|----------|
| Document registry | `documents.db` in data dir |
| Extracted content | Qdrant collection (set via `VECTOR_COLLECTION_NAME`) |

## Configuration

Both entry points read an optional `$XDG_CONFIG_HOME/mcp-docs/config.toml` (default `~/.config/mcp-docs/config.toml`). Set `DOCS_CONFIG` to another file or `DOCS_CONFIG=""` to disable file loading. For example:

```toml
collection_name = "my-documents"
ocr_vision_url = ""
ocr_vision_model = ""
max_workers = 2
```

`--collection NAME` takes precedence over `VECTOR_COLLECTION_NAME`, then `DOCS_COLLECTION_NAME`, then `collection_name` in the file. A collection selects the vector index, not a separate SQLite registry: a document indexed in one collection counts as indexed in all, and `docs status` lists it as `unindexed` in the others. Other `DOCS_*` variables override the corresponding lowercase keys in the file. Vector-core backend settings and embedding profiles are configured separately.

| Variable | Default | Description |
|----------|---------|-------------|
| `VECTOR_COLLECTION_NAME` | (required for vector operations unless configured elsewhere) | Qdrant collection name |
| `DOCS_OCR_VISION_URL` | `""` | OpenAI-compatible vision endpoint for OCR (empty = cached results only) |
| `DOCS_OCR_VISION_MODEL` | `""` | Vision model name (empty = let endpoint decide) |
| `DOCS_OCR_DPI` | `300` | DPI for PDF page rendering |
| `DOCS_OCR_TIMEOUT` | `180` | Per-page timeout in seconds for OCR requests and for rendering pages with Poppler |
| `DOCS_OCR_MAX_PAGES` | `200` | Maximum pages to OCR per document |
| `DOCS_OCR_IMAGE_MAX_DIMENSION` | `1536` | Max image width/height sent to vision model |
| `DOCS_OCR_IMAGE_FORMAT` | `jpeg` | Image format: `jpeg` (smaller) or `png` (lossless) |
| `DOCS_OCR_JPEG_QUALITY` | `90` | JPEG quality (1-100) if using jpeg format |
| `DOCS_OCR_CACHE_ENABLED` | `true` | Cache OCR results and per-page progress by file metadata |
| `DOCS_OCR_REFRESH_ON_SETTINGS_CHANGE` | `false` | On the next extraction, redo OCR for pages with different or unknown settings |
| `DOCS_OCR_MAX_PAGE_ATTEMPTS` | `3` | Failed OCR attempts per page before keeping a `[OCR failed for page N]` placeholder (endpoint outages are not counted; raising it retries pages already given up on) |
| `DOCS_OCR_CONCURRENCY` | `4` | Max concurrent OCR page requests |
| `DOCS_VISUAL_PAGES` | `auto` | PDF page selection: `off`, `auto` for scanned, text-thin or image-bearing PDFs, or `all` |
| `DOCS_VISUAL_MAX_PAGES` | `20` | Maximum leading PDF pages to index visually; `0` disables PDF visual pages |
| `DOCS_VISUAL_DPI` | `110` | PDF visual rendering resolution, from 50 to 300 DPI |
| `DOCS_SCANNED_PDF_MODE` | `both` | Process scanned PDFs with `ocr`, `visual`, or `both` |
| `DOCS_TABLE_MAX_CHARS` | `1000000` | Maximum Markdown characters per CSV or Excel sheet before switching to a profile |
| `DOCS_MAX_CHUNK_CHARS` | `80000` | Chunk size (~20k tokens) |
| `DOCS_CHUNK_OVERLAP_CHARS` | `500` | Overlap between chunks |
| `DOCS_MAX_WORKERS` | `2` | Background processing workers, and the most `index_documents` extractions run at once |
| `DOCS_SCAN_EXCLUDE` | `[]` | JSON list of shell patterns for files that scans leave out, matched against the path within the root. `*` also matches `/`, so `["drafts/*", "*.log.txt"]` leaves out everything in `drafts` and all files that end in `.log.txt`. The next scan removes matching documents from the index. `docs add` still registers such a file. |
| `DOCS_MAX_TAGS_PER_DOCUMENT` | `20` | Tag limit; more tags are rejected |
| `DOCS_MAX_TAG_LENGTH` | `50` | Maximum length of a single tag |

OCR reuses earlier work by default. To refresh a scanned file after changing the requested model, resolution, image format, maximum dimension, JPEG quality or page limit, run `DOCS_OCR_REFRESH_ON_SETTINGS_CHANGE=true docs index TARGET`. Cached results and progress record the settings used, per page when they differ. Pages already processed with matching settings can be reused. Older caches have unknown settings. The endpoint URL is not recorded, so changing the model behind an unchanged name is not detected.

Plus inherited vector-core settings (`VECTOR_QDRANT_URL`, `VECTOR_EMBEDDING_URL`, etc.). While the embedding service is unavailable, `docs index --all` retries for `VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS` (10 minutes) before it stops, whereas writing a single document gives up after 30 seconds.

### Changing embedding models

Change the vector-core embedding configuration and restart the server. By default, the first index or search operation builds a compatible physical collection from persisted embedding text before using it. Changing the model, dimension or deployment namespace triggers migration, including same-dimension model changes; changing the endpoint does too unless `VECTOR_EMBEDDING_CACHE_NAMESPACE` is set. Set a new `VECTOR_EMBEDDING_CACHE_NAMESPACE` when an unchanged model alias serves different weights or behavior; the embeddings protocol cannot detect that change automatically.

Migration preserves document IDs, metadata, processing states, hashes and canonical sparse vectors. Existing chunks are re-embedded from retained Qdrant content, so unavailable source files do not prevent migration. Oversized inputs gain searchable fragments with exact source spans; the original payload is retained once rather than copied into every fragment. Shared glossary entries use their full retained definitions. Incomplete migrations do not replace the active generation, and previous collections remain available for recovery. Updated writers serialize with migration; restart all clients sharing a collection when changing configuration.

#### Profiles and out-of-process migration

Models can be defined as profiles in `~/.config/vector-core/embedding.toml`, with `[servers].mcp-docs` selecting the one this server uses:

```toml
active = "small"

[servers]
mcp-docs = "small"  # optional; overrides active

[profiles.small]
url = "http://localhost:8080"
model = "small-embedder"
dim = 768
cache_namespace = "small-v1"
auto_migrate = "never"

[profiles.large]
url = "http://localhost:8080"
model = "large-embedder"
dim = 1024
cache_namespace = "large-v1"
auto_migrate = "never"
```

Environment variables override profile values, and a different `VECTOR_EMBEDDING_MODEL` disables the profile, so remove embedding variables from the server's environment when using profiles. `auto_migrate = "never"` keeps the server from re-embedding an existing index itself.

To migrate a large index while the server keeps running on the old model, build the new generation first, then select the profile and restart every process sharing the collection:

```bash
vector-core-embed plan my-documents --profile large
vector-core-embed migrate my-documents --profile large
vector-core-embed profile use large --service mcp-docs
```

After cutover, processes still using the old model need the restart. `docs status` and `get_status` report `matches_active: false` when the configured model differs from the active generation and a migration is needed.

### Content coverage and result semantics

Document passages preserve exact extracted-text slices, including headings and oversized section or paragraph tails. Every retained source span is embedded within the configured model's exact token budget; request batching handles transport limits separately. Search results show an excerpt of the matching passage: the exact phrase of the query if it occurs, else the part with most of its words, else the beginning. `char_start` and `char_end` locate that content in the document when available. Results from chunks that were embedded in several fragments also expose `embedding_span` and `evidence_span`, relative to their canonical retained chunk. A canonical sparse match can describe text beyond its first dense span: `evidence_kind="keyword_excerpt"` explicitly identifies a query-matching excerpt from that retained text, without claiming it is the dense-vector span. `get_document(include_chunks=True, include_full_content=True)` returns complete canonical retained chunks, excluding derived search fragments. Character offsets refer to extracted text, not bytes or positions in the original PDF or office file; older retained chunks may not have original-document offsets.

`search_documents(include_chunks=False)` searches document content and groups matches into one result per document. The default passage mode can return several matches from the same document. If a passage and a metadata summary match with the same filename, title and tags, the passage takes the higher rank instead of showing the same metadata twice. Summaries without a matching passage still appear. A summary that contains only some of the query words counts for less than a passage, so a question finds the text that answers it before files with a similar name, while a complete filename, title or tag still ranks high.

`search_documents(similar_to=...)` compares every indexed source passage against other documents' passages in bounded concurrent batches and ranks each document by its best passage-pair similarity, excluding the source document before retrieval and fetching full payloads only for final winners. Query failures cancel outstanding work and fail the request rather than return partial results. It does not replace body content with metadata summaries or average away distinctive tails.

Coverage applies to retained or newly extracted text. Migration cannot recreate text omitted by an earlier extractor or chunker when the source file is unavailable. Incremental source-backed indexing repairs old document layouts once when originals are available; matching current-layout hashes skip subsequent extraction. Repair verifies an indexed file's registered hash before and after extraction and before publication; changed files require a rescan and keep their retained index. Completion markers are published only after obsolete-point cleanup succeeds, and metadata-only updates do not certify body repair. Missing originals are listed in `unavailable_sources` with document IDs and paths, and their retained index is left unchanged. OCR page limits and extraction failures can leave unextracted source content; notebook outputs are not part of the extracted text. Legacy note metadata in a shared collection is not a recovered note body. Force reindexing still requires the original files; embedding migration uses retained text instead.

Install the optional `tokenizer` extra for model-token-aware input budgeting (`uv sync --extra tokenizer` in a checkout). Configure vector-core with a local tokenizer file, the model's input-token limit and the serving backend's special-token policy. Role prefixes count toward that limit. Tokenization uses the local file; embedding calls do not download tokenizer artifacts. No model-token limit is inferred without this configuration. Explicit character or byte limits can also bound source fragments, and backend input rejections are reported rather than silently truncating content.

## Integration with mcp-notes

Both servers share `facts.db`, so documents can be sources for facts. A fact records the document's content hash; `get_document(content_hash=...)` finds the document. Unregistering a document, or removing a root with its documents, marks the facts citing it as having a deleted source. Fact verification and the shared glossary are managed in mcp-notes.

## Tests

`uv run pytest` uses temporary storage and ignores normal service settings. Set `MCP_DOCS_TEST_QDRANT_URL` to a disposable Qdrant instance to include database integration tests. For tests that need embeddings, set `MCP_DOCS_TEST_EMBEDDING_URL` and, if required by the endpoint, `MCP_DOCS_TEST_EMBEDDING_MODEL`. The tests create and delete their own collections.

## Dependencies

Requires vector-core components:
- EmbeddingClient, GlobalVocabulary (search)
- QdrantStorage, HybridSearcher (storage)
- SourceIntegrityManager (marking fact sources deleted)

External libraries:
- pypdf (PDF metadata, form fields and comments)
- pdfplumber and pypdfium2 (PDF pages, and text that markitdown misses)
- python-docx (DOCX metadata, headers, footers and comments)
- python-pptx (PPTX metadata)
- openpyxl (XLSX cell values)
- markitdown (text conversion for PDF, DOCX, PPTX, XLS, EPUB chapters, XML, HTML, TXT)
- Python standard-library csv module (CSV tables, with encoding fallback across utf-8-sig, utf-8, cp1252, and latin-1)
- striprtf (RTF extraction)
