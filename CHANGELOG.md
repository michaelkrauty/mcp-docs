# Changelog

## [3.8.2] - 2027-01-01

Existing indexes need no rebuild.

### Fixed

- If a root lies within another one, scans no longer hand its documents over to the outer root and back. That made them look newly indexed, so they came first in `docs ls` after each scan. A scan of the outer root alone still removes documents of the inner one whose files are gone.

## [3.8.1] - 2026-12-31

Existing indexes need no rebuild.

### Fixed

- If a root lies within another one, scans no longer report its documents as relocated each time. Only files that have moved count.

## [3.8.0] - 2026-12-31

Existing indexes need no rebuild.

### Added

- `scan_exclude` in `config.toml`, or `DOCS_SCAN_EXCLUDE`, has patterns for files that scans leave out, such as `["drafts/*", "*.log.txt"]`. The next scan removes matching documents from the index. `docs add` still registers such a file if you name it.

## [3.7.0] - 2026-12-31

Run `docs index --all` once to extract `.docx` files again. Unchanged passages can reuse their cached embeddings.

### Added

- Search now finds headers, footers and comments in Word documents, including the names of comment authors.

### Fixed

- `docs index ID` now updates the word and page counts when it reads a file again. Previously `docs show` could report the old counts alongside the new text.

## [3.6.0] - 2026-12-31

This release uses vector-core 3.0.2. Files that are already indexed keep their index. Run `docs index --all` once, which reads all PDFs again. It gives them page numbers, and embeds only the text of those of which something was missing. PDFs whose file is not there at the moment are listed and completed in a later run. Those that a version before 1.5.0 indexed are extracted and embedded again, and scans among them need OCR for that.

### Added

- Passages from a PDF have the page of the match in `page_number`, in results as well as in `docs show --from` and `docs show --chunks`, unless its text does not tell the pages apart. `docs show ID --page N` saves an image of that page.
- What was entered on a PDF is part of its text: form fields with their labels, signatures with name and date, and comments. Before, only OCR could find those that are visible.

### Changed

- `docs index --all` locks the index only to choose the documents and to write each of them. Other commands that write had to wait until the whole run was over.
- A page of a scan has the text that is in the file, such as the labels of a form that was filled in by hand, and the text that OCR has read, or only one of them if it has every word of the other. Before, the whole document had the longer one of the two.
- What OCR has read from a file is used again without a vision endpoint, too.

### Fixed

- PDFs with a damaged table of references lost pages without any notice, up to ten of twelve, because the library that reads the text does not find them. Such files are now repaired in memory before they are read.
- Pages of which MarkItDown misses many words or runs them together get them from PDFium. Letters that neither can decode are left out, so that a file without other text goes to OCR if that is configured.
- Words in which a PDF has a single character for `fi`, `fl` or `ff` are found by keyword and by `docs grep`.
- A scan no longer loses what OCR has read from it if it is indexed again while OCR is not available or fails for some of its pages. It keeps its former text then, and is reported.

## [3.5.1] - 2026-12-30

This release uses vector-core 3.0.1. Existing indexes need no rebuild.

### Changed

- Commands need about 30% less CPU time, such as `docs search` 0.45 instead of 0.65 seconds on a busy machine, as Python does not look for garbage all the time in a process that ends soon.

## [3.5.0] - 2026-12-30

This release uses vector-core 3.0.0. Existing indexes need no rebuild.

### Changed

- Commands start faster, as they no longer load the Python SDK of Qdrant, nor the libraries for extracting text unless they need them. `docs status` takes 0.5 seconds of CPU time instead of 1.8.

### Added

- `document_priority` in an embedding profile, or `VECTOR_EMBEDDING_DOCUMENT_PRIORITY`, sends a priority with the embedding requests for documents, so that a server that supports it can answer searches first.

## [3.4.0] - 2026-12-30

Files that are already indexed keep their index and need no reindex.

### Added

- CSV files and Excel sheets over `DOCS_TABLE_MAX_CHARS` (default 1,000,000 characters) are indexed by a searchable profile with column statistics and sample rows instead of every row, which could take days. Results of indexing, `docs show` and `docs status` say so in `profiled_tables` and `coverage`.

### Changed

- CSV files are read row by row, so that the size of a file no longer decides how much memory it takes.
- Old Excel files (`.xls`) are read like new ones: empty cells stay empty instead of reading `NaN`, header cells without text are no longer called `Unnamed`, and numbers keep all their digits.

### Fixed

- Warnings about damaged `.xls` files no longer end up in the output of a command.

## [3.3.1] - 2026-12-29

No reindex is required.

### Fixed

- PDFs that restrict printing or editing but open without a password are no longer refused as encrypted. `docs show ID --page N` shows their pages, and visual indexing includes them. `docs index --all --visuals` adds page images that earlier versions skipped.

## [3.3.0] - 2026-12-27

This release uses vector-core 2.0.3. No reindex is required. To recover text missed by earlier XLSX or EPUB extraction, re-extract affected files from their originals.

### Fixed

- XLSX extraction preserves text cells such as `00123`, `NA` and `NULL`. EPUB extraction follows local chapter references in reading order, including relative and percent-encoded paths, and logs chapters that are missing from the file.
- Indexing retries incomplete metadata updates and does not publish incomplete keyword vectors when vocabulary registration fails. Repeating a tag update repairs search filters even if the registry already has the requested tags.

### Changed

- Passage search combines a matching summary and passage with identical filename, title and tags instead of spending two result slots on the same metadata. Other passages and metadata-only matches remain eligible.
- In passage search, a filename, title or tag that contains only some of the query words now ranks lower, so questions find answering text first. Full matches keep their rank.
- Status reuses its Qdrant connection when checking for unindexed documents. The skill shows how to get paths without excerpts.

## [3.2.0] - 2026-12-26

This release uses vector-core 2.0.2. Existing indexes, registrations and OCR caches keep working. No reindex is required.

### Added

- `docs show ID --from CHAR` (MCP: `start_char`) reads a document from any position, up to 8,000 characters at a time, so an agent can read past the end of a search hit.
- `docs status` lists documents that are registered as indexed but have no vectors, or none of their text, under `unindexed`, and reports registered files that are gone as `deleted_documents`. `docs index` accepts several documents, so the gaps can be repaired without `--all`, which finds them, too.

### Changed

- `docs grep`, `docs show`, `docs rm` and searches with `--similar` use the active index and no longer start an embedding migration.
- `docs ls` leaves out documents of deleted files unless `--status deleted` is given, and so do the `documents` and `queue` counts of `docs status`.
- A text search falls back to keywords on any embedding failure, including a query that the model refuses or that is too large for it, and says why.
- While its points are written or removed, a document counts as `extracted`. A scan or server start finishes the work if it is interrupted.
- Converting a PDF no longer loads a file type detection model, which saves up to a second of CPU time per file.

### Fixed

- A scan retries documents whose indexing failed or whose OCR was incomplete, so they no longer stay outdated after an embedding or OCR outage. This includes indexed documents that `docs index` could not refresh, whose former text can be found until then. Unreadable files still wait for a change.
- OCR progress is saved after every page. An interrupted run continues with the first unfinished page.
- If an OCR refresh cannot read a page, the page keeps its former text, also after an interruption or a change of `DOCS_OCR_MAX_PAGES`.
- A lost connection to the OCR endpoint counts as an outage and no longer uses up a page's attempts. A read timeout still does.
- With the OCR cache disabled, an endpoint outage is an error. It no longer replaces good text with placeholders.
- A Qdrant read error stops `docs index --all`. It no longer rebuilds every document.

## [3.1.0] - 2026-12-26

This release uses vector-core 2.0.1. Existing indexes, registrations and OCR caches keep working. No reindex is required.

### Added

- `docs repair-vocabulary` previews the number of documents and text points in the active index. `--apply` rebuilds their keyword statistics from stored points under the writer lock. Neither mode opens source files, runs OCR, embeds text or writes to the vector index.
- If embeddings are unavailable, text searches can still use the indexed keywords. The CLI warns on stderr. JSON and MCP results describe the fallback in `notes`. Image and visual searches still require embeddings.
- Cached OCR results and resumable progress record the settings used for each page. Set `DOCS_OCR_REFRESH_ON_SETTINGS_CHANGE=true` to refresh pages with different or unknown settings on the next extraction. By default, cached text is still reused.

### Fixed

- A scan that cannot read part of a directory keeps unseen documents and the previous complete scan time. Readable files are still processed. Repeating `docs root add` after a failed first scan retries it with the original options.
- Concurrent processors can no longer claim the same queued work. Interrupted submissions can be recovered, and startup recovery continues when more documents are waiting than fit in the queue.
- Registration rolls back on failure. A stale deletion cannot silently discard a newer registration, and a root with documents left behind is not removed by `--delete-documents`.

## [3.0.0] - 2026-12-23

Results are excerpts instead of whole passages, the CLI and the MCP tools report lists and errors in the same shape, and commands that only read the registry start about ten times faster. Existing databases and indexes keep working. Run `docs index --all --force` once to give existing documents the better keyword vectors of vector-core 2.0.

### Changed

- **Breaking:** Qdrant 1.16 or later is required. vector-core is pinned to v2.0.0, whose search scores are much smaller than before.
- **Breaking:** search results show an excerpt of up to 800 characters around the match instead of the whole passage of up to 80,000. `content_chars` is the length of the passage, and `truncated` tells whether it was cut. `--full` or `include_full_content=True` returns whole passages.
- **Breaking:** `docs show --chunks` and `get_document(include_chunks=True)` return the beginnings of 10 chunks at a time, with `total_chunks` and `truncated`. Page with `--chunk-offset` and `--chunk-limit`, or `chunk_offset` and `chunk_limit`. A chunk no longer repeats the metadata of its document.
- **Breaking:** lists are `{"results": [...], "truncated": false, "notes": []}` in `--json` output and MCP results, and a search result has the `id` of its document instead of a `document_id`.
- **Breaking:** errors are `{"error": {"code": "...", "message": "..."}}`. With `--json` they go to stdout, and MCP results carry `isError`.
- **Breaking:** scans and index runs that fail for some files are errors in MCP results, too. They have the code `incomplete` there and in `--json` output, a message that names the failures, and the result in their `details`.
- **Breaking:** MCP tools refuse arguments that they do not have, such as a misspelled `apply`, instead of ignoring them. `apply` and the other switches of tools that change something have to be `true` or `false`, not `"yes"` or `1`. These and other invalid arguments are errors with the code `invalid_input`.
- **Breaking:** `-t` is short for `--tag`, and `-T` for `--type`.
- **Breaking:** `docs root rm --delete-documents` and `manage_roots(action="remove", delete_documents=True)` only list the documents they would unregister, unless given `--apply` or `apply=True`.
- **Breaking:** `docs tag` needs a tag, or `--clear` to remove them all.
- **Breaking:** tags beyond `DOCS_MAX_TAGS_PER_DOCUMENT` and `DOCS_MAX_TAG_LENGTH` are rejected. The settings had no effect before.
- `docs grep` and `keyword_search` return up to 20 documents by default, instead of 100 and 10, each with an excerpt. Those whose name, title or tags match come first.
- While the embedding service is unavailable, writing a single document gives up after 30 seconds, and `docs index --all` after 10 minutes.
- Registering a document no longer makes other commands and servers wait while it is embedded, only while it is written.
- A file that is registered on its own belongs to the root that contains it at once, instead of after the next scan.
- `docs index --all` finishes one document after the other instead of extracting all of them first, so that an interruption keeps what was done.

### Added

- The path of a registered file works wherever a document ID does, in the CLI and the MCP tools, and `docs show`, `docs add` and `docs rm` take several.
- `docs ls --files`, `docs list`, `docs help [COMMAND]`, and a hint when a search looks like a mistyped command.
- Notes on stderr when nothing was found or when there is more than is shown.
- `docs show --page N` without `--out` saves the image in the cache directory and prints its path.
- The MCP server processes what was left queued, interrupted or unindexed as soon as it starts, not only after the first registration or scan. It retries failed extractions once a day.
- A document whose indexing failed says why in `extraction_error`.
- MCP server instructions, annotations that tell read-only from destructive tools, and enumerated values for document types and states. The tool schemas are smaller all the same.

### Removed

- **Breaking:** the package `mcp_docs.integration`, background scanning, and other methods that neither the CLI nor the server used.

### Fixed

- `docs add` and `register_document` process a document again if its extraction or indexing had failed or never finished. They used to report it as already registered and leave it at that.
- A registered file that has changed keeps its document when it is registered again or found by a scan of a new root, instead of getting a second one.
- A file that takes over the content of another document no longer leaves its former content in the search results, and is no longer processed again by every scan if that document's own file is gone (#65). Copies of a file no longer pass their document around with every scan.
- A file that a scan had marked deleted is indexed again when it is registered again or returns under another name. A file that takes the name of a renamed one before the next scan is no longer left out.
- A file that was backed up and then changed keeps its document, instead of losing it to the backup.
- Registering a file that was moved out of its root no longer leaves it assigned to that root, whose next scan would delete it from the index.
- `docs rm`, `docs root rm --delete-documents` and their MCP equivalents keep a document registered, and fail, if it cannot be removed from the index. It used to stay in the search results for good.
- A renamed file whose new name cannot be written to the index is indexed again, instead of being found under its former name for good.
- An interrupted scan no longer loses the changes it had found. The next one submits documents that were left unfinished, and failed ones whose file was touched since.
- `docs index` of a document whose extraction failed gives the reason and the command to retry it, and `docs index --all` no longer reports the documents of deleted files as errors.
- A document whose processing is interrupted is queued again, one whose file moves, changes or vanishes meanwhile is treated accordingly, and several processes no longer work on the same one. A worker that is late no longer replaces what was registered after it had started.
- Indexing or deleting a document no longer leaves wrong word counts in the shared keyword statistics if it fails or is cancelled, and replacing a document of an earlier release removes exactly the words it was counted with. The statistics and the index are separate databases, so a process that is killed or loses its connection to Qdrant while it writes a document can still leave the counts of that one wrong. `docs index --all --force` counts all of them again, and now fails if it cannot.
- `docs grep --content-only` and `keyword_search(search_filename=False)` no longer match filenames, and a search for the word `tags` no longer finds every document that has any.
- An MCP client that cancels a request while the index is written no longer ends the server.
- `docs ls --root` and `list_documents(document_root=...)` accept relative paths.

## [2.0.0] - 2026-12-22

The MCP server now exposes 11 tools instead of 39, and document commands moved to the top level of the `docs` CLI. Stored data and configuration are unchanged.

### Changed

- **Breaking:** MCP tools were merged:
  - `find_similar_documents` is now `search_documents(similar_to=...)`, with a default limit of 10 instead of 5.
  - `get_document_by_hash`, `lookup_hash` and `get_document_chunks` are now `get_document(content_hash=...)` and `get_document(include_chunks=True)`.
  - `list_document_roots`, `add_document_root`, `remove_document_root`, `scan_document_root` and `scan_all_roots` are now `manage_roots(action=...)`. A scan without a path covers all roots.
  - `index_document`, `index_all_documents` and `index_document_visuals` are now `index_documents`.
  - `get_embedding_status` is now `get_status`, which nests the same report under `embedding` and adds document, queue and visual counts.
- **Breaking:** `docs doc ls|show|add|tag|rm` are now `docs ls|show|add|tag|rm`. `docs similar ID` is `docs --similar ID`, `docs chunks ID` is `docs show ID --chunks`, and `docs doc page-image ID` is `docs show ID --page N`. Old command names now start a search, and a search beginning with a new command name needs `docs -- QUERY`.
- `keyword_search` returns up to 10 results by default instead of 100. `docs grep` still defaults to 100.
- The bundled skill is a short list of common commands; `docs COMMAND --help` has the rest.

### Removed

- **Breaking:** glossary tools and `docs gloss`. mcp-notes manages the shared glossary.
- **Breaking:** filesystem tools and `docs fs`. Use shell commands followed by `docs root scan`.
- **Breaking:** processing tools and `docs queue`. `docs add` and root scans wait for their documents, and `docs status` counts queued ones.
- **Breaking:** `verify_document_reference`, `batch_verify_references` and `docs hash`. Use `docs show --hash` to find a document by content; mcp-notes verifies fact sources.
- **Breaking:** `get_document_root` and `docs root show`. Listing roots returns the same fields.

### Fixed

- Root scans update the filename of a renamed document in the registry and the index, not only its path.

## [1.9.1] - 2026-12-22

### Fixed

- Skip hidden subdirectories (names starting with `.`) and package/cache noise directories (`node_modules`, `__pycache__`) during recursive document root scans while still allowing an explicitly registered hidden root directory.

## [1.9.0] - 2026-12-22

### Added

- Register and search standalone PNG, JPEG and WebP images, and selectively index PDF page images with an image-capable embedding profile.
- Search text, visuals or both with `--modality`; use `--image` with an optional caption query. Reindex visuals with `docs index --visuals` or `index_document_visuals`, and view pages with `docs doc page-image` or `get_document_page_image`. `docs status` includes visual counts.
- Configure PDF visual selection and rendering with `DOCS_VISUAL_PAGES`, `DOCS_VISUAL_MAX_PAGES` and `DOCS_VISUAL_DPI`, and scanned PDF processing with `DOCS_SCANNED_PDF_MODE`.

### Changed

- Pin vector-core to v1.14.0 for multimodal embedding support.

## [1.8.0] - 2026-12-22

### Added

- `docs` CLI for search, document registration, scanning, indexing, filesystem operations, queue inspection, glossary management and hash verification. Run `docs skill` for the bundled command guide.
- Optional XDG `mcp-docs/config.toml`, `DOCS_CONFIG` file selection and a per-command `--collection` override.
- `docs mcp` starts the existing stdio server. `mcp-docs` now also supports `--help` and `--version`.

### Changed

- The CLI and all 37 MCP tools share the same operations. MCP tool names, schemas and descriptions are unchanged.
- CLI registration and scans wait for their own submissions by default. `--no-wait` leaves work queued in SQLite. Only the server processor recovers work from previous runs.
- `docs queue cancel` prevents a worker in another process from claiming cancelled work. `docs queue wait` waits for automatic indexing and reports indexing failures without discarding successful extraction.

## [1.7.0] - 2026-12-07

### Added

- Embedding profiles from vector-core's `embedding.toml`. The `mcp-docs` entry under `[servers]` selects a profile for this server, and document indexing, search and the glossary all use its settings, including the migration policy. Environment variables still take precedence.
- `get_embedding_status` reports the configured embedding space, the index's generations, and whether the active generation matches the configuration. It never migrates, writes or contacts the embedding backend.

### Changed

- Pin vector-core to v1.13.0, gaining shared embedding profiles, decoupled document fingerprints, non-blocking resumable migrations via `vector-core-embed`, instant alias rollback, and migration regression guards.

## [1.6.6] - 2026-11-02

### Changed

- Pin vector-core to v1.12.1. Glossary searches by a server process that has already bound its collection now also stop waiting for the collection lock, so they no longer queue behind an indexing pass or another write holding it. The 1.6.5 entry already said this of glossary searches, but with vector-core 1.12.0 only document and keyword searches skipped the lock; glossary searches still bound their target under it until this release.

## [1.6.5] - 2026-11-02

### Changed

- Pin vector-core to v1.12.0. Document and glossary searches by a server process that has already bound its collection no longer wait for the collection lock, so they no longer queue behind an indexing pass (including OCR of scanned documents) or another write holding it, in this process or another (#105). The first search after a server starts still binds under the lock.

## [1.6.4] - 2026-11-01

### Changed

- Pin vector-core to v1.11.0. With `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` set, query embeddings now go ahead of document embeddings at the cross-process limit, so a document or glossary search no longer waits behind the queued batches of a bulk re-index in another process sharing the embedding backend; it waits only for requests already in flight. Document indexing and OCR-driven re-indexing yield to waiting searches in the same way. Restart every server process that shares the backend so all of them observe the new priority.

## [1.6.3] - 2026-11-01

### Changed

- Pin vector-core to v1.10.2, which makes fuzzy matching of query terms that are not in the vocabulary about a hundred times faster and stops it from resolving a term to one that no stored document contains any more. Document and glossary searches build their sparse query on the event loop, so every misspelled or unfamiliar word in a search used to block the server for a few hundred milliseconds; it now takes a few milliseconds. Search results are otherwise unchanged. vector-core now depends on `rapidfuzz`.

## [1.6.2] - 2026-11-01

### Changed

- Pin vector-core to v1.10.1, which fixes `database is locked` errors when several processes open the same new SQLite store at once. The glossary, vocabulary and embedding cache databases this server shares with other servers are among the stores affected.

## [1.6.1] - 2026-11-01

### Fixed

- Changing a document's tags or renaming its file keeps the shared sparse vocabulary in step (#87). Both rebuild the document's summary point (`filename | title | Tags: ...`) but never touched the vocabulary, so the old tag or basename kept its document frequency forever, and a new tag or name the corpus had not seen before was dropped from the refreshed summary's sparse vector, leaving the document unfindable by it in keyword-weighted search. The document's token set, the union over its stored summary and chunk text, is now swapped for one with the new summary before that summary is vectorized. A term that also appears in a chunk keeps its frequency, and the document count does not change. If the summary rebuild fails, the contribution is repaired from what is actually stored.

## [1.6.0] - 2026-10-31

### Fixed

- `keyword_search` is case-insensitive, as documented. It matched with Qdrant text conditions on `content` and `filename`, but neither field had a full-text index, so Qdrant fell back to a case-sensitive substring scan: `report`, `Report` and `REPORT` each matched a different subset of passages, and a lowercase filename search for `report` missed `Annual-Report-2024.pdf`. Both fields now get a word-tokenized, lowercased full-text index with phrase matching, and the keyword is matched as a phrase on it. (#68)

### Changed

- `keyword_search` matches whole words, and a multi-word keyword matches those words in order. Partial words no longer match (`rep` does not find `report`), and punctuation separates words, so `annual report` matches `Annual-Report-2024.pdf`.
- The full-text indexes are built when a document is indexed and, for a collection that does not have them yet, by the first `keyword_search` in each server process. On a collection of about 3,500 passages and 88 MB of text the one-time build takes a few seconds; afterwards the check is a no-op. If the indexes cannot be built, `keyword_search` reports the error instead of silently matching case-sensitively.
- Pin vector-core to v1.10.0, which accepts full-text payload index declarations.

## [1.5.5] - 2026-10-19

### Fixed

- A scanned PDF whose OCR failed on some pages is retried instead of being stored with permanent gaps. Any page whose vision request failed (a timeout, an overloaded or restarting endpoint, an open circuit breaker) became an `[OCR failed for page N]` placeholder, and unless every page failed, that partial result was cached by file path, size and mtime and indexed as the document's text, so the missing pages never came back until the file changed. Completed pages are now saved as progress and extraction fails with a retryable error naming the remaining pages (and saying so if the progress could not be saved); the next attempt (failed documents are retried at startup, and `index_all` keeps the previous index meanwhile) renders and sends only those pages. A complete result is cached as before.
- A page is given up on after `DOCS_OCR_MAX_PAGE_ATTEMPTS` (default 3) failures charged to it, and keeps its placeholder, so one page that always fails cannot hold its document back forever. The result records how many attempts its failed pages used and keeps its page progress, so raising the limit later resumes those pages without sending the completed ones again. Connection failures, timeouts and write errors before the request was fully sent, an open circuit breaker, and HTTP 408, 429, 502, 503 and 504 describe the endpoint rather than the page and are not charged.
- While pages can still be retried, a thin text-layer extraction is no longer accepted as the document's final text in place of OCR.
- Partial results cached by earlier versions are resumed: their completed pages are recovered from the cached text and only the failed pages are OCR'd again. An entry whose text does not parse exactly is OCR'd again in full.
- OCR cache files are written atomically, so a concurrent reader never sees a partially written entry. Concurrent extractions of the same PDF, in one server or in several server processes sharing the data directory, take turns on its cache entry (an empty `.lock` file kept next to it), so they cannot overwrite each other's progress; the later one is served the earlier one's result. Page counting and rendering through Poppler now time out after `DOCS_OCR_TIMEOUT` per page, so a hung render cannot hold that turn forever. If a finished result cannot be written to the cache, its progress is kept so a later attempt can cache it without sending any page again.
- When Poppler returned fewer images than requested for a batch of pages, the remaining images were numbered as the wrong pages. A short or failed batch is now rendered again one page at a time, and a page that Poppler still fails on, times out on or renders to no image is charged as a failed attempt, so it is retried within the attempt limit instead of failing the whole OCR pass.

## [1.5.4] - 2026-10-18

### Fixed

- Document extraction no longer runs on the MCP event loop. `index_all_documents` and `index_document` called the synchronous extractor inline, so extracting a large document (in particular OCR of a scanned PDF, which can take minutes) stalled the whole server until it finished, including the indexing pass the processor runs when it starts: no request was answered and no message from the client was read. Both now extract on a worker thread, matching the processing queue (#83), and concurrent `index_document` calls extract at most `DOCS_MAX_WORKERS` documents at a time. Operations that bind the document collection (searches and index writes) still wait for an indexing pass, which holds the collection lock while it extracts.
- Because other requests can now run while `index_document` extracts, the indexer rechecks under the collection write lock that the document's registration and source file still match the extracted text before publishing it. A document rescanned or edited in the meantime returns a conflict and keeps its existing index, and one deleted in the meantime returns a conflict instead of a false success.
- The synchronous OCR entry point no longer replaces an OCR `RuntimeError` raised inside a running event loop with an unrelated "asyncio.run() cannot be called from a running event loop" error, and its docstring no longer claims it avoids blocking the caller.

## [1.5.3] - 2026-10-04

### Fixed

- Decode known plain text and Markdown from complete inputs with strict UTF/BOM handling and full-file legacy charset detection instead of relying on a prefix-only guess. Files with long ASCII prefixes followed by UTF-8 or Windows-1252 text now extract correctly, with source whitespace preserved. Detect BOM-less UTF-16/UTF-32 before accepting their interleaved NULs as UTF-8, while preserving genuine UTF-8 embedded NULs. Unknown file types retain content-based conversion.
- Incremental indexing refreshes previously indexed text and Markdown once for the new extraction policy. Cache keys for PDF and other formats remain compatible.
- Successful text repairs refresh word counts and fill missing Markdown titles while preserving nonempty titles and registered source identities.

## [1.5.2] - 2026-10-04

### Changed

- Pin vector-core to v1.8.1 for embedding gateway retry fixes.

## [1.5.1] - 2026-10-02

### Changed

- Pin vector-core to v1.8.0 for opt-in tokenizer-derived integer embedding inputs via `VECTOR_EMBEDDING_INPUT_ENCODING=token_ids`, exact serialized request batching, and encoding/tokenizer-scoped identities and caches. Text remains the default input encoding.

## [1.5.0] - 2026-10-02

### Fixed

- Preserve exact extracted-text slices, including headings, whitespace and oversized paragraph or section tails. Persist source character spans and embed every span through bounded searchable fragments instead of truncating oversized inputs.
- Restrict document searches to document records before retrieval. Enumerate all retained chunks and keyword matches without a hidden total scan cap.
- Version source layouts so incremental indexing repairs historical chunking once from available originals, skips unchanged current layouts, and reports unavailable originals while preserving their retained index. Metadata-only summary refreshes preserve the body's layout status.
- Write replacement groups through serialized-byte-bounded upserts before pruning obsolete document points. Invalidate previous completion markers and publish the source-layout cache key only after body writes and obsolete-point cleanup succeed, so failed cleanup remains retryable.
- Verify registered source hashes before and after extraction and again before publishing repaired indexed documents. Report changed files with an actionable rescan message instead of attaching new text to an old source identity.

### Changed

- Pin vector-core to v1.7.0 for strict complete-input embedding, lossless retained-source fragments, grouped retrieval and byte-bounded writes.
- Full-document search now groups content matches by document rather than searching metadata summaries alone. Similarity compares every indexed source passage in bounded concurrent batches and ranks documents by their best passage-pair match, hydrating only final winners. Filename, title and tag summaries remain auxiliary search evidence.
- Preserve canonical retained chunks when model changes require additional searchable fragments; chunk reads return the original retained records rather than duplicate derived fragments.

## [1.4.1] - 2026-10-01

### Fixed

- Store document embedding input as a reference to the existing content field instead of duplicating large payloads. Retained content remains complete and available for future model migrations.
- Pin vector-core to v1.6.1, which bounds migration writes by serialized request size and avoids duplicating retained content during migration.

## [1.4.0] - 2026-10-01

### Added

- Automatically migrate document vectors when the configured embedding identity changes. Retained physical generations preserve the previous index while replacement vectors are built from stored text, including documents whose source files are unavailable.
- Added an optional `tokenizer` extra for local, model-token-aware embedding input budgets.

### Fixed

- Bind searches, similarity queries, indexing and metadata changes to a compatible physical generation. Serialize index mutations with migration and preserve document hashes, extraction states and sparse vocabulary contributions during migration.
- Persist exact embedding input for future migrations, including document summaries and chunks.
- Mark semantic search inputs as queries so asymmetric embedding models can apply their query-specific formatting.

### Changed

- Pinned vector-core to v1.6.0 for reversible embedding generations, role-aware model formatting and bounded tokenizer-aware inputs.

## [1.3.2] - 2026-09-04

### Changed

- Pinned vector-core to v1.5.0, enabling opt-in deployment-safe persistent embedding reuse and endpoint/model-scoped request scheduling shared across local MCP processes.

## [1.3.1] - 2026-09-01

### Fixed

- **`wait_for_document` now rejects an unknown document ID immediately.** A syntactically valid UUID that was absent from the document registry previously entered the processor wait path, created an event that no worker could signal, and returned `TIMEOUT` only after the caller's full timeout elapsed. The tool now returns `NOT_FOUND` before initializing or waiting on the processor, while registered queued, processing, and terminal documents continue through the existing wait path.
- **Pinned vector-core to v1.4.3 for correct cross-process file locking.** Lock files now retain a stable inode for the lifetime of their namespace, preventing a waiter on an unlinked inode and a new arrival on its replacement from entering the protected section concurrently.

## [1.3.0] - 2026-08-21

### Added

- **The server now supports the stateless MCP `2026-07-28` protocol.** Modern requests carry their protocol version and client capabilities independently, receive server identity in each result, and use `server/discover` instead of a connection-scoped initialization handshake. The MCP Python SDK v2 supplies the wire validation, required `resultType` and cache metadata, cancellation behavior, and stdio framing.
- Protocol tests exercise modern and legacy negotiation, deterministic `tools/list` ordering, and side-effect-free tool dispatch against the real registered surface without reading document data. They also verify the conservative `ttlMs: 0`, `cacheScope: "private"` defaults used for the static tool list.

### Changed

- Replaced the removed `FastMCP` API with `MCPServer` and now publish the package version through its public constructor instead of mutating the private low-level server.
- Upgraded to `mcp~=2.0.0` and pinned vector-core v1.4.2 for its SDK v2-compatible registration checks. SDK v2 serves `2025-11-25` and earlier handshake-based clients from the same stdio process, so existing clients remain supported while modern clients use the stateless path.

## [1.2.2] - 2026-07-25

### Changed

- **Development dependencies moved from an extra to a PEP 735 dependency group.** `uv sync` installs a dependency group by default but skips an extra unless it is named, so the project environment was left without pytest and `uv run pytest` silently fell through to whatever pytest was on `PATH`. That interpreter brought its own installed `vector-core`, meaning the suite could report on a different copy of the library than the one this project pins. Running `uv sync` followed by `uv run pytest` now tests this working tree.

  The `ocr` extra is unchanged: it is an optional runtime feature consumers opt into, not tooling for working on this package. Deployments that want a lean environment can pass `uv sync --no-default-groups`.


## [1.2.1] - 2026-07-25

### Changed

- **Pinned vector-core to v1.4.0.** Every Qdrant request now carries the configured `qdrant_operation_timeout` instead of qdrant-client's five second default, which nothing had been overriding. Any request whose duration scales with the size of the working set was subject to that cap regardless of configuration, and exceeding it raised `ResponseHandlingException(ReadTimeout(''))` — an exception with an empty message, naming neither a timeout nor a duration. Indexing a large document set, where a single bulk upsert or a delete filtered on many payload values can exceed five seconds, is where this server was most exposed.

## [1.2.0] - 2026-07-24

### Fixed

- **The sparse vocabulary now learns from every document, not just the first one.** Registration was gated on the docs corpus having no documents at all, so once the very first document was indexed the guard never fired again and no later document's terms were ever registered. `vectorize_document` ignores tokens it does not know, so every term introduced after that first document was silently dropped from its own sparse vector and could not be matched by the lexical half of hybrid search. Dense retrieval still found those documents, which is why the gap was invisible. Each document now folds its own terms into the shared vocabulary before it is vectorized.
- **An incremental bulk index no longer discards the rest of the corpus's vocabulary contribution.** `index_all(force=False)` collected tokens from only the documents that changed and passed them to `register_codebase`, which replaces a codebase's whole contribution: every unchanged document's document-frequency counts were subtracted and the recorded document count collapsed to the size of the batch. Incremental runs now apply a delta and leave the rest of the corpus alone, while a force rebuild still replaces the contribution outright because it reindexes everything.
- **Re-indexing and deleting a document now retire the terms they remove.** A document's tokens were never subtracted when its content changed or when it left the index, so document frequencies drifted upward without bound. Both paths now subtract the document's previously indexed terms, and deletion also decrements the document count.
- **A force rebuild keeps the contribution of documents it could not re-extract.** Their points are left in place, so dropping their terms understated the document frequency of everything still searchable in them.

### Changed

- **Pinned vector-core to v1.3.1**, which this change needs. `update_codebase_incremental` there could not establish a codebase's document count, only adjust one that already existed, so a corpus maintained purely by deltas reported no documents forever. Working around that from here would have meant probing the count and falling back to a full registration, which is a check-then-act sequence two server processes can interleave on. It also caps a removal at what the codebase actually contributed and floors counts and frequencies at zero, so a mis-accounted removal can no longer take another codebase's share of a shared term or make every search raise.
- **A document's registered terms are now taken from the text that is actually stored** (its summary point plus its chunk points) rather than from the raw extracted content. The removal side reads that same text back from the index, and the symmetry is what keeps repeated edits from leaking document frequency. A practical side effect: terms that appear only in the summary line, such as the filename, tags, and title, are now part of the vocabulary and can be matched lexically.
- Vocabulary maintenance is best-effort and never fails an index operation: a shared-database error is logged, and the drift it causes is repaired by the next force rebuild.

### Upgrade note

Vocabulary counts recorded before this release are not repaired automatically, and sparse vectors written while a term was unknown do not contain it. Run `index_all_documents` with `force=true` once to rebuild the contribution and re-vectorize the corpus. Be aware that a force rebuild re-extracts every document, which for scanned PDFs means running OCR again.

Until that rebuild runs, the recorded contribution describes far less than the corpus really holds, so removals can subtract a term the docs corpus was never credited with. Document frequencies are floored at zero, so nothing is corrupted, but a term shared with another indexed codebase can be left undercounted until that codebase re-registers. This is bounded, and it is strictly better than the state it replaces, where the lexical half of document search was not working at all.

### Known limitations

- `update_document_tags_in_index` and `update_document_filename_in_index` rewrite a document's summary point without adjusting the contribution, so renaming a tag or a file leaks its old summary terms and does not register its new ones (#87).
- A force rebuild reconstructs the contribution from documents the registry lists as extracted or indexed. A document in another extraction state that still has points is not represented in it (#88).
- Two server processes indexing the same document concurrently can interleave between reading its stored terms and writing its replacements, leaving the contribution describing neither (#88).

## [1.1.45] - 2026-07-10

### Changed

- **Pinned vector-core to v1.3.0.** Brings in the restored MCP tool registration verification, which had been silently skipped against current FastMCP releases and now genuinely checks that every expected tool registered at startup, and the `find_connections()` fix for duplicate paths on a self-referential fact.

## [1.1.44] - 2026-07-10

### Fixed

- **A failed document re-index no longer deletes the document's existing search points.** Both single-document and bulk re-indexing deleted the current summary and chunk points before the fallible embedding request, so an embedding failure made the document disappear from search until another re-index. Replacement points are now fully built before the existing points are deleted, then deletion and upsert run back to back so a reduced chunk count cannot leave stale chunks behind. If point construction fails or unexpectedly returns an empty list, the previous index remains intact and the failure is surfaced; an empty result is invalid because every successfully built document index contains at least its summary point.

## [1.1.43] - 2026-07-04

### Fixed

- **A CSV with a field larger than 128 KB now extracts instead of failing.** `csv.reader` rejects any single field larger than `csv.field_size_limit()` (131072 bytes by default) with `csv.Error`, which `extract_csv` surfaced as an `ExtractionError`, so a CSV containing one large cell (an embedded JSON blob, a long free-text note, a base64 value) failed to extract entirely even though every other row was fine. The whole file is already read into memory before parsing, so `_csv_to_markdown_table` now raises csv's process-wide `field_size_limit` to the input length (bounded by the platform C long, and by the upstream file-size limits) before reading.

## [1.1.42] - 2026-07-04

### Fixed

- **A document restored after deletion is re-indexed instead of left silently unsearchable.** When a registered, indexed document's file is deleted from disk, the scan deletion pass marks it `DELETED` and purges its vector points via `delete_callback`. If the file was later restored on disk with unchanged content, the scanner set its status back to `ACTIVE` but left `extraction_status` at the stale `INDEXED` value and never re-enqueued it, so the document ended up `ACTIVE` and `INDEXED` with no vectors in the index: it looked indexed but returned nothing from semantic or keyword search until a manual `index_all(force=True)`. Delete-then-restore is a common editor and VCS pattern (a checkout, a stash round trip, a move out and back). The restore branch now resets `extraction_status` to `QUEUED` and re-enqueues the document so it is re-extracted and re-indexed, rebuilding its vectors; if no enqueue callback is wired, the `QUEUED` status lets startup recovery pick it up. The restore is counted in `files_modified`.

## [1.1.41] - 2026-07-04

### Fixed

- **Scan reconciliation no longer caps its baseline at 10000 documents.** `scan_root` built its set of already-registered documents from `list_summaries(document_root=..., limit=10000)` while the directory walk covers up to `MAX_FILES_PER_ROOT` (100000). A root holding more registered documents than the limit left the surplus out of the reconciliation baseline, so files that were genuinely deleted on disk beyond that window were never marked `DELETED` or purged from the vector index, and could be re-registered on each scan. `remove_document_root(delete_documents=True)` shared the same 10000-row cap, orphaning registry rows, vector points, and fact sources for documents past it. Both call sites now enumerate via the new uncapped `DocumentStore.iter_summaries()`. This is latent on the current document roots (all well under 10000 files) and preventive for larger roots within the scanner's advertised operating range.
- `DocumentStore.iter_summaries()` mirrors `iter_all`'s streaming and error discipline: the id list is snapshotted up front and each summary is read lazily, a row that vanished between the snapshot and its read is skipped, a malformed row is skipped with a warning, and a systemic `sqlite3.Error` propagates rather than masquerading as an empty baseline (which would let the deletion pass remove live documents). The row-to-summary mapping is now shared by `list_summaries` and `iter_summaries`.

## [1.1.40] - 2026-06-25

### Fixed

- **`index_all(force=True)` now rebuilds an already-indexed corpus instead of silently doing nothing.** The work set was built from `iter_all(extraction_status=EXTRACTED)` before the `force` check, and `force` only bypassed the per-document hash filter, not the status selection. In steady state the worker auto-indexes every document to INDEXED, so no document is left EXTRACTED, the work set was empty, and `index_all(force=True)` returned `indexed: 0` without touching Qdrant, defeating the documented bulk-repair path used after a Qdrant wipe or an embedding/chunking parameter change. A force run now widens the selection to both EXTRACTED and INDEXED documents and re-extracts, re-embeds, and re-upserts each one (existing points are deleted before the rebuilt points are written). Incremental runs (`force=False`) are unchanged: they still enumerate only EXTRACTED documents and skip unchanged ones via the hash filter. `DocumentStore.iter_all` now also accepts a collection of statuses, matched as a SQL `IN` set.

## [1.1.39] - 2026-06-20

### Fixed

- **`register_document` no longer stores a blank tag when given a whitespace-only tag.** `register()` normalized tags with `tag.lower().strip()` but, unlike `update_tags()`, did not drop tags that are empty after stripping, so a whitespace-only tag was stored as an empty string in the document tags and propagated to every index point's tag payload. The same tag list passed to `update_document_tags` dropped it, so the two write paths disagreed. `register()` now applies the same `if normalized:` guard as `update_tags()`.

## [1.1.38] - 2026-06-20

### Fixed

- **Cancelling a queued document now wakes any `wait_for_document` caller immediately instead of stalling it for the full timeout.** The only path that signalled a document's wait event was the worker's process-completion path; the worker's cancelled-task skip and `cancel()` itself never signalled it or cached a result. So a `wait_for_document` caller that began waiting while the document was still queued (and therefore parked on the wait event) was never woken when the document was cancelled: it blocked for the entire timeout (default 5 minutes) and then returned a misleading `TIMEOUT` error, even though the document reached the terminal `CANCELLED` state within milliseconds. `cancel()` now caches the terminal `CANCELLED` result and sets the wait event, so the caller returns the correct cancelled status promptly. This also unblocks `move_file`/`move_directory`/`rename_directory`, which wait on documents and could stall for the full timeout if a document was cancelled mid-wait.

## [1.1.37] - 2026-06-20

### Fixed

- **`rename_directory` now rejects a directory that lies outside every registered document root**, instead of renaming it. It was the only directory-mutating tool that never validated its target against the document roots: `move_directory` and `create_directory` both reject an out-of-root path with `PERMISSION_DENIED`, but `rename_directory` only checked that the path existed and was a directory, then renamed it unconditionally (the document queries simply returned nothing for an out-of-root path). It now applies the same within-root guard as its siblings, so the directory-operation scope boundary is enforced consistently.

## [1.1.36] - 2026-06-20

### Fixed

- **A file edited to have the same content as another registered document no longer re-extracts on every scan forever.** The scanner detects a modification as a content-hash change and re-marks the document modified and re-enqueues it for extraction. But when the new content's hash already belongs to another document, `DocumentStore.update` silently drops the hash write (the `content_hash` unique constraint), so the stored hash never advances and every subsequent scan re-detected it as modified and re-extracted and re-embedded it indefinitely (a perpetual cost on the background scan). The scanner now detects that the new content already belongs to another document and skips the modification handling for the duplicate, so the loop no longer occurs (the content remains searchable via the file it duplicates).

## [1.1.35] - 2026-06-20

### Changed

- Bump vector-core to v1.2.11 (atomic `index_fact` re-indexing in the shared facts indexer).

## [1.1.34] - 2026-06-20

### Fixed

- **`get_processing_status` and `wait_for_document` no longer report a stale result after a document is re-queued.** The processor caches each document's terminal result in memory, and both status calls consult that cache first. Re-enqueuing a document (for example a modified file picked up by a rescan) reset its database status to queued but never cleared the cached result, so until the worker finished re-processing, `get_processing_status` kept returning the previous run's `completed`/`failed` status (with the old timestamp) and `wait_for_document` returned the previous `ProcessingResult` immediately instead of waiting. Enqueuing now drops the cached terminal result (and any stale cancellation) so both calls reflect the new run.

## [1.1.33] - 2026-06-20

### Fixed

- **Re-registering an already-indexed document at a new path now syncs that path into the search index.** When the same content (same hash) is registered again under a different path, `register_document` updates the registry path but previously returned without touching the vector index, so the Qdrant payloads kept the old path. Search results then reported the old, now nonexistent path while `get_document` and `list_documents` reported the new one, and nothing reconciled the two (the document-id-keyed point operations never rewrite the path payload, and manually registered documents are not covered by the scanner's relocation reconciliation). `register_document` now updates the path in the index on the already-registered branch when the path changed, mirroring `move_file`.

## [1.1.32] - 2026-06-20

### Changed

- Bump vector-core to v1.2.10 (fixes a `find_connections` duplicate-entity bug in the shared facts graph).

## [1.1.31] - 2026-06-20

### Fixed

- **`keyword_search` no longer silently drops matching documents when the matches are concentrated in content-heavy files.** Keyword search matches points (each document is indexed as a summary point plus one point per chunk, all carrying the content), then deduplicates by document. It fetched a single over-sized scroll page (twice the requested limit) and discarded the continuation cursor, so when a few long documents contributed many matching chunk points, that page was exhausted before the requested number of distinct documents had been collected, and the remaining matching documents were never returned. For example, a search limited to 100 documents over 150 matching documents that each contribute two or more matching points returned only about 66. The tool now paginates through the scroll cursor, accumulating distinct documents until the limit is reached or the matches are exhausted, with a bound on the total points scanned to protect memory and latency.

## [1.1.30] - 2026-06-20

### Fixed

- **Concurrent `wait_for` calls on the same document no longer let one waiter's timeout orphan the others.** Concurrent waiters share a single event per document (by design). A waiter that timed out unconditionally removed that shared entry, so when the document later finished, the worker's completion signal found no entry and never set the event; any other waiter still blocked on it slept until its own (often much longer) timeout and then returned `None`, a spurious timeout for a document that had actually completed (for `move_file` and the directory move/rename tools, that surfaced as a false `TIMEOUT` error). Waiters are now reference-counted, so the shared event is removed only when the last waiter leaves, and the timeout path re-checks the completed cache before giving up so a late waiter recovers a result that finished during its wait. The worker now only signals completion and lets the last waiter clean up the event.

## [1.1.29] - 2026-06-20

### Fixed

- **A vision OCR response with null or absent message content is now handled as an empty page instead of an internal error.** An OpenAI-compatible chat-completions response can legitimately return `"content": null` (a blank or empty generation, common for a blank scanned page). `VisionOCRClient.ocr_image` read the content with no guard and the `: str` annotation was not enforced, so a null value reached `len(content)` in the debug log and raised `TypeError`, which the page handler then reported as a hard OCR failure with a confusing internal message (`object of type 'NoneType' has no len()`). The content is now coerced to an empty string, so a null or blank page contributes empty text cleanly rather than being mislabeled as a failure. `_merge_pages` is also null-safe as defense in depth. (No document-wide crash occurred, because the accidental `TypeError` was caught per page; this makes the handling intentional and the result correct for a blank page.)

## [1.1.28] - 2026-06-20

### Changed

- Bumped `vector-core` to `v1.2.9`. This improves fuzzy query-token matching: vector-core no longer caps fuzzy match candidates before scoring, so a typo or rare token in a document search reliably finds its closest vocabulary term instead of occasionally missing it on a large vocabulary (`vectorize_query`, which the search path uses, has fuzzy on by default). v1.2.9 also guards against an unscoped fact-source status reset and corrects a latent query field-prefix parser, neither of which mcp-docs exercises.

## [1.1.27] - 2026-06-20

### Fixed

- **A document whose extracted text is empty no longer sends an empty string to the embedding service or stores an empty-content chunk point.** When extraction produced empty text (for example an all-blank CSV, a no-cell notebook, or any non-PDF extractor that returned an empty string), the chunker emitted a single chunk with empty content. The indexer then built its embedding batch as `[summary, ""]` and posted the empty string to the embeddings endpoint, and stored a meaningless empty-content chunk point. The chunker now returns no chunks for empty or whitespace-only text, and the indexer drops empty or whitespace-only chunks before embedding, so such a document is indexed with only its summary point (which keeps it searchable by filename and metadata) and never embeds an empty string.

## [1.1.26] - 2026-06-20

### Fixed

- **`list_documents` now lists every valid `extraction_status` in its invalid-value error, including `cancelled`.** The error message hardcoded the valid values and was never updated when the `cancelled` status was added, so a user who passed an invalid status was told the valid set was `queued, processing, extracted, failed, indexed`, omitting `cancelled`. The message (and the sibling `status` message) is now derived from the enum, so it cannot drift as statuses change. The `cancelled` value itself was already accepted as a filter; only the help text was incomplete.

### Changed

- Corrected stale documentation. Several tool docstrings claimed `limit` had a `max 100`, but the real cap is effectively unlimited (`validate_limit` allows up to 100000); those docstrings now state only the default. The README attributed CSV extraction to MarkItDown, but since v1.1.11 CSV is extracted with the Python standard-library `csv` module and an encoding fallback (utf-8-sig, utf-8, cp1252, latin-1); the README now describes the real mechanism. No behavior change.

## [1.1.25] - 2026-06-20

### Fixed

- **`find_similar_documents` now returns an empty list for an indexed document that has no similar neighbors, instead of reporting it as not found.** The tool treated any empty result from the search engine as "Document not found in index", but `find_similar` returns an empty list in several distinct cases, including the normal one where the document is indexed but no other document is similar to it (for example a single-document collection, where the only candidate is the document itself and is excluded). Callers received a `NOT_FOUND` error for a document that is plainly present and searchable. `find_similar` now raises `DocumentNotFoundError` only when the source document is genuinely absent from the index, and the tool maps that to `NOT_FOUND` while passing a real empty result through as an empty list. A document that is indexed but has no comparable dense vector still returns an empty list rather than an error.

## [1.1.24] - 2026-06-20

### Fixed

- **`move_file` now keeps a renamed document's stored filename in sync, in both the registry and the search index.** `move_file` lets the destination have a different basename than the source (a move and a rename in one call), but it only updated the document's `path`, never its `filename`. The `filename` is a separately stored field, set once at registration from the original basename and not derived from the path, so after a rename-move the registry and every indexed point kept the old basename. As a result `get_document`, `list_documents`, and search results reported the previous name, and `keyword_search` with `search_filename=True` matched the old name and missed the file's real on-disk name; a later full reindex re-baked the stale name, making the drift stick. `DocumentStore.update` now accepts a `filename` argument, `move_file` passes the new basename when the name changes, and a new `update_document_filename_in_index` refreshes the `filename` payload on every point and regenerates the document summary point (which embeds the filename in its searchable text). A pure relocation that keeps the same basename is unaffected.

## [1.1.23] - 2026-06-20

### Fixed

- **A scanned PDF whose OCR fails on every page is no longer indexed with `[OCR failed for page N]` placeholder text.** When the vision OCR fallback ran and every page failed (endpoint outage, connection error, circuit breaker), `ocr_page` returned a `[OCR failed for page N]` placeholder per page, `_merge_pages` stitched these into the result text, and `word_count` counted the placeholder words. `_extract_pdf` then accepted the OCR result whenever its `word_count` exceeded the thin markitdown result, with no check of the `ocr_failed_pages` metadata it had recorded, so a document whose real text was empty or thin got indexed with a body made entirely of placeholders, and `_extract_with_cache` cached that result, poisoning future extractions until the file's mtime changed. `_extract_pdf` now discards an OCR result whose every page failed, returning the markitdown text if any was extracted and otherwise raising `ExtractionError` so the document is treated as unextractable rather than indexed as placeholders, and `_extract_with_cache` skips caching a fully-failed result. Detection keys off the recorded `ocr_failed_pages` metadata rather than the placeholder string, and partially-failed results (some pages succeeded) are unaffected. A fully-failed result already present in the cache (for example written before this fix) is now ignored on read and re-extracted, so OCR is retried rather than the stale placeholders being served indefinitely.

## [1.1.22] - 2026-06-20

### Fixed

- **`scan_root` now honors a document root's `recursive=False` setting instead of always walking subdirectories.** A root's `recursive` flag was accepted by `add_document_root`, persisted, and read back into the `DocumentRoot` model, but the scan never consulted it. The descend decision in the file walk checked the scanner instance attribute `self.recursive`, which is set once at construction, and the production scanner is a process-wide singleton built with the default `recursive=True`. As a result every root, including ones added with `recursive=False`, was scanned recursively, and subdirectory files were registered, queued, extracted, and indexed against the user's intent. The walk now descends only when both the scanner instance and the root permit recursion, so a root added with `recursive=False` is no longer walked recursively by the production scanner, while a scanner explicitly constructed with `recursive=False` still scans non-recursively as before.

## [1.1.21] - 2026-06-19

### Fixed

- **`move_file`, `rename_directory`, and `move_directory` no longer refuse to move a document whose extraction permanently failed or was cancelled.** The move and rename tools wait for processing to finish before touching the file, but they gated on `wait_for_documents`, which only reports success when every document reaches `COMPLETED`. A document in a terminal `FAILED` or `CANCELLED` state never becomes `COMPLETED`, so the operation returned `TIMEOUT` ("Document processing did not complete within timeout") and the file could never be moved or renamed, even though nothing was processing it and no timeout had actually elapsed. For example, a directory holding a DRM-protected or otherwise unextractable file became permanently un-movable. The tools now pass `require_completed=False`, so any terminal state (completed, failed, or cancelled) lets the operation proceed; a document genuinely still queued or processing still blocks until it finishes or the wait times out.

## [1.1.20] - 2026-06-19

### Changed

- Bumped `vector-core` to `v1.2.8`. Pure dependency hygiene: v1.2.8 fixes `SparseVectorizer.extend_vocab` IDF recomputation and the `limit=0` semantics of two library list methods, plus two docstring corrections. mcp-docs does not exercise any of these paths (it never passes `limit=0` to the glossary store, and does not use the standalone `SparseVectorizer`), so no behavior of this server changes. This keeps the pin current with the shared library.

## [1.1.19] - 2026-06-19

### Fixed

- **`query_by_path_prefix` now matches the directory boundary exactly, so directory operations no longer over-match sibling directories.** The query used a bare SQL `LIKE` pattern, but SQLite `LIKE` treats `_` and `%` as wildcards and is case-insensitive for ASCII, so a query for a directory like `my_docs/` also matched documents under siblings such as `myXdocs/` (the `_` matched `X`) or `My_Docs/` (case). That drove three directory tools wrong on common directory names: `delete_directory` reported "contains N registered documents" and refused to delete an empty directory whose name collided with a populated sibling, and `rename_directory`/`move_directory` gathered unrelated documents to wait on (up to a 120s timeout). The query now uses the same anchored, case-sensitive `SUBSTR` boundary match already used by `update_paths_batch` and `update_document_roots_batch`, so it returns only documents strictly under the requested directory. The path rewrite itself was already anchored, so no stored paths were affected.

## [1.1.18] - 2026-06-15

### Fixed

- **`update_document_tags` now updates the search index, so tag filters and search results no longer go stale after a tag change.** The tool wrote the new tags to the document registry but never updated the vector index. Each point carries a `tags` payload used to filter searches (`search_documents(tags=...)`) and to report a result's tags, and the document summary point additionally embeds the tags in its searchable content. After a tag change both the filter metadata and the indexed content stayed stale, so searches would still match the old tags, miss the new ones, and show the stale set until a full reindex. The tool now synchronizes the change through a new `DocumentIndexer.update_document_tags_in_index`, which updates the `tags` payload on every one of the document's points and, when the document is indexed, regenerates the summary point so its content and vectors reflect the new tags. The synchronization is metadata-only (it does not need the source file) and best-effort, so a transient backend error does not block the registry update.

## [1.1.17] - 2026-06-14

### Fixed

- **`wait_for_document` now returns immediately for a document that already finished, instead of blocking until the timeout.** `DocumentProcessor.wait_for` only consulted the in-memory completed cache, which does not survive a restart. A document that was extracted, indexed, failed, or cancelled in a previous session was therefore not cached, so `wait_for` created a wait event and blocked for the full timeout (300 seconds by default) waiting for a worker event that would never fire, then reported a timeout for a document that was actually done. It now also checks the persisted extraction status and resolves a terminal document (`extracted`/`indexed` as completed, `failed`, or `cancelled`) from the database right away; queued and processing documents still wait as before. The extraction-to-processing status mapping is now shared between `wait_for` and `get_processing_status` so the two cannot drift.

## [1.1.16] - 2026-06-14

### Fixed

- **`cancel_processing` no longer marks documents as failed, and no longer clobbers documents that are not actually queued.** `DocumentProcessor.cancel()` refused only documents that were currently being processed; for anything else it unconditionally set `extraction_status=failed`. Two problems followed: a document that was already extracted or indexed (so not in progress) had its good status overwritten with `failed`, and because startup recovery re-enqueues failed documents, a cancelled document was reprocessed on the next restart, defeating the cancellation and misreporting it as an extraction error. Cancellation is now guarded to act only on documents that are still `queued`, returns a conflict for anything already processing, complete, failed, or cancelled, and records a dedicated `cancelled` extraction status, which recovery does not re-enqueue. A `cancelled` value was added to the `ExtractionStatus` enum and is surfaced by `get_processing_status`. Documents cancelled by a previous version (stored as `failed`) are migrated to `cancelled` during startup recovery so they are no longer re-enqueued.

## [1.1.15] - 2026-06-14

### Fixed

- **`index_all_documents` now indexes the entire extracted corpus instead of only the 50 most recently touched documents.** `DocumentIndexer.index_all()` enumerated documents with `DocumentStore.query()`, whose default `limit` is 50, so any backlog of more than 50 extracted-but-unindexed documents was silently truncated and most documents never entered the search index. The background indexing pass that runs at startup goes through the same code path and hit the same cap. Indexing now streams the full corpus through a filtered form of `DocumentStore.iter_all(extraction_status=...)`, which applies no row limit, skips an individual unreadable row rather than aborting, and lets a systemic database error propagate instead of masquerading as an empty corpus. This is the document-side counterpart of the facts fix shipped in vector-core v1.2.6.

## [1.1.14] - 2026-06-14

### Fixed

- **`move_directory` now validates that both the source and destination are within a registered document root**, matching `move_file`, `rename_directory`, and `create_directory`. Previously it would move any directory on the filesystem and rewrite document paths even when the paths were outside every document root; when the destination fell outside all roots, the moved documents kept a `document_root` that no longer contained them, leaving the registry inconsistent. Out-of-root source or destination paths are now rejected with a `PERMISSION_DENIED` error before anything is moved.

## [1.1.13] - 2026-06-14

### Fixed

- **Removing a document root with `delete_documents=True` no longer leaves the deleted documents' vectors orphaned in the search index.** `remove_document_root` deleted each document's registry row but never removed its points from Qdrant or marked its fact sources deleted, so those vectors stayed searchable while pointing at documents that no longer existed. Document deletion is now centralized in a shared helper used by both `delete_document` and `remove_document_root`, so removing a root cleans up vector-index points and fact-source links the same way single-document deletion does. The response also reports `sources_marked_deleted`.

## [1.1.12] - 2026-06-14

### Fixed

- **A directory scan that does not cover the whole tree no longer marks unvisited documents as deleted or purges their vectors from the search index.** `scan_root` reconciles deletions by treating any registered document it did not encounter during the filesystem walk as removed from disk. When the walk did not reach every file — because it was truncated at `MAX_FILES_PER_ROOT`, an error aborted traversal, or a subdirectory had become unreadable (`pathlib`'s `rglob`/`glob` silently omit the children of a directory they cannot list rather than raising) — the set of seen paths was incomplete, so documents that were simply never reached were wrongly flagged `DELETED` and had their Qdrant points removed, losing index data for files that still exist on disk. Scanning now uses `os.walk` with an error callback so directory-listing failures are detected instead of silently swallowed, tracks whether the walk completed via a new `complete` boolean on the scan result, and runs deletion reconciliation only when the scan completed. An incomplete scan performs no deletions and reports the condition via `complete` and an explanatory entry in `errors`.

## [1.1.11] - 2026-06-14

### Fixed

- **CSV files with any non-ASCII content (e.g. accented merchant names in a financial export) no longer fail extraction.** `extract_csv` delegated to markitdown's CSV converter, which decodes with the locale default encoding — ASCII under the MCP server's environment — and raised `UnicodeDecodeError`, leaving such CSVs perpetually stuck in `processing`/`failed` and absent from search. CSV extraction now reads with an encoding fallback (`utf-8-sig` → `utf-8` → `latin-1` → `cp1252`, then a lossy UTF-8 last resort) and renders the markdown table directly via the `csv` module, so quoted fields, embedded commas/newlines, and pipe characters are handled correctly regardless of file encoding or locale. `extract_rtf` now shares the same encoding-fallback helper, and a UTF-8 BOM is stripped rather than left as a stray character in the first cell.

## [1.1.10] - 2026-06-14

### Changed

- Bumped the shared `vector-core` library to v1.2.7 (FactStore: case-insensitive `query()`/`list_summaries()` type filters + rejection of inverted `valid_from`/`valid_to` ranges). mcp-docs exposes no fact tools (facts live in mcp-notes), so no behavior of this server changes; this keeps the pin current with the shared library.

## [1.1.9] - 2026-06-13

### Changed

- Bumped the shared `vector-core` library to v1.2.6. v1.2.6 fixes `FactIndexer.index_all()`/`_train_vocabulary()` to index the complete fact corpus instead of the 50 most-recently-modified facts and to register the sparse vocabulary from all facts. mcp-docs exposes no fact tools (facts live in mcp-notes; docs uses the glossary helper and document store), so no behavior of this server changes; this keeps the pin current with the shared library.

## [1.1.8] - 2026-06-12

### Changed

- Bump vector-core to v1.2.5 (case-insensitive `find_connections` type filters; symmetric `get_metadata` string round-trip — neither path is used by mcp-docs).

## [1.1.7] - 2026-06-12

### Fixed

- `rename_directory` and `move_directory` no longer corrupt the recorded paths of documents in *sibling* directories that share a name prefix. The batch path update matched with an unanchored, unescaped SQL `LIKE`, so renaming `/data/docs` also rewrote paths under `/data/docs2`, `_` in a directory name acted as a single-character wildcard (renaming `/data/my_dir` rewrote `/data/myxdir`), and — because SQLite `LIKE` is case-insensitive for ASCII — case-only siblings like `/data/Docs` were rewritten too. Matching is now an exact, case-sensitive prefix comparison anchored at the directory boundary, in both the SQLite store (paths and document roots) and the Qdrant index path updater.
- `search_documents(tags=...)` now normalizes tag filters (lowercase, strip) to match how tags are stored. Previously a wrong-case tag like `"Finance"` silently returned no results from search while the same filter worked in `list_documents`, whose SQL path already normalized.
- A stale `extraction_error` no longer survives successful re-extraction. The re-queue path's explicit `extraction_error=None` was silently ignored because `DocumentStore.update()` used `None` as its "not provided" sentinel; the parameter now uses an explicit unset sentinel so `None` clears the stored error, and the successful-extraction path clears it as well.

## [1.1.6] - 2026-06-12

### Changed

- **Bumped `vector-core` to `v1.2.4`.** Pure dependency hygiene: v1.2.4 makes `FactStore.create()`/`update()` raise `ValueError` on blank subject/predicate/object/type fields and out-of-range confidence values before any database access. mcp-docs exposes no fact tools — facts live in mcp-notes; docs uses the glossary helper and document store — so no behavior of this server changes. This keeps the pin current with the shared library.

## [1.1.5] - 2026-06-12

### Fixed

- **Case-only term renames and renaming a term to one of the entry's own aliases now work in `update_glossary_entry`.** Bumped `vector-core` to `v1.2.3`, which fixes the term-uniqueness check in `GlossaryStore.update()` to exclude the entry being updated. Previously the check matched the entry's own rows, so renaming a term to a different casing of itself (e.g. `"USAF"` → `"Usaf"`) or promoting one of the entry's own aliases to be the term raised a spurious `TermExistsError`. Since `update_glossary_entry` delegates term renames to the store, both kinds of rename were impossible through the docs MCP tools; they now succeed as expected.

## [1.1.4] - 2026-06-12

### Fixed

- **`update_glossary_entry` can no longer destroy an entry's aliases when a new alias collides with another entry.** Bumped `vector-core` to `v1.2.2`, which makes `GlossaryStore.create()`/`update()` validate aliases — cross-entry collisions and case-normalized intra-list duplicates — *before* any row is written, raising `TermExistsError` with the store left fully unchanged (plus a rollback-on-error backstop). This matters for mcp-docs because the glossary tools preflight blank and intra-list-duplicate aliases themselves but rely on the store to catch cross-entry collisions: before this bump, an `update_glossary_entry` call whose new alias collided with *another* entry's term or alias returned a clean "duplicate" error while a partial mutation — the target entry's aliases already deleted — could still be committed later on the long-lived connection. That reachable data-loss path is now closed; the duplicate error genuinely means nothing changed.

## [1.1.3] - 2026-06-11

### Fixed

- **`update_glossary_entry` still accepts `domain: ""` to clear the domain.** vector-core v1.2.1 now rejects blank `domain` values in the shared glossary helper, which would have broken this tool's documented empty-string clear convention; the wrapper now translates a blank `domain` to `None` (the helper's clear value) before delegating. Covered by regression tests.

### Changed

- Bumped the `vector-core` dependency to `v1.2.1`. This is a fix release in the shared library; the change most relevant to mcp-docs is per-batch progress callbacks in `embed_all`, so indexing progress is reported as each batch completes rather than only at the end. The remaining fixes (FactStore batch-read ordering, glossary `entry_hash` staleness on alias updates, and blank/duplicate-input validation in the shared glossary tool helper) are inherited shared-library hygiene.

## [1.1.2] - 2026-05-31

### Fixed

- **`doc_type` filter now fails fast on an invalid value instead of silently matching nothing.** In `list_documents`, `search_documents`, and `keyword_search`, a typo'd or wrong-case `doc_type` (e.g. `"pyhton"`, `"PDF"`) was passed straight to the SQL/Qdrant filter and quietly returned an empty result — indistinguishable from "no documents of this type." The value is now validated against the known document types (returning a clear `INVALID_INPUT` error listing the valid values) and normalized to its canonical lowercase form, so a correct-but-wrong-case type such as `"PDF"` now matches as expected. This mirrors the existing `status`/`extraction_status` validation in `list_documents`.
- **`index_document` returns a structured error response when a document isn't ready to index.** It previously returned a bare `{"error": ...}` dict with no `error_code`, so callers using `is_error_response()` treated the failure as success; it now returns a proper `CONFLICT` error like every other failure branch.

### Changed

- `keyword_search`'s `doc_type` filter now uses `MatchValue` (matching the search engine) instead of a raw dict, for type-correct Qdrant filtering.

## [1.1.1] - 2026-05-30

### Fixed

- **`keyword_search` no longer crashes on invalid input.** Both validation guards referenced `ErrorCode.VALIDATION_ERROR`, which does not exist on vector-core's `ErrorCode` enum, so an empty keyword (or disabling both `search_filename` and `search_content`) raised `AttributeError` instead of returning the intended structured error. They now use `ErrorCode.VALIDATION_FAILED`, and the "at least one search field" guard runs before the search engine is initialized so it can never be masked by a service error. Covered by regression tests.
- **Jupyter code-fence language is now inferred from the kernel name.** `.ipynb` notebooks whose metadata has only `kernelspec.name` (e.g. `"python3"`) — a very common shape with no `language_info` and no `kernelspec.language` — previously produced untagged code fences. The extractor now falls back to the leading alphabetic run of the kernel name, so `python3`, `python3.11`, and `julia-1.9` tag fences as `python`/`python`/`julia`.

### Changed

- Bumped the `vector-core` dependency to `v1.2.0`.

### Documentation

- Documented Jupyter notebook (`.ipynb`) support in the README (features list and Supported Formats table) — it shipped in v1.1.0 but was previously undocumented.

## [1.1.0] - 2026-05-30

### Added

- **Jupyter notebook (`.ipynb`) support.** Notebooks are now a recognized document type: they are discovered during scanning, and a dedicated extractor parses the notebook JSON into searchable text — Markdown cells are kept as prose and code cells as fenced code blocks tagged with the notebook's language (from `language_info`/`kernelspec`). Cell outputs and raw cells are skipped (outputs are frequently large and non-textual), and the document title is taken from the first level-1 Markdown heading. Malformed notebooks raise a normal extraction error and are marked failed like any other unprocessable document.

## [1.0.4] - 2026-05-30

### Changed

- Bumped the `vector-core` dependency to `v1.1.0`, which adds nested ignore-file support to `FileDiscovery`.

## [1.0.3] - 2026-05-27

### Fixed

- Aligned the runtime package `__version__` constant, project metadata, lockfile package entry, and version regression test.
- Bumped the `vector-core` dependency to `v1.0.5`, where `vector_core.__version__` matches package metadata.

## [1.0.2] - 2026-05-25

### Changed

- Bumped `vector-core` dependency to the reachable `v1.0.4` tag, aligning with corrected Vector Core release metadata.

## [1.0.1] - 2026-05-23

### Changed

- Tagged the first reproducible consumer release after pinning `vector-core` to `v1.0.3`.

## [1.0.0] - 2026-03-20

Initial public release.

### Features

- **36 MCP tools** for document management, search, indexing, glossary, and filesystem operations
- **Multi-format extraction**: PDF, DOCX, PPTX, XLSX, HTML, Markdown, RTF, CSV, EPUB, XML, and plain text
- **Automatic OCR fallback** via vision model API for scanned/image-based PDFs when text extraction yields insufficient content (pdf2image + Pillow)
- **Hybrid vector search** with dense embeddings + TF-IDF sparse vectors (RRF fusion)
- **Document root management** for organizing and scanning document collections
- **Background processing queue** with bounded size and progress tracking
- **Hash-based document verification** for integrity checking
- **Glossary system** for domain-specific term definitions with vector-indexed search
- **Incremental indexing** — only processes new or modified documents
- **Circuit breaker** on OCR client to prevent cascading failures
- **Thread-safe SQLite** with WAL mode and per-thread connections
