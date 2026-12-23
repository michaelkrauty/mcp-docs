---
name: docs
description: Search and manage registered documents, scan directories, inspect processing, verify hashes, and maintain a glossary using the docs CLI.
---

# docs

Search by meaning with `docs`, or by whole words and phrases with `docs grep`. Both search the configured index, not arbitrary files on disk. Register a file or scan a directory first.

```bash
docs doc add report.pdf --tag finance
docs root add ./reports --name reports
docs root scan --all
docs "tax return" -t pdf --tag finance -n 5
docs search estimated payments --no-chunks --files
docs search "diagram" --modality visual
docs search "sunset" --image photo.png --modality all
docs --image photo.png
docs grep annual report --name-only
docs similar DOC_ID -n 5
docs chunks DOC_ID
docs status
```

Queries can be unquoted. To search for a command name, use `docs -- status`. Repeat `--tag` to require all tags. `--no-chunks` keeps one result per document. `--files` prints matching paths only. `grep` ignores case and accepts `--name-only` or `--content-only`.

## Manage documents

```bash
docs doc ls [-t TYPE] [--tag TAG] [--status STATUS] [--extraction-status STATE] [--root PATH]
docs doc show DOC_ID                 # or: docs doc show --hash SHA256
docs doc page-image DOC_ID --page 1 --out page.png
docs doc tag DOC_ID TAG ...          # replace tags
docs doc rm DOC_ID                   # unregister, keep original file
docs root ls
docs root show PATH
docs root add PATH [--no-recursive] [--no-scan]
docs root scan PATH                  # or: docs root scan --all
docs root rm PATH [--delete-documents]
docs queue ls
docs queue status DOC_ID
docs queue wait DOC_ID [--timeout SECONDS]
docs queue cancel DOC_ID
docs index DOC_ID                    # reindex an extracted document
docs index --all [--force]
docs index --all --visuals [--force]
docs index DOC_ID --visuals [--force]
docs fs mv SOURCE DESTINATION
docs fs mkdir PATH [--parents]
docs fs rename PATH NEW_NAME
docs fs rmdir PATH [--recursive]
```

`doc add`, `root add` and `root scan` wait for their own new or changed documents. Use `--no-wait` to leave work queued in SQLite for the next server processor startup. No CLI command drains an existing backlog. `queue wait` watches persisted state; it does not start a worker. Filesystem commands operate within registered roots. `rmdir` only removes empty directories.

## Visual search

Register standalone PNG, JPEG or WebP images like other documents. Visual indexing and search require an image-capable vector-core embedding profile and the `media` extra; PDF page rendering also requires the `ocr` extra and Poppler. OCR requires a separate configured vision endpoint. `--modality` selects `text` (default), `visual`, or `all` (fused rankings). With `--image`, the text query is optional and serves as a caption; the image searches visuals by default, or both modalities with `--modality all`.

`DOCS_VISUAL_PAGES` selects PDF pages: `off`, `auto` (default, scanned, text-thin or image-bearing PDFs), or `all`. `DOCS_VISUAL_MAX_PAGES` limits leading pages (default 20; 0 disables PDF visuals), and `DOCS_VISUAL_DPI` controls rendering (default 110, range 50 to 300). `DOCS_SCANNED_PDF_MODE` chooses `ocr`, `visual`, or `both` (default). The PDF page policy does not apply to standalone images.

`docs doc page-image` uses 1-based pages and writes image bytes only with `--out`; standalone images have one page. It serves indexed images when available and otherwise renders the source. `docs status` includes visual counts. MCP clients can use `search_documents`, `index_document_visuals`, and `get_document_page_image`.

## Glossary and hashes

```bash
docs gloss ls [--domain NAME]
docs gloss lookup TERM
docs gloss search QUERY
docs gloss add TERM EXPANSION DEFINITION [--domain NAME] [--alias ALIAS]...
docs gloss update TERM_OR_ID [--term TERM] [--expansion TEXT] [--definition TEXT]
docs gloss update TERM_OR_ID --clear-domain --clear-aliases
docs gloss rm TERM_OR_ID
docs hash lookup SHA256
docs hash verify SHA256 ... [--no-file]
```

## Output and configuration

- `--json` prints one JSON value (an array for lists, including `[]` for no hits). Progress goes to stderr. `-q` suppresses progress; `-v` and `-vv` enable diagnostic logs. Global options work before or after commands.
- Exit codes: `0` success, `1` runtime failure, `2` invalid usage or input, `130` interrupted. Failures leave stdout empty.
- `--collection NAME` selects a vector collection for this invocation, not a separate SQLite registry. Otherwise set `VECTOR_COLLECTION_NAME` or `collection_name` in `$XDG_CONFIG_HOME/mcp-docs/config.toml` (default `~/.config/mcp-docs/config.toml`). Environment variables override file settings. `DOCS_CONFIG` selects another file; an empty value disables it.
- `docs mcp` starts the stdio server. `docs skill --path` prints the location of this guide.
