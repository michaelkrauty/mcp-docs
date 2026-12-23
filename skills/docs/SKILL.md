---
name: docs
description: Search registered documents, PDFs and images by meaning, keyword or image, and manage the index with the docs CLI.
---

```bash
docs "tax return" -t pdf --tag finance -n 5   # by meaning
docs "diagram" --modality visual              # or all
docs --image photo.png                        # by image
docs --similar DOC_ID
docs grep annual report --name-only           # exact phrase
docs ls --tag finance
docs show DOC_ID --chunks                     # or --page 2 --out p.png
docs add report.pdf --tag finance
docs tag DOC_ID TAG...                        # replaces all tags
docs rm DOC_ID                                # keeps the file
docs root add DIR
docs root scan --all                          # picks up edits, moves
docs index --all
docs status
```

- Only registered files are searchable: `add` or `root add` first.
- `--json` prints one JSON value; `--files` prints paths only.
- `docs -- status` searches for a command name.
- `--no-wait` only queues; the next MCP server start processes it.
- Images need a multimodal embedding profile; `DOCS_VISUAL_*` sets which PDF pages are indexed (see README).
- More options: `docs <cmd> --help`.
