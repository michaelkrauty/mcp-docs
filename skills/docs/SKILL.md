---
name: docs
description: Search registered documents, PDFs and images by meaning, keyword or image, and manage the index with the docs CLI.
---

```bash
docs "tax return" -t finance -T pdf -n 5     # by meaning; -t tag, -T type
docs "diagram" --modality visual             # or all
docs --image photo.png                       # by image
docs --similar report.pdf
docs grep annual report --name-only          # exact phrase
docs ls -t finance --files                   # paths only
docs show report.pdf --chunks                # its text, 10 chunks at a time
docs show ID --page 2 --out p.jpg            # without --out, prints where it is
docs add a.pdf b.pdf -t finance              # retries failed files, too
docs tag ID TAG...                           # replaces all tags; or --clear
docs rm ID...                                # keeps the files
docs root add DIR
docs root scan --all                         # picks up edits, moves
docs root rm DIR --delete-documents --apply  # only a preview without --apply
docs index --all
docs repair-vocabulary                       # preview; --apply recounts stored terms without OCR
docs status
```

- Name a document by ID or file path. Only registered files are searchable: `add` or `root add` first.
- Results show excerpts of up to 800 characters. `--full` prints whole passages, which can be huge.
- `--json` prints one JSON value. Check `results`, `truncated` and `notes`, including keyword-only fallback when embeddings are unavailable.
- `incomplete` from `index` or `root scan` means that the files it names failed. The others are done.
- `docs -- status` searches for a command name.
- `add`, `root add` and `root scan` wait for their files. `--no-wait` only queues; the next MCP server to start processes them.
- Images need a multimodal embedding profile (see README). More options: `docs <cmd> --help`.
