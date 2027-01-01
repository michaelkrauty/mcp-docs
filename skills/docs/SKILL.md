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
docs show report.pdf --from 0                # its text, 8,000 characters at a time
docs show ID --page 2 --out p.jpg            # without --out, prints where it is
docs add a.pdf b.pdf -t finance              # retries failed files, adds tags to known ones
docs tag ID TAG...                           # replaces all tags; or --clear
docs rm ID...                                # keeps the files
docs root add DIR
docs root scan --all                         # picks up edits, moves
docs root rm DIR --delete-documents --apply  # only a preview without --apply
docs index ID...                             # or --all; repairs what `status` lists as unindexed
docs repair-vocabulary                       # preview; --apply recounts stored terms without OCR
docs status
```

- Name a document by ID or file path. Only registered files are searchable: `add` or `root add` first.
- For local text files you plan to read, `docs QUERY --files -n 3` skips excerpts. If you already know the file and phrase, use `rg` directly.
- Results show excerpts of up to 800 characters. `--full` prints whole passages, which can be huge.
- A passage from a PDF has a `page_number`, if known. `docs show ID --page N` saves an image of that page and prints its path.
- To read the text around a hit, run `docs show ID --from CHAR` with a number somewhat below its `char_start`. Continue at `char_end` while `truncated` is true.
- `--json` prints one JSON value. Check `results`, `truncated` and `notes`, including keyword-only fallback when embeddings are unavailable.
- `incomplete` from `index` or `root scan` means that the files it names failed. The others are done.
- The next scan of a root adds a file again that you `rm`. To keep it away, move it out of the root, or add a pattern for it to `scan_exclude` in `config.toml`.
- `docs -- status` searches for a command name.
- `add`, `root add` and `root scan` wait for their files. `--no-wait` only queues; the next MCP server to start processes them.
- Images need a multimodal embedding profile (see README). More options: `docs <cmd> --help`.
