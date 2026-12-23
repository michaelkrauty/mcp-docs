"""Document search and management. Keep cold commands free of backend imports."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp_docs.cli_format import Printer
    from mcp_docs.ops._common import Deps

COMMANDS = frozenset("search grep ls show add tag rm root index status mcp skill".split())
_VALUE_OPTIONS = frozenset(
    "--collection -n --limit -t --type --tag --modality --image --similar".split()
)
_SHORT_USAGE = """\
usage: docs [search] [QUERY] [-n N] [-t TYPE] [--tag TAG] [--image PATH] [--json]
       docs --similar DOC_ID [-n N]
       docs COMMAND [options]
Run 'docs --help' for details.
"""


def _takes_value(arg: str) -> bool:
    # argparse accepts bundles like -qvn 5, but -qvn5 already has its value.
    return arg in _VALUE_OPTIONS or (
        arg.startswith("-") and arg[-1] in "nt" and all(c in "qv" for c in arg[1:-1])
    )


def route_argv(argv: Sequence[str]) -> list[str]:
    """Insert implicit search and gather intermixed query terms after options."""
    args = list(argv)
    command = "search"
    skip = False
    implicit = False
    for i, arg in enumerate(args):
        if skip:
            skip = False
        elif arg == "--":
            break
        elif arg.startswith("-") and arg != "-":
            if arg.split("=", 1)[0] in ("--image", "--similar"):
                implicit = True
            skip = _takes_value(arg)
        else:
            if arg in COMMANDS:
                if arg not in ("search", "grep"):
                    return args
                command = args.pop(i)
            break
    else:
        # These searches need no terms: `docs --image photo.png`, `docs --similar ID`.
        return ["search", *args] if implicit else args

    options = [command]
    terms: list[str] = []
    it = iter(args)
    for arg in it:
        if arg == "--":
            terms.extend(it)
            break
        if arg.startswith("-") and arg != "-":
            options.append(arg)
            if _takes_value(arg):
                value = next(it, None)
                if value is not None:
                    options.append(value)
        else:
            terms.append(arg)
    return [*options, "--", *terms] if terms else options


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _nonblank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("expected a non-empty value")
    return value


def _globals(parser: argparse.ArgumentParser, level: int) -> None:
    from mcp_docs import __version__

    # Never reset a flag from an outer parser. Counts need their own destination.
    parser.add_argument("--json", action="store_true", help="print one JSON value")
    parser.add_argument("-q", "--quiet", action="store_true", help="hide progress")
    parser.add_argument("--no-color", action="store_true", help="disable color")
    parser.add_argument("--collection", type=_nonblank, metavar="NAME", help="vector collection")
    parser.add_argument("--version", action="version", version=f"docs {__version__}")
    parser.add_argument(
        "-v", "--verbose", action="count", dest=f"verbose_{level}", help="log to stderr (-vv debug)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docs",
        description="Search and manage indexed documents.",
        allow_abbrev=False,
        epilog="Unrecognized command names start a search. Use 'docs -- status' to search "
        "for a command name. Run 'docs skill' for examples.",
    )
    _globals(parser, 0)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    def command(name: str, description: str, group: Any = commands) -> argparse.ArgumentParser:
        sub: argparse.ArgumentParser = group.add_parser(
            name,
            help=description,
            description=description,
            allow_abbrev=False,
            argument_default=argparse.SUPPRESS,
        )
        _globals(sub, 1 if group is commands else 2)
        return sub

    def limit(sub: argparse.ArgumentParser, default: int) -> None:
        sub.add_argument(
            "-n", "--limit", type=_positive, default=default, help=f"default {default}"
        )

    def filters(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("-t", "--type", dest="doc_type", metavar="TYPE", help="e.g. pdf or txt")

    def tags(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--tag", dest="tags", action="append", type=_nonblank, help="repeatable")

    def wait(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--no-wait", action="store_true", help="queue in SQLite and return")

    def doc_id(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("document_id", metavar="DOC_ID")

    for name, description, count in (
        ("search", "Search documents by meaning (default)", 10),
        ("grep", "Match a whole word or phrase, ignoring case", 100),
    ):
        sub = command(name, description)
        if name == "search":
            sub.add_argument("query", nargs="*", metavar="QUERY")
        else:
            sub.add_argument("query", nargs="+", metavar="KEYWORD")
        limit(sub, count)
        filters(sub)
        sub.add_argument("--files", action="store_true", help="print matching paths only")
        if name == "search":
            tags(sub)
            sub.add_argument("--no-chunks", action="store_true", help="one hit per document")
            sub.add_argument(
                "--modality",
                choices=("text", "visual", "all"),
                default="text",
                help="text (default), visual (page images) or all",
            )
            sub.add_argument("--image", metavar="PATH", help="search by a query image")
            sub.add_argument(
                "--similar",
                type=_nonblank,
                metavar="DOC_ID",
                help="find documents similar to this one, instead of a query",
            )
        else:
            scope = sub.add_mutually_exclusive_group()
            scope.add_argument("--name-only", action="store_true")
            scope.add_argument("--content-only", action="store_true")

    sub = command("ls", "List registered documents")
    limit(sub, 50)
    filters(sub)
    tags(sub)
    sub.add_argument("--status", help="active, modified, relocated or deleted")
    sub.add_argument("--extraction-status", help="e.g. queued, failed or indexed")
    sub.add_argument("--root", dest="document_root", metavar="PATH")
    sub = command("show", "Show a document, its indexed passages or a page image")
    target = sub.add_mutually_exclusive_group(required=True)
    target.add_argument("document_id", nargs="?", metavar="DOC_ID")
    target.add_argument("--hash", dest="content_hash", metavar="SHA256")
    view = sub.add_mutually_exclusive_group()
    view.add_argument("--chunks", action="store_true", help="include indexed passages")
    view.add_argument(
        "--page", type=_positive, metavar="N", help="PDF page image (1 for a standalone image)"
    )
    sub.add_argument("--out", type=_nonblank, metavar="PATH", help="write the --page image here")
    sub = command("add", "Register, extract and index a file")
    sub.add_argument("path")
    tags(sub)
    wait(sub)
    sub = command("tag", "Replace document tags")
    doc_id(sub)
    sub.add_argument("tags", nargs="*", metavar="TAG", type=_nonblank)
    doc_id(command("rm", "Unregister a document without deleting its file"))

    roots = command("root", "Manage document directories (default: ls)").add_subparsers(
        dest="action", metavar="ACTION"
    )
    command("ls", "List roots", roots)
    sub = command("add", "Register a directory and scan it", roots)
    sub.add_argument("path")
    sub.add_argument("--name")
    sub.add_argument("--no-recursive", action="store_true")
    sub.add_argument("--no-scan", action="store_true")
    wait(sub)
    sub = command("rm", "Unregister a directory", roots)
    sub.add_argument("path")
    sub.add_argument("--delete-documents", action="store_true", help="also unregister its files")
    sub = command("scan", "Scan one or all roots", roots)
    target = sub.add_mutually_exclusive_group(required=True)
    target.add_argument("path", nargs="?")
    target.add_argument("--all", action="store_true")
    wait(sub)

    sub = command("index", "Index one or all extracted documents")
    target = sub.add_mutually_exclusive_group(required=True)
    target.add_argument("document_id", nargs="?", metavar="DOC_ID")
    target.add_argument("--all", action="store_true")
    sub.add_argument(
        "--force", action="store_true", help="rebuild all documents (requires --all or --visuals)"
    )
    sub.add_argument("--visuals", action="store_true", help="embed page images and images")
    command("status", "Inspect embedding configuration and registry counts")
    command("mcp", "Start the MCP server on stdio")
    command("skill", "Print the bundled usage guide").add_argument("--path", action="store_true")
    return parser


async def _dispatch(args: argparse.Namespace, deps: Deps) -> Any:
    """Translate parsed arguments to transport-neutral operations."""
    from mcp_docs.ops import documents, indexing, roots, search
    from mcp_docs.ops._common import is_error

    opts = vars(args)
    match args.command:
        case "search":
            return await search.search_documents(
                query=" ".join(opts.get("query", [])),
                limit=args.limit,
                doc_type=opts.get("doc_type"),
                tags=opts.get("tags"),
                include_chunks=not opts.get("no_chunks"),
                modality=args.modality,
                image_path=opts.get("image"),
                similar_to=opts.get("similar"),
            )
        case "grep":
            return await search.keyword_search(
                keyword=" ".join(args.query),
                limit=args.limit,
                doc_type=opts.get("doc_type"),
                search_filename=not opts.get("content_only"),
                search_content=not opts.get("name_only"),
            )
        case "ls":
            return await documents.list_documents(
                tags=opts.get("tags"),
                status=opts.get("status"),
                extraction_status=opts.get("extraction_status"),
                doc_type=opts.get("doc_type"),
                document_root=opts.get("document_root"),
                limit=args.limit,
            )
        case "show":
            result = await documents.get_document(
                opts.get("document_id"),
                content_hash=opts.get("content_hash"),
                include_chunks=opts.get("chunks", False),
            )
            if "page" in opts and not is_error(result):
                return await _page_image(result["id"], args.page, opts.get("out"))
            return result
        case "add":
            return await documents.register_document(args.path, tags=opts.get("tags"), deps=deps)
        case "tag":
            return await documents.update_document_tags(args.document_id, opts.get("tags", []))
        case "rm":
            return await documents.delete_document(args.document_id)
        case "root":
            action = opts.get("action") or "ls"
            if action == "ls":
                return await roots.list_document_roots()
            if action == "add":
                return await roots.add_document_root(
                    args.path,
                    name=opts.get("name"),
                    recursive=not opts.get("no_recursive"),
                    auto_scan=not opts.get("no_scan"),
                    deps=deps,
                )
            if action == "rm":
                return await roots.remove_document_root(
                    args.path, delete_documents=opts.get("delete_documents", False)
                )
            if opts.get("all"):
                return await roots.scan_all_roots(deps=deps)
            return await roots.scan_document_root(args.path, deps=deps)
        case "index":
            return await indexing.index_documents(
                opts.get("document_id"),
                force=opts.get("force", False),
                visuals=opts.get("visuals", False),
            )
        case "status":
            return await indexing.get_status(deps=deps)
    raise ValueError(f"Unknown command: {args.command}")


async def _page_image(document_id: str, page: int, out: str | None) -> Any:
    """Fetch a page image; write its bytes to --out and never print them."""
    import base64

    from mcp_docs.ops._common import is_error
    from mcp_docs.ops.documents import get_document_page_image

    result = await get_document_page_image(document_id, page)
    if is_error(result):
        return result
    result = dict(result)
    data = base64.b64decode(result.pop("data_base64"), validate=True)
    if out:
        path = Path(out).expanduser()
        path.write_bytes(data)
        result["out"] = str(path)
    result["bytes"] = len(data)
    return result


class UsageError(Exception):
    """An operation rejected a CLI argument."""


def _check_result(result: Any) -> None:
    from mcp_docs.ops._common import is_error

    for row in result if isinstance(result, list) else [result]:
        if not isinstance(row, dict):
            continue
        if is_error(row):
            if row["error_code"] in {"invalid_input", "invalid_uuid", "validation_failed"}:
                raise UsageError(row["message"])
            raise RuntimeError(row["message"])
        if row.get("scan_error"):
            raise RuntimeError(row["scan_error"])
        errors = (row.get("scan_result") or row).get("errors")
        errors = errors or (row.get("visuals") or {}).get("errors")
        if errors:
            raise RuntimeError("\n".join(map(str, errors)))


async def _execute(args: argparse.Namespace, out: Printer) -> Any:
    from mcp_docs import singletons
    from mcp_docs.cli_processing import CliProcessor
    from mcp_docs.ops._common import Deps

    processor: CliProcessor | None = None

    async def get_processor() -> CliProcessor:
        nonlocal processor
        if processor is None:
            processor = CliProcessor(out)
        return processor

    try:
        result = await _dispatch(args, Deps(get_document_processor=get_processor))
        if processor is not None and processor.pending and not getattr(args, "no_wait", False):
            await processor.drain()
            if args.command == "add" and "id" in result:
                from mcp_docs.ops.documents import get_document

                result = await get_document(result["id"])
        _check_result(result)
        return result
    finally:
        try:
            await singletons.cleanup_async_resources()
        except BaseException:
            # Preserve the first cleanup failure even if closing SQLite also fails.
            from contextlib import suppress

            with suppress(Exception):
                singletons.cleanup_sync_resources()
            raise
        singletons.cleanup_sync_resources()


def read_skill() -> tuple[str, str]:
    from importlib.resources import files

    bundled = files("mcp_docs").joinpath("SKILL.md")
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8"), str(bundled)
    source = Path(__file__).resolve().parents[2] / "skills" / "docs" / "SKILL.md"
    return source.read_text(encoding="utf-8"), str(source)


def _configure_logging(verbose: int, quiet: bool) -> None:
    import logging

    if verbose:
        level = logging.DEBUG if verbose >= 2 else logging.INFO
    else:
        level = logging.ERROR if quiet else logging.WARNING
    logging.basicConfig(
        level=level, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s", force=True
    )


def _run_backend_command(args: argparse.Namespace) -> int:
    import asyncio
    from contextlib import redirect_stdout

    from mcp_docs.cli_format import Printer, use_color

    _configure_logging(args.verbose, args.quiet)
    out = Printer(
        fmt="json" if args.json else "text",
        quiet=args.quiet,
        color=use_color(args.no_color, sys.stdout),
        files_only=getattr(args, "files", False),
    )
    # Backend libraries may print their own diagnostics. Publish the result
    # only after the operation and all cleanup have succeeded.
    with redirect_stdout(sys.stderr):
        result = asyncio.run(_execute(args, out))
    out.result(result)
    return 0


def _run_mcp() -> int:
    try:
        from mcp_docs.server import main as server_main
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        raise UsageError(
            "the MCP server needs the 'mcp' package; install it with: pip install mcp"
        ) from exc
    server_main()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        sys.stderr.write(_SHORT_USAGE)
        return 2
    try:
        parser = build_parser()
        args = parser.parse_args(route_argv(raw))
        if args.command is None:
            sys.stderr.write(_SHORT_USAGE)
            return 2
        if hasattr(args, "out") and not hasattr(args, "page"):
            parser.error("--out requires --page")
        if (
            args.command == "search"
            and not " ".join(getattr(args, "query", [])).strip()
            and not getattr(args, "image", None)
            and not hasattr(args, "similar")
        ):
            parser.error("a QUERY, --image PATH or --similar DOC_ID is required")
        if args.command == "skill":
            from mcp_docs.cli_format import clean_text

            text, location = read_skill()
            value = clean_text(location if getattr(args, "path", False) else text)
            if args.json:
                import json

                print(json.dumps(value, ensure_ascii=False, allow_nan=False))
            else:
                sys.stdout.write(value if value.endswith("\n") else value + "\n")
            return 0
        args.verbose = sum(getattr(args, f"verbose_{level}", 0) or 0 for level in range(3))
        from mcp_docs.settings import collection_override

        token = collection_override.set(args.collection)
        try:
            return _run_mcp() if args.command == "mcp" else _run_backend_command(args)
        finally:
            collection_override.reset(token)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        from mcp_docs.cli_format import clean_text

        sys.stderr.write(clean_text(f"{exc.code}\n"))
        return 1
    except KeyboardInterrupt:
        sys.stderr.write("docs: interrupted\n")
        return 130
    except Exception as exc:
        from mcp_docs.cli_format import clean_text

        sys.stderr.write(clean_text(f"docs: error: {str(exc) or type(exc).__name__}\n"))
        return 2 if isinstance(exc, UsageError) else 1


if __name__ == "__main__":
    sys.exit(main())
