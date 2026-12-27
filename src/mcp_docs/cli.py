"""Document search and management. Keep cold commands free of backend imports."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from vector_core.cli_utils import (
    emit_error,
    emit_json,
    make_error_payload,
    make_list_envelope,
    run_cli,
    sanitize_terminal_text,
    suggest_command,
    warn_truncated,
)

from mcp_docs.errors import error_code, error_message

if TYPE_CHECKING:
    from mcp_docs.cli_format import Printer
    from mcp_docs.cli_processing import CliProcessor
    from mcp_docs.ops._common import Deps

    # Processes submitted documents, and returns the path and any error of each by its ID
    Drain = Callable[[], Awaitable[dict[str, tuple[Path, str | None]]]]

COMMANDS = frozenset(
    "search grep ls list show add tag rm root index repair-vocabulary status mcp skill".split()
)
_VALUE_OPTIONS = frozenset(
    "--collection -n --limit -t --tag -T --type --modality --image --similar".split()
)
_GLOBAL_OPTIONS = frozenset("--json --quiet --no-color --collection --verbose".split())
_SHORT_USAGE = """\
usage: docs [search] [QUERY] [-n N] [-t TAG] [-T TYPE] [--image PATH] [--json]
       docs --similar TARGET [-n N]
       docs COMMAND [options]
Run 'docs --help' for details.
"""
_USAGE_CODES = frozenset({"config_error", "invalid_input", "invalid_uuid", "validation_failed"})


class CliError(Exception):
    """A failure to report under an error code."""

    def __init__(self, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _takes_value(arg: str) -> bool:
    # argparse accepts bundles like -qvn 5, but -qvn5 already has its value.
    return arg in _VALUE_OPTIONS or (
        arg.startswith("-") and arg[-1] in "ntT" and all(c in "qv" for c in arg[1:-1])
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


def _integer(minimum: int) -> Callable[[str], int]:
    def integer(value: str) -> int:
        number = int(value)
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return number

    return integer


def _nonblank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("expected a non-empty value")
    return value


def _globals(parser: argparse.ArgumentParser, level: int) -> None:
    from mcp_docs import __version__

    # Never reset a flag from an outer parser. Counts need their own destination.
    parser.add_argument("--json", action="store_true", help="print one JSON value, also for errors")
    parser.add_argument("-q", "--quiet", action="store_true", help="hide progress and notes")
    parser.add_argument("--no-color", action="store_true", help="disable color")
    parser.add_argument("--collection", type=_nonblank, metavar="NAME", help="vector collection")
    parser.add_argument("--version", action="version", version=f"docs {__version__}")
    parser.add_argument(
        "-v", "--verbose", action="count", dest=f"verbose_{level}", help="log to stderr (-vv debug)"
    )


def build_parser(json_errors: bool = False) -> argparse.ArgumentParser:
    class Parser(argparse.ArgumentParser):
        """Used for every subcommand too."""

        def error(self, message: str) -> NoReturn:
            if json_errors:
                emit_error("invalid_input", message, json_mode=True)
                self.exit(2)
            super().error(message)

    parser = Parser(
        prog="docs",
        description="Search and manage indexed documents.",
        allow_abbrev=False,
        epilog="Unrecognized command names start a search. Use 'docs -- status' to search "
        "for a command name. TARGET is a document ID or the path of a registered file. "
        "Run 'docs skill' for examples.",
    )
    _globals(parser, 0)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    def command(name: str, description: str, group: Any = commands) -> argparse.ArgumentParser:
        sub: argparse.ArgumentParser = group.add_parser(
            name,
            aliases=["list"] if name == "ls" else [],
            help=description,
            description=description,
            allow_abbrev=False,
            argument_default=argparse.SUPPRESS,
        )
        _globals(sub, 1 if group is commands else 2)
        return sub

    def limit(sub: argparse.ArgumentParser, default: int) -> None:
        sub.add_argument(
            "-n", "--limit", type=_integer(1), default=default, help=f"default {default}"
        )

    def filters(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "-T",
            "--type",
            dest="doc_type",
            type=_nonblank,
            metavar="TYPE",
            help="e.g. pdf or txt",
        )
        sub.add_argument("--files", action="store_true", help="print paths only")

    def tags(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "-t", "--tag", dest="tags", action="append", type=_nonblank, help="repeatable"
        )

    def full(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--full", action="store_true", help="whole passages, not excerpts")

    def wait(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--no-wait", action="store_true", help="queue in SQLite and return")

    for name, description, count in (
        ("search", "Search documents by meaning (default)", 10),
        ("grep", "Match a whole word or phrase, ignoring case", 20),
    ):
        sub = command(name, description)
        if name == "search":
            sub.add_argument("query", nargs="*", default=[], metavar="QUERY")
        else:
            sub.add_argument("query", nargs="+", metavar="KEYWORD")
        limit(sub, count)
        filters(sub)
        full(sub)
        if name == "search":
            tags(sub)
            sub.add_argument("--no-chunks", action="store_true", help="one hit per document")
            sub.add_argument(
                "--modality",
                choices=("text", "visual", "all"),
                default="text",
                help="text (default), visual (page images) or all",
            )
            sub.add_argument(
                "--image", type=_nonblank, metavar="PATH", help="search by a query image"
            )
            sub.add_argument(
                "--similar",
                type=_nonblank,
                metavar="TARGET",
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
    sub.add_argument(
        "--status",
        type=_nonblank,
        help="active, modified, relocated or deleted; default all but deleted",
    )
    sub.add_argument("--extraction-status", type=_nonblank, help="e.g. queued, failed or indexed")
    sub.add_argument("--root", dest="document_root", type=_nonblank, metavar="PATH")
    sub = command("show", "Show documents, their indexed passages or a page image")
    sub.add_argument("targets", nargs="*", default=[], type=_nonblank, metavar="TARGET")
    sub.add_argument("--hash", dest="content_hash", type=_nonblank, metavar="SHA256")
    view = sub.add_mutually_exclusive_group()
    view.add_argument("--chunks", action="store_true", help="include indexed passages")
    view.add_argument(
        "--from",
        dest="start_char",
        type=_integer(0),
        metavar="CHAR",
        help="read the text from a character on, such as the char_start of a search result",
    )
    view.add_argument(
        "--page", type=_integer(1), metavar="N", help="PDF page image (1 for a standalone image)"
    )
    sub.add_argument("--chunk-offset", type=_integer(0), metavar="N", help="passages to skip")
    sub.add_argument("--chunk-limit", type=_integer(1), metavar="N", help="default 10")
    full(sub)
    sub.add_argument("--out", type=_nonblank, metavar="PATH", help="where to save the --page image")
    sub = command("add", "Register, extract and index files, or retry failed ones")
    sub.add_argument("targets", nargs="+", type=_nonblank, metavar="FILE")
    tags(sub)
    wait(sub)
    sub = command("tag", "Replace document tags")
    sub.add_argument("target", type=_nonblank, metavar="TARGET")
    sub.add_argument("tags", nargs="*", default=[], metavar="TAG", type=_nonblank)
    sub.add_argument("--clear", action="store_true", help="remove all tags")
    sub = command("rm", "Unregister documents without deleting their files")
    sub.add_argument("targets", nargs="+", type=_nonblank, metavar="TARGET")

    roots = command("root", "Manage document directories (default: ls)").add_subparsers(
        dest="action", metavar="ACTION"
    )
    command("ls", "List roots", roots)
    sub = command("add", "Register a directory and scan it", roots)
    sub.add_argument("path", type=_nonblank)
    sub.add_argument("--name")
    sub.add_argument("--no-recursive", action="store_true")
    sub.add_argument("--no-scan", action="store_true")
    wait(sub)
    sub = command("rm", "Unregister a directory", roots)
    sub.add_argument("path", type=_nonblank)
    sub.add_argument(
        "--delete-documents",
        action="store_true",
        help="also unregister its files; only lists them without --apply",
    )
    sub.add_argument("--apply", action="store_true", help="carry out --delete-documents")
    sub = command("scan", "Scan one or all roots", roots)
    target = sub.add_mutually_exclusive_group(required=True)
    target.add_argument("path", nargs="?", type=_nonblank)
    target.add_argument("--all", action="store_true")
    wait(sub)

    sub = command("index", "Index the given or all extracted documents")
    sub.add_argument("targets", nargs="*", default=[], type=_nonblank, metavar="TARGET")
    sub.add_argument("--all", action="store_true")
    sub.add_argument(
        "--force", action="store_true", help="rebuild all documents (requires --all or --visuals)"
    )
    sub.add_argument("--visuals", action="store_true", help="embed page images and images")
    sub = command("repair-vocabulary", "Preview a vocabulary rebuild from stored text points")
    sub.add_argument(
        "--apply",
        action="store_true",
        help="replace the docs contribution to the shared vocabulary without reading source files",
    )
    command("status", "Inspect embedding configuration and registry counts")
    command("mcp", "Start the MCP server on stdio")
    command("skill", "Print the bundled usage guide").add_argument("--path", action="store_true")
    return parser


def _help_topic(
    parser: argparse.ArgumentParser, argv: Sequence[str]
) -> argparse.ArgumentParser | None:
    """The parser that `docs help [COMMAND...]` asks about, unless it is a search after all."""
    words: list[str] = []
    options: list[str] = []
    is_value = False
    for arg in argv:
        if is_value:
            is_value = False
        elif arg.startswith("-") and arg != "-":
            if arg.partition("=")[0] not in _GLOBAL_OPTIONS and not set(arg[1:]) <= {"q", "v"}:
                return None
            is_value = arg == "--collection"
        else:
            words.append(arg)
            continue
        options.append(arg)
    if words[:1] != ["help"]:
        return None
    parser.parse_args(options)  # Reports what is wrong with them.
    for word in words[1:]:
        subparsers = (a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        topic = next((action.choices.get(word) for action in subparsers), None)
        if topic is None:
            return None
        parser = topic
    return parser


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse arguments, and reject combinations that argparse cannot express."""
    parser = build_parser(json_errors="--json" in argv)
    if topic := _help_topic(parser, argv):
        topic.print_help()
        topic.exit()
    args = parser.parse_args(route_argv(argv))
    opts = vars(args)
    for name in ("command", "action"):
        if opts.get(name) == "list":
            opts[name] = "ls"
    if args.command is None:
        parser.error("a QUERY or COMMAND is required")
    elif args.command == "search":
        if not (" ".join(args.query).strip() or opts.get("image") or "similar" in opts):
            parser.error("a QUERY, --image PATH or --similar TARGET is required")
    elif args.command == "show":
        if bool(args.targets) == ("content_hash" in opts):
            parser.error("give either a TARGET or --hash SHA256")
        if not opts.get("chunks") and opts.keys() & {"chunk_offset", "chunk_limit", "full"}:
            parser.error("--chunk-offset, --chunk-limit and --full require --chunks")
        if "out" in opts and ("page" not in opts or len(args.targets) > 1):
            parser.error("--out requires --page and a single TARGET")
    elif args.command == "tag" and bool(args.tags) == ("clear" in opts):
        parser.error("give the new TAGs, or --clear to remove all tags")
    elif args.command == "index" and bool(args.targets) == ("all" in opts):
        parser.error("give the TARGETs, or --all")
    args.verbose = sum(opts.get(f"verbose_{level}") or 0 for level in range(3))
    return args


async def _each(targets: Sequence[Any], run: Callable[[Any], Awaitable[dict]]) -> list[dict]:
    """Run an operation for every target, also after it fails for one of them."""
    results = []
    for target in targets:
        try:
            results.append(await run(target))
        except Exception as exc:
            results.append({"error_code": error_code(exc), "message": error_message(exc)})
    return results


def _combine(targets: Sequence[Any], results: list[dict]) -> dict:
    """One target keeps the shape of its result. Several give a list that may hold errors."""
    from mcp_docs.ops._common import is_error

    if len(results) == 1:
        return results[0]
    return make_list_envelope(
        [
            {"target": target, **make_error_payload(result["error_code"], result["message"])}
            if is_error(result)
            else result
            for target, result in zip(targets, results, strict=True)
        ]
    )


async def _dispatch(args: argparse.Namespace, deps: Deps, drain: Drain) -> dict:
    """Translate parsed arguments to transport-neutral operations."""
    from mcp_docs.ops import documents, indexing, roots, search
    from mcp_docs.ops._common import check_complete, is_error

    opts = vars(args)
    match args.command:
        case "search":
            return await search.search_documents(
                query=" ".join(args.query),
                limit=args.limit,
                doc_type=opts.get("doc_type"),
                tags=opts.get("tags"),
                include_chunks=not opts.get("no_chunks"),
                modality=args.modality,
                image_path=opts.get("image"),
                similar_to=opts.get("similar"),
                include_full_content=opts.get("full", False),
            )
        case "grep":
            return await search.keyword_search(
                keyword=" ".join(args.query),
                limit=args.limit,
                doc_type=opts.get("doc_type"),
                search_filename=not opts.get("content_only"),
                search_content=not opts.get("name_only"),
                include_full_content=opts.get("full", False),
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

            async def show(target: str | None) -> dict:
                result = await documents.get_document(
                    target,
                    content_hash=opts.get("content_hash"),
                    include_chunks=opts.get("chunks", False),
                    chunk_offset=opts.get("chunk_offset", 0),
                    chunk_limit=opts.get("chunk_limit", 10),
                    include_full_content=opts.get("full", False),
                    start_char=opts.get("start_char"),
                )
                if "page" in opts and not is_error(result):
                    return await _page_image(result["id"], args.page, opts.get("out"))
                return result

            targets = args.targets or [None]
            return _combine(targets, await _each(targets, show))
        case "add":

            async def add(path: str) -> dict:
                return await documents.register_document(path, tags=opts.get("tags"), deps=deps)

            results = await _each(args.targets, add)
            processed = await drain()
            targets, answered = [*args.targets], set()
            for i, result in enumerate(results):
                document_id = result.get("id")
                if document_id not in processed:
                    continue
                document = await documents.get_document(document_id)
                if document.get("status") == "deleted":
                    # Its file has got the content of another one meanwhile, whose
                    # document has taken its place.
                    document = await documents.get_document(document["path"])
                current_id = document.get("id", document_id)
                answered |= {document_id, current_id}
                _, error = processed.get(current_id, processed[document_id])
                if error:
                    results[i] = {"error_code": "processing_failed", "message": error}
                elif "notes" in result:
                    results[i] = {**document, "notes": result["notes"]}
                else:
                    results[i] = document
            for document_id, (path, error) in processed.items():
                # Another file is processed as well if it has changed since a target got its
                # former content.
                if error and document_id not in answered:
                    targets.append(str(path))
                    results.append({"error_code": "processing_failed", "message": error})
            return _combine(targets, results)
        case "tag":
            return await documents.update_document_tags(args.target, args.tags)
        case "rm":
            return _combine(args.targets, await _each(args.targets, documents.delete_document))
        case "root":
            action = opts.get("action") or "ls"
            if action == "ls":
                return await roots.list_document_roots()
            if action == "rm":
                return await roots.remove_document_root(
                    args.path,
                    delete_documents=opts.get("delete_documents", False),
                    apply=opts.get("apply", False),
                )
            if action == "add":
                scanned = await roots.add_document_root(
                    args.path,
                    name=opts.get("name"),
                    recursive=not opts.get("no_recursive"),
                    auto_scan=not opts.get("no_scan"),
                    deps=deps,
                )
            elif opts.get("all"):
                scanned = await roots.scan_all_roots(deps=deps)
            else:
                scanned = await roots.scan_document_root(args.path, deps=deps)
            processed = await drain()
            return check_complete(
                scanned, [f"{path}: {error}" for path, error in processed.values() if error]
            )
        case "index":

            async def index(target: str | None) -> dict:
                return check_complete(
                    await indexing.index_documents(
                        target,
                        force=opts.get("force", False),
                        visuals=opts.get("visuals", False),
                    )
                )

            targets = args.targets or [None]
            return _combine(targets, await _each(targets, index))
        case "repair-vocabulary":
            return await indexing.repair_vocabulary(apply=opts.get("apply", False))
        case "status":
            return await indexing.get_status()
    raise ValueError(f"Unknown command: {args.command}")


async def _page_image(document_id: str, page: int, out: str | None) -> dict:
    """Save a page image, in the cache directory unless told where, and never print its bytes."""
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
    else:
        from vector_core.settings import settings

        extension = result["mime"].rpartition("/")[2].replace("jpeg", "jpg")
        path = settings.cache_dir / "docs-pages" / f"{document_id}-p{page}.{extension}"
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {**result, "out": str(path), "bytes": len(data)}


async def _execute(args: argparse.Namespace, out: Printer) -> dict:
    from mcp_docs import singletons
    from mcp_docs.ops._common import Deps, is_error

    processor: CliProcessor | None = None

    async def get_processor() -> CliProcessor:
        nonlocal processor
        if processor is None:
            from mcp_docs.cli_processing import CliProcessor

            processor = CliProcessor(out)
        return processor

    async def drain() -> dict[str, tuple[Path, str | None]]:
        if processor is None or getattr(args, "no_wait", False):
            return {}
        return await processor.drain()

    try:
        result = await _dispatch(args, Deps(get_document_processor=get_processor), drain)
        if is_error(result):
            raise CliError(result["error_code"], result["message"], result.get("details"))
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


def _run_backend_command(args: argparse.Namespace, out: Printer) -> dict:
    import asyncio
    from contextlib import redirect_stdout

    _configure_logging(args.verbose, args.quiet)
    # Backend libraries may print their own diagnostics. Publish the result
    # only after the operation and all cleanup have succeeded.
    with redirect_stdout(sys.stderr):
        return asyncio.run(_execute(args, out))


def _run_mcp() -> int:
    try:
        from mcp_docs.server import main as server_main
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        raise CliError(
            "config_error",
            "the MCP server needs the 'mcp' package; install it with: pip install mcp",
        ) from exc
    server_main()
    return 0


@contextmanager
def _reading_config() -> Iterator[None]:
    """Report a config file or environment variable that cannot work."""
    try:
        yield
    except (OSError, ValueError) as exc:
        from pydantic import ValidationError
        from vector_core.config import describe_validation_error

        # The description of a validation error can quote secrets.
        message = describe_validation_error(exc) if isinstance(exc, ValidationError) else str(exc)
        raise CliError("config_error", message) from exc


def _suggest(args: argparse.Namespace, argv: Sequence[str], out: Printer) -> None:
    """Mention the command that a search by mistake was probably meant to be."""
    if args.command == "search" and args.query and not {"search", "--"} & set(argv):
        if guess := suggest_command(args.query[0], COMMANDS):
            out.note(f"searching for {' '.join(args.query)!r}; did you mean 'docs {guess}'?")


def _report(args: argparse.Namespace, result: dict, out: Printer) -> int:
    """Print a result, note what it leaves out, and return the exit status."""
    out.result(result)
    rows = result.get("results")
    if not (args.json or args.quiet):
        if rows == []:
            out.note("no results")
        elif result.get("dry_run") and args.command == "repair-vocabulary":
            out.note("no changes; --apply replaces the docs contribution to the shared vocabulary")
        elif result.get("dry_run"):
            count = result["affected_count"]
            out.note(f"nothing removed; --apply unregisters the root and {count} document(s)")
        elif rows and result.get("truncated") and args.command != "search":
            warn_truncated(len(rows), "documents", hint="use -n N for more")
        if (
            args.command in ("search", "grep")
            and not out.files_only
            and any(row.get("truncated") and "char_start" in row for row in rows or [])
        ):
            out.note("excerpts; read on with 'docs show ID --from CHAR', e.g. from char_start")
    return int(any("error" in row for row in rows or []))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    return run_cli(lambda: _main(sys.argv[1:] if argv is None else argv))


def _main(argv: Sequence[str]) -> int:
    if not argv:
        sys.stderr.write(_SHORT_USAGE)
        return 2
    args = _parse_args(argv)

    from mcp_docs.cli_format import Printer, use_color

    out = Printer(
        json_output=args.json,
        quiet=args.quiet,
        color=use_color(args.no_color, sys.stdout),
        files_only=getattr(args, "files", False),
    )
    if args.command == "skill":
        text, location = read_skill()
        value = location if getattr(args, "path", False) else text
        if args.json:
            emit_json(value)
        else:
            print(sanitize_terminal_text(value.rstrip("\n")))
        return 0
    _suggest(args, argv, out)
    try:
        with _reading_config():
            from mcp_docs.settings import collection_override, settings

            _ = settings.docs_db_path  # The shared settings are read on first use.
        token = collection_override.set(args.collection)
        try:
            if args.command == "mcp":
                return _run_mcp()
            result = _run_backend_command(args, out)
        finally:
            collection_override.reset(token)
    except CliError as exc:
        emit_error(exc.code, str(exc), json_mode=args.json, details=exc.details)
        return 2 if exc.code in _USAGE_CODES else 1
    except Exception as exc:
        emit_error(error_code(exc), error_message(exc), json_mode=args.json)
        return 1
    return _report(args, result, out)


if __name__ == "__main__":
    sys.exit(main())
