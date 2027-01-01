"""Directory scanner for document roots."""

import logging
import os
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from uuid import UUID

from mcp_docs.models import (
    Document,
    DocumentRoot,
    DocumentStatus,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, compute_file_hash

logger = logging.getLogger(__name__)


# Supported document extensions (whitelist for security)
SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".pdf",
    ".docx",
    ".doc",
    ".pptx",
    ".ppt",
    ".rtf",
    ".html",
    ".htm",
    ".xlsx",
    ".xls",
    ".csv",
    ".epub",
    ".xml",
    ".ipynb",
}

# Standalone images, discovered only under an image-capable embedding profile.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

# Non-hidden subdirectory names skipped during recursive root scans.
# Hidden subdirectories (names starting with ".") are also skipped.
IGNORED_DIRECTORIES = frozenset({
    "node_modules",
    "__pycache__",
})

# Hidden files, and temporary or lock files of Office (e.g., ~$document.docx)
IGNORED_FILE_PREFIXES = (".", "~$")

# Maximum number of errors to collect (prevents memory exhaustion)
MAX_ERRORS = 1000

# Maximum number of files to scan per root (prevents DoS)
MAX_FILES_PER_ROOT = 100000


EnqueueCallback = Callable[[UUID, Path], Awaitable[None]]
DeleteCallback = Callable[[UUID], Awaitable[None]]
RelocateCallback = Callable[[UUID, str, str], Awaitable[None]]


def _is_ignored_directory(name: str) -> bool:
    """Whether scans skip a subdirectory: hidden ones (.git, .venv), packages and caches."""
    return name.startswith(".") or name in IGNORED_DIRECTORIES


def _is_excluded(path: Path) -> bool:
    """Whether scans leave out the file at this path, relative to its root, as configured."""
    return any(fnmatchcase(path.as_posix(), pattern) for pattern in settings.scan_exclude)


@dataclass
class ScanResult:
    """Result of scanning a document root."""

    root_path: str
    scanned_at: datetime
    files_found: int = 0
    files_new: int = 0
    files_modified: int = 0
    files_deleted: int = 0
    files_relocated: int = 0
    files_skipped: int = 0
    errors: list[str] = field(default_factory=list)
    # False if the filesystem walk did not finish (file-limit cap or an
    # error). When incomplete, deletion reconciliation is skipped so that
    # documents that simply were not visited are never marked deleted.
    complete: bool = True
    # Files that go without a document, by the ID of the one with their content
    copies: dict[UUID, Path] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "root_path": self.root_path,
            "scanned_at": self.scanned_at.isoformat(),
            "files_found": self.files_found,
            "files_new": self.files_new,
            "files_modified": self.files_modified,
            "files_deleted": self.files_deleted,
            "files_relocated": self.files_relocated,
            "files_skipped": self.files_skipped,
            "errors": self.errors,
            "complete": self.complete,
        }


class DocumentScanner:
    """
    Scans document roots for new and modified files.

    Tracks file changes via content hash and registers/updates documents
    accordingly.
    """

    def __init__(
        self,
        document_store: DocumentStore,
        recursive: bool = True,
    ):
        """
        Initialize scanner.

        Args:
            document_store: DocumentStore for registration
            recursive: Whether to scan subdirectories
        """
        self.document_store = document_store
        self.recursive = recursive

    def _is_unfinished(self, document: Document, path: Path) -> bool:
        """Whether an unchanged file still has to be processed, but no running process will.

        The process that had it may have been interrupted, or an endpoint may have been
        down, which later scans make up for. After a failure to read the file, it is
        worth another try if the file has been moved here or touched since, for
        example made readable.
        """
        from mcp_docs.extraction.ocr import is_incomplete_ocr  # Most commands scan nothing.

        status = document.extraction_status
        if status in {ExtractionStatus.INDEXED, ExtractionStatus.CANCELLED}:
            return False
        if self.document_store.is_being_processed(document.id):
            return False
        if status == ExtractionStatus.FAILED and not is_incomplete_ocr(document.extraction_error):
            # File times lag behind the clock a little.
            return (
                document.path != str(path)
                or path.stat().st_ctime + 1 > document.indexed_at.timestamp()
            )
        return True

    async def _retire(
        self, document: Document, result: ScanResult, delete_callback: DeleteCallback | None
    ) -> bool:
        """Give up a document whose file is gone, or has a content with another document.

        If it cannot be removed from the index, it stays as it is, for the next scan. So
        does one that was registered with new content while it was removed.
        """
        if delete_callback:
            await delete_callback(document.id)
        if not self.document_store.mark_deleted(document):
            return False
        result.files_deleted += 1
        return True

    def is_supported(self, path: Path) -> bool:
        """Check if file extension is supported."""
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            return "image" in settings.embedding_modalities
        return suffix in SUPPORTED_EXTENSIONS

    def _is_safe_path(self, file_path: Path, root_path: Path) -> bool:
        """
        Check if file path is safe (within root, not a symlink escape).

        Prevents path traversal attacks via symlinks or directory escapes.
        """
        try:
            # Resolve to absolute path (follows symlinks)
            resolved = file_path.resolve()
            root_resolved = root_path.resolve()

            # Check if resolved path is within root
            # Use os.path.commonpath for robust comparison
            try:
                common = Path(os.path.commonpath([resolved, root_resolved]))
                return common == root_resolved
            except ValueError:
                # Different drives on Windows, definitely not within root
                return False
        except (OSError, RuntimeError):
            # Permission denied, too many symlinks, etc.
            return False

    def root_of(self, path: Path) -> str | None:
        """The registered root whose scan finds a file at this path, the innermost of several."""
        return max(self._roots_of(path), key=len, default=None)

    def _roots_of(self, path: Path) -> set[str]:
        return {root.path for root in self.document_store.list_roots() if self._covers(root, path)}

    def _covers(self, root: DocumentRoot, path: Path) -> bool:
        if not path.is_relative_to(root.path):
            return False
        relative = path.relative_to(root.path)
        directories = relative.parent.parts
        return (
            (not directories or (self.recursive and root.recursive))
            and not any(map(_is_ignored_directory, directories))
            and not path.name.startswith(IGNORED_FILE_PREFIXES)
            and not _is_excluded(relative)
            and self.is_supported(path)
        )

    async def reconcile(
        self,
        path: Path,
        content_hash: str,
        document_root: str | None,
        result: ScanResult,
        delete_callback: DeleteCallback | None = None,
        relocate_callback: RelocateCallback | None = None,
        *,
        tags: list[str] | None = None,
        take_over_copies: bool = False,
        allow_index_changes: bool = True,
    ) -> list[UUID]:
        """
        Make the registry agree with a file.

        A content has one document. Where that is depends on the file it had so far:

        - If that still has the content, the file at hand is a copy. It goes without
          a document, as it can be found under the name of the other one.
        - If that has changed, too, the document follows it first, and the file at
          hand keeps its own document or gets a new one.
        - If that is gone, the document moves here, also if it was marked deleted.
          The one that the file at hand had is given up.

        Args:
            path: Resolved path of the file
            content_hash: Hash of its present content
            document_root: The root that the file belongs to
            result: Receives the statistics and errors
            delete_callback: As for scan_root
            relocate_callback: As for scan_root
            tags: Tags for a new document
            take_over_copies: Let the document of a copied file move here, too
            allow_index_changes: False for registration without the collection lock

        Returns:
            IDs of the documents that now have to be processed
        """
        store = self.document_store
        pending: list[UUID] = []
        # Files to deal with, from the last to the first, as each leaves its former
        # content to the one before it.
        files = {str(path): (content_hash, document_root)}
        while files:
            place, (content_hash, document_root) = next(reversed(files.items()))
            owner = store.get_by_hash(content_hash)
            if not allow_index_changes and owner is not None and owner.path != place:
                raise SourceChangedError("Another document now has this content")
            is_copy = False
            if (
                owner is not None
                and owner.status != DocumentStatus.DELETED
                and owner.path not in files
            ):
                try:
                    present = compute_file_hash(Path(owner.path))
                except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
                    present = None
                if present is not None and present != content_hash:
                    files[owner.path] = present, owner.document_root
                    continue
                is_copy = present is not None and not (take_over_copies and place == str(path))
            del files[place]

            document = owner or store.get_by_path(place)
            if document is None:
                document = store.register(
                    Path(place), content_hash, document_root, tags, allow_move=False
                )
                result.files_new += 1
                pending.append(document.id)
                continue

            for other_id in store.list_present(place):
                if other_id != document.id and (other := store.read(other_id)):
                    if not allow_index_changes:
                        raise SourceChangedError("Another document now has this path")
                    await self._retire(other, result, delete_callback)
            if is_copy:
                logger.info(f"{place} is a copy of {document.path}")
                result.copies[document.id] = Path(place)
                if self._is_unfinished(document, Path(document.path)):
                    pending.append(document.id)
                continue

            if owner is None:
                # Modified. Queued in the same step, as no later scan sees the change
                # if this one is cut short.
                store.update(
                    document.id,
                    content_hash=content_hash,
                    size_bytes=Path(place).stat().st_size,
                    document_root=document_root,
                    status=DocumentStatus.MODIFIED,
                    extraction_status=ExtractionStatus.QUEUED,
                    extraction_error=None,
                    expected=document,
                )
                result.files_modified += 1
                pending.append(document.id)
                continue

            # Unchanged, moved, renamed, returned or registered on its own so far. One
            # that was marked deleted has left the index. If only its status changed,
            # it would look indexed, but could not be found.
            moved = document.path != place
            restored = document.status == DocumentStatus.DELETED
            if restored or self._is_unfinished(document, Path(place)):
                pending.append(document.id)
            if moved:
                result.files_relocated += 1
            elif restored:
                result.files_modified += 1
            elif (
                document.status == DocumentStatus.ACTIVE and document.document_root == document_root
            ):
                continue
            relocate = relocate_callback if moved and not restored else None
            # The former name must not stay in the index if this is cut short.
            is_indexed = document.extraction_status == ExtractionStatus.INDEXED
            attempt = store.start_indexing(document) if relocate and is_indexed else None
            try:
                updated = store.update(
                    document.id,
                    path=place,
                    filename=Path(place).name,
                    document_root=document_root,
                    status=DocumentStatus.ACTIVE,
                    extraction_status=ExtractionStatus.QUEUED if restored else None,
                    expected=document,
                )
                if relocate is None:
                    continue
                try:
                    await relocate(document.id, document.path, place)
                    if attempt is not None:
                        store.complete_indexing(updated, attempt)
                except Exception as e:
                    error = f"Could not rename {place} in the index: {e}"
                    logger.warning(error)
                    # Unfinished documents already have a submission or an active
                    # worker. Retry an indexed one only if we still own the move.
                    if attempt is not None and store.end_processing_attempt(
                        document.id, attempt, ExtractionStatus.QUEUED
                    ):
                        pending.append(document.id)
                    elif len(result.errors) < MAX_ERRORS:
                        result.errors.append(error)
            finally:
                if attempt is not None:
                    store.release_attempt(document.id, attempt)
        return pending

    async def scan_root(
        self,
        root: DocumentRoot,
        enqueue_callback: EnqueueCallback | None = None,
        delete_callback: DeleteCallback | None = None,
        relocate_callback: RelocateCallback | None = None,
    ) -> ScanResult:
        """
        Scan a document root for changes.

        Args:
            root: DocumentRoot to scan
            enqueue_callback: Optional async callback to enqueue new/modified docs
            delete_callback: Optional async callback when doc is marked deleted (for index cleanup)
            relocate_callback: Optional async callback when doc is moved

        Returns:
            ScanResult with statistics
        """
        result = ScanResult(
            root_path=root.path,
            scanned_at=datetime.now(UTC),
        )

        root_path = Path(root.path)
        if not root_path.exists():
            result.complete = False
            result.errors.append(f"Root path does not exist: {root.path}")
            return result

        if not root_path.is_dir():
            result.complete = False
            result.errors.append(f"Root path is not a directory: {root.path}")
            return result

        # Get existing documents in this root. Enumerate via the uncapped
        # iter_summaries: list_summaries takes a row limit, so a root holding
        # more registered documents than that limit would leave the surplus out
        # of the reconciliation baseline, and genuinely-deleted files beyond it
        # would never be marked DELETED / purged from the index. The walk covers
        # up to MAX_FILES_PER_ROOT, so the baseline must too.
        #
        # A path can also have deleted documents, of contents its file had before.
        # The present one comes last and takes precedence.
        #
        # The walk also finds the files of roots within this one. Their documents stay
        # with those roots, but leave the index here, too, if their files are gone.
        roots = {root.path} | {
            other.path
            for other in self.document_store.list_roots()
            if Path(other.path).is_relative_to(root_path)
        }
        existing_docs = {
            doc.path: doc
            for doc in sorted(
                (
                    doc
                    for place in roots
                    for doc in self.document_store.iter_summaries(document_root=place)
                ),
                key=lambda doc: doc.status != DocumentStatus.DELETED,
            )
        }

        # Track which paths we've seen
        seen_paths: set[str] = set()
        # And which directories, except for roots with files that only their own scan sees
        seen_directories: set[str] = set()

        # pathlib's rglob/glob silently skip unreadable subtrees instead of
        # raising, which would make a partial scan look complete and let the
        # deletion pass purge live documents under a directory that merely
        # became unreadable. Walk with os.walk so directory-listing failures
        # surface via onerror and mark the scan incomplete (skipping deletion).
        def _on_walk_error(err: OSError) -> None:
            result.complete = False
            if len(result.errors) < MAX_ERRORS:
                result.errors.append(
                    f"Error listing directory during scan: {err}"
                )

        def _iter_files() -> Iterator[Path]:
            for dirpath, dirnames, filenames in os.walk(
                root_path, onerror=_on_walk_error, followlinks=False
            ):
                seen_directories.add(dirpath)
                for filename in filenames:
                    yield Path(dirpath) / filename
                if not self.recursive or not root.recursive:
                    # Descend only when both the scanner instance and the root
                    # permit recursion. Honoring root.recursive is what makes a
                    # recursive=False root non-recursive under the production
                    # scanner (a singleton built with recursive=True); keeping
                    # self.recursive in the condition preserves the instance-level
                    # override for direct callers of DocumentScanner.
                    dirnames[:] = []
                else:
                    # This does not block an explicit hidden root path.
                    dirnames[:] = [name for name in dirnames if not _is_ignored_directory(name)]

        # Scan directory
        try:
            root_stat = root_path.stat()
            files_processed = 0
            for file_path in _iter_files():
                # Skip directories
                if not file_path.is_file():
                    continue

                # Skip symlinks (security: prevent symlink traversal attacks)
                if file_path.is_symlink():
                    result.files_skipped += 1
                    continue

                if _is_excluded(file_path.relative_to(root_path)):
                    result.files_skipped += 1
                    seen_directories -= self._roots_of(file_path)
                    continue

                # Skip unsupported files
                if not self.is_supported(file_path):
                    # Preserve registered images when the active profile cannot
                    # index images, without discovering or processing new ones.
                    if (
                        file_path.suffix.lower() in IMAGE_EXTENSIONS
                        and self._is_safe_path(file_path, root_path)
                    ):
                        path_str = str(file_path.resolve())
                        if path_str in existing_docs:
                            seen_paths.add(path_str)
                    result.files_skipped += 1
                    continue

                if file_path.name.startswith(IGNORED_FILE_PREFIXES):
                    result.files_skipped += 1
                    continue

                # Security: validate path is within root (prevents path traversal)
                if not self._is_safe_path(file_path, root_path):
                    result.complete = False
                    result.files_skipped += 1
                    if len(result.errors) < MAX_ERRORS:
                        result.errors.append(
                            f"Skipped unsafe path: {file_path}"
                        )
                    continue

                if files_processed >= MAX_FILES_PER_ROOT:
                    result.complete = False
                    if len(result.errors) < MAX_ERRORS:
                        result.errors.append(
                            f"File limit reached ({MAX_FILES_PER_ROOT}), stopping scan"
                        )
                    break

                files_processed += 1
                result.files_found += 1
                path = file_path.resolve()
                path_str = str(path)
                seen_paths.add(path_str)

                try:
                    pending = await self.reconcile(
                        path,
                        compute_file_hash(file_path),
                        self.root_of(path) or root.path,
                        result,
                        delete_callback,
                        relocate_callback,
                    )
                    if enqueue_callback:
                        for document_id in pending:
                            await enqueue_callback(document_id, file_path)

                except Exception as e:
                    # An unreadable file could be the new name of any missing
                    # document. Keep the baseline until a scan can identify it.
                    result.complete = False
                    if len(result.errors) < MAX_ERRORS:
                        result.errors.append(f"Error processing {file_path}: {e}")

            if not os.path.samestat(root_stat, root_path.stat()):
                raise OSError(f"Root changed during scan: {root_path}")

        except Exception as e:
            result.complete = False
            if len(result.errors) < MAX_ERRORS:
                result.errors.append(f"Error scanning directory: {e}")

        # Mark deleted files and clean up index.
        #
        # Only reconcile deletions when the walk completed. On a truncated
        # (file-limit) or errored walk, seen_paths is incomplete, so an
        # existing document missing from it may simply not have been visited
        # rather than removed from disk. Marking such documents DELETED and
        # purging their vectors would destroy live, irreplaceable data, so the
        # deletion pass is skipped and the incomplete state is reported instead.
        if result.complete:
            for path_str, summary in existing_docs.items():
                if path_str in seen_paths:
                    continue
                document = self.document_store.read(summary.id)
                if (
                    document is None
                    or document.path != path_str
                    or document.document_root not in roots
                ):
                    continue  # This scan has found it under a new name.
                path = Path(path_str)
                # A file that needs a document after all, and the hash of its content
                found: tuple[Path, str] | None = None
                try:
                    if document.document_root != root.path and (
                        document.document_root not in seen_directories
                        or document.status == DocumentStatus.DELETED
                        or path.is_file()
                    ):
                        continue  # That is up to the scan of its own root.
                    if document.status == DocumentStatus.DELETED:
                        # Earlier releases did not insist on its removal from the index.
                        if delete_callback:
                            await delete_callback(document.id)
                    elif not path.is_relative_to(root.path) and path.is_file():
                        # Nor did they let go of it when it was registered again after a
                        # move out of this root.
                        self.document_store.update(document.id, document_root=self.root_of(path))
                    elif copy := result.copies.get(document.id):
                        # Scans do not see its own file, for example in a directory that
                        # is ignored by now.
                        found = copy, document.content_hash
                    else:
                        was_missing = not path.is_file()
                        retired = await self._retire(document, result, delete_callback)
                        if retired and was_missing and path.is_file():  # It has returned meanwhile.
                            found = path, compute_file_hash(path)
                    if found:
                        pending = await self.reconcile(
                            *found,
                            self.root_of(found[0]) or root.path,
                            result,
                            delete_callback,
                            relocate_callback,
                            take_over_copies=True,
                        )
                        if enqueue_callback:
                            for document_id in pending:
                                await enqueue_callback(document_id, found[0])
                except Exception as e:
                    if len(result.errors) < MAX_ERRORS:
                        result.errors.append(f"Failed to delete index for {path_str}: {e}")
        elif existing_docs and result.errors:
            # The skipped deletion pass is a consequence, not another failure.
            result.errors[0] += ". Scan incomplete; skipped deletion reconciliation"

        # A partial file count must not replace the last complete scan.
        if result.complete and not result.errors:
            self.document_store.update_root_scan(root.path, result.files_found)

        return result

    async def scan_all_roots(
        self,
        enqueue_callback: EnqueueCallback | None = None,
        delete_callback: DeleteCallback | None = None,
        relocate_callback: RelocateCallback | None = None,
    ) -> list[ScanResult]:
        """
        Scan all registered document roots.

        Args:
            enqueue_callback: Optional async callback to enqueue new/modified docs
            delete_callback: Optional async callback when doc is marked deleted (for index cleanup)
            relocate_callback: Optional async callback when doc is moved

        Returns:
            List of ScanResults for each root
        """
        roots = self.document_store.list_roots()
        results = []

        for root in roots:
            if not root.enabled:
                continue

            try:
                result = await self.scan_root(
                    root, enqueue_callback, delete_callback, relocate_callback
                )
                results.append(result)
            except Exception as e:
                results.append(
                    ScanResult(
                        root_path=root.path,
                        scanned_at=datetime.now(UTC),
                        errors=[str(e)],
                        complete=False,
                    )
                )

        return results
