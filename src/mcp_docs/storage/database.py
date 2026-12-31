"""SQLite-based document storage with thread-safe operations."""

import logging
import os
import sqlite3
from collections.abc import Collection, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple
from uuid import UUID, uuid4

from vector_core.utils.hashing import compute_file_hash
from vector_core.utils.sentinel import UNSET, UnsetType, is_set
from vector_core.utils.sqlite import SQLiteConfig, ThreadSafeSQLiteStore

from mcp_docs.models import (
    Document,
    DocumentNotFoundError,
    DocumentRoot,
    DocumentStatus,
    DocumentSummary,
    DocumentType,
    ExtractedContent,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.settings import settings

logger = logging.getLogger(__name__)


def normalize_tags(tags: Iterable[str]) -> list[str]:
    """Lowercase, strip and deduplicate tags, and enforce the configured limits."""
    normalized = list(dict.fromkeys(filter(None, (tag.lower().strip() for tag in tags))))
    if len(normalized) > settings.max_tags_per_document:
        raise ValueError(
            f"{len(normalized)} tags exceed the limit of {settings.max_tags_per_document} "
            "per document (DOCS_MAX_TAGS_PER_DOCUMENT)"
        )
    for tag in normalized:
        if len(tag) > settings.max_tag_length:
            raise ValueError(
                f"Tag {tag[:20]!r}... exceeds the limit of {settings.max_tag_length} characters "
                "(DOCS_MAX_TAG_LENGTH)"
            )
    return normalized


def _process_key(pid: int) -> str:
    """Identify a process by its ID and, where /proc tells, its start time, as IDs are reused."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return str(pid)
    fields = stat.rpartition(b")")[2].decode().split()
    # A process that has ended stays there until its parent takes note.
    return f"{pid}-{'ended' if fields[0] == 'Z' else fields[19]}"


def _is_alive(attempt: str) -> bool:
    """Whether the process that recorded a processing attempt still runs."""
    process, named, _ = attempt.partition(":")
    if not named:
        return False  # Issued before 3.0.
    try:
        pid = int(process.partition("-")[0])
        if pid <= 0:
            return False
        os.kill(pid, 0)
    except (ValueError, OverflowError, ProcessLookupError):
        return False
    except PermissionError:
        pass  # It belongs to another user.
    return _process_key(pid) == process


class DocumentVisual(NamedTuple):
    """One indexed page image (or standalone image) of a document."""

    document_id: str
    page_number: int
    media_sha256: str
    mime: str
    width: int
    height: int
    status: str
    indexed_at: str
    content_hash: str = ""


class DocumentStore(ThreadSafeSQLiteStore):
    """
    SQLite-based document storage with thread-safe operations.

    Uses vector-core's shared_data_dir for storage location.

    Thread-safety:
    - Uses per-thread connections (via ThreadSafeSQLiteStore)
    - WAL mode for concurrent readers + single writer
    - 5-second timeout for lock acquisition

    Tables:
    - documents: Core document metadata
    - document_tags: Tags (one-to-many with documents)
    - document_roots: Scanned root directories
    - document_visuals: Indexed page images and standalone images
    """

    # Column list shared by list_summaries and iter_summaries so both build
    # DocumentSummary from the same row shape (see _row_to_summary).
    _SUMMARY_COLUMNS = (
        "id, path, content_hash, filename, doc_type, title, "
        "size_bytes, status, extraction_status, indexed_at"
    )

    def __init__(self, db_path: Path | None = None):
        """
        Initialize document store.

        Args:
            db_path: Path to SQLite database. Default: shared_data_dir/documents.db
        """
        db_path = db_path or settings.docs_db_path
        super().__init__(
            db_path,
            config=SQLiteConfig(
                foreign_keys=True,  # Enable FK constraints for cascading deletes
                busy_timeout_ms=5000,
                connect_timeout=5.0,
            ),
        )
        self._ensure_parent_dir()
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        conn = self._get_conn()

        # Core documents table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                content_hash TEXT UNIQUE NOT NULL,
                path TEXT NOT NULL,
                filename TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                title TEXT,
                size_bytes INTEGER NOT NULL,
                page_count INTEGER,
                word_count INTEGER,
                profiled_tables INTEGER NOT NULL DEFAULT 0,
                document_root TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                extraction_status TEXT NOT NULL DEFAULT 'queued',
                extraction_error TEXT,
                indexed_at TEXT NOT NULL,
                last_verified TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Which process has a document in its queue or works on it (see below)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS processing_attempts (
                document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                token TEXT NOT NULL
            )
        """)

        # Document tags (one-to-many with documents)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_tags (
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                tag TEXT NOT NULL,
                PRIMARY KEY (document_id, tag)
            )
        """)

        # Document roots for scanning
        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_roots (
                path TEXT PRIMARY KEY,
                name TEXT,
                recursive INTEGER DEFAULT 1,
                enabled INTEGER DEFAULT 1,
                added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_scanned TEXT,
                file_count INTEGER DEFAULT 0
            )
        """)

        # Visual embeddings: one row per indexed page image or standalone image.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_visuals (
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                media_sha256 TEXT NOT NULL,
                mime TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'indexed',
                indexed_at TEXT NOT NULL,
                content_hash TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (document_id, page_number),
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            )
        """)

        def missing(table: str, column: str) -> bool:
            return not any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))

        # Concurrent openers of an older registry must not both migrate it.
        for table, column, definition in (
            ("document_visuals", "content_hash", "TEXT NOT NULL DEFAULT ''"),
            ("documents", "profiled_tables", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if missing(table, column):
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    if missing(table, column):
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

        # Indexes
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_extraction ON documents(extraction_status)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_type ON documents(doc_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_root ON documents(document_root)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tags_document ON document_tags(document_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tags_tag ON document_tags(tag)")

        conn.commit()

    def register(
        self,
        path: Path,
        content_hash: str | None = None,
        document_root: str | None = None,
        tags: list[str] | None = None,
        *,
        allow_move: bool = True,
    ) -> Document:
        """
        Register a document from file path.

        If document with same content hash exists, returns existing document.

        Args:
            path: Path to document file
            content_hash: Pre-computed SHA-256 hash (computed if not provided)
            document_root: Root directory that the path belongs to, if any
            tags: Initial tags, ignored for an existing document
            allow_move: Adopt a duplicate at another path rather than reporting a conflict

        Returns:
            Document (existing if duplicate, new otherwise)

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If the tags exceed the configured limits
            SourceChangedError: If another path owns the content and moves are disabled
        """
        tags = normalize_tags(tags or [])
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Compute content hash if not provided
        if content_hash is None:
            content_hash = compute_file_hash(path)

        conn = self._get_conn()
        now = datetime.now(UTC).isoformat()
        doc_id = uuid4()
        doc_type = DocumentType.from_extension(path.suffix)
        size_bytes = path.stat().st_size

        # Keep the winning row, its initial tags and the duplicate lookup in
        # one transaction. A failed tag write must not leave a pending insert.
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO documents
                (id, content_hash, path, filename, doc_type, size_bytes,
                 document_root, status, extraction_status, indexed_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'active', 'queued', ?, ?)
                ON CONFLICT(content_hash) DO NOTHING
                """,
                (
                    str(doc_id),
                    content_hash,
                    str(path),
                    path.name,
                    doc_type.value,
                    size_bytes,
                    document_root,
                    now,
                    now,
                ),
            )
            if cursor.rowcount:
                self._insert_tags(conn, doc_id, tags)
                return self._require_document(doc_id)
            if allow_move:
                conn.execute(
                    "UPDATE documents SET path = ?, filename = ?, document_root = ?, "
                    "indexed_at = ? WHERE content_hash = ? AND path != ?",
                    (str(path), path.name, document_root, now, content_hash, str(path)),
                )
            existing = self.get_by_hash(content_hash)
            if existing is None:
                raise DocumentNotFoundError("Duplicate document disappeared during registration")
            if existing.path != str(path):
                raise SourceChangedError("Another document now has this content")
            return existing

    @staticmethod
    def _insert_tags(conn: sqlite3.Connection, document_id: UUID, tags: list[str]) -> None:
        conn.executemany(
            "INSERT INTO document_tags (document_id, tag) VALUES (?, ?)",
            [(str(document_id), tag) for tag in tags],
        )

    def _require_document(self, document_id: UUID) -> Document:
        document = self.read(document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document not found: {document_id}")
        return document

    def read(self, document_id: UUID) -> Document | None:
        """
        Read a document by ID.

        Args:
            document_id: Document UUID

        Returns:
            Document if found, None otherwise
        """
        return self._read_document("id = ?", (str(document_id),))

    def _read_document(self, condition: str, params: tuple[str, ...]) -> Document | None:
        """Read the row that matches the lookup or ownership condition, in one query."""
        conn = self._get_conn()
        cursor = conn.execute(
            f"""
            SELECT id, content_hash, path, filename, doc_type, title,
                   size_bytes, page_count, word_count, document_root,
                   status, extraction_status, extraction_error,
                   indexed_at, last_verified, created_at, profiled_tables
            FROM documents WHERE {condition}
            """,
            params,
        )
        row = cursor.fetchone()

        if not row:
            return None

        return self._row_to_document(row, conn)

    def get_by_hash(self, content_hash: str) -> Document | None:
        """
        Get document by content hash.

        Args:
            content_hash: SHA-256 hash

        Returns:
            Document if found, None otherwise
        """
        return self._read_document("content_hash = ?", (content_hash,))

    def update(
        self,
        document_id: UUID,
        title: str | None = None,
        page_count: int | None = None,
        word_count: int | None = None,
        extraction_status: ExtractionStatus | None = None,
        extraction_error: str | None | UnsetType = UNSET,
        status: DocumentStatus | None = None,
        path: str | None = None,
        filename: str | None = None,
        content_hash: str | None = None,
        document_root: str | None | UnsetType = UNSET,
        size_bytes: int | None = None,
        *,
        expected: Document | None = None,
    ) -> Document:
        """
        Update document metadata.

        Args:
            document_id: Document UUID
            title: New title
            page_count: New page count
            word_count: New word count
            extraction_status: New extraction status
            extraction_error: Extraction error message (pass None to clear
                a stale error, e.g. when re-queueing or after a successful
                re-extraction; leave UNSET to keep the current value)
            status: New document status
            path: New path (for relocations)
            filename: New basename (when a relocation also renames the file)
            content_hash: New content hash (when file modified)
            document_root: New document root (pass None for a file outside of
                every root; leave UNSET to keep the current value)
            size_bytes: New file size (when file modified)
            expected: Registration observed before reconciling a file

        Returns:
            Updated Document

        Raises:
            DocumentNotFoundError: If not found
        """
        conn = self._get_conn()
        updates = []
        params: list[Any] = []

        if title is not None:
            updates.append("title = ?")
            params.append(title)

        if page_count is not None:
            updates.append("page_count = ?")
            params.append(page_count)

        if word_count is not None:
            updates.append("word_count = ?")
            params.append(word_count)

        if extraction_status is not None:
            updates.append("extraction_status = ?")
            params.append(extraction_status.value)

        if is_set(extraction_error):
            updates.append("extraction_error = ?")
            params.append(extraction_error)

        if status is not None:
            updates.append("status = ?")
            params.append(status.value)

        if path is not None:
            updates.append("path = ?")
            params.append(path)

        if filename is not None:
            updates.append("filename = ?")
            params.append(filename)

        if content_hash is not None:
            updates.append("content_hash = ?, profiled_tables = 0")
            params.append(content_hash)

        if is_set(document_root):
            updates.append("document_root = ?")
            params.append(document_root)

        if size_bytes is not None:
            updates.append("size_bytes = ?")
            params.append(size_bytes)

        if not updates:
            return self._require_document(document_id)

        updates.append("indexed_at = ?")
        params.extend((datetime.now(UTC).isoformat(), str(document_id)))
        where = "id = ?"
        if expected is not None:
            where += " AND path = ? AND content_hash = ? AND document_root IS ? AND status = ?"
            params.extend(
                (expected.path, expected.content_hash, expected.document_root, expected.status)
            )

        with conn:
            try:
                cursor = conn.execute(
                    f"UPDATE documents SET {', '.join(updates)} WHERE {where}", params
                )
            except sqlite3.IntegrityError as e:
                if e.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise
                # Never change the size or queue state but silently keep the old hash.
                raise SourceChangedError("Another document now has this content") from e
            if not cursor.rowcount and expected is not None:
                raise SourceChangedError("Document changed during reconciliation")
            if content_hash is not None and extraction_status == ExtractionStatus.QUEUED:
                # Invalidate the old submission even if we stop before enqueue().
                conn.execute(
                    "DELETE FROM processing_attempts WHERE document_id = ?", (str(document_id),)
                )
            return self._require_document(document_id)

    # Processing attempts
    #
    # While a process has a document in its queue or works on it, a row names
    # the attempt and the process. Only a queued document can be claimed, so two
    # processes that both hold it in memory do not process it twice, and one
    # that starts can tell what is being worked on from what was left behind.
    #
    # The attempt that claimed a document owns it until it is queued once more,
    # deleted or done with. All that an attempt writes is subject to that, and to
    # the content it has worked on, so one that comes too late changes nothing.

    _OWNED = (
        "id = ? AND status != 'deleted' AND extraction_status IN ('processing', 'extracted') "
        "AND EXISTS (SELECT 1 FROM processing_attempts WHERE document_id = documents.id "
        "AND token = ?)"
    )

    @staticmethod
    def _record_attempt(
        conn: sqlite3.Connection, document_id: UUID, attempt: str | None = None
    ) -> str:
        attempt = attempt or f"{_process_key(os.getpid())}:{uuid4()}"
        conn.execute(
            "INSERT OR REPLACE INTO processing_attempts(document_id, token) VALUES (?, ?)",
            (str(document_id), attempt),
        )
        return attempt

    def mark_queued(
        self,
        document_id: UUID,
        *,
        previous: ExtractionStatus | Document | None = None,
        pending: bool = False,
    ) -> str | None:
        """Mark a document as waiting for this process, clearing an earlier error.

        Returns the attempt to claim it with, or None if it does not exist or, with
        ``previous``, no longer matches that status or snapshot, or a live process has taken it.
        A deferred submission (``pending``) also leaves a finished document alone.
        """
        conn = self._get_conn()
        with conn:
            if previous is not None or pending:
                # Recovery can race with another recovery of the same queued row.
                # Its status alone cannot tell us that the owner has changed.
                conn.execute("BEGIN IMMEDIATE")
                if self.is_being_processed(document_id):
                    return None
                if isinstance(previous, Document):
                    # A retry can finish with a different failure while recovery waits for room.
                    if self.read(document_id) != previous:
                        return None
                    previous = None  # The whole row was checked under the write lock.
            cursor = conn.execute(
                "UPDATE documents SET extraction_status = 'queued', extraction_error = NULL, "
                "indexed_at = ? WHERE id = ? AND status != 'deleted' "
                "AND (? OR extraction_status != 'indexed') "
                "AND extraction_status = COALESCE(?, extraction_status)",
                (
                    datetime.now(UTC).isoformat(),
                    str(document_id),
                    not pending,
                    previous.value if previous else None,
                ),
            )
            return self._record_attempt(conn, document_id) if cursor.rowcount == 1 else None

    def is_being_processed(self, document_id: UUID) -> bool:
        """Whether a running process has the document in its queue or works on it."""
        row = (
            self._get_conn()
            .execute(
                "SELECT token FROM processing_attempts WHERE document_id = ?", (str(document_id),)
            )
            .fetchone()
        )
        return row is not None and _is_alive(row[0])

    def claim(self, document_id: UUID, attempt: str, *, require_current: bool = False) -> bool:
        """Take queued work, optionally only for the submission still named in the registry."""
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE documents SET extraction_status = 'processing', indexed_at = ? "
                "WHERE id = ? AND extraction_status = 'queued' AND status != 'deleted' "
                "AND (? OR EXISTS (SELECT 1 FROM processing_attempts "
                "WHERE document_id = documents.id AND token = ?))",
                (datetime.now(UTC).isoformat(), str(document_id), not require_current, attempt),
            )
            if cursor.rowcount == 1 and not require_current:
                self._record_attempt(conn, document_id, attempt)
        return cursor.rowcount == 1

    def release_attempt(self, document_id: UUID, attempt: str) -> None:
        """Let any process take the document again."""
        conn = self._get_conn()
        with conn:
            conn.execute(
                "DELETE FROM processing_attempts WHERE document_id = ? AND token = ?",
                (str(document_id), attempt),
            )

    def read_owned(self, document_id: UUID, attempt: str) -> Document | None:
        """Read a document that an attempt has claimed, unless it no longer owns it."""
        return self._read_document(self._OWNED, (str(document_id), attempt))

    def _update_owned(
        self,
        document: Document,
        attempt: str,
        known: tuple[str, ...] = ("content_hash",),
        **changes: Any,
    ) -> Document:
        """Change a document that an attempt owns, if the ``known`` columns are as it knows them.

        Raises:
            SourceChangedError: If that is not so, or another document has the new content
        """
        changes["indexed_at"] = datetime.now(UTC).isoformat()
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                f"UPDATE OR IGNORE documents SET {', '.join(f'{name} = ?' for name in changes)} "
                f"WHERE {self._OWNED} {' '.join(f'AND {name} IS ?' for name in known)}",
                (
                    *changes.values(),
                    str(document.id),
                    attempt,
                    *(getattr(document, name) for name in known),
                ),
            )
            updated = self.read(document.id) if cursor.rowcount == 1 else None
        if updated is None:
            raise SourceChangedError("Document was changed, deleted or queued again meanwhile")
        return updated

    def follow_content(
        self, document: Document, attempt: str, content_hash: str, size_bytes: int
    ) -> Document:
        """Register the content that the file of a document has by now."""
        return self._update_owned(
            document,
            attempt,
            ("content_hash", "path"),
            content_hash=content_hash,
            profiled_tables=0,
            size_bytes=size_bytes,
        )

    def complete_extraction(
        self, document: Document, attempt: str, content: ExtractedContent
    ) -> Document:
        """Record what was extracted from a document. Its indexing comes next."""
        return self._update_owned(
            document,
            attempt,
            extraction_status="extracted",
            extraction_error=None,
            title=content.title,
            page_count=content.page_count,
            word_count=content.word_count,
            profiled_tables=content.profiled_tables,
        )

    def complete_indexing(self, document: Document, attempt: str) -> Document:
        """Finish only for the registration whose points were published.

        A move or retirement can fail after publication but before this write.
        The worker must retry at the new location if it still owns the attempt.
        """
        return self._update_owned(
            document,
            attempt,
            ("content_hash", "path", "document_root"),
            extraction_status="indexed",
            extraction_error=None,
        )

    def end_processing_attempt(
        self, document_id: UUID, attempt: str, status: ExtractionStatus, error: str | None = None
    ) -> bool:
        """Record how an attempt ended short of indexing, if it still owns the document.

        The status is FAILED for the extraction, EXTRACTED for what follows it, or
        QUEUED if neither is to blame.
        """
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE documents SET extraction_status = ?, extraction_error = ?, indexed_at = ? "
                f"WHERE {self._OWNED}",
                (
                    status.value,
                    error,
                    datetime.now(UTC).isoformat(),
                    str(document_id),
                    attempt,
                ),
            )
        return cursor.rowcount == 1

    def mark_indexed(self, document: Document) -> bool:
        """Record that an extracted document is indexed, outside of a processing attempt.

        Not if it has got other content or was queued again meanwhile.
        """
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE documents SET extraction_status = 'indexed', extraction_error = NULL, "
                "title = COALESCE(?, title), page_count = COALESCE(?, page_count), "
                "word_count = COALESCE(?, word_count), profiled_tables = ?, indexed_at = ? "
                "WHERE id = ? AND content_hash = ? AND status != 'deleted' "
                "AND extraction_status IN ('extracted', 'indexed')",
                (
                    document.title,
                    document.page_count,
                    document.word_count,
                    document.profiled_tables,
                    datetime.now(UTC).isoformat(),
                    str(document.id),
                    document.content_hash,
                ),
            )
        return cursor.rowcount == 1

    def start_indexing(self, document: Document) -> str:
        """Take a document back to extracted until the index is up to date, as a new attempt.

        It is then resumed if that does not succeed.
        """
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE documents SET extraction_status = 'extracted', extraction_error = NULL, "
                "indexed_at = ?, word_count = ?, page_count = ? WHERE id = ? AND content_hash = ? "
                "AND status != 'deleted' AND extraction_status IN ('extracted', 'indexed')",
                (
                    datetime.now(UTC).isoformat(),
                    document.word_count,
                    document.page_count,
                    str(document.id),
                    document.content_hash,
                ),
            )
            if cursor.rowcount != 1:
                raise SourceChangedError("Document changed before it was indexed")
            return self._record_attempt(conn, document.id)

    def mark_unindexed(self, document_id: UUID) -> None:
        """Take an indexed document back to extracted while its points are written or removed.

        If that is cut short, the next scan or server then completes its index.
        """
        conn = self._get_conn()
        with conn:
            conn.execute(
                "UPDATE documents SET extraction_status = 'extracted', extraction_error = NULL "
                "WHERE id = ? AND extraction_status = 'indexed'",
                (str(document_id),),
            )

    @staticmethod
    def _queue_missing_index(conn: sqlite3.Connection, document_id: UUID) -> None:
        """A registration that survived removal of its points needs repair unless already busy."""
        conn.execute(
            "UPDATE documents SET extraction_status = 'queued' WHERE id = ? "
            "AND status != 'deleted' AND extraction_status = 'indexed'",
            (str(document_id),),
        )

    def mark_deleted(self, document: Document) -> bool:
        """Mark a document as deleted, unless its file or content is another one meanwhile."""
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE documents SET status = 'deleted', indexed_at = ? "
                "WHERE id = ? AND path = ? AND content_hash = ? "
                "AND document_root IS ? AND status = ?",
                (
                    datetime.now(UTC).isoformat(),
                    str(document.id),
                    document.path,
                    document.content_hash,
                    document.document_root,
                    document.status,
                ),
            )
            if cursor.rowcount:
                conn.execute(
                    "DELETE FROM processing_attempts WHERE document_id = ?", (str(document.id),)
                )
            else:
                self._queue_missing_index(conn, document.id)
        return cursor.rowcount == 1

    def update_tags(
        self,
        document_id: UUID,
        tags: list[str],
    ) -> Document:
        """
        Replace document tags.

        Args:
            document_id: Document UUID
            tags: New tag list

        Returns:
            Updated Document

        Raises:
            DocumentNotFoundError: If not found
            ValueError: If the tags exceed the configured limits
        """
        tags = normalize_tags(tags)
        self._require_document(document_id)

        conn = self._get_conn()
        with conn:
            conn.execute("DELETE FROM document_tags WHERE document_id = ?", (str(document_id),))
            self._insert_tags(conn, document_id, tags)
        return self._require_document(document_id)

    def delete(self, document_id: UUID, *, expected: Document | None = None) -> None:
        """
        Delete a document.

        Args:
            document_id: Document UUID
            expected: Registration whose index was just removed, if applicable

        Raises:
            DocumentNotFoundError: If not found
            SourceChangedError: If another writer changed the registration
        """
        conn = self._get_conn()
        with conn:
            if expected is None:
                cursor = conn.execute("DELETE FROM documents WHERE id = ?", (str(document_id),))
                if not cursor.rowcount:
                    raise DocumentNotFoundError(f"Document not found: {document_id}")
                return
            cursor = conn.execute(
                "DELETE FROM documents WHERE id = ? AND path = ? AND content_hash = ? "
                "AND document_root IS ? AND status = ?",
                (
                    str(document_id),
                    expected.path,
                    expected.content_hash,
                    expected.document_root,
                    expected.status,
                ),
            )
            if cursor.rowcount:
                return
            self._queue_missing_index(conn, document_id)
        raise SourceChangedError(f"Document changed during removal: {document_id}. Try again")

    def replace_visuals(self, document_id: UUID, rows: list[DocumentVisual]) -> None:
        """Replace all visuals atomically, rejecting rows for another document."""
        if any(row.document_id != str(document_id) for row in rows):
            raise ValueError("Visual document ID does not match")
        conn = self._get_conn()
        with conn:
            conn.execute("DELETE FROM document_visuals WHERE document_id = ?", (str(document_id),))
            conn.executemany(
                "INSERT INTO document_visuals (document_id, page_number, media_sha256, mime, "
                "width, height, status, indexed_at, content_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def delete_stale_visuals(self, document_id: UUID, content_hash: str) -> int:
        """Delete visual rows belonging to other content versions."""
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "DELETE FROM document_visuals WHERE document_id = ? AND content_hash != ?",
                (str(document_id), content_hash),
            )
        return int(cursor.rowcount)

    def revert_to_extracted(self, document: Document, error: str) -> bool:
        """Take an indexed document back to extracted, unless others have changed it meanwhile."""
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE documents SET extraction_status = 'extracted', extraction_error = ?, "
                "indexed_at = ? "
                "WHERE id = ? AND content_hash = ? AND indexed_at = ? "
                "AND extraction_status = 'indexed'",
                (
                    error,
                    datetime.now(UTC).isoformat(),
                    str(document.id),
                    document.content_hash,
                    document.indexed_at.isoformat(),
                ),
            )
        return bool(cursor.rowcount)

    def get_visual(self, document_id: UUID, page_number: int) -> DocumentVisual | None:
        """The recorded visual for one page, if any."""
        row = (
            self._get_conn()
            .execute(
                "SELECT * FROM document_visuals WHERE document_id = ? AND page_number = ?",
                (str(document_id), page_number),
            )
            .fetchone()
        )
        return DocumentVisual(*row) if row else None

    def list_visuals(self, document_id: UUID) -> list[DocumentVisual]:
        """Every recorded visual of a document, in page order."""
        rows = self._get_conn().execute(
            "SELECT * FROM document_visuals WHERE document_id = ? ORDER BY page_number",
            (str(document_id),),
        )
        return [DocumentVisual(*row) for row in rows]

    def delete_visuals(self, document_id: UUID) -> int:
        """Forget every recorded visual of a document."""
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "DELETE FROM document_visuals WHERE document_id = ?", (str(document_id),)
            )
        return int(cursor.rowcount)

    def count_visuals(self) -> dict[str, int]:
        """Visual totals: indexed pages and the documents they belong to."""
        pages, documents = (
            self._get_conn()
            .execute("SELECT COUNT(*), COUNT(DISTINCT document_id) FROM document_visuals")
            .fetchone()
        )
        return {"pages": int(pages), "documents": int(documents)}

    def query(
        self,
        doc_type: DocumentType | None = None,
        status: DocumentStatus | None = None,
        extraction_status: ExtractionStatus | None = None,
        document_root: str | None = None,
        tags: list[str] | None = None,
        limit: int = 50,
    ) -> list[Document]:
        """
        Query documents by criteria.

        Args:
            doc_type: Filter by document type
            status: Filter by status
            extraction_status: Filter by extraction status
            document_root: Filter by root directory
            tags: Filter by tags (all must match)
            limit: Maximum results

        Returns:
            List of matching Documents
        """
        conn = self._get_conn()

        query = "SELECT id FROM documents WHERE 1=1"
        params: list[Any] = []

        if doc_type:
            query += " AND doc_type = ?"
            params.append(doc_type.value)

        if status:
            query += " AND status = ?"
            params.append(status.value)

        if extraction_status:
            query += " AND extraction_status = ?"
            params.append(extraction_status.value)

        if document_root:
            query += " AND document_root = ?"
            params.append(document_root)

        if tags:
            # All tags must match
            for tag in tags:
                query += """
                    AND id IN (
                        SELECT document_id FROM document_tags WHERE tag = ?
                    )
                """
                params.append(tag.lower().strip())

        query += " ORDER BY indexed_at DESC LIMIT ?"
        params.append(limit)

        cursor = conn.execute(query, params)
        return [doc for row in cursor.fetchall() if (doc := self.read(UUID(row[0]))) is not None]

    def list_summaries(
        self,
        doc_type: str | DocumentType | None = None,
        status: DocumentStatus | None = None,
        extraction_status: ExtractionStatus | None = None,
        document_root: str | None = None,
        tags: list[str] | None = None,
        limit: int = 50,
    ) -> list[DocumentSummary]:
        """
        List documents as lightweight summaries.

        Args:
            doc_type: Filter by document type (string or enum)
            status: Filter by status. None leaves out deleted documents.
            extraction_status: Filter by extraction status
            document_root: Filter by root directory
            tags: Filter by tags (all must match)
            limit: Maximum results

        Returns:
            List of DocumentSummary objects
        """
        conn = self._get_conn()

        query = f"SELECT {self._SUMMARY_COLUMNS} FROM documents WHERE 1=1"
        params: list[Any] = []

        if doc_type:
            doc_type_value = doc_type.value if isinstance(doc_type, DocumentType) else doc_type
            query += " AND doc_type = ?"
            params.append(doc_type_value)

        if status:
            query += " AND status = ?"
            params.append(status.value)
        else:
            query += " AND status != 'deleted'"

        if extraction_status:
            query += " AND extraction_status = ?"
            params.append(extraction_status.value)

        if document_root:
            query += " AND document_root = ?"
            params.append(document_root)

        if tags:
            for tag in tags:
                query += """
                    AND id IN (
                        SELECT document_id FROM document_tags WHERE tag = ?
                    )
                """
                params.append(tag.lower().strip())

        query += " ORDER BY indexed_at DESC LIMIT ?"
        params.append(limit)

        cursor = conn.execute(query, params)
        return [self._row_to_summary(conn, row) for row in cursor.fetchall()]

    def _row_to_summary(self, conn: sqlite3.Connection, row: tuple) -> DocumentSummary:
        """Build a DocumentSummary from a row selected with _SUMMARY_COLUMNS.

        Shared by list_summaries and iter_summaries so the two can never drift
        in column order or field mapping.
        """
        doc_id = UUID(row[0])
        return DocumentSummary(
            id=doc_id,
            path=row[1],
            content_hash=row[2],
            filename=row[3],
            doc_type=DocumentType(row[4]),
            title=row[5],
            size_bytes=row[6],
            tags=self._get_tags(conn, doc_id),
            status=DocumentStatus(row[7]),
            extraction_status=ExtractionStatus(row[8]),
            indexed_at=datetime.fromisoformat(row[9]),
        )

    def _read_summary(self, document_id: UUID) -> DocumentSummary | None:
        """Read one document as a lightweight summary, or None if the row is
        gone (deleted between an id snapshot and this read).

        The summary sibling of ``read``: it does not raise
        DocumentNotFoundError, so iter_summaries can treat a vanished row as a
        skip rather than an error.
        """
        conn = self._get_conn()
        cursor = conn.execute(
            f"SELECT {self._SUMMARY_COLUMNS} FROM documents WHERE id = ?",
            (str(document_id),),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_summary(conn, row)

    def iter_summaries(
        self,
        document_root: str | None = None,
        status: DocumentStatus | None = None,
    ) -> Iterator[DocumentSummary]:
        """Iterate over matching documents as lightweight summaries, uncapped.

        Unlike ``list_summaries`` (which takes a row ``limit``, default 50),
        this yields the entire matching set, so callers that must reconcile
        every registered document under a root -- scan_root's deletion pass and
        remove_document_root -- are never silently capped below the scanner's
        MAX_FILES_PER_ROOT operating range.

        Mirrors ``iter_all``'s streaming/error discipline: the id list is
        snapshotted up front and each summary is read lazily. A row that
        vanished between the snapshot and its read is skipped; a malformed
        stored row is skipped with a warning; a systemic ``sqlite3.Error`` (e.g.
        a locked database) propagates rather than masquerading as an empty
        baseline (which would let the scanner delete live documents).

        Args:
            document_root: If given, only yield documents under this root.
            status: If given, only yield documents in this status.

        Yields:
            DocumentSummary for each readable matching document.
        """
        conn = self._get_conn()
        query = "SELECT id FROM documents WHERE 1=1"
        params: list[Any] = []
        if document_root:
            query += " AND document_root = ?"
            params.append(document_root)
        if status:
            query += " AND status = ?"
            params.append(status.value)
        query += " ORDER BY indexed_at DESC"

        cursor = conn.execute(query, params)
        for row in cursor.fetchall():
            doc_id_str = row[0]
            try:
                summary = self._read_summary(UUID(doc_id_str))
            except sqlite3.Error:
                # Systemic DB failure (e.g. database is locked). Must NOT be
                # swallowed as one bad row: an empty baseline would let the
                # scanner delete every live document. Fail loud.
                raise
            except (ValueError, KeyError, TypeError):
                # Malformed stored row (bad uuid/enum/date). Skip just this one.
                logger.warning(
                    "Skipping unreadable document %s during iter_summaries",
                    doc_id_str,
                    exc_info=True,
                )
                continue
            if summary is None:
                # Deleted between the id snapshot and this read; skip it.
                logger.debug(
                    "Document %s vanished during iter_summaries, skipping",
                    doc_id_str,
                )
                continue
            yield summary

    def _row_to_document(self, row: tuple, conn: sqlite3.Connection) -> Document:
        """Convert database row to Document."""
        doc_id = UUID(row[0])
        tags = self._get_tags(conn, doc_id)

        return Document(
            id=doc_id,
            content_hash=row[1],
            path=row[2],
            filename=row[3],
            doc_type=DocumentType(row[4]),
            title=row[5],
            size_bytes=row[6],
            page_count=row[7],
            word_count=row[8],
            document_root=row[9],
            status=DocumentStatus(row[10]),
            extraction_status=ExtractionStatus(row[11]),
            extraction_error=row[12],
            indexed_at=datetime.fromisoformat(row[13]),
            last_verified=datetime.fromisoformat(row[14]) if row[14] else None,
            created_at=datetime.fromisoformat(row[15]),
            profiled_tables=row[16],
            tags=tags,
        )

    def _get_tags(self, conn: sqlite3.Connection, document_id: UUID) -> list[str]:
        """Get tags for a document."""
        cursor = conn.execute(
            "SELECT tag FROM document_tags WHERE document_id = ? ORDER BY tag",
            (str(document_id),),
        )
        return [row[0] for row in cursor.fetchall()]

    # Document roots management

    def add_root(
        self,
        path: str,
        name: str | None = None,
        recursive: bool = True,
        enabled: bool = True,
    ) -> DocumentRoot:
        """
        Add a document root directory.

        Args:
            path: Directory path
            name: Optional friendly name
            recursive: Whether to scan subdirectories
            enabled: Whether scanning is enabled

        Returns:
            DocumentRoot
        """
        conn = self._get_conn()
        with conn:
            conn.execute(
                "INSERT INTO document_roots (path, name, recursive, enabled, added_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(path) DO NOTHING",
                (path, name, recursive, enabled, datetime.now(UTC).isoformat()),
            )
            root = self.get_root(path)
            assert root is not None
            return root

    def get_root(self, path: str) -> DocumentRoot | None:
        """
        Get a document root by path.

        Args:
            path: Directory path

        Returns:
            DocumentRoot if found, None otherwise
        """
        conn = self._get_conn()
        cursor = conn.execute(
            """SELECT path, name, recursive, enabled, added_at, last_scanned, file_count
               FROM document_roots WHERE path = ?""",
            (path,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        return DocumentRoot(
            path=row[0],
            name=row[1],
            recursive=bool(row[2]),
            enabled=bool(row[3]),
            added_at=datetime.fromisoformat(row[4]),
            last_scanned=datetime.fromisoformat(row[5]) if row[5] else None,
            file_count=row[6] or 0,
        )

    def list_roots(self) -> list[DocumentRoot]:
        """List all document roots."""
        conn = self._get_conn()
        cursor = conn.execute(
            """SELECT path, name, recursive, enabled, added_at, last_scanned, file_count
               FROM document_roots ORDER BY path"""
        )

        return [
            DocumentRoot(
                path=row[0],
                name=row[1],
                recursive=bool(row[2]),
                enabled=bool(row[3]),
                added_at=datetime.fromisoformat(row[4]),
                last_scanned=datetime.fromisoformat(row[5]) if row[5] else None,
                file_count=row[6] or 0,
            )
            for row in cursor.fetchall()
        ]

    def update_root_scan(self, path: str, file_count: int) -> None:
        """
        Update root after scanning.

        Args:
            path: Root path
            file_count: Number of files found
        """
        conn = self._get_conn()
        conn.execute(
            "UPDATE document_roots SET last_scanned = ?, file_count = ? WHERE path = ?",
            (datetime.now(UTC).isoformat(), file_count, path),
        )
        conn.commit()

    def remove_root(self, path: str, *, if_empty: bool = False) -> bool:
        """
        Remove a document root.

        Args:
            path: Directory path
            if_empty: Keep the root if it still owns any documents
        """
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "DELETE FROM document_roots WHERE path = ? AND "
                "(? OR NOT EXISTS (SELECT 1 FROM documents WHERE document_root = ?))",
                (path, not if_empty, path),
            )
            return cursor.rowcount == 1

    def count(self, *, document_root: str | None = None) -> int:
        """Count registrations, including rows that cannot be decoded."""
        conn = self._get_conn()
        if document_root is not None:
            cursor = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE document_root = ?", (document_root,)
            )
        else:
            cursor = conn.execute("SELECT COUNT(*) FROM documents")
        return int(cursor.fetchone()[0])

    def queue_counts(self) -> dict[str, int]:
        """Count the documents in each processing state, except those of deleted files."""
        rows = self._get_conn().execute(
            "SELECT extraction_status, COUNT(*) FROM documents WHERE status != 'deleted' "
            "GROUP BY extraction_status"
        )
        return dict(rows)

    def count_profiled_tables(self) -> int:
        row = self._get_conn().execute(
            "SELECT SUM(profiled_tables) FROM documents "
            "WHERE status != 'deleted' AND extraction_status = 'indexed'"
        ).fetchone()
        return int(row[0] or 0)

    def list_indexed(self) -> dict[str, bool]:
        """Whether each document that should be in the index has text, by ID, the latest first."""
        rows = self._get_conn().execute(
            "SELECT id, doc_type != 'image' AND COALESCE(word_count, 0) > 0 FROM documents "
            "WHERE status != 'deleted' AND extraction_status = 'indexed' ORDER BY indexed_at DESC"
        )
        return {document_id: bool(has_text) for document_id, has_text in rows}

    def iter_all(
        self,
        extraction_status: ExtractionStatus | Collection[ExtractionStatus] | None = None,
    ) -> Iterator[Document]:
        """
        Iterate over every document, optionally filtered by extraction status.

        Unlike ``query()`` and ``list_summaries()`` (which default to a 50-row
        limit), this yields the entire matching corpus, so callers that must
        process all documents (index_all in particular) are never silently
        capped.

        ``extraction_status`` accepts a single status, a collection of statuses
        (matched as a SQL ``IN`` set, e.g. force-reindex enumerating both
        EXTRACTED and INDEXED documents), or None for the whole corpus. An empty
        collection matches nothing.

        The id list is snapshotted up front and each document is read lazily.
        A document that cannot be loaded (deleted by another writer between the
        snapshot and its read, or a malformed stored row) is skipped rather
        than aborting iteration over the rest. A failure of the initial id
        query itself is not swallowed: it propagates, so a systemic read
        failure such as a locked database stays loud instead of masquerading
        as an empty corpus.

        Args:
            extraction_status: If given, only yield documents in this state (or,
                for a collection, any of these states).

        Yields:
            Document for each readable document.
        """
        conn = self._get_conn()
        if extraction_status is None:
            cursor = conn.execute("SELECT id FROM documents ORDER BY indexed_at DESC")
        elif isinstance(extraction_status, ExtractionStatus):
            cursor = conn.execute(
                "SELECT id FROM documents WHERE extraction_status = ? ORDER BY indexed_at DESC",
                (extraction_status.value,),
            )
        else:
            statuses = list(extraction_status)
            if not statuses:
                # Empty collection matches nothing; ``IN ()`` is invalid SQL.
                return
            placeholders = ", ".join("?" for _ in statuses)
            cursor = conn.execute(
                f"SELECT id FROM documents WHERE extraction_status IN ({placeholders}) "
                "ORDER BY indexed_at DESC",
                tuple(status.value for status in statuses),
            )

        for row in cursor.fetchall():
            try:
                document = self.read(UUID(row[0]))
            except sqlite3.Error:
                # Systemic DB failure (e.g. database is locked). Must NOT be
                # swallowed as a single bad row: that would yield a partial
                # corpus and let a force reindex delete points for everything
                # that failed to load. Fail loud.
                raise
            except (ValueError, KeyError, TypeError):
                # Malformed stored row (bad uuid/enum/date). Skip just this
                # document rather than aborting iteration over the rest.
                logger.warning(
                    "Skipping unreadable document %s during iter_all",
                    row[0],
                    exc_info=True,
                )
                continue
            if document is None:
                # Deleted between the id snapshot and this read; skip it.
                logger.debug("Document %s vanished during iter_all, skipping", row[0])
                continue
            yield document

    def get_by_path(self, path: str) -> Document | None:
        """
        Get the document registered for a file path.

        Args:
            path: Absolute file path

        Returns:
            Document if found, None otherwise. Of several, for contents that the
            file had one after the other, the latest that is not deleted.
        """
        return self._read_document(
            "path = ? ORDER BY status = 'deleted', created_at DESC LIMIT 1",
            (path,),
        )

    def list_present(self, path: str) -> list[UUID]:
        """IDs of the documents of a file path that are not deleted, normally one at most."""
        rows = self._get_conn().execute(
            "SELECT id FROM documents WHERE path = ? AND status != 'deleted'", (path,)
        )
        return [UUID(row[0]) for row in rows]
