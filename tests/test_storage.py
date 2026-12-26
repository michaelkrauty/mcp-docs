"""Tests for document storage."""

import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from mcp_docs.models import (
    Document,
    DocumentStatus,
    DocumentType,
    ExtractedContent,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, _process_key, compute_file_hash


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def store(temp_dir: Path):
    """Create a temporary DocumentStore."""
    db_path = temp_dir / "test_docs.db"
    store = DocumentStore(db_path=db_path)
    yield store
    store.close()


@pytest.fixture
def sample_file(temp_dir: Path) -> Path:
    """Create a sample text file for testing."""
    file_path = temp_dir / "sample.txt"
    file_path.write_text("Hello, World! This is a test document.")
    return file_path


@pytest.fixture
def sample_pdf(temp_dir: Path) -> Path:
    """Create a sample PDF path (not a real PDF)."""
    file_path = temp_dir / "sample.pdf"
    file_path.write_bytes(b"%PDF-1.4 fake pdf content for testing")
    return file_path


class TestComputeFileHash:
    """Tests for compute_file_hash function."""

    def test_consistent_hash(self, sample_file: Path) -> None:
        """Same content produces same hash."""
        hash1 = compute_file_hash(sample_file)
        hash2 = compute_file_hash(sample_file)
        assert hash1 == hash2

    def test_different_content_different_hash(self, temp_dir: Path) -> None:
        """Different content produces different hash."""
        file1 = temp_dir / "file1.txt"
        file2 = temp_dir / "file2.txt"
        file1.write_text("Content A")
        file2.write_text("Content B")

        hash1 = compute_file_hash(file1)
        hash2 = compute_file_hash(file2)
        assert hash1 != hash2

    def test_hash_is_sha256(self, sample_file: Path) -> None:
        """Hash is a valid SHA-256 hex string."""
        file_hash = compute_file_hash(sample_file)
        assert len(file_hash) == 64  # SHA-256 produces 64 hex chars
        assert all(c in "0123456789abcdef" for c in file_hash)


class TestDocumentStoreBasic:
    """Basic DocumentStore tests."""

    def test_register_document(self, store: DocumentStore, sample_file: Path) -> None:
        """Can register a new document."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash)

        assert doc.id is not None
        assert isinstance(doc.id, UUID)
        assert doc.content_hash == content_hash
        assert doc.path == str(sample_file)
        assert doc.filename == "sample.txt"
        assert doc.doc_type == DocumentType.TXT
        assert doc.status == DocumentStatus.ACTIVE
        assert doc.extraction_status == ExtractionStatus.QUEUED

    def test_register_with_tags(self, store: DocumentStore, sample_file: Path) -> None:
        """Can register a document with tags."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash, tags=["test", "sample"])

        assert set(doc.tags) == {"test", "sample"}

    def test_register_drops_blank_tags(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        """A whitespace-only/empty tag is dropped at registration, matching
        update_tags (which guards `if normalized:`); otherwise register would
        store an empty-string tag that update_tags filters out."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash, tags=["Finance", "  ", ""])

        assert set(doc.tags) == {"finance"}

    def test_read_document(self, store: DocumentStore, sample_file: Path) -> None:
        """Can read a registered document."""
        content_hash = compute_file_hash(sample_file)
        created = store.register(sample_file, content_hash)

        doc = store.read(created.id)
        assert doc is not None
        assert doc.id == created.id
        assert doc.content_hash == content_hash

    def test_read_nonexistent(self, store: DocumentStore) -> None:
        """Reading nonexistent document returns None."""
        fake_id = UUID("00000000-0000-0000-0000-000000000000")
        doc = store.read(fake_id)
        assert doc is None

    def test_get_by_hash(self, store: DocumentStore, sample_file: Path) -> None:
        """Can retrieve document by content hash."""
        content_hash = compute_file_hash(sample_file)
        created = store.register(sample_file, content_hash)

        doc = store.get_by_hash(content_hash)
        assert doc is not None
        assert doc.id == created.id

    def test_get_by_hash_not_found(self, store: DocumentStore) -> None:
        """get_by_hash returns None for unknown hash."""
        doc = store.get_by_hash("0" * 64)
        assert doc is None


class TestDocumentStoreUpdate:
    """Tests for document updates."""

    def test_update_status(self, store: DocumentStore, sample_file: Path) -> None:
        """Can update document status."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash)

        updated = store.update(doc.id, status=DocumentStatus.MODIFIED)
        assert updated.status == DocumentStatus.MODIFIED

    def test_update_extraction_status(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        """Can update extraction status."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash)

        updated = store.update(doc.id, extraction_status=ExtractionStatus.EXTRACTED)
        assert updated.extraction_status == ExtractionStatus.EXTRACTED

    def test_update_tags(self, store: DocumentStore, sample_file: Path) -> None:
        """Can update document tags."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash, tags=["old"])

        store.update_tags(doc.id, ["new1", "new2"])
        updated = store.read(doc.id)
        assert set(updated.tags) == {"new1", "new2"}

    def test_update_multiple_fields(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        """Can update multiple fields at once."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash)

        updated = store.update(
            doc.id,
            title="New Title",
            page_count=5,
            word_count=100,
        )
        assert updated.title == "New Title"
        assert updated.page_count == 5
        assert updated.word_count == 100

    def test_update_filename(self, store: DocumentStore, sample_file: Path) -> None:
        """Can update the stored basename (for rename-moves)."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash)
        assert doc.filename == "sample.txt"

        updated = store.update(doc.id, filename="renamed.txt")
        assert updated.filename == "renamed.txt"
        assert store.read(doc.id).filename == "renamed.txt"


class TestDocumentStoreDelete:
    """Tests for document deletion."""

    def test_delete_document(self, store: DocumentStore, sample_file: Path) -> None:
        """Can delete a document."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash)

        store.delete(doc.id)
        assert store.read(doc.id) is None

    def test_delete_removes_tags(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        """Deleting document removes its tags."""
        content_hash = compute_file_hash(sample_file)
        doc = store.register(sample_file, content_hash, tags=["test"])

        store.delete(doc.id)
        # Tags should be cleaned up (cascade delete)
        assert store.read(doc.id) is None


class TestDocumentStoreQuery:
    """Tests for document queries."""

    def test_list_summaries(self, store: DocumentStore, temp_dir: Path) -> None:
        """Can list document summaries."""
        # Create multiple files
        for i in range(3):
            path = temp_dir / f"file{i}.txt"
            path.write_text(f"Content {i}")
            store.register(path, compute_file_hash(path))

        summaries = store.list_summaries()
        assert len(summaries) == 3

    def test_list_summaries_with_tag_filter(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """Can filter summaries by tag."""
        path1 = temp_dir / "file1.txt"
        path2 = temp_dir / "file2.txt"
        path1.write_text("Content 1")
        path2.write_text("Content 2")

        store.register(path1, compute_file_hash(path1), tags=["important"])
        store.register(path2, compute_file_hash(path2), tags=["other"])

        summaries = store.list_summaries(tags=["important"])
        assert len(summaries) == 1
        assert "important" in summaries[0].tags

    def test_list_summaries_limit(self, store: DocumentStore, temp_dir: Path) -> None:
        """List respects limit parameter."""
        for i in range(10):
            path = temp_dir / f"file{i}.txt"
            path.write_text(f"Content {i}")
            store.register(path, compute_file_hash(path))

        summaries = store.list_summaries(limit=5)
        assert len(summaries) == 5


class TestDocumentRoots:
    """Tests for document root management."""

    def test_add_root(self, store: DocumentStore, temp_dir: Path) -> None:
        """Can add a document root."""
        root = store.add_root(str(temp_dir))

        assert root.path == str(temp_dir)
        assert root.file_count == 0
        assert root.last_scanned is None

    def test_list_roots(self, store: DocumentStore, temp_dir: Path) -> None:
        """Can list document roots."""
        store.add_root(str(temp_dir))

        roots = store.list_roots()
        assert len(roots) == 1
        assert roots[0].path == str(temp_dir)

    def test_get_root(self, store: DocumentStore, temp_dir: Path) -> None:
        """Can get a specific root."""
        store.add_root(str(temp_dir))

        root = store.get_root(str(temp_dir))
        assert root is not None
        assert root.path == str(temp_dir)

    def test_update_root_scan(self, store: DocumentStore, temp_dir: Path) -> None:
        """Can update root scan info."""
        store.add_root(str(temp_dir))

        store.update_root_scan(str(temp_dir), file_count=10)
        root = store.get_root(str(temp_dir))

        assert root.file_count == 10
        assert root.last_scanned is not None

    def test_remove_root(self, store: DocumentStore, temp_dir: Path) -> None:
        """Can remove a document root."""
        store.add_root(str(temp_dir))
        store.remove_root(str(temp_dir))

        assert store.get_root(str(temp_dir)) is None


class TestConcurrentRegistration:
    """Regression tests for concurrent document registration.

    HIGH-3: The register() method had a TOCTOU race condition where concurrent
    calls could cause duplicate entries or constraint violations. Fixed by
    using INSERT OR IGNORE with SQLite's UNIQUE constraint on content_hash.
    """

    def test_register_returns_same_document_for_duplicate_hash(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        """Registering same file twice returns same document (no duplicates)."""
        content_hash = compute_file_hash(sample_file)

        doc1 = store.register(sample_file, content_hash)
        doc2 = store.register(sample_file, content_hash)

        # Should return same document, not create duplicate
        assert doc1.id == doc2.id
        assert doc1.content_hash == doc2.content_hash

    def test_failed_tag_write_rolls_back_registration(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        conn = store._get_conn()
        conn.execute("""
            CREATE TEMP TRIGGER fail_tag BEFORE INSERT ON document_tags WHEN NEW.tag = 'bad'
            BEGIN SELECT RAISE(ABORT, 'tag write failed'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="tag write failed"):
            store.register(sample_file, tags=["first", "bad"])
        assert not conn.in_transaction and store.count() == 0
        other = DocumentStore(store.db_path)
        try:
            assert other.register(sample_file, tags=["second"]).tags == ["second"]
        finally:
            other.close()

    @pytest.mark.parametrize("concurrent", ["newer", "duplicate"])
    def test_late_modification_never_mixes_two_versions(
        self, store: DocumentStore, sample_file: Path, concurrent: str
    ) -> None:
        observed = store.register(sample_file)
        other = DocumentStore(store.db_path)
        try:
            if concurrent == "newer":
                other.update(observed.id, content_hash="newer")
            else:
                copy = sample_file.with_name("copy.txt")
                copy.write_text("same content")
                other.register(copy, content_hash="collision")
            current = other.read(observed.id)
            with pytest.raises(SourceChangedError):
                store.update(
                    observed.id,
                    expected=observed,
                    content_hash="collision",
                    size_bytes=1,
                    extraction_status=ExtractionStatus.QUEUED,
                )
            assert not store._get_conn().in_transaction
            assert other.read(observed.id) == current
        finally:
            other.close()

    def test_concurrent_registration_no_duplicates(
        self, temp_dir: Path
    ) -> None:
        """Concurrent registration of same file doesn't create duplicates.

        Regression test for HIGH-3 TOCTOU race condition.
        """
        import concurrent.futures

        # Create a dedicated store for this test
        db_path = temp_dir / "concurrent_test.db"
        store = DocumentStore(db_path=db_path)

        # Create test file
        test_file = temp_dir / "concurrent_test.txt"
        test_file.write_text("Content for concurrent test")
        content_hash = compute_file_hash(test_file)

        # Define registration function
        def register_doc():
            return store.register(test_file, content_hash)

        # Run multiple concurrent registrations
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(register_doc) for _ in range(10)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        # All should return the same document ID (no duplicates created)
        doc_ids = {doc.id for doc in results}
        assert len(doc_ids) == 1, f"Expected 1 unique document, got {len(doc_ids)}"

        # Verify only one document exists in DB
        all_docs = store.query()
        matching = [d for d in all_docs if d.content_hash == content_hash]
        assert len(matching) == 1, f"Expected 1 document in DB, got {len(matching)}"

        store.close()

    def test_register_updates_path_on_file_move(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """Registering moved file updates path, not creates duplicate."""
        # Create file at location A
        file_a = temp_dir / "subdir_a" / "file.txt"
        file_a.parent.mkdir()
        file_a.write_text("Same content")
        content_hash = compute_file_hash(file_a)

        # Register at location A
        doc1 = store.register(file_a, content_hash)
        original_id = doc1.id

        # "Move" file to location B (same content, different path)
        file_b = temp_dir / "subdir_b" / "file.txt"
        file_b.parent.mkdir()
        file_b.write_text("Same content")
        # Content hash is same

        # Register at location B
        doc2 = store.register(file_b, content_hash)

        # Should be same document with updated path
        assert doc2.id == original_id
        assert doc2.path == str(file_b)


class TestGetByPath:
    def test_returns_the_latest_document_of_a_path(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        """Releases before 3.0 registered a changed file as another document."""
        assert store.get_by_path(str(sample_file)) is None
        first = store.register(sample_file, "hash-1")
        latest = store.register(sample_file, "hash-2")
        assert store.get_by_path(str(sample_file)) == latest
        store.update(latest.id, status=DocumentStatus.DELETED)
        assert store.get_by_path(str(sample_file)) == first


class TestTagLimits:
    def test_tags_are_normalized_before_they_are_counted(
        self, store: DocumentStore, sample_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "max_tags_per_document", 2)
        doc = store.register(sample_file, tags=["B", " b ", "", "a"])
        assert doc.tags == ["a", "b"]
        with pytest.raises(ValueError, match="3 tags exceed the limit of 2"):
            store.update_tags(doc.id, ["a", "b", "c"])
        assert store.read(doc.id).tags == ["a", "b"]

    def test_long_tags_are_rejected(self, store: DocumentStore, sample_file: Path) -> None:
        longest = "x" * settings.max_tag_length
        with pytest.raises(ValueError, match=f"limit of {settings.max_tag_length} characters"):
            store.register(sample_file, tags=["ok", f"{longest}x"])
        assert store.count() == 0  # Nothing was registered without its tags.
        assert store.register(sample_file, tags=[longest]).tags == [longest]


class TestProcessingAttempts:
    """Processes share the registry, so each must know what the others work on."""

    @pytest.fixture
    def doc(self, store: DocumentStore, sample_file: Path) -> Document:
        return store.register(sample_file)

    @staticmethod
    def _owner(store: DocumentStore, doc: Document, attempt: str) -> None:
        conn = store._get_conn()
        with conn:
            conn.execute(
                "UPDATE processing_attempts SET token = ? WHERE document_id = ?",
                (attempt, str(doc.id)),
            )

    def test_only_one_process_can_claim(self, store: DocumentStore, doc: Document) -> None:
        other = DocumentStore(store.db_path)
        try:
            ours, theirs = store.mark_queued(doc.id), other.mark_queued(doc.id)
            assert ours and theirs and ours != theirs
            assert store.claim(doc.id, ours)
            assert not other.claim(doc.id, theirs)
            assert not store.claim(uuid4(), ours)
            ours = store.mark_queued(doc.id)
            store.update(doc.id, status=DocumentStatus.DELETED)
            assert not store.claim(doc.id, ours)
            # The one that came too late does not touch the attempt of the other.
            other.release_attempt(doc.id, theirs)
            assert store.is_being_processed(doc.id)
        finally:
            other.close()

    def test_only_one_recovery_takes_a_waiting_document(
        self, store: DocumentStore, doc: Document
    ) -> None:
        ready = threading.Barrier(2)

        def recover() -> str | None:
            other = DocumentStore(store.db_path)
            try:
                assert not other.is_being_processed(doc.id)
                ready.wait(timeout=10)
                return other.mark_queued(doc.id, previous=ExtractionStatus.QUEUED)
            finally:
                other.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(recover) for _ in range(2)]
            attempts = [f.result() for f in futures]
        assert attempts.count(None) == 1
        assert store.is_being_processed(doc.id)

    def test_liveness_of_the_owner(self, store: DocumentStore, doc: Document) -> None:
        assert not store.is_being_processed(doc.id)  # Registered, but nobody took it.
        attempt = store.mark_queued(doc.id)
        assert store.is_being_processed(doc.id)
        assert store.claim(doc.id, attempt)
        content = ExtractedContent(text="", title=None, page_count=1, word_count=0)
        assert store.complete_extraction(store.read(doc.id), attempt, content)
        assert store.is_being_processed(doc.id)  # Its indexing is still to come.
        store.release_attempt(doc.id, attempt)
        assert not store.is_being_processed(doc.id)

        store.mark_queued(doc.id)
        with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as process:
            owner = _process_key(process.pid)
            self._owner(store, doc, f"{owner}:attempt")
            assert store.is_being_processed(doc.id)
            if Path("/proc/self/stat").exists():  # After a restart, say, IDs start over.
                self._owner(store, doc, f"{owner}0:attempt")
                assert not store.is_being_processed(doc.id)
                self._owner(store, doc, f"{owner}:attempt")
                process.stdin.close()
                os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
                assert not store.is_being_processed(doc.id)  # Its parent has yet to notice.
            else:
                process.stdin.close()
        self._owner(store, doc, f"{owner}:attempt")
        assert not store.is_being_processed(doc.id)
        # Releases before 3.0 did not record the process.
        self._owner(store, doc, str(uuid4()))
        assert not store.is_being_processed(doc.id)

    def test_queueing_depends_on_the_expected_status(
        self, store: DocumentStore, doc: Document
    ) -> None:
        store.update(doc.id, extraction_status=ExtractionStatus.FAILED, extraction_error="boom")
        assert not store.mark_queued(doc.id, previous=ExtractionStatus.PROCESSING)
        assert store.read(doc.id).extraction_error == "boom"
        assert store.mark_queued(doc.id, previous=ExtractionStatus.FAILED)
        queued = store.read(doc.id)
        assert (queued.extraction_status, queued.extraction_error) == ("queued", None)
        assert not store.mark_queued(uuid4())

    @pytest.mark.parametrize("meanwhile", ["changed", "queued", "claimed", "deleted"])
    def test_an_attempt_that_is_too_late_changes_nothing(
        self, store: DocumentStore, doc: Document, meanwhile: str
    ) -> None:
        content = ExtractedContent(text="old", title="Old", page_count=1, word_count=1)
        late = store.mark_queued(doc.id)
        assert store.claim(doc.id, late)
        if meanwhile == "changed":  # Whoever has registered the change will queue it next.
            store.update(doc.id, content_hash="new", extraction_status=ExtractionStatus.QUEUED)
        elif meanwhile == "deleted":
            store.update(doc.id, status=DocumentStatus.DELETED)
        else:
            newer = store.mark_queued(doc.id)
            if meanwhile == "claimed":
                assert store.claim(doc.id, newer)
        current = store.read(doc.id)

        assert store.read_owned(doc.id, late) is None
        for write, *arguments in (
            (store.follow_content, "late", 1),
            (store.complete_extraction, content),
            (store.complete_indexing,),
        ):
            with pytest.raises(SourceChangedError):
                write(doc, late, *arguments)
        assert not store.end_processing_attempt(doc.id, late, ExtractionStatus.FAILED, "late")
        store.release_attempt(doc.id, late)
        assert store.read(doc.id) == current
        if meanwhile == "queued":
            assert store.claim(doc.id, newer)
        if meanwhile in ("queued", "claimed"):
            assert store.read_owned(doc.id, newer)

    def test_an_attempt_records_what_it_has_read(
        self, store: DocumentStore, doc: Document, temp_dir: Path
    ) -> None:
        content = ExtractedContent(text="new", title="New", page_count=1, word_count=1)
        attempt = store.mark_queued(doc.id)
        assert store.claim(doc.id, attempt)
        changed = store.follow_content(doc, attempt, "new", 3)
        assert (changed.content_hash, changed.size_bytes) == ("new", 3)
        with pytest.raises(SourceChangedError):
            store.complete_extraction(doc, attempt, content)
        # Another document may have the content by now.
        (temp_dir / "other.txt").write_text("other")
        other = store.register(temp_dir / "other.txt")
        with pytest.raises(SourceChangedError):
            store.follow_content(changed, attempt, other.content_hash, 5)
        # A file that has moved still has the content, but its former path tells nothing about it.
        store.update(doc.id, path="/elsewhere.txt")
        with pytest.raises(SourceChangedError):
            store.follow_content(changed, attempt, "newer", 5)
        extracted = store.complete_extraction(changed, attempt, content)
        assert (extracted.extraction_status, extracted.title) == ("extracted", "New")
        assert store.complete_indexing(extracted, attempt).extraction_status == "indexed"
        # What the new version lacks is not kept from the old one.
        attempt = store.mark_queued(doc.id)
        assert store.claim(doc.id, attempt)
        content = ExtractedContent(text="new", title=None, page_count=None, word_count=1)
        extracted = store.complete_extraction(changed, attempt, content)
        assert (extracted.title, extracted.page_count) == (None, None)

    def test_only_the_current_attempt_records_a_failure(
        self, store: DocumentStore, doc: Document
    ) -> None:
        content = ExtractedContent(text="text", title=None, page_count=None, word_count=1)
        previous = store.mark_queued(doc.id)
        assert store.claim(doc.id, previous)
        current = store.mark_queued(doc.id)
        assert store.claim(doc.id, current)
        extracted = store.complete_extraction(doc, current, content)
        kept = ExtractionStatus.EXTRACTED
        assert not store.end_processing_attempt(doc.id, previous, kept, "stale failure")
        assert store.read(doc.id).extraction_error is None
        assert store.end_processing_attempt(doc.id, current, kept, "failure")
        assert store.read(doc.id).extraction_error == "failure"
        # A later success clears it, and is not undone by whoever comes last.
        assert store.mark_indexed(extracted)
        assert not store.end_processing_attempt(doc.id, current, kept, "late failure")
        done = store.read(doc.id)
        assert (done.extraction_status, done.extraction_error) == ("indexed", None)

    @pytest.mark.parametrize("meanwhile", ["changed", "queued"])
    def test_an_index_run_leaves_a_newer_queue_entry(
        self, store: DocumentStore, doc: Document, meanwhile: str
    ) -> None:
        extracted = store.update(doc.id, extraction_status=ExtractionStatus.EXTRACTED)
        store.mark_queued(doc.id)
        if meanwhile == "changed":
            store.update(doc.id, content_hash="new")
        assert not store.mark_indexed(extracted)
        assert store.read(doc.id).extraction_status == "queued"


class TestExtractionErrorSentinel:
    """extraction_error=None clears the stored error; UNSET leaves it."""

    def test_none_clears_stale_error(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        doc = store.register(sample_file)
        store.update(
            doc.id,
            extraction_status=ExtractionStatus.FAILED,
            extraction_error="boom",
        )

        store.update(doc.id, extraction_error=None)

        assert store.read(doc.id).extraction_error is None

    def test_unset_default_preserves_error(
        self, store: DocumentStore, sample_file: Path
    ) -> None:
        doc = store.register(sample_file)
        store.update(
            doc.id,
            extraction_status=ExtractionStatus.FAILED,
            extraction_error="boom",
        )

        store.update(doc.id, title="new title")

        assert store.read(doc.id).extraction_error == "boom"


class TestIterAll:
    """iter_all() must yield the entire matching corpus (no 50-row cap), filter
    by extraction status, and survive individual unreadable rows while staying
    loud on systemic database errors.

    This underpins the index_all fix: index_all only indexed the first 50
    extracted documents because it enumerated via the 50-capped query() instead
    of iter_all().
    """

    def _make_extracted(
        self, store: DocumentStore, temp_dir: Path, n: int
    ) -> list[UUID]:
        ids: list[UUID] = []
        for i in range(n):
            f = temp_dir / f"iter_doc_{i}.txt"
            f.write_text(f"content {i}")
            doc = store.register(f)
            store.update(doc.id, extraction_status=ExtractionStatus.EXTRACTED)
            ids.append(doc.id)
        return ids

    def test_yields_more_than_default_query_limit(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """iter_all returns the whole corpus, well past query()'s default 50."""
        self._make_extracted(store, temp_dir, 60)

        assert len(list(store.iter_all())) == 60

    def test_filters_by_extraction_status(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """Only documents in the requested extraction state are yielded."""
        extracted = set(self._make_extracted(store, temp_dir, 5))
        # Three more left in the default QUEUED state.
        for i in range(3):
            f = temp_dir / f"queued_{i}.txt"
            f.write_text(f"queued {i}")
            store.register(f)

        seen = {
            d.id
            for d in store.iter_all(extraction_status=ExtractionStatus.EXTRACTED)
        }

        assert seen == extracted

    def test_skips_vanished_document(
        self,
        store: DocumentStore,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A row whose read() returns None (deleted between the id snapshot and
        its read) is skipped, not yielded as None."""
        gone, kept = self._make_extracted(store, temp_dir, 2)
        real_read = store.read

        def flaky_read(document_id: UUID):
            return None if document_id == gone else real_read(document_id)

        monkeypatch.setattr(store, "read", flaky_read)

        seen = [d.id for d in store.iter_all()]

        assert gone not in seen
        assert seen == [kept]

    def test_skips_unreadable_document(
        self,
        store: DocumentStore,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A malformed row (read raises ValueError) is skipped rather than
        aborting iteration over the rest of the corpus."""
        bad, good = self._make_extracted(store, temp_dir, 2)
        real_read = store.read

        def flaky_read(document_id: UUID):
            if document_id == bad:
                raise ValueError("malformed stored row")
            return real_read(document_id)

        monkeypatch.setattr(store, "read", flaky_read)

        seen = [d.id for d in store.iter_all()]

        assert bad not in seen
        assert seen == [good]

    def test_propagates_systemic_db_error(
        self,
        store: DocumentStore,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A systemic DB failure must propagate, not be swallowed as one bad
        row: otherwise a force reindex sees an empty corpus and deletes every
        point."""
        self._make_extracted(store, temp_dir, 1)

        def locked_read(document_id: UUID):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(store, "read", locked_read)

        with pytest.raises(sqlite3.OperationalError):
            list(store.iter_all())

    def _set_indexed_at(self, store: DocumentStore, doc_id: UUID, ts: str) -> None:
        conn = store._get_conn()
        conn.execute(
            "UPDATE documents SET indexed_at = ? WHERE id = ?", (ts, str(doc_id))
        )
        conn.commit()

    def test_multi_status_collection_yields_union(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """A collection of statuses yields exactly the union of documents in
        those states, and nothing in other states.

        This underpins force-reindex: index_all(force=True) widens the work set
        to {EXTRACTED, INDEXED} so an all-INDEXED corpus is still rebuilt."""
        extracted = set(self._make_extracted(store, temp_dir, 3))

        indexed = set()
        for i in range(2):
            f = temp_dir / f"indexed_{i}.txt"
            f.write_text(f"indexed {i}")
            doc = store.register(f)
            store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
            indexed.add(doc.id)

        # One QUEUED document that must NOT appear in the union.
        f = temp_dir / "queued.txt"
        f.write_text("queued")
        store.register(f)

        seen = {
            d.id
            for d in store.iter_all(
                extraction_status={
                    ExtractionStatus.EXTRACTED,
                    ExtractionStatus.INDEXED,
                }
            )
        }

        assert seen == extracted | indexed

    def test_multi_status_preserves_order(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """The multi-status path keeps ORDER BY indexed_at DESC and excludes
        documents whose status is outside the requested collection."""
        ids: list[UUID] = []
        for i in range(4):
            f = temp_dir / f"order_{i}.txt"
            f.write_text(f"order {i}")
            ids.append(store.register(f).id)
        a, b, c, d = ids

        store.update(a, extraction_status=ExtractionStatus.INDEXED)
        store.update(b, extraction_status=ExtractionStatus.EXTRACTED)
        store.update(c, extraction_status=ExtractionStatus.INDEXED)
        store.update(d, extraction_status=ExtractionStatus.QUEUED)  # excluded

        # Distinct timestamps set after the status updates (which also touch
        # indexed_at), so DESC ordering is deterministic.
        self._set_indexed_at(store, a, "2020-01-03T00:00:00+00:00")
        self._set_indexed_at(store, b, "2020-01-02T00:00:00+00:00")
        self._set_indexed_at(store, c, "2020-01-01T00:00:00+00:00")
        self._set_indexed_at(store, d, "2020-01-04T00:00:00+00:00")

        seen = [
            doc.id
            for doc in store.iter_all(
                extraction_status=[
                    ExtractionStatus.EXTRACTED,
                    ExtractionStatus.INDEXED,
                ]
            )
        ]

        assert seen == [a, b, c]  # d (QUEUED, newest) excluded

    def test_empty_status_collection_yields_nothing(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """An empty status collection selects no documents (rather than raising
        on an invalid ``IN ()`` clause)."""
        self._make_extracted(store, temp_dir, 3)

        assert list(store.iter_all(extraction_status=set())) == []


class TestIterSummaries:
    """iter_summaries() yields the whole matching set (no row limit), filters
    by document_root/status, and mirrors iter_all's resilience (skip vanished /
    malformed rows, propagate systemic DB errors).

    Underpins the scan reconciliation fix: scan_root's baseline was built from
    list_summaries(limit=10000), so a root with more registered documents than
    that left the surplus unreconciled (deletions beyond it never marked
    DELETED / purged from the index).
    """

    def _register(
        self,
        store: DocumentStore,
        directory: Path,
        n: int,
        root: str | None = None,
        prefix: str = "sum",
    ) -> list[UUID]:
        ids: list[UUID] = []
        for i in range(n):
            f = directory / f"{prefix}_{i}.txt"
            f.write_text(f"content {prefix} {i}")
            ids.append(store.register(f, document_root=root).id)
        return ids

    def test_yields_more_than_default_list_summaries_limit(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """iter_summaries returns the whole set, past list_summaries' 50 cap."""
        self._register(store, temp_dir, 60)

        assert len(list(store.iter_summaries())) == 60
        # list_summaries silently caps at its default 50-row limit.
        assert len(store.list_summaries(limit=50)) == 50

    def test_filters_by_document_root(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """Only documents under the requested root are yielded."""
        root_a = temp_dir / "rootA"
        root_a.mkdir()
        root_b = temp_dir / "rootB"
        root_b.mkdir()
        self._register(store, root_a, 3, root=str(root_a), prefix="a")
        self._register(store, root_b, 2, root=str(root_b), prefix="b")

        seen = list(store.iter_summaries(document_root=str(root_a)))

        assert len(seen) == 3
        assert all(s.path.startswith(str(root_a)) for s in seen)

    def test_filters_by_status(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """The optional status filter restricts to that status."""
        deleted_id, active_id = self._register(store, temp_dir, 2)
        store.update(deleted_id, status=DocumentStatus.DELETED)

        deleted = list(store.iter_summaries(status=DocumentStatus.DELETED))
        active = list(store.iter_summaries(status=DocumentStatus.ACTIVE))

        assert [s.id for s in deleted] == [deleted_id]
        assert [s.id for s in active] == [active_id]

    def test_skips_vanished_document(
        self,
        store: DocumentStore,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A row whose _read_summary returns None (deleted between the id
        snapshot and its read) is skipped, not yielded as None."""
        gone, kept = self._register(store, temp_dir, 2)
        real = store._read_summary

        def flaky(document_id: UUID):
            return None if document_id == gone else real(document_id)

        monkeypatch.setattr(store, "_read_summary", flaky)

        seen = [s.id for s in store.iter_summaries()]

        assert gone not in seen
        assert seen == [kept]

    def test_skips_unreadable_document(
        self,
        store: DocumentStore,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A malformed row (read raises ValueError) is skipped, not fatal."""
        bad, good = self._register(store, temp_dir, 2)
        real = store._read_summary

        def flaky(document_id: UUID):
            if document_id == bad:
                raise ValueError("malformed stored row")
            return real(document_id)

        monkeypatch.setattr(store, "_read_summary", flaky)

        seen = [s.id for s in store.iter_summaries()]

        assert bad not in seen
        assert seen == [good]

    def test_propagates_systemic_db_error(
        self,
        store: DocumentStore,
        temp_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A systemic DB failure propagates rather than being swallowed as one
        bad row (an empty baseline would let the scanner delete live docs)."""
        self._register(store, temp_dir, 1)

        def locked(document_id: UUID):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(store, "_read_summary", locked)

        with pytest.raises(sqlite3.OperationalError):
            list(store.iter_summaries())
