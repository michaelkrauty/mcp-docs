"""Tests for document scanning."""

import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from mcp_docs.extraction.ocr import IncompleteOCRError
from mcp_docs.models import DocumentStatus, ExtractionStatus
from mcp_docs.scanning import DocumentScanner, ScanResult
from mcp_docs.storage.database import DocumentStore, compute_file_hash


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
def document_root(temp_dir: Path) -> Path:
    """Create a document root with sample files."""
    root = temp_dir / "documents"
    root.mkdir()

    # Create sample files
    (root / "file1.txt").write_text("This is file 1")
    (root / "file2.md").write_text("# File 2\n\nMarkdown content")
    (root / "subdir").mkdir()
    (root / "subdir" / "file3.txt").write_text("Nested file")

    # Create unsupported file
    (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    return root


class TestDocumentScanner:
    """Tests for DocumentScanner."""

    @pytest.mark.asyncio
    async def test_text_only_scan_preserves_existing_images(
        self, store: DocumentStore, temp_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root_path = temp_dir / "images"
        root_path.mkdir()
        existing = root_path / "existing.png"
        missing = root_path / "missing.jpg"
        existing.write_bytes(b"existing image")
        missing.write_bytes(b"missing image")
        root = store.add_root(str(root_path))
        scanner = DocumentScanner(store)
        monkeypatch.setattr(
            "mcp_docs.scanning.scanner.settings",
            SimpleNamespace(embedding_modalities=["text", "image"], scan_exclude=[]),
        )
        await scanner.scan_root(root)
        registered = {doc.path: doc for doc in store.iter_summaries(document_root=root.path)}
        existing_doc = registered[str(existing.resolve())]
        missing_doc = registered[str(missing.resolve())]

        missing.unlink()
        new_image = root_path / "new.webp"
        new_image.write_bytes(b"new image")
        monkeypatch.setattr(
            "mcp_docs.scanning.scanner.settings",
            SimpleNamespace(embedding_modalities=["text"], scan_exclude=[]),
        )
        deleted_ids: list[UUID] = []
        enqueued_ids: list[UUID] = []

        async def delete_callback(doc_id: UUID) -> None:
            deleted_ids.append(doc_id)

        async def enqueue_callback(doc_id: UUID, path: Path) -> None:
            enqueued_ids.append(doc_id)

        result = await scanner.scan_root(root, enqueue_callback, delete_callback)

        assert result.complete
        assert result.files_new == 0
        assert result.files_deleted == 1
        assert deleted_ids == [missing_doc.id]
        assert enqueued_ids == []
        assert store.read(existing_doc.id).status != DocumentStatus.DELETED
        assert store.read(missing_doc.id).status == DocumentStatus.DELETED
        assert str(new_image.resolve()) not in {
            doc.path for doc in store.iter_summaries(document_root=root.path)
        }

    def test_is_supported(self, store: DocumentStore) -> None:
        """is_supported correctly identifies supported extensions."""
        scanner = DocumentScanner(store)

        assert scanner.is_supported(Path("test.txt"))
        assert scanner.is_supported(Path("test.md"))
        assert scanner.is_supported(Path("test.pdf"))
        assert scanner.is_supported(Path("test.docx"))
        assert scanner.is_supported(Path("notebook.ipynb"))
        assert scanner.is_supported(Path("test.TXT"))  # Case insensitive

        assert not scanner.is_supported(Path("test.png"))
        assert not scanner.is_supported(Path("test.jpg"))
        assert not scanner.is_supported(Path("test.exe"))

    @pytest.mark.asyncio
    async def test_scan_root_finds_files(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """scan_root finds all supported files."""
        scanner = DocumentScanner(store, recursive=True)

        # Add root to store
        root = store.add_root(str(document_root))

        result = await scanner.scan_root(root)

        assert result.files_found == 3  # file1.txt, file2.md, subdir/file3.txt
        assert result.files_new == 3
        assert result.files_skipped >= 1  # image.png
        assert len(result.errors) == 0

    @pytest.mark.asyncio
    async def test_scan_root_non_recursive(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """Non-recursive scan only finds top-level files."""
        scanner = DocumentScanner(store, recursive=False)

        # Add root to store
        root = store.add_root(str(document_root), recursive=False)

        result = await scanner.scan_root(root)

        assert result.files_found == 2  # file1.txt, file2.md only
        assert result.files_new == 2

    @pytest.mark.asyncio
    async def test_scan_root_honors_root_recursive_over_instance_flag(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """A recursive=False root is scanned non-recursively even when the
        scanner instance defaults to recursive=True.

        The production scanner is a process-wide singleton built with the
        default recursive=True, so the per-root flag must win at scan time.
        """
        # Mirror the production singleton: default recursive=True instance.
        scanner = DocumentScanner(store)
        assert scanner.recursive is True

        # Root explicitly opts out of recursion.
        root = store.add_root(str(document_root), recursive=False)

        result = await scanner.scan_root(root)

        # Only top-level supported files; subdir/file3.txt must be excluded.
        assert result.files_found == 2  # file1.txt, file2.md only
        assert result.files_new == 2

    @pytest.mark.asyncio
    async def test_scan_root_instance_recursive_false_overrides_recursive_root(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """A scanner built with recursive=False stays non-recursive even for a
        root whose recursive flag is the default True.

        Either non-recursive setting prevents descent, so the instance-level
        override is preserved for direct callers of DocumentScanner.
        """
        scanner = DocumentScanner(store, recursive=False)
        root = store.add_root(str(document_root), recursive=True)

        result = await scanner.scan_root(root)

        assert result.files_found == 2  # file1.txt, file2.md only
        assert result.files_new == 2

    @pytest.mark.asyncio
    async def test_scan_root_detects_modifications(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """scan_root detects modified files."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        # First scan
        await scanner.scan_root(root)

        # Modify a file
        (document_root / "file1.txt").write_text("Modified content")

        # Second scan
        result = await scanner.scan_root(root)

        assert result.files_modified == 1
        assert result.files_new == 0

    @pytest.mark.asyncio
    async def test_scan_root_does_not_loop_on_hash_collision(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """A file edited to byte-match an already-registered file must not be
        re-flagged as modified and re-enqueued on every scan. Its new hash
        already belongs to the other document, so the content_hash UNIQUE
        constraint drops the hash update; without a guard the scanner would
        re-detect it as modified forever and re-extract/re-embed it."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))
        await scanner.scan_root(root)

        file1 = document_root / "file1.txt"
        file1_doc = next(
            d
            for d in store.list_summaries(document_root=str(document_root))
            if d.path == str(file1)
        )

        # Edit file1 to be byte-identical to file2 (hash collision).
        file1.write_text((document_root / "file2.md").read_text())

        enqueued: list[UUID] = []

        async def enqueue_cb(doc_id: UUID, path: Path) -> None:
            enqueued.append(doc_id)

        # Repeated scans must not perpetually re-flag/re-enqueue the duplicate.
        await scanner.scan_root(root, enqueue_callback=enqueue_cb)
        result = await scanner.scan_root(root, enqueue_callback=enqueue_cb)

        assert result.files_modified == 0
        assert file1_doc.id not in enqueued

    @pytest.mark.asyncio
    async def test_scan_root_reconciles_deletion_beyond_summary_window(
        self,
        store: DocumentStore,
        document_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A deleted file whose registry row falls outside a capped
        list_summaries window is still reconciled, because scan_root builds its
        baseline from the uncapped iter_summaries. Pre-fix the baseline was
        list_summaries(limit=10000), so a genuinely-deleted file beyond that
        window was never marked DELETED / purged from the index."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))
        await scanner.scan_root(root)

        # Simulate the pre-fix cap at test scale: list_summaries drops one
        # registered document (file1.txt) from every result, standing in for a
        # doc pushed past the 10000-row limit at scale. iter_summaries is not
        # capped, so the fixed scanner is unaffected by this patch.
        real_list = store.list_summaries

        def capped(*args: object, **kwargs: object) -> list:
            return [
                s
                for s in real_list(*args, **kwargs)  # type: ignore[arg-type]
                if not s.path.endswith("file1.txt")
            ]

        monkeypatch.setattr(store, "list_summaries", capped)

        # Delete the file the cap would drop.
        (document_root / "file1.txt").unlink()
        result = await scanner.scan_root(root)

        # The deletion is reconciled because the baseline came from the
        # uncapped iter_summaries, not the (patched) capped list_summaries.
        assert result.files_deleted == 1

    @pytest.mark.asyncio
    async def test_scan_root_detects_deletions(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """scan_root marks deleted files."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        # First scan
        await scanner.scan_root(root)

        # Delete a file
        (document_root / "file1.txt").unlink()

        # Second scan
        result = await scanner.scan_root(root)

        assert result.files_deleted == 1

    @pytest.mark.asyncio
    async def test_scan_root_reindexes_restored_deleted_document(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """A file deleted (soft-deleted, its vectors purged by the deletion
        pass) then restored on disk is reset to QUEUED and re-enqueued, not left
        ACTIVE + INDEXED with no vectors (silently unsearchable)."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))
        await scanner.scan_root(root)

        # Simulate the document having been fully indexed.
        doc_id = next(
            s.id
            for s in store.list_summaries(
                document_root=str(document_root), limit=100
            )
            if s.filename == "file1.txt"
        )
        store.update(doc_id, extraction_status=ExtractionStatus.INDEXED)

        # Delete the file: the deletion pass marks it DELETED and purges its
        # vector points via delete_callback.
        (document_root / "file1.txt").unlink()
        purged: list[UUID] = []

        async def delete_cb(did: UUID) -> None:
            purged.append(did)

        await scanner.scan_root(root, delete_callback=delete_cb)
        assert store.read(doc_id).status == DocumentStatus.DELETED
        assert doc_id in purged  # vectors were purged on deletion

        # Restore the file with identical content.
        (document_root / "file1.txt").write_text("This is file 1")
        enqueued: list[UUID] = []

        async def enqueue_cb(did: UUID, path: Path) -> None:
            enqueued.append(did)

        await scanner.scan_root(root, enqueue_callback=enqueue_cb)

        restored = store.read(doc_id)
        assert restored is not None
        assert restored.status == DocumentStatus.ACTIVE
        # Reset for re-indexing rather than left at the stale INDEXED state.
        assert restored.extraction_status == ExtractionStatus.QUEUED
        assert doc_id in enqueued

    @pytest.mark.asyncio
    async def test_scan_root_does_not_requeue_modified_document(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """A MODIFIED document whose content already matches the stored hash (the
        modification path already recorded and enqueued it) is normalized back to
        ACTIVE without being re-queued, so periodic scans don't duplicate
        extraction or clobber an in-flight processing state. Only the DELETED
        case (whose vectors were purged) is re-enqueued."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))
        await scanner.scan_root(root)

        doc_id = next(
            s.id
            for s in store.list_summaries(
                document_root=str(document_root), limit=100
            )
            if s.filename == "file1.txt"
        )
        # State right after the modification path ran: status MODIFIED,
        # extraction_status INDEXED, content_hash already == the on-disk file
        # (so the next scan takes the unchanged-content restore branch).
        store.update(
            doc_id,
            status=DocumentStatus.MODIFIED,
            extraction_status=ExtractionStatus.INDEXED,
        )

        enqueued: list[UUID] = []

        async def enqueue_cb(did: UUID, path: Path) -> None:
            enqueued.append(did)

        await scanner.scan_root(root, enqueue_callback=enqueue_cb)

        doc = store.read(doc_id)
        assert doc is not None
        assert doc.status == DocumentStatus.ACTIVE  # normalized
        # Not reset to QUEUED and not re-enqueued.
        assert doc.extraction_status == ExtractionStatus.INDEXED
        assert doc_id not in enqueued

    @pytest.mark.asyncio
    async def test_scan_root_skips_hidden_files(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """scan_root skips hidden files."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        # Create hidden file
        (document_root / ".hidden.txt").write_text("Hidden")

        result = await scanner.scan_root(root)

        # Should skip the hidden file
        assert result.files_found == 3  # Only the original 3

    @pytest.mark.asyncio
    async def test_scan_root_with_callback(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """scan_root calls enqueue callback for new files."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        enqueued = []

        async def callback(doc_id, path):
            enqueued.append((doc_id, path))

        await scanner.scan_root(root, enqueue_callback=callback)

        assert len(enqueued) == 3

    @pytest.mark.asyncio
    async def test_scan_root_delete_callback_on_deletion(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """Regression test: delete_callback is invoked when files are deleted.

        This tests the fix for the bug where deleted files remained in the
        search index because the scanner wasn't cleaning up the vector index.
        """
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        # Track documents registered during first scan
        registered_docs = {}

        async def enqueue_callback(doc_id, path):
            registered_docs[str(path)] = doc_id  # Convert PosixPath to string

        # First scan to register files
        await scanner.scan_root(root, enqueue_callback=enqueue_callback)

        # Find the doc_id for file1.txt
        file1_path = str(document_root / "file1.txt")
        assert file1_path in registered_docs
        deleted_doc_id = registered_docs[file1_path]

        # Delete a file
        (document_root / "file1.txt").unlink()

        # Track delete callbacks
        deleted_ids = []

        async def delete_callback(doc_id):
            deleted_ids.append(doc_id)

        # Second scan with delete_callback
        result = await scanner.scan_root(root, delete_callback=delete_callback)

        # Verify delete_callback was invoked with correct document ID
        assert result.files_deleted == 1
        assert len(deleted_ids) == 1
        assert deleted_ids[0] == deleted_doc_id

    @pytest.mark.asyncio
    async def test_scan_root_delete_callback_multiple_deletions(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """Regression test: delete_callback is invoked for each deleted file."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        # First scan to register files
        await scanner.scan_root(root)

        # Delete multiple files
        (document_root / "file1.txt").unlink()
        (document_root / "file2.md").unlink()

        deleted_ids = []

        async def delete_callback(doc_id):
            deleted_ids.append(doc_id)

        # Second scan with delete_callback
        result = await scanner.scan_root(root, delete_callback=delete_callback)

        # Verify delete_callback was invoked for both deleted files
        assert result.files_deleted == 2
        assert len(deleted_ids) == 2

    @pytest.mark.asyncio
    async def test_scan_nonexistent_root(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """scan_root handles nonexistent directory."""
        scanner = DocumentScanner(store)
        root = store.add_root(str(temp_dir / "nonexistent"))

        result = await scanner.scan_root(root)

        assert len(result.errors) > 0
        assert "does not exist" in result.errors[0]


class TestIncompleteScanDeletionSafety:
    """A scan that does not finish must never reconcile deletions.

    Regression tests for the data-loss bug where a walk truncated by the
    per-root file limit, or aborted by an error mid-traversal, left
    ``seen_paths`` incomplete and the deletion pass then marked every
    unvisited (but still on-disk) document as DELETED and purged its vectors.
    """

    @pytest.mark.asyncio
    async def test_complete_flag_true_on_normal_scan(
        self, store: DocumentStore, document_root: Path
    ) -> None:
        """A full walk reports complete=True and still reconciles deletions."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        result = await scanner.scan_root(root)
        assert result.complete is True

        # A genuinely removed file is still marked deleted on a complete scan.
        (document_root / "file1.txt").unlink()
        result2 = await scanner.scan_root(root)
        assert result2.complete is True
        assert result2.files_deleted == 1

    @pytest.mark.parametrize("unreadable", ["renamed", "owner"])
    async def test_hash_failure_does_not_lose_an_indexed_file(
        self, store: DocumentStore, document_root: Path, monkeypatch, unreadable
    ) -> None:
        scanner = DocumentScanner(store)
        root = store.add_root(str(document_root))
        await scanner.scan_root(root)
        original = document_root / "file1.txt"
        doc = store.get_by_path(str(original))
        store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
        before = store.get_root(root.path)
        new = original.with_name("new.txt")
        if unreadable == "renamed":
            original.rename(new)
        else:
            new.write_bytes(original.read_bytes())
        (document_root / "readable.txt").write_text("readable")

        def read(path):
            if path == (new if unreadable == "renamed" else original):
                raise PermissionError("cannot read file")
            return compute_file_hash(path)

        deleted = []

        async def delete(doc_id):
            deleted.append(doc_id)

        with monkeypatch.context() as patch:
            patch.setattr("mcp_docs.scanning.scanner.compute_file_hash", read)
            result = await scanner.scan_root(root, delete_callback=delete)
        assert not result.complete and any("cannot read" in error for error in result.errors)
        assert not deleted and result.files_new == 1
        assert store.get_root(root.path) == before
        current = store.read(doc.id)
        assert (current.path, current.status, current.extraction_status) == (
            str(original),
            "active",
            "indexed",
        )
        assert (await scanner.scan_root(root)).complete
        assert store.read(doc.id).path == str(new if unreadable == "renamed" else original)

    async def test_root_replaced_during_walk_is_not_an_empty_scan(
        self, store: DocumentStore, document_root: Path, monkeypatch
    ) -> None:
        root = store.add_root(str(document_root))
        scanner = DocumentScanner(store)
        await scanner.scan_root(root)

        def replace_root(*args, **kwargs):
            document_root.rename(document_root.with_name("previous"))
            document_root.mkdir()
            return []

        monkeypatch.setattr(os, "walk", replace_root)
        result = await scanner.scan_root(root)
        assert not result.complete and result.errors
        assert result.files_deleted == 0 and not store.query(status=DocumentStatus.DELETED)

    @pytest.mark.asyncio
    async def test_file_limit_truncation_skips_deletion(
        self,
        monkeypatch: pytest.MonkeyPatch,
        store: DocumentStore,
        document_root: Path,
    ) -> None:
        """Hitting MAX_FILES_PER_ROOT must not delete the unvisited documents."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        # Full scan registers all three supported files.
        registered: dict[str, object] = {}

        async def enqueue(doc_id, path):
            registered[str(path)] = doc_id

        await scanner.scan_root(root, enqueue_callback=enqueue)
        assert len(registered) == 3

        # Cap the walk at a single file: the other two are never visited.
        monkeypatch.setattr("mcp_docs.scanning.scanner.MAX_FILES_PER_ROOT", 1)

        deleted_ids: list[object] = []

        async def delete_callback(doc_id):
            deleted_ids.append(doc_id)

        result = await scanner.scan_root(root, delete_callback=delete_callback)

        # The unvisited documents must NOT be deleted or purged from the index.
        assert result.files_deleted == 0
        assert deleted_ids == []
        # No registered document was marked deleted.
        for doc_id in registered.values():
            assert store.read(doc_id).status != DocumentStatus.DELETED
        # ...and the scan must report itself incomplete.
        assert result.complete is False
        assert any("incomplete" in e.lower() for e in result.errors)

    @pytest.mark.asyncio
    async def test_walk_error_skips_deletion(
        self,
        monkeypatch: pytest.MonkeyPatch,
        store: DocumentStore,
        document_root: Path,
    ) -> None:
        """An error during directory traversal must not delete any document."""
        scanner = DocumentScanner(store, recursive=True)
        root = store.add_root(str(document_root))

        registered: dict[str, object] = {}

        async def enqueue(doc_id, path):
            registered[str(path)] = doc_id

        await scanner.scan_root(root, enqueue_callback=enqueue)
        assert len(registered) == 3

        def failing_walk(*args, **kwargs):
            raise OSError("simulated traversal failure")

        monkeypatch.setattr("os.walk", failing_walk)

        deleted_ids: list[object] = []

        async def delete_callback(doc_id):
            deleted_ids.append(doc_id)

        result = await scanner.scan_root(root, delete_callback=delete_callback)

        # No document may be deleted or purged when traversal fails.
        assert result.files_deleted == 0
        assert deleted_ids == []
        for doc_id in registered.values():
            assert store.read(doc_id).status != DocumentStatus.DELETED
        assert result.complete is False

    @pytest.mark.asyncio
    async def test_missing_root_reports_incomplete(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """A root that does not exist reports complete=False (no walk ran)."""
        scanner = DocumentScanner(store)
        root = store.add_root(str(temp_dir / "gone"))

        result = await scanner.scan_root(root)

        assert result.complete is False
        assert result.files_deleted == 0

    @pytest.mark.asyncio
    async def test_non_directory_root_reports_incomplete(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """A root path that is a file (not a directory) reports complete=False."""
        file_root = temp_dir / "not_a_dir.txt"
        file_root.write_text("regular file")
        scanner = DocumentScanner(store)
        root = store.add_root(str(file_root))

        result = await scanner.scan_root(root)

        assert result.complete is False
        assert result.files_deleted == 0

    @pytest.mark.skipif(
        not hasattr(os, "geteuid") or os.geteuid() == 0,
        reason="requires non-root POSIX (chmod-based permission denial)",
    )
    @pytest.mark.asyncio
    async def test_unreadable_subdir_skips_deletion(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        """A subdir that becomes unreadable must not delete documents inside it.

        ``os.walk`` (like pathlib) silently omits the children of a directory
        it cannot list rather than raising, so the scan must detect the
        ``onerror`` callback and refuse to reconcile deletions.
        """
        root = temp_dir / "docs"
        sub = root / "sub"
        sub.mkdir(parents=True)
        (root / "top.txt").write_text("top level")
        (sub / "child.txt").write_text("child document")

        scanner = DocumentScanner(store, recursive=True)
        docroot = store.add_root(str(root))

        ids_by_name: dict[str, object] = {}

        async def enqueue(doc_id, path):
            ids_by_name[Path(path).name] = doc_id

        result1 = await scanner.scan_root(docroot, enqueue_callback=enqueue)
        assert result1.complete is True
        assert set(ids_by_name) == {"top.txt", "child.txt"}
        child_id = ids_by_name["child.txt"]

        # Make the subdirectory unreadable: its child can no longer be listed.
        sub.chmod(0)
        try:
            deleted_ids: list[object] = []

            async def delete_callback(doc_id):
                deleted_ids.append(doc_id)

            result2 = await scanner.scan_root(docroot, delete_callback=delete_callback)
        finally:
            sub.chmod(0o700)

        # The child under the unreadable subdir must survive untouched.
        assert result2.complete is False
        assert result2.files_deleted == 0
        assert deleted_ids == []
        assert store.read(child_id).status != DocumentStatus.DELETED

    @pytest.mark.asyncio
    async def test_scan_all_roots_failure_reports_incomplete(
        self,
        monkeypatch: pytest.MonkeyPatch,
        store: DocumentStore,
        document_root: Path,
    ) -> None:
        """If scan_root raises, scan_all_roots reports that root incomplete."""
        scanner = DocumentScanner(store, recursive=True)
        store.add_root(str(document_root))

        async def boom(*args, **kwargs):
            raise RuntimeError("simulated scan failure")

        monkeypatch.setattr(scanner, "scan_root", boom)

        results = await scanner.scan_all_roots()

        assert len(results) == 1
        assert results[0].complete is False


class TestUnfinishedDocuments:
    """What a scan records but does not get processed must not be lost."""

    @pytest.fixture
    def scan(self, store: DocumentStore, document_root: Path):
        """Scan the root, and return the names of the files it submits."""
        root = store.add_root(str(document_root))

        async def run() -> list[str]:
            submitted: list[str] = []

            async def enqueue(document_id, path):
                submitted.append(path.name)

            result = await DocumentScanner(store).scan_root(root, enqueue)
            assert not result.errors
            return sorted(submitted)

        return run

    @staticmethod
    def _finish(store: DocumentStore) -> None:
        for document in store.iter_all():
            store.update(document.id, extraction_status=ExtractionStatus.INDEXED)

    async def test_change_survives_an_interrupted_scan(
        self, store: DocumentStore, document_root: Path, scan
    ) -> None:
        await scan()
        self._finish(store)
        path = document_root / "file1.txt"
        path.write_text("changed")
        root = store.get_root(str(document_root))

        async def interrupt(document_id, path):
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            await DocumentScanner(store).scan_root(root, interrupt)
        assert store.get_by_path(str(path)).extraction_status == ExtractionStatus.QUEUED
        assert await scan() == ["file1.txt"]

    async def test_documents_left_behind_are_submitted_again(
        self, store: DocumentStore, scan
    ) -> None:
        names = await scan()
        assert len(names) == 3
        assert await scan() == names  # Nobody has taken them.
        for document in store.iter_all():
            attempt = store.mark_queued(document.id)
        assert await scan() == []  # They are being taken care of.
        store.release_attempt(document.id, attempt)
        assert await scan() == [document.filename]
        self._finish(store)
        assert await scan() == []

    async def test_failed_relocation_cannot_requeue_a_newer_attempt(
        self, store: DocumentStore, document_root: Path, scan
    ) -> None:
        await scan()
        self._finish(store)
        path = document_root / "file1.txt"
        doc = store.get_by_path(str(path))
        path.rename(path.with_name("new.txt"))
        submitted = []

        async def relocate(document_id, old_path, new_path):
            attempt = store.mark_queued(document_id)
            assert store.claim(document_id, attempt)
            raise OSError("old relocation failed")

        async def enqueue(document_id, path):
            submitted.append(document_id)

        root = store.get_root(str(document_root))
        await DocumentScanner(store).scan_root(root, enqueue, relocate_callback=relocate)
        assert store.read(doc.id).extraction_status == "processing"
        assert store.is_being_processed(doc.id) and submitted == []

    async def test_relocation_write_failure_releases_the_attempt(
        self, store: DocumentStore, document_root: Path, scan, monkeypatch
    ) -> None:
        await scan()
        self._finish(store)
        path = document_root / "file1.txt"
        doc = store.get_by_path(str(path))
        path.rename(path.with_name("new.txt"))

        def fail(*args, **kwargs):
            raise OSError("registry unavailable")

        root = store.get_root(str(document_root))
        with monkeypatch.context() as patch:
            patch.setattr(store, "update", fail)
            result = await DocumentScanner(store).scan_root(root, relocate_callback=fail)
        assert not result.complete and not store.is_being_processed(doc.id)
        assert await scan() == ["new.txt"]

    @pytest.mark.parametrize(
        ("status", "error", "resumed"),
        [
            ("queued", None, True),
            ("queued", "of an earlier attempt", True),
            ("processing", None, True),
            ("extracted", None, True),  # It ended before the text was indexed.
            ("extracted", "index offline", True),  # The file is not to blame.
            ("failed", str(IncompleteOCRError("file1.pdf", [2], 3)), True),
            ("failed", "no text", False),
            ("indexed", None, False),
            ("cancelled", None, False),
        ],
    )
    async def test_what_an_interruption_left_is_resumed(
        self, store: DocumentStore, document_root: Path, scan, status, error, resumed
    ) -> None:
        await scan()
        self._finish(store)
        document = store.get_by_path(str(document_root / "file1.txt"))
        state = {"extraction_status": ExtractionStatus(status), "extraction_error": error}
        store.update(document.id, **state)
        conn = store._get_conn()
        with conn:  # The file has not been touched since.
            conn.execute("UPDATE documents SET indexed_at = '2100-01-01T00:00:00+00:00'")
        assert await scan() == (["file1.txt"] if resumed else [])
        store.mark_queued(document.id)
        store.update(document.id, **state)
        assert await scan() == []  # A running process has it.

    async def test_present_document_of_a_path_comes_before_a_deleted_one(
        self, store: DocumentStore, document_root: Path, scan
    ) -> None:
        await scan()
        self._finish(store)
        path = document_root / "file1.txt"
        current = store.get_by_path(str(path))
        former = store.register(path, "hash-of-former-content", document_root=str(document_root))
        store.update(former.id, status=DocumentStatus.DELETED)
        path.write_text("changed")
        assert await scan() == ["file1.txt"]
        assert store.read(current.id).extraction_status == ExtractionStatus.QUEUED
        assert store.read(former.id).status == DocumentStatus.DELETED

    async def test_path_ends_up_with_one_document(
        self, store: DocumentStore, document_root: Path, scan
    ) -> None:
        """Earlier releases registered a changed file once more, beside its former content."""
        await scan()
        self._finish(store)
        path = document_root / "file1.txt"
        former = store.register(path, "hash-of-former-content")
        store.update(former.id, extraction_status=ExtractionStatus.INDEXED)
        current = store.get_by_hash(compute_file_hash(path))
        for text in ("This is file 1", "changed"):
            path.write_text(text)
            await scan()
            (present,) = store.list_present(str(path))
            assert store.read(present).content_hash == compute_file_hash(path)
        assert store.read(former.id).status == DocumentStatus.DELETED
        assert present == current.id

    async def test_deleted_file_that_returns_elsewhere_is_indexed_again(
        self, store: DocumentStore, document_root: Path, scan
    ) -> None:
        await scan()
        self._finish(store)
        path = document_root / "file1.txt"
        document = store.get_by_path(str(path))
        content = path.read_text()
        path.unlink()
        assert await scan() == []  # Its points are gone now.
        (document_root / "back.txt").write_text(content)
        assert await scan() == ["back.txt"]
        returned = store.read(document.id)
        assert (returned.filename, returned.status) == ("back.txt", DocumentStatus.ACTIVE)
        assert returned.extraction_status == ExtractionStatus.QUEUED


class TestRootOf:
    """A document belongs to the root whose scan finds its file, or the scan would delete it."""

    @pytest.mark.parametrize("recursive", [True, False])
    async def test_agrees_with_a_scan(
        self, store: DocumentStore, temp_dir: Path, recursive: bool, monkeypatch
    ) -> None:
        patterns = ["old-*", "sub/*.csv", "*/drafts/*"]
        monkeypatch.setattr("mcp_docs.scanning.scanner.settings.scan_exclude", patterns)
        root = store.add_root(str(temp_dir / "root"), recursive=recursive)
        names = [
            *("a.txt", "b.unknown", ".hidden.txt", "~$lock.docx", "sub/c.md", ".git/d.txt"),
            *("sub/node_modules/e.txt", "sub/deeper/f.txt", "sub/.hidden.txt", "image.png"),
            *("old-g.txt", "sub/old-h.txt", "i.csv", "sub/deeper/j.csv", "sub/drafts/k.txt"),
        ]
        for name in names:
            path = Path(root.path, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        scanner = DocumentScanner(store)
        await scanner.scan_root(root)
        found = {document.path for document in store.iter_all()}
        assert len(found) == (5 if recursive else 2)
        for name in names:
            path = Path(root.path, name)
            assert scanner.root_of(path) == (root.path if str(path) in found else None), name

    def test_of_several_roots(self, store: DocumentStore) -> None:
        for path in ("/data", "/data/reports", "/data/reports-old"):
            store.add_root(path)
        store.add_root("/data/reports/flat", recursive=False)
        root_of = DocumentScanner(store).root_of
        assert root_of(Path("/data/a.txt")) == "/data"
        assert root_of(Path("/data/reports/a.txt")) == "/data/reports"
        assert root_of(Path("/data/reports-old/a.txt")) == "/data/reports-old"
        assert root_of(Path("/data/reports/flat/a.txt")) == "/data/reports/flat"
        assert root_of(Path("/data/reports/flat/sub/a.txt")) == "/data/reports"
        assert root_of(Path("/database/a.txt")) is None
        assert root_of(Path("/data")) is None

    async def test_scans_leave_documents_with_the_inner_root(
        self, store: DocumentStore, temp_dir: Path
    ) -> None:
        outer, inner = temp_dir / "root", temp_dir / "root/inner"
        inner.mkdir(parents=True)
        for path in (outer, inner):
            (path / f"{path.name}.txt").write_text(path.name)
            store.add_root(str(path))
        scanner = DocumentScanner(store)
        await scanner.scan_root(store.get_root(str(outer)))
        before = list(store.iter_all())
        roots = {Path(d.path).stem: d.document_root for d in before}
        assert roots == {"root": str(outer), "inner": str(inner)}
        results = await scanner.scan_all_roots()
        assert [(r.files_found, r.files_relocated) for r in results] == [(2, 0), (1, 0)]
        assert list(store.iter_all()) == before  # Not even their times have changed.

    @pytest.mark.parametrize(
        ("change", "deleted"),
        [("file", 1), ("folder", 1), ("image", 1), ("root", 0), ("link", 0), ("excluded", 0)],
    )
    async def test_scan_of_the_outer_root_notices_missing_files(
        self, store: DocumentStore, temp_dir: Path, monkeypatch, change: str, deleted: int
    ) -> None:
        """If a whole root is missing, for example an unmounted one, its own scan reports that."""
        config = SimpleNamespace(embedding_modalities=["text", "image"], scan_exclude=[])
        monkeypatch.setattr("mcp_docs.scanning.scanner.settings", config)
        outer, inner = temp_dir / "root", temp_dir / "root/inner"
        (inner / "sub").mkdir(parents=True)
        for name in ("sub/a.txt", "b.png"):
            (inner / name).write_text(name)
        for path in (outer, inner):
            store.add_root(str(path))
        scanner = DocumentScanner(store)
        await scanner.scan_all_roots()
        config.embedding_modalities = ["text"]
        if change == "file":
            (inner / "sub/a.txt").unlink()
        elif change == "folder":
            shutil.rmtree(inner / "sub")
        elif change == "image":
            (inner / "b.png").unlink()
        elif change == "excluded":  # Only the scan of the inner root finds the new name.
            config.scan_exclude = ["inner/*"]
            (inner / "deep").mkdir()
            store.add_root(str(inner / "deep"))
            (inner / "sub/a.txt").rename(inner / "deep/a.txt")
        else:
            inner.rename(temp_dir / "elsewhere")
            if change == "link":
                inner.symlink_to(temp_dir / "elsewhere")
        result = await scanner.scan_root(store.get_root(str(outer)))
        assert (result.files_deleted, result.complete) == (deleted, True)
        present = [d for d in store.iter_all() if d.status != DocumentStatus.DELETED]
        assert [d.document_root for d in present] == [str(inner)] * (2 - deleted)


class TestIgnoredDirectories:
    """Tests for skipping hidden and package/cache directories during scans."""

    @pytest.mark.asyncio
    async def test_scan_root_skips_hidden_and_ignored_directories(
        self,
        store: DocumentStore,
        tmp_path: Path,
    ) -> None:
        """Recursive scans skip hidden subdirectories and package/cache noise dirs."""
        root_dir = tmp_path / "corpus"
        root_dir.mkdir()
        (root_dir / "keep.md").write_text("visible document")
        (root_dir / "sub").mkdir()
        (root_dir / "sub" / "nested.txt").write_text("visible nested document")

        for rel in (
            ".git/README.md",
            ".hidden/nested/secret.txt",
            "node_modules/pkg/README.md",
            "sub/node_modules/other/guide.md",
            "__pycache__/notes.txt",
        ):
            p = root_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"ignored content for {rel}")

        unreadable = root_dir / ".hidden" / "locked"
        unreadable.mkdir(parents=True, exist_ok=True)
        unreadable.chmod(0o000)
        try:
            root = store.add_root(str(root_dir))
            scanner = DocumentScanner(store, recursive=True)
            result = await scanner.scan_root(root)
        finally:
            unreadable.chmod(0o755)

        assert result.complete is True
        assert result.errors == []
        assert result.files_found == 2
        assert result.files_new == 2
        registered = sorted(Path(d.path).name for d in store.iter_summaries())
        assert registered == ["keep.md", "nested.txt"]

    @pytest.mark.asyncio
    async def test_scan_root_allows_hidden_root_directory(
        self,
        store: DocumentStore,
        tmp_path: Path,
    ) -> None:
        """An explicitly registered hidden root directory is still scanned."""
        hidden_root = tmp_path / ".private_docs"
        hidden_root.mkdir()
        (hidden_root / "top.md").write_text("top level")
        (hidden_root / "notes").mkdir()
        (hidden_root / "notes" / "child.txt").write_text("nested child")
        (hidden_root / ".internal").mkdir()
        (hidden_root / ".internal" / "skip.md").write_text("skipped child")

        root = store.add_root(str(hidden_root))
        scanner = DocumentScanner(store, recursive=True)
        result = await scanner.scan_root(root)

        assert result.complete is True
        assert result.files_found == 2
        registered = sorted(Path(d.path).name for d in store.iter_summaries())
        assert registered == ["child.txt", "top.md"]

    @pytest.mark.asyncio
    async def test_scan_root_reconciles_existing_docs_in_ignored_directories(
        self,
        store: DocumentStore,
        tmp_path: Path,
    ) -> None:
        """Previously registered files under now-ignored dirs are reconciled as deleted."""
        root_dir = tmp_path / "corpus"
        root_dir.mkdir()
        keep = root_dir / "keep.md"
        keep.write_text("keep")
        ignored = root_dir / "node_modules" / "pkg" / "README.md"
        ignored.parent.mkdir(parents=True)
        ignored.write_text("package readme")

        root = store.add_root(str(root_dir))
        store.register(path=keep, content_hash="h-keep", document_root=root.path)
        ignored_doc = store.register(
            path=ignored, content_hash="h-ignored", document_root=root.path
        )

        deleted_ids: list[str] = []

        async def on_delete(doc_id) -> None:
            deleted_ids.append(str(doc_id))

        scanner = DocumentScanner(store, recursive=True)
        result = await scanner.scan_root(root, delete_callback=on_delete)

        assert result.complete is True
        assert result.files_found == 1
        assert result.files_deleted == 1
        assert deleted_ids == [str(ignored_doc.id)]
        refreshed = store.read(ignored_doc.id)
        assert refreshed is not None
        assert refreshed.status == DocumentStatus.DELETED


class TestScanResult:
    """Tests for ScanResult."""

    def test_to_dict(self) -> None:
        """ScanResult.to_dict works correctly."""
        from datetime import UTC, datetime

        result = ScanResult(
            root_path="/test/path",
            scanned_at=datetime.now(UTC),
            files_found=10,
            files_new=5,
            files_modified=2,
            files_deleted=1,
            files_skipped=3,
        )

        d = result.to_dict()

        assert d["root_path"] == "/test/path"
        assert d["files_found"] == 10
        assert d["files_new"] == 5
        assert d["files_modified"] == 2
        assert d["files_deleted"] == 1
        assert d["files_skipped"] == 3

    def test_to_dict_includes_complete(self) -> None:
        """to_dict surfaces the completeness flag (defaults True)."""
        from datetime import UTC, datetime

        result = ScanResult(root_path="/p", scanned_at=datetime.now(UTC))
        assert result.to_dict()["complete"] is True

        result.complete = False
        assert result.to_dict()["complete"] is False
