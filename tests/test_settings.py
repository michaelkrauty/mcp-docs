"""Tests for docs configuration sources."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from mcp_docs.settings import DocsSettings


def test_config_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text('collection_name = "file"\nocr_dpi = 150\nocr_vision_model = "vision"\n')
    monkeypatch.setenv("DOCS_CONFIG", str(config))
    monkeypatch.delenv("VECTOR_COLLECTION_NAME", raising=False)
    monkeypatch.delenv("DOCS_COLLECTION_NAME", raising=False)
    monkeypatch.delenv("DOCS_OCR_DPI", raising=False)
    assert DocsSettings().collection_name == "file"
    assert DocsSettings().ocr_vision_model == "vision"
    monkeypatch.setenv("DOCS_OCR_DPI", "200")
    monkeypatch.setenv("DOCS_COLLECTION_NAME", "docs")
    assert DocsSettings().ocr_dpi == 200
    assert DocsSettings().collection_name == "docs"
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "vector")
    settings = DocsSettings()
    assert settings.collection_name == "vector"
    monkeypatch.delenv("VECTOR_COLLECTION_NAME")
    assert settings.collection_name == "docs"


def test_config_paths_and_disable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "mcp-docs" / "config.toml"
    config.parent.mkdir()
    config.write_text('ocr_vision_model = "xdg"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("DOCS_CONFIG", raising=False)
    monkeypatch.delenv("DOCS_OCR_VISION_MODEL", raising=False)
    assert DocsSettings().ocr_vision_model == "xdg"
    monkeypatch.setenv("DOCS_CONFIG", "")
    assert DocsSettings().ocr_vision_model == ""
    monkeypatch.setenv("DOCS_CONFIG", str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError):
        DocsSettings()


def test_config_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text('ocr_dpi = "invalid"\n')
    monkeypatch.setenv("DOCS_CONFIG", str(config))
    monkeypatch.delenv("DOCS_OCR_DPI", raising=False)
    with pytest.raises(ValidationError):
        DocsSettings()


def test_vector_mixin_delegation() -> None:
    from vector_core.settings import settings as vector_settings

    assert DocsSettings().qdrant_url == vector_settings.qdrant_url


def test_blank_collection_fallbacks_and_validation(tmp_path, monkeypatch):
    from mcp_docs import settings as config

    path = tmp_path / "config.toml"
    path.write_text('collection_name = " file "\n')
    monkeypatch.setenv("DOCS_CONFIG", str(path))
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "")
    monkeypatch.setenv("DOCS_COLLECTION_NAME", " docs ")
    settings = DocsSettings()
    assert settings.collection_name == "docs"
    monkeypatch.setenv("DOCS_COLLECTION_NAME", "   ")
    assert settings.collection_name == "file"
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", " vector ")
    assert settings.collection_name == "vector"
    token = config.collection_override.set(" cli ")
    try:
        assert settings.collection_name == "cli"
    finally:
        config.collection_override.reset(token)
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", " ")
    path.write_text('collection_name = "   "\n')
    monkeypatch.setattr(config, "settings", DocsSettings())
    with pytest.raises(RuntimeError, match="VECTOR_COLLECTION_NAME"):
        config.validate_collection_name()


def test_malformed_toml_names_file(tmp_path, monkeypatch):
    path = tmp_path / "broken.toml"
    path.write_text("collection_name = [")
    monkeypatch.setenv("DOCS_CONFIG", str(path))
    with pytest.raises(ValueError) as exc:
        DocsSettings()
    assert f"Invalid TOML in {path}:" in str(exc.value)
