from typer.testing import CliRunner

from echo.cli import app

runner = CliRunner()


def test_status_reads_registry_and_empty_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHO_DATA_DIR", str(tmp_path))
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert "KR1 events in registry" in result.output and "with raw files in L0: 0" in result.output


def test_verify_flags_tampering(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from echo.l0.manifest import Manifest
    from echo.l0.store import RawStore
    from echo.models import RawObject

    monkeypatch.setenv("ECHO_DATA_DIR", str(tmp_path))
    store = RawStore(tmp_path)
    sha, size = store.put_bytes(b"x")
    Manifest(tmp_path / "manifest.jsonl").append(RawObject(
        sha256=sha, event_id="2025-01-07-x", adapter="pdf", adapter_version="1", kind="pdf",
        source_url="https://example.com", fetched_at=datetime.now(UTC), size_bytes=size, media_type="application/pdf"))
    assert runner.invoke(app, ["verify"]).exit_code == 0
    path = store.path_for(sha)
    path.chmod(0o644)
    path.write_bytes(b"y")
    result = runner.invoke(app, ["verify"])
    assert result.exit_code == 1 and "1 hash mismatches" in result.output


def test_fetch_without_selection_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHO_DATA_DIR", str(tmp_path))
    assert runner.invoke(app, ["fetch"]).exit_code != 0


def test_env_file_does_not_override_the_environment(tmp_path, monkeypatch):
    from echo.cli import load_env_file

    env = tmp_path / ".env"
    env.write_text("# comment\nECHO_TEST_A=from-file\nECHO_TEST_B='quoted'\nECHO_TEST_EMPTY=\n")
    monkeypatch.setenv("ECHO_TEST_A", "from-env")
    monkeypatch.delenv("ECHO_TEST_B", raising=False)
    monkeypatch.delenv("ECHO_TEST_EMPTY", raising=False)
    load_env_file(env)
    import os
    assert os.environ["ECHO_TEST_A"] == "from-env"
    assert os.environ["ECHO_TEST_B"] == "quoted"
    assert "ECHO_TEST_EMPTY" not in os.environ
    monkeypatch.delenv("ECHO_TEST_B")
