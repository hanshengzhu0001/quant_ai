import json
from pathlib import Path

from quant_ai.provenance import redact, write_json_atomic


def test_redact_is_recursive() -> None:
    payload = {
        "OPENAI_API_KEY": "danger",
        "GOOGLE_API_KEY_PRESENT": True,
        "nested": {"access_token": "danger", "safe": 3},
    }
    assert redact(payload) == {
        "OPENAI_API_KEY": "<redacted>",
        "GOOGLE_API_KEY_PRESENT": True,
        "nested": {"access_token": "<redacted>", "safe": 3},
    }


def test_atomic_writer_never_persists_secret(tmp_path: Path) -> None:
    output = tmp_path / "manifest.json"
    write_json_atomic(output, {"api_key": "do-not-write", "result": "ok"})
    data = json.loads(output.read_text())
    assert data["api_key"] == "<redacted>"
    assert not output.with_suffix(".json.tmp").exists()
