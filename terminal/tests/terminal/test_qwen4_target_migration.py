import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def preparer():
    profile = Path(__file__).resolve().parents[3] / "profiles/qwen4-35b/strata-native/prepare_assets.py"
    spec = importlib.util.spec_from_file_location("ud_target_preparer", profile)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reuse_target_only_without_external_draft(preparer, monkeypatch, tmp_path):
    for name in preparer.TARGET_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    expected = preparer.target_manifest(tmp_path)
    outputs = expected["outputs"]
    fingerprint = hashlib.sha256(json.dumps(outputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(preparer, "LEGACY_TARGET_DIGEST", fingerprint)
    (tmp_path / "artifact-sha256.json").write_text(json.dumps({**outputs, "unused-old.pack": "old"}))
    dense = tmp_path / "pack/dense.bin"
    original = dense.stat()
    preparer.verify_existing(tmp_path)
    assert json.loads((tmp_path / preparer.MANIFEST).read_text()) == expected
    assert (dense.stat().st_ino, dense.stat().st_mtime_ns) == (original.st_ino, original.st_mtime_ns)
    preparer.verify_existing(tmp_path)
    dense.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Target files differ"):
        preparer.verify_existing(tmp_path)


def test_another_targets_legacy_receipt_is_rejected(preparer, tmp_path):
    for name in preparer.TARGET_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"different model")
    (tmp_path / "artifact-sha256.json").write_text(json.dumps(preparer.target_manifest(tmp_path)["outputs"]))
    with pytest.raises(ValueError, match="published UD-Q4_K_M target"):
        preparer.verify_existing(tmp_path)
    assert not (tmp_path / preparer.MANIFEST).exists()
