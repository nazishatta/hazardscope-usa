import json

import pytest

from deploy import snapshot


def test_release_install(tmp_path, monkeypatch):
    target = tmp_path / "artifacts"
    monkeypatch.setattr(snapshot, "TARGET", target)
    snapshot.install()
    snapshot.install()
    manifest = json.loads((snapshot.HERE / "manifest.json").read_text())
    assert len(manifest) == 12
    for name in manifest:
        path = target / name
        original = path.read_bytes()
        path.write_bytes(b"modified")
        with pytest.raises(ValueError, match="Snapshot mismatch"):
            snapshot.install()
        assert path.read_bytes() == b"modified"
        path.write_bytes(original)


def test_partial_local_group_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "TARGET", tmp_path)
    marker = tmp_path / "local"
    marker.write_bytes(b"preserve")
    with pytest.raises(FileNotFoundError):
        snapshot.install()
    assert list(tmp_path.iterdir()) == [marker]
    assert marker.read_bytes() == b"preserve"
