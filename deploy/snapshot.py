"""Install the reviewed release into a clean checkout, never replace local outputs."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "artifacts"


def verify(root):
    manifest = json.loads((HERE / "manifest.json").read_text())
    for name, expected in manifest.items():
        data = (root / name).read_bytes()
        if [len(data), sha256(data).hexdigest()] != expected:
            raise ValueError(f"Snapshot mismatch in {name}")
    return manifest


def install():
    if not TARGET.exists():
        source = HERE / "snapshot"
        with TemporaryDirectory(dir=TARGET.parent) as temp:
            for name in verify(source):
                path = Path(temp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((source / name).read_bytes())
            verify(Path(temp))
            try:
                Path(temp).rename(TARGET)
            except OSError:
                if not TARGET.is_dir():
                    raise
    verify(TARGET)


if __name__ == "__main__":
    install()
