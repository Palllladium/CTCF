import io
import tarfile

import pytest

from tools.analysis.certificate.restore_fields import restore
from tools.analysis.run_artifacts import sha256_file


def test_selective_restore(tmp_path):
    path, dest = tmp_path / "weights.tar.gz", tmp_path / "models"
    with tarfile.open(path, "w:gz") as archive:
        for name in ["home/results/experiment/ckpt/best.pth", "../other/best.pth", "../unrelated"]:
            entry = tarfile.TarInfo(name)
            entry.size = 3
            archive.addfile(entry, io.BytesIO(b"abc"))
    targets = {"experiment/ckpt/best.pth": "model"}
    digest = sha256_file(path)
    with pytest.raises(ValueError, match="Wrong SHA256"):
        restore(path, dest, "invalid", targets)
    with pytest.raises(ValueError, match="Ambiguous"):
        restore(path, dest, digest, {"best.pth": "model"})
    assert not dest.exists()
    restore(path, dest, digest, targets)
    restore(path, dest, digest, targets)
    assert not (tmp_path / "unrelated").exists()
    existing = dest / "model.pth"
    assert existing.read_bytes() == b"abc"
    existing.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        restore(path, dest, digest, targets)
    assert existing.read_bytes() == b"old"
