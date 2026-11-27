import json
import zipfile

from tools.analysis.run_artifacts import package_run


def test_two_packages_of_one_run_keep_their_own_manifests(tmp_path):
    run = tmp_path / "run"
    (run / "exit_codes").mkdir(parents=True)
    (run / "exit_codes/first.txt").write_text("0")
    (run / "preview.png").write_bytes(b"png")
    package_run(run, tmp_path / "early", 0, ["first"], "head", "EARLY")
    package_run(run, tmp_path / "late", 0, ["first", "other"], "head", "LATE")
    with zipfile.ZipFile(tmp_path / "early__COMPLETE.zip") as handle:
        assert json.loads(handle.read("early__COMPLETE/package_manifest.json"))["label"] == "EARLY"
        assert "early__COMPLETE/preview.png" in handle.namelist()
    assert json.loads((run / "package_manifest.json").read_text())["label"] == "LATE"


def test_combined_package_includes_external_logs_and_excludes_heavy_payload(tmp_path):
    run, external = tmp_path / "run", tmp_path / "outside"
    (run / "exit_codes").mkdir(parents=True)
    external.mkdir()
    (run / "exit_codes/work.txt").write_text("0")
    (external / "metrics.csv").write_text("epoch,dice\n0,0.5\n")
    (external / "last.pth").write_bytes(b"weights")
    assert package_run(run, tmp_path / "export", 0, ["work"], "head", "TEST", [external]) == "COMPLETE"
    with zipfile.ZipFile(tmp_path / "export__COMPLETE.zip") as handle:
        names = handle.namelist()
        assert any(name.endswith("external/0_outside/metrics.csv") for name in names)
        assert not any(name.endswith("last.pth") for name in names)
