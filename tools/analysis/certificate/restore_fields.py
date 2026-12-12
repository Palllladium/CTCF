"""Select fixed, hash-pinned inputs from local archives; never unpack archive paths directly."""

import argparse
import shutil
import tarfile
from pathlib import Path

from tools.analysis.run_artifacts import sha256_file

ARCHIVES = {
    "experiment1205.tar.gz": (
        "543e166f291eb023b80e8a1355831b1cebdbd4c61fde526945b9b82a27416ebd",
        {f"P9_CTRL_{name}_L2ONLY_IXI/ckpt/best.pth": name for name in ["VXM", "LKU8", "MAMBA", "VMAMBA"]},
    ),
    "experiment1706.tar.gz": (
        "b4a5d3da3f0442d3e4a5dc751ce6009407bc26563b6bc5a3e81778ebd2a497ba",
        {"P11_CORRMLP_IXI/ckpt/best.pth": "CorrMLP"},
    ),
    "TM_DCA_IXI.tar.gz": (
        "5b1a3c025bd4e54233a1e617f943a4e411d97ff8e3cb9d9be1b314c7665e6385",
        {"best.pth.tar": "DCA", "best.pth": "DCA"},
    ),
    "UTSR_IXI_WREG4_E500.tar.gz": (
        "147cb3ce3e12901fa614c161eda748ad12bd842003832434c9039a9722c74148",
        {"best.pth.tar": "UTSR", "best.pth": "UTSR"},
    ),
    "topology_archive_rtx.tar": ("03c3539d73eb0c4174bb789c7f33efd99a191ccc4acd86267f65d75ade7b2caa", {}),
}


def restore(path, dest, checksum, targets):
    if sha256_file(path) != checksum:
        raise ValueError(f"Wrong SHA256: {path}")
    found = {}
    with tarfile.open(path, "r:*") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            name = Path(entry.name)
            if targets:
                output = next((key + ".pth" for suffix, key in targets.items() if name.match(suffix)), None)
                if output is None:
                    continue
            elif name.match("results/external/convexadam/flows/flow_*.npz"):
                output = "convexadam/" + name.name
            else:
                continue
            if output in found:
                raise ValueError(f"Ambiguous: {found[output].name} and {entry.name}")
            found[output] = entry
        if (targets and set(found) != {key + ".pth" for key in targets.values()}) or (not targets and len(found) != 19):
            raise ValueError(f"Check archive members: found {list(found)}, examples: {archive.getnames()[:6]}")
        for output, entry in sorted(found.items(), key=lambda item: item[1].offset):
            target = dest / output
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".partial")
            with archive.extractfile(entry) as source, partial.open("xb") as sink:
                shutil.copyfileobj(source, sink, length=4 * 1024**2)
            if partial.stat().st_size != entry.size:
                raise OSError(entry.name)
            digest = sha256_file(partial)
            if target.exists():
                if sha256_file(target) != digest:
                    partial.unlink()
                    raise FileExistsError(target)
            else:
                target.hardlink_to(partial)
            partial.unlink()
            print(digest, target, entry.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    failures = []
    for filename, (checksum, targets) in ARCHIVES.items():
        path = args.source / filename
        try:
            restore(path, args.output, checksum, targets)
        except (OSError, ValueError, tarfile.TarError, EOFError) as exc:
            failures.append(filename)
            print("NOT RESTORED", filename, exc, flush=True)
    if failures:
        raise SystemExit("Incomplete: " + ", ".join(failures))
