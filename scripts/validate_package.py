"""Audit a source-only SymKT release directory or archive."""

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
from zipfile import ZipFile

TOP_LEVEL = {
    ".gitattributes", ".github", ".gitignore", "CITATION.cff", "LICENSE",
    "PROVENANCE.md", "README.md", "THIRD_PARTY_NOTICES.md", "docs",
    "experiments", "licenses", "pyproject.toml", "requirements-experiments.txt",
    "results", "scripts", "src", "tests",
}
SUFFIXES = {".cff", ".csv", ".gz", ".json", ".md", ".py", ".toml", ".txt", ".yml"}
BARE = {".gitattributes", ".gitignore", "LICENSE"}
GENERATED = {"runtime", "artifacts", "__pycache__", ".git", ".pytest_cache", "qa"}
LOCAL = re.compile(rb"[A-Z]:(?:/|\\)+(?:Rsearch|Research|Users|dhx)(?:/|\\)", re.I)
SECRET = re.compile(rb"(?:gh[pousr]_[A-Za-z0-9_]{25,}|github_pat_[A-Za-z0-9_]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def check(path, content):
    name = PurePosixPath(path)
    if (name.is_absolute() or ".." in name.parts or name.parts[0] not in TOP_LEVEL
            or GENERATED.intersection(name.parts)
            or (name.suffix not in SUFFIXES and name.name not in BARE)):
        raise ValueError(f"Unexpected release path {path}")
    if name.suffix == ".gz" and not name.name.endswith("splits.json.gz"):
        raise ValueError(f"Unexpected compressed file {path}")
    if len(content) > 4_000_000:
        raise ValueError(f"Oversized source or metadata file {path}")
    if name.suffix != ".gz" and path != "scripts/validate_package.py" and (LOCAL.search(content) or SECRET.search(content)):
        raise ValueError(f"Potential machine path or credential in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, nargs="?")
    args = parser.parse_args()
    if args.zip:
        with ZipFile(args.zip) as archive:
            if archive.testzip():
                raise ValueError("Corrupt ZIP")
            files = [name for name in archive.namelist() if not name.endswith("/")]
            if len(set(files)) != len(files):
                raise ValueError("Repeated ZIP entry")
            for name in files:
                check(name, archive.read(name))
    else:
        root = Path(__file__).resolve().parents[1]
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().strip("\0").split("\0")
        for name in files:
            check(name, (root / name).read_bytes())
    if not {"README.md", "LICENSE", "CITATION.cff", "src/symkt/decoder.py"}.issubset(files):
        raise ValueError("Missing release files")
    print(f"Validated {len(files)} source and metadata files.")


if __name__ == "__main__":
    main()
