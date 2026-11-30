from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess

from setuptools import setup

BASE_VERSION = "0.3.0"


def _compute_version() -> str:
    here = Path(__file__).resolve().parent
    pkg_info = here / "PKG-INFO"
    if not (here / ".git").exists() and pkg_info.is_file():
        m = re.search(r"(?m)^Version:\s*(\S+)\s*$", pkg_info.read_text(encoding="utf-8", errors="replace"))
        if m:
            return m.group(1)
    try:
        top = Path(
            os.fsdecode(
                subprocess.check_output(
                    ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        ).resolve()
        if top == here:
            count = subprocess.check_output(
                ["git", "-C", str(top), "rev-list", "--count", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            sha = subprocess.check_output(
                ["git", "-C", str(top), "rev-parse", "--short=8", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            diff = subprocess.check_output(
                ["git", "-C", str(top), "diff", "--no-ext-diff", "--binary", "HEAD", "--"],
                stderr=subprocess.DEVNULL,
            )
            untracked = subprocess.check_output(
                ["git", "-C", str(top), "ls-files", "--others", "--exclude-standard", "-z"],
                stderr=subprocess.DEVNULL,
            )
            dirty = ""
            if diff or untracked:
                digest = hashlib.sha256(diff)
                for item in sorted(set(untracked.split(b"\0")) - {b""}):
                    p = top / os.fsdecode(item)
                    digest.update(item + b"\0")
                    if p.is_symlink():
                        digest.update(b"L" + os.fsencode(os.readlink(p)))
                    elif p.is_file():
                        digest.update(b"X" if p.stat().st_mode & 0o111 else b"F")
                        digest.update(p.read_bytes())
                dirty = f".d{digest.hexdigest()[:8]}"
            if count.isdigit() and sha:
                return f"{BASE_VERSION}+{count}.g{sha}{dirty}"
    except Exception:
        pass
    digest = hashlib.sha256()
    for item in sorted((here / "src").rglob("*")):
        if item.is_file() and "__pycache__" not in item.parts and item.suffix not in {".pyc", ".pyo"}:
            rel = item.relative_to(here).as_posix()
            digest.update(rel.encode("utf-8") + b"\0" + item.read_bytes() + b"\0")
    return f"{BASE_VERSION}+sdist.{digest.hexdigest()[:8]}"


setup(version=_compute_version())
