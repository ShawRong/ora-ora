"""Scan tracked files with generic patterns and optional ORA_ORA_EXTRA_DENYLIST rules."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

GENERIC_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("macos_user_home", re.compile(r"/Users/", re.I)),
    ("local_storage", re.compile(r"/(?:nvme|data)/", re.I)),
    ("private_ipv4", re.compile(r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?!\d)")),
    ("private_names", re.compile(r"kda_arch|kda_hw_skill|nvml_field186|kda|580\.105\.08|wattlens|ohmygraph|mext|astra|resserve|faster[_-]ora|rongshuo", re.I)),
    ("linux_user_home", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("mounted_user_home", re.compile(r"/(?:mnt|nvme|data)/home/[A-Za-z0-9._-]+/")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


def _tracked_files() -> list[Path]:
    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    return [REPO_ROOT / p for p in res.stdout.decode("utf-8").split("\x00") if p]


class TestPrivacyAudit(unittest.TestCase):
    def test_tracked_files_are_public(self) -> None:
        patterns = list(GENERIC_FORBIDDEN_PATTERNS)
        extra = os.environ.get("ORA_ORA_EXTRA_DENYLIST", "").strip()
        if extra:
            for i, line in enumerate(extra.splitlines()):
                pat = line.strip()
                if pat:
                    patterns.append((f"extra_{i}", re.compile(pat)))

        hits: list[str] = []
        for path in _tracked_files():
            if not path.is_file():
                continue
            text = path.read_bytes().decode("utf-8", errors="replace")
            if path == Path(__file__).resolve():
                for _, pattern in GENERIC_FORBIDDEN_PATTERNS:
                    text = text.replace(f're.compile(r"{pattern.pattern}"', 're.compile(r""')
            rel = path.relative_to(REPO_ROOT)
            for lineno, line in enumerate([str(rel), *text.splitlines()]):
                for label, pat in patterns:
                    if pat.search(line):
                        hits.append(f"{rel}:{lineno} [{label}]")
        self.assertEqual(hits, [], msg="Private data found:\n" + "\n".join(hits))


if __name__ == "__main__":
    unittest.main()
