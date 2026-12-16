"""Check that every relative link and image in the Markdown docs resolves.

Covers ``README.md``, ``docs/**/*.md``, ``viewer/README.md``: Markdown links and images
(``[text](path)``, ``![alt](path)``), HTML ``<img src>`` / ``<a href>``, and ``#anchor``
fragments (against the target file's headings, GitHub style). External URLs are skipped.

    python scripts/dev/check_links.py        # exit 1 and list the broken links
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML = re.compile(r"<(?:img|a)\b[^>]*?\b(?:src|href)=\"([^\"]+)\"", re.I)
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^(```|~~~)")


def markdown_files(root: Path = ROOT) -> list[Path]:
    files = [root / "README.md", root / "viewer" / "README.md", *sorted((root / "docs").rglob("*.md"))]
    return [f for f in files if f.exists()]


def _strip_code(text: str) -> list[str]:
    """Lines outside fenced code blocks, with inline code removed."""
    out, fenced = [], False
    for line in text.splitlines():
        if FENCE.match(line.strip()):
            fenced = not fenced
            continue
        if not fenced:
            out.append(re.sub(r"`[^`]*`", "", line))
    return out


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"[*_`]|\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    seen: dict[str, int] = {}
    out = set()
    for line in _strip_code(path.read_text(encoding="utf-8")):
        m = HEADING.match(line)
        if not m:
            continue
        s = slug(m.group(1))
        n = seen.get(s, 0)
        seen[s] = n + 1
        out.add(s if n == 0 else f"{s}-{n}")
    return out


def broken_links(files: list[Path]) -> list[str]:
    problems = []
    for md in files:
        for line in _strip_code(md.read_text(encoding="utf-8")):
            for target in LINK.findall(line) + HTML.findall(line):
                if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I):  # http:, https:, mailto:
                    continue
                path_part, _, frag = target.partition("#")
                dest = (md.parent / path_part).resolve() if path_part else md
                where = f"{md.resolve().relative_to(ROOT)}: {target}"
                if not dest.exists():
                    problems.append(f"{where} (missing file)")
                elif frag and dest.suffix == ".md" and frag not in anchors(dest):
                    problems.append(f"{where} (no heading #{frag})")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    files = markdown_files()
    problems = broken_links(files)
    for p in problems:
        print(p)
    print(f"{len(files)} files checked, {len(problems)} broken link(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
