"""Every relative link and image in the Markdown docs must resolve."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location("check_links", ROOT / "scripts" / "dev" / "check_links.py")
check_links = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_links)


def test_markdown_links_resolve():
    assert check_links.broken_links(check_links.markdown_files()) == []
