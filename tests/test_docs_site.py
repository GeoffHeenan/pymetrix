"""The documentation site's sources (scripts/build_docs_site.py): every relative link in the assembled folder resolves,
the internal pages stay out, and every page is in the navigation. Needs MkDocs (docs/requirements.txt), which the
docs workflow installs; skipped without it."""

import importlib.util
import json
import posixpath
import re
from pathlib import Path

import pytest

pytest.importorskip("mkdocs")
yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def _load():
    spec = importlib.util.spec_from_file_location("build_docs_site", ROOT / "scripts" / "build_docs_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    module = _load()
    out = tmp_path_factory.mktemp("docs-site")
    assembler = module.assemble(out / "docs-src", out / "docs-nav.json", verbose=False)
    return module, assembler, out / "docs-src", out / "docs-nav.json"


def _prose(text: str) -> str:
    """The text outside fenced code blocks, with code spans blanked."""
    kept, fence = [], None
    for line in text.split("\n"):
        m = FENCE.match(line)
        if fence:
            fence = None if m and m.group(1) == fence else fence
        elif m:
            fence = m.group(1)
        else:
            kept.append(line)
    return re.sub(r"(`+)(?:(?!\1).)+?\1", "", "\n".join(kept))


def test_every_relative_link_resolves(site):
    _, assembler, staging, _ = site
    assert assembler.unresolved == []
    broken, checked = [], 0
    for page in sorted(staging.rglob("*.md")):
        rel = page.relative_to(staging).as_posix()
        for target in LINK.findall(_prose(page.read_text(encoding="utf-8"))):
            assert not target.startswith("pymetrix:"), f"{rel}: help link left as it is: {target}"
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith(("#", "//")):
                continue
            path = target.split("#")[0]
            checked += 1
            if not (staging / posixpath.normpath(posixpath.join(posixpath.dirname(rel), path))).is_file():
                broken.append(f"{rel}: {target}")
    assert not broken, "links that do not resolve in the site:\n" + "\n".join(broken)
    assert checked > 500  # the guide alone links to dozens of pages: the rewriting ran


def test_links_to_unpublished_files_go_to_github(site):
    _, _, staging, _ = site
    text = (staging / "how-do-i" / "index.md").read_text(encoding="utf-8")
    assert "](https://github.com/GeoffHeenan/pymetrix/tree/main/examples/course)" in text  # a folder
    assert "](estimate-a-var.md)" in text  # a task page, moved next to the index
    guide = (staging / "guide.md").read_text(encoding="utf-8")
    assert "](how-do-i/estimate-the-effect-of-a-policy-change.md)" in guide  # a link whose text runs over two lines


def test_internal_pages_are_left_out(site):
    module, _, staging, _ = site
    pages = {p.relative_to(staging).as_posix() for p in staging.rglob("*.md")}
    for name in ("releasing.md", "pitch.md"):
        assert name not in pages
    assert not any(p.startswith("notes/") for p in pages)
    assert {p for p in pages if p.startswith("design/")} == set(module.INCLUDED_DESIGN)
    assert "index.md" in pages and "how-do-i/index.md" in pages and "project/changelog.md" in pages


def test_every_page_is_in_the_navigation(site):
    module, _, staging, nav_file = site

    class Config:
        nav = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_Loader)["nav"]

    module.NAV_FILE, saved = nav_file, module.NAV_FILE
    try:
        nav = module.on_config(Config).nav
    finally:
        module.NAV_FILE = saved

    def leaves(item):
        if isinstance(item, str):
            yield item
        elif isinstance(item, list):
            for x in item:
                yield from leaves(x)
        elif isinstance(item, dict):
            for x in item.values():
                yield from leaves(x)

    listed = list(leaves(nav))
    assert len(listed) == len(set(listed)), "a page is in the navigation twice"
    pages = {p.relative_to(staging).as_posix() for p in staging.rglob("*.md")}
    assert set(listed) == pages
    help_topics = [p for p in listed if p.startswith("help/") and p != "help/index.md"]
    assert len(help_topics) > 80
    groups = [next(iter(g)) for g in json.loads(nav_file.read_text(encoding="utf-8"))["help"]]
    assert "Other topics" not in groups, \
        "a help topic is in no group: add it to HELP_GROUPS in scripts/build_docs_site.py"


class _Loader(yaml.SafeLoader):
    """mkdocs.yml's ``!!python/...`` tags read as nothing: only the navigation is needed."""


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)
