"""MkDocs hook for the docs site (docs.pymetrix.org).

The pages in ``docs/`` also link to files elsewhere in the repository (README, CHANGELOG, examples, the how-to pages
under ``src/``, plugin docs under ``packages/``). Those files are not part of the site, so a relative link to one
would be broken there. This hook rewrites each such link to the file on GitHub, so that the pages keep working both
when read on GitHub and on the site. Links inside ``docs/`` are left alone for MkDocs to check.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

REPO_URL = "https://github.com/GeoffHeenan/pymetrix"
BRANCH = "main"

# An inline link or image target: ](target) or ](<target>), with an optional "title" after the target.
_INLINE = re.compile(r"(\]\()(<[^>]*>|[^)\s]+)((?:\s+\"[^\"]*\")?\))")
# A reference definition: [label]: target
_REFDEF = re.compile(r"^(\s{0,3}\[[^\]]+\]:\s*)(<[^>]*>|\S+)", re.MULTILINE)
_FENCE = re.compile(r"^(```|~~~)", re.MULTILINE)


def _rewrite(target: str, page_dir: str, root: Path) -> str:
    bare = target[1:-1] if target.startswith("<") and target.endswith(">") else target
    if not bare or bare.startswith(("#", "/", "mailto:")) or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", bare):
        return target
    path, sep, frag = bare.partition("#")
    resolved = posixpath.normpath(posixpath.join("docs", page_dir, path))
    if resolved.startswith(".."):
        return target  # outside the repository: left as written
    is_dir = (root / resolved).is_dir()
    if resolved == "docs" or resolved.startswith("docs/"):
        # Inside the site: MkDocs checks it. A folder with no index page has no page on the site, so it goes to
        # GitHub's folder listing, as it does when the page is read on GitHub.
        if not (is_dir and not any((root / resolved / name).is_file() for name in ("index.md", "README.md"))):
            return target
    kind = "tree" if is_dir else "blob"
    return f"{REPO_URL}/{kind}/{BRANCH}/{resolved}{sep}{frag}"


def on_page_markdown(markdown: str, page, config, files):  # noqa: ARG001 - MkDocs hook signature
    root = Path(config["docs_dir"]).resolve().parent
    page_dir = posixpath.dirname(page.file.src_uri)

    def fix(text: str) -> str:
        text = _INLINE.sub(lambda m: m.group(1) + _rewrite(m.group(2), page_dir, root) + m.group(3), text)
        return _REFDEF.sub(lambda m: m.group(1) + _rewrite(m.group(2), page_dir, root), text)

    # Leave fenced code blocks as they are: rewrite only the text between fences.
    parts = re.split(r"(^(?:```|~~~).*?^(?:```|~~~)[^\n]*$)", markdown, flags=re.MULTILINE | re.DOTALL)
    return "".join(part if _FENCE.match(part) else fix(part) for part in parts)
