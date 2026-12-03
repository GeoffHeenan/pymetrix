"""Assemble the documentation site's sources into one folder, for MkDocs (https://docs.pymetrix.org).

    python scripts/build_docs_site.py            # assemble build/docs-src/ (then: mkdocs build --strict)
    python scripts/build_docs_site.py --build    # assemble, then mkdocs build --strict (into build/site/)
    python scripts/build_docs_site.py --serve    # assemble, then mkdocs serve (a preview at http://127.0.0.1:8000)

The documentation is spread over the repository: docs/, the task pages in src/pymetrix/howto/, the root's README,
CHANGELOG, GOVERNANCE, CONTRIBUTING, SECURITY and TRADEMARKS, and the in-app help topics (``add_topic`` in src/pymetrix/help.py
and the modules it loads). This script copies the published ones into build/docs-src/ (gitignored, rebuilt each
time), where mkdocs.yml's ``docs_dir`` points:

- every relative link is rewritten: to a page the site publishes, as a link to that page; to anything else in the
  repository (code, notebooks, examples, tests, internal notes), as an absolute link to it on GitHub's ``main``;
- ``pymetrix:topic/...`` help links become links to the exported help topic (or the How do I page, or the
  Defaults page); other ``pymetrix:`` links (to a dialog's help) become their text;
- the task pages' front matter is dropped, its ``summary`` kept as the page's description, and a page that is a
  walkthrough (``pymetrix.howto.has_walkthrough``) gets a tip under "In the app": follow it step by step in the app,
  View → Guide → How do I → its title (``WALKTHROUGH_TIP``);
- the help topics are written as pages under help/, grouped in the navigation by ``HELP_GROUPS`` below.

The order of the How do I pages and the help topics' groups are not written in mkdocs.yml: this script writes them to
build/docs-nav.json, and ``on_config`` below (mkdocs.yml loads this file as a hook) puts them into the navigation.

Pages left out on purpose (``EXCLUDED``): the release procedure, internal notes, the pitch and the internal design
notes. Links to them go to GitHub. tests/test_docs_site.py checks that every link in the assembled folder resolves.
"""

from __future__ import annotations

import json
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "build" / "docs-src"
NAV_FILE = ROOT / "build" / "docs-nav.json"
GITHUB = "https://github.com/GeoffHeenan/pymetrix"

# repository files published as pages, outside docs/: repository path -> site path
ROOT_PAGES = {
    "README.md": "index.md",
    "CHANGELOG.md": "project/changelog.md",
    "GOVERNANCE.md": "project/governance.md",
    "CONTRIBUTING.md": "project/contributing.md",
    "SECURITY.md": "project/security.md",
    "TRADEMARKS.md": "project/trademarks.md",
}

# docs/ pages left out of the site (their links go to GitHub): fnmatch-style patterns on the path under docs/
EXCLUDED = ("releasing.md", "pitch.md", "notes/*", "design/*")
# ... except these design notes, which read as public design documents
INCLUDED_DESIGN = ("design/plugins.md", "design/provenance.md")

# files the site uses that are not pages: repository path -> site path
ASSETS = {
    "src/pymetrix_app/icons/pymetrix.png": "assets/logo.png",
    "docs/assets/extra.css": "assets/extra.css",
}

# help topics published elsewhere on the site: topic id -> site path
TOPIC_PAGES = {"defaults": "defaults.md", "how-do-i": "how-do-i/index.md"}
HOWTO_PREFIX = "howto-"

# the help topics' groups in the navigation, in order; a topic in none of them goes under "Other topics"
HELP_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("Getting oriented", ("coming-from-eviews", "coming-from-iris", "terms", "algebraic-notation", "chart-look",
                          "exercises")),
    ("Data and workflow", ("data-connectors", "large-data", "derived-series", "samples", "selections-and-loops",
                           "generate-for-each", "frequency-conversion", "temporal-disaggregation", "matrices",
                           "distributions-and-moments", "seasonal-adjustment", "trend-cycle-filters",
                           "programs-and-projects", "reports", "custom-estimators", "translation-framework")),
    ("Regression and estimation", ("least-squares", "regression-arrays", "instrumental-variables", "systems",
                                   "maximum-likelihood", "quantile-regression", "robust-regression", "nonparametric",
                                   "bayesian-equations", "simulation-estimation", "ardl", "count-series",
                                   "diagnostic-tests", "general-to-specific", "specification-sensitivity", "margins",
                                   "bootstrap-bands")),
    ("Panels and microeconometrics", ("panel-data", "panel-data-tools", "dynamic-panels", "interactive-fixed-effects",
                                      "conditional-logit", "nested-and-mixed-logit", "survival-analysis",
                                      "treatment-effects", "staggered-did", "synthetic-did", "double-ml",
                                      "causal-forest", "shift-share", "spatial", "shap-values", "conformal-prediction",
                                      "factor-analysis", "k-means-clusters")),
    ("Time series and VARs", ("unit-roots", "cointegration", "var", "structural-var", "proxy-svar", "bayesian-var",
                              "large-and-switching-vars", "tvp-var", "panel-var", "local-projections", "garch",
                              "markov-switching", "smooth-transition", "generalised-impulse-responses",
                              "interventions", "spectral-analysis", "state-space", "growth-at-risk")),
    ("Forecasting and nowcasting", ("forecast-workflow", "nowcasting", "nowcasting-models", "nowcast-evaluation",
                                    "real-time-data", "component-bridges", "midas", "surveillance-heatmaps")),
    ("Models and their solution", ("model-solution", "forward-looking-models", "dynare-files", "perturbation",
                                   "global-sensitivity", "likelihood-gradient", "particle-smoother")),
]

# under "In the app" on a task page that is a walkthrough (the Guide panel of pymetrix-guide); the link is relative to
# the page's source, src/pymetrix/howto/
WALKTHROUGH_TIP = """!!! tip "Follow this step by step in the app"
    **View → Guide → How do I → {title}**. The Guide panel takes you through these steps one at a time: **Open…**
    opens each step's dialog filled in, **Show me** runs it, and each step is ticked when its result is there. In
    the app's help, the page's **Walk me through this** opens it. The Guide is in the
    [pymetrix-guide plugin](../../../packages/pymetrix-guide/README.md), which is experimental
    (`pip install --pre "pymetrix[guide]"`; the walkthroughs come with its release after 0.1.0a1).
"""

IMAGE_SUFFIXES = {".png", ".svg", ".jpg", ".jpeg", ".gif", ".webp"}

_FENCE = re.compile(r"^\s*(```|~~~)")
_CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+?\1")
_INLINE = re.compile(r"(!?)\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*(<[^>]*>|[^)\s]+)(\s+\"[^\"]*\")?\s*\)")
_REFDEF = re.compile(r"^([ ]{0,3}\[[^\]\n]+\]:[ \t]*)(\S+)(.*)$", re.MULTILINE)
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def _excluded(docs_path: str) -> bool:
    from fnmatch import fnmatch

    return docs_path not in INCLUDED_DESIGN and any(fnmatch(docs_path, p) for p in EXCLUDED)


def _howto_pages() -> list:
    sys.path.insert(0, str(ROOT / "src"))
    from pymetrix.howto import pages

    return pages()


def page_map() -> dict[str, str]:
    """Every published Markdown file: repository path -> site path."""
    out = dict(ROOT_PAGES)
    for path in sorted((ROOT / "docs").rglob("*.md")):
        rel = path.relative_to(ROOT / "docs").as_posix()
        if rel.startswith("assets/") or _excluded(rel):
            continue
        out[f"docs/{rel}"] = "how-do-i/index.md" if rel == "how-do-i/README.md" else rel
    for page in _howto_pages():
        out[page.path.relative_to(ROOT).as_posix()] = f"how-do-i/{page.path.name}"
    return out


class Assembler:
    """Writes the site's sources into ``staging`` and the navigation's generated sections into ``nav_file``."""

    def __init__(self, staging: Path = STAGING, nav_file: Path = NAV_FILE) -> None:
        self.staging, self.nav_file = staging, nav_file
        self.pages = page_map()
        self.assets: dict[str, str] = dict(ASSETS)  # repository path -> site path, images found on the way too
        self.unresolved: list[tuple[str, str]] = []  # (site page, link) that no rule resolved
        self.topic_ids: set[str] = set()

    # links ---------------------------------------------------------------------------------------------------

    def topic_target(self, topic_id: str) -> str | None:
        """The site path of a help topic's page, or None when the site has no such topic."""
        if topic_id in TOPIC_PAGES:
            return TOPIC_PAGES[topic_id]
        if topic_id.startswith(HOWTO_PREFIX):
            return f"how-do-i/{topic_id[len(HOWTO_PREFIX):]}.md"
        if topic_id in self.topic_ids:
            return f"help/{topic_id}.md"
        return None

    def rewrite_target(self, target: str, source: str | None, site_path: str) -> str | None:
        """A link's new target, or None for "drop the link and keep its text". ``source`` is the repository path the
        link was written in (None for generated pages, whose only relative links are ``pymetrix:`` ones)."""
        if target.startswith("#") or target.startswith("mailto:"):
            return target
        if target.startswith("pymetrix:"):
            kind, _, key = target.removeprefix("pymetrix:").partition("/")
            found = self.topic_target(key) if kind == "topic" else None
            return posixpath.relpath(found, posixpath.dirname(site_path) or ".") if found else None
        if _SCHEME.match(target) or target.startswith("//"):
            return target
        if source is None:
            self.unresolved.append((site_path, target))
            return target
        path, _, anchor = target.partition("#")
        anchor = f"#{anchor}" if anchor else ""
        if not path:
            return target
        repo = posixpath.normpath(posixpath.join(posixpath.dirname(source), path.replace("%20", " ")))
        here = posixpath.dirname(site_path) or "."
        if repo in self.pages:
            return posixpath.relpath(self.pages[repo], here) + anchor
        full = ROOT / repo
        if repo.startswith("..") or not full.exists():
            self.unresolved.append((site_path, target))
            return target
        if full.is_file() and full.suffix.lower() in IMAGE_SUFFIXES:
            dest = self.assets.setdefault(repo, repo[len("docs/"):] if repo.startswith("docs/") else f"_repo/{repo}")
            return posixpath.relpath(dest, here)
        kind = "tree" if full.is_dir() else "blob"
        return f"{GITHUB}/{kind}/main/{repo}{anchor}"

    def rewrite_links(self, text: str, source: str | None, site_path: str) -> str:
        """Rewrite the links outside fenced code blocks; a link's text may run over lines, so the text between two
        fences is rewritten as one piece."""
        out, prose, fence = [], [], None

        def flush() -> None:
            if prose:
                out.append(self._rewrite_prose("\n".join(prose), source, site_path))
                prose.clear()

        for line in text.split("\n"):
            m = _FENCE.match(line)
            if fence:
                if m and m.group(1) == fence:
                    fence = None
                out.append(line)
            elif m:
                flush()
                fence = m.group(1)
                out.append(line)
            else:
                prose.append(line)
        flush()
        return "\n".join(out)

    def _rewrite_prose(self, chunk: str, source: str | None, site_path: str) -> str:
        def fix_ref(m: re.Match) -> str:
            new = self.rewrite_target(m.group(2).strip("<>"), source, site_path)
            return m.group(0) if new is None else m.group(1) + new + m.group(3)

        chunk = _REFDEF.sub(fix_ref, chunk)
        # code spans keep their text: link-like text in them is code, not a link
        spans: list[str] = []

        def hide(m: re.Match) -> str:
            spans.append(m.group(0))
            return f"\x00{len(spans) - 1}\x00"

        hidden = _CODE_SPAN.sub(hide, chunk)

        def fix(m: re.Match) -> str:
            bang, label, target, title = m.group(1), m.group(2), m.group(3).strip("<>"), m.group(4) or ""
            new = self.rewrite_target(target, source, site_path)
            if new is None:
                return label
            return f"{bang}[{label}]({new}{title})"

        hidden = _INLINE.sub(fix, hidden)
        return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], hidden)

    # pages ---------------------------------------------------------------------------------------------------

    def write(self, site_path: str, text: str) -> None:
        dest = self.staging / site_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")

    def markdown_page(self, repo_path: str, site_path: str) -> None:
        from pymetrix.help import _front_matter

        meta, text = _front_matter((ROOT / repo_path).read_text(encoding="utf-8"))
        text = self.walkthrough_tip(repo_path, text)
        text = self.rewrite_links(text, repo_path, site_path)
        head = ""
        if meta.get("summary"):
            head = "---\n" + f"description: {json.dumps(str(meta['summary']), ensure_ascii=False)}\n" + "---\n\n"
        self.write(site_path, head + text.lstrip("\n"))

    def walkthrough_tip(self, repo_path: str, text: str) -> str:
        """A task page that is a walkthrough, with the tip under "In the app"; any other page as it is."""
        from pymetrix.howto import has_walkthrough

        page = next((p for p in _howto_pages() if p.path.relative_to(ROOT).as_posix() == repo_path), None)
        if page is None or not has_walkthrough(page):
            return text
        tip = WALKTHROUGH_TIP.format(title=page.title)
        return re.sub(r"^## In the app\n", lambda m: f"{m.group(0)}\n{tip}", text, count=1, flags=re.MULTILINE)

    def topic_page(self, t) -> None:
        from pymetrix.help import _TOPICS, reference_markdown

        site_path = f"help/{t.id}.md"
        out = [f"# {t.title}", "",
               f"*In the app: **Help → Help contents**, {t.title}.*", "", t.text]
        if t.see_also:
            out += ["", "## See also", ""]
            out += [f"- [{_TOPICS[s].title if s in _TOPICS else s}](pymetrix:topic/{s})" for s in t.see_also]
        if t.references:
            out += ["", "## References", ""] + [reference_markdown(r) for r in t.references]
        self.write(site_path, self.rewrite_links("\n".join(out) + "\n", None, site_path))

    def help_topics(self) -> list:
        """Export the help topics; return the navigation's groups: [(group title, [(topic title, site path)])]."""
        sys.path.insert(0, str(ROOT / "src"))
        from pymetrix.help import topics

        published = [t for t in topics() if t.id not in TOPIC_PAGES and not t.id.startswith(HOWTO_PREFIX)]
        self.topic_ids = {t.id for t in published}
        by_id = {t.id: t for t in published}
        for t in published:
            self.topic_page(t)
        groups, placed = [], set()
        for title, ids in HELP_GROUPS:
            members = sorted((by_id[i] for i in ids if i in by_id), key=lambda t: t.title.lower())
            placed |= {t.id for t in members}
            if members:
                groups.append((title, [(t.title, f"help/{t.id}.md") for t in members]))
        rest = sorted((t for t in published if t.id not in placed), key=lambda t: t.title.lower())
        if rest:
            groups.append(("Other topics", [(t.title, f"help/{t.id}.md") for t in rest]))
        lines = ["# Help topics", "",
                 "The background pages of the app's help (**Help → Help contents**): the statistics and econometrics "
                 "behind the dialogs, and how pymetrix does things. Each dialog's own help, with its settings, is in "
                 "the app.", ""]
        for title, members in groups:
            lines += [f"## {title}", ""] + [f"- [{name}]({posixpath.relpath(p, 'help')})" for name, p in members] + [""]
        self.write("help/index.md", "\n".join(lines))
        return groups

    def run(self) -> dict:
        if self.staging.exists():
            shutil.rmtree(self.staging)
        self.staging.mkdir(parents=True)
        groups = self.help_topics()  # first: topic links in the pages need to know which topics exist
        for repo_path, site_path in self.pages.items():
            self.markdown_page(repo_path, site_path)
        for repo_path, site_path in self.assets.items():
            dest = self.staging / site_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / repo_path, dest)
        nav = {
            "how_do_i": [{p.title: f"how-do-i/{p.path.name}"} for p in _howto_pages()],
            "help": [{title: [{name: path} for name, path in members]} for title, members in groups],
        }
        self.nav_file.write_text(json.dumps(nav, indent=1, ensure_ascii=False), encoding="utf-8")
        return nav


def assemble(staging: Path = STAGING, nav_file: Path = NAV_FILE, verbose: bool = True) -> Assembler:
    a = Assembler(staging, nav_file)
    a.run()
    if verbose:
        pages = sum(1 for _ in staging.rglob("*.md"))
        print(f"-> {staging}: {pages} pages, {len(a.topic_ids)} help topics")
        for page, link in a.unresolved:
            print(f"   unresolved link in {page}: {link}")
    return a


# the MkDocs hook (mkdocs.yml: hooks) ---------------------------------------------------------------------------

def on_config(config, **kwargs):
    """Fill the "How do I" and "Help topics" sections of the navigation from build/docs-nav.json."""
    if not NAV_FILE.exists():
        raise SystemExit("build/docs-nav.json is missing: run python scripts/build_docs_site.py first")
    nav = json.loads(NAV_FILE.read_text(encoding="utf-8"))
    for item in config.nav or []:
        if isinstance(item, dict) and "How do I" in item:
            item["How do I"] = [{"Overview": "how-do-i/index.md"}, *nav["how_do_i"]]
        if isinstance(item, dict) and "Help topics" in item:
            item["Help topics"] = [{"Overview": "help/index.md"}, *nav["help"]]
    return config


def main(argv: list[str]) -> int:
    assemble()
    if "--build" in argv:
        return subprocess.call([sys.executable, "-m", "mkdocs", "build", "--strict"], cwd=ROOT)
    if "--serve" in argv:
        return subprocess.call([sys.executable, "-m", "mkdocs", "serve"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
