"""Reports are written in full before they replace an earlier one: a save that fails part way leaves the earlier
report (and, for Markdown, its figures) as it was, and nothing behind."""

import pytest

from pymetrix import Dataset
from pymetrix.report import Report


class Refused(OSError):
    pass


def _report(title="First"):
    data = Dataset.example("sample_macro")
    return Report(title).text("Some text.").add(data.graph("y") if hasattr(data, "graph") else data.plot("y"), caption="Output")


def _fail_while_writing(monkeypatch, suffix):
    from pathlib import Path

    def partly(target):
        Path(target).write_bytes(b"partial")
        raise Refused("the disk is full")

    if suffix in (".html", ".md"):
        real = Path.write_text

        def write_text(self, text, *args, **kwargs):
            if self.name.startswith(("report", ".report")) and (self.suffix in (".html", ".md") or self.name.endswith(".tmp")):
                partly(self)
            return real(self, text, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", write_text)
    elif suffix == ".xlsx":
        import openpyxl

        monkeypatch.setattr(openpyxl.Workbook, "save", lambda self, target: partly(target))
    else:
        import docx.document

        monkeypatch.setattr(docx.document.Document, "save", lambda self, target: partly(target))


@pytest.mark.parametrize("suffix", [".html", ".md", ".xlsx", ".docx"])
def test_a_failed_save_keeps_the_earlier_report(tmp_path, monkeypatch, suffix):
    if suffix == ".xlsx":
        pytest.importorskip("openpyxl")
    if suffix == ".docx":
        pytest.importorskip("docx")
    path = tmp_path / f"report{suffix}"
    _report().save(path)
    before = path.read_bytes()
    figures = sorted((p.name, p.read_bytes()) for p in (tmp_path / "report_files").iterdir()) if suffix == ".md" else None

    _fail_while_writing(monkeypatch, suffix)  # the file is opened and partly written, then the disk fills
    with pytest.raises(Refused):
        _report("Second").save(path)
    monkeypatch.undo()
    assert path.read_bytes() == before
    if suffix == ".md":
        assert sorted((p.name, p.read_bytes()) for p in (tmp_path / "report_files").iterdir()) == figures
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["report" + suffix] + (["report_files"] if suffix == ".md" else []))


def test_markdown_links_its_figures_folder(tmp_path):
    path = _report().save(tmp_path / "r.md")
    text = path.read_text(encoding="utf-8")
    assert "](r_files/figure-1.png)" in text and (tmp_path / "r_files" / "figure-1.png").exists()
    _report("Again").save(path)  # saving over it replaces both
    assert "# Again" in path.read_text(encoding="utf-8") and (tmp_path / "r_files" / "figure-1.png").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.md", "r_files"]
