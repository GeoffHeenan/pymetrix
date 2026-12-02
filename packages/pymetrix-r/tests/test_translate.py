"""R scripts translated: every line has a row, the status counts of each fixture are fixed, the script and the steps
give equal objects, the translation is deterministic and equal to the committed expected script, and each phase 1
construct becomes what docs/design/r-translator.md, section 4, says."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pymetrix.translation import ERROR, LEFT, NOTE, TRANSLATED
from pymetrix.translation.testing import assert_rows_cover, assert_steps_equal_script, status_counts
from pymetrix_r import RTranslation, translate_r

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = FIXTURES / "expected"
DATA = {name: str(FIXTURES / name) for name in ("wages.csv", "firms.csv", "macro.csv")}
COUNTS = {
    "wages.R": {TRANSLATED: 5, NOTE: 18, LEFT: 6, ERROR: 0},
    "firms.R": {TRANSLATED: 3, NOTE: 10, LEFT: 1, ERROR: 0},
    "macro.R": {TRANSLATED: 4, NOTE: 16, LEFT: 5, ERROR: 0},
}


def same(a, b) -> None:
    """Equal as the script and the steps make them: estimates by their parameters and summaries, tests and responses
    by what they print (their provenance has the time they were made), the rest as core's check has them."""
    import numpy as np

    from pymetrix.translation.testing import assert_same

    params = getattr(a, "params", None)
    if params is not None and hasattr(params, "values") and hasattr(params, "names"):
        assert type(a) is type(b) and tuple(params.names) == tuple(b.params.names)
        np.testing.assert_array_equal(np.asarray(params.values), np.asarray(b.params.values))
        assert str(a.summary()) == str(b.summary())
    elif type(a).__name__ in ("TestResult", "IRF", "FEVD", "LagSelection", "Table"):
        assert type(a) is type(b) and str(a) == str(b)
        if hasattr(a, "statistic"):
            assert a.statistic == b.statistic and a.p_value == b.p_value
    else:
        assert_same(a, b)


def fixture(name: str) -> RTranslation:
    return translate_r(FIXTURES / name, DATA)


def portable(script: str) -> str:
    """The script with the fixtures' folder as {fixtures}, so the expected script does not depend on the machine."""
    return script.replace(str(FIXTURES).replace("\\", "\\\\"), "{fixtures}").replace(str(FIXTURES), "{fixtures}")


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_every_line_has_a_row_and_the_counts_are_fixed(name: str) -> None:
    t = fixture(name)
    assert_rows_cover(t)
    assert status_counts(t) == COUNTS[name]
    assert t.report.language == "R"


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_the_script_and_the_steps_give_equal_objects(name: str) -> None:
    t = fixture(name)
    namespace, out = assert_steps_equal_script(t, same=same)
    calls = [r for r in out["session"].history if getattr(r.command, "source", "") == "r:script"]
    assert calls, "the steps are recorded as r:script"
    files = out["session"].attachments["pymetrix-r"]
    assert set(files) == {f"{name[:-2]}.py", f"{name[:-2]}.txt"}


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_the_translation_is_deterministic_and_as_expected(name: str) -> None:
    a, b = fixture(name), fixture(name)
    assert a.script == b.script and a.report.to_text() == b.report.to_text()
    expected = EXPECTED / f"{name[:-2]}.py"
    if os.environ.get("PYMETRIX_R_REGENERATE"):
        EXPECTED.mkdir(exist_ok=True)
        expected.write_text(portable(a.script), encoding="utf-8")
        (EXPECTED / f"{name[:-2]}.txt").write_text(portable(a.report.to_text()) + "\n", encoding="utf-8")
    assert portable(a.script) == expected.read_text(encoding="utf-8")
    assert portable(a.report.to_text()) + "\n" == (EXPECTED / f"{name[:-2]}.txt").read_text(encoding="utf-8")
    compile(a.script, name, "exec")


def rows(text: str, **kw) -> list:
    t = translate_r(text, DATA, **kw)
    assert_rows_cover(t)
    return list(t.report)


def last(text: str, **kw):
    return rows(text, **kw)[-1]


HEAD = 'library(dplyr)\nd <- read.csv("wages.csv")\n'


@pytest.mark.parametrize("line, python", [
    ("d <- mutate(d, lw = log(wage), e2 = exper^2)", 'd = d.with_series(lw="log(wage)", e2="exper^2")'),
    ("d$lw <- log(d$wage)", 'd = d.with_series(lw="log(wage)")'),
    ('d[["lw"]] <- log(wage, base = 10)', 'd = d.with_series(lw="log(wage)/log(10)")'),
    ("d$z <- ifelse(is.na(wage), 0, wage)", 'd = d.with_series(z="iif(isna(wage), 0, wage)")'),
    ("d$z <- case_when(educ < 12 ~ 1, educ < 16 ~ 2, TRUE ~ 3)", 'd = d.with_series(z="iif(educ < 12, 1, iif(educ < 16, 2, 3))")'),
    ("d$z <- coalesce(wage, 0)", 'd = d.with_series(z="fillna(wage, 0)")'),
    ("d$a <- NULL", 'd = d.drop("a")'),
    ("d2 <- select(d, wage, educ)", 'd2 = d.keep("wage", "educ")'),
    ("d2 <- d %>% select(-region)", 'd2 = d.drop("region")'),
    ("d2 <- rename(d, w = wage)", 'd2 = d.rename(wage="w")'),
    ('d2 <- d[, c("wage", "educ")]', 'd2 = d.keep("wage", "educ")'),
    ("d2 <- filter(d, educ >= 12, region %in% c('north', 'south'))",
     "d2 = d.with_sample(Sample(where=\"(educ >= 12) and (region in ['north', 'south'])\"))"),
    ("d2 <- subset(d, between(educ, 10, 14))", 'd2 = d.with_sample(Sample(where="(educ >= 10) and (educ <= 14)"))'),
    ("d2 <- d[d$educ > 12, ]", 'd2 = d.with_sample(Sample(where="educ > 12"))'),
    ("d2 <- d |> group_by(region) |> mutate(m = mean(wage, na.rm = TRUE))", 'd2 = d.with_series(m="mean(wage, by=region)")'),
    ("d$z <- lag(wage, 2)", 'd = d.with_series(z="wage[-2]")'),
    ("d$z <- round(wage, 1)", 'd = d.with_series(z="round(wage, 1)")'),
    ("k <- 2\nd$z <- wage * k", 'd = d.with_series(z=f"wage * {k}")'),
    ("m <- lm(log(wage) ~ educ + exper:female + factor(region) - 1, data = d)",
     'm = Equation("log(wage) ~ educ + exper*female + C(region) - 1").fit(d)'),
    ("m <- lm(wage ~ educ * exper, data = d, weights = educ, subset = female == 1)",
     'm = Equation("wage ~ educ + exper + educ*exper").fit(d, weights="educ", where="female == 1")'),
    ('m <- glm(union ~ educ, family = binomial(link = "probit"), data = d)',
     'm = Equation("union ~ educ", family=Probit()).fit(d, method=ML())'),
])
def test_constructs(line: str, python: str) -> None:
    row = last(HEAD + line + "\n")
    assert row.status in (TRANSLATED, NOTE), row.reason
    assert row.python.split("\n")[0] == python


@pytest.mark.parametrize("line, status, words", [
    ("d2 <- left_join(d, d, by = 'id')", LEFT, "left_join() is not translated"),
    ("x <- readRDS('d.rds')", LEFT, "arrow::write_parquet"),
    ("plot(d$wage)", LEFT, "graphs are not translated"),
    ("for (i in 1:3) print(i)", LEFT, "phase 3"),
    ("f <- function(x) x + 1", LEFT, "not translated"),
    ("m <- lm(wage ~ ., data = d)", LEFT, "every other column"),
    ("m <- lm(wage ~ poly(educ, 2), data = d)", LEFT, "poly()"),
    ("m <- glm(wage ~ educ, family = Gamma, data = d)", LEFT, "family"),
    ("d$z <- paste0(region, 'x')", LEFT, "text functions"),
    ("d$z <- diff(wage)", LEFT, "c(NA, diff(x))"),
    ("m <- lm(wage ~ educ, data = nothere)", ERROR, "not a data frame"),
    ("x <- (1 +", ERROR, "unexpected"),
    ("install.packages('fixest')", LEFT, "R's setup"),
    ("m <- lm(wage ~ educ, data = d)\ncoeftest(m, vcov = NeweyWest(m))", LEFT, "automatic bandwidth"),
    ("d2 <- d %>% filter(educ > 12) %>% mutate(m = mean(wage))", LEFT, "after a filter"),
    ("m <- lm(wage ~ educ, data = d)\ncoeftest(m, vcov = NeweyWest(m, lag = 3, prewhite = FALSE))", LEFT, "time axis"),
])
def test_what_is_not_translated_says_why(line: str, status: str, words: str) -> None:
    row = last(HEAD + line + "\n")
    assert row.status == status
    assert words in row.reason


def test_neweywest_on_a_time_series() -> None:
    text = ('m <- read.csv("macro.csv")\nq <- ts(m, start = c(1990, 1), frequency = 4)\nf <- lm(growth ~ inflation, data = m)\n'
            "nw <- coeftest(f, vcov = NeweyWest(f, lag = 3, prewhite = FALSE))\n")
    assert last(text).python == 'nw = Equation("growth ~ inflation").fit(m, method=OLS(cov="hac", hac_lags=3, hac_correction=False))'


def test_r_defaults_that_differ_are_notes() -> None:
    notes = {r.line: r.reason for r in rows(HEAD + "d$z <- round(wage)\nd$m <- mean(wage)\nd$l <- lag(wage)\n"
                                                 "m <- lm(wage ~ factor(region), data = d)\n"
                                                 "coeftest(m, vcov = vcovHC(m))\n")}
    assert "half to the even digit" in notes[3]
    assert "na.rm = TRUE" in notes[4]
    assert "row order" in notes[5]
    assert "sorts the levels as text" in notes[6]
    assert "default type is HC3" in notes[7]


def test_names_with_dots_become_underscores() -> None:
    row = last(HEAD + "my.data <- d %>% mutate(log.wage = log(wage))\n")
    assert row.python == 'my_data = d.with_series(log_wage="log(wage)")'
    assert "my.data is called my_data" in row.reason and "log.wage is called log_wage" in row.reason


def test_fixest_default_covariance_is_written_out_by_version() -> None:
    text = 'library(fixest)\nf <- read.csv("firms.csv")\nm <- feols(y ~ x1 | firm, data = f)\n'
    assert "Cluster(\"firm\")" in last(text).python
    assert "Cluster" not in last(text, fixest_vcov="iid").python
    assert "fixest_vcov" in last(text).reason


def test_statements_on_one_line_share_its_row() -> None:
    t = translate_r("a <- 1; b <- a + 1\n")
    assert len(t.report) == 1 and t.report[0].python == "a = 1\nb = a + 1"


def test_a_file_without_an_identifier_says_what_to_give(tmp_path: Path) -> None:
    (tmp_path / "plain.csv").write_text("x,y\n1,2\n3,4\n")
    row = translate_r('d <- read.csv("plain.csv")\n', {"plain.csv": str(tmp_path / "plain.csv")}).report[0]
    assert row.status == NOTE and "read_options" in row.reason
    row = translate_r('d <- read.csv("plain.csv")\n', {"plain.csv": str(tmp_path / "plain.csv")},
                      read_options={"plain.csv": {"entity": "x"}}).report[0]
    assert 'entity="x"' in row.python


def test_dta_files_through_the_plugins_reader(tmp_path: Path) -> None:
    import pandas as pd

    pd.DataFrame({"id": [1, 2, 3], "y": [1.0, 2.0, 4.0]}).to_stata(tmp_path / "s.dta", write_index=False)
    t = translate_r('library(haven)\nd <- read_dta("s.dta")\n', {"s.dta": str(tmp_path / "s.dta")},
                    read_options={"s.dta": {"entity": "id"}})
    assert "import pymetrix_r" in t.script
    out = t.run()
    assert list(out["session"].objects["d"].frame["y"]) == [1.0, 2.0, 4.0]


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from pymetrix_r.__main__ import main

    assert main([str(FIXTURES / "firms.R"), "--report"]) == 0
    out = capsys.readouterr()
    assert "feols" in out.out and "translated with a note" in out.err
    target = tmp_path / "firms.py"
    assert main([str(FIXTURES / "firms.R"), "-o", str(target)]) == 0
    assert target.read_text().startswith('"""firms.R')


def test_help_topic() -> None:
    from pymetrix.help import topic

    t = topic("r-scripts")
    assert "translate_r" in t.text and "phase 3" in t.text
