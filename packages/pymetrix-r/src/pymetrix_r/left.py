"""The catalogue of what is left out of a translation, and why, with pymetrix's equivalent where there is one
(docs/design/r-translator.md, section 4, "Left in the report"); and the packages whose functions the translation
covers."""

from __future__ import annotations

from pymetrix.translation import left_reason

__all__ = ["COVERED", "LEFT_OUT", "reason"]

# packages with functions translated: library(x) is then translated with a note naming them
COVERED: dict[str, str] = {
    "dplyr": "mutate, filter, select, rename, group_by with mutate or summarise, lag and lead",
    "magrittr": "the %>% pipe",
    "readr": "read_csv, read_tsv, read_delim",
    "readxl": "read_excel, read_xlsx, read_xls",
    "haven": "read_dta (Stata files)",
    "sandwich": "vcovHC (HC0 to HC3), vcovCL, NeweyWest with a lag and prewhite = FALSE, in coeftest",
    "lmtest": "coeftest, bptest, bgtest",
    "fixest": "feols with fixed effects, clusters and vcov",
    "plm": "plm (within, twoways, pooling, random, fd, between) and pdata.frame",
    "urca": "ur.df and ur.kpss",
    "tseries": "adf.test and kpss.test",
    "vars": "VAR, VARselect, irf and fevd",
    "stats": "lm, glm, ts and window",
    "tidyverse": "dplyr's verbs, readr's readers and the %>% pipe",
}

_DISPLAY = left_reason("display only", "print(...) in a script; the Results area in the app")
_GRAPH = left_reason("graphs are not translated: their formatting has no one-to-one mapping",
                     "data.plot(...), a result's .plot(), Figure; Data > Plot series in the app")
_TABLE = left_reason("tables made from results are not translated", "Table, a result's summary(), Report")
_SETUP = "R's setup: none needed in pymetrix"

LEFT_OUT: dict[str, str] = {
    **dict.fromkeys(("print", "cat", "message", "head", "tail", "str", "View", "glimpse", "names", "colnames", "dim",
                     "nrow", "ncol", "class", "typeof", "warning", "invisible", "skim"), _DISPLAY),
    **dict.fromkeys(("plot", "lines", "points", "abline", "hist", "par", "legend", "barplot", "boxplot", "dev.off",
                     "png", "pdf", "jpeg", "ggplot", "ggsave", "qplot", "autoplot", "matplot", "ts.plot", "acf", "pacf",
                     "layout", "title", "text", "mtext", "grid", "curve"), _GRAPH),
    **dict.fromkeys(("stargazer", "modelsummary", "msummary", "texreg", "screenreg", "htmlreg", "kable", "xtable",
                     "etable", "huxreg", "tab_model"), _TABLE),
    **dict.fromkeys(("install.packages", "setwd", "options", "Sys.setenv", "rm", "gc", "Sys.setlocale",
                     "suppressPackageStartupMessages", "requireNamespace"), _SETUP),
    **dict.fromkeys(("Sys.time", "proc.time", "system.time", "date", "Sys.Date"), "timing and dates of the run: none needed"),
    **dict.fromkeys(("system", "system2", "shell", "shell.exec"), "external programs are not run"),
    "set.seed": left_reason("no random draws are translated yet, so the seed is not needed; pymetrix's draws are "
                            "never R's", "seed= on the call that draws"),
    "source": "another R script: source() is translated in phase 3; translate that script on its own",
    "readRDS": left_reason("R's own .rds files are not read (the Python reader is AGPL-3.0)",
                           'in R, arrow::write_parquet(d, "d.parquet") or write.csv(d, "d.csv"), then read that file'),
    "load": left_reason("R's own .RData files are not read",
                        'in R, arrow::write_parquet(d, "d.parquet") or write.csv(d, "d.csv"), then read that file'),
    "data": left_reason("a package's built-in data is not read",
                        'in R, write.csv(Grunfeld, "grunfeld.csv"), then read that file'),
    "saveRDS": left_reason("R's own .rds files are not written", "data.write(\"d.parquet\"), or save the project"),
    "save": left_reason("R's own .RData files are not written", "save the project"),
}


def reason(fn: str) -> str | None:
    """Why a call of ``fn`` is left out, with pymetrix's equivalent; None when it is not in the catalogue."""
    return LEFT_OUT.get(fn)
