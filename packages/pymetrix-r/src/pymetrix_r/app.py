"""The plugin's help topic, "R scripts (the pymetrix-r plugin)", registered through the extension API. The
"Translate R script…" dialog and the R translation panel are later work (docs/design/r-translator.md, section 8):
phase 1 is the API and the command line."""

from __future__ import annotations

from pymetrix.extension import add_help_topic, plugin_context

from . import PLUGIN

TOPIC = "r-scripts"


def _help() -> None:
    add_help_topic(TOPIC, "R scripts (the pymetrix-r plugin)", """
        pymetrix-r translates an R script into a pymetrix script, without R. In code:

            from pymetrix_r import translate_r
            t = translate_r("analysis.R", data={"wages.csv": "C:/work/wages.csv"})
            print(t.script)        # Python, each R line as a comment above what it became
            t.report.summary()     # a row per line, with its status and the reason
            t.run(session)         # the same work as steps, recorded in the session's History

        From a terminal: python -m pymetrix_r analysis.R prints the script; --report prints the report, --data
        wages.csv=C:/work/wages.csv says where a file the script reads is now, and --run runs the steps.

        **What the statuses mean.** Translated: the line became the Python shown. Translated with a note: it did,
        and the note says what to check, usually an R default that differs. Left out: the line is not translated,
        and the reason says why and what to use in pymetrix; it is a gap where pymetrix has no equivalent yet.
        Error: the line does not parse, or names something the script has not made. Every line with text has a
        row: nothing is dropped silently.

        **What is translated (phase 1).** library() lines; read.csv, readr's read_csv, readxl's read_excel and
        haven's read_dta as Dataset.read, the file's axes from ts() (a time axis from its start and frequency),
        pdata.frame() or plm()'s index (a panel), read_options, or the file's first rows; dplyr's mutate, filter,
        select, rename, group_by with mutate or summarise, lag and lead, in pipes (%>% and |>) or called directly;
        base R's d$y <- ..., d[["y"]] <- ..., d[cond, ], d[, c(...)] and subset; ifelse, case_when, is.na,
        coalesce, round, the summaries with na.rm and log with a base inside formulas; lm and glm (binomial with
        logit or probit, poisson, gaussian) with summary; sandwich's vcovHC (HC0 to HC3), vcovCL and NeweyWest
        (with lag and prewhite = FALSE) in lmtest's coeftest, the equation fitted again with that covariance;
        bptest and bgtest; fixest's feols with fixed effects, cluster and vcov; plm's within, twoways, pooling,
        random, fd and between models; ts and window; tseries' adf.test and kpss.test and urca's ur.df and ur.kpss;
        vars' VAR, VARselect, irf and fevd.

        **R's behaviours that differ, each a note on its line.** factor(g) is C(g), the first level left out, but
        pymetrix sorts levels as text (10 before 2) where R sorts numbers as numbers: relevel(factor(g), ref =
        "b") becomes C(g, base="b"), exact. vcovHC's default type is HC3, written out. A filter is a sample: the
        rows stay in the dataset, estimates and tests use the sample, series' formulas still see every row. R's
        round takes a half to the even digit; mean, sum and the rest without na.rm = TRUE give NA in R and skip
        missing values in pymetrix; cumsum is NA from the first missing value in R; dplyr's lag shifts by row
        order, pymetrix's by the time axis. feols without vcov= clusters by the first fixed effect in fixest up
        to 0.12, written out (fixest_vcov="iid" for scripts written for a version whose default is iid), and
        fixest counts fewer coefficients in its small-sample adjustment. tseries' p-values are interpolated in a
        table; pymetrix's are MacKinnon's. vars' bootstrap bands differ in their draws. glm's probit standard
        errors use the expected information, pymetrix's the observed.

        **Not yet.** Control flow, functions and source() (phase 3); joins, data.table, purrr and R Markdown;
        readRDS and load (write the data as Parquet or CSV in R); random draws; a dialog to translate an R
        script in the app, and the R translation panel. The list is in docs/known-gaps.md.
        """, see_also=("eviews-programs", "translation-framework"))


with plugin_context(PLUGIN):
    _help()
