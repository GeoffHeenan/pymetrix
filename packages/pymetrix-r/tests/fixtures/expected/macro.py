"""macro.R: an R script, translated by pymetrix-r (translate_r).

Each R line is a comment above what it became; lines left out say why. The translation report has a row for
every line, with the R behaviours that differ from pymetrix's."""

from pymetrix import Dataset, Sample, VAR

# Quarterly macro data without a date column: ts, unit-root tests and a VAR
# 2: library(vars)
#   note: pymetrix covers vars's VAR, VARselect, irf and fevd; its other functions are reported where they are used
# 3: library(tseries)
#   note: pymetrix covers tseries's adf.test and kpss.test; its other functions are reported where they are used
# 4: library(urca)
#   note: pymetrix covers urca's ur.df and ur.kpss; its other functions are reported where they are used

# 6: macro <- read.csv("macro.csv")
#   note: a time axis from 1990Q1 (quarterly), as ts() says (line 8); macro.csv is read from {fixtures}/macro.csv
macro = Dataset.read("{fixtures}/macro.csv", start="1990Q1", freq="Q")
# 7: mts <- ts(macro, start = c(1990, 1), frequency = 4)
#   note: mts is macro, read with a time axis from 1990Q1 (line 6)
# 8: gdp <- ts(macro$gdp, start = c(1990, 1), frequency = 4)
#   note: gdp is the series gdp of macro, which is read with a time axis from 1990Q1 (line 6)

# 10: adf.test(gdp)
#   note: adf.test's default lags, trunc((n - 1)^(1/3)), written out; tseries' adf.test always has a constant and a trend; its p-value is interpolated in a table and kept within [0.01, 0.1], pymetrix's is MacKinnon's; on the dataset's sample, missing values left out
gdp_adf = macro.test("adf", "gdp", trend="ct", lags=int((len(macro.frame) - 1) ** (1 / 3)))
print(gdp_adf)
# 11: adf.test(gdp, k = 2)
#   note: tseries' adf.test always has a constant and a trend; its p-value is interpolated in a table and kept within [0.01, 0.1], pymetrix's is MacKinnon's; on the dataset's sample, missing values left out
gdp_adf = macro.test("adf", "gdp", trend="ct", lags=2)
print(gdp_adf)
# 12: u <- ur.df(gdp, type = "trend", lags = 4)
#   note: urca reports critical values from its tables; pymetrix MacKinnon's p-value and critical values; on the dataset's sample, missing values left out
u = macro.test("adf", "gdp", trend="ct", lags=4)
# 13: summary(u)
print(u)
# 14: kpss.test(macro$growth)
#   note: the lags, trunc(4(n/100)^(1/4)), written out; on the dataset's sample, missing values left out
growth_kpss = macro.test("kpss", "growth", trend="c", lags=int(4 * (len(macro.frame) / 100) ** 0.25))
print(growth_kpss)
# 15: ur.kpss(macro$growth, type = "mu", lags = "long")
#   note: the lags, trunc(12(n/100)^(1/4)), written out; on the dataset's sample, missing values left out
growth_kpss = macro.test("kpss", "growth", trend="c", lags=int(12 * (len(macro.frame) / 100) ** 0.25))
print(growth_kpss)

# 17: v <- VAR(mts[, c("growth", "inflation")], p = 2, type = "const")
#   note: the series in the order given: the order of the Cholesky identification, as in vars
v = VAR(["growth", "inflation"], lags=2).fit(macro)
# 18: summary(v)
print(v.summary())
# 19: VARselect(mts[, c("growth", "inflation")], lag.max = 6, type = "const")
#   note: the criteria on a common sample, as vars; pymetrix lists 0 lags too (vars 1 to 6), and vars' criteria may count the deterministic terms differently: compare the orders chosen, not the values
lag_selection = VAR(["growth", "inflation"], lags=1).select_order(macro, max_lags=6)
print(lag_selection)
# 20: r <- irf(v, impulse = "growth", response = "inflation", n.ahead = 12, boot = FALSE)
#   note: every impulse and response is computed; the ones irf() names are among them; orthogonalised by the Cholesky factor of the residuals' covariance, in the VAR's order, as vars
r = v.irf(periods=12, draws=0)
# 21: plot(r)
#   left out: graphs are not translated: their formatting has no one-to-one mapping; in pymetrix: data.plot(...), a result's .plot(), Figure; Data > Plot series in the app
# 22: f <- fevd(v, n.ahead = 8)
#   note: pymetrix's shares are percentages (0 to 100), vars' fractions (0 to 1)
f = v.fevd(periods=8)
# 23: recent <- window(mts, start = c(2000, 1), end = c(2019, 4))
#   note: window: a sample of the periods, the rows kept
recent = macro.with_sample(Sample(("2000Q1", "2019Q4")))
# 24: for (i in 1:3) { print(i) }
#   left out: control flow (for) is translated in phase 3 of the R front end, not yet; in pymetrix: write the loop in Python around the translated lines
# 27: n <- 4; k <- n * 2
n = 4
k = n * 2
# 28: pp.test(gdp)
#   left out: pp.test() is not translated
