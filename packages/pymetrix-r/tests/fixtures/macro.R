# Quarterly macro data without a date column: ts, unit-root tests and a VAR
library(vars)
library(tseries)
library(urca)

macro <- read.csv("macro.csv")
mts <- ts(macro, start = c(1990, 1), frequency = 4)
gdp <- ts(macro$gdp, start = c(1990, 1), frequency = 4)

adf.test(gdp)
adf.test(gdp, k = 2)
u <- ur.df(gdp, type = "trend", lags = 4)
summary(u)
kpss.test(macro$growth)
ur.kpss(macro$growth, type = "mu", lags = "long")

v <- VAR(mts[, c("growth", "inflation")], p = 2, type = "const")
summary(v)
VARselect(mts[, c("growth", "inflation")], lag.max = 6, type = "const")
r <- irf(v, impulse = "growth", response = "inflation", n.ahead = 12, boot = FALSE)
plot(r)
f <- fevd(v, n.ahead = 8)
recent <- window(mts, start = c(2000, 1), end = c(2019, 4))
for (i in 1:3) {
  print(i)
}
n <- 4; k <- n * 2
pp.test(gdp)
