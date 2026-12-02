"""firms.R: an R script, translated by pymetrix-r (translate_r).

Each R line is a comment above what it became; lines left out say why. The translation report has a row for
every line, with the R behaviours that differ from pymetrix's."""

from pymetrix import Dataset, Cluster, Equation, OLS

# A panel of firms: fixest and plm
# 2: library(fixest)
#   note: pymetrix covers fixest's feols with fixed effects, clusters and vcov; its other functions are reported where they are used
# 3: library(plm)
#   note: pymetrix covers plm's plm (within, twoways, pooling, random, fd, between) and pdata.frame; its other functions are reported where they are used

# 5: firms <- read.csv("firms.csv")
#   note: a panel by firm and year, as line 6 says; firms.csv is read from {fixtures}/firms.csv
firms = Dataset.read("{fixtures}/firms.csv", entity="firm", time="year", freq="Y")
# 6: pfirms <- pdata.frame(firms, index = c("firm", "year"))
#   note: pfirms is firms: read as a panel by firm, year where the file is read (line 5)

# 8: fe1 <- feols(y ~ x1 + x2 | firm, data = firms)
#   note: feols() without vcov=: clustered by the first fixed effect, firm, written out: fixest's default in the versions up to 0.12 (fixest_vcov="cluster"); newer versions may default to iid: give vcov= in R, or translate with fixest_vcov="iid"; fixest adjusts clustered standard errors by G/(G-1) and (n-1)/(n-K) with K counting only the fixed effects not nested in the cluster (ssc defaults); pymetrix counts the absorbed effects in K, so standard errors can differ slightly
fe1 = Equation("y ~ x1 + x2 + fe(firm)").fit(firms, method=OLS(cov=Cluster("firm")))
# 9: fe2 <- feols(y ~ x1 + x2 | firm + year, data = firms, cluster = ~firm)
#   note: clustered by firm; fixest adjusts clustered standard errors by G/(G-1) and (n-1)/(n-K) with K counting only the fixed effects not nested in the cluster (ssc defaults); pymetrix counts the absorbed effects in K, so standard errors can differ slightly
fe2 = Equation("y ~ x1 + x2 + fe(firm) + fe(year)").fit(firms, method=OLS(cov=Cluster("firm")))
# 10: fe3 <- feols(y ~ x1 + x2 | firm, data = firms, vcov = "iid")
#   note: vcov = "iid": classic standard errors
fe3 = Equation("y ~ x1 + x2 + fe(firm)").fit(firms)
# 11: summary(fe2)
print(fe2.summary())

# 13: within <- plm(y ~ x1 + x2, data = pfirms, model = "within")
#   note: within: the fixed effects absorbed (fe()), with plm's degrees of freedom (n - N - k)
within = Equation("y ~ x1 + x2 + fe(firm)").fit(firms)
# 14: twoway <- plm(y ~ x1 + x2, data = pfirms, model = "within", effect = "twoways")
#   note: within: the fixed effects absorbed (fe()), with plm's degrees of freedom (n - N - k)
twoway = Equation("y ~ x1 + x2 + fe(firm) + fe(year)").fit(firms)
# 15: pooled <- plm(y ~ x1 + x2, data = pfirms, model = "pooling")
#   note: pooling: least squares on the stacked data
pooled = Equation("y ~ x1 + x2").fit(firms)
# 16: summary(within)
print(within.summary())
# 17: coeftest(within, vcov = vcovHC(within, type = "HC1"))
#   left out: plm's vcovHC (Arellano's clustered covariance, type HC0 by default, without the G/(G-1) adjustment) is not translated: pymetrix's Cluster adjusts by G/(G-1) and (n-1)/(n-k)
