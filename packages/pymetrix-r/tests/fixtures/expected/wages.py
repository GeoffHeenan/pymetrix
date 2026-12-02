"""wages.R: an R script, translated by pymetrix-r (translate_r).

Each R line is a comment above what it became; lines left out say why. The translation report has a row for
every line, with the R behaviours that differ from pymetrix's."""

from pymetrix import Dataset, Sample, Cluster, Equation, Logit, ML, OLS, Poisson

# Wages: data work with dplyr, lm with robust standard errors, a logit and a Poisson model
# 2: library(dplyr)
#   note: pymetrix covers dplyr's mutate, filter, select, rename, group_by with mutate or summarise, lag and lead; its other functions are reported where they are used
# 3: library(sandwich)
#   note: pymetrix covers sandwich's vcovHC (HC0 to HC3), vcovCL, NeweyWest with a lag and prewhite = FALSE, in coeftest; its other functions are reported where they are used
# 4: library(lmtest)
#   note: pymetrix covers lmtest's coeftest, bptest, bgtest; its other functions are reported where they are used
# 5: library(ggplot2)
#   left out: ggplot2 is not translated: its functions are reported where they are used

# 7: d <- read.csv("wages.csv")
#   note: the rows are identified by id (entity), as File > Load data guesses from the first rows; wages.csv is read from {fixtures}/wages.csv
d = Dataset.read("{fixtures}/wages.csv", entity="id")
# 8: str(d)
#   left out: display only; in pymetrix: print(...) in a script; the Results area in the app
# 9: d <- d %>% mutate(lwage = log(wage), exper2 = exper^2)
d = d.with_series(lwage="log(wage)", exper2="exper^2")
# 10: by_region <- d %>% group_by(region) %>% summarise(wage = mean(wage, na.rm = TRUE))
#   note: summarise: one row per group (Dataset.aggregate); series not summarised are left out
by_region = d.keep("region", "wage")
by_region = by_region.aggregate("region", how={"wage": "mean"})
# 11: d <- d %>% filter(!is.na(wage))
#   note: !is.na(x) is written x == x (true where x is not missing): row conditions take no functions of missing values; filter: a sample of the rows where (wage == wage) (the rows stay in the dataset, as EViews's smpl: estimates and tests use the sample; series' formulas still see every row)
d = d.with_sample(Sample(where="(wage == wage)"))
# 13: d$senior <- ifelse(exper > 20, 1, 0)
#   note: made on every row of the dataset, the sample's and the rows the filter left out (which R has dropped); estimates still use the sample
d = d.with_series(senior="iif(exper > 20, 1, 0)")

# 15: m1 <- lm(lwage ~ educ + exper + exper2 + female, data = d)
#   note: estimated on the sample of d (the rows its filter kept)
m1 = Equation("lwage ~ educ + exper + exper2 + female").fit(d)
# 16: summary(m1)
print(m1.summary())
# 17: coeftest(m1, vcov = vcovHC(m1, type = "HC1"))
#   note: the equation fitted again with this covariance (m1_hc1): the same coefficients, these standard errors
m1_hc1 = Equation("lwage ~ educ + exper + exper2 + female").fit(d, method=OLS(cov="white"))
print(m1_hc1.summary())
# 18: coeftest(m1, vcov = vcovHC(m1))
#   note: vcovHC's default type is HC3 (cov="hc3"), not HC1; the equation fitted again with this covariance (m1_hc3): the same coefficients, these standard errors
m1_hc3 = Equation("lwage ~ educ + exper + exper2 + female").fit(d, method=OLS(cov="hc3"))
print(m1_hc3.summary())
# 19: V0 <- vcovHC(m1, type = "HC0")
#   note: kept for coeftest(m, vcov = ...), where the equation is fitted again with it
# 20: coeftest(m1, vcov = V0)
#   note: the equation fitted again with this covariance (m1_hc0): the same coefficients, these standard errors
m1_hc0 = Equation("lwage ~ educ + exper + exper2 + female").fit(d, method=OLS(cov="hc0"))
print(m1_hc0.summary())
# 21: coeftest(m1, vcov = vcovCL, cluster = ~firm)
#   note: vcovCL's default (type HC1, adjusted by G/(G-1) and (n-1)/(n-k)) equals pymetrix's Cluster; the equation fitted again with this covariance (m1_cl): the same coefficients, these standard errors
m1_cl = Equation("lwage ~ educ + exper + exper2 + female").fit(d, method=OLS(cov=Cluster("firm")))
print(m1_cl.summary())
# 22: bptest(m1)
#   note: Koenker's studentised Breusch-Pagan test, as bptest's default, on the model's regressors
m1_bp = m1.test("breusch_pagan")
print(m1_bp)

# 24: m2 <- lm(lwage ~ educ + exper + I(exper^2) + relevel(factor(region), ref = "west"), data = d)
#   note: estimated on the sample of d (the rows its filter kept)
m2 = Equation("lwage ~ educ + exper + exper^2 + C(region, base=\"west\")").fit(d)
# 25: summary(m2)
print(m2.summary())

# 27: logit <- glm(union ~ educ + female, family = binomial, data = d)
#   note: estimated on the sample of d (the rows its filter kept)
logit = Equation("union ~ educ + female", family=Logit()).fit(d, method=ML())
# 28: summary(logit)
print(logit.summary())
# 29: pois <- glm(kids ~ educ + female, family = poisson(link = "log"), data = d)
#   note: estimated on the sample of d (the rows its filter kept)
pois = Equation("kids ~ educ + female", family=Poisson()).fit(d, method=ML())

# 31: by_region <- d %>% group_by(region) %>% summarise(wage = mean(wage, na.rm = TRUE))
#   left out: summarise() after a filter is not translated yet: Dataset.aggregate uses every row, not the sample
# 32: ggplot(d, aes(educ, lwage)) + geom_point()
#   left out: graphs are not translated: their formatting has no one-to-one mapping; in pymetrix: data.plot(...), a result's .plot(), Figure; Data > Plot series in the app
# 33: m3 <- lm(lwage ~ educ + poly(exper, 2), data = d)
#   left out: poly() in a formula is not translated yet
# 34: x <- readRDS("other.rds")
#   left out: R's own .rds files are not read (the Python reader is AGPL-3.0); in pymetrix: in R, arrow::write_parquet(d, "d.parquet") or write.csv(d, "d.csv"), then read that file
