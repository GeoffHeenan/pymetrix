# The reference values in relaimpo_swiss.json: R's relaimpo on the swiss data (Mosteller and Tukey 1977; in R's datasets).
#     Rscript relaimpo_swiss.R > relaimpo_swiss.json
library(relaimpo)
library(jsonlite)
fit <- lm(Fertility ~ ., data = swiss)
r <- calc.relimp(fit, type = c("lmg", "first", "last"), rela = FALSE)
always <- calc.relimp(fit, type = "lmg", rela = FALSE, always = "Agriculture")
grouped <- calc.relimp(fit, type = "lmg", rela = FALSE, groups = list(c("Agriculture", "Examination"), c("Education", "Catholic")))
fitw <- lm(Fertility ~ Agriculture + Examination + Education + Catholic, data = swiss, weights = Infant.Mortality)
weighted <- calc.relimp(fitw, type = "lmg", rela = FALSE)
out <- list(
  name = "Shapley (LMG) decomposition of R-squared, swiss data",
  source = paste0("R ", R.version$major, ".", R.version$minor, ", relaimpo ", packageVersion("relaimpo"),
                  ": calc.relimp(type = c('lmg', 'first', 'last'), rela = FALSE); always = 'Agriculture'; groups; ",
                  "and a weighted fit (weights = Infant.Mortality)"),
  data = c(list(province = rownames(swiss)), as.list(swiss)),
  r2 = r@R2, lmg = as.list(r@lmg), first = as.list(r@first), last = as.list(r@last),
  always = list(held = "Agriculture", lmg = as.list(always@lmg), r2_decomposed = always@R2.decomp),
  groups = list(G1 = c("Agriculture", "Examination"), G2 = c("Education", "Catholic"), lmg = as.list(grouped@lmg)),
  weighted = list(regressors = c("Agriculture", "Examination", "Education", "Catholic"), weights = "Infant.Mortality",
                  r2 = weighted@R2, lmg = as.list(weighted@lmg)))
cat(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE))
