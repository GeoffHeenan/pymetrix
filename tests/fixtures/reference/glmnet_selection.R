# The reference values in glmnet_selection.json: R's glmnet on the bootstrap draws pymetrix makes.
#
# selection_stability(Equation("hours ~ age + educ + kidslt6 + ..."), Dataset.example("mroz"), method, controls=["age",
# "educ"], draws=40, folds=10, seed=3) draws rows and 10-fold fold labels from seed 3 and a grid of 40 penalties for each
# draw; tests/test_selection_stability.py writes them (with the design) as CSV files (write_glmnet_inputs). For each
# draw (and the full sample), cv.glmnet on the same rows, folds and penalties (divided by glmnet's rescaling of
# penalty.factor), the controls unpenalised (penalty.factor 0), lambda.min; then lm() on the controls and the
# regressors kept, for the adjusted R-squared.
#     Rscript glmnet_selection.R <folder with the CSV files> <alpha>
library(glmnet)
library(jsonlite)
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; alpha <- as.numeric(args[2])
D <- read.csv(file.path(dir, "design.csv")); R <- read.csv(file.path(dir, "rows.csv"), check.names = FALSE)
F <- read.csv(file.path(dir, "folds.csv"), check.names = FALSE); G <- read.csv(file.path(dir, "grids.csv"), check.names = FALSE)
ctrl <- c("age", "educ"); free <- setdiff(names(D), c("y", ctrl))
pf <- c(rep(0, length(ctrl)), rep(1, length(free)))
rescale <- length(pf) / sum(pf)  # glmnet rescales penalty.factor to sum to the number of regressors
one <- function(k) {
  rows <- R[[k]]; x <- as.matrix(D[rows, c(ctrl, free)]); y <- D$y[rows]
  cv <- cv.glmnet(x, y, alpha = alpha, lambda = G[[k]] / rescale, foldid = F[[k]], penalty.factor = pf, standardize = TRUE,
                  control = list(thresh = 1e-14, maxit = 1e7))
  b <- as.numeric(coef(cv, s = "lambda.min"))[-1]; names(b) <- c(ctrl, free)
  keep <- free[b[free] != 0]
  ols <- lm(y ~ x[, c(ctrl, keep), drop = FALSE])
  list(b = b[free], adj = summary(ols)$adj.r.squared, lambda = cv$lambda.min * rescale)
}
full <- one("full")
draws <- lapply(setdiff(names(R), "full"), one)
B <- t(sapply(draws, function(d) d$b))
out <- list(source = paste0("R ", R.version$major, ".", R.version$minor, ", glmnet ", packageVersion("glmnet"), ": cv.glmnet(alpha = ", alpha,
                            ", foldid, lambda, penalty.factor), lambda.min; lm() for the post-lasso adjusted R-squared"),
            alpha = alpha, frequency = as.list(colMeans(B != 0)), mean = as.list(colMeans(B)), full = as.list(full$b),
            adj_r2 = sapply(draws, function(d) d$adj), full_adj_r2 = full$adj, penalty = sapply(draws, function(d) d$lambda),
            full_penalty = full$lambda)
cat(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE))
