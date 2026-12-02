# A panel of firms: fixest and plm
library(fixest)
library(plm)

firms <- read.csv("firms.csv")
pfirms <- pdata.frame(firms, index = c("firm", "year"))

fe1 <- feols(y ~ x1 + x2 | firm, data = firms)
fe2 <- feols(y ~ x1 + x2 | firm + year, data = firms, cluster = ~firm)
fe3 <- feols(y ~ x1 + x2 | firm, data = firms, vcov = "iid")
summary(fe2)

within <- plm(y ~ x1 + x2, data = pfirms, model = "within")
twoway <- plm(y ~ x1 + x2, data = pfirms, model = "within", effect = "twoways")
pooled <- plm(y ~ x1 + x2, data = pfirms, model = "pooling")
summary(within)
coeftest(within, vcov = vcovHC(within, type = "HC1"))
