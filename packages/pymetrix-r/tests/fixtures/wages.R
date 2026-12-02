# Wages: data work with dplyr, lm with robust standard errors, a logit and a Poisson model
library(dplyr)
library(sandwich)
library(lmtest)
library(ggplot2)

d <- read.csv("wages.csv")
str(d)
d <- d %>% mutate(lwage = log(wage), exper2 = exper^2)
by_region <- d %>% group_by(region) %>% summarise(wage = mean(wage, na.rm = TRUE))
d <- d %>%
  filter(!is.na(wage))
d$senior <- ifelse(exper > 20, 1, 0)

m1 <- lm(lwage ~ educ + exper + exper2 + female, data = d)
summary(m1)
coeftest(m1, vcov = vcovHC(m1, type = "HC1"))
coeftest(m1, vcov = vcovHC(m1))
V0 <- vcovHC(m1, type = "HC0")
coeftest(m1, vcov = V0)
coeftest(m1, vcov = vcovCL, cluster = ~firm)
bptest(m1)

m2 <- lm(lwage ~ educ + exper + I(exper^2) + relevel(factor(region), ref = "west"), data = d)
summary(m2)

logit <- glm(union ~ educ + female, family = binomial, data = d)
summary(logit)
pois <- glm(kids ~ educ + female, family = poisson(link = "log"), data = d)

by_region <- d %>% group_by(region) %>% summarise(wage = mean(wage, na.rm = TRUE))
ggplot(d, aes(educ, lwage)) + geom_point()
m3 <- lm(lwage ~ educ + poly(exper, 2), data = d)
x <- readRDS("other.rds")
