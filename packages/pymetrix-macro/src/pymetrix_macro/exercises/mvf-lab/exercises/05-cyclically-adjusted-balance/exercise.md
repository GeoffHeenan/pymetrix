---
title: The gap in a cyclically adjusted balance
level: intermediate
minutes: 20
data: [econ]
---

# The gap in a cyclically adjusted balance

A cyclically adjusted primary balance takes out of the budget what the cycle put in: with a semi-elasticity e of the
balance to the output gap, CAPB = pb - e * gap (Escolano 2010). The gap is an estimate, so the structural balance is
one too. Compute it with HP's gap and the multivariate filter's, with e = 0.5; a country's own semi-elasticity is
estimated from its budget items (the OECD and the European Commission publish them).

## Step 1: The two gaps

Choose Data → Transform → Filter (trend and cycle)…, with Series: obs_l_gdp, Data: econ and Method: HP; then
Model → Template model… (Multivariate filter, Parameters: `g_ss=2, u_ss=6`, Save as: mvf), its state-space form and
the Kalman filter on econ (Save as: filtered).

```python
econ = econ.filter("obs_l_gdp", HP())
filtered = templates.mvf(g_ss=2, u_ss=6).system().filter(econ)
```

## Step 2: The cyclically adjusted balances

In View → Immediate, adjust the primary balance with each gap.

```python
capb = {"HP": econ["pb"] - 0.5 * econ["obs_l_gdp_cycle"], "MVF": econ["pb"] - 0.5 * filtered["y_gap"]}
```

> Hint: a positive gap (output above potential) flatters the balance, so the adjusted balance is lower than the
> headline one.

## What next

In 2012 HP puts the gap at -1.28 and the filter at -0.96, so the adjusted balances are -0.98 and -1.14 percent of
GDP; in 2024, the end of the sample, the gaps are -0.31 and -0.54, and the next years' data will revise both
(exercise 4). Which would a fiscal rule on the structural balance be more likely to get wrong, and when? With the
`pymetrix-fiscal` plugin, Fiscal → Cyclically adjusted balance… adjusts each budget item with its own elasticity and
takes any gap series, these two included.
