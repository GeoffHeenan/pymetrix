---
title: How much of output's movement is the gap?
level: intermediate
minutes: 25
data: [econ]
---

# How much of output's movement is the gap?

A trend-cycle split is decided by how big the shocks to potential are against those to the gap: HP's lambda is that
ratio, and the multivariate filter's shock sizes are it too. Blagrave et al. (2015) calibrate the shock sizes
(their Table B2) and estimate the rest with priors; their prior for advanced economies puts about a third of output's
shocks on potential and two-thirds on the gap. Estimate the filter on the fictional country's data, then see what a
bigger or a smaller gap shock does to the gap.

## Step 1: Estimate the filter

Choose Model → Template model…, with Template: Multivariate filter (potential output, annual), Parameters:
`g_ss=2, u_ss=6` and Save as: mvf; then Model → Estimation → Estimate model…, with Model: mvf, Data: econ and
Save as: fit. Read the Summary: each estimate beside its prior.

```python
mvf = templates.mvf(g_ss=2, u_ss=6)
fit = mvf.estimate(econ)
```

> Hint: with priors the estimate is the posterior mode, the paper's regularised maximum likelihood; with 45 years of
> data the estimates stay near the priors.

## Step 2: A bigger and a smaller gap shock

In View → Immediate, filter the data with the gap shock's standard deviation doubled (1.8) and halved (0.45), and
compare the gaps' standard deviations with the default's (0.9).

```python
big = templates.mvf(g_ss=2, u_ss=6, shock_sd={"e_y_gap": 1.8}).system().filter(econ)
small = templates.mvf(g_ss=2, u_ss=6, shock_sd={"e_y_gap": 0.45}).system().filter(econ)
default = mvf.system().filter(econ)
spread = {"small": float(small["y_gap"].std()), "default": float(default["y_gap"].std()), "big": float(big["y_gap"].std())}
```

> Hint: the gap's shock is the only one that changed: the data are the same, so every difference is the model's
> reading of them.

## What next

The gap's standard deviation is 0.47 with the small shock, 0.69 with the default and 0.87 with the big one. The data
cannot tell these apart well: which would you choose, and on what evidence? Inflation and unemployment are that
evidence in the multivariate filter: try `templates.mvf(inflation=False, unemployment=False, ...)` with the same
three shock sizes, and see whether the gaps spread further apart without them.
