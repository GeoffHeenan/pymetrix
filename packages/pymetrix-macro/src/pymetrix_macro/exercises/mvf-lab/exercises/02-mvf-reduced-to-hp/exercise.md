---
title: The multivariate filter with output alone is HP
level: intermediate
minutes: 25
data: [econ]
---

# The multivariate filter with output alone is HP

Blagrave et al.'s (2015) multivariate filter is a small model: potential output with level and growth shocks, an
autoregressive output gap, and the gap's effects on inflation (a Phillips curve) and unemployment (Okun's law). Take
away inflation and unemployment, make potential growth a random walk and the gap white noise, and what is left is the
Hodrick-Prescott filter, with lambda the ratio of the gap's shock variance to the growth shock's. The data are a
fictional country's, annual, 1980-2024.

## Step 1: The filter reduced to output

Choose Model → Template model…, with Template: Multivariate filter (potential output, annual), Parameters:
`inflation=0, unemployment=0, theta=0, phi=0`, and under Advanced, Shock standard deviations:
`e_l_gdp_bar=0, e_g_bar=1, e_y_gap=10`; Save as: hp_model.

```python
hp_model = templates.mvf(inflation=False, unemployment=False, theta=0, phi=0,
                         shock_sd={"e_l_gdp_bar": 0, "e_g_bar": 1, "e_y_gap": 10})
```

> Hint: a gap shock 10 times the growth shock is a variance ratio of 100, HP's lambda for annual data.

## Step 2: Filter it, and run HP

Choose Model → Analysis → State-space form…, with Model: hp_model and Save as: hp_system, then Model → Analysis →
Kalman filter…, with State-space model: hp_system, Data: econ and Save as: hp_like. Then choose Data → Transform →
Filter (trend and cycle)…, with Series: obs_l_gdp, Data: econ and Method: HP (its lambda for annual data is 100), and
compare `y_gap` in hp_like with `obs_l_gdp_cycle` in econ.

```python
hp_like = hp_model.system().filter(econ)
econ = econ.filter("obs_l_gdp", HP())
```

> Hint: the two agree to rounding error in every year, the first included.

## Step 3: Add inflation and unemployment

Choose Model → Template model…, with Template: Multivariate filter (potential output, annual), Parameters:
`g_ss=2, u_ss=6` and Save as: mvf; then its state-space form (Save as: mvf_system) and the Kalman filter on econ
(Save as: full). In code, `se=True` adds each variable's standard error.

```python
mvf = templates.mvf(g_ss=2, u_ss=6)
full = mvf.system().filter(econ, se=True)
```

> Hint: g_ss and u_ss are the country's steady-state growth and NAIRU; the averages of growth and unemployment are a
> first guess.

## What next

With output alone the 2024 gap is -0.31, HP's; with inflation and unemployment it is -0.54, with a standard error of
0.91. Which years move most when inflation and unemployment are added, and why? Inflation fell in some of them while
the HP gap was positive: what does the Phillips curve make of that?
