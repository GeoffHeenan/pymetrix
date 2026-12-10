"""Build the data of the multivariate filter's lab (the exercise pack in src/pymetrix_macro/exercises/mvf-lab), from the
repository's root:

    python packages/pymetrix-macro/scripts/make_mvf_lab_data.py

``data/econ.csv``: a fictional country's annual real GDP (100*log, ``obs_l_gdp``), CPI inflation (``obs_pi``) and
unemployment rate (``obs_u``), named as the template observes them, 1980-2024,
simulated from ``templates.mvf(g_ss=2, u_ss=6)`` at its own values with a fixed seed, and its primary balance (percent
of GDP), which moves with the simulated output gap (0.4 a point of gap) around a structural deficit of 1, plus noise.
No one's data. The result is committed; the pack's checks are its numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Scenario, templates

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix_macro" / "exercises" / "mvf-lab" / "data" / "econ.csv"
SEED = 20261208


def simulate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    mvf = templates.mvf(g_ss=2.0, u_ss=6.0)
    periods = pd.period_range("1980", "2024", freq="Y", name="year")
    span = (str(periods[0]), str(periods[-1]))
    shocks = {s: {str(p): v for p, v in zip(periods, rng.normal(0, sd, len(periods)))} for s, sd in mvf.shock_sd.items()}
    truth = mvf.solve().solve(None, span, Scenario(set=shocks, unanticipated=list(shocks))).frame.loc[span[0]:span[1]]
    frame = pd.DataFrame({
        "obs_l_gdp": truth["l_gdp"] + 100 * np.log(1000.0),  # real GDP, 100*log of a level near 1,000 in 1980
        "obs_pi": truth["pi"],  # CPI inflation, percent
        "obs_u": truth["u"],  # unemployment rate, percent
        "pb": -1.0 + 0.4 * truth["y_gap"] + rng.normal(0, 0.3, len(periods)),
    }, index=periods)
    return frame.round(4)


def main() -> None:
    frame = simulate()
    frame.index = frame.index.astype(str)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index_label="year")
    print(f"wrote {OUT}: {frame.shape}")


if __name__ == "__main__":
    main()
