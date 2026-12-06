"""Replacements and quality adjustment: how a replacement product is linked into an elementary aggregate when the
product it replaces is permanently missing.

    qa = QualityAdjustment("overlap")                                  # the default, falling back to bridged overlap
    qa = QualityAdjustment("quantity", size="grams")                   # explicit: by the ratio of sizes
    qa = QualityAdjustment("hedonic", equation=fit)                    # a fitted log(price) ~ characteristics
    qa = QualityAdjustment("hedonic", characteristics=("capacity", "steel"))   # fitted from the quotes themselves
    spec = PriceIndexSpec(coicop, default=ElementaryAggregate(quality=qa))

In the price quotes, a replacement's rows name the product it replaces in a ``replaces`` column; that product is
then permanently missing, and the replacement continues its place in the aggregate (its stratum and its weight) from
the first period after the old product's last price in which the replacement is priced (the *takeover* period t).
The replacement's prices before t are overlap prices only. A ``quality`` column on the replacement's rows can name a
method for that replacement, overriding the aggregate's.

Every method gives a quality-adjusted price for the replacement in the period before it takes over, p*_n(t-1), to
compare its price in t with (ILO et al., Consumer Price Index Manual: Concepts and Methods, 2020, chapter 6). With
p_m the replaced product's price (observed, or imputed while it was temporarily missing):

Implicit methods (paragraphs 6.83-6.115):

    comparable               p*_n(t-1) = p_m(t-1): the replacement is of the same quality (Table 6.5A)
    overlap                  p*_n(t-1) = p_m(t-1) p_n(s) / p_m(s), s the last period both were priced, usually t-1:
                             the price difference in the overlap is the quality difference (Tables 6.5B, 6.6, 8.8);
                             without an overlap, the ``fallback`` method
    bridged-overlap          the replaced product's price in t imputed by the mean change of the aggregate's other
                             products (of its stratum, when it has strata), by the aggregate's formula, and the
                             replacement linked to that: p*_n(t-1) = p_n(t) / L(t-1, t). The "overall mean"
                             imputation, called bridged overlap in the HICP (paragraph 1.127; Tables 6.5C, 8.6, 8.7)
    class-mean               the same with the mean change of the replacements linked in the same period that were
                             comparable or explicitly adjusted (paragraphs 6.97-6.99); with none, bridged overlap
    link-to-show-no-change   p*_n(t-1) = p_n(t): no price change in the period of replacement (Table 6.6A); the
                             Manual advises against it (paragraph 6.115), and the cpi-manual-2020 rule set refuses it

Explicit methods (paragraphs 6.116-6.167):

    option-cost              p*_n(t-1) = p_m(t-1) + v, v the value of the option or feature the replacement has and
                             the replaced product had not, from the replacement's ``option`` column (paragraphs
                             6.123-6.128)
    quantity                 p*_n(t-1) = p_m(t-1) z_n / z_m, z the products' sizes in the ``size`` column (Table 6.7)
    hedonic                  from a hedonic equation, ln p = b0 + sum_k b_k z_k (or p = ..., ``form="linear"``):
                             ``"imputation"`` (the default) predicts the replacement's price in t-1 from its
                             characteristics, p*_n(t-1) = p^(z_n), the backward imputation of Table 6.10A
                             (paragraphs 6.155-6.163); ``"adjustment"`` scales the replaced product's price by the
                             predicted ratio, p*_n(t-1) = p_m(t-1) p^(z_n) / p^(z_m)

The equation is a fitted pymetrix equation (``Equation("log(price) ~ capacity + steel").fit(data)``) or its
coefficients (``{"const": 4.776, "capacity": 0.174}``); its right-hand side names the characteristics, columns of
the quotes. Without one, ``characteristics`` names them and the equation ``log(price) ~ characteristics`` is fitted
by least squares (pymetrix's ``Equation``) on the aggregate's quotes in period t-1, those with the characteristics.

A chained index compares the replacement's price in t with p*_n(t-1); a direct index gives the replacement a base
price in the price reference period that keeps the index in t-1 as it was: b_n = b_m p*_n(t-1) / p_m(t-1) for the
formulas that average price relatives (Jevons, Carli and the weighted forms), and b_n = b_m + (p*_n(t-1) -
p_m(t-1)) / I(t-1) for the Dutot, whose base is an average price (paragraphs 8.68-8.76, Tables 8.6-8.8). Every
replacement is counted by period and method; prices and products never leave the computation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError

__all__ = ["EXPLICIT", "IMPLICIT", "QUALITY_METHODS", "QualityAdjustment"]

IMPLICIT = ("comparable", "overlap", "bridged-overlap", "class-mean", "link-to-show-no-change")
EXPLICIT = ("option-cost", "quantity", "hedonic")
QUALITY_METHODS = IMPLICIT + EXPLICIT
FALLBACKS = ("bridged-overlap", "class-mean", "comparable", "link-to-show-no-change")

QualityMethod = Literal["comparable", "overlap", "bridged-overlap", "class-mean", "link-to-show-no-change",
                        "option-cost", "quantity", "hedonic"]
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class QualityAdjustment:
    """How a replacement is linked in (see the module docstring): the ``method`` (``QUALITY_METHODS``), the
    ``fallback`` when an overlap method finds no overlap price, the ``size`` column (quantity), the ``option`` column
    (option cost), and for hedonic adjustment the ``equation`` (a fitted pymetrix equation, or its coefficients) or
    the ``characteristics`` to fit one on, its ``form`` (``"log"``: log price; ``"linear"``) and how it is used
    (``hedonic``: ``"imputation"`` or ``"adjustment"``). A fitted equation is kept as its coefficients."""

    method: QualityMethod = "overlap"
    fallback: str = "bridged-overlap"
    size: str = "size"
    option: str = "option_value"
    characteristics: tuple[str, ...] = ()
    equation: Any = None
    form: Literal["log", "linear"] = "log"
    hedonic: Literal["imputation", "adjustment"] = "imputation"

    def __post_init__(self) -> None:
        if self.method not in QUALITY_METHODS:
            raise SpecificationError(f"method is one of {', '.join(QUALITY_METHODS)}, not {self.method!r}")
        if self.fallback not in FALLBACKS:
            raise SpecificationError(f"fallback is one of {', '.join(FALLBACKS)}, not {self.fallback!r}")
        if self.form not in ("log", "linear"):
            raise SpecificationError(f"form is 'log' (log price) or 'linear', not {self.form!r}")
        if self.hedonic not in ("imputation", "adjustment"):
            raise SpecificationError(f"hedonic is 'imputation' or 'adjustment', not {self.hedonic!r}")
        chars = (self.characteristics,) if isinstance(self.characteristics, str) else tuple(self.characteristics)
        chars = tuple(str(c).strip() for c in chars if str(c).strip())
        object.__setattr__(self, "characteristics", chars)
        coefficients, form = _coefficients(self.equation, self.form)
        object.__setattr__(self, "equation", coefficients)
        object.__setattr__(self, "form", form)
        if coefficients is not None:
            names = [k for k, _ in coefficients if k != "const"]
            if chars and set(chars) != set(names):
                raise SpecificationError(f"the equation's characteristics ({', '.join(names)}) are not the ones named "
                                         f"({', '.join(chars)})")
            object.__setattr__(self, "characteristics", tuple(names))
        if self.method == "hedonic" and coefficients is None and not self.characteristics:
            raise SpecificationError("hedonic adjustment needs a fitted equation (equation=) or the characteristics to "
                                     "fit one on (characteristics=)")
        for name in (self.size, self.option):
            if not isinstance(name, str) or not name.strip():
                raise SpecificationError("the size and option columns are column names")

    @property
    def explicit(self) -> bool:
        return self.method in EXPLICIT

    @property
    def coefficients(self) -> dict[str, float] | None:
        """The hedonic equation's coefficients (``const`` the intercept), or None when fitted from the quotes."""
        return None if self.equation is None else dict(self.equation)

    def predict(self, characteristics: Mapping[str, float], coefficients: Mapping[str, float] | None = None) -> float:
        """The equation's price for a product with these ``characteristics`` (exp of the log-price for the log form)."""
        coef = coefficients if coefficients is not None else self.coefficients
        if coef is None:
            raise SpecificationError("no hedonic equation to predict with")
        value = float(coef.get("const", 0.0))
        for name, b in coef.items():
            if name == "const":
                continue
            z = characteristics.get(name, np.nan)
            value += float(b) * float(z)
        return float(np.exp(value)) if self.form == "log" else value

    def describe(self) -> str:
        text = self.method
        if self.method == "overlap":
            text += f" (without an overlap: {self.fallback})"
        elif self.method == "quantity":
            text += f" (sizes: {self.size})"
        elif self.method == "option-cost":
            text += f" (option values: {self.option})"
        elif self.method == "hedonic":
            how = "equation given" if self.equation is not None else "fitted on the quotes of the month before"
            text += f" ({self.hedonic}, {self.form} price on {', '.join(self.characteristics)}; {how})"
        return text

    def summary(self) -> Any:
        from pymetrix.output import Table

        rows = [["method", self.method], ["kind", "explicit" if self.explicit else "implicit"]]
        if self.method == "overlap":
            rows.append(["without an overlap price", self.fallback])
        if self.method == "quantity":
            rows.append(["size column", self.size])
        if self.method == "option-cost":
            rows.append(["option value column", self.option])
        if self.method == "hedonic":
            rows += [["characteristics", ", ".join(self.characteristics)], ["form", f"{self.form} price"],
                     ["use", "predict the replacement's price (imputation)" if self.hedonic == "imputation"
                      else "scale the replaced product's price by the predicted ratio (adjustment)"]]
            if self.equation is not None:
                rows += [[f"coefficient: {k}", f"{v:.6g}"] for k, v in self.equation]
            else:
                rows.append(["equation", "fitted on the aggregate's quotes in the month before each replacement"])
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title="Quality adjustment")

    @property
    def provenance(self) -> Any:
        """What the setting is: the method and, for hedonic adjustment, the equation's form and coefficients (a
        setting, no data sample)."""
        from pymetrix.metadata import Provenance

        spec = {"method": self.method, "fallback": self.fallback, "size": self.size, "option": self.option,
                "characteristics": list(self.characteristics), "form": self.form, "hedonic": self.hedonic,
                "coefficients": self.coefficients}
        return Provenance.from_inputs(spec, {"type": "quality adjustment", "plugin": "pymetrix-official-stats"},
                                      wraps="pymetrix_official_stats.QualityAdjustment")

    def __repr__(self) -> str:
        return f"QualityAdjustment({self.describe()})"


def _coefficients(equation: Any, form: str) -> tuple[tuple[tuple[str, float], ...] | None, str]:
    """A fitted equation, a mapping or (name, value) pairs as sorted pairs, and the form (log when a fitted
    equation's left-hand side is log(...))."""
    if equation is None:
        return None, form
    if hasattr(equation, "params") and hasattr(equation, "equation"):  # a pymetrix FittedEquation
        text = str(getattr(equation.equation, "text", ""))
        lhs = text.partition("~")[0]
        lhs = lhs.strip().replace(" ", "")
        form = "log" if lhs.startswith(("log(", "ln(", "np.log(")) else "linear"
        params = equation.params
        pairs = list(zip(params.names, (float(v) for v in params.values)))
    elif isinstance(equation, Mapping):
        pairs = [(str(k), float(v)) for k, v in equation.items()]
    elif isinstance(equation, Sequence) and not isinstance(equation, str):
        try:
            pairs = [(str(k), float(v)) for k, v in equation]
        except (TypeError, ValueError) as exc:
            raise SpecificationError("equation is a fitted equation, a mapping of coefficients or (name, value) pairs") from exc
    else:
        raise SpecificationError(f"equation is a fitted equation or its coefficients, not {type(equation).__name__}")
    bad = [k for k, _ in pairs if k != "const" and not _NAME.match(k)]
    if bad:
        raise SpecificationError(f"a hedonic equation's terms are characteristics named as columns; not {', '.join(bad)} "
                                 "(write transformed characteristics as columns of the quotes)")
    if not all(np.isfinite(v) for _, v in pairs):
        raise SpecificationError("the hedonic equation's coefficients are finite numbers")
    return tuple(pairs), form


def fit_hedonic(table: pd.DataFrame, characteristics: Sequence[str], form: str = "log") -> dict[str, float]:
    """Least-squares coefficients of log price (or price) on ``characteristics`` across ``table``'s rows (a row per
    product, with a ``price`` column), by pymetrix's ``Equation``."""
    from pymetrix import Dataset, Equation

    data = table[["price", *characteristics]].astype(float).dropna()
    if len(data) <= len(characteristics) + 1:
        raise DataError(f"{len(data)} products with prices and characteristics: too few to fit a hedonic equation on "
                        f"{len(characteristics)} characteristics")
    frame = data.reset_index(drop=True)
    frame.insert(0, "item", [f"i{k}" for k in range(len(frame))])
    lhs = "log(price)" if form == "log" else "price"
    fitted = Equation(f"{lhs} ~ {' + '.join(characteristics)}").fit(Dataset.from_frame(frame, entity="item"))
    return dict(zip(fitted.params.names, (float(v) for v in fitted.params.values)))
