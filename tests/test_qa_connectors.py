"""Connector findings from an external QA sweep: ALFRED vintage provenance, SDMX units and multipliers, duplicate
and colliding SDMX series, and World Bank periods published without a value. Simulated payloads, no network."""

import json
from datetime import date
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.ext import connectors

GDP = b"observation_date,GDP\n2024-01-01,121.5\n2024-04-01,125\n2024-07-01,127.5\n"


def _respond(monkeypatch, body, asked=None):
    def fake(url):
        if asked is not None:
            asked.append(url)
        return body if isinstance(body, bytes) else body.encode()

    monkeypatch.setattr(connectors, "_get", fake)


# ALFRED: one effective vintage for the request, the dataset and the series


def test_alfred_uri_vintage_reaches_request_dataset_and_series(monkeypatch):
    asked = []
    _respond(monkeypatch, GDP, asked)
    data = Dataset.read("fred://GDP?vintage=2024-08-15")
    assert "vintage_date=2024-08-15" in asked[0]
    assert data.variables["gdp"].vintage.released == date(2024, 8, 15)
    assert (data.meta.vintage.get("policy"), data.meta.vintage.get("date")) == ("as_of", "2024-08-15")


def test_alfred_keyword_vintage_recorded(monkeypatch):
    asked = []
    _respond(monkeypatch, GDP, asked)
    data = Dataset.read("fred://GDP", vintage="2024-08-15")
    assert "vintage_date=2024-08-15" in asked[0]
    assert data.meta.vintage["date"] == "2024-08-15"
    assert data.variables["gdp"].vintage.released == date(2024, 8, 15)


def test_alfred_conflicting_uri_and_keyword_vintages_refused(monkeypatch):
    _respond(monkeypatch, GDP)
    with pytest.raises(ValueError, match=r"(?i)vintage.*2024-08-15.*2024-09-15"):
        Dataset.read("fred://GDP?vintage=2024-08-15", vintage="2024-09-15")


def test_alfred_same_vintage_in_uri_and_keyword_accepted(monkeypatch):
    _respond(monkeypatch, GDP)
    data = Dataset.read("fred://GDP?vintage=2024-08-15", vintage="2024-08-15")
    assert data.meta.vintage["date"] == "2024-08-15"
    assert data.variables["gdp"].vintage.released.isoformat() == data.meta.vintage["date"]


def test_fred_without_vintage_is_latest(monkeypatch):
    _respond(monkeypatch, GDP)
    data = Dataset.read("fred://GDP")
    assert data.meta.vintage["policy"] == "latest"
    assert data.variables["gdp"].vintage is None


# SDMX: units and multipliers


def test_sdmx_csv_multiplier_and_units_survive(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE,UNIT_MULT\nM,US,2024-01,2.4,USD,6\nM,US,2024-02,2.9,USD,6\n"
    _respond(monkeypatch, raw)
    data = Dataset.read("sdmx://ECB/FLOW/M.US")
    value = data["flow"].iloc[0]
    var = data.variables["flow"]
    assert value == 2.4  # the published value, not rescaled: the multiplier is the variable's scale
    assert value * 10 ** var.scale == pytest.approx(2_400_000, abs=1e-8)
    assert (var.units, var.scale) == ("USD", 6)


def test_sdmx_mixed_units_within_a_series_refused(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE,UNIT_MULT\nM,US,2024-01,2.4,USD,6\nM,US,2024-02,2.9,EUR,6\n"
    _respond(monkeypatch, raw)
    with pytest.raises(ValueError, match=r"(?i)M\.US.*USD.*EUR"):
        Dataset.read("sdmx://ECB/FLOW/M.US")


def test_sdmx_mixed_multipliers_within_a_series_refused(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE,UNIT_MULT\nM,US,2024-01,2.4,USD,6\nM,US,2024-02,2900,USD,3\n"
    _respond(monkeypatch, raw)
    with pytest.raises(ValueError, match=r"(?i)multiplier"):
        Dataset.read("sdmx://ECB/FLOW/M.US")


def test_sdmx_xml_units_series_level_and_observation_override(monkeypatch):
    raw = """<message:StructureSpecificData xmlns:message="m"><message:DataSet UNIT_MULT="3">
<Series FREQ="M" AREA="US" UNIT_MEASURE="USD"><Obs TIME_PERIOD="2024-01" OBS_VALUE="1.5"/></Series>
<Series FREQ="M" AREA="CA" UNIT_MEASURE="CAD" UNIT_MULT="6"><Obs TIME_PERIOD="2024-01" OBS_VALUE="2.5"/></Series>
</message:DataSet></message:StructureSpecificData>"""
    _respond(monkeypatch, raw)
    data = Dataset.read("sdmx://IMF/FLOW/M.US+CA")
    assert (data.variables["us"].units, data.variables["us"].scale) == ("USD", 3)  # the dataset's multiplier
    assert (data.variables["ca"].units, data.variables["ca"].scale) == ("CAD", 6)  # the series' own wins


# SDMX: duplicate observations and series names


def test_sdmx_duplicate_observations_are_refused_with_key(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE\nM,US,2024-01,18\nM,US,2024-01,97\n"
    _respond(monkeypatch, raw)
    with pytest.raises(ValueError) as exc:
        Dataset.read("sdmx://ECB/FLOW/M.US")
    message = str(exc.value)
    assert "duplic" in message.lower() and "M.US" in message and "2024-01" in message
    assert "rows 2 and 3" in message and "18" in message and "97" in message


def test_sdmx_equal_duplicate_observations_kept_once_with_a_note(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE\nM,US,2024-01,18\nM,US,2024-01,18\nM,US,2024-02,19\n"
    _respond(monkeypatch, raw)
    data = Dataset.read("sdmx://ECB/FLOW/M.US")
    assert data["flow"].tolist() == [18, 19]
    assert "2024-01" in " ".join(data.variables["flow"].extra["notes"])


def test_sdmx_name_override_on_several_series_refused(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE\nM,US,2024-01,18\nM,CA,2024-01,97\n"
    _respond(monkeypatch, raw)
    with pytest.raises(ValueError, match=r"(?i)name.*2 series"):
        Dataset.read("sdmx://ECB/FLOW/M.US+CA", name="flow")


def test_sdmx_name_override_on_one_series_per_entity_allowed(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE\nM,US,2024-01,18\nM,CA,2024-01,97\n"
    _respond(monkeypatch, raw)
    data = Dataset.read("sdmx://ECB/FLOW/M.US+CA", name="flow", entity="AREA")
    assert sorted(data["flow"].tolist()) == [18, 97]


def test_sdmx_series_names_colliding_after_normalisation_refused(monkeypatch):
    raw = "FREQ,AREA,TIME_PERIOD,OBS_VALUE\nM,U-S,2024-01,18\nM,U_S,2024-01,97\n"
    _respond(monkeypatch, raw)
    with pytest.raises(ValueError, match=r"(?i)u_s.*M\.U-S.*M\.U_S"):
        Dataset.read("sdmx://ECB/FLOW/M.U-S+U_S")


# World Bank: a published period without a value is kept, missing


def test_world_bank_null_value_keeps_its_period(monkeypatch):
    calls = []
    observed = [{"date": "2022", "value": 55}, {"date": "2023", "value": None}]
    for row in observed:
        row.update(countryiso3code="TON", indicator={"value": "GDP (current US$)"})

    def fake(url):
        page = int(parse_qs(urlsplit(url).query)["page"][0])
        calls.append(page)
        return json.dumps([{"pages": 2, "lastupdated": "2024-06-30"}, [observed[page - 1]]]).encode()

    monkeypatch.setattr(connectors, "_get", fake)
    data = Dataset.read("worldbank://MOCK?country=TON&per_page=1")
    assert calls == [1, 2]
    actual = [(str(t), None if pd.isna(v) else v) for (_, t), v in data["mock"].items()]
    assert actual == [("2022", 55), ("2023", None)]
    assert data.variables["mock"].vintage.released == date(2024, 6, 30)
    assert np.isnan(data["mock"].iloc[1])
