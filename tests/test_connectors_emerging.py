"""Emerging markets (pymetrix.ext.emerging and the ``emerging`` catalogue of Data → Get data…): bcb://, bcrp://,
hkma:// and banxico://, read from recorded responses (tests/fixtures/connectors/emerging: each service's own answer,
recorded on 2026-12-21 and cut to a few days or series; Banco de México's ``banxico_*.json`` are written by hand in the
shape of the SIE's answers, which could not be recorded), and the group's tree, search, descriptions and reads.
Nothing here uses the network, and no Banxico token: the one used is a stand-in."""

from __future__ import annotations

import json
import re
import urllib.parse
from datetime import date
from pathlib import Path

import pytest

from pymetrix import Dataset
from pymetrix import catalogues as K
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import emerging

FIX = Path(__file__).parent / "fixtures" / "connectors" / "emerging"


def _bcb(url: str) -> bytes:
    if "/sgspub/rest/odata/Series" in url:
        flt = urllib.parse.unquote(url)
        if "contains(" in flt:
            return (FIX / "bcb_odata_selic.json").read_bytes()
        wanted = set(re.search(r"Codigo in \(([\d,]+)\)", flt).group(1).split(","))
        found = json.loads((FIX / "bcb_odata_series.json").read_bytes())
        found["value"] = [r for r in found["value"] if str(r["Codigo"]) in wanted]
        return json.dumps(found).encode()
    if "dadosabertos.bcb.gov.br" in url:
        return (FIX / "bcb_ckan_units.json").read_bytes()
    code = re.search(r"bcdata\.sgs\.(\d+)/", url).group(1)
    if code == "9999":  # as connectors._get reports the SGS's 404
        raise ConnectionError(f"HTTP 404 Not Found: A serie nao existe! ({url})")
    return (FIX / f"bcb_{code}.json").read_bytes()


def _bcrp(url: str) -> bytes:
    if url == emerging.BCRP_META:
        return (FIX / "bcrp_metadata.csv").read_bytes()
    code = url.split("/api/")[1].split("/")[0].lower()
    path = FIX / f"bcrp_{code}.json"
    return path.read_bytes() if path.exists() else (FIX / "bcrp_unknown.html").read_bytes()


def _hkma(url: str) -> bytes:
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
    if query.get("fields", "").endswith("nope"):
        raise ConnectionError(f"HTTP 400 Bad Request: {(FIX / 'hkma_error.txt').read_text(encoding='utf-8').strip()} ({url})")
    if query.get("from", "").startswith("2030"):
        return (FIX / "hkma_none.json").read_bytes()
    if "efbn-yield-daily" in url:
        return (FIX / "hkma_efbn.json").read_bytes()
    return (FIX / ("hkma_honia.json" if query.get("segment") == "honia" else "hkma_hibor.json")).read_bytes()


TOKEN = "stand-in-token-0123456789"  # not a real token: the recorded answers check that it is sent, in the header


def _banxico(url: str, headers=None) -> bytes:
    token = (headers or {}).get("Bmx-Token", "")
    if token != TOKEN:  # as connectors._get reports the SIE's refusal
        said = (FIX / "banxico_bad_token.json").read_text(encoding="utf-8").strip()
        raise ConnectionError(f"HTTP 401 Unauthorized: {said} ({url})")
    path = urllib.parse.urlsplit(url).path.split("/series/")[1]
    ids, _, rest = path.partition("/")
    wanted = ids.split(",")
    if "SF99999" in wanted:  # an id the SIE does not know in a data request
        raise ConnectionError(f"HTTP 404 Not Found ({url})")
    found = json.loads((FIX / ("banxico_datos.json" if rest.startswith("datos") else "banxico_series.json")).read_bytes())
    found["bmx"]["series"] = [s for s in found["bmx"]["series"] if s["idSerie"] in wanted]
    return json.dumps(found).encode()


ROUTES = [("bcb.gov.br", _bcb), ("estadisticas.bcrp.gob.pe", _bcrp), ("api.hkma.gov.hk", _hkma), ("www.banxico.org.mx", _banxico)]


@pytest.fixture
def net(monkeypatch, tmp_path):
    """Every request answered from a recorded response, and listed; a fresh cache for the catalogue."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    for name in ("BANXICO_API_KEY", "BANXICO_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    from pymetrix import connectors

    monkeypatch.setattr(connectors, "_KEYS", {})
    monkeypatch.setattr(connectors, "_keychain_get", lambda provider: "")
    asked: list[str] = []

    def fetch(url: str, headers=None) -> bytes:
        asked.append(url)
        for pattern, answer in ROUTES:
            if pattern in url:
                return answer(url, headers) if answer is _banxico else answer(url)
        raise AssertionError(f"no recorded response for {url}")

    monkeypatch.setattr(emerging, "_fetch", fetch)
    monkeypatch.setattr(emerging, "BCB_PAUSE", 0.0)
    K.clear_cache()
    yield asked
    K.clear_cache()


# -- bcb:// ---------------------------------------------------------------------------------------------------------------


def test_bcb_reads_sgs_series_with_the_sgs_titles_and_the_portals_units(net):
    data = Dataset.read("bcb://432,11?start=2024-12-02&end=2024-12-06")
    assert data.names == ["s_432", "s_11"] and data.frame.index.freqstr == "D" and len(data.frame) == 5
    assert data.frame["s_432"].tolist() == [11.25] * 5
    var = data.variables["s_432"]
    assert var.label == "Taxa de juros - Meta Selic definida pelo Copom" and var.units == "Percentual ao ano"
    assert var.source_key == "432" and "ODbL" in var.source and var.vintage is None
    assert "ODbL" in data.meta.license
    assert any("/odata/Series?$filter=Codigo%20in%20(432,11)" in u for u in net)  # spaces as %20: the service takes + as is
    assert any("dataInicial=02/12/2024&dataFinal=06/12/2024" in u for u in net)
    monthly = Dataset.read("bcb://433,4189?start=2024-01&end=2024-04")
    assert monthly.frame.index.freqstr == "M" and monthly.frame["s_433"].tolist() == [0.42, 0.83, 0.16, 0.38]
    assert monthly.variables["s_433"].units == ""  # 433 is not on the open-data portal: no units, not a guess
    assert monthly.variables["s_433"].label.startswith("Índice nacional de preços ao consumidor-amplo")
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("bcb://432,433?start=2024-01-01&end=2024-04-30")
    with pytest.raises(SpecificationError, match="has no series 9999"):
        Dataset.read("bcb://9999?start=2024-01-01&end=2024-01-31")
    with pytest.raises(SpecificationError, match="not an SGS series"):
        Dataset.read("bcb://selic")
    with pytest.raises(SpecificationError, match="keeps no earlier releases"):
        Dataset.read("bcb://432", vintage="2024-01-01")


def _sgs_days(lo: date, hi: date) -> bytes:
    days = [date.fromordinal(o) for o in range(lo.toordinal(), hi.toordinal() + 1, 30)]
    return json.dumps([{"data": f"{d.day:02d}/{d.month:02d}/{d.year}", "valor": "1.5"} for d in days]).encode()


def test_bcb_reads_a_long_daily_series_ten_years_a_request(net, monkeypatch):
    """The SGS refuses a daily series over more than ten years (HTTP 406): read ten years at a time from the end back,
    to start, or with no start until a span holds nothing (HTTP 404, "Value(s) not found")."""
    asked = []
    window = (FIX / "bcb_window_error.txt").read_text(encoding="utf-8").strip()

    def fetch(url):
        if "bcdata.sgs" not in url:
            return _bcb(url)
        asked.append(url)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        lo = date(*map(int, reversed(query["dataInicial"].split("/")))) if "dataInicial" in query else None
        hi = date(*map(int, reversed(query["dataFinal"].split("/")))) if "dataFinal" in query else date(2026, 12, 21)
        if lo is None or (hi - lo).days > 3653:
            raise ConnectionError(f"HTTP 406 Not Acceptable: {window} ({url})")
        if hi < date(1999, 3, 5):
            raise ConnectionError(f"HTTP 404 Not Found: {{\"erro\":{{\"statusCode\":404,\"detail\":\"Value(s) not found\"}}}} ({url})")
        return _sgs_days(max(lo, date(1999, 3, 5)), hi)

    monkeypatch.setattr(emerging, "_fetch", fetch)
    data = Dataset.read("bcb://432")
    spans = [dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query)) for u in asked]
    assert spans[0] == {"formato": "json"}  # asked whole first, then ten years at a time
    assert spans[1].get("dataFinal") is None and spans[1]["dataInicial"].endswith("/2016")  # the latest span open-ended
    assert [s.get("dataFinal", "")[-4:] for s in spans[2:]] == ["2016", "2006", "1996"]  # 1986-1996 held nothing: stop
    s = data.frame["s_432"]
    assert s.index[0].year == 1999 and s.index.is_unique and s.index.is_monotonic_increasing
    asked.clear()
    Dataset.read("bcb://432?start=2005-06-01&end=2024-12-31")
    spans = [dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(u).query)) for u in asked]
    assert [(s["dataInicial"], s["dataFinal"]) for s in spans[1:]] == [("01/01/2015", "31/12/2024"), ("01/06/2005", "31/12/2014")]


def test_bcb_reads_a_daily_series_stopped_long_ago_back_from_its_last_value(net, monkeypatch):
    asked = []

    def fetch(url):
        if "bcdata.sgs" not in url:
            return b'{"value": [{"Codigo": 7, "Nome": "Bovespa - indice", "Periodicidade": "Di\\u00e1ria", "DataUltimoValor": "2019-09-30"}]}' \
                if "odata" in url else b'{"result": {"results": []}}'
        asked.append(url)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if "dataInicial" not in query:
            raise ConnectionError(f"HTTP 406 Not Acceptable: janela de 10 anos ({url})")
        lo, hi = (date(*map(int, reversed(query[k].split("/")))) for k in ("dataInicial", "dataFinal"))
        if hi < date(1990, 1, 1):
            raise ConnectionError(f"HTTP 404 Not Found: Value(s) not found ({url})")
        return _sgs_days(max(lo, date(1990, 1, 1)), hi)

    monkeypatch.setattr(emerging, "_fetch", fetch)
    data = Dataset.read("bcb://7")
    assert "dataInicial=01/10/2009&dataFinal=30/09/2019" in asked[1]  # from its last value, not from today
    assert data.variables["s_7"].label == "Bovespa - indice" and data.frame["s_7"].index[0].year == 1990


def test_bcb_asks_again_after_a_403_and_splits_a_span_answered_304(net, monkeypatch):
    calls = []

    def fetch(url):
        if "bcdata.sgs" not in url:
            return _bcb(url)
        calls.append(url)
        if len(calls) == 1:
            raise ConnectionError(f"HTTP 403 Forbidden ({url})")
        if "dataInicial=01/01/2000&dataFinal=31/12/2004" in url:  # the SGS's 304 with no body, whoever asks
            raise ConnectionError(f"HTTP 304 Not Modified ({url})")
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        return _sgs_days(date(*map(int, reversed(query["dataInicial"].split("/")))), date(*map(int, reversed(query["dataFinal"].split("/")))))

    monkeypatch.setattr(emerging, "_fetch", fetch)
    data = Dataset.read("bcb://432?start=2000-01-01&end=2004-12-31")
    assert len(calls) == 4 and calls[0] == calls[1]  # the 403 asked again; the 304 in two halves
    assert "dataInicial=01/01/2000&dataFinal=02/07/2002" in calls[2] and "dataInicial=03/07/2002&dataFinal=31/12/2004" in calls[3]
    assert data.frame["s_432"].index[0].year == 2000 and data.frame["s_432"].index[-1].year == 2004


# -- bcrp:// --------------------------------------------------------------------------------------------------------------


def test_bcrp_reads_one_series_a_request_with_its_spanish_titles(net):
    data = Dataset.read("bcrp://PD04637PD,pd04638pd?start=2024-12-01&end=2024-12-06")
    assert data.names == ["pd04637pd", "pd04638pd"] and len(net) == 2  # one series a request
    assert net[0].endswith("/PD04637PD/json/2024-12-01/2024-12-06/ing")
    assert data.frame.index.freqstr == "D" and str(data.frame.index[0]) == "2024-12-02"  # 1 December: none
    var = data.variables["pd04637pd"]
    assert var.label == "Tipo de cambio - TC Interbancario (S/ por US$) - Compra" and var.units == "S/ por US$"
    assert "provided the source is cited" in var.source and var.vintage is None
    assert abs(data.frame["pd04637pd"].iloc[0] - 3.757833) < 1e-6
    monthly = Dataset.read("bcrp://PN01273PM?start=2024-07&end=2024-10")
    assert net[-1].endswith("/PN01273PM/json/2024-7/2024-10/ing") and [str(p) for p in monthly.frame.index] == ["2024-07", "2024-08",
                                                                                                             "2024-09", "2024-10"]
    assert monthly.variables["pn01273pm"].units == "var% 12 meses"
    quarterly = Dataset.read("bcrp://PN02499AQ?start=2023Q3&end=2024Q2")
    assert net[-1].endswith("/PN02499AQ/json/2023-3/2024-2/ing") and str(quarterly.frame.index[0]) == "2023Q3"
    assert quarterly.frame.index.freqstr.startswith("Q")


def test_bcrp_reads_two_digit_years_across_a_new_year_and_leaves_out_days_without_values(net):
    data = Dataset.read("bcrp://PD12301MD?start=2024-12-27&end=2025-01-03")
    days = [str(p) for p in data.frame.index]
    assert days[0] == "2024-12-27" and days[-1].startswith("2025-01") and "2025-01-01" not in days
    assert [str(p) for p in emerging._bcrp_dates(["30.Dec.99", "03.Jan.00"], "D", 1999)] == ["1999-12-30", "2000-01-03"]
    assert str(emerging._bcrp_dates(["02.Set.24"], "D", 2024)[0]) == "2024-09-02"  # September as BCRPData writes it


def test_bcrp_dates_two_digit_quarters_in_this_century_when_no_start_is_given(net):
    """With no start the request runs from BCRP_FIRST (1900), and "Q3.23" was read as 1923Q3."""
    quarterly = Dataset.read("bcrp://PN02499AQ")
    assert str(quarterly.frame.index[0]) == "2023Q3"
    assert [str(p) for p in emerging._bcrp_dates(["Q4.99", "Q1.00", "Q1.12"], "Q", 1927)] == ["1999Q4", "2000Q1", "2012Q1"]


def test_bcrp_units_come_from_the_title_before_a_parts_own_parenthesis():
    """PN38705PM's units were "IPC", the last parenthesis of its name, not the title's "índice Dic.2021 = 100"."""
    title = "Índice de precios Lima Metropolitana (índice Dic.2021 = 100)"
    assert emerging._units(f"{title} - Índice de Precios al Consumidor (IPC)", title) == "índice Dic.2021 = 100"
    assert emerging._units("Tipo de cambio - TC Interbancario (S/ por US$) - Compra", "Tipo de cambio") == "S/ por US$"
    assert emerging._units("Serie (descontinuada) - x (millones S/)") == "millones S/"


def test_bcrp_refuses_unknown_codes_and_mixed_frequencies(net):
    with pytest.raises(SpecificationError, match="has no series XX99999PM"):
        Dataset.read("bcrp://XX99999PM?start=2024-01&end=2024-03")
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("bcrp://PN01273PM,PD04637PD")
    with pytest.raises(SpecificationError, match="not a BCRPData series"):
        Dataset.read("bcrp://PN0127")
    assert not [u for u in net if "PD04637PD" in u]  # refused before asking


# -- hkma:// --------------------------------------------------------------------------------------------------------------


def test_hkma_reads_hibor_honia_and_efbn_yields_by_table(net):
    data = Dataset.read("hkma://hibor_overnight,hibor_3m,honia,efb_91d?start=2024-01-01&end=2024-01-10")
    assert data.names == ["hibor_overnight", "hibor_3m", "honia", "efb_91d"] and len(net) == 3  # one request a table
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(net[0]).query))
    assert query["segment"] == "hibor.fixing" and query["fields"] == "end_of_day,ir_overnight,ir_3m"
    assert query["choose"] == "end_of_day" and query["from"] == "2024-01-01" and query["to"] == "2024-01-10"
    assert query["pagesize"] == "1000" and query["offset"] == "0" and query["sortorder"] == "asc"
    assert str(data.frame.index[0]) == "2024-01-02" and data.frame["hibor_overnight"].iloc[0] == 4.40452
    var = data.variables["hibor_3m"]
    assert var.label == "HIBOR fixing, 3-month" and var.units == "percent per annum"
    assert "non-commercial purposes only" in var.source and "Hong Kong Association of Banks" in var.source
    assert "Treasury Markets Association" in data.variables["honia"].source and "non-commercial" in data.meta.license
    whole = Dataset.read("hkma://hibor?start=2024-01-01&end=2024-01-10")
    assert whole.names[0] == "hibor_overnight" and len(whole.names) == 7 and whole.frame["hibor_9m"].isna().all()


def test_hkma_reads_page_after_page_and_says_what_the_api_refused(net, monkeypatch):
    monkeypatch.setattr(emerging, "HKMA_PAGE", 3)
    recorded = json.loads((FIX / "hkma_efbn.json").read_bytes())
    asked = []

    def fetch(url):
        asked.append(url)
        offset = int(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))["offset"])
        records = recorded["result"]["records"][offset:offset + 3]
        return json.dumps({**recorded, "result": {"datasize": len(records), "records": records}}).encode()

    monkeypatch.setattr(emerging, "_fetch", fetch)
    data = Dataset.read("hkma://efb_91d,efn_2y?start=2024-01-01&end=2024-01-10")
    assert len(asked) == 3 and len(data.frame) == len(recorded["result"]["records"])
    monkeypatch.setattr(emerging, "_fetch", lambda url: _hkma(url))
    assert Dataset.read("hkma://efb_91d?start=2030-01-01&end=2030-01-10").frame.empty  # "No result found"
    with pytest.raises(SpecificationError, match="has no series 'hibor_2y'"):
        Dataset.read("hkma://hibor_2y")
    with pytest.raises(ConnectionError, match="field name incorrect"):
        emerging._hkma_rows("efbn", ["nope"], None, None)


# -- banxico:// ----------------------------------------------------------------------------------------------------------


def test_banxico_reads_sie_series_with_the_token_in_the_header_and_leaves_out_missing_values(net, monkeypatch):
    monkeypatch.setenv("BANXICO_TOKEN", TOKEN)
    data = Dataset.read("banxico://SF43718,sf61745?start=2024-01-02&end=2024-01-05")
    assert data.names == ["sf43718", "sf61745"] and data.frame.index.freqstr == "D" and len(data.frame) == 4
    fix = data.frame["sf43718"]
    assert fix.tolist()[:2] == [16.922, 17.0005] and fix.isna().tolist() == [False, False, True, False]  # N/E
    assert data.frame["sf61745"].tolist() == [11.25] * 4
    var = data.variables["sf43718"]
    assert var.label == "Exchange rate Pesos per US dollar FIX" and var.units == "Pesos per Dollar"
    assert var.source_key == "SF43718" and "Banco de México" in var.source and var.vintage is None
    assert var.extra["banxico"]["periodicidad"] == "Daily" and "Banco de México" in data.meta.license
    # one request for both descriptions, one for both series' values; the range in the path, the token never in it
    assert net == ["https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF43718,SF61745?locale=en",
                   "https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF43718,SF61745/datos/2024-01-02/2024-01-05?locale=en"]
    assert not any(TOKEN in u for u in net)


def test_banxico_reads_thousands_separators_months_and_weeks(net, monkeypatch):
    from pymetrix import connectors

    connectors.set_api_key("banxico", TOKEN)  # as Data → Get data…'s key box gives it
    weekly = Dataset.read("banxico://SF43707")
    assert weekly.frame.index.freqstr.startswith("W") and weekly.frame["sf43707"].tolist() == [212985.4, 213456.7, 213500.0]
    assert net[-1].endswith("/series/SF43707/datos?locale=en")  # no start or end: every value
    monthly = Dataset.read("banxico://SP1?start=2024-02")
    assert monthly.frame.index.freqstr == "M" and str(monthly.frame.index[0]) == "2024-02"
    assert monthly.frame["sp1"].tolist() == [133.681, 134.065]
    assert "/datos/2024-02-01/" in net[-1]  # a start without an end: the range runs to today


def test_banxico_says_how_to_give_a_token_and_never_shows_the_one_refused(net, monkeypatch):
    with pytest.raises(SpecificationError, match="needs Banco de México's SIE token.*BANXICO_TOKEN"):
        Dataset.read("banxico://SF43718")
    assert not net  # nothing asked without a token
    monkeypatch.setenv("BANXICO_API_KEY", "a-wrong-token-9876543210")
    with pytest.raises(SpecificationError, match="refused the token") as refused:
        Dataset.read("banxico://SF43718")
    assert "a-wrong-token-9876543210" not in str(refused.value) and "Token inválido" in str(refused.value)


def test_banxico_refuses_unknown_ids_mixed_frequencies_fortnights_and_vintages(net, monkeypatch):
    monkeypatch.setenv("BANXICO_TOKEN", TOKEN)
    with pytest.raises(SpecificationError, match="has no series SF12345"):
        Dataset.read("banxico://SF43718,SF12345")  # not in the SIE's description
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("banxico://SF43718,SP1")
    with pytest.raises(SpecificationError, match="fortnightly"):
        Dataset.read("banxico://SP30577")
    with pytest.raises(SpecificationError, match="not a Banxico SIE series"):
        Dataset.read("banxico://fix")
    with pytest.raises(SpecificationError, match="keeps no earlier releases"):
        Dataset.read("banxico://SF43718", vintage="2024-01-01")


def test_banxico_answers_in_its_error_shape_and_batches_of_twenty(net, monkeypatch):
    monkeypatch.setenv("BANXICO_TOKEN", TOKEN)
    monkeypatch.setattr(emerging, "_fetch", lambda url, headers=None: (FIX / "banxico_bad_token.json").read_bytes())
    with pytest.raises(SpecificationError, match="refused the token: Token inválido"):
        emerging.banxico_series(["SF43718"])
    asked = []

    def described(url, headers=None):
        asked.append(url)
        return json.dumps({"bmx": {"series": []}}).encode()

    monkeypatch.setattr(emerging, "_fetch", described)
    emerging.banxico_series([f"SF{n}" for n in range(1, 46)])
    assert [u.split("/series/")[1].split("?")[0].count(",") + 1 for u in asked] == [20, 20, 5]


# -- the Emerging markets group in Get data -------------------------------------------------------------------------------


def test_the_group_lists_every_bank_without_asking_the_network(net):
    cat = K.catalogue("emerging")
    assert [n.key for n in cat.children()] == ["bcb", "bcrp", "banxico", "hkma"]
    assert cat.children("banxico")[0].code == "banxico://SF61745" and not cat.needs_key()  # browsing needs no token
    assert cat.key_provider == "banxico"
    assert cat.search("fix exchange rate", {"source": "banxico"}).items[0].address == "banxico://SF43718"
    bcb = cat.children("bcb")
    assert bcb[0].code == "bcb://432" and all(n.kind == "series" and n.info.scheme == "bcb" for n in bcb)
    assert [n.key for n in cat.children("hkma")] == ["hkma/hibor", "hkma/efbn", "hkma/mb", "hkma/rates", "hkma/fx"]
    assert cat.children("hkma/hibor")[-1].code == "hkma://honia"
    assert cat.search("selic target").items[0].address == "bcb://432"
    assert {d.scheme for d in cat.search("exchange rate").items} == {"bcb", "bcrp", "banxico", "hkma"}
    assert cat.search("hibor 3-month", {"source": "hkma"}).items[0].address == "hkma://hibor_3m"
    assert not net  # pymetrix's own list: no request
    with pytest.raises(NotFoundError):
        cat.children("nowhere")


def test_the_group_searches_and_describes_every_sgs_and_bcrpdata_series(net, monkeypatch):
    cat = K.catalogue("emerging")
    found = cat.search("selic meta", {"source": "bcb"})
    assert found.items[0].address == "bcb://432"  # pymetrix's list first, then the SGS's
    assert "contains(tolower(Nome),'selic')" in urllib.parse.unquote(net[0])
    d = cat.describe("bcb://433")
    assert d.title == "Broad consumer price index (IPCA), monthly change"  # pymetrix's own title for a listed series
    assert cat.describe("bcb://4189").frequency == "Monthly"
    by_code = cat.search("4189", {"source": "bcb"})
    assert [x.code for x in by_code.items] == ["4189"]
    peru = cat.search("tipo de cambio interbancario venta", {"source": "bcrp"})
    assert [x.code for x in peru.items] == ["PD04638PD"]
    assert cat.search("inflacion", {"source": "bcrp"}).items  # accents folded: Inflación
    q = cat.describe("bcrp://PN02499AQ")
    assert q.frequency == "Quarterly" and q.last_updated and "INEI" in q.source and "source is cited" in q.licence
    asked = len(net)
    cat.describe("bcrp://PN01250PM")
    assert len(net) == asked  # the metadata file is kept
    assert "non-commercial" in cat.describe("hkma://neer").licence
    with pytest.raises(NotFoundError):
        cat.describe("bcrp://ZZ00000ZM")
    assert "Banco de México" in cat.describe("banxico://SF43718").licence  # pymetrix's list: no token, no request
    asked = len(net)
    with pytest.raises(SpecificationError, match="SIE token"):
        cat.describe("banxico://SP30577")  # not in the list: the SIE describes it, with the token
    monkeypatch.setenv("BANXICO_TOKEN", TOKEN)
    fortnightly = cat.describe("banxico://SP30577")
    assert fortnightly.frequency == "Fortnightly" and fortnightly.units == "Index 2Q Jul 2018=100"  # as the SIE says
    assert fortnightly.start == "1988-01-01" and fortnightly.end == "2024-03-16" and fortnightly.notes == "Index"
    assert len(net) == asked + 1
    with pytest.raises(NotFoundError):
        cat.describe("banxico://SF12345")
    with pytest.raises(SpecificationError, match="whole address"):
        cat.describe("432")


def test_series_chosen_from_the_group_are_read_by_their_own_connectors(net):
    cat = K.catalogue("emerging")
    chosen = [(cat.describe("bcb://432"), "s_432"), (cat.describe("bcb://11"), "selic"),
              (cat.describe("hkma://hibor_overnight"), "hibor_overnight"), (cat.describe("bcrp://PD04637PD"), "pd04637pd")]
    plans = K.read_calls(chosen, "em", catalogue_of=lambda s: K.catalogues()[s])
    codes = [p.code() for p in plans]
    assert codes[0] == "em = Dataset.read('bcb://432,11', vintage='latest', names={'11': 'selic'})"
    assert codes[1] == "em_2 = Dataset.read('hkma://hibor_overnight', vintage='latest')"
    assert codes[2] == "em_3 = Dataset.read('bcrp://PD04637PD', vintage='latest')"
    data = Dataset.read(plans[0].address + "?start=2024-12-02&end=2024-12-06", names=dict(plans[0].names))
    assert data.names == ["s_432", "selic"]


# -- the recorded responses -----------------------------------------------------------------------------------------------


def test_the_recorded_responses_are_small_and_hold_no_contact_details():
    total = 0
    for path in FIX.iterdir():
        total += path.stat().st_size
        text = path.read_bytes().decode("utf-8", "replace")
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}", text), path.name
    assert total < 50_000
