"""Charts name series as the data describe them: data graphs, impulse-response grids and single responses title each
panel (or legend entry) "Label (code)", with units where they fit; series without a label keep their code; long labels
are shortened to fit the panel and given in full in the footnote; the labels reach impulse responses from the data the
model was fitted on, are kept when results are pickled or saved, and the plotting code draws the same titles."""

import pickle
from dataclasses import replace

import pytest

from pymetrix import (
    VAR,
    Bayes,
    Dataset,
    LocalProjection,
    Minnesota,
    load_result,
    save_result,
)
from pymetrix.figures import _title_chars

UNITS = "log of currency units"
GDP, CONS, INV = "Log of GDP (ly)", "Log of Consumption (lc)", "Log of Investment (li)"


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro").with_series(ly="log(y)", lc="log(c)", li="log(i)")


@pytest.fixture(scope="module")
def plain(data):
    """The same numbers, with nothing said about the series."""
    return Dataset.from_frame(data.frame[["ly", "lc", "li"]].copy())


@pytest.fixture(scope="module")
def irf(data):
    return VAR(["ly", "lc", "li"], lags=2).fit(data).irf(draws=0)


def _long(data):
    long = {"ly": ("Real gross domestic product, seasonally adjusted, in logs", "log of billions of chained 2017 dollars, annual rate"),
            "lc": ("Real personal consumption expenditures, in logs", "log of billions of chained 2017 dollars")}
    variables = dict(data.variables)
    for n, (label, units) in long.items():
        variables[n] = replace(variables[n], label=label, units=units)
    return replace(data, variables=variables)


# ---------------------------------------------------------------------------------------------
# data graphs


def test_a_panel_each_is_titled_by_label_name_and_units(data):
    fig = data.plot(["ly", "lc", "li"], layout="each")
    assert [p.title for p in fig.panels] == [f"{GDP}, {UNITS}", f"{CONS}, {UNITS}", f"{INV}, {UNITS}"]
    assert fig.footnote == ""  # nothing shortened


def test_series_sharing_a_panel_are_named_in_the_legend_with_shared_units_on_the_axis(data):
    fig = data.plot(["ly", "lc", "li"])
    panel = fig.panels[0]
    assert [layer.label for layer in panel.layers] == ["ly", "lc", "li"] and panel.ylabel == UNITS  # the layers keep their codes
    legend = fig.to_matplotlib().axes[0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [GDP, CONS, INV]  # the legend names them
    mixed = data.plot(["y", "ly"])
    assert mixed.panels[0].ylabel == ""  # units differ: left out
    assert [t.get_text() for t in mixed.to_matplotlib().axes[0].get_legend().get_texts()] == ["GDP (y)", GDP]
    right = data.plot(["y", "ly"], right="ly").to_matplotlib()
    texts = [t.get_text() for t in right.axes[0].get_legend().get_texts()]
    assert texts == ["GDP (y)", f"{GDP} (right)"]


def test_a_transformed_series_is_not_titled_in_the_units_of_its_levels(data):
    fig = data.plot(["c", "i"], layout="each", transform="growth")
    assert [p.title for p in fig.panels] == ["Consumption (c)", "Investment (i)"]


def test_one_described_series_is_titled_above_its_panel(data):
    assert data.plot("ly").panels[0].title == f"{GDP}, {UNITS}"


def test_labelled_series_are_still_styled_found_and_changed_by_their_code(data):
    fig = data.plot(["ly", "lc"]).line("ly", color="#ff0000").change("lc", "2010Q1", "2015Q1")
    drawn = fig.to_matplotlib()
    lines = {line.get_label(): line for line in drawn.axes[0].get_lines()}
    assert lines["ly"].get_color() == "#ff0000"  # the artist keeps its code; the legend names it
    each = data.plot(["ly", "lc"], layout="each").set(ax="lc", ylabel="logs")
    assert each.to_matplotlib().axes[1].get_ylabel() == "logs"
    assert "color='#ff0000'" in fig.matplotlib_code()  # the code styles the labelled line too
    assert list(fig.data().columns) == ["ly", "lc"]  # the figure's data keep the codes


def test_undescribed_series_keep_their_codes(plain):
    assert [p.title for p in plain.plot(["ly", "lc"], layout="each").panels] == ["ly", "lc"]
    fig = plain.plot(["ly", "lc"])
    one = fig.panels[0]
    assert [layer.label for layer in one.layers] == ["ly", "lc"] and one.title == "" and one.ylabel == "" and not fig.names
    assert [t.get_text() for t in fig.to_matplotlib().axes[0].get_legend().get_texts()] == ["ly", "lc"]
    assert plain.plot("ly").panels[0].title == ""


def test_the_dataset_graph_view_names_its_series(data):
    from pymetrix.views import figure_of

    titles = [p.title for p in figure_of(data).panels]
    assert "Consumption (c), currency units" in titles and f"{GDP}, {UNITS}" in titles


def test_long_labels_are_shortened_to_fit_and_given_in_full(data):
    fig = _long(data).plot(["ly", "lc", "li", "y"], layout="each")
    chars = _title_chars(2)
    for p in fig.panels:
        assert all(len(line) <= chars for line in p.title.split("\n")) and p.title.count("\n") <= 1
    assert fig.panels[0].title.startswith("Real gross domestic") and "… (ly)," in fig.panels[0].title
    assert "Real gross domestic product, seasonally adjusted, in logs" in fig.footnote.replace("\n", " ")
    assert fig.footnote.startswith("In full: ly, ")


# ---------------------------------------------------------------------------------------------
# impulse responses


def test_a_var_keeps_the_labels_of_its_data_and_its_responses_carry_them(data, irf):
    assert irf.labels["ly"] == {"label": "Log of GDP", "units": UNITS}
    fit = VAR(["ly", "lc", "li"], lags=2).fit(data)
    assert fit.provenance.labels["lc"]["label"] == "Log of Consumption"


def test_a_var_grid_names_responses_and_shocks(irf):
    fig = irf.plot()
    assert len(fig.panels) == 9 and fig.columns == 3
    assert fig.panels[3].title == f"{CONS}\nto {GDP}"  # row lc, column ly
    assert "Responses in log of currency units." in fig.footnote
    assert "first variable named to a shock to the second" in fig.footnote
    chars = _title_chars(3)
    assert all(len(line) <= chars for p in fig.panels for line in p.title.split("\n"))


def test_a_single_response_says_it_in_one_line_with_units_on_its_axis(irf):
    fig = irf.plot("lc", "ly")
    assert fig.panels[0].title == f"Response of {CONS} to a shock to {GDP}" and fig.panels[0].ylabel == UNITS


def test_a_bvar_and_a_local_projection_name_their_variables(data):
    bvar = VAR(["ly", "lc"], lags=2).fit(data, method=Bayes(prior=Minnesota(), draws=20)).irf(periods=8)
    assert bvar.plot().panels[1].title == f"{GDP}\nto {CONS}"
    lp = LocalProjection("ly", "li", horizons=4, lags=1).fit(data)
    fig = lp.plot()
    assert fig.title == f"Response of {GDP} to {INV}" and fig.panels[0].ylabel == UNITS


def test_responses_without_labels_keep_their_codes(plain):
    irf = VAR(["ly", "lc"], lags=2).fit(plain).irf(draws=0)
    assert irf.labels == {}
    fig = irf.plot()
    assert [p.title for p in fig.panels] == ["ly, shock to ly", "ly, shock to lc", "lc, shock to ly", "lc, shock to lc"]
    assert fig.footnote == ""


def test_long_labels_in_a_grid_are_shortened_and_given_in_full(data):
    fig = VAR(["ly", "lc", "li"], lags=2).fit(_long(data)).irf(draws=0).plot()
    chars = _title_chars(3)
    assert all(len(line) <= chars for p in fig.panels for line in p.title.split("\n"))
    assert all(p.title.count("\n") == 1 for p in fig.panels)
    note = fig.footnote.replace("\n", " ")
    assert "ly, Real gross domestic product, seasonally adjusted, in logs" in note and "Units: ly: log of billions" in note


# ---------------------------------------------------------------------------------------------
# kept: pickled, saved, encoded, and drawn by the plotting code


def test_labels_survive_pickling_saving_and_the_codec(data, irf, tmp_path):
    from pymetrix.codec import decode, encode

    again = pickle.loads(pickle.dumps(irf))
    assert again.labels == irf.labels and again.plot().panels[3].title == f"{CONS}\nto {GDP}"
    path = save_result(irf, tmp_path / "irf.pmxr")
    graph = dict(load_result(path).views)["Graph"]
    assert [p.title for p in graph.panels] == [p.title for p in irf.plot().panels]
    prov = VAR(["ly", "lc"], lags=2).fit(data).provenance
    assert prov.labels and decode(encode(prov)).labels == prov.labels


def test_the_plotting_code_draws_the_same_titles_and_legends(data, irf):
    grid = irf.plot()
    code = grid.matplotlib_code()
    for p in grid.panels:
        assert f"set_title({p.title!r}" in code
    assert f"supxlabel({grid.footnote!r}" in code
    lines = data.plot(["ly", "lc"]).matplotlib_code()
    assert f"label={GDP!r}" in lines and f"label={CONS!r}" in lines
    namespace = {}
    exec(compile(code, "plotting", "exec"), namespace)  # the script runs and titles its panels the same
    titles = [ax.get_title(loc="left") for ax in namespace["fig"].axes]
    assert titles[:9] == [p.title for p in grid.panels]


# ---------------------------------------------------------------------------------------------
# variance and historical decompositions


def test_a_variance_decomposition_names_its_variables_and_shocks(data):
    from pymetrix import VECM
    from pymetrix.views import view_sections

    fevd = VAR(["ly", "lc", "li"], lags=2).fit(data).fevd(8)
    assert fevd.labels["lc"]["label"] == "Log of Consumption"
    fig = fevd.plot()
    assert [p.title for p in fig.panels] == [GDP, CONS, INV] and fig.names == {"ly": GDP, "lc": CONS, "li": INV}
    legend = fig.to_matplotlib().axes[0].get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [GDP, CONS, INV]
    assert [layer.label for layer in fig.panels[0].layers] == ["ly", "lc", "li"]  # the layers keep the codes
    table = fevd.table("ly")
    assert table.title == f"Variance decomposition (%): {GDP}" and list(table.columns) == [GDP, CONS, INV]
    assert list(fevd.table().columns)[:2] == ["ly: ly", "ly: lc"]  # all variables side by side: the codes
    assert "Graph" in [t for t, _ in view_sections(fevd)]
    assert VECM(["ly", "lc"], lags=2, rank=1).fit(data).fevd(6).plot().panels[1].title == CONS
    bvar = VAR(["ly", "lc"], lags=2).fit(data, method=Bayes(prior=Minnesota(), draws=20)).fevd(6)
    assert bvar.plot().names == {"ly": GDP, "lc": CONS}


def test_a_historical_decomposition_names_its_variables_and_shocks(data):
    hd = VAR(["ly", "lc", "li"], lags=2).fit(data).historical_decomposition()
    assert hd.labels["ly"]["units"] == UNITS
    fig = hd.plot()
    assert [p.title for p in fig.panels] == [f"{GDP}, {UNITS}", f"{CONS}, {UNITS}", f"{INV}, {UNITS}"]
    texts = [t.get_text() for t in fig.to_matplotlib().axes[0].get_legend().get_texts()]
    assert "total" in texts and {GDP, CONS, INV} <= set(texts)
    assert hd.table("lc").title.startswith(f"Historical decomposition (Cholesky (VAR order)): {CONS} (")
    assert list(hd.contributions["ly"].columns)[:3] == ["ly", "lc", "li"]  # the frames keep the codes
    code = fig.matplotlib_code()
    assert f"set_title({fig.panels[0].title!r}" in code and f"label={CONS!r}" in code


def test_decompositions_without_labels_keep_their_codes(plain):
    fit = VAR(["ly", "lc"], lags=2).fit(plain)
    fevd, hd = fit.fevd(6), fit.historical_decomposition()
    assert [p.title for p in fevd.plot().panels] == ["ly", "lc"] and not fevd.plot().names
    assert [p.title for p in hd.plot().panels] == ["ly", "lc"] and not hd.plot().names and hd.plot().panels[0].legend_loc == ""
    assert fevd.table("ly").title == "Variance decomposition (%): ly"


def test_long_labels_in_decompositions_are_shortened_and_given_in_full(data):
    fit = VAR(["ly", "lc", "li"], lags=2).fit(_long(data))
    fevd = fit.fevd(6).plot()
    assert all(len(name) <= 30 for name in fevd.names.values()) and "\u2026 (ly)" in fevd.names["ly"]
    assert "In full: ly, Real gross domestic product" in fevd.footnote
    hd = fit.historical_decomposition().plot()
    assert all(p.title.count("\n") <= 1 for p in hd.panels) and hd.footnote.startswith("In full:")


def test_decomposition_labels_survive_pickling_and_saving(data, tmp_path):
    fit = VAR(["ly", "lc"], lags=2).fit(data)
    fevd, hd = fit.fevd(6), fit.historical_decomposition()
    assert pickle.loads(pickle.dumps(fevd)).labels == fevd.labels and pickle.loads(pickle.dumps(hd)).labels == hd.labels
    graph = dict(load_result(save_result(fevd, tmp_path / "fevd.pmxr")).views)["Graph"]
    assert [p.title for p in graph.panels] == [GDP, CONS] and graph.names == {"ly": GDP, "lc": CONS}
    graph = dict(load_result(save_result(hd, tmp_path / "hd.pmxr")).views)["Graph"]
    assert graph.panels[0].title == f"{GDP}, {UNITS}"


# ---------------------------------------------------------------------------------------------
# model responses: labels from Dynare's long_name, IRIS descriptions and templates


LABELLED_MOD = """
var y (long_name='Output gap') pi (long_name='Inflation') i (long_name='Policy rate');
varexo ey (long_name='Demand shock') epi (long_name='Cost-push shock') ei (long_name='Monetary policy shock');
parameters sig bet kap rho phi;
sig = 1; bet = 0.99; kap = 0.1; rho = 0.8; phi = 1.5;
model;
y = y(+1) - sig*(i - pi(+1)) + ey;
pi = bet*pi(+1) + kap*y + epi;
i = rho*i(-1) + (1-rho)*(phi*pi + 0.5*y) + ei;
end;
shocks; var ey; stderr 0.5; var epi; stderr 0.3; var ei; stderr 0.2; end;
"""


def test_a_dynare_models_long_names_reach_its_responses():
    from pymetrix import read_mod
    from pymetrix.codec import decode, encode
    from pymetrix.models.templates import Template

    m = read_mod(LABELLED_MOD)
    assert m.model.chart_labels["ei"] == {"label": "Monetary policy shock", "units": ""} and m.model.labels["ei"] == "Monetary policy shock"
    irf = m.solve().irf(8)
    assert irf.plot("y", "ei").panels[0].title == "Response of Output gap (y) to a shock to Monetary policy shock (ei)"
    grid = irf.plot()
    assert grid.panels[0].title == "Output gap (y)\nto Demand shock (ey)"
    assert all(len(line) <= _title_chars(3) for p in grid.panels for line in p.title.split("\n"))
    assert decode(encode(m.model)).labels == m.model.labels and pickle.loads(pickle.dumps(m.model)).labels == m.model.labels
    second = Template("nk", m.model, m.exogenous, m.shock_sd).solve(order=2).irf(4)  # a second-order solution too
    assert second.plot("pi", "ey").panels[0].title == "Response of Inflation (pi) to a shock to Demand shock (ey)"
    assert f"set_title({grid.panels[0].title!r}" in grid.matplotlib_code()


def test_iris_descriptions_and_templates_label_their_responses():
    from test_iris import IRIS_NK

    from pymetrix import read_iris, templates

    nk = read_iris(IRIS_NK, params={"phi": 1.5, "std_ey": 0.5, "std_me_pi": 0.1})
    assert nk.solve().irf(4).plot().panels[0].title == "Output gap (y)\nto ey"  # shocks without a description keep their names
    qpm = templates.qpm()
    one = qpm.solve().irf(4).plot("rs", "e_rs").panels[0].title
    assert one == "Response of policy interest rate, percent a year (rs) to a shock to e_rs"


def test_model_responses_without_labels_keep_their_codes():
    from test_dynare import NK

    from pymetrix import read_mod

    m = read_mod(NK)
    assert m.solve().irf(4).plot().panels[0].title == "y, shock to ey" and m.model.chart_labels.get("r") == {"label": "real rate", "units": ""}


def test_an_occbin_path_and_a_saved_project_keep_the_labels(tmp_path):
    from pymetrix.commands import Session, load_project, save_project
    from pymetrix.commands.builtin import ImportDynare

    path = tmp_path / "nk.mod"
    path.write_text(LABELLED_MOD, encoding="utf-8")
    s = Session()
    s.run(ImportDynare(str(path)))
    reopened = load_project(save_project(s, tmp_path / "nk.pymx"))
    assert reopened["dynare"].solve().irf(4).plot("y", "ei").panels[0].title.startswith("Response of Output gap (y)")
    from pymetrix import occbin, templates

    zlb = replace(templates.new_keynesian(lower_bound=0.0), labels={"y": "Output gap"})  # a template given descriptions
    assert zlb.model.chart_labels["y"]["label"] == "Output gap"
    pathway = occbin(zlb, {zlb.shocks[0]: {1: -1.0}}, periods=8)
    assert pathway.plot("y").panels[0].title == "Output gap (y)"
