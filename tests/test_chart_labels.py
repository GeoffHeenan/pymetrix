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
