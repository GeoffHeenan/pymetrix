"""Worker processes kept for many short jobs (``pymetrix._processes.Pool``), nowcast backtests that use them only when
it pays, and Cancel inside a long run of days (a fixed-fit backtest) and between the phases of a Parquet load."""

import threading
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pymetrix import Bridge, Dataset, nowcast_backtest, progress
from pymetrix._processes import ProcessError, run_in_pool


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


def _counting_spawns(monkeypatch):
    from pymetrix import _processes

    original, children = _processes.subprocess.Popen, []

    def spawn(*args, **kwargs):
        children.append(original(*args, **kwargs))
        return children[-1]

    monkeypatch.setattr(_processes.subprocess, "Popen", spawn)
    return children


# --- the pool ---------------------------------------------------------------------------------------------------------

def test_a_pool_starts_each_process_once_and_sends_what_is_shared(monkeypatch):
    children = _counting_spawns(monkeypatch)
    seen = []
    # pow(*shared, *args): each job is pow(2, k); eight jobs in two processes
    assert run_in_pool([(pow, (k,)) for k in range(8)], 2, lambda j, r: seen.append(j), shared=(2,)) == [2 ** k for k in range(8)]
    assert len(children) == 2 and sorted(seen) == list(range(8))
    assert all(c.poll() is not None for c in children)  # ended and reaped
    assert run_in_pool([], 2) == []


def test_a_pool_reports_failures_and_what_it_cannot_send(monkeypatch):
    children = _counting_spawns(monkeypatch)
    with pytest.raises(ProcessError, match="job 2: ValueError"):
        run_in_pool([(int, ("1",)), (int, ("x",))], 1)
    assert run_in_pool([(abs, (1,))], 1, shared=(lambda: 0,)) is None  # cannot be pickled: the caller runs the jobs
    assert run_in_pool([(lambda x: x, (1,))], 1) is None
    assert all(c.poll() is not None for c in children)


def test_cancel_stops_the_pool_and_its_processes(monkeypatch):
    children = _counting_spawns(monkeypatch)
    began = time.perf_counter()
    with progress.task() as task:
        threading.Timer(1.0, task.cancel).start()
        with pytest.raises(progress.Cancelled):
            run_in_pool([(time.sleep, (20,))] * 4, 2)
    assert time.perf_counter() - began < 10
    assert len(children) == 2 and all(c.poll() is not None for c in children)


# --- nowcast backtests in workers --------------------------------------------------------------------------------------

def _backtest(growth, workers):
    quarterly, monthly = growth
    return nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2023Q1", "2024Q4"), days=(-60, 0),
                            step=30, workers=workers)


def test_workers_give_the_values_run_here(growth, monkeypatch):
    import sys

    serial = _backtest(growth, 1)
    assert "workers" not in serial.provenance.method
    monkeypatch.setattr(sys.modules["pymetrix.nowcast_backtest"], "_PROCESS_START", 0.0)  # always worth it
    children = _counting_spawns(monkeypatch)
    shared = _backtest(growth, 2)
    assert shared.provenance.method["workers"] == "2 worker processes"
    assert len(children) == 2  # 24 days, one re-estimation each: two processes for the 22 not timed here
    cols = ["nowcast", "benchmark", "actual", "error", "benchmark error"]
    pd.testing.assert_frame_equal(shared.nowcasts.drop(columns=cols), serial.nowcasts.drop(columns=cols))
    np.testing.assert_allclose(shared.nowcasts[cols], serial.nowcasts[cols], rtol=0, atol=1e-12)


def test_a_small_backtest_runs_here_and_says_so(growth, monkeypatch):
    import sys

    children = _counting_spawns(monkeypatch)
    # starting processes would cost more than sharing saves (set so: the timing itself varies with the machine)
    monkeypatch.setattr(sys.modules["pymetrix.nowcast_backtest"], "_PROCESS_START", 1e6)
    small = _backtest(growth, 2)
    assert small.provenance.method["workers"] == "run serially: too small to gain from workers"
    assert "Workers: run serially: too small to gain from workers" in small.summary().notes
    assert all(c.poll() is not None for c in children)  # the processes started meanwhile were stopped
    once = nowcast_backtest(Bridge("gy ~ gr + pmi"), *growth, "gy", quarters=("2024Q3", "2024Q4"), days=(-60, 0), step=30,
                            reestimate="once", workers=2)
    assert once.provenance.method["workers"] == "run serially: one estimation, so nothing to share among workers"


# --- Cancel inside a long run of days -----------------------------------------------------------------------------------

def _run_in_thread(work):
    out = {}

    def run():
        try:
            out["value"] = work()
        except BaseException as exc:  # noqa: BLE001 - looked at by the test
            out["error"] = exc
        finally:
            out["ended"] = time.perf_counter()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def test_a_fixed_fit_backtest_reports_each_day_and_stops_within_its_one_segment(growth):
    quarterly, monthly = growth
    # estimated once, then about 700 days with the parameters kept: one segment of over ten seconds
    work = lambda: nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2019Q1", "2024Q4"),  # noqa: E731
                                    step=7, reestimate="once", benchmark=None)
    fractions, messages = set(), set()
    with progress.task() as task:
        began = time.perf_counter()
        thread, out = _run_in_thread(work)
        while len(fractions) < 5 and thread.is_alive() and time.perf_counter() - began < 60:
            if task.fraction:
                fractions.add(task.fraction)
                messages.add(task.message)
            time.sleep(0.01)
        asked = time.perf_counter()
        task.cancel()
        thread.join(30)
    assert isinstance(out.get("error"), progress.Cancelled)
    assert out["ended"] - asked < 1.0
    assert len(fractions) >= 5 and max(fractions) < 0.5  # progress within the segment, stopped long before its end
    assert any("day " in m and " of " in m for m in messages)


# --- Cancel and progress while loading a Parquet file ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def panel_file(tmp_path_factory):
    rng = np.random.default_rng(5)
    n = 200
    frame = pd.DataFrame({"entity": np.repeat(np.arange(n), 120), "date": np.tile(pd.period_range("2000-01", periods=120, freq="M")
                                                                                  .to_timestamp().date, n),
                          "x": rng.normal(size=120 * n), "y": rng.normal(size=120 * n),
                          "kind": pd.Categorical(rng.choice(["a", "b", "c"], 120 * n))})
    path = tmp_path_factory.mktemp("load") / "panel.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=1_200)  # 20 row groups
    return path


def test_a_parquet_load_reads_in_pieces_and_gets_the_same_dataset(panel_file):
    from pymetrix.io.parquet import _read_table

    assert pq.ParquetFile(panel_file).num_row_groups == 20
    whole = pq.read_table(panel_file)
    pieces = _read_table(panel_file)
    assert pieces.schema.equals(whole.schema, check_metadata=True) and pieces.equals(whole)
    with progress.task() as task:
        data = Dataset.read(str(panel_file), time="date", entity="entity", freq="M")
        assert task.reports > 20 and task.message.startswith("Building the dataset")
    expected = Dataset.from_frame(whole.to_pandas(), time="date", entity="entity", freq="M")
    pd.testing.assert_frame_equal(data.frame, expected.frame, check_exact=True)


def test_a_parquet_load_stops_between_row_groups(panel_file, monkeypatch):
    from pymetrix import progress as module

    report, said = module.report, []

    def cancel_while_reading_the_first_piece(fraction=None, message=""):
        said.append(message)
        report(fraction, message)
        if message.startswith("Reading the file: row group 1 "):
            module.current().cancel()

    monkeypatch.setattr(module, "report", cancel_while_reading_the_first_piece)
    with progress.task():
        with pytest.raises(progress.Cancelled):
            Dataset.read(str(panel_file), time="date", entity="entity", freq="M")
    assert said == ["Reading the file", "Reading the file: row group 1 of 20", "Reading the file: row group 2 of 20"]


def test_a_cancelled_load_step_is_not_recorded(panel_file):
    from pymetrix.commands import LoadData, Session

    s = Session()
    with progress.task() as task:
        task.cancel()  # pressed before the step reaches its first check
        with pytest.raises(progress.Cancelled):
            s.run(LoadData(str(panel_file), time="date", entity="entity", freq="M"))
    assert "data" not in s.objects and not s.history
    with progress.task() as task:  # and while the dataset is built (the one part that cannot stop): stopped when it ends
        from pymetrix.io import parquet

        build = parquet.frame_to_dataset

        def slow_build(*args):
            task.cancel()
            return build(*args)

        parquet.frame_to_dataset = slow_build
        try:
            with pytest.raises(progress.Cancelled):
                s.run(LoadData(str(panel_file), time="date", entity="entity", freq="M"))
        finally:
            parquet.frame_to_dataset = build
    assert "data" not in s.objects and not s.history


# --- dates made periods at once ------------------------------------------------------------------------------------------

def _written_out(values, freq):
    """The periods as the dates written out and read back one by one (the path date objects took before)."""
    return pd.PeriodIndex(pd.Index(values).astype(str), freq=freq)


@pytest.mark.filterwarnings("ignore:.*(BDay|PeriodDtype\\[B\\]).*:FutureWarning")
@pytest.mark.parametrize("freq", ["D", "B", "W", "W-WED", "M", "Q", "Q-JUN", "Y", "Y-JUN", "Y-MAR", "h"])
def test_date_objects_give_the_periods_their_text_gives(freq):
    import datetime as dt

    from pymetrix.data.dataset import to_periods

    rng = np.random.default_rng(3)
    days = [dt.date(1990, 1, 1) + dt.timedelta(days=int(k)) for k in rng.integers(0, 15_000, 500)]
    days += [dt.date(1600, 2, 29), dt.date(1, 1, 1), dt.date(9999, 12, 31), dt.date(2000, 1, 1), dt.date(2000, 1, 2)]  # weekends too
    column = pd.Series(days, dtype=object, name="date")
    expected = _written_out(column, freq)
    for values in (column, column.astype(pd.ArrowDtype(pa.date32()))):  # objects, and an Arrow date column
        got = to_periods(values, freq)
        assert got.dtype == expected.dtype and got.equals(expected)


def test_date_objects_with_gaps_or_other_values_are_handled_as_before():
    import datetime as dt

    from pymetrix.data.dataset import TimeKeyError, to_periods

    days = [dt.date(2000, 1, 31), dt.date(2000, 2, 29)]
    for missing in (None, np.nan, pd.NaT):
        with pytest.raises(TimeKeyError) as caught:
            to_periods(pd.Series([*days, missing], dtype=object, name="date"), "M")
        assert caught.value.position == 2 and caught.value.reason == "missing"
    with pytest.raises(TimeKeyError, match="row 2"):
        to_periods(pd.Series([days[0], pd.NA, days[1]], dtype=pd.ArrowDtype(pa.date32()), name="date"), "M")
    mixed = pd.Series([days[0], "2000-02", dt.datetime(2000, 3, 5, 12)], dtype=object)  # not all dates: read as text
    assert to_periods(mixed, "M").equals(_written_out(mixed, "M"))
    with pytest.raises(TimeKeyError, match="row 2"):
        to_periods(pd.Series([days[0], "not a date"], dtype=object), "M")


def test_a_log_still_held_after_cancel_does_not_hide_the_cancel(monkeypatch):
    """On Windows a stopped process can hold its log file a moment longer, so removing the temporary folder fails
    (PermissionError): the run must still end with the Cancel (or its result), not that error."""
    import tempfile

    from pymetrix import _processes

    original = tempfile.TemporaryDirectory._rmtree

    def held(cls, name, ignore_errors=False, **kw):
        if not ignore_errors:
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        return original.__func__(cls, name, ignore_errors=True, **kw)

    monkeypatch.setattr(tempfile.TemporaryDirectory, "_rmtree", classmethod(held))
    assert _processes.run_in_processes([(abs, (-2,)), (abs, (-3,))], workers=2) == [2, 3]
    _processes.Pool(1, ()).close()  # the pool's folder too
