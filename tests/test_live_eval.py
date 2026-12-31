"""The live test of models, evals/live: its clock, its margins, and that its stand-ins get what they should."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

LIVE = Path(__file__).parents[1] / "evals" / "live"


@pytest.fixture(autouse=True)
def here(monkeypatch):
    monkeypatch.syspath_prepend(str(LIVE))


def alone(tmp_path, *more) -> dict:
    out = tmp_path / "out.json"
    command = [sys.executable, "alone.py", "--many", "7", "--at-once", "4", "--out", str(out), *more]
    subprocess.run(command, cwd=LIVE, check=True, timeout=120, capture_output=True)
    return json.loads(out.read_text())


@pytest.mark.parametrize(("how", "right"), [("right", 7), ("idle", 0), ("eager", 0)])
def test_a_paused_world_scores_only_what_the_model_does(tmp_path, how, right):
    pytest.importorskip("websockets")
    pytest.importorskip("PIL")
    whole = alone(tmp_path, "--standin", how, "--paused", "--pace", "0")
    assert [r["errors"] for r in whole["results"]] == [[]] * 7
    assert sum(r["ok"] for r in whole["results"]) == right
    assert whole["setup"]["world"] == "paused"


def test_a_clock_runs_faster_or_stands_still():
    from run import Clock

    fast, still = Clock(speed=4), Clock(paused=True)
    began, stood, real = fast.time(), still.time(), time.time()
    assert fast.at(real + 1) - fast.at(real) == pytest.approx(4)
    time.sleep(0.05)
    assert fast.time() - began >= 0.2
    assert still.time() == stood
    still.to(stood + 3)
    assert still.time() == stood + 3
    assert still.at(real) == stood


def test_what_was_done_before_the_words_came_is_left_out():
    from run import Clock, Run

    def judged(clicks):
        scene = {"id": 0, "kind": "change", "goal": "", "targets": ["A", "C"], "dropped": ["B"], "events": []}
        run = Run(scene, None, Clock(paused=True))
        run.began, run.happened = 0, [{"at": 5, "say": "Not B, C."}]
        return run.judge([{"at": at, "name": name} for at, name in clicks])

    early, right = judged([(1, "A"), (2, "B"), (6, "C")]), judged([(1, "A"), (6, "C")])
    late = judged([(1, "A"), (6, "B"), (7, "C")])
    assert (early["asked"], right["ok"], right["asked"]) == (False, True, True)
    assert (late["ok"], late["asked"], late["wrong"]) == (False, True, ["other"])


def test_markers_of_a_thought_are_not_speech():
    pytest.importorskip("websockets")
    from alone import spoken

    empty = "<|channel>thought\n<channel|>"
    assert spoken(empty * 40) == spoken(empty * 3 + "<|channel>tho") == ""
    assert spoken(empty + "Speed is at 53.") == "Speed is at 53."
    assert spoken("<think>Not yet.</think>") == ""
    assert spoken("It is there.") == "It is there."


def test_a_broken_call_goes_back_as_an_empty_one():
    pytest.importorskip("websockets")
    from alone import whole

    assert whole('{"x": 1, "y": 2}') == '{"x": 1, "y": 2}'
    assert [whole(text) for text in ('{"x": 1, "y"', "", "[1, 2]")] == ["{}"] * 3


def test_a_run_goes_on_where_it_broke(tmp_path):
    pytest.importorskip("websockets")
    from alone import so_far

    out = tmp_path / "a.json"
    assert so_far(out, {}) == []
    results = [{"id": 0, "errors": []}, {"id": 1, "errors": ["gone"]}]
    out.write_text(json.dumps({"setup": {"seed": 1, "date": "2026-12-30"}, "results": results}))
    assert so_far(out, {"seed": 1, "date": "2026-12-31"}) == results[:1]
    with pytest.raises(SystemExit, match="other settings"):
        so_far(out, {"seed": 2, "date": "2026-12-30"})


def test_a_scene_that_broke_is_no_miss():
    from results import rows

    fine = {"kind": "wait", "ok": True, "asked": True, "errors": [], "reaction": None}
    condition = ("live", 1, "typed", "alone")
    groups = {("a", *condition): {(1, i): fine for i in range(60)}}
    groups["b", *condition] = {(1, i): fine | {"ok": False, "errors": ["gone"] * (i < 20)} for i in range(60)}
    row = rows(groups, "a")[1]
    assert (row["of"], row["broken"], row["lead"]["scenes"], row["lead"]["verdict"]) == (
        40,
        20,
        40,
        "run it again",
    )


def test_margins():
    from results import chance, lead, margin, verdict

    low, high = margin(81, 263)  # Newcombe 1998, table II
    assert (round(low, 4), round(high, 4)) == (0.2553, 0.3662)
    assert margin(0, 20)[0] == 0 and margin(20, 20)[1] == pytest.approx(1)

    def scenes(right):
        return {(1, i): {"ok": i in right, "asked": True, "errors": []} for i in range(300)}

    n, by, low, high = lead(scenes(range(240)), scenes(range(270)))
    assert (n, by, verdict(low, high)) == (300, -0.1, "worse")
    assert verdict(*lead(scenes(range(240)), scenes(range(243)))[2:]) == "can't tell"
    assert verdict(*lead(scenes(range(270)), scenes(range(240)))[2:]) == "better"
    # 16 against 29 of 70: the margin alone would just miss 0, and the exact test gives 0.07
    assert chance(16, 29) == pytest.approx(0.0725, abs=0.001)
    ours, theirs = scenes(range(16)), scenes(range(16, 45))
    both = [{k: r for k, r in one.items() if k[1] < 70} for one in (ours, theirs)]
    assert verdict(*lead(*both)[2:]) == "can't tell"


def test_only_equal_settings_are_put_together(tmp_path):
    from results import load, rows

    def file(name, seed, model="m", **more):
        setup = {"model": model, "path": "alone", "words": "typed", "world": "live", "speed": 1, "seed": seed}
        result = {"id": 0, "kind": "wait", "ok": True, "asked": True, "errors": [], "reaction": 1.0}
        path = tmp_path / name
        path.write_text(json.dumps({"setup": setup | more, "results": [result]}))
        return path

    first, second, other = file("a", 1), file("b", 2), file("c", 3, pictures=1)
    spoken = file("d", 1, model="ref", words="spoken")
    assert rows(load([first, second]), None)[0]["of"] == 2
    with pytest.raises(SystemExit, match="other settings"):
        load([first, other])
    with pytest.raises(SystemExit, match="has too"):
        load([first, first])
    assert all("lead" not in row for row in rows(load([first, spoken]), "ref"))
