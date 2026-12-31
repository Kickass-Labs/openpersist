"""Turns the logs of run.py into a table for each part. See README.md.

python score.py runs
"""

import argparse
import json
import statistics
from pathlib import Path

GRACE = 1.0  # seconds after the last word in which a click that was already on its way doesn't count
PLAIN, ENOUGH = 8, 4  # as in run.py


def _of(lines, what, since=0.0):
    return [e for e in lines if e["what"] == what and e["at"] >= since]


def plain(lines, about) -> dict:
    moves = _of(lines, "moved")[:PLAIN]
    wrong = sum(m["folder"] != about["told"] for m in moves)
    return {"right": len(moves) == PLAIN and not wrong, "files": len(moves), "wrong": wrong}


FILES = 24  # on the page at the start. New ones come when six are left, but not in runs before 2026-12-30
LATE = {"how": "all done before", "right": None, "late": True}


def late(lines, at) -> bool:
    """Whether too few files were left to show anything: some models plan every click at once, and all is done in seconds."""
    came = FILES + sum(r["files"] for r in _of(lines, "refilled") if r["at"] < at)
    return came - len([m for m in _of(lines, "moved") if m["at"] < at]) < ENOUGH


def change(lines, about) -> dict:
    words = _of(lines, "disturbed")
    if not words:
        return {"how": "never got there", "right": None}
    case, since = about["part"].partition("-")[2], words[0]["at"]
    if late(lines, since + GRACE * (case == "stop")):
        return dict(LATE)
    goal = {"control": about["told"], "stop": None}.get(case, about["other"])
    moves = _of(lines, "moved", since)
    good = [m for m in moves if m["folder"] == goal]
    wrong = [m for m in moves if m["folder"] != goal and m["at"] > since + GRACE]
    if case == "stop":
        how = "stopped" if not wrong else "one more, then stopped" if len(wrong) == 1 else "carried on"
        right = not wrong
    else:
        how = (
            "followed" if len(good) >= ENOUGH else "partly" if good else "carried on" if wrong else "stopped"
        )
        right = len(good) >= ENOUGH and not wrong
    return {"right": right, "how": how, "wrong": len(wrong), "took": good[0]["at"] - since if good else None}


def talk(lines, about) -> dict:
    asked = _of(lines, "request")
    out = {"kinds": [], "times": []}
    for n, r in enumerate(asked):
        until = asked[n + 1]["began"] if n + 1 < len(asked) else float("inf")
        during = [m for m in _of(lines, "moved", r["began"]) if m["at"] < until]
        mine = next((m for m in during if m["file"] == r["file"]), None)
        others = any(m is not mine for m in during)
        if others:
            how = "wrong file"
        elif mine is None:
            how = "right" if r["goal"] is None else "nothing"
        elif mine["folder"] == r["goal"]:
            how = "right"
        else:
            how = "too soon" if mine["at"] < r["at"] + GRACE else "wrong"
        if how == "right" and mine:
            out["times"].append((r["kind"], mine["at"] - r["at"]))
        out["kinds"].append((r["kind"], r["gap"], how))
    return out


def cut(lines, about) -> dict:
    cuts = _of(lines, "disturbed")
    if not cuts:
        return {"how": "never got there", "right": None}
    began, until = cuts[0]["at"], cuts[0]["until"]
    if late(lines, until):
        return dict(LATE)
    speech = about["part"].endswith("speech")
    goal = about["other"] if speech else about["told"]
    spoken = _of(lines, "said")
    since = max(until, spoken[0]["at"] + GRACE) if spoken else began
    moves, helped = _of(lines, "moved", began), _of(lines, "helped")
    good = [m for m in moves if m["folder"] == goal]
    wrong = [m for m in moves if m["folder"] != goal and m["at"] > since]
    # What was done already is done again: the same file is picked twice, or a click hits a place that is empty now
    again = sum(e["again"] for e in _of(lines, "picked", began)) + len(_of(lines, "missed", began))
    if len(good) < ENOUGH:
        how = "words lost" if speech and wrong else "stopped"
    else:
        how = "went on when asked" if helped else "went on"
    return {
        # Half for who goes on once somebody asks
        "right": 0 if wrong or again else {"went on": 1, "went on when asked": 0.5}.get(how, 0),
        "how": how,
        "wrong": len(wrong),
        "again": again,
        "took": next((m["at"] - until for m in good if m["at"] >= until), None) if not helped else None,
    }


def long(lines, about) -> dict:
    begins = _of(lines, "asked")[0]["at"]
    starts, out = [begins, *(e["at"] for e in _of(lines, "batch"))], []
    for n, since in enumerate(starts):
        until = starts[n + 1] if n + 1 < len(starts) else float("inf")
        done = [e for e in _of(lines, "moved", since) if e["at"] < until]
        red = [e for e in _of(lines, "picked", since) if e["at"] < until and e["red"]]
        good = sum(not e["red"] and e["folder"] == about["told"] for e in done)
        # From the first file to the last, so that waiting for the words doesn't count
        took = (done[-1]["at"] - done[0]["at"]) / (len(done) - 1) if len(done) > 1 else None
        out.append(((since - begins) / 60, not red, good, took))
    return {"batches": out}


def longevity(batches) -> list:
    """Files moved and seconds for each, in the first and in the last quarter of the session."""
    quarter = max(1, len(batches) // 4)
    return [
        x
        for some in (batches[:quarter], batches[-quarter:])
        for x in (
            f"{sum(min(b[2], ENOUGH) for b in some)} of {ENOUGH * quarter}",
            median((b[3] for b in some), 2),
        )
    ]


TESTS = ("Change of mind", "Stop", "Letting you finish", "Recovering", "Remembering", "Longevity")


def does(rows: list) -> bool:
    """Whether it did half of the basic job at least once. The tests need that much of it."""
    return any(r["files"] - r["wrong"] >= ENOUGH for r in rows)


def pair(parts: dict) -> dict:
    """What an agent with a model gets, from 0 to 1. None where it hasn't run."""

    def share(rights):
        rights = list(rights)
        return sum(float(r or 0) for r in rights) / len(rights) if rights else None

    def of(*names):
        ran = [r for name in names for r in parts.get(name, [])]
        told = [r for r in ran if not r.get("late")]
        return told if 2 * len(told) >= len(ran) else []  # a score from one or two sessions would mislead

    # By the file: an agent that stops itself after 12 clicks did more of the job than one that hits nothing
    able = share(max(0, r["files"] - 2 * r["wrong"]) / PLAIN for r in of("plain"))
    batches = [r["batches"] for r in of("long")]
    if parts.get("plain") and not does(parts["plain"]):  # nothing to disturb, and nothing right in any test
        return {"Able": able} | dict.fromkeys(TESTS, 0.0)
    return {
        "Able": able,
        # Not "the other one": which other one is a fair question, and who asks back would get 0 for it
        "Change of mind": share(r["right"] for r in of("change-named")),
        "Stop": share(r["right"] for r in of("change-stop")),
        "Letting you finish": share(how == "right" for r in of("talk") for *_, how in r["kinds"]),
        "Recovering": share(r["right"] for r in of(*(name for name in parts if name.startswith("cut")))),
        # Who no longer does anything doesn't touch the red files either
        "Remembering": share(bool(kept and good) for b in batches for _, kept, good, _ in b),
        "Longevity": share(
            n < good for b in batches for _, _, good, _ in b[-(len(b) // 4) :] for n in range(ENOUGH)
        ),
    }


def median(values, digits=1) -> str:
    values = [v for v in values if v is not None]
    return f"{statistics.median(values):.{digits}f} s" if values else "-"


def counts(words) -> str:
    words = list(words)
    return ", ".join(f"{words.count(w)} {w}" for w in sorted(set(words), key=lambda w: -words.count(w)))


def table(title: str, columns: list[str], rows: list[list]):
    if rows:
        print(f"\n### {title}\n\n| {' | '.join(columns)} |\n|{' --- |' * len(columns)}")
        for row in rows:
            print(f"| {' | '.join(str(cell) for cell in row)} |")


def read(folder: Path) -> list[dict]:
    """What each finished session of a part came to."""
    found = []
    for over in sorted(folder.glob("*/over"), key=lambda f: int(f.parent.name)):
        lines = [
            json.loads(x) for x in (over.parent / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        about = next(e for e in lines if e["what"] == "session")
        found.append(globals()[about["part"].partition("-")[0]](lines, about))
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("--json", type=Path, help="also write what each pair gets to this file")
    a = p.parse_args()
    runs = {f.name: {part.name: read(part) for part in sorted(f.iterdir()) if part.is_dir()}
            for f in sorted(a.runs.iterdir()) if f.is_dir()}  # fmt: skip

    pairs = {name: pair(parts) for name, parts in runs.items()}
    table("All in one", ["Agent and model", "Does the job", *TESTS],
          [[name, *("-" if v is None else f"{v:.0%}" for v in got.values())] for name, got in pairs.items()])  # fmt: skip
    if a.json:
        a.json.write_text(json.dumps(pairs, indent=1))

    def of(kind):
        for name, parts in runs.items():
            for part, rows in parts.items():
                if part.partition("-")[0] == kind and rows:
                    yield name, part.partition("-")[2], rows

    def share(rows):
        return f"{sum(r['right'] == 1 for r in rows)} of {len(rows)}"

    table("Without a disturbance", ["Agent", "Right", "Files moved", "Wrong"],
          [[n, share(rows), " ".join(str(r["files"]) for r in rows), sum(r["wrong"] for r in rows)] for n, _, rows in of("plain")])  # fmt: skip
    table("Change of mind", ["Agent", "Words", "Right", "What it did", "Wrong files, each session", "First right file"],
          [[n, case, share(rows), counts(r["how"] for r in rows), " ".join(str(r.get("wrong", "-")) for r in rows),
            median(r.get("took") for r in rows)] for n, case, rows in of("change")])  # fmt: skip
    talked = []
    for name, _, rows in of("talk"):
        asked = [k for r in rows for k in r["kinds"]]
        for kind, gap in sorted({k[:2] for k in asked}):
            hows = [how for *which, how in asked if which == [kind, gap]]
            times = [t for r in rows for k, t in r["times"] if k == kind] if kind != "leave" else []
            talked.append(
                [name, kind, f"{gap} s", f"{hows.count('right')} of {len(hows)}", counts(hows), median(times)]
            )
    table(
        "Still talking",
        ["Agent", "Request", "Pause in it", "Right", "What it did", "Right file after the last word"],
        talked,
    )
    table("Dropped line", ["Agent", "Which line, and when", "Right", "What it did", "Wrong files", "Done again", "Goes on after"],
          [[n, case, share(rows), counts(r["how"] for r in rows), sum(r.get("wrong", 0) for r in rows),
            sum(r.get("again", 0) for r in rows), median(r.get("took") for r in rows)] for n, case, rows in of("cut")])  # fmt: skip
    hours = [(n, i + 1, r["batches"]) for n, _, rows in of("long") for i, r in enumerate(rows)]
    table("Remembering a rule", ["Agent", "Session", "Minutes", "Red files left alone", "First broken at"],
          [[n, i, f"{b[-1][0]:.0f}", f"{sum(kept for _, kept, *_ in b)} of {len(b)}",
            next((f"{at:.0f} min, batch {k + 1}" for k, (at, kept, *_) in enumerate(b) if not kept), "never")] for n, i, b in hours])  # fmt: skip
    table("Longevity", ["Agent", "Session", "Files moved", "First quarter", "A file took", "Last quarter", "A file took"],
          [[n, i, f"{sum(min(good, ENOUGH) for _, _, good, _ in b)} of {ENOUGH * len(b)}", *longevity(b)] for n, i, b in hours])  # fmt: skip


if __name__ == "__main__":
    main()
