"""One page from the files that run.py, alone.py and stream.py write, with a margin on each score.

    python results.py gemma-*.json qwen-*.json --against qwen4-35b-a3b --out page.html

Files of one model under the same conditions are put together, such as two sets of 300 with different seeds. Models are
compared scene by scene, and only under the same conditions. "Better" and "worse" are said only when the whole margin is
on one side; all else is "can't tell". Margins are for 95%. A scene that broke, because a server failed, says nothing about the model: it isn't
counted, and nobody is called better or worse until it has been run again.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path

from scenes import KINDS

Z = 1.96
CONDITIONS = ("world", "speed", "words", "path")
MAY_DIFFER = ("seed", "many", "date", "at_once", "misheard")  # between files that are put together


def margin(right: int, of: int) -> tuple[float, float]:
    """Wilson's interval for a share."""
    if not of:
        return 0.0, 1.0
    share, more = right / of, Z * Z / of
    middle = (share + more / 2) / (1 + more)
    half = Z / (1 + more) * math.sqrt(share * (1 - share) / of + more / of / 4)
    return max(0.0, middle - half), min(1.0, middle + half)


def chance(won: int, lost: int) -> float:
    """How often two equal models would differ at least this much, by McNemar's exact test."""
    n = won + lost
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(won, lost) + 1)) / 2**n)


def lead(ours: dict, theirs: dict) -> tuple[int, float, float, float]:
    """How many scenes both had, and by what share the first did better in them, with Agresti and Min's margin.

    Where the margin just misses 0 but the exact test still allows chance, it is widened to 0.
    """
    counts = [{k for k, r in one.items() if r["asked"] and not r["errors"]} for one in (ours, theirs)]
    both = counts[0] & counts[1]
    won = sum(ours[k]["ok"] and not theirs[k]["ok"] for k in both)
    lost = sum(theirs[k]["ok"] and not ours[k]["ok"] for k in both)
    if not both:
        return 0, 0.0, -1.0, 1.0
    n = len(both) + 2
    middle = (won - lost) / n
    half = Z * math.sqrt(max(0.0, won + lost + 1 - (won - lost) ** 2 / n)) / n
    low, high = max(-1.0, middle - half), min(1.0, middle + half)
    if chance(won, lost) >= 0.05:
        low, high = min(low, 0.0), max(high, 0.0)
    return len(both), (won - lost) / len(both), low, high


def verdict(low: float, high: float) -> str:
    return "better" if low > 0 else "worse" if high < 0 else "can't tell"


def load(files: list[Path]) -> dict[tuple, dict]:
    """The scenes of each model under each condition, by their seed and number."""
    groups, settings = defaultdict(dict), {}
    for file in files:
        whole = json.loads(file.read_text())
        if isinstance(whole, list):
            raise SystemExit(f"{file} is from before 2026-12-30 and doesn't say how it was made")
        setup = whole["setup"]
        key = (setup["model"], *(setup[name] for name in CONDITIONS))
        fixed = {k: v for k, v in setup.items() if k not in MAY_DIFFER}
        if settings.setdefault(key, fixed) != fixed:
            raise SystemExit(f"{file} has other settings than an earlier file of {setup['model']}")
        for result in whole["results"]:
            scene = setup["seed"], result["id"]
            if scene in groups[key]:
                raise SystemExit(f"{file} has scenes that an earlier file of {setup['model']} has too")
            groups[key][scene] = {"asked": True} | result
    return groups


def rows(groups: dict[tuple, dict], against: str | None) -> list[dict]:
    made = []
    for key in sorted(groups, key=lambda k: (k[0], k[1] != "paused", k[2:])):
        model, *condition = key
        ran = [r for r in groups[key].values() if not r["errors"]]
        asked = [r for r in ran if r["asked"]]
        right = sum(r["ok"] for r in asked)
        took = [
            r["reaction"]
            for r in asked
            if r["ok"] and r["reaction"] and r["kind"] in ("wait", "speak", "warning")
        ]
        row = {
            "model": model,
            **dict(zip(CONDITIONS, condition, strict=True)),
            "right": right,
            "of": len(asked),
            "margin": margin(right, len(asked)),
            "left out": len(ran) - len(asked),
            "broken": len(groups[key]) - len(ran),
            "reaction": statistics.median(took) if took else None,
            "kinds": {
                kind: (sum(r["ok"] for r in some), len(some))
                for kind in KINDS
                if (some := [r for r in asked if r["kind"] == kind])
            },
        }
        other = groups.get((against, *condition)) if against != model else None
        if other:
            both, by, low, high = lead(groups[key], other)
            broke = any(r["errors"] for one in (groups[key], other) for r in one.values())
            so = "run it again" if broke else verdict(low, high)
            row["lead"] = {"scenes": both, "by": by, "margin": (low, high), "verdict": so}
        made.append(row)
    return made


def share(x: float) -> str:
    return f"{x:.0%}"


def points(x: float) -> str:
    return f"{x * 100:+.0f}"


def cells(row: dict) -> list[str]:
    low, high = row["margin"]
    found = row.get("lead")
    return [
        row["model"],
        "paused" if row["world"] == "paused" else f"live, {row['speed']:g}x",
        row["words"],
        "no" if row["path"] == "alone" else "yes",
        f"{row['right']} of {row['of']}",
        f"{share(row['right'] / row['of']) if row['of'] else '-'} ({share(low)} to {share(high)})",
        f"{row['reaction']:.2f} s" if row["reaction"] else "",
        f"{points(found['by'])} ({points(found['margin'][0])} to {points(found['margin'][1])})"
        if found
        else "",
        found["verdict"] if found else "",
        ", ".join(f"{row[name]} {name}" for name in ("left out", "broken") if row[name]),
    ]


HEADS = [
    "Model",
    "World",
    "Words",
    "Through openpersist",
    "Right",
    "Share",
    "Reaction",
    "Points ahead",
    "So it is",
    "Notes",
]
STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 32px auto; max-width: 1200px; padding: 0 16px; color: #1c2024; background: #fff }
div { overflow-x: auto } table { border-collapse: collapse; margin: 12px 0 32px } h1 { font-size: 24px } h2 { font-size: 18px }
th, td { text-align: left; padding: 7px 14px 7px 0; border-bottom: 1px solid #8884; white-space: nowrap; font-variant-numeric: tabular-nums }
@media (prefers-color-scheme: dark) { body { color: #e8eaed; background: #16181c } }
"""


def table(heads: list[str], lines: list[list[str]]) -> str:
    def line(tag, cells):
        return "<tr>" + "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in cells) + "</tr>"

    return f"<div><table>{line('th', heads)}{''.join(line('td', one) for one in lines)}</table></div>"


def page(made: list[dict], against: str | None) -> str:
    kinds = [
        [*cells(row)[:2], *("{} of {}".format(*row["kinds"][k]) if k in row["kinds"] else "" for k in KINDS)]
        for row in made
    ]
    compared = f" Points ahead are against {escape(against)}, on the same scenes." if against else ""
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Live test results</title><style>{STYLE}</style>'
        "<h1>Live test results</h1><p>Margins are for 95%. Reaction is the median where the model had to notice"
        f" something and did it right.{compared}</p>{table(HEADS, [cells(row) for row in made])}"
        f"<h2>By kind of scene</h2>{table(['Model', 'World', *KINDS], kinds)}</html>"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--against", help="the model that the others are compared with")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    groups = load(a.files)
    if a.against and a.against not in {key[0] for key in groups}:
        p.error(f"no file is of {a.against}")
    made = rows(groups, a.against)
    lines = [HEADS, *(cells(row) for row in made)]
    wide = [max(len(line[i]) for line in lines) for i in range(len(HEADS))]
    for line in lines:
        print("  ".join(cell.ljust(w) for cell, w in zip(line, wide, strict=True)).rstrip())
    if a.out:
        a.out.write_text(page(made, a.against), encoding="utf-8")


if __name__ == "__main__":
    main()
