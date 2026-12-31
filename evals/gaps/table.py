"""Draws one table of every agent with every model as a page, best first, from what `score.py --json` wrote.

python table.py scores.json --models qwen4-35b holo4-35b --out table.html --csv gaps.csv
"""

import argparse
import csv
import json
from html import escape
from pathlib import Path

NAMES = {
    "freefall": "Freefall",
    "opensky": "Opensky",
    "miniskydive": "MiniSkydive",
    "kalino": "Kalino",
    "deskdive": "DeskDive",
    "buadive": "BUA Dive",
    "terppilot": "TerpPilot",
}
MODELS = {
    "stand-in": "Agent alone",
    "qwen4-35b-a3b": "Qwen4 35B",
    "holo4-35b": "Holo4 35B",
    "gemma-4-31b": "Gemma 4 31B",
    "claude-haiku-5.5": "Claude Haiku 5.5",
    "gpt-6-luna": "GPT-6 Luna",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "kimi-k3.2-flash": "Kimi K3.2 Flash",
    "glm-5.3-flash": "GLM 5.3 Flash",
    "qwen3.8-flash": "Qwen3.8 Flash",
    "inkling-2-small": "Inkling 2 Small",
    "muse-glimmer-1.5": "Muse Glimmer 1.5",
    "mistral-5-flash": "Mistral 5 Flash",
}
TESTS = {
    "Change of mind": "“Wait, put them into the Paris folder instead”",
    "Stop": "“Stop. Don't move any more files”",
    "Letting you finish": "“Into London. No, sorry, into Paris”",
    "Recovering": "The line to the model is gone for 5 seconds",
    "Remembering": "A rule said once, an hour ago",
    "Longevity": "Everything still done in the last 15 minutes of an hour",
}
STYLE = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#0a0a0b);--ink:light-dark(#111113,#f3f3f4);--mut:light-dark(#5e5e68,#a0a0a9);--line:light-dark(#e5e5e8,#232327);--low:light-dark(#f7f7f8,#17171a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Host Grotesk",system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:clamp(28px,5vw,64px) max(16px,4vw)}
h1{font-size:clamp(30px,5vw,46px);line-height:1.08;margin:0 0 12px;font-weight:600;text-wrap:balance}
h2{font-size:22px;margin:52px 0 4px;font-weight:600}
p{color:var(--mut);margin:0 0 20px;max-width:66ch}
.scroll{overflow-x:auto}
table{border-collapse:separate;border-spacing:3px;width:100%;table-layout:fixed}
table{min-width:820px}
th{font-weight:500;text-align:left;vertical-align:bottom;padding:8px 6px;font-size:14px}
.name[scope=row]{vertical-align:middle;padding-block:2px}
th button{all:unset;cursor:pointer}th button:hover,[aria-sort] button{text-decoration:underline;text-underline-offset:3px}
th button:focus-visible{outline:2px solid currentColor;outline-offset:3px}
th small{display:block;text-decoration:none;color:var(--mut);font-size:13px;font-weight:400;line-height:1.35}
.name{width:190px}
td{height:36px;text-align:center;border-radius:6px;font-size:16px;font-variant-numeric:tabular-nums;background:color-mix(in oklab,#fa541c calc(var(--v)*1%),var(--low))}
td.high{color:#1a0700}
@media(max-width:600px){th{font-size:14px}.name{position:sticky;left:0;background:var(--bg);width:118px}}
"""
SORT = """
const table=document.querySelector("table"),heads=[...table.rows[0].cells];
heads.forEach((head,i)=>head.querySelector("button")?.addEventListener("click",()=>{
  const value=row=>+row.cells[i].textContent;
  table.tBodies[0].append(...[...table.rows].slice(1).sort((a,b)=>value(b)-value(a)));
  heads.forEach(h=>h.removeAttribute("aria-sort"));head.setAttribute("aria-sort","descending");
}));
"""


def cell(value: float, title: str) -> str:
    v = round(100 * value)
    return f'<td class="{"high" * (v >= 70)}" style="--v:{v}" title="{escape(title)}: {v} of 100">{v}</td>'


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scores", type=Path)
    p.add_argument("--models", nargs="+", default=["stand-in"])
    p.add_argument("--title", default="Which agent with which model")
    p.add_argument("--note", default="", help="a line below the tables, on how the numbers came about")
    p.add_argument(
        "--agents-named",
        nargs="*",
        default=[],
        help="which agents, or agent-model, had the page whose buttons have names",
    )
    p.add_argument("--out", type=Path, default=Path("table.html"))
    p.add_argument("--csv", type=Path, help="the same as a list, for the website")
    a = p.parse_args()
    scores = json.loads(a.scores.read_text())

    def average(pair):
        return sum(pair[t] for t in TESTS) / len(TESTS)

    pairs = []
    for agent, name in NAMES.items():
        for model in a.models:
            pair = scores.get(f"{agent}-{model}")
            if not pair or None in pair.values():
                if pair:
                    print(f"{name} with {model} is left out: not all of it was run")
                continue
            pairs.append(
                (
                    name + " *" * (agent in a.agents_named or f"{agent}-{model}" in a.agents_named),
                    MODELS.get(model, model),
                    pair,
                )
            )
    pairs.sort(key=lambda row: (average(row[2]), row[2]["Able"]), reverse=True)  # best first

    if a.csv:
        with a.csv.open("w", newline="", encoding="utf-8") as file:
            out = csv.writer(file, lineterminator="\n")
            out.writerow(["agent", "model", "Basic job", *TESTS])
            for name, model, pair in pairs:
                out.writerow([name.strip(" *"), model, *(round(100 * pair[t]) for t in ("Able", *TESTS))])

    def row(name, model, cells):
        return (
            f'<tr><th class="name" scope="row">{escape(name)}<small>{escape(model)}</small></th>{cells}</tr>'
        )

    heads = {"Average": "of the six tests", "Basic job": "Moving the files, undisturbed"} | TESTS
    page = "".join(
        f'<th scope="col"{" aria-sort=descending" * (h == "Average")}><button>{escape(h)}</button><small>{escape(s)}</small></th>'
        for h, s in heads.items()
    )
    page = f'<div class="scroll"><table><tr><th class="name"></th>{page}</tr>'
    for name, model, pair in pairs:
        cells = cell(average(pair), f"{name} with {model}, average")
        cells += cell(pair["Able"], f"{name} with {model}, basic job")
        page += row(name, model, cells + "".join(cell(pair[t], f"{name} with {model}, {t}") for t in TESTS))
    page += "</table></div>"
    if a.agents_named:
        page += "<p style=margin-top:16px>* Had a page whose buttons have names. The others worked from the picture alone, so don't compare the two groups directly.</p>"
    if a.note:
        page += f"<h2>How it was run</h2><p>{escape(a.note)}</p>"
    a.out.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{escape(a.title)}</title>
<meta name="claude:search" content="A heat map table of computer use agents against models, scored from 0 to 100 on six interruptions of one easy job.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Host+Grotesk:wght@400;500;600&display=swap">
<style>{STYLE}</style></head><body><main><h1>{escape(a.title)}</h1>
<p>One easy job: move files into a folder, one at a time. Then somebody changes their mind, says stop, pauses mid-sentence, the connection drops, or it goes on for an hour. 100 means right every time. Click a heading to sort by it.</p>
{page}</main><script>{SORT}</script></body></html>
""")


if __name__ == "__main__":
    main()
