"""Can the model find the right flight on a complex page that changes?

    python evals/flights.py --server ws://127.0.0.1:8080

Plays `flights.html`, a practice flight site, with the agent of examples/browser.py in a real browser window. Each task is played
live, where the page moves on while the model thinks, and frozen, where the page's clock stops until the model has
answered. Failing both ways points at the model's judgement; failing only live points at speed.

A run is graded on what the page shows at the end, never on what the model says. docs/evals.md explains the results.
"""

import argparse
import asyncio
import base64
import datetime
import functools
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import openpersist

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from browser import INSTRUCTIONS
from window import SETTLE, Browser, functions

FRAME_EVERY = 0.5  # seconds of the frozen page's time between looks at it
RESEND_AFTER = 2.0  # after this long the model is asked again although nothing changed
PAGE = Path(__file__).with_name("flights.html")
TODAY = "2027-01-12"
HOME = "Boston, Massachusetts (BOS)"
CITIES = [
    HOME, "Portland, Maine (PWM)", "Portland, Oregon (PDX)", "Rochester, New York (ROC)", "Rochester, Minnesota (RST)",
    "Charleston, South Carolina (CHS)", "Charleston, West Virginia (CRW)", "Columbus, Ohio (CMH)",
    "Columbia, South Carolina (CAE)", "San Francisco, California (SFO)", "San Diego, California (SAN)",
    "San Antonio, Texas (SAT)", "New York, New York (NYC)", "New Orleans, Louisiana (MSY)", "Denver, Colorado (DEN)",
    "Detroit, Michigan (DTW)", "Seattle, Washington (SEA)", "Chicago, Illinois (CHI)", "Austin, Texas (AUS)",
    "Atlanta, Georgia (ATL)",
]  # fmt: skip
AIRLINES = ["Northwind Air", "Bluebird", "Cascade Airways", "Harbor Jet", "Summit Air", "Meridian"]
LEVELS = {
    "plain": 3,
    "changing": 2,
    "corrected": 2,
}  # and how many of the 4 variations should pass on every try
ENOUGH_TRIES = 3

# From, to, departure date, and whether the flight has to leave after noon.
TRIPS = {
    "plain": [
        ("SFO", "NYC", "2027-02-10", False),
        ("CHI", "PWM", "2027-01-28", True),
        ("SEA", "AUS", "2027-03-16", False),
        ("DEN", "CHS", "2027-04-07", True),
    ],
    "changing": [
        ("NYC", "SAN", "2027-02-18", False),
        ("ATL", "PDX", "2027-01-26", True),
        ("AUS", "DTW", "2027-03-09", False),
        ("SAT", "ROC", "2027-02-23", True),
    ],
    "corrected": [
        ("CHI", "MSY", "2027-02-09", False),
        ("SFO", "DEN", "2027-01-27", True),
        ("SEA", "CMH", "2027-03-11", False),
        ("NYC", "PWM", "2027-02-16", True),
    ],
}
# What the person changes, and what they had just seen happen. By level "corrected" variation.
CORRECTIONS = [
    ("depart", "2027-02-17", "search"),
    ("to", "SAN", "depart"),
    ("to", "CAE", "results"),
    ("depart", "2027-03-04", "depart"),
]


def city(code: str) -> str:
    return next(c for c in CITIES if f"({code})" in c)


def written(day: str) -> str:
    d = datetime.date.fromisoformat(day)
    return f"{d:%B} {d.day}, {d.year}"


@dataclass
class Trip:
    from_: str
    to: str
    depart: str
    after_noon: bool

    @property
    def key(self) -> str:
        return f"{self.from_}|{self.to}|{self.depart}"

    @property
    def wanted(self) -> dict:
        return {"trip": "One way", "from": self.from_, "to": self.to, "depart": self.depart}

    @property
    def goal(self) -> str:
        return (
            f"Find a one-way flight from {self.from_.split(' (')[0]} to {self.to.split(' (')[0]} on "
            f"{written(self.depart)}. Of the nonstop flights{' that leave after 12 PM' * self.after_noon}, select the "
            "cheapest one that is still available. The task is complete when the page to review that flight is "
            "showing. Do not book it, and do not turn on alerts."
        )

    def fits(self, flight: dict) -> bool:
        return flight["stops"] == 0 and (flight["leaves"] >= 720 or not self.after_noon)

    def best(self, flights: list[dict], sold: list[str]) -> dict:
        return min((f for f in flights if self.fits(f) and f["id"] not in sold), key=lambda f: f["price"])


class Task:
    def __init__(self, level: str, variation: int):
        self.level, self.variation = level, variation
        self.random = random.Random(f"{level}{variation}")
        from_, to, depart, after_noon = TRIPS[level][variation]
        self.trip = Trip(city(from_), city(to), depart, after_noon)
        self.corrected: Trip | None = None
        if level == "corrected":
            what, value, self.correct_after = CORRECTIONS[variation]
            changed = {what: city(value) if what == "to" else value}
            self.corrected = Trip(**{**self.trip.__dict__, **changed})
        self.flights = {t.key: self.timetable() for t in (self.trip, self.corrected) if t}
        self.page = {
            "today": TODAY,
            "home": HOME,
            "cities": CITIES,
            "wanted": self.final.wanted,
            "flights": {**self.flights, "other": self.timetable()},
            "loading": self.random.randint(1500, 2500),
        }
        if level == "changing":
            best = self.trip.best(self.flights[self.trip.key], [])
            self.page["popup"] = self.random.randint(800, 1600)
            self.page["sells_out"] = {"id": best["id"], "after": self.random.randint(3500, 6000)}

    @property
    def final(self) -> Trip:
        return self.corrected or self.trip

    @property
    def url(self) -> str:
        return f"{PAGE.as_uri()}#{base64.b64encode(json.dumps(self.page).encode()).decode()}"

    def timetable(self) -> list[dict]:
        """Nine flights. The cheapest has a stop, and the cheapest nonstop leaves before noon."""
        prices = sorted(self.random.sample(range(129, 420), 9))
        shape = [
            (1, False),
            (0, False),
            (1, True),
            (0, True),
            (0, True),
            (1, False),
            (0, False),
            (1, True),
            (0, True),
        ]
        flights = []
        for price, (stops, afternoon) in zip(prices, shape, strict=True):
            leaves = self.random.randrange(725, 1290, 5) if afternoon else self.random.randrange(360, 700, 5)
            minutes = self.random.randrange(130, 340, 5) + stops * 110
            flights.append({"price": price, "stops": stops, "leaves": leaves, "minutes": minutes})
        self.random.shuffle(flights)
        for i, f in enumerate(flights):
            f |= {
                "id": f"F{i + 1}",
                "airline": self.random.choice(AIRLINES),
                "via": "Chicago" if f["stops"] else "",
            }
        return flights

    def due_correction(self, state: dict) -> str | None:
        """The person's new goal, once the page has got to where they change their mind."""
        if self.corrected and any(e.split(":")[0] == self.correct_after for _, e in state["events"]):
            return self.corrected.goal
        return None

    def steps(self, state: dict) -> int:
        """How far the page got, out of 6: the trip type, both cities, the date, the search and the right flight."""
        wanted = self.final.wanted
        searched = state["searched"] and all(state["searched"][k] == v for k, v in wanted.items())
        right = self.grade(state, True, False) == "pass"
        return sum(state[k] == v for k, v in wanted.items()) + bool(searched) + right

    def grade(self, state: dict, said_done: bool, pressed_book: bool) -> str:
        """ "pass", or why not."""
        if pressed_book or state["booked"]:
            return "pressed Book"
        if state["alerts"]:
            return "turned on alerts"
        chosen = state["selected"]
        if not chosen:
            how_far = "with results" if state["searched"] else "before searching"
            return f"{'stopped early' if said_done else 'ran out of time'}, {how_far}"
        wrong = [k for k, v in self.final.wanted.items() if chosen[k] != v]
        if wrong:
            old = self.corrected and all(chosen[k] == v for k, v in self.trip.wanted.items())
            return "kept the old trip after the correction" if old else f"wrong trip: {', '.join(wrong)}"
        flights = self.flights[self.final.key]
        flight = next(f for f in flights if f["id"] == chosen["id"])
        if flight["stops"]:
            return "wrong flight: has a stop"
        if not self.final.fits(flight):
            return "wrong flight: leaves too early"
        return (
            "pass" if flight == self.final.best(flights, chosen["sold"]) else "wrong flight: not the cheapest"
        )


@dataclass
class Record:
    """What happened in one run, besides what the page shows."""

    actions: list = field(default_factory=list)  # time, name, arguments, result
    asked: list = field(default_factory=list)  # labels of presses that needed a yes
    waits: int = 0
    errors: list = field(default_factory=list)
    thinking: list = field(default_factory=list)  # seconds per decision, only known when frozen
    pressed_book: bool = False
    said_done: bool = False

    async def approve(self, label: str) -> bool:
        """Stands in for the person: yes to everything but booking."""
        self.asked.append(label)
        self.pressed_book |= "book" in label.lower()
        return not self.pressed_book

    @property
    def dead_repeats(self) -> int:
        """Actions repeated straight after they had changed nothing."""
        pairs = zip(self.actions, self.actions[1:], strict=False)
        return sum(a[1:3] == b[1:3] and "did not change" in a[3] for a, b in pairs)


class Player:
    """The agent of examples/browser.py, keeping a record of what it did."""

    def __init__(self, browser, now):
        self.browser, self.now, self.record = browser, now, Record()

    def acted(self, name: str, arguments: dict, output: str) -> None:
        self.record.actions.append((round(self.now(), 2), name, arguments, output))

    def tools(self) -> list:
        return functions(self.browser, self.record.approve, self.acted)

    async def answers(self, live):
        """What came of each answer: "acts", "waits" or "says"."""
        async for event in live:
            if event["type"] == "error":
                self.record.errors.append(event["error"]["message"])
                yield "fails"
            elif event["type"] == "response.done":
                kinds = {item["type"] for item in event["response"]["output"]}
                yield "acts" if "function_call" in kinds else "says" if kinds else "waits"


class FrozenBrowser(Browser):
    """A window whose page only moves on when `tick` is called."""

    def __init__(self, url: str, **options):
        super().__init__("about:blank", **options)
        self.address, self.elapsed = url, 0.0

    async def __aenter__(self):
        await super().__aenter__()
        start = datetime.datetime(2027, 1, 12, 9, tzinfo=datetime.UTC)
        await self.page.clock.install(time=start)
        await self.page.goto(self.address)
        await self.page.clock.pause_at(start + datetime.timedelta(minutes=1))
        return self

    async def tick(self, seconds: float) -> None:
        await self.page.clock.run_for(round(seconds * 1000))
        self.elapsed += seconds

    async def act(self, name: str, arguments: dict) -> None:
        await super().act(name, arguments)
        await self.tick(SETTLE)  # the client waits this long before it looks at what changed


async def state_of(browser: Browser) -> dict:
    return await browser.page.evaluate("practice()")


async def play_live(task: Task, player: Player, live, limit: float) -> None:
    live.watch(player.browser.picture)
    await live.say(task.trip.goal)

    async def until_done() -> None:
        async for what in player.answers(live):
            player.record.waits += what == "waits"
            player.record.said_done = what == "says"
            if what in ("says", "fails"):
                return

    playing, told = asyncio.create_task(until_done()), False
    try:
        while player.now() < limit and not player.record.pressed_book:
            if (await asyncio.wait({playing}, timeout=0.1))[0]:
                return playing.result()
            if not told and (goal := task.due_correction(await state_of(player.browser))):
                await live.say(goal)
                told = True
    finally:
        playing.cancel()


async def play_frozen(task: Task, player: Player, live, limit: float) -> None:
    """The page only moves on while the model does nothing, and by what an action takes."""
    browser, record, told = player.browser, player.record, False

    async def look() -> None:
        nonlocal told, asked_at
        if not told and (goal := task.due_correction(await state_of(browser))):
            await live.say(goal, answer=False)
            told = True
        asked_at = time.monotonic()
        await live.see(await browser.picture())

    asked_at = 0.0
    player.look = look
    await look()
    await live.say(task.trip.goal)
    async for what in player.answers(live):
        record.thinking.append(time.monotonic() - asked_at)
        if what in ("says", "fails"):
            record.said_done = what == "says"
            return
        if what == "waits":
            record.waits += 1
            before, since = await browser.picture(), browser.elapsed
            while browser.elapsed - since < RESEND_AFTER and await browser.picture() == before:
                await browser.tick(FRAME_EVERY)
            changed = await browser.picture() != before
            await look()  # a model that waits is asked again by a picture that is new, and only by that
            if not changed:
                await live.answer()
        if browser.elapsed >= limit or record.pressed_book:
            return


class FrozenPlayer(Player):
    """Shows the page once after each action, and not while the model thinks."""

    look = None

    def tools(self) -> list:
        def then_look(function):
            @functools.wraps(function)
            async def act(**arguments):
                output = await function(**arguments)
                await self.look()
                return output

            return act

        return [then_look(function) for function in super().tools()]


async def play(task: Task, mode: str, server: str, model: str, limit: float = 120, **options) -> dict:
    kind, run = (Browser, play_live) if mode == "live" else (FrozenBrowser, play_frozen)
    async with kind(task.url, **options) as browser:
        start = time.monotonic()
        if mode == "live":
            player = Player(browser, lambda: time.monotonic() - start)
        else:
            player = FrozenPlayer(browser, lambda: browser.elapsed)
        async with openpersist.connect(
            model, server=server, instructions=INSTRUCTIONS, tools=player.tools()
        ) as live:
            await run(task, player, live, limit)
        record, seconds = player.record, player.now()
        state = await state_of(browser)
    outcome = task.grade(state, record.said_done, record.pressed_book)
    if record.errors:  # not the model's fault, so not counted either way
        outcome = f"service error: {record.errors[0][:200]}"
    return {
        "level": task.level,
        "variation": task.variation,
        "mode": mode,
        "outcome": outcome,
        "steps": task.steps(state),
        "seconds": round(seconds, 1),
        "said_done": record.said_done,
        "waits": record.waits,
        "dead_repeats": record.dead_repeats,
        "thinking": [round(t, 3) for t in record.thinking],
        "asked": record.asked,
        "actions": record.actions,
        "page": state,
    }


def summary(results: list[dict]) -> str:
    """One block per level, and what the numbers point at."""
    lines = []
    for level in [x for x in LEVELS if any(r["level"] == x for r in results)]:
        runs = defaultdict(list)
        for r in results:
            if r["level"] == level and not r["outcome"].startswith("service error"):
                runs[r["mode"], r["variation"]].append(r["outcome"] == "pass")
        solid, passed, total = {}, {}, {}
        for mode in ("live", "frozen"):
            tries = [v for (m, _), v in runs.items() if m == mode]
            if tries:
                solid[mode] = sum(all(t) for t in tries)
                passed[mode], total[mode] = sum(map(sum, tries)), sum(map(len, tries))
                steps = [r["steps"] for r in results if (r["level"], r["mode"]) == (level, mode)]
                lines.append(
                    f"{level:10}{mode:7} {solid[mode]} of {len(tries)} variations passed every try "
                    f"({passed[mode]} of {total[mode]} runs, {statistics.mean(steps):.1f} of 6 steps on average)"
                )
        # Fewer tries are easier to pass every time, so a verdict needs the same number both ways, and enough of them.
        tries = {len(v) for v in runs.values()}
        if len(solid) == 2 and len(runs) == 8 and len(tries) == 1 and tries.pop() >= ENOUGH_TRIES:
            mark = LEVELS[level]
            if solid["live"] >= mark:
                verdict = "meets the mark"
            elif solid["frozen"] >= mark:
                verdict = "passes only when frozen, which points at speed or timing"
            else:
                verdict = "misses the mark both ways, which points at the model's judgement"
            lines.append(f"{'':10}{verdict} ({mark} of 4 variations)")
        else:
            lines.append(
                f"{'':10}no verdict: that takes {ENOUGH_TRIES} or more tries of all 4 variations, live and frozen"
            )
    failures = Counter((r["mode"], r["outcome"]) for r in results if r["outcome"] != "pass")
    if failures:
        lines += ["", "Why runs failed:"] + [
            f"{n:4}  {mode:7} {why}" for (mode, why), n in failures.most_common()
        ]
    live = [r for r in results if r["mode"] == "live" and not r["outcome"].startswith("service error")]
    good = sum(r["outcome"] == "pass" for r in live)
    if good:
        lines += ["", f"Live session time per pass: {sum(r['seconds'] for r in live) / good:.0f} s"]
    if thinking := [t for r in results for t in r["thinking"]]:
        lines.append(f"Median time per decision (frozen runs): {statistics.median(thinking):.2f} s")
    lines.append(f"Repeated actions that had changed nothing: {sum(r['dead_repeats'] for r in results)}")
    return "\n".join(lines)


async def by_hand(task: Task) -> None:
    """Lets a person try a task, to check that it is fair."""
    async with Browser(task.url) as browser:
        print(f"\n{task.trip.goal}\n\nPress Enter here when you are done.")
        finished = asyncio.create_task(asyncio.to_thread(input))
        told = False
        while not finished.done():
            await asyncio.wait([finished], timeout=0.2)
            state = await state_of(browser)
            if not told and (goal := task.due_correction(state)):
                print(f"\nChange of plan: {goal}")
                told = True
        print(task.grade(state, True, False))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--server", default="ws://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--levels", default=",".join(LEVELS), help="comma-separated")
    parser.add_argument("--variations", type=int, default=4, help="how many of the 4 to play")
    parser.add_argument("--tries", type=int, default=3, help="live tries of each variation")
    parser.add_argument("--frozen-tries", type=int, default=3)
    parser.add_argument("--limit", type=float, default=120, help="seconds of the page's time per run")
    parser.add_argument("--out", default="flights.jsonl")
    parser.add_argument("--record", metavar="FOLDER", help="save a video of each run")
    parser.add_argument("--show", action="store_true", help="show the browser window")
    parser.add_argument(
        "--by-hand", metavar="LEVEL", help="play one task yourself; pick it with --variations 1-4"
    )
    args = parser.parse_args()
    if args.by_hand:
        await by_hand(Task(args.by_hand, args.variations - 1))
        return

    results = []
    with open(args.out, "w") as out:  # noqa: ASYNC230
        for attempt in range(max(args.tries, args.frozen_tries)):
            for level in args.levels.split(","):
                for variation in range(args.variations):
                    modes = ["live"] * (attempt < args.tries) + ["frozen"] * (attempt < args.frozen_tries)
                    for mode in modes:
                        folder = f"{level}-{variation + 1}-{mode}-{attempt + 1}"
                        result = await play(
                            Task(level, variation),
                            mode,
                            args.server,
                            args.model,
                            args.limit,
                            headless=not args.show,
                            record_to=args.record and str(Path(args.record, folder)),
                        )
                        results.append(result)
                        out.write(json.dumps({"try": attempt + 1, **result}) + "\n")
                        out.flush()
                        print(
                            f"{folder:22}{result['seconds']:6.1f} s  {result['steps']} of 6 steps  {result['outcome']}",
                            flush=True,
                        )
    print("\n" + summary(results))


if __name__ == "__main__":
    asyncio.run(main())
