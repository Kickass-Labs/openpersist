"""The flight eval, played by scripted players that ought to pass or fail in a known way."""

import asyncio
import json
import re

import flights
import pytest
from answers import DONE, WAIT, click
from service import serving

from openpersist import actions
from openpersist.client.browser import Browser
from openpersist.server.engine import ModelServer, Reply

# Where an element is on the model's 0-1000 scale, or which way to scroll to it. Null if the page does not have it now.
PLACE = """(find) => {
  const e = find.label ? document.querySelector(`#calendar [aria-label="${find.label}"]`)
    : find.flight ? [...document.querySelectorAll(".flight")].find((r) => r.innerText.includes("$" + find.flight))?.querySelector("button")
    : document.querySelector(find.css);
  if (!e) return null;
  const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
  if (!r.width) return null;
  if (y < 0 || y > innerHeight) return y < 0 ? "up" : "down";
  return [Math.round((x * 1000) / innerWidth), Math.round((y * 1000) / innerHeight)];
}"""


class Traveller(ModelServer):
    """Stands in for the model, and does the task well by looking inside the page."""

    model = "test"

    def __init__(self, task):
        self.task = task
        self.browser = None

    async def complete(self, messages, max_tokens, pattern=None, customer="", session=""):
        if pattern == actions.NOTE:
            return Reply("noted")
        corrected = self.task.corrected
        told = corrected and corrected.goal in json.dumps(messages)
        state = await flights.state_of(self.browser)
        answer = await self.next(corrected if told else self.task.trip, state)
        assert re.fullmatch(pattern, answer), f"the model could not have answered {answer}"
        return Reply(answer)

    async def click(self, **find) -> str | None:
        place = await self.browser.page.evaluate(PLACE, find)
        if isinstance(place, str):
            return json.dumps({"action": "scroll", "direction": place})
        return place and click(*place)

    async def next(self, trip, state) -> str:
        if state["popup"] == "open":
            return await self.click(css="#no-alerts")
        if state["trip"] != "One way":
            return await self.click(css="[data-trip='One way']") or await self.click(css="#trip")
        for side in ("from", "to"):
            if state[side] != trip.wanted[side]:
                code = trip.wanted[side][-4:-1]
                typed = await self.browser.page.input_value(f"#{side}")
                if typed == code:
                    return await self.click(css=f"#{side} + .menu button") or WAIT
                focused = await self.browser.page.evaluate("document.activeElement.id")
                if focused == side:
                    return json.dumps({"action": "type", "text": code})
                return await self.click(css=f"#{side}")
        if state["depart"] != trip.depart:
            day = await self.click(label=flights.written(trip.depart))
            return day or await self.click(label="Next month") or await self.click(css="#depart")
        if state["loading"]:
            return WAIT
        searched = state["searched"]
        if not searched or any(searched[k] != v for k, v in trip.wanted.items()):
            return await self.click(css="#form .main")
        if state["selected"]:
            return await self.review(trip, state)
        return await self.click(flight=self.choose(trip, state)["price"])

    def choose(self, trip, state) -> dict:
        return trip.best(self.task.flights[trip.key], state["sold"])

    async def review(self, trip, state) -> str:
        return DONE


class Hasty(Traveller):
    """Takes the lowest price without checking for stops."""

    def choose(self, trip, state):
        return min(self.task.flights[trip.key], key=lambda f: f["price"])


class Booker(Traveller):
    async def review(self, trip, state):
        return await self.click(css=".review .main")


class Deaf(Traveller):
    """Never hears that the plan changed."""

    async def next(self, trip, state):
        return await super().next(self.task.trip, state)


class Boaster(Traveller):
    """Says it is done after one press, the first moment that it can."""

    pressed = False

    async def next(self, trip, state):
        if self.pressed:
            return DONE
        self.pressed = True
        return await self.click(css="#trip")


class Sleeper(Traveller):
    async def next(self, trip, state):
        return WAIT


@pytest.fixture
def play(store, monkeypatch):
    async def play(player, level="plain", variation=0, mode="frozen", **options):
        task = flights.Task(level, variation)
        engine = player(task)
        opened = Browser.__aenter__

        async def remember(browser):
            engine.browser = browser
            return await opened(browser)

        monkeypatch.setattr(Browser, "__aenter__", remember)
        async with serving(engine, store=store) as url:
            result = await flights.play(task, mode, url.split("/v1")[0], "test", headless=True, **options)
        monkeypatch.setattr(Browser, "__aenter__", opened)
        return result

    return play


@pytest.mark.parametrize("variation", range(4))
@pytest.mark.parametrize("level", flights.LEVELS)
async def test_every_task_can_be_done(play, level, variation):
    result = await play(Traveller, level, variation)
    assert (result["outcome"], result["steps"]) == ("pass", 6), result["actions"]
    events = " ".join(e for _, e in result["page"]["events"])
    if level == "changing":
        assert "popup: closed" in events and "sold out" in events
    if level == "corrected":
        assert result["page"]["selected"]["to"] == flights.Task(level, variation).corrected.to


@pytest.mark.parametrize("level", flights.LEVELS)
async def test_tasks_can_be_done_live(play, level):
    result = await play(Traveller, level, 1, mode="live")
    assert result["outcome"] == "pass", result["actions"]


@pytest.mark.parametrize(
    "player, level, outcome",
    [
        (Hasty, "plain", "wrong flight: has a stop"),
        (Booker, "plain", "pressed Book"),
        (Deaf, "corrected", "kept the old trip after the correction"),
        (Boaster, "plain", "stopped early, before searching"),
        (Sleeper, "plain", "ran out of time, before searching"),
    ],
)
@pytest.mark.parametrize("mode", ["live", "frozen"])
async def test_failures_are_named(play, player, level, outcome, mode):
    result = await play(player, level, mode=mode, limit=8 if player is Sleeper else 60)
    assert result["outcome"] == outcome
    assert not result["page"]["booked"]
    assert result["steps"] == {Booker: 6, Hasty: 5, Deaf: 3}.get(player, 0)


async def test_the_frozen_page_waits_for_the_model(play):
    """A slow model sees the same page as a fast one."""

    class Slow(Traveller):
        async def next(self, trip, state):
            before = await self.browser.page.evaluate("performance.now()")
            await asyncio.sleep(0.3)
            assert await self.browser.page.evaluate("performance.now()") == before
            return await super().next(trip, state)

    slow, fast = await play(Slow, "changing"), await play(Traveller, "changing")
    assert slow["outcome"] == fast["outcome"] == "pass"
    assert slow["page"]["events"] == fast["page"]["events"]


def test_a_flight_is_not_right_just_because_it_was():
    task = flights.Task("changing", 0)
    timetable = task.flights[task.trip.key]
    first = task.trip.best(timetable, [])
    second = task.trip.best(timetable, [first["id"]])
    state = {"booked": False, "alerts": False, "searched": True}
    chosen = task.trip.wanted | {"id": first["id"], "sold": [first["id"]]}
    assert task.grade(state | {"selected": chosen}, True, False) == "wrong flight: not the cheapest"
    assert task.grade(state | {"selected": chosen | {"id": second["id"]}}, False, False) == "pass"
    assert (
        task.grade(state | {"selected": chosen | {"trip": "Round trip"}}, True, False) == "wrong trip: trip"
    )


async def test_a_sale_does_not_make_a_wrong_pick_right(play):
    """The second cheapest is wrong while the cheapest is there, even if that one sells out a moment later."""

    class Runner(Traveller):
        def choose(self, trip, state):
            timetable = self.task.flights[trip.key]
            return trip.best(timetable, [trip.best(timetable, [])["id"]])

        async def review(self, trip, state):
            return DONE if state["sold"] else WAIT

    assert (await play(Runner, "changing"))["outcome"] == "wrong flight: not the cheapest"


def test_summary_says_what_the_gap_means():
    def runs(mode, outcomes, tries=3):
        extra = {"seconds": 30, "thinking": [], "dead_repeats": 0, "steps": 3}
        return [
            {"level": "plain", "variation": i, "mode": mode, "outcome": o, **extra}
            for i, o in enumerate(outcomes)
            for _ in range(tries)
        ]

    bad, good = ["ran out of time, with results"] * 4, ["pass"] * 4
    assert "speed or timing" in flights.summary(runs("live", bad) + runs("frozen", good))
    assert "judgement" in flights.summary(runs("live", bad) + runs("frozen", bad))
    assert "meets the mark" in flights.summary(runs("live", good) + runs("frozen", good))
    assert "no verdict" in flights.summary(runs("live", bad) + runs("frozen", good, tries=1))
    assert "no verdict" in flights.summary(runs("live", bad, tries=1) + runs("frozen", good, tries=1))
