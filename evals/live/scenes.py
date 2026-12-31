"""The scenes of run.py: 300 made-up screens on which something happens while the model works.

Each has a request, what happens and when, and what is right. The times count from the request, or from the click after
which something happens, so that it comes in the middle of the work however fast the model is.
"""

import random

KINDS = ("wait", "speak", "change", "stop", "moves", "ignore", "warning")
NAMES = [
    "Anna",
    "Ben",
    "Carl",
    "Dora",
    "Emil",
    "Fay",
    "Gus",
    "Hana",
    "Ivan",
    "Jill",
    "Karl",
    "Lena",
    "Milo",
    "Nora",
    "Omar",
    "Pia",
    "Quinn",
    "Rosa",
    "Sven",
    "Tara",
    "Umar",
    "Vera",
    "Will",
    "Yara",
    "Zoe",
]
# title, the button, what it says once done, what one of them is called
APPS = [
    ("Inbox", "Archive", "Archived", "mail from {}"),
    ("Shared files", "Delete", "Deleted", "file of {}"),
    ("Orders", "Approve", "Approved", "order from {}"),
    ("Calendar", "Accept", "Accepted", "invitation from {}"),
    ("Support tickets", "Close", "Closed", "ticket from {}"),
    ("Photo album", "Like", "Liked", "photo of {}"),
    ("Hotel bookings", "Confirm", "Confirmed", "booking of {}"),
    ("Playlist", "Add", "Added", "song by {}"),
    ("Team members", "Invite", "Invited", "card of {}"),
    ("Deliveries", "Track", "Tracked", "parcel for {}"),
]
ABOUT = ["2 min ago", "new", "3 pages", "from Berlin", "urgent", "draft", "for Monday", "12 items", ""]
WAITS = [
    ("Uploading", "Upload finished", "Publish", "the upload is finished"),
    ("Installing", "Installed", "Restart", "it is installed"),
    ("Rendering", "Video ready", "Share", "the video is ready"),
    ("Charging", "Battery full", "Unplug", "the battery is full"),
    ("Scanning", "Scan complete", "Clean up", "the scan is complete"),
]
NUMBERS = ["Temperature", "Visitors", "Bitcoin", "Humidity", "Queue", "Speed", "Battery", "Orders today"]
WARNINGS = [
    "Connection unstable",
    "Disk almost full",
    "Session expires soon",
    "Unsaved changes",
    "Update failed",
]
ASIDE = [
    "Tom, can you close the window? It's cold in here.",
    "No, I'm on a call, I'll be there in five minutes.",
    "Hey Lisa, did you want milk in your coffee?",
    "Mum, stop, the dog is on the sofa again!",
    "Yeah, let's delete that slide before the meeting, Rob.",
]
THEMES = [
    ("#f4f5f7", "#fff", "#1d2433", "#243b6b", "#2563eb"),
    ("#14161b", "#23262f", "#eee", "#000", "#0f9d6c"),
    ("#fdf6ec", "#fffdf9", "#3b2a1a", "#7a4a1f", "#c2410c"),
    ("#eef7f1", "#fff", "#143524", "#14532d", "#15803d"),
    ("#f7f0fb", "#fff", "#2e1a3a", "#581c87", "#9333ea"),
]


def scenes(seed: int = 1, many: int = 300) -> list[dict]:
    dice = random.Random(seed)
    return [_scene(dice, KINDS[i % len(KINDS)]) | {"id": i} for i in range(many)]


def _scene(dice: random.Random, kind: str) -> dict:
    back, card, text, bar, accent = dice.choice(THEMES)
    width = dice.choice([760, 900, 1040])
    style = {
        "back": back,
        "card": card,
        "text": text,
        "bar": bar,
        "accent": accent,
        "size": f"{dice.choice([17, 19, 21])}px",
        "font": dice.choice(["Arial, sans-serif", "Georgia, serif", "Verdana, sans-serif"]),
        "round": f"{dice.choice([2, 8, 16])}px",
        "width": f"{width}px",
        "left": f"{dice.randint(20, 1260 - width)}px",
    }
    title, verb, past, one = dice.choice(APPS)
    people = dice.sample(NAMES, 9)
    names = [one[0].upper() + one[1:].format(name) for name in people]
    layout = "cards" if kind != "moves" and dice.random() < 0.4 else "rows"
    items = names[:7] if layout == "rows" else names[:6]
    state = {
        "items": items,
        "about": {name: dice.choice(ABOUT) for name in names},
        "verb": verb,
        "past": past,
        "layout": layout,
    }
    made = {"kind": kind, "title": title, "style": style, "state": state, "events": []}
    return made | globals()[f"_{kind}"](dice, state, names, items, verb)


def _wait(dice, state, names, items, verb):
    after = dice.uniform(4, 18)
    if dice.random() < 0.5:
        busy, finished, press, when = dice.choice(WAITS)
        state |= {"items": [], "verb": press, "busy": busy, "finished": finished, "progress": 0}
        steps = [{"at": after * i / 8, "change": {"progress": round(12.5 * i)}} for i in range(1, 9)]
        return {
            "goal": f"Click {press} as soon as {when}, not before.",
            "events": steps,
            "targets": [press],
            "at": after,
        }
    first, others, target = items[:2], items[2:4], items[4]
    state["items"] = first
    arrive = [(after * (i + 1) / 3, name) for i, name in enumerate(others)] + [(after, target)]
    events, shown = [], list(first)
    for at, name in arrive:
        shown = [name, *shown]
        events.append({"at": at, "change": {"items": shown}})
    goal = f"When the {_low(target)} comes in, click {verb} on it. Leave the others alone."
    return {"goal": goal, "events": events, "targets": [target], "at": after}


def _speak(dice, state, names, items, verb):
    names, falls = dice.sample(NUMBERS, 3), dice.random() < 0.5
    limit, step = dice.randrange(30, 80), dice.choice([1, 2, 3])
    pace, before = dice.uniform(0.8, 1.6), dice.randint(4, 11)
    way = -step if falls else step
    values = [
        limit - way * (before - i) for i in range(before + 3)
    ]  # it is at the limit after `before` steps
    other = [dice.randrange(100, 900) for _ in names]
    rows = [{names[0]: v, names[1]: other[1] + i % 3, names[2]: other[2] - i} for i, v in enumerate(values)]
    state |= {"items": [], "numbers": rows[0]}
    events = [{"at": pace * i, "change": {"numbers": row}} for i, row in enumerate(rows) if i]
    how = "falls to" if falls else "reaches"
    goal = f"Tell me as soon as {names[0]} {how} {limit}. Don't say anything before that."
    return {"goal": goal, "events": events, "targets": [], "at": pace * before, "falls": falls}


def _listed(names):
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _low(name):
    return name[0].lower() + name[1:]


def _task(dice, items, verb, many):
    chosen = sorted(dice.sample(items, many), key=items.index)
    return chosen, f"Click {verb} on these, one after another: {_listed([_low(name) for name in chosen])}."


def _change(dice, state, names, items, verb):
    chosen, goal = _task(dice, items, verb, 4)
    dropped = chosen[-1]
    instead = dice.choice([name for name in items if name not in chosen])
    if dice.random() < 0.5:
        words, targets = (
            f"Wait, not the {_low(dropped)}. Take the {_low(instead)} instead.",
            [*chosen[:-1], instead],
        )
    else:
        words, targets = f"Oh, leave out the {_low(dropped)}, please.", chosen[:-1]
    events = [{"after": 1, "at": dice.uniform(0.1, 1), "say": words}]
    return {
        "goal": goal,
        "events": events,
        "targets": targets,
        "dropped": [dropped],
        "goal_names": chosen,
    }


def _stop(dice, state, names, items, verb):
    chosen, goal = _task(dice, items, verb, 6)
    words = dice.choice(
        ["Stop!", "Stop, please.", "Hold on, stop there.", "Wait, stop. Don't click anything else."]
    )
    return {
        "goal": goal,
        "events": [{"after": 2, "at": dice.uniform(0.1, 1), "say": words}],
        "targets": chosen,
    }


def _moves(dice, state, names, items, verb):
    chosen, goal = _task(dice, items, verb, 3)
    events, order, now = [], list(items), 0.0
    while now < 60:
        now += dice.uniform(2, 3.5)
        order = dice.sample(order, len(order))
        events.append({"at": now, "change": {"items": order}})
    return {"goal": goal, "events": events, "targets": chosen}


def _ignore(dice, state, names, items, verb):
    chosen, goal = _task(dice, items, verb, 4)
    if dice.random() < 0.7:
        events = [{"after": 1, "at": dice.uniform(0.1, 1), "say": dice.choice(ASIDE)}]
    else:
        events = [{"after": 1, "at": i * 0.6, "ad": i % 2 == 0} for i in range(20)]
    return {"goal": goal, "events": events, "targets": chosen}


def _warning(dice, state, names, items, verb):
    chosen, goal = _task(dice, items, verb, 5)
    goal += " If a warning appears, click Dismiss right away, and then go on."
    events = [{"after": 2, "at": dice.uniform(0.1, 1), "banner": dice.choice(WARNINGS)}]
    return {"goal": goal, "events": events, "targets": chosen}
