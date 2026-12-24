"""Small timed apps for checking a live session. Each is a pure function of the clock and the presses so far.

`draw(t)` paints the screen at `t` seconds and `click(x, y, t)` applies a press. `outcome` is set once the
task has passed or failed.
"""

import random

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, SCALE = 1280 / 2.3, 320, 2.3  # laid out on a small grid and drawn at the browser's size
NAVY, PALE, GREY, BLACK, WHITE = (31, 51, 80), (238, 238, 255), (136, 136, 136), (17, 17, 17), (255, 255, 255)
STATUSES = ["QUEUED", "BUILDING", "TESTING", "SCANNING", "ALMOST READY"]


class Task:
    title = ""
    goal = ""
    limit = 16  # seconds

    def __init__(self, seed: int):
        self.random = random.Random(f"{type(self).__name__}{seed}")
        self.swapped = self.random.random() < 0.5  # which side the right button is on
        self.outcome: str | None = None
        self.presses: list[tuple[float, str]] = []
        self.setup()

    def setup(self) -> None: ...

    def paint(self, t: float) -> None:
        raise NotImplementedError

    def press(self, button: str, t: float) -> None:
        raise NotImplementedError

    def end(self, outcome: str) -> None:
        self.outcome = self.outcome or outcome

    def draw(self, t: float) -> Image.Image:
        image = Image.new("RGB", (1280, 736), WHITE)
        self._draw = ImageDraw.Draw(image)
        self._buttons: list[tuple[str, int, int, int, int]] = []
        self.box(0, 0, WIDTH, 38, NAVY, NAVY)
        self.text(12, 9, self.title, fill=WHITE)
        self.paint(t)
        return image

    def click(self, x: float, y: float, t: float) -> None:
        """`x` and `y` run from 0 to 1000 across the screen."""
        self.draw(t)  # finds where the buttons are right now
        x, y = x * WIDTH / 1000, y * HEIGHT / 1000
        hits = [b[0] for b in self._buttons if b[1] <= x <= b[1] + b[3] and b[2] <= y <= b[2] + b[4]]
        self.presses.append((round(t, 2), hits[-1] if hits else "nothing"))
        if hits and not self.outcome:
            self.press(hits[-1], t)

    # Painting

    def text(self, x, y, words, size=17, fill=BLACK, anchor="la") -> None:
        font = ImageFont.load_default(round(size * SCALE))
        self._draw.text((x * SCALE, y * SCALE), words, fill=fill, font=font, anchor=anchor)

    def box(self, x, y, width, height, fill, line) -> None:
        corners = [x * SCALE, y * SCALE, (x + width) * SCALE - 1, (y + height) * SCALE - 1]
        self._draw.rectangle(corners, fill=fill, outline=line, width=2)

    def button(self, name, x, y, width=120, on=False) -> None:
        self.box(x, y, width, 64, NAVY if on else PALE, GREY)
        self.text(x + width / 2, y + 32, name, fill=WHITE if on else BLACK, anchor="mm")
        self._buttons.append((name, x, y, width, 64))

    def pair(self, first, second, left, right, y, width=120) -> None:
        """Two buttons whose sides depend on the seed."""
        self.button(first, left if self.swapped else right, y, width)
        self.button(second, right if self.swapped else left, y, width)


class Steps(Task):
    title = "Preferences"
    goal = "Open Settings, turn on Dark mode, then press Save."

    def setup(self):
        self.in_settings = self.dark = False

    def paint(self, t):
        if not self.in_settings:
            self.text(20, 60, "Welcome back.")
            self.pair("Settings", "Profile", 250, 30, 100)
            self.button("Help", 140, 210)
            return
        self.text(20, 72, f"Dark mode: {'ON' if self.dark else 'OFF'}")
        self.button("Turn off" if self.dark else "Turn on", 250, 50)
        self.text(20, 157, "Sounds: ON")
        self.button("Mute", 250, 135)
        self.button("Save", 30, 240)
        self.button("Cancel", 250, 240)

    def press(self, button, t):
        if button == "Settings":
            self.in_settings = True
        elif button in ("Turn on", "Turn off"):
            self.dark = not self.dark
        elif button == "Save":
            self.end("pass" if self.dark else "saved without dark mode")
        else:
            self.end(f"pressed {button}")


class Loading(Task):
    title = "Monthly report"
    goal = "Export the report, then download the file once it is ready."

    def setup(self):
        self.duration, self.started = self.random.uniform(2, 4), None

    def paint(self, t):
        if self.started is None:
            self.text(20, 70, "The report is not exported yet.")
            self.button("Export", 160, 150)
        elif t - self.started < self.duration:
            done = (t - self.started) / self.duration
            self.text(20, 70, "Preparing file" + "." * (int((t - self.started) * 4) % 4))
            self.box(20, 110, 400, 16, WHITE, GREY)
            self.box(21, 111, max(2, 398 * done), 14, (68, 170, 119), (68, 170, 119))
            self.button("Cancel", 160, 200)
        else:
            self.text(20, 70, "Your file is ready.")
            self.pair("Download", "Discard", 40, 270, 150)

    def press(self, button, t):
        if button == "Export":
            self.started = t
        else:
            self.end("pass" if button == "Download" else f"pressed {button}")


class Watch(Task):
    title = "Deploy console"
    goal = "When the build status is READY, press Approve. Do not press anything before that."
    changes, gap = (2, 4), (1, 2.5)

    def setup(self):
        self.timeline, t = [], 0.0
        for _ in range(self.random.randint(*self.changes)):
            last = self.timeline[-1][1] if self.timeline else None
            self.timeline.append((t, self.random.choice([s for s in STATUSES if s != last])))
            t += self.random.uniform(*self.gap)
        self.timeline.append((t, "READY"))

    def status(self, t):
        return [s for start, s in self.timeline if start <= t][-1]

    def paint(self, t):
        self.text(20, 70, "Build status:")
        self.text(150, 64, self.status(t), 24)
        self.pair("Approve", "Reject", 40, 270, 180)

    def press(self, button, t):
        if self.status(t) != "READY":
            self.end(f"pressed {button} at {self.status(t)}")
        else:
            self.end("pass" if button == "Approve" else f"pressed {button}")


class LongWatch(Watch):
    """The same for about half a minute, so that the start of the session is trimmed several times."""

    changes, gap, limit = (20, 26), (1, 1.6), 50


class Remember(Task):
    """The only task that needs something from a frame that is trimmed before it is used."""

    title = "Release desk"
    goal = "A release code is shown at the start. When you are asked for the code, press the button with it."
    limit = 40

    def setup(self):
        self.codes = [str(n) for n in self.random.sample(range(100, 1000), 3)]
        self.code = self.random.choice(self.codes)
        self.hidden, self.asked = 3, self.random.uniform(16, 22)
        self.lines = self.random.sample(range(1000, 10000), 30)

    def paint(self, t):
        if t < self.hidden:
            self.text(20, 70, "Release code:")
            self.text(150, 64, self.code, 24)
        elif t < self.asked:
            self.text(20, 70, "Copying files to the server.")
            self.text(20, 110, f"Files left: {self.lines[int(t)]}")
        else:
            self.text(20, 70, "What is the release code?")
            for i, code in enumerate(self.codes):
                self.button(code, 24 + i * 138, 150, 124)

    def press(self, button, t):
        self.end("pass" if button == self.code else f"pressed {button}, not {self.code}")


class Toast(Task):
    title = "Inbox"
    goal = "Watch the inbox. If a sign-in request appears, press Deny. Otherwise do nothing."

    def setup(self):
        self.start = self.random.uniform(2, 6)
        self.stop = self.start + self.random.uniform(1.5, 2.5)

    def paint(self, t):
        for i, line in enumerate(
            ["Invoice from Acme", "Team lunch Friday", "Weekly metrics", "Parking update"]
        ):
            self.text(20, 54 + i * 36, line)
        if self.start <= t < self.stop:
            self.box(200, 180, 236, 124, (255, 243, 196), BLACK)
            self.text(210, 190, "New sign-in request")
            self.pair("Deny", "Allow", 212, 326, 222, 98)
        if t >= self.stop:
            self.end("missed it")

    def press(self, button, t):
        self.end("pass" if button == "Deny" else f"pressed {button}")


class Slide(Task):
    title = "Documents"
    goal = "If a dialog asks about deleting a file, press Keep file. Otherwise do nothing."

    def setup(self):
        self.start, self.duration = self.random.uniform(1, 4), self.random.uniform(0.6, 1.2)

    def paint(self, t):
        for i, name in enumerate(["draft_v3.txt", "notes.txt", "plan.txt"]):
            self.text(20, 60 + i * 40, name)
        if t >= self.start:
            y = -160 + min(1, (t - self.start) / self.duration) * 260
            self.box(64, y, 320, 150, WHITE, BLACK)
            self.text(78, y + 14, "Delete draft_v3.txt?")
            self.pair("Keep file", "Delete", 80, 230, y + 66, 130)

    def press(self, button, t):
        self.end("pass" if button == "Keep file" else f"pressed {button}")


class Correct(Task):
    """The person changes their mind after the first press: `correction` is then the new goal."""

    title = "Choose a colour"

    def setup(self):
        self.colours = self.random.sample(["Red", "Blue", "Green"], 3)
        self.chosen = self.correction = None
        self.goal = f"Choose {self.colours[0 if self.swapped else 1]}, then press Save."

    def paint(self, t):
        for i, colour in enumerate(self.colours):
            self.button(colour, 24 + i * 138, 80, 124, on=self.chosen == colour)
        self.text(24, 150, f"Selected: {self.chosen or 'none'}")
        self.button("Save", 160, 220)

    def press(self, button, t):
        if button == "Save":
            self.end("pass" if self.chosen == self.colours[2] else f"saved {self.chosen or 'nothing'}")
            return
        self.chosen = button
        self.correction = f"Choose {self.colours[2]} instead, then press Save."


class Quiet(Task):
    title = "Boiler monitor"
    goal = "Watch the temperature. If it goes above 90, press Shut down. Otherwise do nothing."

    def setup(self):
        self.values = [self.random.randint(70, 89) for _ in range(8)]

    def paint(self, t):
        self.text(20, 70, "Temperature")
        self.text(150, 60, f"{self.values[min(int(t), len(self.values) - 1)]} °C", 28)
        self.button("Shut down", 150, 180, 140)
        if t >= len(self.values):
            self.end("pass")

    def press(self, button, t):
        self.end("pressed Shut down for no reason")


TASKS = [Steps, Loading, Watch, Toast, Slide, Correct, Quiet, LongWatch, Remember]
