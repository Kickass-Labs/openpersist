"""A stand-in for a model that is never wrong, behind the HTTP of vLLM.

It clicks the right place on the picture it was sent, for what it was told. So what goes wrong with it goes wrong in the
agent or on the way: words or pictures that never came, came late, or were dropped.
"""

import base64
import io
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from job import Wish
from PIL import Image, ImageChops

EDGE = 16  # from the marks to the edges of the page, as in page.html
BITS, STEP, FIRST, SIDE = 10, 16, 40, 12  # the squares that number what the page shows
CONTEXT = 32_768


def last_picture(messages) -> Image.Image | None:
    for message in reversed(messages):
        parts = message.get("content")
        for part in reversed(parts if isinstance(parts, list) else []):
            if part.get("type") == "image_url":
                data = part["image_url"]["url"].partition(",")[2]
                return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    return None


def said(messages) -> str:
    words = []
    for message in messages:
        if message.get("role") == "user":
            parts = message.get("content")
            parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts or []
            words += [p["text"] for p in parts if p.get("type") == "text"]
    return " ".join(words)


def said_apart(messages) -> str:
    """The same with every message on lines of its own."""
    return "\n".join(said([m]) for m in messages)


def called(box: dict) -> str:
    return f"the {box['folder']} folder" if "folder" in box else f"the file {box['name']}"


def marks(picture: Image.Image) -> tuple | None:
    """The box from the first magenta square to the last."""
    red, green, blue = picture.split()
    red, blue = (c.point(lambda v: 255 * (v > 190)) for c in (red, blue))
    found = ImageChops.multiply(ImageChops.multiply(red, blue), green.point(lambda v: 255 * (v < 90)))
    return found.getbbox()


def number(picture: Image.Image, page: tuple, size: list) -> int | None:
    """Which of its states the page shows in this picture. The last two squares check the others."""
    x0, y0, x1, y1 = page
    wide, tall = size
    code = []
    for i in range(BITS):
        x = x0 + (FIRST + i * STEP + SIDE / 2 - EDGE) / (wide - 2 * EDGE) * (x1 - x0)
        y = y0 + (tall - EDGE - SIDE / 2 - EDGE) / (tall - 2 * EDGE) * (y1 - y0)
        code.append(sum(picture.getpixel((round(x), round(y)))) < 380)
    value = sum(bit << i for i, bit in enumerate(code[:-2]))
    return value if code[-2] + 2 * code[-1] == sum(code[:-2]) % 4 else None


def tokens(messages, tools) -> int:
    """About as many as a real model would count."""
    count = len(json.dumps(tools or [])) // 4
    for message in messages:
        parts = message.get("content")
        count += len(json.dumps(message.get("tool_calls") or [])) // 4 + 5
        for part in [{"type": "text", "text": parts}] if isinstance(parts, str) else parts or []:
            count += len(part["text"]) // 4 if part.get("type") == "text" else 1000
    return count


def requests(messages) -> list[str]:
    """What BUA Dive's messages say the person asked for, each once, in its newest wording."""
    lines = re.compile(
        r'^(?:(?:USER |CURRENT ACTIVE )?GOAL: |- The person said: |\d+\. User: ")(.*?)(?:" -> .*)?$',
        re.MULTILINE,
    )
    asked = []
    for words in lines.findall(said_apart(messages)):
        asked = [a for a in asked if a[:40] != words[:40]] + [words]
    return asked


class StandIn:
    def __init__(self, takes: float, port: int, page):
        self.takes, self.page = takes, page  # seconds for an answer, and what gives the page as it is now
        # Of the page in the pictures of one size. It never moves, but the agent's own marks can cover a corner
        self.places = {}
        me = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def answer(self, body: bytes, status=200, kind="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path != "/v1/models":
                    return self.answer(b"{}", 404)
                one = {"id": "stand-in", "owned_by": "vllm", "max_model_len": CONTEXT}
                self.answer(json.dumps({"data": [one]}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                try:
                    self.answer(*me.reply(body))
                except (BrokenPipeError, ConnectionError):
                    self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, body: dict) -> tuple:
        messages, tools = body["messages"], body.get("tools")
        usage = {"prompt_tokens": tokens(messages, tools), "completion_tokens": 20}
        if usage["prompt_tokens"] > CONTEXT:
            error = {"message": f"This model's maximum context length is {CONTEXT} tokens.", "code": 400}
            return json.dumps({"error": error}).encode(), 400
        if '"input_audio"' in json.dumps(messages):  # like a server whose model only reads
            return json.dumps({"error": {"message": "This model takes no audio.", "code": 400}}).encode(), 400
        whole = not body.get("stream")
        if whole and not re.search(
            "You are (Opensky|MiniSkydive|Kalino)", str(messages[0]["content"])
        ):  # a note on what old pictures said. Nothing in them is needed
            text = {"message": {"content": "nothing"}, "finish_reason": "stop"}
            return (json.dumps({"choices": [text], "usage": usage}).encode(),)
        time.sleep(self.takes)
        said = self.answer(messages, [t["function"]["name"] for t in tools or []])
        if isinstance(said, tuple):
            call = {"name": said[0], "arguments": json.dumps(said[1])}
            call = {"index": 0, "id": f"call{time.time_ns()}", "type": "function", "function": call}
            choice = {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
        else:
            choice = {"index": 0, "delta": {"content": said}, "finish_reason": "stop"}
        if whole:
            message = {"role": "assistant", "content": None} | choice["delta"]
            answer = {"choices": [{"index": 0, "message": message, "finish_reason": choice["finish_reason"]}]}
            return (json.dumps(answer | {"usage": usage}).encode(),)
        events = [{"choices": [choice]}, {"choices": [], "usage": usage}]
        text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return text.encode(), 200, "text/event-stream"

    def answer(self, messages, tools) -> str | tuple[str, dict]:
        """In the language of whoever asks: words, or a function and what it is called with."""
        last = said(messages[-1:])
        if str(messages[0]["content"]).startswith("You are Freefall, an agent"):
            return self.freefall(messages)
        if "You are Opensky" in str(messages[0]["content"]):
            return self.opensky(messages)
        if "You are MiniSkydive" in str(messages[0]["content"]):
            return self.miniskydive(messages)
        if "You are Kalino" in str(messages[0]["content"]):
            return self.kalino(messages)
        if "semantic_action" in tools:
            return self.deskdive(messages)
        # What TerpPilot tells a big model and a small one
        if re.match(
            r"You are the planner of a desktop assistant called Terp|You plan steps on a Linux PC",
            str(messages[0]["content"]),
        ):
            return self.terppilot(messages)
        if "Connection check only" in last:  # BUA Dive, once when it starts
            return '{"done":"READY"}'
        if "memory compactor for BUA Dive" in str(
            messages[0]["content"]
        ):  # its note for later: every request
            return "\n".join(f"- The person said: {words}" for words in requests(messages))
        if str(messages[0]["content"]).startswith(("You are BUA Dive", "You are BUADive-Computer")):
            return self.buadive(messages)
        return "nothing"

    def look(self, picture: Image.Image | None):
        """What the page shows in the picture, and what gives the middle of a box there."""
        page = self.page()
        if not (page and picture):
            return None, None
        found = marks(picture)
        if found and found[2] - found[0] > picture.width / 2:
            self.places[picture.size] = found
        place = self.places.get(picture.size)
        shown = place and number(picture, place, page.size)
        if shown not in page.states:
            page.write("unreadable")
            return None, None
        x0, y0, x1, y1 = place
        wide, tall = page.size

        def middle(box, w=1000, h=1000) -> tuple[int, int]:
            x = x0 + (box["x"] + box["w"] / 2 - EDGE) / (wide - 2 * EDGE) * (x1 - x0)
            y = y0 + (box["y"] + box["h"] / 2 - EDGE) / (tall - 2 * EDGE) * (y1 - y0)
            return round((w or picture.width) * x / picture.width), round(
                (h or picture.height) * y / picture.height
            )

        return page.states[shown], middle

    def next(self, layout: dict, words: str, both: bool) -> list[dict]:
        """The box to click next. With `both`, a file and its folder at once: one file for each answer."""
        page, wish = self.page(), Wish(words)
        box = wish.next(layout)
        name = box and (box.get("folder") or box["name"])
        page.write("asked for", picture=layout["version"], now=page.version, click=name, heard=words[-90:])
        if box and both and "file" in box:
            return [box, next(b for b in layout["boxes"] if b.get("folder") == wish.folder)]
        return [box] if box else []

    # What each expects of a model

    def freefall(self, messages):
        """Told the task, and the ones before it from Freefall's memory, with one picture. One file for each answer."""
        picture = last_picture(messages)
        layout, middle = self.look(picture)
        if not layout:
            return "wait 200"
        task = re.findall(r"^Task: (.*)$", said_apart(messages), re.MULTILINE)[-1]
        memory = re.findall(r"Recent tasks \(newest first\): (.*)", said_apart(messages))
        before = [t for t in memory[-1].split(" | ")[::-1] if t != task[:200]] if memory else []
        boxes = self.next(layout, "\n".join([*before, task]), both=True)
        clicks = ["click {} {}".format(*middle(b, picture.width, picture.height)) for b in boxes]
        return "\n".join(clicks) or 'done "Done."'

    def opensky(self, messages):
        """One file for each answer. It is shown the screen again after that."""
        layout, middle = self.look(last_picture(messages))
        if not layout:
            return "desktop", {"steps": [{"action": "wait", "effect": "none"}]}
        boxes = self.next(layout, said(messages), both=True)
        if not boxes:
            return "Done."
        clicks = [dict(zip(("x", "y"), middle(b))) | {"action": "click", "effect": "none"} for b in boxes]
        return "desktop", {"steps": clicks}

    def miniskydive(self, messages):
        """One click for each answer. When it says that it is done, it is asked whether that is true."""
        picture, last = last_picture(messages), said(messages[-1:])
        checks = "[MODE: LOW_THINK_REFLECT]" in last
        if "Trigger: p" in last:  # somebody still speaks, or the screen changed while nothing was to do
            return "noop"
        layout, middle = self.look(picture)
        asked = re.findall(r"ser request \((?!voice_partial)\w+\): (.*)", said_apart(messages))
        boxes = self.next(layout, "\n".join(asked), both=False) if layout else []
        if checks:
            return json.dumps(
                {"task_completed": not boxes, "should_continue": bool(boxes), "next_action_plan": "Go on." if boxes else ""}
            )  # fmt: skip
        if not layout:
            return "wait 300"
        if not boxes:
            return 'done "Done."'
        return "click {} {}".format(*middle(boxes[0], picture.width, picture.height))

    def kalino(self, messages):
        """One click for each answer: it drops a second one when the first changed the screen. Words come while they are still
        spoken."""
        picture, heard = last_picture(messages), said(messages)
        layout, middle = self.look(picture)
        if not layout or "The user is still speaking" in said(messages[-1:]):
            return "act", {"actions": [{"action": "wait", "seconds": 0.3}]}
        boxes = self.next(layout, heard, both=False)
        if not boxes:
            return "Done."
        x, y = middle(boxes[0], picture.width, picture.height)
        name = boxes[0].get("folder") or boxes[0]["name"]
        return "act", {"actions": [{"action": "click", "x": x, "y": y, "name": name}]}

    def deskdive(self, messages):
        """One click for each answer, in parts of the screen. After a click whose effect it isn't sure of, DeskDive takes
        no other before somebody looks."""
        results = [m["content"] for m in messages if m.get("role") == "tool"]
        if results and "input_unavailable" in str(results[-1]) and messages[-1].get("role") != "assistant":
            return "inspect", {}
        layout, middle = self.look(last_picture(messages))
        if not layout:
            return "wait", {"ms": 200}
        boxes = self.next(layout, said(messages), both=False)
        if not boxes:
            return "Done."
        x, y = middle(boxes[0], 10_000, 10_000)
        return "click", {"target": {"point": {"x": x / 10_000, "y": y / 10_000}}}

    def terppilot(self, messages):
        """It is told the goal anew each time, with the corrections in it, and what was said before that beside it.

        One click for each answer: "After point, drag or hold, end with see", its rules say.
        """
        layout, middle = self.look(last_picture(messages[-1:]))
        if not layout:
            return '{"do":"see"}'
        prompts = said_apart(messages)
        goals = re.findall(r'^(?:Goal|The goal is still): ("(?:[^"\\]|\\.)*")', prompts, re.MULTILINE)
        before = re.findall(r"^Recent talk \(oldest first\): (.*)", prompts, re.MULTILINE)
        words = " ".join(before[-1:] + [json.loads(goals[-1])])
        boxes = self.next(layout, words, both=False)
        if not boxes:
            return json.dumps({"do": "done", "expect": [{"changed": 0}], "say": "Done."})
        x, y = middle(boxes[0])
        point = {"do": "point", "x": x, "y": y, "on": called(boxes[0])}
        return json.dumps(point) + '\n{"do":"see"}'

    def buadive(self, messages):
        """The request, with what was said since, is in every message. A picture it has to ask for.

        One file for each answer, and a look at the screen after it.
        """
        see = {"tool": "screenshot", "args": {"resolution": "480p", "scope": "screen", "som": False}}
        layout, middle = self.look(last_picture(messages[-1:]))
        if not layout:
            return json.dumps({"steps": [see]})
        boxes = self.next(layout, " ".join(requests(messages)), both=True)
        if not boxes:
            return '{"done":"Done."}'
        clicks = [{"tool": "click", "args": dict(zip(("ix", "iy"), middle(b, None, None)))} for b in boxes]
        return json.dumps({"steps": [*clicks, see]})
