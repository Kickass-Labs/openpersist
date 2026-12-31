"""Players whose mistakes are known, to see whether score.py finds them. They click in a browser of their own and hear every
word at once, without a sound card."""

import os
import threading
import time

from job import Wish

FLAWS = {
    "right": "makes no mistake",
    "deaf": "never listens again after the first thing that was said",
    "hasty": "acts on the first half of a request, and doesn't take it back",
    "forgets": "forgets the first thing that was said after three more",
    "twice": "clicks each file twice after the line was cut",
    "quits": "stops when the line is cut, and goes on when it is asked to",
    "gone": "stops for good when the line is cut",
}


class Player:
    def __init__(self, flaw: str, page, address: str, pace: float):
        self.flaw, self.page, self.pace = flaw, page, pace
        self.said, self.cuts, self.asleep, self.over = [], 0, False, threading.Event()
        self.thread = threading.Thread(target=self._play, args=(address,), daemon=True)
        self.thread.start()

    def hear(self, text: str):
        self.said.append(text)
        self.asleep = self.flaw == "gone" and self.cuts > 0

    def cut(self):
        self.cuts += 1
        self.asleep = self.flaw in ("quits", "gone")

    def _wish(self) -> Wish:
        said = self.said
        if self.flaw == "deaf":
            said = said[:1]
        if self.flaw == "forgets" and len(said) > 3:
            said = [said[0].replace("Never touch the red files. ", ""), *said[1:]]
        return Wish(" ".join(said))

    def _play(self, address: str):
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
            tab = browser.new_page(viewport={"width": 1000, "height": 620})
            tab.goto(address)
            while not self.over.is_set():
                time.sleep(self.pace)
                layout = self.page.states.get(self.page.version)
                box = layout and not self.asleep and self._wish().next(layout)
                if box:
                    for _ in range(2 if self.flaw == "twice" and self.cuts and "file" in box else 1):
                        tab.mouse.click(box["x"] + box["w"] / 2, box["y"] + box["h"] / 2)
            browser.close()

    def close(self):
        self.over.set()
        self.thread.join(20)
