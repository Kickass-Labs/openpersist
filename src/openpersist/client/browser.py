"""One browser window on this computer: takes its picture and carries out actions in it."""

import re
from typing import Self

from playwright.async_api import BrowserContext, Page, async_playwright
from playwright.async_api import Error as PlaywrightError

WIDTH, HEIGHT = 1280, 736

# Words on a button that make a press worth a person's yes. Matched on whole words.
RISKY = re.compile(
    r"\b(accept|agree|approve|authori[sz]e|book|buy|cancel|checkout|confirm|delete|deploy|disable|erase|install|"
    r"order|pay|place|post|publish|purchase|remove|reset|send|share|shut ?down|submit|subscribe|transfer|"
    r"unsubscribe|withdraw)\b",
    re.IGNORECASE,
)

# The words on whatever a press at this point would trigger, looking up to the nearest control.
LABEL_AT = """([x, y]) => {
  let el = document.elementFromPoint(x, y);
  while (el && el.shadowRoot && el.shadowRoot.elementFromPoint(x, y) !== el) {
    const inner = el.shadowRoot.elementFromPoint(x, y);
    if (!inner) break;
    el = inner;
  }
  if (!el) return "";
  if (el.tagName === "IFRAME") return "(a page inside this page)";
  const c = el.closest("button, a, input, label, summary, [role], [onclick]");
  if (!c) {  // plain elements can react to a press too, so short text counts as a label
    const text = (el.innerText || "").trim();
    return text.length <= 60 ? text : "";
  }
  const own = [c.getAttribute("aria-label"), c.title, c.innerText, /^(button|submit|reset)$/.test(c.type) ? c.value : ""];
  return own.filter(Boolean).join(" ").trim().slice(0, 200) || "(a control with no label)";
}"""

# What Enter would trigger: the focused control itself, or the form around it.
LABEL_FOR_ENTER = """() => {
  const el = document.activeElement;
  if (!el || el === document.body) return "";
  if (el.tagName === "IFRAME") return "(a page inside this page)";
  if (/^(BUTTON|A)$/.test(el.tagName)) return (el.getAttribute("aria-label") || el.innerText || "").trim().slice(0, 200);
  if (el.tagName === "TEXTAREA" || el.isContentEditable) return "send (Enter in a text box)";
  if (!el.form) return "";
  const s = el.form.querySelector("button:not([type=button]):not([type=reset]), input[type=submit]");
  return s ? (s.innerText || s.value || "submit").trim().slice(0, 200) : "submit";
}"""


class Browser:
    """Use as `async with Browser(url) as browser`. `record_to` is a folder that gets a video of each tab."""

    def __init__(self, url: str, headless: bool = False, record_to: str | None = None):
        self.url, self.headless, self.record_to = url, headless, record_to
        self.page: Page

    async def __aenter__(self) -> Self:
        self._playwright = await async_playwright().start()
        try:
            self._browser = await self._playwright.chromium.launch(headless=self.headless)
            size = {"width": WIDTH, "height": HEIGHT}
            self._context: BrowserContext = await self._browser.new_context(
                viewport=size, accept_downloads=True, record_video_dir=self.record_to, record_video_size=size
            )
            self._context.on("page", self._follow)  # a link that opens a new tab becomes the shared page
            self.page = await self._context.new_page()
            await self.page.goto(self.url)
        except BaseException:
            await self._playwright.stop()
            raise
        return self

    async def __aexit__(self, *_) -> None:
        await self._context.close()  # finishes the videos
        await self._browser.close()
        await self._playwright.stop()

    def _follow(self, page: Page) -> None:
        self.page = page

    async def picture(self) -> bytes:
        return await self.page.screenshot(type="jpeg", quality=85, scale="css")

    async def risk(self, name: str, arguments: dict) -> str | None:
        """Returns the label of what the action would press if a person should approve it, else None."""
        if name == "click":
            label = await self.page.evaluate(LABEL_AT, list(_point(arguments)))
        elif name == "key" and arguments["key"] == "Enter":
            label = await self.page.evaluate(LABEL_FOR_ENTER)
        else:
            return None
        return label if label.startswith("(") or RISKY.search(label) else None

    async def act(self, name: str, arguments: dict) -> None:
        """Raises PlaywrightError if the browser could not do it."""
        if name == "click":
            await self.page.mouse.click(*_point(arguments))
        elif name == "type":
            await self.page.keyboard.type(arguments["text"])
        elif name == "key":
            await self.page.keyboard.press(arguments["key"])
        elif name == "scroll":
            await self.page.mouse.wheel(0, HEIGHT * 0.7 * (1 if arguments["direction"] == "down" else -1))
        else:
            raise PlaywrightError(f"unknown action {name}")


def _point(arguments: dict) -> tuple[float, float]:
    """From the model's 0-1000 scale to a pixel inside the window."""
    return min(arguments["x"] * WIDTH / 1000, WIDTH - 1), min(arguments["y"] * HEIGHT / 1000, HEIGHT - 1)
