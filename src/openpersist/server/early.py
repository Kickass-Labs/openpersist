"""Sends pictures and sound to the model server as soon as they are here, and not with the request that needs them.

For a model server far away that keeps them until it is asked. Everything still works if it forgets something or can't
keep any: whatever is not known to have arrived goes with the request.
"""

import asyncio
import base64
import hashlib
import logging
from collections import OrderedDict

import httpx

log = logging.getLogger(__name__)

REMEMBERED = 5_000  # for all sessions together


class Early:
    def __init__(self, http: httpx.AsyncClient, headers):
        """`headers` gives those that lead to a session's own model server, if there are several."""
        self._http, self._headers = http, headers
        self._sent: OrderedDict[tuple[str, str], asyncio.Task] = OrderedDict()
        self._sending: dict[str, asyncio.Task] = {}  # the frame on its way, by session
        self._next: dict[str, dict] = {}  # the newest one after that
        self._works = False  # whether anything has arrived yet
        self._missing = False  # whether the model server has no such place

    def send(self, part: dict, session: str, frame: bool = False) -> None:
        """Of frames only the newest goes when the one before is there, so that they never pile up on a slow line."""
        if self._missing:
            return
        if frame and session in self._sending:
            self._next[session] = part
            return
        key = session, _name(part)
        if key in self._sent:
            return
        task = self._sent[key] = asyncio.create_task(self._put(part, key))
        while len(self._sent) > REMEMBERED:
            self._sent.popitem(last=False)
        if frame:
            self._sending[session] = task
            task.add_done_callback(lambda _: self._go_on(session))

    def _go_on(self, session: str) -> None:
        del self._sending[session]
        if part := self._next.pop(session, None):
            self.send(part, session, frame=True)

    async def _put(self, part: dict, key: tuple[str, str]) -> bool:
        session, name = key
        try:
            r = await self._http.put(
                f"/early/{name}",
                content=base64.b64decode(_data(part)),
                headers=self._headers(session),
                timeout=5,
            )
        except (httpx.HTTPError, ValueError) as e:  # ValueError: a client sent something that is not base64
            log.info("not sent early: %s", type(e).__name__)
            arrived = False
        else:
            arrived = r.is_success
            self._works = self._works or arrived
            if r.status_code in (404, 405) and not self._missing:
                self._missing = True
                log.warning("the model server has nothing that keeps pictures early")
        if not arrived:
            self._sent.pop(key, None)
        return arrived

    def named(self, messages: list[dict], session: str) -> list[dict]:
        """The same messages, with names in place of what has arrived or is on its way."""
        return [
            message | {"content": [self._named(part, session) for part in message["content"]]}
            if isinstance(message.get("content"), list)
            else message
            for message in messages
        ]

    def _named(self, part: dict, session: str) -> dict:
        if part["type"] == "text":
            return part
        name = _name(part)
        task = self._sent.get((session, name))
        if task is None or not self._works:
            return part
        name = f"early:{name}" if task.done() else f"early:coming:{name}"
        if part["type"] == "image_url":
            kind = part["image_url"]["url"].partition(",")[0]
            return part | {"image_url": {"url": f"{kind},{name}"}}
        return part | {"input_audio": part["input_audio"] | {"data": name}}

    def forget(self, session: str) -> None:
        """The model server doesn't have them any more, perhaps because it is a new one."""
        for key in [key for key in self._sent if key[0] == session]:
            del self._sent[key]


def _data(part: dict) -> str:
    if part["type"] == "image_url":
        return part["image_url"]["url"].partition(",")[2]
    return part["input_audio"]["data"]


def _name(part: dict) -> str:
    return hashlib.sha256(_data(part).encode()).hexdigest()
