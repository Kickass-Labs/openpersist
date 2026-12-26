"""One key for a server of one's own."""

import asyncio
import os
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest
import websockets
from service import serving
from test_conversation import Talker

import openpersist
from openpersist.server import door
from openpersist.server.app import Service
from openpersist.server.door import Door, OneKey

KEY = "a-key-that-is-long-enough"
PAGE = "https://a-page.example"


def http(url: str) -> str:
    return url.split("/realtime")[0].replace("ws", "http", 1)


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


async def test_only_those_with_the_key_get_in(store):
    async with serving(Talker(["Hello."]), store=store, app="", door=OneKey(KEY)) as url:
        server = url.split("/v1/")[0]
        for wrong in (
            "",
            "wrong",
            KEY + "x",
            KEY[:-1],
            "ek_",
            "ek_9999999999-ab-cd",
            "ek_\u00fc-\u00fc-\u00fc",
        ):
            assert await OneKey(KEY).who(wrong) is None
        for wrong in ("", "wrong"):
            with pytest.raises(openpersist.SessionError, match="a working key is needed"):
                async with openpersist.connect(server=server, key=wrong):
                    pass
        async with openpersist.connect(server=server, key=KEY) as live:
            assert await live.ask("Hi") == "Hello."


async def test_a_web_page_gets_a_key_that_ends_and_only_opens_sessions(store, monkeypatch):
    async with serving(Talker(), store=store, app="", door=OneKey(KEY)) as url, httpx.AsyncClient() as client:
        secrets = f"{http(url)}/realtime/client_secrets"
        assert (await client.post(secrets)).status_code == 401
        assert (await client.post(f"{secrets}?seconds=5", headers=bearer(KEY))).status_code == 400
        made = (await client.post(f"{secrets}?seconds=10", headers=bearer(KEY))).json()
        short = made["value"]
        assert (await client.post(secrets, headers=bearer(short))).status_code == 403

        async def open_page(key):
            offered = ["realtime", f"openai-insecure-api-key.{key}"]
            async with websockets.connect(url, origin=PAGE, subprotocols=offered) as socket:
                await socket.recv()

        await open_page(short)
        with pytest.raises(websockets.InvalidStatus, match="403"):  # a page must not hold the lasting key
            await open_page(KEY)
        until, rest = short.removeprefix("ek_").split("-", 1)
        with pytest.raises(websockets.InvalidStatus, match="401"):
            await open_page(f"ek_{int(until) + 1000}-{rest}")
        assert await OneKey(KEY + "-another").who(short) is None
        monkeypatch.setattr(door.time, "time", lambda: made["expires_at"])
        with pytest.raises(websockets.InvalidStatus, match="401"):
            await open_page(short)


def test_the_setting():
    assert type(door.door("")) is Door
    assert type(door.door(KEY)) is OneKey
    with pytest.raises(ValueError, match="at least 16"):
        door.door("short")


@pytest.mark.parametrize("program", [["openpersist.main", "up"], ["openpersist.server.app"]])
async def test_a_key_that_is_too_short_stops_the_program_at_once(program, tmp_path):
    ran = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-m", *program],
        env=os.environ | {"SERVER_KEY": "short", "HOME": str(tmp_path)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert ran.returncode
    assert "SERVER_KEY needs at least 16 characters" in ran.stderr


async def test_a_websockets_package_that_does_not_say_the_method(store, monkeypatch):
    """Those before 17, which Freefall insists on. They refuse everything but GET before we see it."""
    check = Service._check

    async def older(self, connection, request):
        return await check(self, connection, SimpleNamespace(path=request.path, headers=request.headers))

    monkeypatch.setattr(Service, "_check", older)
    async with serving(Talker(["Hello."]), store=store, app="") as url:
        async with httpx.AsyncClient(trust_env=False) as client:
            assert (await client.get(f"{http(url)}/models")).status_code == 200
        async with openpersist.connect("test", server=url.split("/v1/")[0]) as live:
            await live.say("Hi")
            async for event in live:
                if event["type"] == "response.done":
                    break
