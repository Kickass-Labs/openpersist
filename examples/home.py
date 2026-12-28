"""Watches a camera in Home Assistant and tells it once for each time that someone comes.

    export HOME_ASSISTANT=http://homeassistant.local:8123
    export HOME_ASSISTANT_TOKEN=...               # your profile there > Security > Long-lived access tokens
                                                  # The user has to be an administrator, or no event can be sent.
    python examples/home.py camera.front_door     # with the name of a model at the end, it takes that one

Home Assistant gets the event `openpersist_seen`, which an automation there can wait for:

    triggers:
      - trigger: event
        event_type: openpersist_seen
        event_data:
          what: person

To watch for something else, add a function to `tools`. Its docstring says what has to be seen in the picture.
"""

import asyncio
import json
import os
import sys
import urllib.request

import openpersist

camera = sys.argv[1]


def home(path: str, data: dict | None = None) -> bytes:
    request = urllib.request.Request(
        os.environ["HOME_ASSISTANT"].rstrip("/") + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["HOME_ASSISTANT_TOKEN"],
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=10) as answer:
        return answer.read()


def picture() -> bytes:
    return home(f"/api/camera_proxy/{camera}")


@openpersist.once
def person() -> None:
    """A person is in the picture."""
    print("Someone is there.")
    home("/api/events/openpersist_seen", {"camera": camera, "what": "person"})


async def main() -> None:
    picture()  # a wrong address, token or camera ends the program here
    async with openpersist.connect(
        sys.argv[2] if len(sys.argv) > 2 else "",
        instructions="You watch a camera at a home.",
        tools=[person],
    ) as live:
        live.watch(picture)
        await live.say("Watch the camera.")
        async for _ in live:
            pass


try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
