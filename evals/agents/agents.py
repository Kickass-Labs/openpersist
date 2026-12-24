"""The agents we test against: which version, what we change in it, and what the scripted model answers."""

from dataclasses import dataclass


@dataclass
class Agent:
    repository: str
    commit: str
    run: tuple[str, ...]  # {repo} is the agent's folder
    answers: list
    changes: tuple[tuple[str, str, str], ...] = ()  # file, old text, new text
    copy_to: str = ""  # where a driver that is compiled with the agent goes
    tls: bool = False


def address_in(file: str) -> tuple:
    """The agent has OpenAI's address written into this file."""
    return ((file, "wss://api.openai.com", "{server}"),)


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def typed_then_spoken(does) -> list:
    return [[does], ["Exported."], [does], ["Exported by voice."]]


OPENSKY = [
    *typed_then_spoken(call("desktop", steps=[{"action": "click", "x": 530, "y": 506, "effect": "none"}])),
    ["One done."],
    ["Two done."],
]
NODE = ("node", "opensky.js", "{repo}")
CARGO = ("cargo", "--quiet")

AGENTS = {
    "freefall": Agent(
        "walidboulanouar/freefall",
        "88520b2",
        ("python", "freefall.py", "{repo}"),
        typed_then_spoken(call("act", lines=['click @"Export"'])),
        tls=True,
    ),
    # Without TLS, for a server on the same computer.
    "freefall-local": Agent(
        "walidboulanouar/freefall",
        "88520b2",
        ("python", "freefall.py", "{repo}"),
        typed_then_spoken(call("act", lines=['click @"Export"'])),
        (
            (
                "src/freefall/live/openai.py",
                'self.base_url.replace("https://", "wss://", 1)',
                'self.base_url.replace("http", "ws", 1)',
            ),
            (
                "src/freefall/live/openai.py",
                "ssl=ssl.create_default_context(cafile=certifi.where()),",
                'ssl=ssl.create_default_context(cafile=certifi.where()) if url.startswith("wss") else None,',
            ),
        ),
    ),
    "stardive": Agent(
        "starixs/StarDive",
        "ca1b0dd",
        ("python", "freefall.py", "{repo}"),
        typed_then_spoken(call("act", lines=['click @"Export"'])),
        tls=True,
    ),
    "deskdive": Agent(
        "lymvista/DeskDive",
        "0baa3fe",
        (
            *CARGO,
            "test",
            "--manifest-path",
            "{repo}/Cargo.toml",
            "--test",
            "openpersist",
            "--",
            "--nocapture",
        ),
        typed_then_spoken(call("click", target={"point": {"x": 0.41, "y": 0.5}}, count=1)),
        copy_to="tests/openpersist.rs",
    ),
    "miniskydive": Agent(
        "MiG-NJU/MiniSkydive",
        "71742ef",
        ("python", "miniskydive.py", "{repo}"),
        [
            ["click 530 506 left\n"],
            ['done "exported"\n'],
            ["click 530 506 left\n"],
            ['done "exported by voice"\n'],
        ],
    ),
    "opensky": Agent("saadkamal/opensky", "20b21ac", NODE, OPENSKY, address_in("app/realtime.js")),
    "jiwa": Agent("AryaBandhu/jiwa", "517a619", NODE, OPENSKY, address_in("app/realtime.js")),
    "opendive": Agent("elreco/opendive", "5ba041b", NODE, OPENSKY, address_in("app/realtime.js")),
    "open-skydive": Agent(
        "Valen-Team/open-skydive",
        "52e78fe",
        ("node", "valen.mjs", "{repo}"),
        typed_then_spoken(
            call(
                "propose_desktop_actions",
                goal="export",
                frameId="$FRAME",
                actions=[{"name": "click", "x": 530, "y": 506}],
            )
        ),
    ),
    "openskydive": Agent(
        "ThinkFlowLab/openSkydive",
        "438f848",
        ("python", "thinkflow.py", "{repo}"),
        [
            [
                call(
                    "intent",
                    kind="request",
                    evidence="Press the export button",
                    about_screen=True,
                    needs_which=False,
                )
            ],
            ["Done."],
        ],
    ),
    "bothari-opendive": Agent(
        "BOT-HARI-01/opendive",
        "83a6d0b",
        ("npx", "tsx", "bothari.mts", "{repo}"),
        typed_then_spoken(call("act", lines=["click 530 506"])),
        address_in("src/live.ts"),
    ),
    "openskydrive": Agent(
        "OpenSkyDrive/openskydrive",
        "f1d18ba",
        (
            *CARGO,
            "run",
            "--manifest-path",
            "{repo}/Cargo.toml",
            "-p",
            "osd-engine",
            "--example",
            "openpersist",
        ),
        typed_then_spoken(call("act", commands="click 530 506\n")),
        address_in("crates/osd-engine/src/realtime.rs"),
        "crates/osd-engine/examples/openpersist.rs",
    ),
}
