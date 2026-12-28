"""The agents we test against: which version, how it is run, and what the scripted model answers."""

from dataclasses import dataclass


@dataclass
class Agent:
    repository: str  # empty for a framework, which comes as a package
    commit: str
    run: tuple[str, ...]  # {repo} is the agent's folder
    answers: list
    needs: tuple[str, ...] = ()  # packages, for a framework or for an agent that we install nothing else of
    connect: bool = True  # with `openpersist connect`. The others have a setting for the address
    copy_to: str = ""  # where a driver that is compiled with the agent goes
    tls: bool = False


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def typed_then_spoken(does) -> list:
    return [[does], ["Exported."], [does], ["Exported by voice."]]


PRESS = typed_then_spoken(call("press", button="export"))


def framework(driver: str, *needs: str) -> Agent:
    command = ("npx", "tsx", driver, "{packages}") if driver.endswith(".mts") else ("python", driver)
    return Agent("", "", command, PRESS, needs=needs, connect=False)


def mac(repository: str, commit: str, answers: list) -> Agent:
    """A Mac app in Swift, whose own requests to its model also run elsewhere. See drivers/swift.py."""
    return Agent(repository, commit, ("python", "swift.py", "{repo}", "{name}"), answers)


def step(action: str, **more) -> dict:
    empty = {"text": "", "target": 0, "x": -1, "y": -1, "endX": -1, "endY": -1, "reason": ""}
    return call("answer", action=action, **empty | more)


OPENSKY = [
    *typed_then_spoken(call("desktop", steps=[{"action": "click", "x": 530, "y": 506, "effect": "none"}])),
    ["One done."],
    ["Two done."],
]
NODE = ("node", "opensky.js", "{repo}")
PLANNER = [['click @"Export"\n'], ["done Exported.\n"], ["One ", "two ", "three"], ["done Exported.\n"]]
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
    ),
    "stardive": Agent(
        "starixs/StarDive",
        "38c2df8",
        ("python", "freefall.py", "{repo}"),
        typed_then_spoken(call("act", lines=['click @"Export"'])),
        tls=True,
    ),
    "freefall-planner": Agent(
        "walidboulanouar/freefall", "88520b2", ("python", "planner.py", "{repo}"), PLANNER
    ),
    "openultron": Agent(
        "codeWithNitish01/OpenUltron",
        "a2412a8",
        ("python", "openultron.py", "{repo}"),
        [['click "Export"\n'], ["done Exported.\n"], ['click "Export"\n'], ["done Exported again.\n"]],
    ),
    "echo": Agent("deegolol/echo", "7b57c7d", ("python", "planner.py", "{repo}"), PLANNER),
    "nanoskydive": Agent(
        "TianyuCodings/NanoSkydive",
        "2b945f0",
        ("python", "nanoskydive.py", "{repo}"),
        [["click 842 484\n", "click 136 319\nok"]]
        + [['do "click both circles"\n'], ["click 842 484\nclick 136 319\n", "ok"]],
    ),
    "opensky-abhishek": Agent(
        "Abhishek764/opensky",
        "75002a0",
        ("python", "opensky-abhishek.py", "{repo}"),
        [[call("click", x=530, y=506)], ["Exported."]]
        + [[call("click", x=530, y=506), call("click", x=540, y=506)], ["Exported twice."]]
        + [[call("click", x=530, y=506)], ["Exported again."], ["Once ", "upon ", "a time"], ["A story."]],
    ),
    "openskydive-steelman": Agent(
        "Steelman-Labs/open-skydive",
        "b7ad4c9",
        ("python", "openskydive-steelman.py", "{repo}"),
        [['```json\n{"actions"', ": [", "]}\n```"], ['{"actions"', ": []}"]]
        + [['{"summary": "They exported."}'], ['{"verdict": "approve", "rest": "and close it"}']],
    ),
    "divemakeup": Agent(
        "web-casa/divemakeup",
        "49a84cd",
        ("go", "run", "-C", "{repo}", "./cmd/openpersist"),
        [
            [
                "Here it is.",
                call(
                    "annotate_screen",
                    observation_id="$FRAME",
                    space="frame_px",
                    annotations=[{"op": "circle", "points": [{"x": 530, "y": 506}], "radius": 40}],
                ),
            ]
        ]
        * 2,
        copy_to="cmd/openpersist/main.go",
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
    "opensky": Agent("saadkamal/opensky", "20b21ac", NODE, OPENSKY),
    "jiwa": Agent("AryaBandhu/jiwa", "517a619", NODE, OPENSKY),
    "anydive": Agent("jd-opensource/AnyDive", "a28feb8", (*NODE, "anydive/app"), OPENSKY),
    "skydivekit": Agent("weishuyue/SkydiveKit", "996fee4", (*NODE, "desktop/app"), OPENSKY),
    "lingyu": Agent("zejazefugob456-ctrl/lingyu", "18ae998", NODE, OPENSKY),
    "opendive": Agent("elreco/opendive", "5ba041b", NODE, OPENSKY),
    "open-skydive": Agent(
        "Valen-Team/open-skydive",
        "6d3e44b",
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
        "fdd52e9",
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
    ),
    "blueski": mac(
        "gvbytes/BlueSki",
        "6a4fa4f",
        typed_then_spoken(call("desktop", steps=[{"action": "click_xy", "argument": "414,632"}])),
    ),
    "blueski-windows": Agent(
        "gvbytes/BlueSki",
        "6a4fa4f",
        ("python", "blueski.py", "{repo}"),
        typed_then_spoken(call("desktop", steps=[{"action": "click_xy", "argument": "414,632"}])),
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
        copy_to="crates/osd-engine/examples/openpersist.rs",
    ),
    "open-skydive-anil": Agent(
        "Anil-matcha/open-skydive",
        "c8b7d2a",
        ("python", "freefall.py", "{repo}"),
        typed_then_spoken(call("act", lines=['click @"Export"'])),
    ),
    "terppilot": Agent(
        "OnlyTerp/TerpPilot",
        "e9d1969",
        ("python", "terppilot.py", "{repo}"),
        [
            ['{"do": "click", ', '"id": 5}\n'],
            ['{"do": "click", "id": 5}\n'],
            ['{"do": "click", "id": 5}\n'],
            ["This report "] * 500,
            ["Q4 Report"],
        ],
        needs=(
            "aiohttp==3.14.*",
            "openai==2.*",
            "anthropic==0.*",
            "mcp==1.*",
            "numpy==2.*",
            "pillow==12.*",
            "psutil==7.*",
        ),
    ),
    "wingsuit": mac(
        "loperdev/wingsuit",
        "df6657e",
        [[call("left_click", coordinate=[530, 506])], [call("screenshot")], ["Exported."]],
    ),
    "airglide": mac(
        "castor639/airglide",
        "bcf369a",
        [
            ['{"action":"done","message":"ok"}'],
            ['{"action":"click",', '"x":0.41,"y":0.63}'],
            ['{"action":"done","message":"Exported."}'],
        ],
    ),
    "open-voice-cursor": mac(
        "voice-cursor/open-voice-cursor", "fc9fa72", [['["click",530,', "506]\n"], ['["finish"]\n']]
    ),
    "benson": mac(
        "kenveroworks/benson",
        "be447fe",
        [
            [
                call(
                    "execute_batch",
                    plan="Press it.",
                    actions=[{"op": "click", "x": 530, "y": 506}],
                    more_steps=True,
                )
            ],
            [call("execute_batch", say="Exported.", plan="", actions=[], more_steps=False)],
            [call("execute_batch", say="Exported again.", plan="", actions=[], more_steps=False)],
        ],
    ),
    "glide": mac(
        "kendrekaran/glide", "c319bca", [["click 530 506"], ["Exported."], ["word ", 60], ["Welcome."]]
    ),
    "openskydive-nafis": mac(
        "nafisfaysal/OpenSkydive", "cbc92f4", [[step("click", target=1)], [step("done", text="Exported.")]]
    ),
    "notchling": Agent(
        "Souravdey777/notchling",
        "94881c9",
        ("node", "notchling.ts", "{repo}"),
        [
            ["Pressing. ", call("press", button="export")],
            ["Exported."],
            ['{"safe": ', "true}"],
            ["word "] * 20_000,
            ["Welcome."],
        ],
    ),
    "hermes-talk": Agent(
        "TheSmokeDev/hermes-talk",
        "6772e9b",
        ("python", "hermes_talk.py", "{repo}"),
        PRESS,
        needs=("aiohttp==3.14.*", "httpx==0.28.*"),
        connect=False,
    ),
    "langchain-voice": Agent(
        "langchain-ai/react-voice-agent",
        "da2fd6b",
        ("python", "langchain_voice.py", "{repo}"),
        PRESS,
        needs=("langchain-core==1.*", "websockets==13.*"),
        connect=False,
    ),
    "openai-agents": framework("openai_agents.py", "openai-agents[voice]==0.30.0"),
    "openai-agents-js": framework("openai_agents.mts", "@openai/agents-realtime@0.25.0", "zod@4"),
    "livekit": framework("livekit_agents.py", "livekit-agents==1.9.7", "livekit-plugins-openai==1.9.7"),
    "pipecat": framework("pipecat_agent.py", "pipecat-ai[openai]==1.19.0"),
    "strands": framework("strands_agent.py", "strands-agents[bidi,bidi-openai]==1.71.0"),
}
