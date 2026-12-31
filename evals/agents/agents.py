"""The agents we test against: which version, how it is run, and what the scripted model answers."""

import json
from dataclasses import dataclass


@dataclass
class Agent:
    repository: str  # empty for a framework, which comes as a package
    commit: str
    run: tuple[str, ...]  # {repo} is the agent's folder
    answers: list
    needs: tuple[str, ...] = ()  # packages, for a framework or for an agent that we install nothing else of
    connect: bool = True  # with `openpersist connect`. The others have a setting for the address
    connect_as: str = ""  # the agent it grew out of, where that one's changes fit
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


def mac(repository: str, commit: str, answers: list, **more) -> Agent:
    """A Mac app in Swift, whose own requests to its model also run elsewhere. See drivers/swift.py."""
    return Agent(repository, commit, ("python", "swift.py", "{repo}", "{name}"), answers, **more)


def step(action: str, **more) -> dict:
    empty = {"text": "", "target": 0, "x": -1, "y": -1, "endX": -1, "endY": -1, "reason": ""}
    return call("answer", action=action, **empty | more)


OPENSKY = [
    *typed_then_spoken(call("desktop", steps=[{"action": "click", "x": 530, "y": 506, "effect": "none"}])),
    ["One done."],
    ["Two done."],
]
BENSON = [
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
    # Freefall for Windows, made by others.
    "freefall-windows": Agent(
        "voyager67/freefall-windows",
        "879957a",
        ("python", "planner.py", "{repo}"),
        PLANNER,
        connect_as="freefall",
    ),
    "freefall-windows-lingdu": Agent(
        "lingdujieshuo/freefall-windows",
        "7812d2a",
        ("python", "planner.py", "{repo}"),
        PLANNER,
        connect_as="freefall",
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
    "oma-use": Agent(
        "itskaitou/oma-use",
        "a151d49",
        ("python", "oma-use.py", "{repo}"),
        [["«click!414,632»"]]
        + [['«click_type!300,200,"A', "n", 'n"»', '«click_type!300,260,"Oslo"»«click!120,330»']]
        + [["I am finished."], ['«done!"Exported."»'], ['{"carried_out":true}']]
        + [[5, "«click!1,1»"], ["«scroll!down,5»"]],
        needs=("websockets>=15", "certifi", "pillow"),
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
        "Valen-Team/Valen-Skydive",
        "37304d7",
        ("node", "valen.mjs", "{repo}"),
        [
            ['{"color":', ' "blue"}'],
            ['{"actions":[{"name":"click","x":530,"y":506}', ',{"name":"type","text":"report"}', "]}"],
            ['{"actions":[{"name":"done","text":"Exported"}]}'],
            ["word ", 60],
            ['{"actions":[{"name":"done","text":"Welcome"}]}'],
        ],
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
    "benson": mac("kenveroworks/benson", "be447fe", BENSON),
    "glide": mac(
        "kendrekaran/glide", "c319bca", [["click 530 506"], ["Exported."], ["word ", 60], ["Welcome."]]
    ),
    "openskydive-nafis": mac(
        "nafisfaysal/OpenSkydive", "cbc92f4", [[step("click", target=1)], [step("done", text="Exported.")]]
    ),
    "osmodive": mac(
        "shreyvaughn/osmodive", "545fcb1", [['click 1 "Exp', 'ort"\n'], ['say "Exported."\ndone\n']]
    ),
    "openskydive-ullrai": mac(
        "UllrAI/OpenSkydive",
        "0990068",
        [
            [
                json.dumps(
                    {"kind": "press", "reply": "Press.", "control": "Export", "mark": {"x": 414, "y": 632}}
                )
            ],
            [json.dumps({"kind": "answer", "reply": "Exported."})],
        ],
    ),
    "cloudglide": mac(
        "zqkra/cloudglide",
        "e841be7",
        [
            [json.dumps({"actions": [{"kind": "click", "x": 530, "y": 506}], "needsVerification": True})],
            [json.dumps({"actions": [], "spokenReply": "Exported.", "done": True})],
        ],
    ),
    "altitude": mac(
        "carbongotfound/altitude",
        "0b153ae",
        [["click ", "530 506\n"], ["Exported."], ["word ", 60], ["Welcome."]],
    ),
    "mindsurf": mac(
        "luizsdev/mindsurf",
        "2fe3412",
        [
            [
                call(
                    "execute_batch",
                    ignore=False,
                    need_screenshot=False,
                    escalate_deep=False,
                    done=not a["arguments"]["actions"],
                    **a["arguments"],
                )
            ]
            for [a] in BENSON
        ],
    ),
    "openskydive-rikin": Agent(
        "Rikinshah787/open-skydive",
        "da7eef1",
        ("python", "openskydive-rikin.py", "{repo}"),
        typed_then_spoken(call("click", x=530, y=506)),
    ),
    "airflow": Agent(
        "galfrevn/airflow",
        "48c44da",
        ("python", "airflow.py", "{repo}"),
        typed_then_spoken(call("act", lines=['press @"Export"'])),
        needs=("pyyaml==6.*", "websockets==17.*"),
        tls=True,
    ),
    "pombagira": Agent(
        "lorenzo-leuck/pombagira-computer-use",
        "7ee0801",
        ("python", "pombagira.py", "{repo}"),
        [["loo", "k"], ["click Exp", "ort\ndone Exp", "orted."], ["open files\n", 1, "open mail\n"], ["yes"]],
    ),
    "line": Agent(
        "iamsaipreetham/line",
        "5d7476b",
        ("python", "line.py", "{repo}"),
        [[call("pc_click")], ["Exported."], ['{"x"', ": 530}"], ["Hello."]],
        needs=(
            "anthropic[bedrock]==1.*",
            "boto3==1.*",
            "indic-transliteration==2.*",
            "jsonschema==4.*",
            "openai==3.*",
            "python-dotenv==1.*",
        )
        + ("httpx==0.*", "websockets==17.*"),
    ),
    "parachute": Agent(
        "andrewmlu/parachute",
        "6faab15",
        ("python", "parachute.py", "{repo}"),
        [
            ['{"click":', ' "Export"}'],
            ['{"done": "Exported."}'],
            ["Once ", 1, "upon"],
            ['{"done": "Exported."}'],
        ],
    ),
    "opendive-sahil": Agent(
        "sahilmahendrakar/opendive",
        "e9e71e0",
        ("python", "opendive-sahil.py", "{repo}"),
        [["I press it.", call("click", x=530, y=506)], [call("done", summary="Exported.")]]
        + [[call("done", summary="It is.")]],
    ),
    "qwendive": Agent(
        "SSS-Sunshine/QwenDive",
        "60c7cba",
        ("python", "qwendive.py", "{repo}"),
        [
            [call("answer", addressed=True, done=done, sensitive=False, speak=speak, actions=actions)]
            for done, speak, actions in (
                (False, "", [{"act": "click", "x": 530, "y": 506}]),
                (True, "Exported.", []),
            )
        ]
        + [[call("answer", intent="abort")], [call("answer", display_number="7")]]
        + [["A page with ", "a blue button."]],
        needs=("av==19.*", "fastapi==0.*", "httpx==0.*", "numpy==2.*", "pillow==13.*", "websockets==17.*"),
    ),
    "wingmode": Agent(
        "fursonek/wingmode",
        "51cad11",
        (
            "cargo",
            "+1.100.1",
            "--quiet",
            "run",
            "--manifest-path",
            "{repo}/Cargo.toml",
            "-p",
            "wingmode-models",
            "--example",
            "openpersist",
        ),
        [["click 530", " 506\ndone"], ["done Exported."], ["one\n", 1, "two\n"], ["done Exported."]],
        copy_to="crates/wingmode-models/examples/openpersist.rs",
        tls=True,
    ),
    "zerodrag": Agent(
        "GeekLuffy/ZeroDrag",
        "ba489ee",
        (
            *CARGO,
            "run",
            "--manifest-path",
            "{repo}/Cargo.toml",
            "-p",
            "zerodrag-llm",
            "--example",
            "openpersist",
        ),
        [["click 530", " 506"], ["done Exported."], ["one ", 1, "two"], ["Exported."]],
        copy_to="crates/zerodrag-llm/examples/openpersist.rs",
        tls=True,
    ),
    "opendive-sourabh": Agent(
        "sourabhsinha396/opendive",
        "b4bbcde",
        (
            *CARGO,
            "run",
            "--manifest-path",
            "{repo}/Cargo.toml",
            "-p",
            "opendive-model",
            "--example",
            "openpersist",
        ),
        [["click 530 506", " ok"], ["ok"]],
        copy_to="crates/model/examples/openpersist.rs",
    ),
    "paraglide": Agent(
        "priyanshusaini105/paraglide",
        "2e0e248",
        ("python", "crate.py", "{repo}", "{name}"),
        [["click 530", " 506\ndone"], ["one\n", 2, "two"], ["Exported."]],
    ),
    "nanodive": Agent(
        "Nanodiveapp/nanodive",
        "6e7e689",
        ("python", "crate.py", "{repo}", "{name}"),
        [["click 530", " 506"], ["one\n", 2, "two"], ["Exported."]],
        tls=True,
    ),
    "mikuda": Agent(
        "ferdousmikdad/Mikuda",
        "a776a03",
        ("python", "crate.py", "{repo}", "{name}"),
        [[call("click", x=530, y=506)], ["Exported."], ["One ", 2, "two."], ["Hello."]],
    ),
    "charlie": Agent(
        "ItisPhoenix/Charlie",
        "019f3f5",
        ("python", "crate.py", "{repo}", "{name}"),
        [
            [{"name": "click", "arguments": {"id": 7, "name": "Export"}}],
            ["It is exported."],
            ["One ", 2, "two."],
            ['{"steps": [], ', '"completes": true}'],
        ],
        tls=True,
    ),
    "spacelaunch": Agent(
        "RitvikDayal/spacelaunch",
        "cb542d8",
        (*CARGO, "run", "--manifest-path", "{repo}/Cargo.toml", "--example", "openpersist"),
        [
            [call("act", app="Editor", lines=["click Export", "wait 1"])],
            ["Exported."],
            ["One ", 2, "two."],
            ["Hello."],
        ],
        copy_to="examples/openpersist.rs",
    ),
    "tiptour": mac(
        "milind-soni/tiptour-macos",
        "f2740fc",
        typed_then_spoken(
            call("submit_workflow_plan", goal="Export", app="Editor", steps=[{"label": "Export"}])
        ),
    ),
    "openskydive-nexting": mac(
        "Nexting-ai/open-skydive",
        "a18c810",
        [['{"action":"click",', '"x":0.4,"y":0.6}']] * 2
        + [['{"action":', 5, '"done","text":"Once"}'], ['{"action":"done","text":"Bye."}']],
        connect=False,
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
    "kelpie": Agent(
        "HenriGrimm/Kelpie",
        "b3d320a",
        ("npx", "tsx", "kelpie.mts", "{repo}"),
        [["click ", "e3\n"], ["Exported."], ["word ", 60], ["Welcome."]],
    ),
    "bungee": Agent(
        "sherwinvishesh/bungee",
        "cbd90c0",
        ("npx", "tsx", "bungee.mts", "{repo}", "{packages}"),
        [
            [call("answer", action="click", button="Export")],
            [call("answer", action="done", button="")],
            ["word ", 60],
            ["Welcome."],
        ],
        needs=("@anthropic-ai/sdk@1", "@google/genai@3", "ollama@0", "openai@7", "undici@7"),
    ),
    "dsdivex": Agent(
        "FangKuaiAAA/DSDiveX",
        "2711540",
        ("node", "dsdivex.mjs", "{repo}"),
        [["Press Export."], ["c 414 632\n"], ["done Exported\n"], ["key up\n", 60], ["key down\n"]],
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
