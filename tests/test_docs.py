"""Links between the pages in docs/ lead somewhere, and what the pages show works."""

import asyncio
import json
import re
from pathlib import Path

import pytest
import websockets
from service import serving
from test_conversation import Talker

from openpersist.client.tools import tool
from openpersist.listed import LISTED
from openpersist.server import platforms
from openpersist.server.models import load

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
PAGES = sorted(DOCS.glob("*.md"))
SWITCH = {"name": "switch_light", "arguments": '{"room": "kitchen", "on": true}'}


def plain(page: Path) -> str:
    return re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE)


def sections(page: Path) -> set[str]:
    titles = re.findall(r"^#+ (.+)$", plain(page), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


@pytest.mark.parametrize("page", [*PAGES, ROOT / "README.md"], ids=lambda page: page.name)
def test_links_lead_somewhere(page):
    for to, _, part in re.findall(r"\]\((?!https?:)([^)#\s]*)(#([^)\s]+))?\)", plain(page)):
        file = (page.parent / to).resolve() if to else page
        assert file.exists(), to
        assert not part or part in sections(file), f"{to}#{part}"


def test_the_index_lists_every_page():
    listed = re.findall(
        r"^- \[.+\]\((.+)\): .+$", (DOCS / "README.md").read_text(encoding="utf-8"), re.MULTILINE
    )
    assert sorted(listed) == [page.name for page in PAGES if page.name != "README.md"]


def test_python_in_the_guides_is_python():
    for page in PAGES:
        for code in re.findall(
            r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE
        ):
            compile(code, page.name, "exec", flags=0x2000)  # await is allowed outside a function


def test_the_function_in_the_guide_becomes_a_tool():
    code = re.search(
        r"```python\n(from typing.*?)```", (DOCS / "python.md").read_text(encoding="utf-8"), re.DOTALL
    )[1]
    made = {}
    exec(code, made)  # noqa: S102
    described = tool(made["press"]).describe()["parameters"]
    assert described["properties"]["seconds"] == {
        "type": "integer",
        "description": "How long to hold it",
        "minimum": 1,
        "maximum": 5,
    }
    assert described["required"] == ["button"]


async def test_the_session_in_the_guide_goes_as_written(store, entry):
    """Sends what docs/protocol.md sends, and waits for each event that it shows."""
    text = (DOCS / "protocol.md").read_text(encoding="utf-8").split("## A whole session")[1].split("```")[1]
    door, key = entry
    engine = Talker([[SWITCH]], ["The kitchen light is on."])
    async with serving(engine, store=store, door=door) as url:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with websockets.connect(url, additional_headers=headers) as socket:
            call = ""
            for way, line in re.findall(r"^([<>]) (.+)$", text, re.MULTILINE):
                if way == ">":
                    line = line.replace("base64,...", "base64,/9j/2Q==").replace("call_1...", call)
                    json.loads(line)
                    await socket.send(line)
                    continue
                wanted = re.search(r'"type": "([\w.]+)"', line)[1]
                while (event := json.loads(await asyncio.wait_for(socket.recv(), 5)))["type"] != wanted:
                    assert event["type"] != "error", event
                call = event.get("call_id", call)
                if "arguments" in event:
                    assert json.loads(event["arguments"]) == {"room": "kitchen", "on": True}


def test_the_list_of_several_models_loads(tmp_path, monkeypatch):
    listed, with_ears, with_words, with_tiny, with_voice = re.findall(
        r"```toml\n(.*?)```", (DOCS / "server.md").read_text(encoding="utf-8"), re.DOTALL
    )
    for text in (listed, listed.split('["qwen')[0] + with_ears):
        (tmp_path / "models.toml").write_text(text, encoding="utf-8")
        first, second = load({"MODELS": str(tmp_path / "models.toml"), "GEMMA_KEY": "x"})
        assert (first.model, second.model) == ("gemma-4-12b", "qwen3.5-9b")
    assert second.ears is first
    monkeypatch.setattr("openpersist.server.words._load", lambda folder, threads: (folder, threads))
    [only] = load({"MODELS": with_words})
    assert only.model == "gemma-4-12b"
    assert only.ears.follow
    monkeypatch.setattr("openpersist.server.tiny.Recognizer", lambda *about: about)
    [only] = load({"MODELS": with_tiny + '["gemma-4-12b"]\nurl = "http://a"\nears = "speech"'})
    assert only.ears._recognizer.result()[1] == "de"
    monkeypatch.setattr("openpersist.server.voice._load", lambda *how: how)
    [only] = load({"MODELS": with_voice})
    assert only.voice


def test_the_docs_name_the_same_options_for_vllm_as_the_program():
    text = (DOCS / "server.md").read_text(encoding="utf-8")
    assert [flags for flags in platforms.VLLM_FLAGS.values() if f"`{flags}`" not in text] == []


def test_the_docs_list_the_models_that_can_be_downloaded():
    table = (
        (DOCS / "models.md").read_text(encoding="utf-8").split("## Which one to take")[1].split("\n## ")[0]
    )
    assert set(re.findall(r"^\| `([^`]+)`", table, re.MULTILINE)) == set(LISTED)


@pytest.mark.parametrize("page", ["README.md", "skills/openpersist/SKILL.md", "docs"])
def test_every_model_that_is_named_can_be_downloaded(page):
    place = DOCS.parent / page
    for file in place.glob("*.md") if place.is_dir() else [place]:
        named = re.findall(
            r"`((?:gemma-4|qwen[\d.]+|ministral-\d)-[\w.-]+)`", file.read_text(encoding="utf-8")
        )
        assert set(named) <= set(LISTED), file.name
