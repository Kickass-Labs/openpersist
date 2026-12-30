"""Large downloads, from a pretend Hugging Face."""

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from openpersist.server import fetch
from openpersist.server.fetch import PART, Failed, Fetcher, File

DATA = bytes(range(256)) * ((2 * PART + 1000) // 256)
FILE = File("https://huggingface.co/a/b/resolve/1/big.gguf", len(DATA), hashlib.sha256(DATA).hexdigest())


class Hub:
    """Leads to another address, as the real one does, and gives parts of files there."""

    def __init__(self, data=DATA):
        self.data, self.parts, self.asked, self.wrong = data, [], 0, []

    def __call__(self, request):
        if request.url.host == "huggingface.co":
            self.asked += 1
            return httpx.Response(302, headers={"location": f"https://cdn.example/{self.asked}"})
        first, last = map(int, re.findall(r"\d+", request.headers["range"]))
        if (first, last) == (0, 0):
            return httpx.Response(206, content=self.data[:1])
        self.parts.append((first, last))
        if self.wrong:
            wrong = self.wrong.pop()
            return wrong if isinstance(wrong, httpx.Response) else wrong(self.data[first : last + 1])
        return httpx.Response(206, content=self.data[first : last + 1])


@pytest.fixture
def hub(monkeypatch):
    hub, client = Hub(), httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **options: client(transport=httpx.MockTransport(hub), **options)
    )
    monkeypatch.setattr(fetch, "LONGEST", 1)  # no pauses
    return hub


def test_a_large_file_comes_in_parts_and_its_address_is_asked_for_once(hub, tmp_path):
    to = Fetcher().get(FILE, tmp_path / "blobs" / "big")
    assert to.read_bytes() == DATA
    assert sorted(hub.parts) == [(0, PART - 1), (PART, 2 * PART - 1), (2 * PART, len(DATA) - 1)]
    assert hub.asked == 1
    assert [file.name for file in to.parent.iterdir()] == ["big"]


def test_what_goes_wrong_on_the_way_is_tried_again(hub, tmp_path):
    hub.wrong = [
        httpx.Response(429),
        httpx.Response(403),  # the address holds no longer
        lambda part: httpx.Response(206, content=part[:1000]),  # it breaks off
    ]
    assert Fetcher().get(FILE, tmp_path / "big").read_bytes() == DATA
    assert hub.asked == 2
    assert len(hub.parts) == 6


def test_a_new_start_goes_on_where_the_last_one_broke_off(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "AT_ONCE", 1)
    fetcher = Fetcher()
    whole = Hub.__call__

    def stops(self, request):
        if len(self.parts) == 2:
            fetcher.stop()
        return whole(self, request)

    monkeypatch.setattr(Hub, "__call__", stops)
    with pytest.raises(Failed):
        fetcher.get(FILE, tmp_path / "big")
    assert not (tmp_path / "big").exists()
    assert 0 < fetch.so_far(tmp_path / "big.partly") < FILE.size
    hub.parts = []
    monkeypatch.setattr(Hub, "__call__", whole)
    assert Fetcher().get(FILE, tmp_path / "big").read_bytes() == DATA
    assert len(hub.parts) < 3


def test_a_file_that_is_not_the_published_one_is_not_kept(hub, tmp_path):
    hub.data = bytes(len(DATA))
    with pytest.raises(Failed, match="did not arrive as it was published"):
        Fetcher().get(FILE, tmp_path / "big")
    assert not list(tmp_path.iterdir())


def test_it_says_how_long_it_still_takes(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "TELL", -1)
    said = []
    Fetcher(said.append).get(FILE, tmp_path / "big")
    assert re.fullmatch(r"  0\.0 of 0\.0 GB, \d+ (s|min) left", said[0])


GEMMA = [
    "MTP/mtp-gemma-4-E2B-it-F16.gguf",
    "gemma-4-E2B-it-Q4_K_M.gguf",
    "gemma-4-E2B-it-UD-Q2_K_XL.gguf",
    "gemma-4-E2B-it-UD-Q4_K_XL.gguf",
    "mmproj-BF16.gguf",
    "mmproj-F16.gguf",
    "mmproj-F32.gguf",
    "mtp-gemma-4-E2B-it.gguf",
]
QWEN = [
    "UD-IQ4_XS/Qwen4-UD-IQ4_XS-00001-of-00002.gguf",
    "UD-IQ4_XS/Qwen4-UD-IQ4_XS-00002-of-00002.gguf",
    "UD-Q8/Qwen4-UD-Q8-00001-of-00002.gguf",
    "imatrix.gguf",
    "mmproj-F16.gguf",
]


@pytest.mark.parametrize(
    ("names", "kind", "helper", "chosen"),
    [
        (GEMMA, "UD-Q4_K_XL", False, [GEMMA[3], "mmproj-BF16.gguf"]),
        (GEMMA, "UD-Q4_K_XL", True, [GEMMA[3], "mmproj-BF16.gguf", "mtp-gemma-4-E2B-it.gguf"]),
        (QWEN, "UD-IQ4_XS", False, [*QWEN[:2], "mmproj-F16.gguf"]),
        (QWEN, "Q5_K_M", False, []),
    ],
)
def test_it_takes_the_files_that_llama_cpp_takes(monkeypatch, names, kind, helper, chosen):
    files = [{"rfilename": name, "lfs": {"size": 1, "sha256": "ab"}} for name in names]
    about = httpx.Response(
        200, json={"sha": "1a2b", "siblings": files}, request=httpx.Request("GET", "https://a")
    )
    monkeypatch.setattr(httpx, "get", lambda *a, **options: about)
    assert [file.name for file in fetch.files_of(f"maker/model:{kind}", helper)] == chosen


@pytest.mark.parametrize("links", [True, False])
def test_a_model_lies_where_llama_cpp_looks_for_it(hub, tmp_path, monkeypatch, links):
    monkeypatch.setattr(fetch, "files_of", lambda *_: [replace(FILE, name="big.gguf")])
    if not links:

        def refuse(*_):
            raise OSError("a privilege is not held by the client")

        monkeypatch.setattr(Path, "symlink_to", refuse)
    for _ in range(2):
        fetch.model(Fetcher(), "a/b:Q4", False, tmp_path)
        assert (tmp_path / "models--a--b/snapshots/1/big.gguf").read_bytes() == DATA
    assert len(hub.parts) == 3


def test_a_refused_question_is_asked_again(monkeypatch):
    monkeypatch.setattr(fetch, "LONGEST", 1)
    asked = httpx.Request("GET", "https://huggingface.co")
    answers = [
        httpx.Response(429, request=asked),
        httpx.Response(200, json={"sha": "1a2b", "siblings": []}, request=asked),
    ]
    monkeypatch.setattr(httpx, "get", lambda *a, **options: answers.pop(0))
    assert fetch.files_of("maker/model:Q4", False) == []
    assert not answers
