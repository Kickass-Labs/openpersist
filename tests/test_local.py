"""`openpersist up`, with a made-up llama.cpp in place of the real one."""

import argparse
import asyncio
import contextlib
import functools
import hashlib
import io
import os
import signal
import socket
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
import zipfile
from types import SimpleNamespace

import httpx
import pytest
from test_words import Recognizer

import openpersist
from openpersist import main
from openpersist.server import local
from openpersist.server.engine import EngineError
from openpersist.server.fetch import PART, Failed, Fetcher
from openpersist.server.local import Computer, Problem
from openpersist.server.voice import Voice
from openpersist.server.words import Words

ASSETS = list(local.PROGRAMS)


@functools.cache  # an archive holds the time it was made, so a second one would have another checksum
def packed(name: str) -> bytes:
    """An archive as llama.cpp publishes it: programs at the top on Windows, in a folder elsewhere."""
    out = io.BytesIO()
    if name.endswith(".zip"):
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("cudart64.dll" if name.startswith("cudart") else "llama-server.exe", name)
    else:
        with tarfile.open(fileobj=out, mode="w:gz") as t:
            info = tarfile.TarInfo(f"llama-{local.BUILD}/llama-server")
            info.size, info.mode = len(name), 0o755
            t.addfile(info, io.BytesIO(name.encode()))
    return out.getvalue()


@pytest.fixture
def release(monkeypatch):
    """GitHub, with one release. Returns the names of the files that were downloaded, and what each contains."""
    files, taken = {name: packed(name) for name in ASSETS}, []
    for name, data in files.items():
        monkeypatch.setitem(local.PROGRAMS, name, (len(data), hashlib.sha256(data).hexdigest()))

    def answer(request):
        assert str(request.url).startswith("https://github.com/")  # its API answers only 60 times an hour
        name = request.url.path.rpartition("/")[2]
        if request.headers["range"] != "bytes=0-0":  # that only asks where the file is
            taken.append(name)
        return httpx.Response(200, content=files[name])

    client = httpx.Client
    monkeypatch.setattr(
        local.httpx, "Client", lambda **options: client(transport=httpx.MockTransport(answer), **options)
    )
    return files, taken


@pytest.mark.parametrize(
    ("computer", "names"),
    [
        (Computer("Windows", False, "RTX 4080", 16, (13, 5)), ["cuda-13.5-x64", "cuda-13.5-x64"]),
        (Computer("Windows", False, "RTX 4080", 16, (12, 8)), ["cuda-12.4-x64", "cuda-12.4-x64"]),
        (Computer("Windows", False, "GTX 970", 4, (11, 0)), ["win-vulkan-x64"]),
        (Computer("Windows", False), ["win-vulkan-x64"]),
        (Computer("Darwin", True, "Apple M2 Pro", 16), ["macos-arm64"]),
        (Computer("Linux", False), ["ubuntu-vulkan-x64"]),
    ],
)
def test_each_computer_gets_its_own_program_once(release, tmp_path, computer, names):
    _, taken = release
    program = local.llama_server(computer, tmp_path, Fetcher())
    assert program.is_file()
    assert len(taken) == len(names)
    assert all(name in file for name, file in zip(names, taken, strict=True))
    assert local.llama_server(computer, tmp_path, Fetcher()) == program
    assert len(taken) == len(names)


def test_a_damaged_download_is_refused_and_not_kept(release, tmp_path):
    files, _ = release
    [name] = Computer("Windows", False).files()
    whole, files[name] = files[name], bytes(len(files[name]))
    with pytest.raises(Failed, match="did not arrive"):
        local.llama_server(Computer("Windows", False), tmp_path, Fetcher())
    files[name] = whole
    assert local.llama_server(Computer("Windows", False), tmp_path, Fetcher()).is_file()


def test_a_stopped_download_of_llama_cpp_goes_on(release, tmp_path):
    """There are two archives for NVIDIA cards, of 800 MB together."""
    files, taken = release
    computer = Computer("Windows", False, "RTX 4080", 16, (13, 5))
    _, second = computer.files()
    whole, files[second] = files[second], bytes(len(files[second]))
    with pytest.raises(Failed):
        local.llama_server(computer, tmp_path, Fetcher())
    files[second] = whole
    taken.clear()
    assert local.llama_server(computer, tmp_path, Fetcher()).is_file()
    assert taken == [second]
    assert [place.name for place in (tmp_path / "llama.cpp").iterdir()] == [
        f"{local.BUILD}-win-cuda-13-x64-zip"
    ]


def test_only_what_is_left_to_download_is_announced(tmp_path):
    asked = argparse.Namespace(ears="nemotron-3.5", voice="none", folder=tmp_path)
    [(all_of_it, _)] = local._speech_downloads(asked)
    unfinished = tmp_path / "speech" / f"unfinished-{local.EARS['nemotron-3.5'].folder}"
    unfinished.mkdir(parents=True)
    (unfinished / "encoder.int8.onnx.partly").touch()
    (unfinished / "encoder.int8.onnx.parts").write_text("0\n5\n7\n")
    [(left, _)] = local._speech_downloads(asked)
    assert round((all_of_it - left) * 1e9) == pytest.approx(3 * PART, abs=100)


@pytest.mark.skipif(
    sys.platform != "win32", reason="elsewhere, a signal lets the program stop the model itself"
)
def test_the_model_does_not_outlive_a_program_that_windows_ends(tmp_path):
    begin = """
        import sys, time
        from pathlib import Path
        from openpersist.server.local import ModelProcess
        model = ModelProcess([sys.executable, "-c", "import time; time.sleep(60)"], "", Path(sys.argv[1]))
        model._start()
        print(model._process.pid, flush=True)
        time.sleep(60)
    """
    ours = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(begin), tmp_path], stdout=subprocess.PIPE, text=True
    )
    model = ours.stdout.readline().strip()

    def runs() -> bool:
        listed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {model}"], check=True, capture_output=True, text=True
        )
        return model in listed.stdout

    assert runs()
    ours.kill()
    ours.wait()
    for _ in range(50):
        if not runs():
            return
        time.sleep(0.1)
    pytest.fail("the model still runs")


@pytest.mark.parametrize(
    ("computer", "model"),
    [
        (Computer("Windows", False, "RTX 4080", 15.99), "gemma-4-12b"),
        (Computer("Windows", False, "RTX 4060", 8188 / 1024), "gemma-4-e4b"),
        (Computer("Windows", False), "gemma-4-e2b"),
        (Computer("Darwin", True, "Apple M2 Pro", 16), "gemma-4-e4b"),
        (Computer("Darwin", True, "Apple M4 Max", 64), "gemma-4-12b"),
    ],
)
def test_the_model_suits_the_computer(computer, model):
    assert computer.model() == model


def test_what_nvidia_says_is_understood(monkeypatch):
    said = {
        True: "NVIDIA GeForce RTX 4080, 16376, 13540",
        False: "| Driver Version: 591.1    CUDA UMD Version: 13.3 |",
    }
    monkeypatch.setattr(local.platform, "system", lambda: "Windows")
    monkeypatch.setattr(local.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(local, "_output", lambda *command: said[len(command) > 1])
    computer = local.this_computer()
    assert (computer.gpu, round(computer.memory), computer.cuda) == ("NVIDIA GeForce RTX 4080", 16, (13, 3))
    assert round(computer.free) == 13


@pytest.mark.parametrize(("free", "fast"), [(13.2, True), (9, False), (0, False)])
def test_the_fast_way_is_only_taken_with_room_for_it(free, fast):
    command = local.command("llama-server", local.MODELS["gemma-4-12b"], 1, free)
    assert ("--swa-full" in command) == fast
    assert command[command.index("--parallel") + 1] == "2"


@pytest.mark.parametrize(
    ("computer", "name", "helped"),
    [
        (Computer("Windows", False, "RTX 4080", 15.99, free=13.2), "gemma-4-12b", True),
        (Computer("Windows", False, "RTX 4080", 15.99, free=11.2), "gemma-4-12b", False),  # enough without it
        (Computer("Windows", False, "RTX 4080", 15.99, free=13.2), "qwen3.5-9b", False),  # has none
        (Computer("Darwin", True, "Apple M4 Max", 64, free=32), "gemma-4-12b", False),  # not measured
        (Computer("Linux", False), "gemma-4-e4b", False),
    ],
)
def test_the_small_model_that_guesses_needs_a_card_with_room(computer, name, helped):
    model = local.MODELS[name]
    assert local.helps(computer, model) == helped
    assert ("draft-mtp" in local.command("llama-server", model, 1, computer.free, helped)) == helped


@pytest.mark.parametrize(
    ("computer", "ahead"),
    [
        (Computer("Windows", False, "RTX 4080", 15.99, free=13.2), True),
        (Computer("Windows", False, "RTX 4080", 15.99, free=9), False),  # other programs hold the rest
        (Computer("Linux", False, "RTX 4060", 8, free=7.5), False),
        (Computer("Linux", False), False),
        (Computer("Darwin", True, "Apple M4 Max", 64, free=32), False),
    ],
)
def test_pictures_are_read_ahead_by_default_only_on_a_big_card_with_room(computer, ahead):
    assert local.reads_ahead(computer, local.MODELS[computer.model()]) == ahead


LLAMA = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if os.path.exists("no-helper") and "draft-mtp" in sys.argv:
    sys.exit("model doesn't contain MTP layers")

class Model(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        about = {"build_info": "b1", "modalities": {"vision": True, "audio": "--mmproj" in sys.argv}}
        about |= {"chat_template_caps": {"supports_tools": True}, "data": [{"id": "/models/My-Model-Q4.gguf"}]}
        self.wfile.write(json.dumps(about).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "stop now" in json.dumps(body["messages"][-1]) and not os.path.exists("stopped"):
            open("stopped", "w").close()
            os._exit(1)
        self.send_response(200)
        self.end_headers()
        delta = {"content": "Hello."}
        if "report_colors" in json.dumps(body.get("tools", [])):
            call = {"name": "report_colors", "arguments": '{"left": "yellow", "right": "red"}'}
            delta = {"tool_calls": [{"index": 0, "function": call}]}
        event = {"choices": [{"delta": delta}]}
        self.wfile.write(f"data: {json.dumps(event)}\\n\\ndata: [DONE]\\n\\n".encode())

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Model).serve_forever()
"""


@pytest.fixture
def program(tmp_path, monkeypatch):
    """Stands in for llama-server. Python runs it, because Windows can't run a script by itself."""
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "llama.py"
    script.write_text(textwrap.dedent(LLAMA), encoding="utf-8")
    real = local.command
    monkeypatch.setattr(local, "command", lambda *a: [sys.executable, str(script), *real(*a)[1:]])
    return "llama-server"


async def test_a_session_works_and_is_still_there_next_time(program, tmp_path):
    port = local._free_port()
    server = f"ws://127.0.0.1:{port}"
    async with (
        local.running("gemma-4-e2b", port, tmp_path, program, []),
        openpersist.connect("gemma-4-e2b", server=server) as live,
    ):
        assert await live.ask("Hi") == "Hello."
        session = live.id
    async with (
        local.running("gemma-4-e2b", port, tmp_path, program, []),
        openpersist.connect("gemma-4-e2b", server=server, session=session) as live,
    ):
        assert await live.ask("Still there?") == "Hello."


async def test_a_model_starts_without_its_small_one_if_that_is_missing(program, tmp_path, capsys):
    (tmp_path / "no-helper").touch()  # as when the computer is offline
    port = local._free_port()
    async with (
        local.running("gemma-4-12b", port, tmp_path, program, [], helped=True),
        openpersist.connect("gemma-4-12b", server=f"ws://127.0.0.1:{port}") as live,
    ):
        assert await live.ask("Hi") == "Hello."
    assert "without the small model" in capsys.readouterr().out


async def test_a_model_file_that_is_already_here_is_used(program, tmp_path):
    file, port = tmp_path / "My-Model-Q4.gguf", local._free_port()
    file.touch()
    with pytest.raises(Problem, match="needs its mmproj file"):
        async with local.running(str(file), port, tmp_path, program, []):
            pass
    (tmp_path / "mmproj-F16.gguf").touch()
    async with local.running(str(file), port, tmp_path, program, []):
        async with httpx.AsyncClient() as http:
            [listed] = (await http.get(f"http://127.0.0.1:{port}/v1/models")).json()["data"]
        assert listed["id"] == "My-Model-Q4"
        assert "audio" in listed["input_modalities"]
        async with openpersist.connect("My-Model-Q4", server=f"ws://127.0.0.1:{port}") as live:
            assert await live.ask("Hi") == "Hello."


@pytest.mark.skipif(os.name != "posix", reason="Windows lets not everyone make links")
def test_a_model_is_looked_for_where_its_link_is(tmp_path):
    """Hugging Face's cache has links with the real names side by side, and the files under numbers elsewhere."""
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "1a2b").touch()
    link = tmp_path / "My-Model-Q4.gguf"
    link.symlink_to(tmp_path / "blobs" / "1a2b")
    _, model = local.find(str(link))
    assert model.weights == link


@pytest.mark.skipif(os.name != "posix", reason="Windows has other signals")
@pytest.mark.parametrize(
    ("how", "ignored"),
    [("SIGTERM", ""), ("SIGHUP", ""), ("SIGINT", ""), ("SIGTERM", "SIGINT"), ("SIGTERM", "SIGHUP")],
)
def test_the_model_does_not_outlive_the_program(how, ignored, tmp_path):
    """Scripts start programs in the background with SIGINT ignored, and `nohup` does that with SIGHUP."""

    def begin():
        for name in ("SIGTERM", "SIGHUP", "SIGINT"):
            signal.signal(getattr(signal, name), signal.SIG_IGN if name == ignored else signal.SIG_DFL)

    fake, port = tmp_path / "llama-server", local._free_port()
    noted = f"import os\nopen({str(tmp_path / 'pid')!r}, 'w').write(str(os.getpid()))\n"
    fake.write_text(f"#!{sys.executable}\n{noted}{textwrap.dedent(LLAMA)}", encoding="utf-8")
    fake.chmod(0o755)
    here = tmp_path / "models/models--unsloth--gemma-4-E2B-it-GGUF/snapshots/1a2b"
    here.mkdir(parents=True)
    (here / "gemma-4-E2B-it-UD-Q4_K_XL.gguf").touch()  # so that nothing is downloaded
    options = [
        "--model",
        "gemma-4-e2b",
        "--port",
        str(port),
        "--folder",
        tmp_path,
        "--llama-server",
        fake,
        "--ears",
        "none",
    ]
    up = subprocess.Popen(
        [sys.executable, "-m", "openpersist.main", "up", *options],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        text=True,
        preexec_fn=begin,  # noqa: PLW1509
    )
    try:
        assert any("Ready" in line for line in up.stdout)
        if ignored:
            up.send_signal(getattr(signal, ignored))
            time.sleep(0.5)
            assert up.poll() is None
        up.send_signal(getattr(signal, how))
        assert "Stopped." in up.communicate(timeout=15)[0]
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "pid").read_text()), 0)
    finally:
        up.kill()


def test_a_model_is_known_to_be_here_once_it_was_downloaded(tmp_path):
    model = local.MODELS["gemma-4-e2b"]
    place = tmp_path / "models--unsloth--gemma-4-E2B-it-GGUF/snapshots/0314792d"
    place.mkdir(parents=True)
    (place / "mmproj-BF16.gguf").touch()
    assert not local._is_here(model, tmp_path)
    (place / "gemma-4-E2B-it-UD-Q4_K_XL.gguf").touch()
    assert local._is_here(model, tmp_path)


def test_a_model_in_several_files_is_here_once_all_of_them_are(tmp_path):
    model = local.MODELS["qwen4-35b-a3b"]
    place = tmp_path / "models--unsloth--Qwen4-35B-A3B-GGUF" / "snapshots" / "abc" / "UD-IQ4_XS"
    place.mkdir(parents=True)
    for part, here in ((1, False), (2, True)):
        (place / f"Qwen4-35B-A3B-UD-IQ4_XS-0000{part}-of-00002.gguf").touch()
        assert local._is_here(model, tmp_path) is here


@pytest.mark.parametrize(("free", "begun", "fits"), [(4.5, 0, False), (5.5, 0, True), (4.5, 1e9, True)])
def test_a_full_disk_is_said_before_the_model_is_downloaded(monkeypatch, tmp_path, capsys, free, begun, fits):
    monkeypatch.setattr(local, "_size", lambda place: begun)
    monkeypatch.setattr(local.shutil, "disk_usage", lambda place: SimpleNamespace(free=free * 1e9))
    monkeypatch.setattr(local.sys, "platform", "linux")
    if fits:
        return local._see_that_it_fits(local.MODELS["gemma-4-e2b"], tmp_path / "new")
    with pytest.raises(Problem, match=r"needs 5 GB, and 4\.5 GB is free"):
        local._see_that_it_fits(local.MODELS["gemma-4-e2b"], tmp_path / "new")
    monkeypatch.setattr(local.sys, "platform", "darwin")  # there it can turn out to fit
    local._see_that_it_fits(local.MODELS["gemma-4-e2b"], tmp_path / "new")
    assert "may be too full" in capsys.readouterr().out


async def test_a_model_that_stops_is_started_again_and_the_answer_still_comes(program, tmp_path):
    port = local._free_port()
    async with (
        local.running("gemma-4-e2b", port, tmp_path, program, []),
        openpersist.connect("gemma-4-e2b", server=f"ws://127.0.0.1:{port}") as live,
    ):
        assert await live.ask("stop now") == "Hello."
    assert (tmp_path / "stopped").exists()


async def test_a_model_that_cannot_start_says_why(monkeypatch, tmp_path):
    code = "import sys; print('not enough memory'); sys.exit(1)"
    monkeypatch.setattr(local, "command", lambda *a: [sys.executable, "-c", code])
    with pytest.raises(Problem, match="not enough memory"):
        async with local.running("gemma-4-e2b", local._free_port(), tmp_path, "", []):
            pass


def test_a_port_in_use_is_said_before_anything_is_downloaded(monkeypatch, tmp_path):
    monkeypatch.setattr(local, "llama_server", lambda *a: pytest.fail("it went on"))
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(SystemExit, match=f"Port {port} is in use"):
            local.main(["--port", str(port), "--folder", str(tmp_path)])
    assert not local._in_use(port)


@pytest.mark.parametrize("typed", [[], ["--help"]])
def test_the_bare_command_says_how_to_start(typed, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["openpersist", *typed])
    main.main()
    assert "openpersist up" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows needs it")
def test_the_service_goes_before_other_programs_but_the_model_server_does_not():
    show = """import ctypes
kernel = ctypes.WinDLL("kernel32")
kernel.GetCurrentProcess.restype = ctypes.c_void_p
kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]
print(kernel.GetPriorityClass(kernel.GetCurrentProcess()), flush=True)
"""
    first = "from openpersist.server import local\nlocal._go_before_others()\n"
    child = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {show!r}])\n"
    done = subprocess.run(
        [sys.executable, "-c", first + show + child], capture_output=True, text=True, check=False
    )
    above_normal, normal = "32768", "32"
    assert done.stdout.split() == [above_normal, normal], done.stderr


def test_the_speech_model_is_downloaded_once(monkeypatch, tmp_path):
    taken, client = [], httpx.Client

    def answer(request):
        if request.headers["range"] != "bytes=0-0":
            taken.append(str(request.url))
        return httpx.Response(200, content=b"a b c")

    monkeypatch.setattr(
        httpx, "Client", lambda **options: client(transport=httpx.MockTransport(answer), **options)
    )
    files = {"tokens.txt": (5, hashlib.sha256(b"a b c").hexdigest())}
    small = local.SpeechModel("small", "maker/small", "1a2b", files)
    for _ in range(2):
        assert (local.speech_model(small, tmp_path, Fetcher()) / "tokens.txt").read_bytes() == b"a b c"
    assert taken == ["https://huggingface.co/maker/small/resolve/1a2b/tokens.txt"]
    assert [file.name for file in (tmp_path / "speech").iterdir()] == ["small"]


def test_where_nothing_can_write_speech_down_the_model_hears(monkeypatch, tmp_path, capsys):
    assert local._speech(Words, "none", tmp_path, None, None) is None and not capsys.readouterr().out
    monkeypatch.setattr(local.importlib.util, "find_spec", lambda name: None)
    assert local._speech(Words, "nemotron-3.5", tmp_path, None, None) is None
    assert "hear by itself" in capsys.readouterr().out
    assert local._speech(Voice, "supertonic-3", tmp_path, None, None) is None
    assert "text only" in capsys.readouterr().out


def test_a_computer_without_pokka_speaks_with_another_voice(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(local.importlib.util, "find_spec", lambda name: name == "sherpa_onnx" or None)
    assert local._best_voice() == "supertonic-3"
    assert local._speech(Voice, "pokka-mini", tmp_path, None, None) is None
    assert "text only" in capsys.readouterr().out
    monkeypatch.setattr(local.importlib.util, "find_spec", lambda name: name == "pokka" or None)
    assert local._best_voice() == "pokka-mini"


async def test_a_speech_model_that_cannot_be_had_stops_nothing(monkeypatch, program, tmp_path, capsys):
    def offline(*_):
        raise httpx.ConnectError("no network")

    monkeypatch.setattr(local, "speech_model", offline)
    port, here = local._free_port(), threading.Event()
    ears = local._speech(Words, "nemotron-3.5", tmp_path, None, here)
    voice = local._speech(Voice, "supertonic-3", tmp_path, None, here)
    async with (
        local.running("gemma-4-e2b", port, tmp_path, program, [], ears=ears, voice=voice) as listening,
        httpx.AsyncClient() as http,
    ):
        assert not listening.done()  # the model goes first
        here.set()
        await listening
        with pytest.raises(EngineError):
            await voice.loaded()
        await asyncio.sleep(0.05)  # nothing waits for the voice
        [listed] = (await http.get(f"http://127.0.0.1:{port}/v1/models")).json()["data"]
        assert "audio" in listed["input_modalities"]  # Gemma hears by itself
        assert listed["output_modalities"] == ["text"]
    assert capsys.readouterr().out.count("no network") == 2


async def test_with_ears_the_model_gets_no_sound(program, tmp_path):
    port = local._free_port()
    words = Words("", "words", recognizer=Recognizer())
    async with (
        local.running("gemma-4-e2b", port, tmp_path, program, [], ears=words),
        httpx.AsyncClient() as http,
    ):
        [listed] = (await http.get(f"http://127.0.0.1:{port}/v1/models")).json()["data"]
        assert "audio" in listed["input_modalities"]
    assert words._pool._shutdown


def test_a_model_that_stays_partly_on_the_disk_is_measured_by_the_rest():
    qwen = local.MODELS["qwen4-35b-a3b"]
    assert qwen.size < qwen.download
    assert Computer("Linux", False, "RTX 4090", 24).fits(qwen.size)
    assert not Computer("Linux", False, "RTX 4080", 16).fits(qwen.size)
    command = local.command("llama-server", qwen, 1, free=0)
    assert command[command.index("--lazy-mode") + 1] == "on"
    assert "--lazy-mode" not in local.command("llama-server", local.MODELS["gemma-4-12b"], 1, free=0)


@pytest.mark.parametrize("later", [True, False])
async def test_a_speech_model_that_is_still_coming_holds_nobody_up(capsys, later):
    here, listening = threading.Event(), asyncio.get_running_loop().create_future()

    @contextlib.asynccontextmanager
    async def service():
        yield listening

    serving = asyncio.create_task(local._serve(service(), 8080, "gemma", here, later))
    await asyncio.sleep(0.01)
    assert here.is_set()  # it may be downloaded now
    assert ("Ready" in capsys.readouterr().out) == later
    listening.set_result(None)
    await asyncio.sleep(0.01)
    assert ("It takes speech too now." if later else "Ready") in capsys.readouterr().out
    serving.cancel()


NO_LIBRARY = "echo 'error while loading shared libraries: libgomp.so.1: cannot open' >&2; exit 127"
NONE = "echo 'Available devices:'; echo '  (none)'"
ONE = "echo 'Available devices:'; echo '  Vulkan0: RTX 4080'"


@pytest.mark.skipif(os.name != "posix", reason="only Linux needs it")
@pytest.mark.parametrize(
    ("script", "gpu", "says"),
    [
        (NO_LIBRARY, "", "sudo apt install libgomp1 libvulkan1"),
        (NONE, "RTX 4080", "RTX 4080 can't be used yet"),
        (NONE, "", None),
        (ONE, "RTX 4080", None),
    ],
)
def test_what_a_bare_linux_lacks_is_said_before_the_model_is_downloaded(tmp_path, script, gpu, says):
    program = tmp_path / "llama-server"
    program.write_text(f"#!/bin/sh\n{script}\n")
    program.chmod(0o755)
    with pytest.raises(Problem, match=says) if says else contextlib.nullcontext():
        local._see_that_it_runs(program, Computer("Linux", False, gpu))
