"""oma-use's own client for the page in front: it asks with a picture, types while the answer is still being written, takes
several actions from one answer, and asks again after an answer that is no action. No browser and no screen."""

import os
import sys
import threading
import time
from pathlib import Path

repo = Path(sys.argv[1])
os.environ["HOME"] = str(Path(os.environ["SETTINGS"]).parent)
os.environ["OPENAI_API_KEY"] = "none"
sys.path.insert(0, str(repo / "lib"))
import oma_use_cdp_live as live
import oma_use_openpersist as ours
from oma_use_runner import load_vlm_config

config = load_vlm_config()
url, model, key, _ = live._resolve_live_vlm_endpoint(config)
assert url.endswith("/v1") and model == "test", (url, model)
frame = (Path(os.environ["FILES"]) / "frame.jpg").read_bytes()


def client(**more):
    return live.LiveCuaVlmClient(
        url, model, key, max_tokens=live.CHAIN_TOKENS, compact=True, stream=True, **more
    )


one = client()
got = one.next_action("Goal: export it\nUI: Export(414,632)", frame, 1000, 1000)
assert (got["action"], got["x"], got["y"]) == ("click", 414, 632), got

typed = []
got = one.next_action(
    "Goal: fill in the form", frame, 1000, 1000, chain=True,
    on_type_start=lambda prefix: True, on_text_chunk=lambda text: typed.append(text) or True,
)  # fmt: skip
assert "".join(typed) == "Ann" and len(typed) > 1, typed  # while the answer was being written
assert [(a["action"], a.get("text")) for a in got["_batch"]] == [("click_type", "Oslo"), ("click", None)], got

got = one.next_action("Goal: finish", frame, 1000, 1000)  # the first answer is none, so it asks again
assert got["action"] == "done", got
assert one.carried_out("export it", "clicked Export")

two, trouble = client(), []


def left():
    try:
        two.next_action("Goal: wait", frame, 1000, 1000)
    except Exception as error:  # noqa: BLE001
        trouble.append(str(error))


thread = threading.Thread(target=left)
thread.start()
time.sleep(1)
two.abandon()  # the person says stop
thread.join(2)
assert not thread.is_alive() and trouble == ["let go of"], trouble

got = client().next_action("Goal: go on", frame, 1000, 1000)
assert got["action"] == "scroll", got
print({rules[-1][:20]: len(chats) for rules, chats in ours._chats.items()})
print("FINISHED")
