# Run a server

There are two ways to run openpersist yourself. Both keep everything on your own machines.

| | `openpersist up` | `openpersist-server` |
| --- | --- | --- |
| For | One person, on one computer | A model server that you already have, or [Docker](models.md#with-vllm-for-several-sessions-at-once) |
| Runs the model | Yes, and downloads it | No, you point it at one |
| Settings | Options on the command line | Environment variables |

## `openpersist up`

| Option | Meaning |
| --- | --- |
| `--model NAME` | [Another model](models.md) than the one that suits this computer, or the path of a `.gguf` file |
| `--port 8080` | Where programs connect |
| `--folder PATH` | Where downloads and saved sessions go |
| `--llama-server PROGRAM` | Your own llama.cpp, instead of a download |
| `--origin URL` | A web page that may connect, such as `http://localhost:3000`. Can be given several times |

Without `--folder`, everything is here:

| | |
| --- | --- |
| Windows | `%LOCALAPPDATA%\openpersist` |
| Mac | `~/Library/Application Support/openpersist` |
| Linux | `~/.local/share/openpersist` |

`sessions.db` in it holds the saved sessions, `models` the models, and `model.log` what llama.cpp says. Delete the folder and all of it is gone.

It listens only to programs on this computer.

## `openpersist-server`

[Models](models.md#a-model-server-that-already-runs) shows how to start it. These are all its settings:

| Variable | Meaning | If left out |
| --- | --- | --- |
| `ENGINE` | `vllm`, `llama.cpp` or `vllm-inkling` | `vllm` |
| `ENGINE_URL` | The address of the model server, without `/v1` | needed |
| `ENGINE_KEY` | Its key | none |
| `ENGINE_SESSION_HEADER` | A header that keeps a session on the same one of several model servers | none |
| `MODEL` | The model's name, for the model server and for apps | needed |
| `HEARS` | `1` if the model takes sound | no |
| `MODELS` | A file with [several models](models.md#several-models-on-one-server), in place of all of the above | none |
| `MAX_SESSIONS` | Sessions at once | `4` |
| `ORIGINS` | Web pages that may connect, with spaces between them | none |
| `SESSIONS_FILE` | Where sessions are saved | `sessions.db` |
| `HOST`, `PORT` | Where it listens | `127.0.0.1`, `8080` |
| `MAX_FRAMES`, `KEEP_FRAMES` | For [the browser agent](browser.md) only: frames in the prompt before old ones become notes, and how many stay | `6`, `2` |

## Addresses

| | |
| --- | --- |
| `ws://.../v1/realtime?model=NAME` | [The live connection](protocol.md) |
| `GET /v1/models` | The models, and what each takes |
| `GET /health` | `ok` while the server runs |

## Keep it private

**This server has no keys.** Anyone who can reach it can use it, so leave it on `127.0.0.1`. If other computers need it, put it in a private network such as Tailscale or WireGuard, or behind a proxy that checks who is asking and adds `https`.

Web pages are refused unless you name them in `ORIGINS` or with `--origin`. Otherwise any site you visit could use your model.
