# Run a server

There are two ways to run openpersist yourself. Both keep everything on your own machines.

| | `openpersist up` | `openpersist-server` |
| --- | --- | --- |
| For | One person, on one computer | [A model server that you already have](models.md#a-model-server-that-already-runs), such as vLLM for several sessions at once |
| Runs the model | Yes, or uses one that is [here already](models.md#on-your-own-computer) or [elsewhere](models.md#a-model-server-that-already-runs) | No, you point it at one |
| Settings | Options on the command line | Environment variables |

## `openpersist up`

| Option | Meaning |
| --- | --- |
| `--model NAME` | One of those that `openpersist models` lists, or the path of a `.gguf` file. Without it, the best one that is here |
| `--at URL` | [A model that runs elsewhere](models.md#a-model-server-that-already-runs). `ENGINE_KEY` is its key |
| `--ears NAME` | [What writes speech down](models.md#write-speech-down-while-it-is-spoken): `nemotron-3.5` if left out, `fastconformer`, or `none` |
| `--ahead`, `--no-ahead` | [Reads each picture as it arrives](#answers-that-start-sooner), or not. Without either, it does on an NVIDIA card with 16 GB or more, if there is room |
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

`sessions.db` in it holds the saved sessions, `models` the models, `speech` the one that writes speech down, and `model.log` what llama.cpp says. Delete the folder and all of it is gone.

It listens only to programs on this computer.

## `openpersist-server`

[Models](models.md#a-model-server-that-already-runs) shows how to start it. These are all its settings:

| Variable | Meaning | If left out |
| --- | --- | --- |
| `ENGINE` | `vllm`, `llama.cpp`, `ollama`, `lm-studio`, `openai` or `vllm-inkling` | `vllm` |
| `ENGINE_URL` | The address of the model server, without `/v1` | needed |
| `ENGINE_KEY` | Its key | none |
| `ENGINE_SESSION_HEADER` | A header that keeps a session on the same one of several model servers | none |
| `ENGINE_SLEEPS` | `1` if its GPU stops while nobody uses it. Each new connection then wakes it. In `MODELS`: `sleeps = true` | no |
| `MODEL` | The model's name, for the model server and for apps | needed |
| `HEARS` | `1` if the model takes sound | no |
| `MODELS` | A file with [several models](models.md#several-models-on-one-server), or the text of one where you can't have a file. In place of all of the above | none |
| `MAX_SESSIONS` | Sessions at once | `4` |
| `ORIGINS` | Web pages that may connect, with spaces between them | none |
| `SESSIONS_FILE` | Where sessions are saved | `sessions.db` |
| `ICE_SERVERS` | For [WebRTC](#webrtc): STUN and TURN servers, as JSON in the form that browsers take | none |
| `SERVER_KEY` | [A key](#put-it-on-the-internet) that everyone needs, at least 16 characters. `openpersist up` takes it too | none, and everyone may connect |
| `HOST`, `PORT` | Where it listens | `127.0.0.1`, `8080` |
| `MAX_FRAMES`, `KEEP_FRAMES` | For [the browser agent](browser.md) only: frames in the prompt before old ones become notes, and how many stay | `6`, `2` |

## Addresses

| | |
| --- | --- |
| `ws://.../v1/realtime?model=NAME` | [The live connection](protocol.md) |
| `POST /v1/realtime/calls?model=NAME` | The same [over WebRTC](protocol.md#over-webrtc) |
| `GET /v1/models` | The models, and what each takes |
| `GET /health` | `ok` while the server runs |

## Answers that start sooner

The model can read each new picture as it arrives, so that an answer only waits for your words. `openpersist up` does this by itself with its own model on an NVIDIA card with 16 GB or more, if there is room. `--ahead` turns it on elsewhere, and `--no-ahead` turns it off. Works with llama.cpp and vLLM. For `openpersist-server`, set `ENGINE_AHEAD=1`, or `ahead = true` for a model in `MODELS`.

Median time until the answer begins:

| | Without | Reading ahead |
| --- | --- | --- |
| RTX 4080, `gemma-4-12b`, the picture has been there for a second or two | 0.21 s | 0.12 s |
| The same, with a new picture every second | 0.15 s | 0.05 s |
| MacBook, M2 Pro, 16 GB, `gemma-4-e4b`, the picture has been there for a second or two | 1.08 s | 0.21 s |
| The same, with a new picture every second | 0.94 s | 0.22 s |

It also reads pictures that no answer needs. With one every second, that kept the RTX 4080 busy for 19% of the time, and the MacBook for 86%. On a computer that is short of memory, it takes about 2 GB more than `openpersist up` otherwise does. A picture that arrives together with the question gains nothing.

## WebRTC

Install openpersist with it, which adds about 120 MB. `openpersist up` and `openpersist-server` then both offer it:

```
uv tool install "openpersist[webrtc]"
```

All sessions share one UDP port, with the same number as the server's own: 8080, unless you chose another. The port opens with the first such session, on all of the computer's addresses, but only clients that opened a session get through.

- **On your own computer:** nothing to set up.
- **On a server elsewhere:** let UDP port 8080 in. With Docker, add `-p 8080:8080/udp`.
- **Where no UDP gets in**, as at Railway or Render: name a TURN server, which passes everything on. Clients need no setting for it.

  ```
  ICE_SERVERS=[{"urls": ["turns:turn.example.com:443?transport=tcp"], "username": "...", "credential": "..."}]
  ```

Unpacking the video takes about 9% of a processor core for each session, against 2% for a session with pictures.

The server tells clients to come to the name that they used for it. So that name has to lead straight to the server, and a proxy in front has to keep the `Host` header, as Caddy does. Otherwise clients go on over a WebSocket.

## Your GPU is on another computer

SSH is the shortest way to a GPU of your own, at home or rented: no key, no certificate and no open port. Start openpersist there, and keep this running where your program is:

```
ssh -N -L 8080:127.0.0.1:8080 you@gpu-computer
```

Your program then finds the server at the usual address, `ws://127.0.0.1:8080`, as if it ran on your own computer.

Is only the model there, in vLLM for example? Then bring its port here and run the rest on your own computer:

```
ssh -N -L 8000:127.0.0.1:8000 you@gpu-computer
openpersist up --at http://127.0.0.1:8000      # in a second window
```

## Put it on the internet

For an app whose users are elsewhere, on AWS for example. It takes one key, and [Caddy](https://caddyserver.com/docs/install) for `https`.

1. Make a key, and start the server with it. `openpersist up` and `openpersist-server` both take it:

   ```
   export SERVER_KEY=$(openssl rand -hex 32)
   echo $SERVER_KEY
   openpersist up
   ```

2. Point your domain at the computer, let ports 80 and 443 in, and run this beside it. Caddy gets the certificate by itself:

   ```
   sudo caddy reverse-proxy --from live.example.com --to 127.0.0.1:8080
   ```

3. Where your program runs, set the address and the same key:

   ```
   export OPENPERSIST_SERVER=wss://live.example.com
   export OPENPERSIST_KEY=the-key
   ```

Keep the key on your own servers. A web page gets [a short-lived one](web.md#keys) from your backend instead.

It is one key for all: whoever has it can use every model and open every session whose id they know. To change it, start the server with another one. Sessions that were cut off can be opened again with the new key.

## Keep it private

**Without `SERVER_KEY`, anyone who can reach the server can use it.** So leave it on `127.0.0.1`, [use SSH](#your-gpu-is-on-another-computer), or put it in a private network such as Tailscale or WireGuard.

Web pages are refused unless they bring a short-lived key, or you name them in `ORIGINS` or with `--origin`. Otherwise any site you visit could use your model.
