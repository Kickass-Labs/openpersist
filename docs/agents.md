# Open source agents

One command connects an agent to an open model.

For Opensky, in its folder:

```
openpersist connect opensky
```

It prints how to start the agent.

## Before you connect

The [quick start](start.md) shows both parts.

1. Install openpersist: `uv tool install openpersist`
2. Leave `openpersist up` running in another window. For [a server somewhere else](server.md#put-it-on-the-internet), set `OPENPERSIST_SERVER` and `OPENPERSIST_KEY` instead.

## Choose your agent

| Agent | Runs on |
| --- | --- |
| [Freefall](#freefall) | Windows, Mac |
| [TerpPilot](#terppilot) | Windows |
| [OpenUltron](#openultron) | Windows |
| [Open Skydive, by Anil-matcha](#open-skydive-by-anil-matcha) | Mac |
| [StarDive](#stardive) | Mac |
| [DeskDive](#deskdive) | Windows, Mac, Linux |
| [Dive Makeup](#dive-makeup) | Windows, Mac, Linux |
| [MiniSkydive](#miniskydive) | Windows, Mac, Linux |
| [Opensky](#opensky) | Windows, Mac, Linux |
| [AnyDive](#anydive) | Windows, Mac, Linux |
| [Jiwa](#jiwa) | Windows, Mac |
| [Opendive, by elreco](#opendive-by-elreco) | Windows, Mac, Linux |
| [Opendive, by BOT-HARI-01](#opendive-by-bot-hari-01) | Linux |
| [OpenSkyDrive](#openskydrive) | Mac |
| [openSkydive, by ThinkFlowLab](#openskydive-by-thinkflowlab) | Windows, Mac, Linux |
| [Valen Skydive](#valen-skydive) | Windows, Mac, Linux |
| [Echo](#echo) | Windows |
| [SkydiveKit](#skydivekit) | Mac |
| [Lingyu](#lingyu) | Windows, Mac |
| [Blueski](#blueski) | Windows, Mac |
| [Benson](#benson) | Mac |
| [Wingsuit](#wingsuit) | Mac |
| [Open Voice Cursor](#open-voice-cursor) | Mac |
| [Airglide](#airglide) | Mac |
| [Notchling](#notchling) | Mac |
| [open-skydive, by Steelman](#open-skydive-by-steelman) | Mac |
| [OpenSkydive, by nafisfaysal](#openskydive-by-nafisfaysal) | Mac |
| [Glide](#glide) | Mac |
| [NanoSkydive](#nanoskydive) | Mac, Linux |
| [oma-use](#oma-use) | Linux (Omarchy) |
| [opensky, by Abhishek764](#opensky-by-abhishek764) | Windows, Mac, Linux |
| [Open Skydive, by Rikinshah787](#open-skydive-by-rikinshah787) | Mac, Linux |
| [OpenSkydive, by Nexting](#openskydive-by-nexting) | Mac |
| [Airflow](#airflow) | Mac |
| [TipTour](#tiptour) | Mac |
| [OsmoDive](#osmodive) | Mac |
| [OpenSkydive, by UllrAI](#openskydive-by-ullrai) | Mac |
| [Cloudglide](#cloudglide) | Mac |
| [Altitude](#altitude) | Mac |
| [Mindsurf](#mindsurf) | Mac |
| [Kelpie](#kelpie) | Windows, Mac |
| [Bungee](#bungee) | Mac |
| [DSDiveX](#dsdivex) | Mac |
| [Pombagira](#pombagira) | Linux |
| [Line](#line) | Windows |
| [Parachute](#parachute) | Mac, Linux |
| [OpenDive, by sahilmahendrakar](#opendive-by-sahilmahendrakar) | Mac |
| [QwenDive](#qwendive) | Windows |
| [Wingmode](#wingmode) | Windows |
| [ZeroDrag](#zerodrag) | Windows, Linux |
| [Paraglide](#paraglide) | Linux, Windows, Mac |
| [Nanodive](#nanodive) | Mac |
| [Mikuda](#mikuda) | Windows, Mac |
| [OpenDive, by sourabhsinha396](#opendive-by-sourabhsinha396) | Windows, Mac |
| [Charlie](#charlie) | Windows |
| [SpaceLaunch](#spacelaunch) | Windows, Mac |
| [Hermes Talk](#hermes-talk) | Windows, Mac, Linux |

Building your own with Pipecat, LiveKit or OpenAI's Agents SDK? See [agent frameworks](frameworks.md).

Those that you start with `npm` need [Node.js](https://nodejs.org) 24. The agents were tried with answers in text. One with a voice of its own, such as TerpPilot, OpenUltron or Echo, speaks. One that asks the live model for speech over a WebSocket now [gets it](protocol.md#speech-out), but we have not tried each of them with it yet.

## Freefall

### On a Mac

The app you download only takes encrypted addresses. So with `openpersist up`, build it yourself:

```
git clone https://github.com/walidboulanouar/freefall
cd freefall
openpersist connect freefall
make app
open app/build/Freefall.app
```

1. Under Settings > Models > API keys > `OPENAI_API_KEY`, enter any word.
2. Turn on Live.

The app's live connection and its other OpenAI features share one address. So choose another company for its planner, or leave it off.

Where something is on the screen, Freefall asks a model of Google's, unless its `grounder` setting names another. `connect` sets that to your model, if you haven't chosen one.

### On Windows

In PowerShell:

```
git clone https://github.com/walidboulanouar/freefall
cd freefall
openpersist connect freefall
```

It prints a line that starts Freefall with a request. Put your own request in it.

### On a Mac, with a server somewhere else

Use the [app you download](https://github.com/walidboulanouar/freefall/releases):

```
openpersist connect freefall
```

1. Quit Freefall, and open it again.
2. Paste your key under Settings > Models > API keys > `OPENAI_API_KEY`.
3. Turn on Live. Its planner is as above.

### Its relatives

Agents that grew out of Freefall connect with the same command, in their folder.

## TerpPilot

In PowerShell:

```
git clone https://github.com/OnlyTerp/TerpPilot
cd TerpPilot
openpersist connect terppilot
.\install.cmd -Keep
.\start.cmd
```

If you have [TerpPilot](https://github.com/OnlyTerp/TerpPilot) already, only run `connect` and `start.cmd` in its folder.

Press Ctrl+Alt+K and type, or Ctrl+Alt+L and talk.

TerpPilot has no live connection of its own, so this adds one: a file, and a few lines in its `src/brain.py`. Your model decides what to do. TerpPilot still listens, speaks and asks before anything risky.

`update.cmd` can stop because of those lines. Then run `git stash`, update, and connect again. To go back, choose another model in its settings.

## OpenUltron

[Install OpenUltron](https://github.com/codeWithNitish01/OpenUltron#get-it). Then, in PowerShell, in its folder:

```
openpersist connect openultron
& '.\Start Ultron.cmd'
```

Say or type "Pilot mode", and what to do. Your model drives the computer. Questions outside Pilot mode still go to the AI that you chose in OpenUltron.

Pilot has no live connection of its own, so this adds one: a file, and a few lines in `src/ultron/server/pilot_mode.py`. An update can stop because of those lines. Then run `git stash`, update, and connect again.

## Open Skydive, by Anil-matcha

[Download it](https://github.com/Anil-matcha/open-skydive/releases), then:

```
openpersist connect anil-open-skydive
```

1. Quit Open Skydive, and open it again.
2. Paste your key under Settings > Models > API keys > `OPENAI_API_KEY`.
3. Turn on Live.

Its spoken replies can come from your Mac or from OpenAI. Choose your Mac, because the other one sends this key to OpenAI.

## StarDive

The app you download only talks to its maker's service, so build it yourself:

```
git clone https://github.com/starixs/StarDive
cd StarDive
openpersist connect stardive
make app-adhoc
make open
```

Choose to use your own API key, paste it as `OPENAI_API_KEY`, and start Live voice.

## DeskDive

[Install DeskDive](https://github.com/lymvista/DeskDive#readme), then:

```
openpersist connect deskdive
```

It prints the line that starts DeskDive.

## Dive Makeup

This needs [Go](https://go.dev/dl/) 1.27.

```
git clone https://github.com/web-casa/divemakeup
cd divemakeup
openpersist connect divemakeup
go build -o bin/ ./cmd/...
./bin/dive-launcher --lang en
```

Choose "Just show me", then OpenAI API as the platform, and paste your key. Your model circles things on your screen and explains them. "Do it for me" has no live connection: there it sends the key to OpenAI, so stay with "Just show me".

## MiniSkydive

[Download MiniSkydive](https://github.com/MiG-NJU/MiniSkydive/releases) and open it. This prints what to enter:

```
openpersist connect miniskydive
```

Enter it under Settings > API & Model > OpenAI Realtime, and choose Save & Apply.

## Opensky

```
git clone https://github.com/saadkamal/opensky
cd opensky
openpersist connect opensky
npm ci
```

Then run the line that `connect` printed. It starts Opensky with your key.

## AnyDive

```
git clone https://github.com/jd-opensource/AnyDive
cd AnyDive
openpersist connect anydive
cd anydive
npm ci
```

Then run the line that `connect` printed, and choose OpenAI API · Realtime in its settings.

## Jiwa

```
git clone https://github.com/AryaBandhu/jiwa
cd jiwa
openpersist connect jiwa
npm ci
```

Then run the line that `connect` printed. It starts Jiwa with your key.

## Opendive, by elreco

```
git clone https://github.com/elreco/opendive
cd opendive
openpersist connect opendive
npm ci
npm run driver
```

Then run the line that `connect` printed. It starts Opendive with your key.

## Opendive, by BOT-HARI-01

It needs `ffmpeg`, and GStreamer with `pipewiresrc`.

```
git clone https://github.com/BOT-HARI-01/opendive
cd opendive
openpersist connect opendive
npm install
```

Then run the line that `connect` printed. It starts Opendive with your key.

## OpenSkyDrive

It needs [Rust](https://rustup.rs).

```
git clone https://github.com/OpenSkyDrive/openskydrive
cd openskydrive
openpersist connect openskydrive
scripts/bundle.sh release
open target/OpenSkyDrive.app
```

Paste your key where it asks for one.

## openSkydive, by ThinkFlowLab

It uses openpersist to listen and talk with you. For the work on the screen it needs a model of its own. It also needs [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs) and [Node.js](https://nodejs.org) 22.

```
git clone https://github.com/ThinkFlowLab/openSkydive
cd openSkydive
openpersist connect openskydive
scripts/start.sh
```

On Linux, first run `sudo apt install $(cat scripts/linux-packages.txt)`. On Windows, it also needs the Visual Studio C++ Build Tools and .NET Framework 4.8, and the last line is `.\scripts\build-exe.ps1 -Install`. Then choose GPT Realtime under Settings > Voice, and paste your key.

## Valen Skydive

It was called Open Skydive. You can type to it or talk to it.

```
git clone https://github.com/Valen-Team/Valen-Skydive
cd Valen-Skydive
openpersist connect openskydive
npm ci
npx install-electron
npm start
```

Where it asks for a model:

1. Choose Third-party Proxy, and Chat Completions beside API Base.
2. Fill in the address, model and key that `connect` printed.

## Echo

[Install Echo](https://github.com/deegolol/echo/releases). Then, in PowerShell:

```
cd $env:LOCALAPPDATA\Echo
openpersist connect echo
```

1. Quit Echo, and open it again.
2. Paste your key under API keys > OpenAI in its menu.

GPT-6 Luna in its menu is now your model. After an update of Echo, connect again.

## SkydiveKit

```
git clone https://github.com/weishuyue/SkydiveKit
cd SkydiveKit
openpersist connect skydivekit
cd desktop
npm ci
```

Then run the line that `connect` printed, and choose OpenAI API · Realtime in its settings.

## Lingyu

```
git clone https://github.com/zejazefugob456-ctrl/lingyu
cd lingyu
openpersist connect lingyu
npm install
```

Then run the line that `connect` printed, and choose GPT-4o Realtime in its settings.

## Blueski

It needs [Rust](https://rustup.rs), and on Windows also Python and the Visual Studio Build Tools with C++.

```
git clone https://github.com/gvbytes/BlueSki
cd BlueSki
openpersist connect blueski
./scripts/install.sh --install-applications --open
```

On Windows, the last line is `.\windows\build.ps1 -Install`.

Then choose OpenAI in its settings and put in your key. On Windows, choose it under Voice too. It answers in writing. Tasks that follow something in the camera picture need one of its other models.

## Benson

```
git clone https://github.com/kenveroworks/benson
cd benson
openpersist connect benson
./scripts/build_app.sh
open build/Benson.app
```

Then, in its settings, choose the provider Local or custom, and fill in the Base URL, Model ID and key that `connect` printed. This is the Mac app. Its Windows and Linux apps can't connect yet.

## Wingsuit

```
git clone https://github.com/loperdev/wingsuit
cd wingsuit
openpersist connect wingsuit
bin/build
open build/Wingsuit.app
```

It uses your model right away. For a server with keys, put yours into `~/.wingsuit.env`:

```
WINGSUIT_API_KEY=your key
```

## Open Voice Cursor

```
git clone https://github.com/voice-cursor/open-voice-cursor
cd open-voice-cursor
openpersist connect open-voice-cursor
CODESIGN_IDENTITY=- Scripts/try.sh
```

Then, in its settings, under Models, add another provider with the address and key that `connect` printed, and choose your model. This is for version 0.2 and later. Its voice model is a setting of its own.

## Airglide

```
git clone https://github.com/castor639/airglide
cd airglide
openpersist connect airglide
./build.sh
open dist/Airglide.app
```

Then add a model in its settings: OpenAI compatible, with the URL and model that `connect` printed, and your key. This is the Mac app.

## Notchling

```
git clone https://github.com/Souravdey777/notchling
cd notchling
openpersist connect notchling
npm ci
npm run package -- --install
```

For a server with keys, put yours into `~/.bob/.env`:

```
LOCAL_API_KEY=your key
```

## open-skydive, by Steelman

```
git clone --recurse-submodules https://github.com/Steelman-Labs/open-skydive.git
cd open-skydive
openpersist connect openskydive-steelman
uv sync
cp .env.example .env
```

Put the three lines that `connect` printed into `.env`, and start it:

```
uv run open-skydive
```

## OpenSkydive, by nafisfaysal

```
git clone https://github.com/nafisfaysal/OpenSkydive
cd OpenSkydive
openpersist connect openskydive-nafis
./scripts/build.sh
open dist/OpenSkydive.app
```

Then choose TrustedRouter in its settings, and paste your key. TrustedRouter is now your model.

## Glide

```
git clone https://github.com/kendrekaran/glide
cd glide
openpersist connect glide
scripts/build_app.sh
open build/Glide.app
```

Then, in its settings, choose Other OpenAI-compatible API, and fill in the base URL, model and key that `connect` printed.

## NanoSkydive

```
git clone https://github.com/TianyuCodings/NanoSkydive
cd NanoSkydive
openpersist connect nanoskydive
uv run nano.py --live "open the calculator and compute 12*7"
```

Without `--live` it only shows what it would do. For a server with keys, put yours into `.env`:

```
NANOSKYDIVE_API_KEY=your key
```

## oma-use

```
git clone https://github.com/itskaitou/oma-use
cd oma-use
openpersist connect oma-use
omarchy pkg add python-websockets python-certifi
./install.sh
```

`connect` sets the model that looks at the screen. For a server with keys, set `OPENAI_API_KEY` to yours. Other questions, such as those about speech, still go to the `base_url` in `~/.config/oma-use/config.toml`.

## opensky, by Abhishek764

```
git clone https://github.com/Abhishek764/opensky
cd opensky
openpersist connect opensky-abhishek
pip install -e .
opensky init --provider openpersist --base-url http://127.0.0.1:8080/v1 --model gemma-4-12b
opensky run "open the calculator"
```

`connect` prints the `init` line with your address and model. For a server with keys, set `OPENSKY_API_KEY` to yours. This is opensky in a terminal; its desktop app needs a build of your own.

## Open Skydive, by Rikinshah787

It needs [Rust](https://rustup.rs), and on Linux [some packages](https://github.com/Rikinshah787/open-skydive/blob/main/docs/linux.md).

```
git clone https://github.com/Rikinshah787/open-skydive
cd open-skydive
openpersist connect openskydive-rikin
cargo run --release
```

Then, in Settings, under Live:

1. Turn on Talk live, and choose OpenAI Realtime.
2. Leave the model empty, and paste your key.
3. Click the microphone.

Only its live calls use your model.

## OpenSkydive, by Nexting

It has a setting for the address:

```
git clone https://github.com/Nexting-ai/open-skydive
cd open-skydive
Support/build-app
open .build/OpenSkydive.app
```

Choose Realtime as its model, with `ws://127.0.0.1:8080/v1/realtime` as the address and what `openpersist up` printed as the model, such as `gemma-4-12b`. For a server somewhere else, use its `wss://` address and your key.

## Airflow

```
git clone https://github.com/galfrevn/airflow
cd airflow
openpersist connect airflow
make setup
make dev-app
```

Save your key for OpenAI under Settings > Providers. Then choose OpenAI Realtime in Settings > Live conversation. Its planner is a setting of its own.

## TipTour

It needs Xcode, CMake and [Rust](https://rustup.rs).

```
git clone https://github.com/milind-soni/tiptour-macos
cd tiptour-macos
openpersist connect tiptour
open tiptour-macos.xcodeproj
```

Choose your signing team in Xcode, and run it. In TipTour, choose OpenAI and save your key. It acts, and stays silent.

## OsmoDive

```
git clone https://github.com/shreyvaughn/osmodive
cd osmodive
openpersist connect osmodive
Support/install
```

Then, on its AI Model page, choose API key, and fill in the address, model and key that `connect` printed.

## OpenSkydive, by UllrAI

```
git clone https://github.com/UllrAI/OpenSkydive
cd OpenSkydive
openpersist connect openskydive-ullrai
Scripts/package-app.sh
open Build/OpenSkydive.app
```

Then paste your key in its settings. Every model there is now yours.

## Cloudglide

```
git clone https://github.com/zqkra/cloudglide
cd cloudglide
openpersist connect cloudglide
./scripts/build-app.sh release
open dist/Cloudglide.app
```

Then, in Settings, under Agent, choose the OpenAI API and paste your key. Every model there is now yours.

## Altitude

```
git clone https://github.com/carbongotfound/altitude
cd altitude
openpersist connect altitude
scripts/build-app.sh
open ~/Applications/Altitude.app
```

Then, in its settings, choose OpenAI as the provider, and fill in the base URL, model and key that `connect` printed.

## Mindsurf

```
git clone https://github.com/luizsdev/mindsurf
cd mindsurf
openpersist connect mindsurf
MINDSURF_OUTPUT_DIR="$PWD/build/mine" MINDSURF_SIGN_IDENTITY=- ./scripts/build_app.sh
open build/mine/Mindsurf.app
```

Then, in its settings, turn on Use Local / Custom Endpoint, and fill in the Base URL, Model ID and key that `connect` printed.

## Kelpie

It needs Node.js 24, and Xcode on a Mac.

```
git clone https://github.com/HenriGrimm/Kelpie
cd Kelpie
openpersist connect kelpie
npm install
npm run build:driver
npm run build:app
open release/mac-arm64/Kelpie.app
```

On Windows, it needs [Rust](https://rustup.rs), and `npm run build:app:win` builds an installer.

Then, in Settings, under Models:

1. Choose Other, and fill in the address, model and key that `connect` printed.
2. For Use it, choose For everything.
3. For Screens, choose Send screenshots too.

## Bungee

```
git clone https://github.com/sherwinvishesh/bungee
cd bungee
openpersist connect bungee
npm ci
npm run setup
open 'build/Bungee Dev.app'
```

Then, in its settings, choose My own server, and fill in the address, model and key that `connect` printed.

## DSDiveX

```
git clone https://github.com/FangKuaiAAA/DSDiveX
cd DSDiveX
openpersist connect dsdivex
npm install
swiftc -O native/helper.swift -o native/helper
npm start
```

Its window is in Chinese. Under 模型与端点 (Model & Endpoint), fill in the address, model and key that `connect` printed. You can type to it. To talk to it, follow [its other steps](https://github.com/FangKuaiAAA/DSDiveX/blob/main/README.en.md#161-install-dependencies) too.

## Pombagira

It needs GNOME 49 or later.

```
git clone https://github.com/lorenzo-leuck/pombagira-computer-use
cd pombagira-computer-use
openpersist connect pombagira
scripts/install-app.sh
```

Then open Pombagira:

1. Click Install.
2. As the planner, choose Another server, and fill in the address, model and key that `connect` printed.

## Line

```
git clone https://github.com/iamsaipreetham/line
cd line
openpersist connect line
install.bat
```

Then, in Line, under You > API keys, choose Add your own type, and fill in the address, model and key that `connect` printed.

## Parachute

It works in Chrome.

```
git clone https://github.com/andrewmlu/parachute
cd parachute
openpersist connect parachute
uv tool install --force .
export PARACHUTE_API_KEY="${OPENPERSIST_KEY:-none}"
```

[Start Chrome](https://github.com/andrewmlu/parachute#get-started) as its README says. Then run what `connect` printed:

```
parachute run "find the price" --start https://example.com --api chat --base-url http://127.0.0.1:8080/v1 --model gemma-4-12b
```

## OpenDive, by sahilmahendrakar

It needs a Mac with Apple silicon. Small models of its own do the simple commands, and yours does the rest.

```
git clone https://github.com/sahilmahendrakar/opendive
cd opendive
openpersist connect opendive-sahil
uv venv --python 3.12
uv pip install -r requirements.txt
OPENAI_API_KEY=none .venv/bin/python -m opendive
```

## QwenDive

```
git clone https://github.com/SSS-Sunshine/QwenDive
cd QwenDive
openpersist connect qwendive
copy .env.example .env
```

Put the lines that `connect` printed into `.env`, and `QWENDIVE_SERVER=ws://127.0.0.1:8151/ws/skydive-native`. Then:

```
pip install -r requirements-client.txt -r requirements-server.txt
winget install Gyan.FFmpeg
python scripts/download_models.py
.\server\scripts\start_gateway_win.bat
.\client\start_qwendive.bat
```

## Wingmode

It needs [Rust](https://rustup.rs) and the Visual Studio C++ build tools.

```
git clone https://github.com/fursonek/wingmode
cd wingmode
openpersist connect wingmode
cargo run --release -p wingmode-app
```

Then, in Settings, choose Local, and fill in the server address, model and key that `connect` printed.

## ZeroDrag

It needs [Rust](https://rustup.rs), with the Visual Studio C++ build tools on Windows and [some packages](https://github.com/GeekLuffy/ZeroDrag#linux) on Linux.

```
git clone https://github.com/GeekLuffy/ZeroDrag
cd ZeroDrag
openpersist connect zerodrag
cargo run --release -p zerodrag-app
```

Then, in its settings, choose OpenAI, and fill in the base URL, model and key that `connect` printed. For a server somewhere else, the address has to be `https://`.

## Paraglide

It needs [Rust](https://rustup.rs), CMake and [a few packages](https://github.com/priyanshusaini105/paraglide#build-from-source-linux-gnome-on-wayland).

```
git clone https://github.com/priyanshusaini105/paraglide
cd paraglide
openpersist connect paraglide
cp .env.example .env
curl --create-dirs -L -o models/ggml-small.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
```

Put the lines that `connect` printed into `.env`. Then:

```
cargo run --release -- ui
```

It only shows what it would do. With `--live` at the end, it does it. On a Mac, put `--no-default-features` before `--`.

## Nanodive

It needs [Rust](https://rustup.rs), Node.js and CMake.

```
git clone https://github.com/Nanodiveapp/nanodive
cd nanodive
openpersist connect nanodive
npm install
npm run dev
```

Then, in its settings, choose Custom (OpenAI-compatible), and fill in the address, model and key that `connect` printed.

## Mikuda

It needs [Rust](https://rustup.rs), on Windows with the GNU toolchain.

```
git clone https://github.com/ferdousmikdad/Mikuda
cd Mikuda
openpersist connect mikuda
cargo run --release -- app
```

Then, under Brain, in Connect any other AI, choose Your own server, and fill in the address, model and key that `connect` printed.

## OpenDive, by sourabhsinha396

It needs [Rust](https://rustup.rs), and on Windows the Visual Studio C++ build tools.

```
git clone https://github.com/sourabhsinha396/opendive
cd opendive
openpersist connect opendive-sourabh
cargo run -p opendive-native
```

Then press Add a model, choose Server, and fill in the address, model and key that `connect` printed.

## Charlie

It needs [Rust](https://rustup.rs), Node.js, pnpm and the Visual Studio C++ build tools.

```
git clone https://github.com/ItisPhoenix/Charlie
cd Charlie
openpersist connect charlie
cd app
pnpm install
pnpm run tauri:dev
```

Then, in Settings, under Brain, choose Custom, and fill in the address, model and key that `connect` printed.

## SpaceLaunch

It needs [Rust](https://rustup.rs), and on Windows the Visual Studio C++ build tools. Its ready-made app can't be connected.

```
git clone https://github.com/RitvikDayal/spacelaunch
cd spacelaunch
openpersist connect spacelaunch
```

Then put this into its settings file, `%APPDATA%\spacelaunch\config.json` on Windows and `~/.config/spacelaunch/config.json` on a Mac, with the address and model that `connect` printed:

```json
{
  "default": "openpersist",
  "agents": {
    "openpersist": { "url": "http://127.0.0.1:8080/v1", "model": "gemma-4-12b", "thousandths": true }
  }
}
```

`thousandths` is for models that [give places from 0 to 1000](models.md#where-a-model-clicks), as most do. Leave it out for one that gives pixels. Start it:

```
cargo run --release -- orb
```

If your server needs a key, right-click the orb, choose Settings, and save it there.

## Hermes Talk

The voice plugin of [Hermes Agent](https://github.com/NousResearch/hermes-agent) has a setting for a server of your own. With [Hermes Talk](https://github.com/TheSmokeDev/hermes-talk#readme) installed and `openpersist up` running:

```
export TALK_PROVIDER=local
export TALK_LOCAL_URL=ws://127.0.0.1:8080/v1/realtime
export TALK_LOCAL_MODEL=gemma-4-12b
hermes talk
```

For a server somewhere else, use its `wss://` address, and put your key in `TALK_LOCAL_API_KEY`. Hermes hears you and works. Its answers come as text.

## Change or undo it

- **Another server or model:** run `openpersist connect` again. `--model NAME` takes another model than the server's first one that sees and hears.
- **Undo:** Delete the files that `connect` listed as added, and use `git checkout` with those of the agent's code that it listed as changed. If the agent had a settings file, the old one is beside it, with `.before-openpersist` at the end of its name. For Echo, run its installer again.

It changes the address, the model and what checks the key. It doesn't change what the agent tells the model, and never writes your key down.

The safety check of Freefall, Echo, StarDive and Open Skydive by Anil-matcha asks an OpenAI model, and gets no answer through openpersist. `connect` asks if you want the agent's own offline check instead, and `--offline-check` or `--no-offline-check` answers that ahead. The offline check can't look at the screen. So if you take it and your server is on your computer, Freefall and StarDive go without their `check` tool, which would say yes to everything.

## Any other agent

An agent can connect if it has a live mode in OpenAI's Realtime format. Look in its code for `api.openai.com/v1/realtime`, and change three things:

| | With `openpersist up` | With a server somewhere else |
| --- | --- | --- |
| Address, in place of `wss://api.openai.com` | `ws://127.0.0.1:8080` | `wss://live.example.com` |
| Model, in place of `gpt-realtime` | what it printed, such as `gemma-4-12b` | one of those in `GET /v1/models` |
| Key | any word | your key |

If it checks the key first, change `https://api.openai.com/v1/models` there too.

Or let your coding agent do it, in that agent's folder:

```prompt
Make this agent use openpersist for its live connection. openpersist speaks OpenAI's Realtime format.
Read https://github.com/Kickass-Labs/openpersist/blob/main/docs/agents.md and docs/protocol.md there.
Change only the address, the model and the key. Show me what you will change before you change it.
```

Many agents have no live connection, and send the whole conversation with every request. `connect` gives one to those above, such as Benson, Wingsuit and OpenUltron. For another agent, use [the same files](https://github.com/Kickass-Labs/openpersist/tree/main/src/openpersist/into): `chat.py` for Python (with `calls.py` for functions), `chat.mjs` for JavaScript, `OpenpersistChat.swift` for a Mac app and `chat.rs` for Rust (with `reqwest.rs` or `ureq.rs`). They take requests in OpenAI's chat completions format. Or, with our [Python client](python.md), write a live mode: one function that takes the screenshot, and one for each thing the agent can do.
