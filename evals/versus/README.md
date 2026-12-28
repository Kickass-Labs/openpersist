# An agent with and without openpersist

Is an open source agent faster, cheaper or more reliable when its model is reached through openpersist? The agent is [Freefall](https://github.com/walidboulanouar/freefall), unchanged but for what `openpersist connect freefall` does. Both sides use the same model on the same model server and get the same tasks.

| | Alone | With openpersist |
| --- | --- | --- |
| Freefall's way of working | its planner: one request for each step, with the newest screenshot | its live mode: one open session that is sent the screen |
| Model server | the same llama.cpp, with the settings of `openpersist up` | the same, with openpersist in front |
| Safety check, and where things are on screen | on this computer, without a model | the same |
| Screen | Freefall's own practice app, from its speed benchmark | the same |

A task is right when the practice app is in the state that was asked for. What the model says about it does not count. `meter.py` stands in front of the model server and counts tokens and the time that the graphics card worked, for both sides, also for answers that were broken off.

## Run it

It needs the weights of a model, llama.cpp and an NVIDIA card. In the environment with openpersist, also `pip install starlette uvicorn`.

```
mkdir versus && cd versus
git clone https://github.com/walidboulanouar/freefall && git -C freefall checkout a85dec9
python -m venv py-freefall && py-freefall/bin/pip install -e ./freefall pillow
git clone freefall freefall-op                       # then, while an openpersist server runs:
cd freefall-op && openpersist connect freefall && cd ..
python ../evals/versus/run.py . --freefall-python py-freefall/bin/python --llama-server llama-server --weights MODEL.gguf --eyes mmproj.gguf
```

`--away 5` makes the model server unreachable for 5 seconds in the middle of each task.

`--tasks wait` and `--tasks "long wait"` ask for something that is only possible later. `--decider model` has the model do Freefall's safety check, on both sides, instead of rules without a model.

### A real app

`--app jupyterlab` uses [JupyterLab](https://github.com/jupyterlab/jupyterlab) instead of the practice app, for Freefall only. It runs in a headless browser with files and settings of its own, so no window, mouse or keyboard of the computer is touched, and its kernel runs only the notebook that the task is about. Freefall's Python needs `playwright`, and `--lab-python` names a Python with `jupyterlab` and `ipykernel`. `--browser msedge` or `chrome` uses the browser that is there. The tasks are in `real.py`: `read,folder,rename,delete,run,dark,wait`.

### Opensky

`--agent opensky` compares [Opensky](https://github.com/saadkamal/opensky) in the same way. Alone, it asks "your own server" over HTTP, and with openpersist it uses its live mode. Both send one new picture for each step and point at places in it, but Opensky's own instructions differ between the two. The app is a window on a 1440 x 810 desktop. Of the checks that the real app does between steps, the test has the two that the model hears of: a call ends before a click that needs a newer picture, and a step that changed nothing is reported and can't be repeated. It needs `node`, and in the folder:

```
git clone https://github.com/saadkamal/opensky && git -C opensky checkout 6fb9c87
cp -r opensky opensky-op                             # then connect it, as above: openpersist connect opensky
npm install ws@8.23.2
```

## What this can't say

The practice app is simple, so its results say nothing about real apps. Stand-ins take the place of the agents' windows, and requests are typed, so nothing here is about macOS or a microphone.
