# The browser agent

An example of an agent on openpersist: you give the model a page and a goal, and it works in one browser window until it says that it is done. `examples/browser.py` holds its instructions, and `examples/window.py` the window and the functions with which the model uses it. Change them to make it yours.

```
openpersist up --model qwen3.5-9b
```

Then, in a second window:

```
git clone https://github.com/Kickass-Labs/openpersist
cd openpersist
pip install openpersist playwright && playwright install chromium
python examples/browser.py https://en.wikipedia.org "Find out when the first web page went online."
```

It takes the server's first model. For another one, add `--model NAME`. For a server somewhere else, set `OPENPERSIST_SERVER` and `OPENPERSIST_KEY`.

Add `--record videos` to save a video of the window. It shows everything on the page, so treat it like a screenshot of your screen.

A press on something like Buy, Delete or Submit waits for your yes in the terminal. This is a check on the words of the button, so it can miss a badly labelled one. Don't point it at accounts you can't afford to have clicked around in.

`--session ID` goes on with an earlier session. The window opens on the page you name, not where the old one was.
