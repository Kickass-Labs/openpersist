"""What a model may answer with."""


def click(x: int | str, y: int | str) -> str:
    return f'{{"action": "left_click", "coordinate": [{x}, {y}]}}'


WAIT, DONE = '{"action": "wait"}', '{"action": "done"}'
