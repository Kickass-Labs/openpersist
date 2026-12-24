"""Says where a test and everything beside it stands when it takes longer than 40 seconds, and stops."""

import asyncio
import faulthandler
import gc
import os
import threading

LIMIT = 40
timer = None


def tell(name):
    out = open("stuck.txt", "w")  # noqa: SIM115 - pytest keeps what is printed
    print(f"=== STUCK in {name}", file=out)
    faulthandler.dump_traceback(file=out, all_threads=True)
    for loop in [o for o in gc.get_objects() if isinstance(o, asyncio.BaseEventLoop)]:
        if loop.is_closed():
            continue
        for task in asyncio.all_tasks(loop):
            print(f"--- {task.get_name()} {task.get_coro()!r} cancelling={task.cancelling()}", file=out)
            coro = task.get_coro()
            while coro is not None and getattr(coro, "cr_frame", None):
                print(f"      {coro.cr_frame.f_code.co_filename}:{coro.cr_frame.f_lineno} {coro.__qualname__}", file=out)
                coro = coro.cr_await
            print(f"      waits for {coro!r}", file=out)
    out.flush()
    os._exit(3)


def pytest_runtest_logstart(nodeid, location):
    global timer
    if timer:
        timer.cancel()
    timer = threading.Timer(LIMIT, tell, [nodeid])
    timer.daemon = True
    timer.start()


def pytest_sessionfinish():
    if timer:
        timer.cancel()
