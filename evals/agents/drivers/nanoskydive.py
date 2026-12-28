"""NanoSkydive as it is started in a terminal, on its own practice screen: it looks, and clicks numbered circles."""

import sys

sys.path.insert(0, sys.argv[1])
import nano
import openpersist_chat

more = ("--env", "targets", "--set", "n=2", "--out", "")
for lead in (("--instruct", "none"), ("--lead", "instruct")):
    print("---", *lead, flush=True)
    done = nano.main([*more, *lead, "click the circles in order"])
    print(done, flush=True)
    assert done["success"] and done["actions"] == 2, "it did not click both"
assert sum(len(chats) for chats in openpersist_chat._chats.values()) == 1, "one connection is enough"
print("FINISHED")
