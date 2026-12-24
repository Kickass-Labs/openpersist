"""Why does test_it_notices_a_connection_that_went_silent not end on Windows? Run in the repository's root:
python silent.py 0. Prints when each connection begins and ends; stops by itself after 12 s."""
import faulthandler, logging; faulthandler.dump_traceback_later(40, exit=True)
import asyncio,sys,time,os
sys.path[:0]=["tests"]
from pathlib import Path; import tempfile
from openpersist.client import rtc; from openpersist.server import rtc as other
from openpersist.server.store import FileStore
from service import serving; from test_conversation import Talker; from test_client import place
import openpersist
D=float(sys.argv[1]) # extra seconds that the server takes for each event
t0=time.monotonic(); say=lambda *a: print(round(time.monotonic()-t0,2),*a,flush=True)
c=rtc.Line._connect
async def conn(self,*a):
    say("connect"); await c(self,*a); say("connected")
rtc.Line._connect=conn
e=rtc.Line._end
def end(self,*a):
    if not self._why: say("end",a)
    e(self,*a)
rtc.Line._end=end
po=other.Call._pass_on
async def slow(self,m):
    await asyncio.sleep(D)
    async for x in po(self,m): yield x
other.Call._pass_on=slow
class Log(logging.Handler):
    def emit(self,r): say("   ",r.getMessage()[:150])
if "-v" in sys.argv:
    for n in ("aiortc.rtcsctptransport","aiortc.rtcdtlstransport"):
        l=logging.getLogger(n); l.setLevel(10); l.addHandler(Log()); l.propagate=False
async def main():
    rtc.LISTEN=.05
    st=FileStore(Path(tempfile.mkdtemp())/"s.db"); await st.open()
    async with serving(Talker(["Hi."]),store=st,app="") as url, openpersist.connect("test",server=place(url),transport="webrtc") as live:
        first=live._socket; other.ALIVE_EVERY=60
        while live._socket in (first,None): await asyncio.sleep(.02)
        say("ask")
        try:
            async with asyncio.timeout(12): say(await live.ask("Hello"))
        except TimeoutError: say("HANGS")
    os._exit(0)
asyncio.run(main())
