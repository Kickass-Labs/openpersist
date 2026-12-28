// DSDiveX's own agent: a plan, two steps, one that is stopped, and one after it. Its helper for the screen is a stand-in.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';

const { Agent } = createRequire(import.meta.url)(join(process.argv[2], 'lib/agent.js'));
const done = [];
const helper = {
  click: async (...where) => (done.push(['click', ...where]), { ok: true }),
  key: async (key) => (done.push(['key', key]), { ok: true }),
  waitUi: async () => {},
};
const cfg = { baseUrl: `${process.env.OPENPERSIST_SERVER.replace('ws', 'http')}/v1`, model: 'test', apiKey: 'none', taskPrompt: 'Press Export' };
const agent = new Agent({ cfg, helper });
const desktopB64 = readFileSync(join(process.env.FILES, 'frame.jpg')).toString('base64');
agent.captureScreen = async () => ({ desktopDim: [1280, 800], fullSize: { width: 1280, height: 800 }, desktopB64 });
agent.gatherContext = async () => '';
agent.runAbort = new AbortController();

console.log((await agent.plan('Press Export')).plan);
for (const step of [0, 1]) {
  const { rec, end } = await agent.executionStep(step, {});
  console.log(rec.tools_parsed, end, rec.error);
}
setTimeout(() => agent.stop(), 1500);
console.log((await agent.executionStep(2, {})).aborted);
agent.runAbort = new AbortController();
agent.stopFlag = false;
console.log((await agent.executionStep(3, {})).rec.tools_parsed, done);
console.log('FINISHED');
process.exit(0);
