// Kelpie's own client for a model with an address: two steps of a task, an answer that is stopped, and a question after it.
import { existsSync, mkdirSync, symlinkSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const repo = process.argv[2]!;
if (!existsSync(join(repo, 'node_modules/@kelpie/protocol'))) {
  mkdirSync(join(repo, 'node_modules/@kelpie'), { recursive: true });
  symlinkSync(join(repo, 'packages/protocol'), join(repo, 'node_modules/@kelpie/protocol'));
}
const { chat } = await import(pathToFileURL(join(repo, 'packages/core/src/models/chat.ts')).href);
const endpoint = { url: `${process.env.OPENPERSIST_SERVER!.replace('ws', 'http')}/v1`, model: 'test', apiKey: 'none' };
const messages = [{ role: 'system', content: 'You use a Mac.' }, { role: 'user', content: 'Press Export\n[e3] button Export' }];
const ask = async (more = {}) => (await chat(endpoint, { messages, maxTokens: 500, ...more })).text;

const first = await ask();
console.log(first);
messages.push({ role: 'assistant', content: first }, { role: 'user', content: 'The window now: Exported' });
console.log(await ask());
const stop = new AbortController();
const asked = [...messages, { role: 'user', content: 'Tell me a story' }];
console.log(await ask({ messages: asked, signal: stop.signal, onText: () => setTimeout(() => stop.abort(), 100) }).catch((e: Error) => e.name));
console.log(await ask({ messages: [...messages, { role: 'user', content: 'Thanks' }] }));
console.log('FINISHED');
process.exit(0);
