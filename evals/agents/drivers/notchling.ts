// Notchling's own requests to its model: two steps of a task with a tool, an answer as JSON, and one that is stopped.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const { asParts, asTools, complete } = await import(pathToFileURL(join(process.argv[2]!, 'server/llm.ts')).href);
const data = readFileSync(join(process.env.FILES!, 'frame.jpg')).toString('base64');
const screen = asParts([{ type: 'image', source: { type: 'base64', media_type: 'image/jpeg', data } }]);
const tools = asTools([
  { name: 'press', description: 'Press a button', input_schema: { type: 'object', properties: { button: { type: 'string' } } } },
]);
const system = 'You use a Mac.';
const messages: unknown[] = [{ role: 'user', content: [{ type: 'text', text: 'Press Export' }, ...screen] }];

const first = await complete({ system, messages, tools });
console.log(first.calls);
messages.push(first.message, { role: 'tool', tool_call_id: first.calls[0].id, content: 'Pressed.' }, { role: 'user', content: screen });
console.log((await complete({ system, messages, tools })).text);
console.log(JSON.parse((await complete({ system: 'Reply as JSON.', messages: [{ role: 'user', content: 'Is it safe?' }], json: true })).text));

const stop = new AbortController();
setTimeout(() => stop.abort(), 300);
const slow = await complete({ system, messages: [{ role: 'user', content: 'Read it' }], signal: stop.signal }).catch((e: Error) => e.name);
console.log(slow);
console.log((await complete({ system, messages: [{ role: 'user', content: 'Thanks' }] })).text);
console.log('FINISHED');
process.exit(0);
