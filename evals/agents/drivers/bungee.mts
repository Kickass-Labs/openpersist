// Bungee's own provider for servers with OpenAI's format: two steps with a form, an answer that is stopped, a question after it.
import { existsSync, mkdirSync, readdirSync, readFileSync, symlinkSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [repo, packages] = process.argv.slice(2) as [string, string];
if (!existsSync(join(repo, 'node_modules'))) symlinkSync(join(packages, 'node_modules'), join(repo, 'node_modules'));
mkdirSync(join(repo, 'node_modules/@bungee'), { recursive: true });
for (const folder of readdirSync(join(repo, 'packages'))) {
  const about = join(repo, 'packages', folder, 'package.json');
  if (!existsSync(about)) continue;
  const place = join(repo, 'node_modules', JSON.parse(readFileSync(about, 'utf8')).name);
  if (!existsSync(place)) symlinkSync(join(repo, 'packages', folder), place);
}
const { CompatibleProvider } = await import(pathToFileURL(join(repo, 'packages/providers/src/openai.ts')).href);
const png = new Uint8Array(readFileSync(join(process.env.FILES!, 'frame.jpg')));
const provider = new CompatibleProvider({ baseUrl: `${process.env.OPENPERSIST_SERVER!.replace('ws', 'http')}/v1`, apiKey: 'none', model: 'test' });
const schema = { type: 'object', properties: { action: { type: 'string' }, button: { type: 'string' } }, required: ['action', 'button'] };
const messages: unknown[] = [{ role: 'user', content: [{ type: 'text', text: 'Press Export' }, { type: 'image', png }] }];
async function ask(asked: unknown[], more = {}, signal = new AbortController().signal, heard = () => {}) {
  const events = [];
  for await (const event of provider.stream({ system: 'You use a Mac.', messages: asked, maxOutputTokens: 500, temperature: 0, ...more }, signal)) {
    events.push(event);
    heard();
  }
  return JSON.stringify(events);
}

console.log(await ask(messages, { schema }));
messages.push({ role: 'assistant', content: [{ type: 'text', text: '{"action":"click","button":"Export"}' }] });
messages.push({ role: 'user', content: [{ type: 'text', text: 'The screen now:' }, { type: 'image', png }] });
console.log(await ask(messages, { schema }));
const stop = new AbortController();
setTimeout(() => stop.abort(), 1000);
console.log(await ask([...messages, { role: 'user', content: [{ type: 'text', text: 'Tell me a story' }] }], {}, stop.signal).catch((e: Error) => e.message));
console.log(await ask([...messages, { role: 'user', content: [{ type: 'text', text: 'Thanks' }] }]));
console.log('FINISHED');
process.exit(0);
