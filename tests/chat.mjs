// An agent in JavaScript: sends the requests that it reads, one after another, and writes down the answers.
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const [, , file, address] = process.argv;
const { fetch } = await import(pathToFileURL(file).href);
const url = `${address}/v1/chat/completions`;
const said = [];
for (const messages of JSON.parse(readFileSync(0, 'utf8'))) {
  if (messages.stop) {
    const body = JSON.stringify({ messages: messages.stop, stream: true });
    const reader = (await fetch(url, { method: 'POST', body })).body.getReader();
    let text = '';
    while (!text) text = JSON.parse(new TextDecoder().decode((await reader.read()).value).slice(6)).choices[0].delta.content;
    said.push(text);
    await new Promise((later) => setTimeout(later, 50)); // by then the next piece is waited for
    await reader.cancel();
    continue;
  }
  const answer = await fetch(url, { method: 'POST', headers: { Authorization: 'Bearer none' }, body: JSON.stringify({ messages }) });
  said.push((await answer.json()).choices[0].message.content);
}
const other = await fetch(url, { method: 'HEAD' });
console.log(JSON.stringify({ said, other: other.status }));
process.exit(0);
