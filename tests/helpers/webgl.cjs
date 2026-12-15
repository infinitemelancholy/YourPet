'use strict';

const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {existsSync, mkdtempSync, readFileSync} = require('node:fs');
const {rm} = require('node:fs/promises');
const {createServer} = require('node:http');
const os = require('node:os');
const path = require('node:path');
const {setTimeout: delay} = require('node:timers/promises');

const roots = [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA].filter(Boolean);
const browser = [process.env.PET_GL_BROWSER, ...roots.flatMap(root => [
  path.join(root, 'Google/Chrome/Application/chrome.exe'),
  path.join(root, 'Microsoft/Edge/Application/msedge.exe'),
])].find(file => file && existsSync(file));

async function runWebGL(fixture, flags=['--use-angle=swiftshader', '--enable-unsafe-swiftshader']) {
  const source = path.resolve(__dirname, '../../skills/yourpet/assets/runtime/model-renderer.js');
  const html = `<!doctype html><link rel="icon" href="data:,"><body><script>${readFileSync(source,'utf8')}</script><script>${fixture}</script>`;
  const server = createServer();
  const payload = new Promise(resolve => server.on('request', async (request,response) => {
    if (request.method === 'POST') {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      response.end();
      resolve(JSON.parse(Buffer.concat(chunks).toString()));
    } else response.writeHead(200, {'Content-Type':'text/html'}).end(html);
  }));
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  const profile = mkdtempSync(path.join(os.tmpdir(), 'pet-webgl-'));
  const chrome = spawn(browser, [
    '--headless=new', '--no-first-run', '--disable-background-networking', '--remote-debugging-pipe', ...flags,
    `--user-data-dir=${profile}`, `http://127.0.0.1:${server.address().port}/`,
  ], {stdio:['ignore','ignore','ignore','pipe','pipe'], windowsHide:true});
  chrome.stdio[4].resume();
  const exited = once(chrome,'exit');
  try {
    const result = await Promise.race([
      payload, exited.then(([code])=>({error:`Chromium exited with status ${code}`})),
      delay(45000,{error:'Fixture did not return pixels'},{ref:false}),
    ]);
    assert.ifError(result.error);
    return result;
  } finally {
    // Let Chromium flush the profile and shut down its child processes.
    // Killing just the parent leaves child processes holding files on Windows.
    if (chrome.exitCode === null && chrome.signalCode === null) {
      chrome.stdio[3].write('{"id":1,"method":"Browser.close"}\0');
    }
    server.close();
    server.closeAllConnections();
    await exited;
    assert.equal(path.dirname(path.resolve(profile)), path.resolve(os.tmpdir()));
    await rm(profile, {recursive:true, force:true, maxRetries:5, retryDelay:100});
  }
}

module.exports = {browser, runWebGL};
