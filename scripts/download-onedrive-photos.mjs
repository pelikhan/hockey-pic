import { spawn } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm, lstat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { Writable } from "node:stream";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const usage = `Usage: node scripts/download-onedrive-photos.mjs SHARE_URL DESTINATION [--folder NAME]
Downloads photos from an anonymous SharePoint folder share using Chrome Incognito.
Requires Node.js 22+, Python 3, and Google Chrome on macOS. Use --chrome PATH to override.
For a password-protected share, the script prompts without echoing the password.
For noninteractive use, --password-stdin reads one line from standard input.`;

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const helper = fileURLToPath(new URL("./extract-onedrive-photos.py", import.meta.url));
const gridSetup = `
  const grid = [...document.querySelectorAll('[role=grid],[role=treegrid]')]
    .find(el => el.querySelectorAll('[role=row]').length > 1);
  if (!grid) return null;
  let scroller = grid;
  while (scroller && !(scroller.clientHeight > 100 && scroller.scrollHeight > scroller.clientHeight + 80
    && ['auto','scroll'].includes(getComputedStyle(scroller).overflowY))) scroller = scroller.parentElement;
  const rows = () => [...grid.querySelectorAll('[role=row]')];
  const lines = row => row.innerText.trim().split(/\\n/).map(v => v.trim()).filter(Boolean);
  const pause = ms => new Promise(done => setTimeout(done, ms));
  const scroll = async action => {
    if (!scroller) return action();
    for (let y = 0;; y += Math.max(100, scroller.clientHeight - 100)) {
      scroller.scrollTop = y;
      await pause(150);
      if (action()) return true;
      if (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 1) return false;
    }
  };`;

async function sharePassword(fromStdin) {
  if (!process.stdin.isTTY && !fromStdin) {
    throw Error("This share needs a password. Use an interactive terminal or --password-stdin.");
  }
  if (fromStdin) {
    const reader = createInterface({ input: process.stdin, terminal: false });
    try {
      const { value } = await reader[Symbol.asyncIterator]().next();
      if (!value) throw Error("No share password was provided on stdin.");
      return value;
    } finally {
      reader.close();
    }
  }
  const muted = new Writable({ write(_chunk, _encoding, done) { done(); } });
  const reader = createInterface({ input: process.stdin, output: muted, terminal: true });
  process.stderr.write("Share password: ");
  try {
    const password = await reader.question("");
    if (!password) throw Error("No share password was provided.");
    return password;
  } finally {
    reader.close();
    process.stderr.write("\n");
  }
}

async function browserConnection(base, host) {
  const deadline = Date.now() + 30000;
  let tab;
  while (!tab && Date.now() < deadline) {
    try {
      const response = await fetch(`${base}/json/list`, { signal: AbortSignal.timeout(3000) });
      tab = (await response.json()).find((t) => t.type === "page" && new URL(t.url).hostname === host);
    } catch (error) {
      if (!(error instanceof TypeError || error.name === "TimeoutError")) throw error;
    }
    if (!tab) await sleep(200);
  }
  if (!tab) throw Error("Chrome did not open a tab on the requested SharePoint host.");
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((done, fail) => {
    ws.onopen = done;
    ws.onerror = () => fail(Error("Could not connect to isolated Chrome."));
  });
  let id = 0;
  const calls = new Map();
  let active;
  ws.onmessage = ({ data }) => {
    const event = JSON.parse(data);
    calls.get(event.id)?.(event);
    if (!active) return;
    if (event.method === "Page.downloadWillBegin" && !active.guid) {
      active.guid = event.params.guid;
      active.progress = Date.now();
    } else if (event.method === "Page.downloadProgress" && event.params.guid === active.guid) {
      const { state, receivedBytes } = event.params;
      if (receivedBytes > active.bytes) {
        active.bytes = receivedBytes;
        active.progress = Date.now();
      }
      if (state !== "inProgress") active.result = state;
    }
  };
  async function send(method, params = {}) {
    const req = ++id;
    let timer;
    try {
      const response = await new Promise((done, fail) => {
        timer = setTimeout(() => fail(Error(`${method} timed out.`)), 30000);
        calls.set(req, done);
        ws.send(JSON.stringify({ id: req, method, params }));
      });
      if (response.error) throw Error(`${method}: ${response.error.message}`);
      return response.result;
    } finally {
      clearTimeout(timer);
      calls.delete(req);
    }
  }
  async function page(expression) {
    const response = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true, userGesture: true });
    if (response.exceptionDetails) throw Error("SharePoint page interaction failed.");
    return response.result.value;
  }
  async function download(name, path) {
    await send("Page.setDownloadBehavior", { behavior: "allow", downloadPath: path });
    active = { bytes: 0, progress: Date.now() };
    try {
      const clicked = await page(`(async () => {
        ${gridSetup}
        const selected = [...document.querySelectorAll('button,[role=button],[role=menuitem]')]
          .find(b => /^\\d+ selected$/.test(b.innerText.trim()));
        selected?.click();
        const name = ${JSON.stringify(name)};
        let row = rows().find(r => lines(r)[0] === name);
        if (!row) await scroll(() => Boolean(row = rows().find(r => lines(r)[0] === name)));
        const actions = row?.querySelector('button[aria-label="More Actions"]');
        if (!actions) return false;
        actions.click();
        for (let i = 0; i < 30; i++) {
          await pause(100);
          const download = [...document.querySelectorAll('[role=menu] [role=menuitem]')]
            .find(b => lines(b).at(-1) === 'Download' && b.getAttribute('aria-disabled') !== 'true');
          if (download) { download.click(); return true; }
        }
        return false;
      })()`);
      if (!clicked) throw Error(`Cannot find the Download action for ${name}.`);
      const startDeadline = Date.now() + 60000;
      while (!active.guid && Date.now() < startDeadline) await sleep(500);
      if (!active.guid) throw Error(`${name}: OneDrive did not start the download.`);
      console.log(`Downloading ${name}`);
      let last = Date.now();
      while (!active.result) {
        await sleep(1000);
        if (Date.now() - active.progress > 150000) throw Error(`${name}: download stalled for 2½ minutes.`);
        if (Date.now() - last >= 60000) {
          console.log(`  ${Math.round(active.bytes / 1e6)} MB received`);
          last = Date.now();
        }
      }
      if (active.result !== "completed") throw Error(`${name}: Chrome marked the download ${active.result}.`);
      const files = await readdir(path, { withFileTypes: true });
      if (files.length !== 1 || !files[0].isFile() || !files[0].name.toLowerCase().endsWith(".zip")) {
        throw Error(`${name}: expected one ZIP from OneDrive.`);
      }
      return join(path, files[0].name);
    } finally {
      active = undefined;
    }
  }
  return { send, page, download, close: () => ws.close() };
}

async function unlock(browser, host, fromStdin) {
  const trustedForm = `
    const form = document.querySelector('#inputForm');
    const action = form && new URL(form.action);
    const trusted = location.protocol === 'https:' && location.hostname === ${JSON.stringify(host)}
      && action?.origin === location.origin && action.pathname.endsWith('/guestaccess.aspx');`;
  const readState = () => browser.page(`(() => {
    ${trustedForm}
    return {
    protocol: location.protocol, host: location.hostname, trusted,
    password: Boolean(document.querySelector('#txtPassword')),
    error: document.body?.innerText?.includes('This link has been removed'),
    ready: Boolean(document.querySelector('[role=grid],[role=treegrid]'))
    };
  })()`);
  let submitted = false;
  let deadline = Date.now() + 45000;
  while (Date.now() < deadline) {
    let state;
    try {
      state = await readState();
    } catch (error) {
      if (!/Execution context was destroyed|Cannot find context|Inspected target navigated/.test(error.message)) throw error;
    }
    if (!state || state.protocol === "about:") {
      await sleep(500);
      continue;
    }
    if (state.protocol !== "https:" || state.host !== host) {
      throw Error(`The anonymous link left the supplied SharePoint host (${state.protocol}//${state.host}).`);
    }
    if (state.error) throw Error("SharePoint says this link has been removed.");
    if (state.ready && !state.password) return;
    if (state.password && !submitted) {
      if (!state.trusted) throw Error("Unexpected password form.");
      const password = await sharePassword(fromStdin);
      submitted = await browser.page(`(() => {
        ${trustedForm}
        if (!trusted) return false;
        const field = document.querySelector('#txtPassword');
        const button = document.querySelector('#btnSubmitPassword');
        if (!field || !button) return false;
        field.value = ${JSON.stringify(password)};
        field.dispatchEvent(new Event('input',{bubbles:true}));
        field.dispatchEvent(new Event('change',{bubbles:true}));
        if (button.disabled) return false;
        setTimeout(() => button.click(), 0);
        return true;
      })()`);
      if (!submitted) throw Error("Could not submit the SharePoint password form.");
      deadline = Date.now() + 45000;
    }
    await sleep(500);
  }
  throw Error(submitted ? "SharePoint did not unlock the shared folder." : "The anonymous folder listing did not load.");
}

async function listFolders(browser) {
  const result = await browser.page(`(async () => {
    ${gridSetup}
    const counts = new Map();
    await scroll(() => {
      for (const row of rows()) {
        const text = lines(row);
        const count = text.find(line => /^\\d+ items?$/.test(line));
        if (count && text[0]) counts.set(text[0], parseInt(count, 10));
      }
      return false;
    });
    return [...counts.entries()];
  })()`);
  if (!result?.length) throw Error("No game subfolders found in the shared folder.");
  return result;
}

function extract(archive, destination, name, expected) {
  return new Promise((done, fail) => {
    const child = spawn("python3", [helper, archive, destination, name, String(expected)], { stdio: ["ignore", "inherit", "inherit"] });
    child.once("error", fail);
    child.once("close", (code) => code === 0 ? done() : fail(Error(`Failed to validate or extract ${name}.`)));
  });
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { folder: { type: "string" }, chrome: { type: "string" }, help: { type: "boolean" }, "password-stdin": { type: "boolean" } },
  });
  if (values.help) return console.log(usage);
  if (positionals.length !== 2) throw Error(usage);
  const url = new URL(positionals[0]);
  if (url.protocol !== "https:" || !url.hostname.endsWith(".sharepoint.com") || url.username || url.password || url.port) {
    throw Error("Supply the original HTTPS SharePoint folder sharing URL.");
  }
  const dest = resolve(positionals[1]);
  await mkdir(dest, { recursive: true });
  if (!(await lstat(dest)).isDirectory()) throw Error("The destination must be a directory, not a symlink.");
  const work = await mkdtemp(join(tmpdir(), "onedrive-photos-"));
  const profile = join(work, "chrome");
  let chrome, browser;
  let launchError;
  let exited;
  let interrupted = false;
  const stop = () => {
    interrupted = true;
    chrome?.kill();
  };
  process.once("SIGINT", stop);
  process.once("SIGTERM", stop);
  try {
    chrome = spawn(values.chrome ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
      "--headless", "--incognito", "--no-first-run", "--disable-background-networking",
      `--user-data-dir=${profile}`, "--remote-debugging-port=0", url.href,
    ], { stdio: "ignore" });
    chrome.once("error", (error) => { launchError = error; });
    exited = new Promise((done) => chrome.once("close", done));
    const deadline = Date.now() + 25000;
    let port;
    while (!port && Date.now() < deadline) {
      if (interrupted) throw Error("Interrupted.");
      if (launchError) throw launchError;
      if (chrome.exitCode !== null) throw Error(`Chrome exited with code ${chrome.exitCode}.`);
      try {
        port = Number((await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n")[0]);
      } catch (error) {
        if (error.code !== "ENOENT") throw error;
      }
      if (!port) await sleep(200);
    }
    if (!port) throw Error("Isolated Chrome did not start.");
    browser = await browserConnection(`http://127.0.0.1:${port}`, url.hostname);
    await browser.send("Page.enable");
    await unlock(browser, url.hostname, values["password-stdin"]);
    const all = await listFolders(browser);
    if (values.folder !== undefined && !all.some(([name]) => name === values.folder)) {
      throw Error(`Folder not found: ${values.folder}`);
    }
    const wanted = all.filter(([name]) => values.folder === undefined || name === values.folder);
    const nonempty = wanted.filter(([, count]) => count > 0).sort((a, b) => a[1] - b[1]);
    const existing = new Set((await readdir(dest)).map((name) => name.normalize("NFD").toLowerCase()));
    const plan = nonempty.filter(([name]) => !existing.has(name.normalize("NFD").toLowerCase()));
    const skipped = nonempty.length - plan.length;
    if (skipped) console.log(`Leaving ${skipped} existing destination folders untouched.`);
    for (const [name, count] of plan) {
      const stage = await mkdtemp(join(work, "folder-"));
      const archive = await browser.download(name, stage);
      await extract(archive, dest, name, count);
      await rm(stage, { recursive: true });
    }
    console.log(`Saved ${plan.length} folders; ${wanted.length - nonempty.length} empty, ${skipped} already present.`);
  } finally {
    process.off("SIGINT", stop);
    process.off("SIGTERM", stop);
    browser?.close();
    chrome?.kill();
    if (exited) {
      let timeout;
      await Promise.race([exited, new Promise((done) => { timeout = setTimeout(done, 5000); })]);
      clearTimeout(timeout);
    }
    await rm(work, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
