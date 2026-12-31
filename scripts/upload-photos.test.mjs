import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { main } from "./upload-photos.mjs";

const script = fileURLToPath(new URL("./upload-photos.mjs", import.meta.url));
const graph = "https://graph.microsoft.com/v1.0/drives/b!sample/items/folder!1";
const uploadUrl = "https://uploads.example.invalid/session?secret=fake-session-token";
const token = "fake.graph.token";
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jVq0AAAAASUVORK5CYII=", "base64");

async function fixture(t) {
  const source = await mkdtemp(join(tmpdir(), "hockey-pic-upload-"));
  t.after(() => rm(source, { recursive: true }));
  return { source, args: ["--source", source, "--drive-id", "b!sample", "--folder-id", "folder!1"] };
}

test("standalone dry-run works without a token and lists only eligible top-level files", async t => {
  const { source, args } = await fixture(t);
  await mkdir(join(source, "nested"));
  await Promise.all([
    writeFile(join(source, "R0001 Sample.PNG"), png),
    writeFile(join(source, "nested", "other.png"), png),
    writeFile(join(source, "notes.txt"), "sample"),
    writeFile(join(source, "._R0001.PNG"), png),
    symlink("R0001 Sample.PNG", join(source, "linked.png")),
  ]);
  const result = spawnSync(process.execPath, [script, ...args, "--dry-run"], { env: {}, encoding: "utf8" });
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout, `Dry run: 1 photo(s) to drive b!sample, folder folder!1.\n"R0001 Sample.PNG" (${png.length} bytes)\n`);
});

test("rejects a sharing link and refuses live upload without credentials", async t => {
  const { source, args } = await fixture(t);
  await writeFile(join(source, "sample.png"), png);
  let networkCalls = 0;
  const options = { env: {}, fetch: async () => { networkCalls++; } };
  await assert.rejects(main([...args, "--folder-id", "https://example.invalid/share"], options), /Graph IDs/);
  await assert.rejects(main(args, options), /MS_GRAPH_ACCESS_TOKEN/);
  assert.equal(networkCalls, 0);
});

test("uses authenticated Graph requests and sends only photo bytes to the upload session", async t => {
  const { source, args } = await fixture(t);
  const name = "R0001 sample #1.PNG";
  await writeFile(join(source, name), png);
  const logs = [];
  const calls = [];
  const responses = [
    Response.json({ folder: {} }),
    Response.json({ uploadUrl }),
    new Response(null, { status: 201 }),
  ];
  await main(args, {
    env: { MS_GRAPH_ACCESS_TOKEN: token },
    log: line => logs.push(line),
    fetch: async (url, options) => {
      calls.push({ url: String(url), ...options });
      return responses.shift();
    },
  });
  assert.deepEqual(calls.map(call => call.url), [
    `${graph}?$select=folder`,
    `${graph}:/R0001%20sample%20%231.PNG:/createUploadSession`,
    uploadUrl,
  ]);
  assert.equal(calls[0].headers.Authorization, `Bearer ${token}`);
  assert.equal(calls[1].headers.Authorization, `Bearer ${token}`);
  assert.equal(calls[1].method, "POST");
  assert.deepEqual(JSON.parse(calls[1].body), {
    item: { "@microsoft.graph.conflictBehavior": "fail", name },
  });
  assert.equal(calls[2].method, "PUT");
  assert.deepEqual(calls[2].headers, {
    "Content-Length": String(png.length),
    "Content-Range": `bytes 0-${png.length - 1}/${png.length}`,
  });
  assert.deepEqual(calls[2].body, png);
  assert.ok(calls.every(call => call.redirect === "error"));
  assert.deepEqual(logs, [`Uploaded "${name}" (1/1).`]);
});

test("streams sequential fragments and fails on a final conflict without logging secrets or advancing", async t => {
  const { source, args } = await fixture(t);
  const fragment = 10 * 1024 * 1024;
  await writeFile(join(source, "first.jpg"), Buffer.alloc(fragment + 3, 42));
  await writeFile(join(source, "second.png"), png);
  const requests = [];
  const responses = [
    Response.json({ folder: {} }),
    Response.json({ uploadUrl }),
    new Response(null, { status: 202 }),
    new Response(`${token} ${uploadUrl}`, { status: 409 }),
  ];
  const logs = [];
  await assert.rejects(main(args, {
    env: { MS_GRAPH_ACCESS_TOKEN: token },
    log: line => logs.push(line),
    fetch: async (_url, options) => {
      requests.push([options.method, options.headers["Content-Range"], options.body?.length]);
      return responses.shift();
    },
  }), /^Error: "first.jpg": Uploading file bytes failed \(HTTP 409\)\. A same-name item or another destination conflict prevented the upload\. 0 of 2 uploads confirmed\.$/);
  assert.deepEqual(requests.slice(2), [
    ["PUT", `bytes 0-${fragment - 1}/${fragment + 3}`, fragment],
    ["PUT", `bytes ${fragment}-${fragment + 2}/${fragment + 3}`, 3],
  ]);
  assert.deepEqual(logs, []);
});
