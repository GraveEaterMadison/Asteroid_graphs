import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";

const root = path.resolve("web");
const pending = { status: "pending" };
const completed = {
  status: "completed",
  bootstrapReplicates: 1000,
  measured: {
    best: { beta: 1.8, error: 0.1, minDiameter: 0.2, n: 120, ks: 0.05 },
    candidates: [{ minDiameter: 0.2, beta: 1.8, error: 0.1 }],
    fullP: { p: 0.2, replicates: 1000 },
    stable: null
  },
  h: {
    best: { beta: 1.7, error: 0.1, minDiameter: 0.25, n: 110, ks: 0.06 },
    candidates: [{ minDiameter: 0.25, beta: 1.7, error: 0.1 }],
    fullP: { p: 0.3, replicates: 1000 },
    stable: null,
    rounding: {
      replicates: 100,
      beta: { median: 1.7, low: 1.6, high: 1.8 },
      ks: { median: 0.06, low: 0.05, high: 0.07 },
      dmin: { median: 0.25 }
    }
  },
  albedoSpread: {
    replicates: 100,
    beta: { median: 1.9, low: 1.8, high: 2.0 },
    dmin: { median: 0.3 }
  }
};

async function main() {
  for (const required of ["neo-index.json", "plotly.min.js", "analysis.html"]) {
    assert.ok(fs.existsSync(path.join(root, required)), "built site is missing " + required);
  }
  const server = http.createServer((req, res) => {
    const pathname = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
    const relative = pathname === "/" ? "index.html" : pathname.slice(1);
    const file = path.resolve(root, relative);
    if (!file.startsWith(root + path.sep) || !fs.existsSync(file)) {
      res.writeHead(404).end("Not found");
      return;
    }
    const ext = path.extname(file);
    res.writeHead(200, { "Content-Type": ext === ".json" ? "application/json" : ext === ".js" ? "text/javascript" : "text/html" });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    const base = "http://127.0.0.1:" + server.address().port;
    await page.route("**/size-fit-diagnostics.json", route => route.fulfill({
      status: 200, contentType: "application/json", body: JSON.stringify(pending)
    }));
    await page.goto(base + "/analysis.html", { waitUntil: "networkidle" });
    await page.waitForFunction(() => /Exact size-fit diagnostics are pending/.test(document.querySelector("#size-fit-summary")?.textContent || ""));
    assert.match(await page.locator("#size-fit-summary").textContent(), /No previous fit is being shown/);
    await page.waitForFunction(() => {
      const plot = document.querySelector("#size-slope-plot");
      return plot && Array.isArray(plot.data) && plot.data.length === 0;
    });
    assert.equal(await page.evaluate(() => document.querySelector("#size-slope-plot").data.length), 0,
      "pending diagnostics must not display a slope fit");

    await page.unroute("**/size-fit-diagnostics.json");
    await page.route("**/size-fit-diagnostics.json", route => route.fulfill({
      status: 200, contentType: "application/json", body: JSON.stringify(completed)
    }));
    await page.reload({ waitUntil: "networkidle" });
    await page.waitForFunction(() => /SBDB-reported diameters: β =/.test(document.querySelector("#size-fit-summary")?.textContent || ""));
    assert.match(await page.locator("#size-fit-summary").textContent(), /new full-sample p=0\.200/);
    await page.waitForFunction(() => document.querySelector("#size-slope-plot")?.data?.length > 0);
    console.log("Size-fit status tests passed: pending state shows no fit; completed state displays diagnostics.");
  } finally {
    await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
}
main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
