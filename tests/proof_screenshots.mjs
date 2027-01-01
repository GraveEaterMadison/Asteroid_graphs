import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";

const root = path.resolve("web");
const output = path.resolve("artifacts/proof");
const mime = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".bin": "application/octet-stream",
  ".ttf": "font/ttf"
};

async function main() {
  fs.mkdirSync(output, { recursive: true });
  for (const required of ["data.json", "neo-index.json", "neo-orbits.bin", "sky-data.json", "plotly.min.js", "explorer-libraries.js", "sky-libraries.js"]) {
    assert.ok(fs.existsSync(path.join(root, required)), "built site is missing " + required);
  }
  const catalogue = JSON.parse(fs.readFileSync(path.join(root, "neo-index.json"), "utf8"));
  assert.ok(Array.isArray(catalogue.objects) && catalogue.objects.length > 0, "built asteroid catalogue must contain real objects");
  const asteroid = catalogue.objects.find(o => String(o.name || o.pdes || "").trim());
  assert.ok(asteroid, "built catalogue must contain a searchable asteroid");
  const asteroidName = String(asteroid.name || asteroid.pdes).trim();

  const server = http.createServer((req, res) => {
    const pathname = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
    const relative = pathname === "/" ? "index.html" : pathname.slice(1);
    const file = path.resolve(root, relative);
    if (!file.startsWith(root + path.sep) || !fs.existsSync(file)) {
      res.writeHead(404).end("Not found");
      return;
    }
    res.writeHead(200, { "Content-Type": mime[path.extname(file)] || "application/octet-stream" });
    fs.createReadStream(file).pipe(res);
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const port = server.address().port;
  const browser = await chromium.launch({ headless: true });
  const errors = [];

  try {
    for (const width of [390, 1280]) {
      const height = width === 390 ? 844 : 900;
      for (const route of [
        { path: "/", name: "apophis", fullPage: true },
        { path: "/explorer.html", name: "explorer", fullPage: false },
        { path: "/analysis.html", name: "graphs", fullPage: true }
      ]) {
        const page = await browser.newPage({
          viewport: { width, height },
          deviceScaleFactor: 1,
          isMobile: width === 390,
          hasTouch: width === 390,
          timezoneId: "Asia/Kolkata"
        });
        const pageErrors = [];
        page.on("pageerror", error => pageErrors.push("pageerror: " + (error.stack || error.message)));
        page.on("requestfailed", request => {
          const failure = request.failure();
          console.error("FAILED REQUEST: " + request.url() + (failure?.errorText ? " (" + failure.errorText + ")" : ""));
          pageErrors.push("requestfailed: " + request.url() + (failure?.errorText ? " (" + failure.errorText + ")" : ""));
        });
        page.on("response", response => {
          if (response.status() >= 400) {
            console.error("FAILED HTTP " + response.status() + ": " + response.url());
            pageErrors.push("HTTP " + response.status() + ": " + response.url());
          }
        });
        page.on("console", message => {
          if (message.type() === "error") pageErrors.push("console: " + message.text());
        });

        await page.goto("http://127.0.0.1:" + port + route.path, { waitUntil: "networkidle" });
        if (route.name === "apophis") {
          await page.waitForFunction(() => {
            const countdown = document.querySelector("#countdown")?.textContent.trim();
            return countdown && !countdown.includes("Calculating") &&
              document.querySelectorAll("#approach-rows tr").length > 0;
          }, { timeout: 30000 });
          assert.match(await page.locator("#data-updated").textContent(), /Data fetched:/i, "Apophis source update metadata must render");
        } else if (route.name === "explorer") {
          await page.waitForFunction(() => document.querySelector("#orbit-view canvas"), { timeout: 30000 });
          await page.locator("#object-search").fill(asteroidName);
          await page.waitForFunction(() => document.querySelectorAll("#search-results button").length > 0, { timeout: 15000 });
          const firstResult = page.locator("#search-results button").first();
          await firstResult.click();
          await page.waitForFunction(() => document.querySelector("#object-panel").classList.contains("open"), { timeout: 10000 });
          assert.ok((await page.locator("#object-name").textContent()).trim(), "a real asteroid must be selected");
          assert.equal(await page.locator(".site-nav .nav-tab.active").getAttribute("aria-current"), "page");
          await page.screenshot({ path: path.join(output, "explorer-selected-" + width + ".png"), fullPage: false });
        } else {
          await page.waitForFunction(() => {
            const plot = document.querySelector("#workbench-plot.js-plotly-plot");
            return plot && plot.data && plot.data.length > 0 &&
              /catalogue objects/.test(document.querySelector("#analysis-status")?.textContent || "");
          }, { timeout: 30000 });
          assert.ok(await page.locator("#export-csv").isEnabled(), "loaded graph must expose CSV export");
        }

        await page.screenshot({
          path: path.join(output, route.name + "-" + width + ".png"),
          fullPage: route.fullPage
        });
        if (pageErrors.length) {
          errors.push(width + "px " + route.name + ":\n" + pageErrors.join("\n"));
        }
        await page.close();
      }
    }
    if (errors.length) console.error("Page proof failures (including failed request URLs):\n" + errors.join("\n"));
    assert.deepEqual(errors, [], "browser console/page/request errors are not allowed:\n" + errors.join("\n"));
    console.log("Page proof passed: Apophis, selected-asteroid Explorer and loaded Graphs at 390px and 1280px; no browser console or page errors.");
  } finally {
    await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
