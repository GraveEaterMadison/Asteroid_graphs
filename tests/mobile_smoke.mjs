import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";

const root = path.resolve("web");
const mime = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".ttf": "font/ttf"
};

async function main() {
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

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const browser = await chromium.launch({ headless: true });
  try {
    for (const width of [390, 1280]) {
      const page = await browser.newPage({
        viewport: { width, height: 900 },
        deviceScaleFactor: 1,
        timezoneId: "Asia/Kolkata"
      });
      await page.goto("http://127.0.0.1:" + address.port + "/", { waitUntil: "networkidle" });
      await page.waitForFunction(() => {
        const value = document.querySelector("#countdown")?.textContent || "";
        return value.trim() !== "" && !value.includes("Calculating");
      }, { timeout: 15000 });

      const result = await page.evaluate(() => ({
        viewportWidth: window.innerWidth,
        documentWidth: document.documentElement.scrollWidth,
        title: document.title,
        headline: document.querySelector("h1")?.textContent.replace(/\s+/g, " ").trim(),
        localApproachDate: document.querySelector("#approach-date")?.textContent || "",
        approachRows: document.querySelectorAll("#approach-rows tr").length,
        scaleRows: document.querySelectorAll("#approach-distance-plot .scale-row").length,
        diagram: Boolean(document.querySelector("#apophis-marker")),
        city: Boolean(document.querySelector("#city-select")),
        birthday: Boolean(document.querySelector("#birthday-date")),
        about: Boolean(document.querySelector("#about-title")),
        loadingDash: [...document.querySelectorAll("body *")].some((node) =>
          node.children.length === 0 && node.textContent.trim() === "—")
      }));
      assert.equal(result.documentWidth, result.viewportWidth, "page must not overflow horizontally");
      assert.match(result.headline, /Apophis passes Earth in April 2029/);
      assert.match(result.localApproachDate, /Apr 14, 2029/, "India local date must be 14 April 2029");
      assert.ok(result.approachRows > 0, "the close-approach table should render");
      assert.equal(result.scaleRows, 10, "the distance scale should plot ten passes");
      assert.ok(result.diagram && result.city && result.birthday && result.about);
      assert.ok(await page.locator("#sky-finder-title").count(), "Sky Finder should render");
      assert.ok(await page.locator("#sky-enable-sensors").count(), "sensor permission must be user-initiated");
      assert.equal(result.loadingDash, false, "the page must not show lone dash placeholders");

      if (width === 390) {
        await page.locator("#birthday-date").fill("2000-04-13");
        await page.locator("#birthday-search").click();
        const birthdayResult = await page.locator("#birthday-result").textContent();
        assert.ok(birthdayResult && birthdayResult.length > 20, "birthday lookup should return a result");
      }
      await page.close();
    }
    console.log("Almanac layout smoke tests passed at 390px and 1280px.");
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
