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
  ".json": "application/json; charset=utf-8"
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
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, timezoneId: "Asia/Kolkata" });
    await page.goto("http://127.0.0.1:" + address.port + "/", { waitUntil: "networkidle" });
    await page.waitForFunction(() => {
      const value = document.querySelector("#countdown")?.textContent || "";
      return value.trim() !== "" && value.trim() !== "—";
    }, { timeout: 15000 });

    const result = await page.evaluate(() => ({
      title: document.title,
      viewportWidth: window.innerWidth,
      documentWidth: document.documentElement.scrollWidth,
      columns: getComputedStyle(document.querySelector(".feature-grid")).gridTemplateColumns,
      distance: document.querySelector("#apophis-distance").textContent,
      rows: document.querySelectorAll("#approach-rows tr").length,
      footerVisible: Boolean(document.querySelector("#data-updated")?.textContent),
      localApproachDate: document.querySelector("#approach-date")?.textContent || "",
      citySelector: Boolean(document.querySelector("#city-select")),
      birthdayControl: Boolean(document.querySelector("#birthday-date")),
      sentryLabel: document.querySelector("#sentry-label")?.textContent || "",
      size: document.querySelector("#apophis-size")?.textContent || ""
    }));
    assert.equal(result.viewportWidth, 390);
    assert.ok(result.documentWidth <= result.viewportWidth, "page must not overflow horizontally on a phone");
    assert.equal(result.columns.trim().split(/\s+/).length, 1, "metric cards should stack on a phone");
    assert.notEqual(result.distance, "—", "Apophis distance should load from generated JPL data");
    assert.ok(result.rows > 0, "upcoming approach rows should render");
    assert.ok(result.footerVisible, "source/update footer should render");
    assert.match(result.localApproachDate, /Apr 14, 2029/, "India local date must roll over to 14 April 2029");
    assert.ok(result.citySelector, "city selector should render");
    assert.ok(result.birthdayControl, "birthday lookup should render");
    assert.notEqual(result.sentryLabel, "—", "plain-language Sentry status should render");
    assert.notEqual(result.size, "—", "Apophis size comparison should render");

    await page.locator("#birthday-date").fill("2000-04-13");
    await page.locator("#birthday-search").click();
    const birthdayResult = await page.locator("#birthday-result").textContent();
    assert.ok(birthdayResult && birthdayResult.length > 20, "birthday lookup should return an explanation");

    await page.locator("#city-select").selectOption("london");
    const cityTimezone = await page.locator("#city-timezone").textContent();
    assert.match(cityTimezone || "", /Europe\/London/, "city selector should switch the displayed time zone");
    console.log("Mobile viewport smoke test passed:", JSON.stringify(result));
  } finally {
    await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
