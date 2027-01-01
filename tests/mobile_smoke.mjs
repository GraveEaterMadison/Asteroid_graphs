import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";

const root = path.resolve("web");
const screenshotDir = path.resolve("artifacts/layout");
fs.mkdirSync(screenshotDir,{recursive:true});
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
      const pageErrors = [];
      page.on("pageerror", error => pageErrors.push(error.stack || error.message));
      page.on("console", message => { if (message.type() === "error") pageErrors.push(message.text()); });
      await page.goto("http://127.0.0.1:" + address.port + "/", { waitUntil: "networkidle" });
      await page.waitForFunction(() => {
        const value = document.querySelector("#countdown")?.textContent || "";
        return value.trim() !== "" && !value.includes("Calculating");
      }, { timeout: 15000 });

      const result = await page.evaluate(() => ({
        navTabs: [...document.querySelectorAll(".site-nav .nav-tab")].map(a=>a.querySelector(":scope > span:last-child")?.textContent.trim()),
        activeTab: document.querySelector(".site-nav .nav-tab.active > span:last-child")?.textContent.trim(),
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
        scout: Boolean(document.querySelector("#scout-title")),
        scoutRows: document.querySelectorAll("#scout-board .scout-row").length,
        loadingDash: [...document.querySelectorAll("body *")].some((node) =>
          node.children.length === 0 && node.textContent.trim() === "—")
      }));
      assert.equal(result.documentWidth, result.viewportWidth, "page must not overflow horizontally");
      assert.deepEqual(result.navTabs,["Apophis","3D Explorer","Graphs"],"all pages share the same three tabs");
      assert.ok(result.activeTab,"current tab must be active");
      if(width===390) await page.screenshot({path:path.join(screenshotDir,"apophis-390.png"),fullPage:true});
      assert.match(result.headline, /Apophis passes Earth in April 2029/);
      assert.match(result.localApproachDate, /Apr 14, 2029/, "India local date must be 14 April 2029");
      assert.ok(result.approachRows > 0, "the close-approach table should render");
      assert.equal(result.scaleRows, 10, "the distance scale should plot ten passes");
      assert.ok(result.diagram && result.city && result.birthday && result.about && result.scout);
      const skyCheck = await page.evaluate(async () => {
        const d = await fetch("sky-data.json").then(r => r.json());
        const required = ["kolkata","delhi","london","cape-town"];
        return required.map(id => {
          const city = d.cities.find(item => item.id === id);
          return {id,points:city?.sky_path?.points?.length || 0,brightness:city?.apophis?.apparent_magnitude};
        });
      });
      assert.deepEqual(skyCheck.map(item=>item.id),["kolkata","delhi","london","cape-town"]);
      assert.ok(skyCheck.every(item=>item.points>=40),"each required city must have a full Horizons sky path");
      assert.ok(await page.locator("#sky-time-slider").count(),"time slider must be present");
      await page.locator("#city-select").selectOption("kolkata");
      await page.waitForFunction(()=>document.querySelector("#sky-time-label").textContent.includes("Kolkata"));
      assert.match(await page.locator("#sky-brightness").textContent(),/V /);
      assert.ok((await page.locator("#sky-path-line").getAttribute("d")).startsWith("M"));
      await page.locator("#sky-time-slider").evaluate(el=>{el.value="0";el.dispatchEvent(new Event("input",{bubbles:true}));});
      assert.ok(await page.locator("#sky-visibility").textContent().length>10);
      await page.locator("#city-select").selectOption("cape-town");
      await page.waitForFunction(()=>document.querySelector("#sky-time-label").textContent.includes("Cape Town"));
      assert.ok(await page.locator("#sky-add-calendar").isVisible());
      assert.ok(await page.locator("#sky-share-card").isVisible());
      const calendarDownloadPromise = page.waitForEvent("download");
      await page.locator("#sky-add-calendar").click();
      const calendarDownload = await calendarDownloadPromise;
      assert.match(calendarDownload.suggestedFilename(), /\\.ics$/,"calendar action must export an ICS file");
      const imageDownloadPromise = page.waitForEvent("download");
      await page.locator("#sky-share-card").click();
      const imageDownload = await imageDownloadPromise;
      assert.match(imageDownload.suggestedFilename(), /\\.png$/,"share action must export a PNG sky card when Web Share is unavailable");
      assert.ok(await page.locator("#sky-finder-title").count(), "Sky Finder should render");
      assert.ok(result.scoutRows >= 0, "Scout board must render candidates or an empty state");
      await page.evaluate(() => renderScout({available:true,count:0,candidates:[]}));
      assert.match(await page.locator("#scout-board").textContent(), /No unconfirmed objects are listed right now/);
      await page.evaluate(() => renderScout({available:true,count:1,candidates:[{designation:"TEST123",observations:4,brightness_vmag:21.4,closest_distance_km:384400,closest_distance_ld:1,uncertainty_arcmin:2.5,uncertainty_next_day_arcmin:3.1,last_updated_utc:"2026-12-28 12:00"}]}));
      assert.equal(await page.locator("#scout-board .scout-row").count(),1);
      assert.match(await page.locator("#scout-board").textContent(), /384,400 km/);
      assert.ok(await page.locator("#sky-enable-sensors").count(), "sensor permission must be user-initiated");
      assert.equal(result.loadingDash, false, "the page must not show lone dash placeholders");


      assert.ok(await page.evaluate(() => Boolean(window.SkyLibraries?.Astronomy && window.SkyLibraries?.geomagnetism)), "bundled libraries must load");
      const mathChecks = await page.evaluate(() => {
        const m = window.SkyFinderMath;
        return {
          magnetic:m.trueHeadingFromSensor({webkitCompassHeading:350},10),
          absolute:m.trueHeadingFromSensor({absolute:true,alpha:270},0),
          right:m.turnInstruction(10,350), left:m.turnInstruction(300,20),
          tilt:m.tiltInstruction(30,10), rose:m.roseRotation(90), east:m.compass(90), moonBelow:m.moonVisibility(-2), moonAbove:m.moonVisibility(2), right90:m.turnInstruction(90,0), left40:m.turnInstruction(320,0),
          covered:m.isCovered(200), outside:m.isCovered(200.1),
          farCityKm:m.nearest(0,0,[{latitude:22.5726,longitude:88.3639}]).distance
        };
      });
      assert.equal(mathChecks.magnetic,0);
      assert.equal(mathChecks.absolute,90);
      assert.equal(mathChecks.right,"Turn right 20°");
      assert.equal(mathChecks.left,"Turn left 80°");
      assert.equal(mathChecks.tilt,"Tilt phone up 20°");
      assert.equal(mathChecks.rose,-90);
      assert.equal(mathChecks.east,"E");
      assert.equal(mathChecks.moonBelow,"below the horizon");
      assert.equal(mathChecks.moonAbove,"above the horizon");
      assert.equal(mathChecks.right90,"Turn right 90°");
      assert.equal(mathChecks.left40,"Turn left 40°");
      assert.equal(mathChecks.covered,true);
      assert.equal(mathChecks.outside,false);
      assert.ok(mathChecks.farCityKm>200);
      const moonValidation=await page.evaluate(async()=>{
        const d=await fetch("sky-data.json").then(r=>r.json());
        return d.moon_validation.cities.map(c=>({
          name:c.name,reference:c.moon,
          calculated:window.SkyFinderMath.moonPosition(new Date(d.moon_validation.epoch_utc),c.latitude,c.longitude,c.altitude_m)
        }));
      });
      assert.equal(moonValidation.length,3);
      for(const item of moonValidation){
        const azError=Math.abs(((item.calculated.azimuth_deg-item.reference.azimuth_deg+540)%360)-180);
        const altError=Math.abs(item.calculated.altitude_deg-item.reference.altitude_deg);
        assert.ok(azError<1.0,item.name+" Moon azimuth must agree with Horizons within 1 degree");
        assert.ok(altError<1.0,item.name+" Moon altitude must agree with Horizons within 1 degree");
      }
      if (width === 390) {
        await page.context().grantPermissions(["geolocation"]);
        await page.context().setGeolocation({latitude:0,longitude:0});
        await page.locator("#sky-use-location").click();
        await page.waitForFunction(() => document.querySelector("#sky-finder-status").textContent.includes("finder doesn't cover"));
        assert.equal(await page.locator("#sky-compass").isVisible(),false,"outside-coverage locations must not show an arrow");
        await page.locator("#city-select").selectOption("kolkata");
        await page.waitForFunction(() => !document.querySelector("#sky-compass").hidden);
        await page.locator("#birthday-date").fill("2000-04-13");
        await page.locator("#birthday-search").click();
        const birthdayResult = await page.locator("#birthday-result").textContent();
        assert.ok(birthdayResult && birthdayResult.length > 20, "birthday lookup should return a result");
      }
      page.on("pageerror", error => console.error("Analysis page error:", error.stack || error.message));
      page.on("console", message => { if (message.type() === "error") console.error("Analysis console:", message.text()); });
      page.on("requestfailed", request => console.error("Analysis request failed:", request.url(), request.failure()?.errorText));
      page.on("response", response => { if (response.status() >= 400) console.error("Analysis HTTP " + response.status() + ":", response.url()); });
      await page.goto("http://127.0.0.1:" + address.port + "/analysis.html", { waitUntil: "networkidle" });
      await page.waitForTimeout(1500);
      const graphReady = await page.locator("#workbench-plot.js-plotly-plot").count();
      if (!graphReady) throw new Error("Analysis graph missing; status=" + await page.locator("#analysis-status").textContent() + "; graph=" + await page.locator("#graph-summary").textContent());
      const analysis = await page.evaluate(() => ({
        plots: document.querySelectorAll("#workbench-plot.js-plotly-plot").length,
        status: document.querySelector("#analysis-status")?.textContent || "",
        documentWidth: document.documentElement.scrollWidth,
        viewportWidth: window.innerWidth
      }));
      assert.equal(analysis.plots, 1, "Analysis workbench must render its configurable Plotly graph");
      assert.match(analysis.status, /catalogue objects/, "Analysis must report the loaded catalogue");
      assert.ok(await page.locator("#preset").count(), "Analysis must expose presets");
      assert.ok(await page.locator("#export-csv").isEnabled(), "Analysis must enable CSV export");
      assert.ok(await page.locator("#export-png").isEnabled(), "Analysis must enable PNG export");
      assert.equal(analysis.documentWidth, analysis.viewportWidth, "Analysis must not overflow horizontally");
      assert.ok(await page.locator(".preset-choice").count()>=5,"preset row must be available");
      assert.ok(await page.locator(".customise-sheet summary").count(),"custom controls must be in a sheet");
      assert.ok(await page.locator(".graph-subtab[data-view=size]").count(),"size analysis has its own sub-tab");
      if(width===390) await page.screenshot({path:path.join(screenshotDir,"graphs-390.png"),fullPage:true});
      if(width===390){await page.goto("http://127.0.0.1:"+address.port+"/explorer.html",{waitUntil:"networkidle"});await page.waitForFunction(()=>document.querySelector("#orbit-view canvas"),{timeout:30000});await page.screenshot({path:path.join(screenshotDir,"explorer-390.png"),fullPage:false});}
      assert.deepEqual(pageErrors, [], "page must not emit JavaScript or console errors: " + pageErrors.join("\n"));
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
