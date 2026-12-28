import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";
const root=path.resolve("web"),out=path.resolve("artifacts/analysis");
const mime={".html":"text/html; charset=utf-8",".css":"text/css; charset=utf-8",".js":"text/javascript; charset=utf-8",".json":"application/json; charset=utf-8",".bin":"application/octet-stream",".ttf":"font/ttf"};
async function main(){
 fs.mkdirSync(out,{recursive:true});
 const server=http.createServer((req,res)=>{const p=decodeURIComponent(new URL(req.url,"http://localhost").pathname);const rel=p==="/"?"index.html":p.slice(1);const file=path.resolve(root,rel);if(!file.startsWith(root+path.sep)||!fs.existsSync(file)){res.writeHead(404).end("Not found");return;}res.writeHead(200,{"Content-Type":mime[path.extname(file)]||"application/octet-stream"});fs.createReadStream(file).pipe(res);});
 await new Promise(r=>server.listen(0,"127.0.0.1",r));const port=server.address().port,browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1280,height:1000},acceptDownloads:true});
  await page.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});
  await page.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot")&&/catalogue objects/.test(document.querySelector("#analysis-status")?.textContent||""),{timeout:30000});
  assert.equal(await page.locator("#workbench-plot.js-plotly-plot").count(),1,"the workbench graph must render");
  const initial=await page.locator("#graph-summary").textContent();assert.match(initial,/plotted objects/);
  await page.locator("#preset").selectOption("moid");await page.waitForFunction(()=>document.querySelector("#x-field").value==="moid");
  assert.equal(await page.locator("#x-field").inputValue(),"moid");
  assert.match(await page.locator("#graph-summary").textContent(),/categories:/,"categorical colour field must be explained");
  await page.locator("#colour-field").selectOption("H");await page.waitForTimeout(120);assert.match(await page.locator("#graph-summary").textContent(),/continuous colour scale/,"numeric colour field must use a continuous scale");
  await page.locator("#x-field").selectOption("q");await page.locator("#y-field").selectOption("i");await page.waitForTimeout(120);assert.equal(await page.locator("#x-field").inputValue(),"q");assert.equal(await page.locator("#y-field").inputValue(),"i");
  await page.locator("#preset").selectOption("orbit");await page.locator("#x-error").selectOption("sigma_a");await page.locator("#y-error").selectOption("sigma_e");
  await page.locator("#log-x").check();await page.locator("#log-y").check();
  const chart=await page.evaluate(()=>{const gd=document.querySelector("#workbench-plot.js-plotly-plot");return {x:gd.data[0].xaxis||null,ex:gd.data[0].error_x?.array?.length||0,ey:gd.data[0].error_y?.array?.length||0,layoutX:gd.layout.xaxis.type,layoutY:gd.layout.yaxis.type};});
  assert.equal(chart.layoutX,"log");assert.equal(chart.layoutY,"log");assert.ok(chart.ex>0,"X error bars must render from the selected uncertainty field");assert.ok(chart.ey>0,"Y error bars must render from the selected uncertainty field");
  await page.locator("#class-filter").selectOption({index:1});await page.waitForTimeout(150);
  const filtered=await page.locator("#filter-summary").textContent();assert.match(filtered,/match the shared filters/);
  await page.locator("#clear-filters").click();await page.waitForFunction(()=>document.querySelector("#class-filter").value==="");
  for(const preset of ["inclination","size-h","period-diameter"]){await page.locator("#preset").selectOption(preset);await page.waitForTimeout(120);assert.ok(await page.locator("#workbench-plot.js-plotly-plot").count(),preset+" preset must render a graph");}
  await page.locator("#preset").selectOption("period-diameter");await page.waitForTimeout(150);
  assert.equal(await page.locator("#x-field").inputValue(),"diameter");assert.equal(await page.locator("#y-field").inputValue(),"rot_per");
  const csvPromise=page.waitForEvent("download");await page.locator("#export-csv").click();const csv=await csvPromise;assert.match(csv.suggestedFilename(),/\.csv$/);
  const pngPromise=page.waitForEvent("download");await page.locator("#export-png").click();const png=await pngPromise;assert.match(png.suggestedFilename(),/\.png$/);
  await page.locator("#preset").selectOption("moid");await page.waitForTimeout(500);
  await page.screenshot({path:path.join(out,"analysis-desktop.png"),fullPage:true});
  const phone=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await phone.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});await phone.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot")&&/catalogue objects/.test(document.querySelector("#analysis-status")?.textContent||""),{timeout:30000});await phone.locator("#preset").selectOption("moid");await phone.waitForTimeout(500);
  const dimensions=await phone.evaluate(()=>({width:document.documentElement.scrollWidth,viewport:innerWidth,plot:document.querySelector("#workbench-plot").getBoundingClientRect().width}));
  assert.equal(dimensions.width,dimensions.viewport,"mobile workbench must not overflow horizontally");
  await phone.screenshot({path:path.join(out,"analysis-phone.png"),fullPage:true});
  fs.copyFileSync(path.join(out,"analysis-desktop.png"),path.join(root,"analysis-desktop.png"));
  fs.copyFileSync(path.join(out,"analysis-phone.png"),path.join(root,"analysis-phone.png"));
  console.log("Analysis workbench tests passed: presets, shared filters, log axes, error-bar controls, CSV export, PNG export, desktop and phone screenshots.");
 }finally{await browser.close();await new Promise(r=>server.close(r));}
}
main().catch(e=>{console.error(e);process.exitCode=1;});