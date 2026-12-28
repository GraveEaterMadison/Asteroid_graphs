import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";
const root=path.resolve("web"),out=path.resolve("artifacts/analysis");
const mime={".html":"text/html; charset=utf-8",".css":"text/css; charset=utf-8",".js":"text/javascript; charset=utf-8",".json":"application/json; charset=utf-8",".ttf":"font/ttf"};
async function main(){
 fs.mkdirSync(out,{recursive:true});
 const server=http.createServer((req,res)=>{const p=decodeURIComponent(new URL(req.url,"http://localhost").pathname),rel=p==="/"?"index.html":p.slice(1),file=path.resolve(root,rel);if(!file.startsWith(root+path.sep)||!fs.existsSync(file)){res.writeHead(404).end("Not found");return;}res.writeHead(200,{"Content-Type":mime[path.extname(file)]||"application/octet-stream"});fs.createReadStream(file).pipe(res);});
 await new Promise(r=>server.listen(0,"127.0.0.1",r));const port=server.address().port,browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1280,height:1000},acceptDownloads:true});
  page.on("pageerror",e=>console.error("Analysis page error:",e.stack||e.message));
  await page.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});
  await page.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot")&&/catalogue objects/.test(document.querySelector("#analysis-status")?.textContent||""),{timeout:30000});
  const graph=()=>page.evaluate(()=>{const gd=document.querySelector("#workbench-plot.js-plotly-plot");return {types:gd.data.map(t=>t.type),count:gd.data.reduce((n,t)=>n+(t.x?.length||t.y?.length||0),0),legend:gd.layout.showlegend,summary:document.querySelector("#graph-summary").textContent};});
  assert.match(await page.locator("#graph-summary").textContent(),/Median .*plotted .*excluded/,"graph must report median, plotted and excluded counts");
  await page.locator("#preset").selectOption("orbit");await page.locator("#colour-field").selectOption("class");await page.waitForTimeout(200);
  assert.match((await graph()).summary,/Colour legend groups:/,"categorical colours must have a named legend");
  assert.equal((await graph()).legend,true,"categorical colour legend must be visible");
  await page.locator("#colour-field").selectOption("H");await page.waitForTimeout(200);
  assert.equal(Boolean((await graph()).legend),false,"numeric colour must use a continuous colour scale");
  await page.locator("#preset").selectOption("a-i");await page.waitForTimeout(150);assert.equal(await page.locator("#x-field").inputValue(),"a");assert.equal(await page.locator("#y-field").inputValue(),"i");
  await page.locator("#preset").selectOption("q-Q");await page.waitForTimeout(150);assert.equal(await page.locator("#y-field").inputValue(),"Q");
  for(const preset of ["H-dist","diam-dist"]){await page.locator("#preset").selectOption(preset);await page.waitForTimeout(150);assert.equal((await graph()).types[0],"bar","distribution preset uses histogram trace");}
  await page.locator("#preset").selectOption("diam-dist");await page.locator("#log-x").check();await page.waitForTimeout(200);
  const bins=await page.evaluate(()=>{const t=document.querySelector("#workbench-plot.js-plotly-plot").data[0];return {x:t.x,width:t.width,axis:document.querySelector("#workbench-plot.js-plotly-plot").layout.xaxis.type};});
  assert.equal(bins.axis,"log");assert.ok(bins.x.length>5&&bins.width.length===bins.x.length,"log histogram must have explicit geometric bins");const ratios=bins.x.slice(1).map((v,i)=>v/bins.x[i]);assert.ok(ratios.every(v=>Math.abs(v-ratios[0])<1e-6),"log bin centres must be geometrically spaced");
  await page.locator("#preset").selectOption("albedo-diam");await page.waitForTimeout(150);assert.equal(await page.locator("#x-field").inputValue(),"diameter");assert.equal(await page.locator("#y-field").inputValue(),"albedo");
  await page.locator("#preset").selectOption("discoveries");await page.waitForTimeout(150);assert.equal((await graph()).types[0],"bar");
  await page.locator("#preset").selectOption("classes");await page.waitForTimeout(150);assert.equal((await graph()).types[0],"bar");
  await page.locator("#graph-type").selectOption("box");await page.waitForTimeout(200);assert.equal((await graph()).types[0],"box");assert.equal(await page.locator("#workbench-plot.js-plotly-plot").evaluate(gd=>gd.data[0].boxpoints),"all");
  await page.locator("#graph-type").selectOption("density");await page.waitForTimeout(200);assert.equal((await graph()).types[0],"histogram2dcontour");
  await page.locator("#graph-type").selectOption("scatter");await page.locator("#preset").selectOption("orbit");await page.waitForTimeout(250);
  const firstId=await page.evaluate(()=>document.querySelector("#workbench-plot.js-plotly-plot").data[0].customdata[0]);
  await page.evaluate(id=>{const gd=document.querySelector("#workbench-plot.js-plotly-plot");gd.emit("plotly_selected",{points:[{customdata:id}]});},firstId);
  await page.waitForFunction(()=>document.querySelector("#selected-objects a")!==null);
  const href=await page.locator("#selected-objects a").first().getAttribute("href");assert.match(href,/explorer\.html\?object=/,"selected asteroid links to Explorer");const expectedName=(await page.locator("#selected-objects a").first().textContent()).replace(" · open in Explorer","");await page.locator("#selected-objects a").first().click();await page.waitForURL(/explorer\.html\?object=/);await page.waitForFunction(()=>document.querySelector("#object-name")?.textContent.trim().length>0,{timeout:30000});assert.equal((await page.locator("#object-name").textContent()).trim(),expectedName,"Explorer must open the selected asteroid");await page.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});await page.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot"));
  await page.locator("#clear-selection").click();assert.match(await page.locator("#selection-summary").textContent(),/0 objects selected/);
  await page.locator("#x-error").selectOption("sigma_a");await page.locator("#y-error").selectOption("sigma_e");await page.locator("#log-x").check();await page.locator("#log-y").check();await page.waitForTimeout(200);
  const errors=await page.evaluate(()=>{const t=document.querySelector("#workbench-plot.js-plotly-plot").data[0];return {x:t.error_x?.array?.length||0,y:t.error_y?.array?.length||0,xt:document.querySelector("#workbench-plot.js-plotly-plot").layout.xaxis.type,yt:document.querySelector("#workbench-plot.js-plotly-plot").layout.yaxis.type};});
  assert.ok(errors.x>0&&errors.y>0);assert.equal(errors.xt,"log");assert.equal(errors.yt,"log");
  await page.locator("#class-filter").selectOption({index:1});await page.waitForTimeout(150);assert.match(await page.locator("#filter-summary").textContent(),/match shared filters/);await page.locator("#clear-filters").click();
  const csvPromise=page.waitForEvent("download");await page.locator("#export-csv").click();assert.match((await csvPromise).suggestedFilename(),/\.csv$/);
  const pngPromise=page.waitForEvent("download");await page.locator("#export-png").click();assert.match((await pngPromise).suggestedFilename(),/\.png$/);
  await page.locator("#preset").selectOption("moid");await page.waitForTimeout(400);await page.screenshot({path:path.join(out,"analysis-desktop.png"),fullPage:true});
  const phone=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await phone.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});await phone.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot"),{timeout:30000});await phone.locator("#preset").selectOption("H-dist");await phone.waitForTimeout(400);
  const dimensions=await phone.evaluate(()=>({width:document.documentElement.scrollWidth,viewport:innerWidth}));assert.equal(dimensions.width,dimensions.viewport,"mobile page must not overflow horizontally");
  await phone.screenshot({path:path.join(out,"analysis-phone.png"),fullPage:true});
  fs.copyFileSync(path.join(out,"analysis-desktop.png"),path.join(root,"analysis-desktop.png"));fs.copyFileSync(path.join(out,"analysis-phone.png"),path.join(root,"analysis-phone.png"));
  console.log("Analysis workbench tests passed: scatter, box, 2D density, all requested presets, categorical legends, continuous colour, geometric log bins, median/count/exclusion stats, selection-to-Explorer, shared filters, exports, phone and desktop.");
 }finally{await browser.close();await new Promise(r=>server.close(r));}
}
main().catch(e=>{console.error(e);process.exitCode=1;});