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
  await page.locator(".customise-sheet summary").click();
  const graph=()=>page.evaluate(()=>{const gd=document.querySelector("#workbench-plot.js-plotly-plot");return {types:gd.data.map(t=>t.type),count:gd.data.reduce((n,t)=>n+(t.x?.length||t.y?.length||0),0),legend:gd.layout.showlegend,summary:document.querySelector("#graph-summary").textContent};});
  assert.match(await page.locator("#graph-summary").textContent(),/Median .*plotted .*excluded/,"graph must report median, plotted and excluded counts");assert.match(await page.locator("#filter-summary").textContent(),/43,534 of 43,534|catalogue objects match shared filters/,"initial filter summary must reflect the loaded catalogue");
  await page.locator('.preset-choice[data-preset="orbit"]').click();await page.locator("#colour-field").selectOption("class");await page.waitForTimeout(200);
  assert.match((await graph()).summary,/Colour legend groups:/,"categorical colours must have a named legend");
  assert.equal((await graph()).legend,true,"categorical colour legend must be visible");
  await page.locator("#colour-field").selectOption("H");await page.waitForTimeout(200);
  assert.equal(Boolean((await graph()).legend),false,"numeric colour must use a continuous colour scale");
  await page.locator("#preset").selectOption("a-i");await page.waitForTimeout(150);assert.equal(await page.locator("#x-field").inputValue(),"a");assert.equal(await page.locator("#y-field").inputValue(),"i");
  await page.locator("#preset").selectOption("q-Q");await page.waitForTimeout(150);assert.equal(await page.locator("#y-field").inputValue(),"Q");
  await page.locator("#preset").selectOption("H-dist");await page.waitForTimeout(150);assert.equal((await graph()).types[0],"histogram","H distribution uses a linear histogram");await page.locator('.preset-choice[data-preset="diam-dist"]').click();await page.waitForTimeout(150);assert.equal((await graph()).types[0],"bar","diameter distribution uses geometric log bins by default");
  await page.locator('.preset-choice[data-preset="diam-dist"]').click();await page.locator("#log-x").check();await page.waitForTimeout(200);
  const bins=await page.evaluate(()=>{const t=document.querySelector("#workbench-plot.js-plotly-plot").data[0];return {x:t.x,width:t.width,axis:document.querySelector("#workbench-plot.js-plotly-plot").layout.xaxis.type};});
  assert.equal(bins.axis,"log");assert.equal((await graph()).types[0],"bar","log histogram uses explicit bars");assert.ok(bins.x.length>5&&bins.width.length===bins.x.length,"log histogram must have explicit geometric bins");const ratios=bins.x.slice(1).map((v,i)=>v/bins.x[i]);assert.ok(ratios.every(v=>Math.abs(v-ratios[0])<1e-6),"log bin centres must be geometrically spaced");const geometry=await page.evaluate(()=>{const gd=document.querySelector("#workbench-plot.js-plotly-plot");return {gap:gd.layout.bargap,line:gd.data[0].marker.line.width,centres:gd.data[0].x,widths:gd.data[0].width};});assert.equal(geometry.gap,0);assert.equal(geometry.line,0);assert.ok(geometry.widths.every(w=>w>0));await page.screenshot({path:path.join(out,"analysis-log-histogram.png"),fullPage:true});
  await page.locator("#preset").selectOption("albedo-diam");await page.waitForTimeout(150);assert.equal(await page.locator("#x-field").inputValue(),"diameter");assert.equal(await page.locator("#y-field").inputValue(),"albedo");
  await page.locator('.preset-choice[data-preset="discoveries"]').click();await page.waitForTimeout(150);assert.equal((await graph()).types[0],"bar");assert.equal(await page.locator("#preset option:checked").textContent(),"First observations per year");
  await page.locator("#preset").selectOption("classes");await page.waitForTimeout(150);assert.equal((await graph()).types[0],"bar");
  await page.locator("#graph-type").selectOption("box");await page.waitForTimeout(200);assert.equal((await graph()).types[0],"box");assert.equal(await page.locator("#workbench-plot.js-plotly-plot").evaluate(gd=>gd.data[0].boxpoints),"all");assert.ok((await page.locator("#workbench-plot.js-plotly-plot").evaluate(gd=>gd.data[0].text?.length||0))>0,"box hover must carry asteroid names");
  await page.locator("#graph-type").selectOption("density");await page.waitForTimeout(200);assert.equal((await graph()).types[0],"histogram2dcontour");
  await page.locator("#graph-type").selectOption("scatter");await page.locator('.preset-choice[data-preset="orbit"]').click();await page.waitForTimeout(250);
  const fitSample=Array.from({length:300},(_,i)=>0.2*Math.pow(1-(i+0.5)/300,-1/1.7));
  const stableProbe=await page.evaluate(()=>window.PowerLawFit.stableRange([
    {minDiameter:1,beta:2.00},{minDiameter:1.5,beta:2.02},{minDiameter:2,beta:2.01},
    {minDiameter:2.5,beta:2.03},{minDiameter:3,beta:2.02}
  ]));
  assert.equal(stableProbe.min,1,"stable band starts at the first qualifying cutoff");
  assert.equal(stableProbe.max,3,"stable band spans at least a factor of two");
  assert.equal(stableProbe.count,5,"stable band includes the qualifying candidate run");
  assert.ok(stableProbe.spread<=0.15,"stable band slope spread is at most 15%");
  const unstableProbe=await page.evaluate(()=>window.PowerLawFit.stableRange([
    {minDiameter:1,beta:1},{minDiameter:1.5,beta:1.5},{minDiameter:2,beta:2},
    {minDiameter:2.5,beta:1.5},{minDiameter:3,beta:1}
  ]));
  assert.equal(unstableProbe,null,"widely varying slopes must not be called stable");
  const synthetic=await page.evaluate(values=>window.__analysisTest.scanPowerLaw(values),fitSample);
  const brute=await page.evaluate(values=>window.__analysisTest.bruteForce(values),fitSample);
  assert.ok(Math.abs(synthetic.best.beta-brute.best.beta)<1e-12);assert.equal(synthetic.best.minDiameter,brute.best.minDiameter);assert.ok(Math.abs(synthetic.best.ks-brute.best.ks)<1e-12);
  assert.equal(synthetic.candidates.length,brute.candidates.length,"every unique cutoff with at least 50 objects is evaluated");
  const tiedSample=fitSample.map((v,i)=>i%3===0?Number(v.toFixed(2)):v);
  const tiedExact=await page.evaluate(values=>window.__analysisTest.scanPowerLaw(values),tiedSample);
  const tiedBrute=await page.evaluate(values=>window.__analysisTest.bruteForce(values),tiedSample);
  assert.equal(tiedExact.candidates.length,tiedBrute.candidates.length);for(let i=0;i<tiedExact.candidates.length;i++){assert.equal(tiedExact.candidates[i].minDiameter,tiedBrute.candidates[i].minDiameter);assert.ok(Math.abs(tiedExact.candidates[i].beta-tiedBrute.candidates[i].beta)<1e-12);assert.ok(Math.abs(tiedExact.candidates[i].ks-tiedBrute.candidates[i].ks)<1e-12,"duplicate observations must share one exact unique-cutoff candidate");}
  assert.ok(synthetic.best&&Math.abs(synthetic.best.beta-1.7)<0.12,"KS-selected MLE must recover the known cumulative slope in incomplete synthetic data");
  assert.ok(synthetic.best.minDiameter>=0.2,"KS cutoff must not fall below the synthetic detection limit");
  assert.ok(synthetic.candidates.length>5,"fit must scan multiple candidate lower cutoffs");
  const workerResult=await page.evaluate(async sample=>{const worker=new Worker("size-fit-worker.js");return await new Promise((resolve,reject)=>{const timer=setTimeout(()=>{worker.terminate();reject(new Error("size-fit worker timeout"));},120000);worker.onmessage=e=>{clearTimeout(timer);worker.terminate();resolve(e.data);};worker.onerror=e=>{clearTimeout(timer);worker.terminate();reject(e);};worker.postMessage({measured:sample,hValues:sample.map(d=>5*Math.log10(1329/(d*Math.sqrt(.147)))),replicates:1000,noiseReplicates:20,seed:11});});},fitSample);
  const workerFit=await page.evaluate(async values=>{const w=new Worker("size-fit-worker.js");return await new Promise((resolve,reject)=>{w.onmessage=e=>{w.terminate();resolve(e.data.fit);};w.onerror=e=>{w.terminate();reject(e);};w.postMessage({fitOnly:values});});},fitSample);
  assert.equal(workerFit.best.beta,synthetic.best.beta,"page and worker share identical β");
  assert.equal(workerFit.best.minDiameter,synthetic.best.minDiameter,"page and worker share identical Dmin");
  assert.equal(workerFit.best.ks,synthetic.best.ks,"page and worker share identical exact KS");
  console.log("Exact fit cross-check:",JSON.stringify({beta:synthetic.best.beta,Dmin:synthetic.best.minDiameter,KS:synthetic.best.ks,candidates:synthetic.candidates.length}));
  assert.equal(workerResult.measured.fullP.replicates,1000,"full-sample bootstrap must run 1,000 replicates");

  assert.ok(workerResult.measured.fullP.p>=0&&workerResult.measured.fullP.p<=1);
  assert.ok(workerResult.h.rounding.beta.low<=workerResult.h.rounding.beta.high);
  assert.ok(workerResult.albedoSpread.beta.low<=workerResult.albedoSpread.beta.high);
  console.log("Exact-bootstrap diagnostics:",JSON.stringify({measured:{beta:workerResult.measured.best.beta,Dmin:workerResult.measured.best.minDiameter,KS:workerResult.measured.best.ks,newP:workerResult.measured.fullP.p},h:{beta:workerResult.h.best.beta,Dmin:workerResult.h.best.minDiameter,KS:workerResult.h.best.ks,newP:workerResult.h.fullP.p,rounding:workerResult.h.rounding},albedoSpread:workerResult.albedoSpread}));
  assert.ok(Math.abs(workerResult.albedoSpread.beta.median-workerResult.h.best.beta)>1e-4,"object-to-object albedo variation must be tested for a slope change");
  assert.equal(workerResult.measured.best.n,workerResult.measured.n-workerResult.measured.best.index,"fitted tail sample count is consistent");
  assert.equal(workerResult.measured.fullP.replicates,1000);assert.equal(workerResult.h.fullP.replicates,1000);
  await page.waitForFunction(()=>/Exact size-fit diagnostics are pending|No completed fit matches|previous 48-cutoff\/tail-only p=/.test(document.querySelector("#size-fit-summary")?.textContent||""),{timeout:120000});
  const fitSummary=await page.locator("#size-fit-summary").textContent();
  if(/previous 48-cutoff\/tail-only p=/.test(fitSummary)){
   assert.ok(fitSummary.includes("Known catalogue sample is biased"));
   assert.match(fitSummary,/KS-selected Dmin/);assert.match(fitSummary,/H rounding test/);assert.match(fitSummary,/Object-to-object albedo test/);assert.match(fitSummary,/previous 48-cutoff\/tail-only p=/);assert.match(fitSummary,/new full-sample p=/);assert.match(fitSummary,/p ≤ 0.1/);
  }else{
   assert.match(fitSummary,/Exact size-fit diagnostics are pending|separate exact-fit workflow has been queued/);
   assert.doesNotMatch(fitSummary,/β = .*KS-selected Dmin/,"unfinished diagnostics must never be presented as results");
  }
  const slope=await page.evaluate(()=>document.querySelector("#size-slope-plot.js-plotly-plot").data);
  if(fitSummary.includes("previous 48-cutoff/tail-only p="))
   assert.ok(slope.length>=2&&slope.every(t=>t.error_y?.array?.length===t.x.length),"slope-vs-cutoff plot must show uncertainties");
  else assert.equal(slope.length,0,"uncomputed candidate slopes must not be plotted as completed diagnostics");
  assert.ok((await page.evaluate(()=>document.querySelector("#size-distribution-plot.js-plotly-plot").data.map(t=>t.name))).some(n=>n.includes("H-based estimates")));
  await page.locator("#diameter-max").fill("2");await page.locator("#diameter-max").dispatchEvent("change");
  assert.match(await page.locator("#size-fit-summary").textContent(),/FIT DISABLED.*upper diameter filter is active/);
  assert.equal((await page.evaluate(()=>document.querySelector("#size-distribution-plot.js-plotly-plot").data.some(t=>t.name.includes("KS-selected fit")))),false,"upper diameter filter must disable untruncated power-law fits");
  await page.locator("#clear-filters").click();
  const firstId=await page.evaluate(()=>document.querySelector("#workbench-plot.js-plotly-plot").data[0].customdata[0]);
  await page.evaluate(id=>{const gd=document.querySelector("#workbench-plot.js-plotly-plot");gd.emit("plotly_selected",{points:[{customdata:id}]});},firstId);
  await page.waitForFunction(()=>document.querySelector("#selected-objects a")!==null);
  const href=await page.locator("#selected-objects a").first().getAttribute("href");assert.match(href,/explorer\.html\?object=/,"selected asteroid links to Explorer");const expectedName=(await page.locator("#selected-objects a").first().textContent()).replace(" · open in Explorer","");await page.locator("#selected-objects a").first().click();await page.waitForURL(/explorer\.html\?object=/);await page.waitForFunction(()=>{const n=document.querySelector("#object-name")?.textContent.trim();return n&&n!=="Select an asteroid";},{timeout:30000});assert.equal((await page.locator("#object-name").textContent()).trim(),expectedName,"Explorer must open the selected asteroid");await page.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});await page.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot"));await page.locator(".customise-sheet summary").click();
  await page.locator("#clear-selection").click();assert.match(await page.locator("#selection-summary").textContent(),/0 objects selected/);
  await page.locator("#x-error").selectOption("sigma_a");await page.locator("#y-error").selectOption("sigma_e");await page.locator("#log-x").check();await page.locator("#log-y").check();await page.waitForTimeout(200);
  const errors=await page.evaluate(()=>{const t=document.querySelector("#workbench-plot.js-plotly-plot").data[0];return {x:t.error_x?.array?.length||0,y:t.error_y?.array?.length||0,xt:document.querySelector("#workbench-plot.js-plotly-plot").layout.xaxis.type,yt:document.querySelector("#workbench-plot.js-plotly-plot").layout.yaxis.type};});
  assert.ok(errors.x>0&&errors.y>0);assert.equal(errors.xt,"log");assert.equal(errors.yt,"log");
  await page.locator("#class-filter").selectOption({index:1});await page.waitForTimeout(150);assert.match(await page.locator("#filter-summary").textContent(),/match shared filters/);await page.locator("#clear-filters").click();
  const csvPromise=page.waitForEvent("download");await page.locator("#export-csv").click();assert.match((await csvPromise).suggestedFilename(),/\.csv$/);
  const pngPromise=page.waitForEvent("download");await page.locator("#export-png").click();assert.match((await pngPromise).suggestedFilename(),/\.png$/);
  await page.locator('.preset-choice[data-preset="moid"]').click();await page.waitForFunction(()=>/Exact size-fit diagnostics are pending|No completed fit matches|previous 48-cutoff\/tail-only p=/.test(document.querySelector("#size-fit-summary")?.textContent||""),{timeout:120000});await page.waitForTimeout(250);await page.screenshot({path:path.join(out,"analysis-desktop.png"),fullPage:true});
  const phone=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await phone.goto("http://127.0.0.1:"+port+"/analysis.html",{waitUntil:"networkidle"});await phone.waitForFunction(()=>document.querySelector("#workbench-plot.js-plotly-plot")&&/catalogue objects/.test(document.querySelector("#analysis-status")?.textContent||""),{timeout:30000});await phone.locator(".customise-sheet summary").click();await phone.locator("#preset").selectOption("H-dist");await phone.waitForFunction(()=>/Exact size-fit diagnostics are pending|No completed fit matches|previous 48-cutoff\/tail-only p=/.test(document.querySelector("#size-fit-summary")?.textContent||""),{timeout:120000});await phone.waitForTimeout(250);
  const dimensions=await phone.evaluate(()=>({width:document.documentElement.scrollWidth,viewport:innerWidth}));assert.equal(dimensions.width,dimensions.viewport,"mobile page must not overflow horizontally");
  await phone.screenshot({path:path.join(out,"analysis-phone.png"),fullPage:true});
  fs.copyFileSync(path.join(out,"analysis-desktop.png"),path.join(root,"analysis-desktop.png"));fs.copyFileSync(path.join(out,"analysis-phone.png"),path.join(root,"analysis-phone.png"));fs.copyFileSync(path.join(out,"analysis-log-histogram.png"),path.join(root,"analysis-log-histogram.png"));
  console.log("Analysis workbench tests passed: scatter, box, 2D density, all requested presets, categorical legends, continuous colour, geometric log bins (zero-gap bar geometry and screenshot), first-observation label, box hover names, KS-selected cumulative size distribution, slope stability and errors, bootstrap goodness-of-fit, incomplete synthetic known-slope fit, upper-filter fit disabling, median/count/exclusion stats, selection-to-Explorer, shared filters, exports, phone and desktop.");
 }finally{await browser.close();await new Promise(r=>server.close(r));}
}
main().catch(e=>{console.error(e);process.exitCode=1;});