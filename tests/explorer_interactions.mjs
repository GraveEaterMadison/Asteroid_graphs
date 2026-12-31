import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";
const root=path.resolve("web"),mime={".html":"text/html; charset=utf-8",".css":"text/css; charset=utf-8",".js":"text/javascript; charset=utf-8",".json":"application/json; charset=utf-8",".bin":"application/octet-stream"};
async function target(page){return page.evaluate(async()=>{
 const T=window.ExplorerLibraries.THREE,meta=await fetch("neo-index.json").then(r=>r.json()),bytes=await fetch("neo-orbits.bin").then(r=>r.arrayBuffer()),d=new DataView(bytes),r=document.querySelector("#orbit-view").getBoundingClientRect(),cam=new T.PerspectiveCamera(48,r.width/r.height,.001,120);
 cam.position.set(0,1.8,6.5);cam.lookAt(0,0,0);cam.updateMatrixWorld(true);const candidates=[];
 for(let i=0;i<bytes.byteLength/72;i++){
  const v=[];for(let k=0;k<7;k++)v.push(d.getFloat64(i*72+k*8,true));
  const [a,e,inc,node,argp,m0,n]=v,M=m0*Math.PI/180;let E=M;
  for(let k=0;k<15;k++)E-=(E-e*Math.sin(E)-M)/(1-e*Math.cos(E));
  const X=a*(Math.cos(E)-e),Y=a*Math.sqrt(1-e*e)*Math.sin(E),O=node*Math.PI/180,I=inc*Math.PI/180,W=argp*Math.PI/180;
  const x=(Math.cos(O)*Math.cos(W)-Math.sin(O)*Math.sin(W)*Math.cos(I))*X+(-Math.cos(O)*Math.sin(W)-Math.sin(O)*Math.cos(W)*Math.cos(I))*Y;
  const y=(Math.sin(O)*Math.cos(W)+Math.cos(O)*Math.sin(W)*Math.cos(I))*X+(-Math.sin(O)*Math.sin(W)+Math.cos(O)*Math.cos(W)*Math.cos(I))*Y;
  const z=Math.sin(W)*Math.sin(I)*X+Math.cos(W)*Math.sin(I)*Y,p=new T.Vector3(x,y,z).project(cam);
  const px=r.left+(p.x+1)*r.width/2,py=r.top+(1-p.y)*r.height/2;
  if(p.z>-1&&p.z<1&&px>r.left+45&&px<r.right-45&&py>r.top+65&&py<r.bottom-55)candidates.push({i,x:px,y:py,score:Math.hypot(px-r.left-r.width/2,py-r.top-r.height/2)});
 }
 candidates.sort((a,b)=>a.score-b.score);if(!candidates.length)throw Error("No asteroid points in safe viewport");
 const c=candidates[0];return {x:c.x,y:c.y,name:(meta.objects[c.i].name||meta.objects[c.i].pdes||"Unnamed asteroid").trim()};
});}
async function ready(page,url){await page.goto(url,{waitUntil:"networkidle"});await page.waitForFunction(()=>document.querySelector("#orbit-view canvas"),{timeout:30000});await page.waitForTimeout(250);}
async function closed(page,msg){assert.equal(await page.locator("#object-panel").evaluate(e=>e.classList.contains("open")),false,msg);}
async function main(){
 const server=http.createServer((req,res)=>{const p=decodeURIComponent(new URL(req.url,"http://localhost").pathname),rel=p==="/"?"index.html":p.slice(1),file=path.resolve(root,rel);if(!file.startsWith(root+path.sep)||!fs.existsSync(file)){res.writeHead(404).end();return;}res.writeHead(200,{"Content-Type":mime[path.extname(file)]||"application/octet-stream"});fs.createReadStream(file).pipe(res);});
 await new Promise(r=>server.listen(0,"127.0.0.1",r));const url="http://127.0.0.1:"+server.address().port+"/explorer.html",browser=await chromium.launch({headless:true});
 try{
  const desktop=await browser.newPage({viewport:{width:1280,height:900}});await ready(desktop,url);
  assert.equal(await desktop.locator("#orbit-legend [data-orbit-class]").count(),4,"four orbit classes have visibility toggles");
  assert.match(await desktop.locator("#orbit-legend").textContent(),/not physical scale/,"point-size disclaimer is visible");
  await desktop.locator('[data-orbit-class="Atira"]').uncheck();assert.equal(await desktop.locator('[data-orbit-class="Atira"]').isChecked(),false);await desktop.locator('[data-orbit-class="Atira"]').check();
  await desktop.locator("#show-hazards").uncheck();assert.equal(await desktop.locator("#show-hazards").isChecked(),false);await desktop.locator("#show-hazards").check();
  let p=await target(desktop);
  await desktop.mouse.move(p.x,p.y);await desktop.waitForFunction(()=>!document.querySelector("#point-hover").hidden);
  assert.equal((await desktop.locator("#point-hover").textContent()).trim(),p.name,"hover label shows point name");await closed(desktop,"hover must not select");
  await desktop.mouse.move(p.x,p.y);await desktop.mouse.down();await desktop.mouse.move(p.x+35,p.y+25,{steps:6});await desktop.mouse.up();await desktop.waitForTimeout(100);await closed(desktop,"mouse drag must not select");
  await desktop.reload({waitUntil:"networkidle"});await ready(desktop,url);p=await target(desktop);await desktop.mouse.click(p.x,p.y);
  await desktop.waitForFunction(()=>document.querySelector("#object-panel").classList.contains("open"));assert.equal((await desktop.locator("#object-name").textContent()).trim(),p.name,"mouse tap selects");
  await desktop.locator("#panel-close").click();await desktop.waitForTimeout(400);await closed(desktop,"close button must not select another point");
  p=await target(desktop);await desktop.mouse.move(p.x,p.y);await desktop.mouse.down();await desktop.waitForTimeout(420);await desktop.mouse.up();await desktop.waitForTimeout(100);await closed(desktop,"long press must not select");
  await desktop.mouse.click(p.x,p.y,{button:"right"});await closed(desktop,"right click must not select");
  await desktop.screenshot({path:"artifacts/explorer/explorer-desktop-1280.png"});

  const phone=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true});await ready(phone,url);
  assert.equal(await phone.locator("#orbit-legend [data-orbit-class]").count(),4,"mobile legend exposes four orbit classes");
  assert.equal(await phone.locator("#show-hazards").isVisible(),true,"hazard marker option is visible on mobile");
  const dims=await phone.evaluate(()=>({view:document.querySelector("#orbit-view").getBoundingClientRect().height,screen:innerHeight,footer:getComputedStyle(document.querySelector(".explorer-footer")).display}));
  assert.ok(dims.view>dims.screen*.88,"3D view occupies most of phone");assert.equal(dims.footer,"none");
  assert.equal(await phone.locator("#object-search").isVisible(),true,"search box is directly visible on mobile");
  assert.equal(await phone.locator("#epoch-slider").isVisible(),true,"time slider is directly visible on mobile");
  p=await target(phone);await phone.touchscreen.tap(p.x,p.y);await phone.waitForFunction(()=>document.querySelector("#object-panel").classList.contains("open"));
  assert.equal((await phone.locator("#object-name").textContent()).trim(),p.name,"touch tap selects");
  await phone.locator("#panel-close").tap();await phone.waitForTimeout(400);await closed(phone,"touch close must not select");await phone.reload({waitUntil:"networkidle"});await ready(phone,url);
  p=await target(phone);const cdp=await phone.context().newCDPSession(phone);
  await cdp.send("Input.dispatchTouchEvent",{type:"touchStart",touchPoints:[{x:p.x,y:p.y,id:11}]});
  await cdp.send("Input.dispatchTouchEvent",{type:"touchMove",touchPoints:[{x:p.x+22,y:p.y+18,id:11}]});
  await cdp.send("Input.dispatchTouchEvent",{type:"touchEnd",touchPoints:[]});await phone.waitForTimeout(150);await closed(phone,"touch drag must not select");await phone.reload({waitUntil:"networkidle"});await ready(phone,url);p=await target(phone);
  await cdp.send("Input.dispatchTouchEvent",{type:"touchStart",touchPoints:[{x:p.x-22,y:p.y,id:21},{x:p.x+22,y:p.y,id:22}]});
  await cdp.send("Input.dispatchTouchEvent",{type:"touchMove",touchPoints:[{x:p.x-38,y:p.y,id:21},{x:p.x+38,y:p.y,id:22}]});
  await cdp.send("Input.dispatchTouchEvent",{type:"touchEnd",touchPoints:[]});await phone.waitForTimeout(150);await closed(phone,"two-finger pinch must not select");await phone.reload({waitUntil:"networkidle"});await ready(phone,url);
  p=await target(phone);await phone.touchscreen.tap(p.x,p.y);await phone.waitForFunction(()=>document.querySelector("#object-panel").classList.contains("open"));
  assert.equal((await phone.locator("#object-name").textContent()).trim(),p.name,"tap after drag and pinch still selects");
  await phone.locator("#panel-close").tap();await phone.waitForTimeout(400);await closed(phone,"panel stays closed after pinch and tap");
  await phone.screenshot({path:"artifacts/explorer/explorer-phone-390.png"});
  console.log("Explorer interaction tests passed: mouse hover, tap, drag, long-press, right-click; touch tap, drag, pinch; close panel and always-visible search/time controls.");
 }finally{await browser.close();await new Promise(r=>server.close(r));}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
