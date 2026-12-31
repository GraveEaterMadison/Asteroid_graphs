import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";

const root=path.resolve("web"),out=path.resolve("artifacts/explorer");
const mime={".html":"text/html; charset=utf-8",".css":"text/css; charset=utf-8",".js":"text/javascript; charset=utf-8",".json":"application/json; charset=utf-8",".bin":"application/octet-stream"};
async function main(){
 fs.mkdirSync(out,{recursive:true});
 const server=http.createServer((req,res)=>{const p=decodeURIComponent(new URL(req.url,"http://localhost").pathname);const rel=p==="/"?"index.html":p.slice(1);const file=path.resolve(root,rel);if(!file.startsWith(root+path.sep)||!fs.existsSync(file)){res.writeHead(404).end();return;}res.writeHead(200,{"Content-Type":mime[path.extname(file)]||"application/octet-stream"});fs.createReadStream(file).pipe(res);});
 await new Promise(r=>server.listen(0,"127.0.0.1",r));const port=server.address().port,browser=await chromium.launch({headless:true});
 try{
  const meta=JSON.parse(fs.readFileSync(path.join(root,"neo-index.json"),"utf8"));if(!meta.objects?.length)throw Error("NEO catalogue is empty");
  const desktop=await browser.newPage({viewport:{width:1280,height:900},deviceScaleFactor:1});
  await desktop.goto("http://127.0.0.1:"+port+"/explorer.html",{waitUntil:"networkidle"});
  await desktop.waitForFunction(()=>document.querySelector("#orbit-view canvas")&&/near-Earth asteroids/.test(document.querySelector("#catalogue-count")?.textContent||""),{timeout:30000});
  await desktop.waitForTimeout(1200);await desktop.screenshot({path:path.join(out,"explorer-full-1280.png"),fullPage:false});
  const first=meta.objects[0].name;
  await desktop.locator("#object-search").fill(first.slice(0,Math.min(8,first.length)));
  await desktop.waitForTimeout(250);
  const result=desktop.locator("#search-results button").first();if(await result.count())await result.click();else throw Error("Could not find an asteroid for zoom screenshot");
  await desktop.waitForTimeout(1300);await desktop.screenshot({path:path.join(out,"explorer-zoomed-1280.png"),fullPage:false});
  const phone=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true});
  await phone.goto("http://127.0.0.1:"+port+"/explorer.html",{waitUntil:"networkidle"});
  await phone.waitForFunction(()=>document.querySelector("#orbit-view canvas")&&/near-Earth asteroids/.test(document.querySelector("#catalogue-count")?.textContent||""),{timeout:30000});
  if(!await phone.locator("#object-search").isVisible())throw Error("Mobile search box is not directly visible");
  if(!await phone.locator("#epoch-slider").isVisible())throw Error("Mobile time slider is not directly visible");
  await phone.locator("#object-search").fill(first.slice(0,Math.min(8,first.length)));await phone.waitForTimeout(200);await phone.locator("#search-results button").first().click();await phone.waitForTimeout(1000);
  await phone.screenshot({path:path.join(out,"explorer-phone-390.png"),fullPage:false});
  fs.copyFileSync(path.join(out,"explorer-full-1280.png"),path.join(root,"explorer-desktop.png"));
  fs.copyFileSync(path.join(out,"explorer-phone-390.png"),path.join(root,"explorer-phone.png"));
  console.log("Explorer screenshots saved: full 1280px, selected asteroid 1280px, phone 390px.");
 }finally{await browser.close();await new Promise(r=>server.close(r));}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
