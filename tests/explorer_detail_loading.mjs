import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { chromium } from "playwright";

const root=path.resolve("web");
const mime={".html":"text/html; charset=utf-8",".css":"text/css; charset=utf-8",".js":"text/javascript; charset=utf-8",".json":"application/json; charset=utf-8",".bin":"application/octet-stream"};
async function main(){
 const meta=JSON.parse(fs.readFileSync(path.join(root,"neo-index.json"),"utf8"));
 assert.ok(meta.objects.length>=2,"catalogue needs two asteroids for the same-chunk cache test");
 const first=meta.objects[0],second=meta.objects[1],requested=[];
 const server=http.createServer((req,res)=>{
  const pathname=decodeURIComponent(new URL(req.url,"http://localhost").pathname);
  const relative=pathname==="/"?"index.html":pathname.slice(1),file=path.resolve(root,relative);
  if(!file.startsWith(root+path.sep)||!fs.existsSync(file)){res.writeHead(404).end("Not found");return;}
  res.writeHead(200,{"Content-Type":mime[path.extname(file)]||"application/octet-stream"});
  fs.createReadStream(file).pipe(res);
 });
 await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
 const browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1280,height:900}});
  await page.route("**/neo-details/*.json",async route=>{
   requested.push(route.request().url());
   await route.fulfill({status:200,contentType:"application/json",body:JSON.stringify({
    [first.id]:{ca_data:[{cd:"DETAIL-CHUNK-LOADED"}],discovery:{date:"2000-01-01"},phys_par:[{name:"diameter",value:"0.3",units:"km"}]},
    [second.id]:{ca_data:[{cd:"SECOND-RECORD-CACHED"}],discovery:{date:"2001-01-01"},phys_par:[]}
   })});
  });
  await page.goto("http://127.0.0.1:"+server.address().port+"/explorer.html",{waitUntil:"networkidle"});
  await page.waitForFunction(()=>document.querySelector("#orbit-view canvas")&&/near-Earth asteroids/.test(document.querySelector("#catalogue-count")?.textContent||""),{timeout:30000});
  assert.equal(requested.length,0,"Explorer startup must not fetch any detail chunk");
  await page.locator("#object-search").fill(String(first.id));
  await page.locator("#search-results button").first().click();
  await page.waitForFunction(()=>document.querySelector("#close-approach-data")?.textContent.includes("DETAIL-CHUNK-LOADED"));
  assert.equal(requested.length,1,"selecting an asteroid fetches exactly one detail chunk");
  assert.match(requested[0],/neo-details\/0000\.json$/);
  await page.locator("#object-search").fill(String(second.id));
  await page.locator("#search-results button").first().click();
  await page.waitForFunction(()=>document.querySelector("#close-approach-data")?.textContent.includes("SECOND-RECORD-CACHED"));
  assert.equal(requested.length,1,"a second asteroid in the same chunk reuses the cached response");
  console.log("Explorer lazy-detail tests passed: no startup fetch, click-to-load, same-chunk cache.");
 }finally{await browser.close();await new Promise(resolve=>server.close(resolve));}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
