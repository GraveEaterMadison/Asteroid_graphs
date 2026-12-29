import crypto from "node:crypto";
import fs from "node:fs";

const objects=JSON.parse(fs.readFileSync("web/neo-index.json","utf8")).objects||[];
const FIT_FILES=["web/power-law-fit.js","scripts/compute_size_fit.mjs","scripts/size_fit_input_hash.mjs"];

export function sizeFitInputHash(rows=objects){
 const data=rows.map(o=>[
  String(o.id||""),
  typeof o.diameter==="number"&&Number.isFinite(o.diameter)&&o.diameter>0?o.diameter:null,
  typeof o.H==="number"&&Number.isFinite(o.H)?o.H:null
 ]);
 const hash=crypto.createHash("sha256");
 for(const file of FIT_FILES){
  hash.update(file).update("\0").update(fs.readFileSync(file));
 }
 hash.update("\0").update(JSON.stringify(data));
 return hash.digest("hex");
}

if(import.meta.url===new URL(process.argv[1],"file:").href)console.log(sizeFitInputHash());
