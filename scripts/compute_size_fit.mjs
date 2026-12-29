import fs from "node:fs";
import path from "node:path";
import "../web/power-law-fit.js";

const objects=JSON.parse(fs.readFileSync("web/neo-index.json","utf8")).objects||[];
const measured=objects.map(o=>o.diameter).filter(v=>typeof v==="number"&&Number.isFinite(v)&&v>0);
const hValues=objects.map(o=>o.H).filter(v=>typeof v==="number"&&Number.isFinite(v));
console.log("Exact size fit inputs:",JSON.stringify({catalogue:objects.length,measured:measured.length,H:hValues.length,measuredUnique:new Set(measured).size,HUnique:new Set(hValues).size}));
const result=globalThis.PowerLawFit.runDiagnostics({measured,hValues,replicates:1000,noiseReplicates:100,seed:842731});
fs.writeFileSync("web/size-fit-diagnostics.json",JSON.stringify(result)+"\n");
console.log("Exact size fit diagnostics:",JSON.stringify({
 measured:{n:result.measured.n,beta:result.measured.best?.beta,Dmin:result.measured.best?.minDiameter,KS:result.measured.best?.ks,p:result.measured.fullP?.p,replicates:result.measured.fullP?.replicates},
 h:{n:result.h.n,beta:result.h.best?.beta,Dmin:result.h.best?.minDiameter,KS:result.h.best?.ks,p:result.h.fullP?.p,replicates:result.h.fullP?.replicates,rounding:result.h.rounding},
 albedoSpread:result.albedoSpread
}));
