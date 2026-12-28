import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const source=fs.readFileSync("web/neo-worker.js","utf8");
let handler,result;
const sandbox={Math,Float32Array,DataView,ArrayBuffer,postMessage:(value)=>{result=value;}};
sandbox.onmessage=(fn)=>{handler=fn;};
vm.runInNewContext(source,sandbox);handler=sandbox.onmessage;
function run(elements,earthPosition=[.4,.5,.6]){
 const buffer=new ArrayBuffer(72),view=new DataView(buffer);
 [...elements,0,1,1].forEach((v,i)=>view.setFloat64(i*8,v,true));
 result=null;handler({data:{buffer,offsetDays:0,earthPosition}});
 return {p:[...new Float32Array(result.positions)],earth:result.earth};
}
// At X=1, Ω=0, ω=90°, i=90°, the perihelion direction is +Z.
// The old transposed matrix incorrectly returned +X.
const xAxis=run([1,0,90,0,90,0,0]);
assert.ok(Math.abs(xAxis.p[0])<1e-6 && Math.abs(xAxis.p[1])<1e-6 && Math.abs(xAxis.p[2]-1)<1e-6,"X basis must use the requested J2000 ecliptic rotation");
// At Y=1, Ω=0, ω=0°, i=90°, the second orbital basis is +Z.
const yAxis=run([1,0,90,0,0,90,0]);
assert.ok(Math.abs(yAxis.p[0])<1e-6 && Math.abs(yAxis.p[1])<1e-6 && Math.abs(yAxis.p[2]-1)<1e-6,"Y basis must use the requested J2000 ecliptic rotation");
assert.deepEqual(xAxis.earth,[.4,.5,.6],"Earth vector must be supplied by the ephemeris caller, not fixed to a circular orbit");
console.log("NEO worker coordinate and Earth-vector tests passed.");
