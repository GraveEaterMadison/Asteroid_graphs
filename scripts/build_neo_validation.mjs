import fs from "node:fs";
import * as Astronomy from "astronomy-engine";

const index=JSON.parse(fs.readFileSync("web/neo-index.json","utf8"));
const binary=fs.readFileSync("web/neo-orbits.bin");
const recordBytes=index.record_bytes;
const names=["Eros","Apophis","Bennu","Ryugu","Itokawa"];
const selected=names.map(name=>{
 const i=index.objects.findIndex(o=>o.name.toLowerCase().includes(name.toLowerCase()));
 if(i<0)throw new Error("Required Horizons validation object missing from SBDB catalogue: "+name);
 return {name,index:i,object:index.objects[i]};
});
const jdToDate=jd=>new Date((jd-2440587.5)*86400000);
const dates=[-180,0,180].map(deltaDays=>{const date=jdToDate(index.epoch_jd+deltaDays);date.setUTCHours(0,0,0,0);return {offset:(date.getTime()/86400000+2440587.5)-index.epoch_jd,date};});
const details={};
for(const item of selected){
 const params=new URLSearchParams({des:(item.object.name.match(/^\\((\\d+)\\)/)||[])[1]||item.name,"phys-par":"1","ca-data":"1",discovery:"1","full-prec":"1"});
 const response=await fetch("https://ssd-api.jpl.nasa.gov/sbdb.api?"+params);
 if(!response.ok)throw new Error("SBDB detail HTTP "+response.status+" for "+item.name+": "+(await response.text()).slice(0,1000));
 const payload=await response.json();if(payload.error)throw new Error("SBDB detail: "+payload.error);
 details[item.object.id]={object:payload.object,orbit:payload.orbit,phys_par:payload.phys_par,ca_data:payload.ca_data,discovery:payload.discovery,orbit_defs:payload["orbit-defs"]};
}
fs.writeFileSync("web/neo-details.json",JSON.stringify(details,null,2)+"\n");
const num=x=>Number(x);
function parseVector(text){
 const body=text.split("$$SOE")[1]?.split("$$EOE")[0];if(!body)throw new Error("Horizons response has no vector rows");
 const match=body.match(/X\s*=\s*([+\-\d.Ee]+)[\s\S]*?Y\s*=\s*([+\-\d.Ee]+)[\s\S]*?Z\s*=\s*([+\-\d.Ee]+)[\s\S]*?VX\s*=\s*([+\-\d.Ee]+)[\s\S]*?VY\s*=\s*([+\-\d.Ee]+)[\s\S]*?VZ\s*=\s*([+\-\d.Ee]+)/);
 if(!match)throw new Error("Could not parse Horizons vector row: "+body.slice(0,600));
 return match.slice(1).map(num);
}
async function horizons(spkid,date){
 const d=date.toISOString().slice(0,10),next=new Date(date.getTime()+86400000).toISOString().slice(0,10);
 const p=new URLSearchParams({format:"json",COMMAND:spkid==="399"?"'399'":"'DES= "+spkid+";'",OBJ_DATA:"'NO'",MAKE_EPHEM:"'YES'",EPHEM_TYPE:"'VECTORS'",CENTER:"'500@10'",START_TIME:"'"+d+"'",STOP_TIME:"'"+next+"'",STEP_SIZE:"'1 d'",REF_PLANE:"'ECLIPTIC'",OUT_UNITS:"'AU-D'",VEC_TABLE:"'2'"});
 const res=await fetch("https://ssd.jpl.nasa.gov/api/horizons.api?"+p);if(!res.ok)throw new Error("Horizons HTTP "+res.status);
 const json=await res.json();if(json.error)throw new Error("Horizons: "+json.error);return parseVector(json.result);
}
function asteroidState(i,dt){
 const v=new DataView(binary.buffer,binary.byteOffset+i*recordBytes,recordBytes),[a,e,inc,node,argp,m0,n]=Array.from({length:7},(_,k)=>v.getFloat64(k*8,true));
 const M=(m0+n*dt)*Math.PI/180;let E=M;for(let k=0;k<20;k++)E-=(E-e*Math.sin(E)-M)/(1-e*Math.cos(E));
 const X=a*(Math.cos(E)-e),Y=a*Math.sqrt(1-e*e)*Math.sin(E),O=node*Math.PI/180,I=inc*Math.PI/180,W=argp*Math.PI/180;
 const x=(Math.cos(O)*Math.cos(W)-Math.sin(O)*Math.sin(W)*Math.cos(I))*X+(-Math.cos(O)*Math.sin(W)-Math.sin(O)*Math.cos(W)*Math.cos(I))*Y;
 const y=(Math.sin(O)*Math.cos(W)+Math.cos(O)*Math.sin(W)*Math.cos(I))*X+(-Math.sin(O)*Math.sin(W)+Math.cos(O)*Math.cos(W)*Math.cos(I))*Y;
 const z=Math.sin(W)*Math.sin(I)*X+Math.cos(W)*Math.sin(I)*Y;
 const edot=n*Math.PI/180/(1-e*Math.cos(E)),vx=-a*Math.sin(E)*edot,vy=a*Math.sqrt(1-e*e)*Math.cos(E)*edot;
 const vxx=(Math.cos(O)*Math.cos(W)-Math.sin(O)*Math.sin(W)*Math.cos(I))*vx+(-Math.cos(O)*Math.sin(W)-Math.sin(O)*Math.cos(W)*Math.cos(I))*vy;
 const vyy=(Math.sin(O)*Math.cos(W)+Math.cos(O)*Math.sin(W)*Math.cos(I))*vx+(-Math.sin(O)*Math.sin(W)+Math.cos(O)*Math.cos(W)*Math.cos(I))*vy;
 const vzz=Math.sin(W)*Math.sin(I)*vx+Math.cos(W)*Math.sin(I)*vy;
 return {p:[x,y,z],v:[vxx,vyy,vzz]};
}
function earthState(date){
 const v=Astronomy.HelioVector(Astronomy.Body.Earth,date),eps=23.439291111*Math.PI/180,c=Math.cos(eps),s=Math.sin(eps);
 const before=Astronomy.HelioVector(Astronomy.Body.Earth,new Date(date.getTime()-432000));
 const after=Astronomy.HelioVector(Astronomy.Body.Earth,new Date(date.getTime()+432000));
 const ec=q=>[q.x,q.y*c+q.z*s,-q.y*s+q.z*c];
 const p=ec(v),p0=ec(before),p1=ec(after);
 return {p,v:p1.map((x,i)=>(x-p0[i])/.01)};
}
const norm=a=>Math.hypot(...a),delta=(a,b)=>norm(a.map((v,i)=>v-b[i]));
const results=[];
for(const d of dates){
 const earthRef=await horizons("399",d.date),earthCalc=earthState(d.date);
 results.push({object:"Earth",date:d.date.toISOString(),position_error_km:delta(earthCalc.p,earthRef.slice(0,3))*149597870.7,speed_error_kms:delta(earthCalc.v,earthRef.slice(3,6))*1731.45683633});
 for(const item of selected){
  const ref=await horizons(item.object.id,d.date),calc=asteroidState(item.index,d.offset);
  results.push({object:item.name,date:d.date.toISOString(),position_error_km:delta(calc.p,ref.slice(0,3))*149597870.7,speed_error_kms:delta(calc.v,ref.slice(3,6))*1731.45683633});
 }
}
const out={source:"JPL Horizons vectors; heliocentric centre 500@10; J2000 ecliptic; AU-D",generated_utc:new Date().toISOString(),samples:results};
fs.writeFileSync("web/neo-validation.json",JSON.stringify(out,null,2)+"\n");
console.log("Horizons validation: "+results.length+" comparisons written.");
for(const r of results)console.log(r.object,r.date,"position km",r.position_error_km.toFixed(1),"speed km/s",r.speed_error_kms==null?"—":r.speed_error_kms.toFixed(4));
