(function(root){
"use strict";
const finite=v=>typeof v==="number"&&Number.isFinite(v)&&v>0;
function sortedValues(values){return values.filter(finite).sort((a,b)=>a-b);}
function ksExact(sorted,k,beta,logs){
 const n=sorted.length-k,xmin=sorted[k];let d=0,start=k;
 while(start<sorted.length){
  let end=start+1;while(end<sorted.length&&sorted[end]===sorted[start])end++;
  const theory=1-Math.exp(-beta*(logs[start]-logs[k]));
  const left=(start-k)/n,right=(end-k)/n;
  const dl=Math.abs(left-theory),dr=Math.abs(right-theory);
  if(dl>d)d=dl;if(dr>d)d=dr;
  start=end;
 }
 return d;
}
function scanSorted(sorted){
 const N=sorted.length;if(N<50)return {n:N,candidates:[],best:null,stable:null};
 const logs=sorted.map(Math.log),suffix=new Float64Array(N+1);
 for(let i=N-1;i>=0;i--)suffix[i]=suffix[i+1]+logs[i];
 const candidates=[];
 for(let k=0;k<=N-50;){
  let end=k+1;while(end<N&&sorted[end]===sorted[k])end++;
  const n=N-k,denominator=suffix[k]-n*logs[k];
  if(denominator>0){
   const beta=n/denominator,ks=ksExact(sorted,k,beta,logs);
   candidates.push({index:k,minDiameter:sorted[k],beta,error:beta/Math.sqrt(n),n,ks});
  }
  k=end;
 }
 if(!candidates.length)return {n:N,candidates,best:null,stable:null};
 const best=candidates.reduce((a,b)=>b.ks<a.ks?b:a,candidates[0]);
 const stable=stableRange(candidates);
 return {n:N,candidates,best,stable};
}
function stableRange(candidates){
 const stride=Math.max(1,Math.ceil(candidates.length/120));
 const check=candidates.filter((_,i)=>i%stride===0);
 let stable=null;
 for(let i=0;i<check.length;i++){
  for(let j=i+2;j<check.length;j++){
   const run=check.slice(i,j+1),min=run[0].minDiameter,max=run[run.length-1].minDiameter;
   if(!(min>0)||max/min<2)continue;
   const betas=run.map(item=>item.beta);
   if(betas.some(value=>!Number.isFinite(value)))continue;
   const ordered=[...betas].sort((a,b)=>a-b),median=ordered[Math.floor(ordered.length/2)];
   if(!(median>0))continue;
   const spread=(ordered[ordered.length-1]-ordered[0])/median,span=max/min;
   if(spread<=.15&&(!stable||span>stable.span))
    stable={min,max,span,spread,beta:median,count:run.length};
  }
 }
 return stable;
}
function scanPowerLaw(values){return scanSorted(sortedValues(values));}
function bruteForce(values){
 const s=sortedValues(values),N=s.length,candidates=[];
 for(let k=0;k<=N-50;){
  let end=k+1;while(end<N&&s[end]===s[k])end++;
  const n=N-k;let sum=0;for(let i=k;i<N;i++)sum+=Math.log(s[i]/s[k]);
  if(sum>0){const beta=n/sum;let d=0;
   for(let i=k;i<N;){let j=i+1;while(j<N&&s[j]===s[i])j++;const F=1-Math.pow(s[k]/s[i],beta);d=Math.max(d,Math.abs((i-k)/n-F),Math.abs((j-k)/n-F));i=j;}
   candidates.push({index:k,minDiameter:s[k],beta,error:beta/Math.sqrt(n),n,ks:d});
  }k=end;
 }
 const best=candidates.reduce((a,b)=>!a||b.ks<a.ks?b:a,null);
 return {n:N,candidates,best,stable:stableRange(candidates)};
}

function rng(seed){let x=seed>>>0;return ()=>{x=(1664525*x+1013904223)>>>0;return (x+.5)/4294967296;};}
function summarize(values){const s=[...values].sort((a,b)=>a-b);const q=p=>s[Math.min(s.length-1,Math.floor(p*(s.length-1)))];return {median:q(.5),low:q(.05),high:q(.95)};}
function fullBootstrap(sorted,obs,B,random){
 let exceed=0;const k=obs.best.index,xmin=obs.best.minDiameter,beta=obs.best.beta,below=sorted.slice(0,k),nBelow=k,nTail=sorted.length-k;
 for(let b=0;b<B;b++){
  const sample=new Array(sorted.length);
  for(let i=0;i<nBelow;i++)sample[i]=below[Math.floor(random()*nBelow)];
  for(let i=0;i<nTail;i++)sample[nBelow+i]=xmin*Math.pow(1-random(),-1/beta);
  const fit=scanPowerLaw(sample);if(fit.best&&fit.best.ks>=obs.best.ks)exceed++;
 }
 return {p:(exceed+1)/(B+1),exceed,replicates:B};
}
function runDiagnostics(data){
 const random=rng(data.seed||842731),B=data.replicates||1000,R=data.noiseReplicates||100;
 const measuredValues=sortedValues(data.measured),measured=scanSorted(measuredValues);
 const hValues=data.hValues.filter(Number.isFinite),hDiameters=hValues.map(H=>1329*Math.pow(10,-H/5)/Math.sqrt(.147)),hSorted=sortedValues(hDiameters),h=scanSorted(hSorted);
 measured.fullP=measured.best?fullBootstrap(measuredValues,measured,B,random):null;
 h.fullP=h.best?fullBootstrap(hSorted,h,B,random):null;
 const rounding={beta:[],ks:[],dmin:[]};
 for(let i=0;i<R;i++){
  const vals=hValues.map(H=>1329*Math.pow(10,-(H+(random()-.5)*.1)/5)/Math.sqrt(.147)),f=scanPowerLaw(vals);
  if(f.best){rounding.beta.push(f.best.beta);rounding.ks.push(f.best.ks);rounding.dmin.push(f.best.minDiameter);}
 }
 const spread={beta:[],dmin:[]};
 for(let i=0;i<R;i++){
  const vals=hValues.map(H=>{const p=.05*Math.pow(10,random());return 1329*Math.pow(10,-H/5)/Math.sqrt(p);}),f=scanPowerLaw(vals);
  if(f.best){spread.beta.push(f.best.beta);spread.dmin.push(f.best.minDiameter);}
 }
 return {measured,h:{...h,rounding:{beta:summarize(rounding.beta),ks:summarize(rounding.ks),dmin:summarize(rounding.dmin),replicates:rounding.beta.length}},albedoSpread:{beta:summarize(spread.beta),dmin:summarize(spread.dmin),range:[.05,.5],replicates:spread.beta.length},bootstrapReplicates:B};
}

root.PowerLawFit={sortedValues,ksExact,stableRange,scanSorted,scanPowerLaw,bruteForce,runDiagnostics};
})(typeof self!=="undefined"?self:globalThis);
