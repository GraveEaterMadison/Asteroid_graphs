/* Calculated heliocentric two-body positions. Elements are approximate; not Horizons ephemerides. */
const RECORD_BYTES=72, DEG=Math.PI/180, MU=0.0002959122082855911; // AU^3/day^2
function solveKepler(M,e){
 let E=M;
 for(let k=0;k<12;k++){const d=(E-e*Math.sin(E)-M)/(1-e*Math.cos(E));E-=d;if(Math.abs(d)<1e-12)break;}
 return E;
}
function state(r,dt){
 const [a,e,inc,node,argp,m0,n]=r;
 const M=(m0*DEG+n*dt*DEG)%(2*Math.PI), E=solveKepler(M,e);
 const root=Math.sqrt(1-e*e), x=a*(Math.cos(E)-e), y=a*root*Math.sin(E);
 const edot=(n*DEG)/(1-e*Math.cos(E));
 const vx=-a*Math.sin(E)*edot, vy=a*root*Math.cos(E)*edot;
 const O=node*DEG,I=inc*DEG,W=argp*DEG;
 const cO=Math.cos(O),sO=Math.sin(O),cI=Math.cos(I),sI=Math.sin(I),cW=Math.cos(W),sW=Math.sin(W);
 const A=[cO*cW-sO*sW*cI,sO*cW+cO*sW*cI,sW*sI];
 const B=[-cO*sW-sO*cW*cI,-sO*sW+cO*cW*cI,cW*sI];
 const p=[A[0]*x+B[0]*y,A[1]*x+B[1]*y,A[2]*x+B[2]*y];
 const v=[A[0]*vx+B[0]*vy,A[1]*vx+B[1]*vy,A[2]*vx+B[2]*vy];
 return {p,v};
}
onmessage=e=>{
 const {buffer,offsetDays,earthPosition}=e.data, view=new DataView(buffer), count=buffer.byteLength/RECORD_BYTES;
 const positions=new Float32Array(count*3), speeds=new Float32Array(count);
 const earth=Array.isArray(earthPosition)&&earthPosition.length===3?earthPosition:[NaN,NaN,NaN];
 for(let j=0;j<count;j++){
  const r=[];for(let k=0;k<7;k++)r.push(view.getFloat64(j*RECORD_BYTES+k*8,true));
  const s=state(r,offsetDays),q=j*3;
  positions[q]=s.p[0];positions[q+1]=s.p[1];positions[q+2]=s.p[2];
  speeds[j]=Math.hypot(s.v[0],s.v[1],s.v[2]);
 }
 postMessage({positions:positions.buffer,speeds:speeds.buffer,earth},[positions.buffer,speeds.buffer]);
};