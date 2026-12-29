const {THREE,OrbitControls}=window.ExplorerLibraries;
const $=id=>document.getElementById(id), DEG=Math.PI/180, AU_DAY_KMS=1731.45683633;
let index,detailChunks=new Map(),detailChunkLoads=new Map(),buffer,worker,renderer,scene,camera,controls,points,earth,selected=-1,speeds,orbitLine,highlight,positions;
let initialTarget=new URLSearchParams(location.search).get("object"),targetOpened=false;
const activePointers=new Map();let invalidGesture=false,gestureStartedAt=0,gesturePointerType="",gestureButton=-1;
const view=$("orbit-view"),raycaster=new THREE.Raycaster(),pointer=new THREE.Vector2();
function fmt(v,d=3){return Number.isFinite(v)?v.toLocaleString(undefined,{maximumFractionDigits:d}):"not measured";}
function earthEcliptic(days){
 const date=new Date((index.epoch_jd-2440587.5+days)*86400000);
 const v=window.SkyLibraries.Astronomy.HelioVector(window.SkyLibraries.Astronomy.Body.Earth,date);
 const eps=23.439291111*DEG, c=Math.cos(eps),s=Math.sin(eps);
 return [v.x,v.y*c+v.z*s,-v.y*s+v.z*c];
}
function init3D(){
 scene=new THREE.Scene();scene.background=new THREE.Color("#080d18");
 camera=new THREE.PerspectiveCamera(48,view.clientWidth/view.clientHeight,.001,120);camera.position.set(0,1.8,6.5);
 renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));renderer.setSize(view.clientWidth,view.clientHeight);view.replaceChildren(renderer.domElement);
 controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.075;controls.minDistance=.12;controls.maxDistance=80;controls.rotateSpeed=.65;controls.zoomSpeed=1.05;controls.target.set(0,0,0);
 const canvas=renderer.domElement;canvas.addEventListener("pointerdown",gestureDown);canvas.addEventListener("pointermove",gestureMove);canvas.addEventListener("pointerup",gestureUp);canvas.addEventListener("pointercancel",gestureCancel);canvas.addEventListener("lostpointercapture",gestureCancel);
 scene.add(new THREE.AmbientLight(0xffffff,1.1));
 const sun=new THREE.Mesh(new THREE.SphereGeometry(.045,24,18),new THREE.MeshBasicMaterial({color:"#ffc76a"}));scene.add(sun);
 const glow=new THREE.PointLight("#ffc76a",3,12);scene.add(glow);
 earth=new THREE.Mesh(new THREE.SphereGeometry(.018,18,12),new THREE.MeshBasicMaterial({color:"#5bb7ef"}));scene.add(earth);
 addPlanetOrbit(.387,"MERCURY","#786e68");addPlanetOrbit(.723,"VENUS","#b9a17a");addPlanetOrbit(1,"EARTH","#397fa8");addPlanetOrbit(1.524,"MARS","#a85e4b");
 const geometry=new THREE.BufferGeometry();geometry.setAttribute("position",new THREE.BufferAttribute(new Float32Array(0),3));
 points=new THREE.Points(geometry,new THREE.PointsMaterial({color:"#ff895c",size:2.1,sizeAttenuation:false}));points.frustumCulled=false;scene.add(points);

 new ResizeObserver(()=>{if(!renderer)return;camera.aspect=view.clientWidth/Math.max(view.clientHeight,1);camera.updateProjectionMatrix();renderer.setSize(view.clientWidth,view.clientHeight);}).observe(view);
 $("back-all").addEventListener("click",backAll);$("panel-close").addEventListener("click",backAll);
 $("panel-close").addEventListener("pointerdown",ev=>ev.stopPropagation());$("panel-close").addEventListener("click",ev=>ev.stopPropagation());
 $("reset-view").addEventListener("click",resetView);$("reset-view-desktop").addEventListener("click",resetView);
 $("search-toggle").addEventListener("click",()=>toggleMobileControl("search"));$("time-toggle").addEventListener("click",()=>toggleMobileControl("time"));
 animate();
}
function addPlanetOrbit(radius,label,color){
 const pts=[];for(let i=0;i<=256;i++){const a=i/256*Math.PI*2;pts.push(new THREE.Vector3(Math.cos(a)*radius,Math.sin(a)*radius,0));}
 const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color,transparent:true,opacity:.28}));scene.add(line);
 const sprite=document.createElement("canvas");sprite.width=160;sprite.height=40;const ctx=sprite.getContext("2d");ctx.font="bold 17px sans-serif";ctx.fillStyle=color;ctx.fillText(label,4,25);
 const tex=new THREE.CanvasTexture(sprite),tag=new THREE.Sprite(new THREE.SpriteMaterial({map:tex,transparent:true,depthWrite:false}));tag.position.set(radius,0,0);tag.scale.set(.42,.105,1);scene.add(tag);
}
function animate(){requestAnimationFrame(animate);if(controls)controls.update();if(renderer)renderer.render(scene,camera);}
function runModel(){
 const days=Number($("epoch-slider").value);$("epoch-label").textContent=(days>0?"+":"")+days+" days";
 worker.postMessage({buffer:buffer.slice(0),offsetDays:days,earthPosition:earthEcliptic(days)});
}
function draw(r){
 positions=new Float32Array(r.positions);speeds=new Float32Array(r.speeds);
 points.geometry.dispose();points.geometry=new THREE.BufferGeometry();points.geometry.setAttribute("position",new THREE.BufferAttribute(positions,3));points.geometry.computeBoundingSphere();
 earth.position.set(...r.earth);
 if(selected>=0)inspect(selected,false);
 if(initialTarget&&!targetOpened){const target=index.objects.findIndex(o=>String(o.id)===String(initialTarget));if(target>=0){targetOpened=true;inspect(target,true);}else{$("catalogue-count").textContent+=" · requested object not found";}}
}
function nearestPoint(clientX,clientY,maxPixels=18){
 if(!positions||!camera||!renderer)return -1;
 const rect=renderer.domElement.getBoundingClientRect();let best=-1,bestPx=maxPixels;
 for(let i=0;i<positions.length/3;i++){
  const v=new THREE.Vector3(positions[i*3],positions[i*3+1],positions[i*3+2]).project(camera);
  if(v.z< -1||v.z>1)continue;
  const x=rect.left+(v.x+1)*.5*rect.width,y=rect.top+(1-v.y)*.5*rect.height,d=Math.hypot(clientX-x,clientY-y);
  if(d<bestPx){bestPx=d;best=i;}
 }
 return best;
}
function pick(ev){const best=nearestPoint(ev.clientX,ev.clientY);if(best>=0)inspect(best,true,true);}
function gestureDown(ev){
 if(ev.pointerType==="mouse"&&ev.button!==0){invalidGesture=true;return;}
 if(activePointers.size===0){invalidGesture=false;gestureStartedAt=performance.now();gesturePointerType=ev.pointerType;gestureButton=ev.button;}
 else invalidGesture=true;
 activePointers.set(ev.pointerId,{x:ev.clientX,y:ev.clientY,type:ev.pointerType});
 if(activePointers.size!==1)invalidGesture=true;
}
function gestureMove(ev){
 const start=activePointers.get(ev.pointerId);
 if(start){
  const threshold=start.type==="touch"?10:6;
  if(Math.hypot(ev.clientX-start.x,ev.clientY-start.y)>=threshold)invalidGesture=true;
 }
 if(ev.pointerType==="mouse"&&activePointers.size===0)showPointHover(ev);
}
function gestureUp(ev){
 const start=activePointers.get(ev.pointerId);
 if(!start)return;
 const threshold=start.type==="touch"?10:6;
 const moved=Math.hypot(ev.clientX-start.x,ev.clientY-start.y);
 const duration=performance.now()-gestureStartedAt;
 const onePointer=activePointers.size===1;
 const leftButton=start.type!=="mouse"||gestureButton===0;
 const tap=!invalidGesture&&onePointer&&leftButton&&duration<400&&moved<threshold&&start.type===gesturePointerType;
 activePointers.delete(ev.pointerId);
 if(activePointers.size===0){
  if(tap)pick(ev);
  invalidGesture=false;gestureButton=-1;
 }
}
function gestureCancel(ev){if(activePointers.has(ev.pointerId)){activePointers.delete(ev.pointerId);invalidGesture=true;}if(activePointers.size===0){invalidGesture=false;gestureButton=-1;}}
function showPointHover(ev){
 const label=$("point-hover"),i=nearestPoint(ev.clientX,ev.clientY,22);
 if(i<0){label.hidden=true;return;}
 const rect=view.getBoundingClientRect(),obj=index.objects[i]||{};
 label.textContent=String(obj.name||obj.pdes||"Unnamed asteroid").trim();
 label.style.left=(ev.clientX-rect.left+12)+"px";label.style.top=(ev.clientY-rect.top+12)+"px";label.hidden=false;
}
function resetView(){
 selected=-1;fly=null;
 camera.position.set(0,1.8,6.5);camera.zoom=1;camera.updateProjectionMatrix();
 controls.target.set(0,0,0);controls.update();
 if(highlight){scene.remove(highlight);highlight=null;}
 if(orbitLine){scene.remove(orbitLine);orbitLine.geometry.dispose();orbitLine=null;}
 $("object-panel").classList.remove("open");points.material.color.set("#ff895c");points.material.size=2.1;
}
function toggleMobileControl(which){
 const isSearch=which==="search",panel=$(isSearch?"search-panel":"time-panel"),button=$(isSearch?"search-toggle":"time-toggle");
 const opening=!panel.classList.contains("is-open");
 $("search-panel").classList.remove("is-open");$("time-panel").classList.remove("is-open");
 $("search-toggle").setAttribute("aria-expanded","false");$("time-toggle").setAttribute("aria-expanded","false");
 if(opening){panel.classList.add("is-open");button.setAttribute("aria-expanded","true");if(isSearch)$("object-search").focus();}
}
function asteroidState(i,days){
 const v=new DataView(buffer),base=i*72,el=[];for(let k=0;k<7;k++)el.push(v.getFloat64(base+k*8,true));
 const [a,e,inc,node,argp,m0,n]=el,M=(m0+n*days)*DEG;let E=M;
 for(let k=0;k<15;k++)E-=(E-e*Math.sin(E)-M)/(1-e*Math.cos(E));
 const X=a*(Math.cos(E)-e),Y=a*Math.sqrt(1-e*e)*Math.sin(E),O=node*DEG,I=inc*DEG,W=argp*DEG;
 return new THREE.Vector3((Math.cos(O)*Math.cos(W)-Math.sin(O)*Math.sin(W)*Math.cos(I))*X+(-Math.cos(O)*Math.sin(W)-Math.sin(O)*Math.cos(W)*Math.cos(I))*Y,
 (Math.sin(O)*Math.cos(W)+Math.cos(O)*Math.sin(W)*Math.cos(I))*X+(-Math.sin(O)*Math.sin(W)+Math.cos(O)*Math.cos(W)*Math.cos(I))*Y,
 Math.sin(W)*Math.sin(I)*X+Math.cos(W)*Math.sin(I)*Y);
}
function showOrbit(i){
 if(orbitLine){scene.remove(orbitLine);orbitLine.geometry.dispose();}
 const o=index.objects[i]||{},period=Number(o.per)>0?Number(o.per):(Number(o.n)>0?360/Number(o.n):null);
 if(!Number.isFinite(period)||period<=0){orbitLine=null;return;}
 const pts=[],samples=Math.max(360,Math.min(2400,Math.ceil(period/2)));
 for(let k=0;k<=samples;k++)pts.push(asteroidState(i,k/samples*period));
 orbitLine=new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color:"#ffb15f",transparent:true,opacity:.85}));scene.add(orbitLine);
}
let fly=null;
function renderDetailData(i,deep){
 const o=index.objects[i]||{},detail=$("detail-fields");
 const addSection=(title,items)=>{const box=document.createElement("section"),h=document.createElement("h3");h.textContent=title;box.append(h);if(!items||!items.length){const p=document.createElement("p");p.textContent=deep?"No records returned by SBDB.":"not loaded";box.append(p);}else for(const item of items){const p=document.createElement("p");p.textContent=typeof item==="string"?item:Object.entries(item).map(([k,v])=>k+": "+(v==null?"not measured":Array.isArray(v)?v.join(", "):typeof v==="object"?JSON.stringify(v):v)).join(" · ");box.append(p);}detail.append(box);};
 const closeBox=$("close-approach-data"),discoveryBox=$("discovery-data");
 closeBox.textContent=deep?(deep.ca_data?.length?deep.ca_data.map(v=>[v.cd||v.jd,v.body,v.dist!=null?v.dist+" AU":null,v.v_rel!=null?v.v_rel+" km/s":null].filter(Boolean).join(" · ")).join("\n"):"No close-approach records returned by SBDB."):"not loaded";
 const discoveryEntries=deep&&deep.discovery&&typeof deep.discovery==="object"?Object.entries(deep.discovery).filter(([,v])=>v!=null&&v!==""):[];
 discoveryBox.textContent=deep?(discoveryEntries.length?discoveryEntries.map(([k,v])=>k+": "+(typeof v==="object"?JSON.stringify(v):v)).join(" · "):"No discovery record returned by SBDB."):"not loaded";
 if(deep)addSection("Measured physical parameters",deep.phys_par?.map(v=>({parameter:v.name,value:v.value,uncertainty:v.sigma,units:v.units,reference:v.ref})));
 else addSection("Additional SBDB detail files",["not loaded"]);
}
async function loadDetailChunk(i){
 const chunkNumber=Math.floor(i/100),o=index.objects[i]||{};
 if(detailChunks.has(chunkNumber)){renderDetailData(i,detailChunks.get(chunkNumber)[o.id]);return;}
 let pending=detailChunkLoads.get(chunkNumber);
 if(!pending){
  const name=String(chunkNumber).padStart(4,"0")+".json";
  pending=fetch("neo-details/"+name).then(response=>{if(!response.ok)throw new Error("HTTP "+response.status);return response.json();});
  detailChunkLoads.set(chunkNumber,pending);
 }
 try{
  const records=await pending;detailChunks.set(chunkNumber,records);
  if(selected===i)renderDetailData(i,records[o.id]);
 }catch(error){
  detailChunkLoads.delete(chunkNumber);
  if(selected===i){$("close-approach-data").textContent="not loaded";$("discovery-data").textContent="not loaded";}
 }
}
function inspect(i,flyTo=true,loadDeep=false){
 if(!index||!positions)return;selected=i;const p=new THREE.Vector3(positions[i*3],positions[i*3+1],positions[i*3+2]),o=index.objects[i]||{};
 $("object-name").textContent=String(o.name||"Unnamed asteroid").trim();$("object-class").textContent="JPL SBDB class: "+(o.class||"not measured")+" · selected";
 $("sun-distance").textContent=fmt(p.length())+" AU";$("earth-distance").textContent=fmt(p.distanceTo(earth.position))+" AU";
 $("heliocentric-speed").textContent=fmt(speeds[i]*AU_DAY_KMS,2)+" km/s";
 $("object-size").textContent=o.diameter_km==null?"not measured":fmt(o.diameter_km,3)+" km";
 $("object-h").textContent=o.H==null?"not measured":fmt(o.H,2);
 const size=o.diameter_km;$("size-caption").textContent=size==null?"Diameter: not measured. Shape shown as an illustration.": "Reported diameter: "+fmt(size,3)+" km. Shape: illustration (no shape model linked).";
 $("size-illustration").style.setProperty("--diameter",size==null?"34px":Math.max(10,Math.min(100,Math.sqrt(size)*8))+"px");
 const detail=$("detail-fields");detail.replaceChildren();const fields=[["Semi-major axis (a)",o.a,"AU"],["σ(a)",o.sigma_a,"AU"],["Eccentricity (e)",o.e,""],["σ(e)",o.sigma_e,""],["Perihelion (q)",o.q,"AU"],["σ(q)",o.sigma_q,"AU"],["Inclination (i)",o.i,"°"],["σ(i)",o.sigma_i,"°"],["Longitude ascending node (Ω)",o.om,"°"],["σ(Ω)",o.sigma_om,"°"],["Argument perihelion (ω)",o.w,"°"],["σ(ω)",o.sigma_w,"°"],["Mean anomaly (M)",o.ma,"°"],["σ(M)",o.sigma_ma,"°"],["Mean motion (n)",o.n,"°/d"],["σ(n)",o.sigma_n,"°/d"],["Period",o.per,"d"],["σ(period)",o.sigma_per,"d"],["Aphelion (Q)",o.ad,"AU"],["σ(Q)",o.sigma_ad,"AU"],["Absolute magnitude (H)",o.H,""],["σ(H)",o.H_sigma,""],["Slope parameter (G)",o.G,""],["Diameter",o.diameter_km,"km"],["σ(diameter)",o.diameter_sigma,"km"],["Albedo",o.albedo,""],["MOID",o.moid,"AU"],["Rotation period",o.rot_per,"h"],["Spectral type (Tholen)",o.spec_T,""],["Spectral type (SMASS)",o.spec_B,""],["Density",o.density,"g/cm³"],["Bulk GM",o.GM,"km³/s²"],["Extent",o.extent,"km"],["Spin pole",o.pole,""],["Discovery first observation",o.first_obs,""],["Discovery last observation",o.last_obs,""],["Observation arc",o.data_arc,"d"],["Observations used",o.n_obs_used,""],["Orbit condition code",o.condition_code,""],["Orbit solution",o.orbit_id,""],["Solution date",o.soln_date,""],["Orbit producer",o.producer,""]];
 for(const [label,val,unit] of fields){const row=document.createElement("div"),name=document.createElement("span"),value=document.createElement("strong");name.textContent=label;value.textContent=val==null||val===""?"not measured":String(val)+(unit?" "+unit:"");row.append(name,value);detail.append(row);}
 const all=document.createElement("details"),summary=document.createElement("summary");all.className="all-sbdb-fields";summary.textContent="All SBDB catalogue fields";all.append(summary);
 for(const [key,val] of Object.entries(o)){const row=document.createElement("div"),name=document.createElement("span"),value=document.createElement("strong");name.textContent=key;value.textContent=val==null||val===""?"not measured":String(val);row.append(name,value);all.append(row);}detail.append(all);
 const chunkNumber=Math.floor(i/100),deep=detailChunks.get(chunkNumber)?.[o.id];
 renderDetailData(i,deep);
 if(loadDeep)loadDetailChunk(i);

 if(!highlight){highlight=new THREE.Group();const marker=new THREE.Mesh(new THREE.SphereGeometry(.0012,20,16),new THREE.MeshBasicMaterial({color:"#fff2a8"}));const halo=new THREE.Mesh(new THREE.RingGeometry(.0022,.0028,48),new THREE.MeshBasicMaterial({color:"#fff2a8",side:THREE.DoubleSide,transparent:true,opacity:.95}));highlight.add(marker,halo);scene.add(highlight);}highlight.position.copy(p);
 $("object-panel").classList.add("open");showOrbit(i);drawDistanceSpeed(i);
 if(flyTo){const dir=p.clone().normalize(),dist=Math.max(.09,Math.min(.28,p.length()*.09));fly={target:p.clone(),camera:p.clone().add(dir.multiplyScalar(dist)).add(new THREE.Vector3(0,dist*.22,0)),started:performance.now()};}
 points.material.color.set("#ffb15c");points.material.size=4.4;
}
function drawDistanceSpeed(i){
 const canvas=$("distance-speed-chart"),ctx=canvas.getContext("2d");if(!ctx)return;
 const o=index.objects[i]||{},period=Number(o.per)>0?Number(o.per):(Number(o.n)>0?360/Number(o.n):365.256),half=Math.max(30,Math.min(5000,period/2));
 const days=[],sun=[],earthDistance=[],speed=[];
 for(let d=-half;d<=half+1e-8;d+=Math.max(1,period/120)){const p=asteroidState(i,d),p2=asteroidState(i,d+.05),ev=new THREE.Vector3(...earthEcliptic(d));days.push(d);sun.push(p.length());earthDistance.push(p.distanceTo(ev));speed.push(p.distanceTo(p2)/.05*AU_DAY_KMS);}
 const w=canvas.width,h=canvas.height,L=54,R=48,T=30,B=40,pw=w-L-R,ph=h-T-B,maxAU=Math.max(...sun,...earthDistance)*1.08,maxSpeed=Math.max(...speed)*1.08,ticks=4;
 ctx.clearRect(0,0,w,h);ctx.fillStyle="#0c1422";ctx.fillRect(0,0,w,h);ctx.font="10px sans-serif";ctx.lineWidth=1;ctx.strokeStyle="#33445b";ctx.fillStyle="#aebdd0";
 for(let t=0;t<=ticks;t++){const y=T+ph-t/ticks*ph;ctx.beginPath();ctx.moveTo(L,y);ctx.lineTo(w-R,y);ctx.stroke();ctx.textAlign="right";ctx.fillText((maxAU*t/ticks).toFixed(2),L-7,y+3);ctx.textAlign="left";ctx.fillText((maxSpeed*t/ticks).toFixed(1),w-R+7,y+3);}
 for(const f of [0,.25,.5,.75,1]){const x=L+f*pw;ctx.beginPath();ctx.moveTo(x,T+ph);ctx.lineTo(x,T+ph+4);ctx.stroke();ctx.textAlign="center";ctx.fillText(((f-.5)*period).toFixed(0),x,T+ph+17);}
 const plot=(arr,max,color)=>{ctx.beginPath();arr.forEach((v,j)=>{const x=L+j/(arr.length-1)*pw,y=T+ph-v/max*ph;j?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();};
 plot(sun,maxAU,"#69b9ef");plot(earthDistance,maxAU,"#b8d98b");plot(speed,maxSpeed,"#ffad69");
 ctx.textAlign="left";ctx.fillStyle="#69b9ef";ctx.fillText("Sun distance (AU)",L,15);ctx.fillStyle="#b8d98b";ctx.fillText("Earth distance (AU)",L+145,15);ctx.fillStyle="#ffad69";ctx.fillText("Speed (km/s)",L+300,15);ctx.fillStyle="#aebdd0";ctx.textAlign="center";ctx.fillText("Time from catalogue epoch (days)",L+pw/2,h-5);
}
function backAll(){selected=-1;$("object-panel").classList.remove("open");if(highlight){scene.remove(highlight);highlight=null;}if(orbitLine){scene.remove(orbitLine);orbitLine.geometry.dispose();orbitLine=null;}fly={target:new THREE.Vector3(),camera:new THREE.Vector3(0,1.8,6.5),started:performance.now()};points.material.color.set("#ff895c");points.material.size=2.1;}
function search(){
 const q=$("object-search").value.trim().toLowerCase(),root=$("search-results");root.replaceChildren();if(!q)return;
 index.objects.map((o,i)=>({o,i})).filter(v=>(v.o.name+" "+v.o.id).toLowerCase().includes(q)).slice(0,15).forEach(({o,i})=>{const b=document.createElement("button");b.type="button";b.textContent=o.name;b.addEventListener("click",()=>{inspect(i,true,true);root.replaceChildren();$("object-search").value=o.name;});root.append(b);});
}
async function loadValidation(){
 const root=$("validation-report");try{
  const data=await fetch("neo-validation.json").then(r=>{if(!r.ok)throw Error("HTTP "+r.status);return r.json();});
  root.replaceChildren();const note=document.createElement("p");note.textContent="JPL Horizons heliocentric J2000 ecliptic vectors. Errors are position (km) and velocity (km/s). "+data.samples.length+" vector comparisons.";root.append(note);
  const table=document.createElement("table"),head=document.createElement("tr");["Object","Date","Position error (km)","Speed error (km/s)"].forEach(t=>{const th=document.createElement("th");th.textContent=t;head.append(th);});table.append(head);
  for(const s of data.samples){const tr=document.createElement("tr");[s.object,s.date.slice(0,10),fmt(s.position_error_km,1),fmt(s.speed_error_kms,4)].forEach(t=>{const td=document.createElement("td");td.textContent=t;tr.append(td);});table.append(tr);}root.append(table);
 }catch(e){root.textContent="Horizons validation unavailable: "+e.message;}
}
async function start(){
 try{
  const [meta,raw]=await Promise.all([fetch("neo-index.json").then(r=>{if(!r.ok)throw Error("catalogue HTTP "+r.status);return r.json();}),fetch("neo-orbits.bin").then(r=>{if(!r.ok)throw Error("orbit data HTTP "+r.status);return r.arrayBuffer();})]);
  index=meta;buffer=raw;$("catalogue-count").textContent=meta.count.toLocaleString()+" near-Earth asteroids · JPL SBDB";
  init3D();worker=new Worker("neo-worker.js");worker.onmessage=e=>draw(e.data);worker.onerror=e=>$("catalogue-count").textContent="Orbital worker error: "+e.message;
  $("epoch-slider").addEventListener("input",runModel);$("object-search").addEventListener("input",search);runModel();
 }catch(error){$("catalogue-count").textContent="Catalogue unavailable";view.textContent="JPL catalogue unavailable: "+error.message;}
}
const originalAnimate=animate;
animate=function(){requestAnimationFrame(animate);if(fly){const t=Math.min(1,(performance.now()-fly.started)/900),s=t*t*(3-2*t);camera.position.lerpVectors(camera.position,fly.camera,.18);controls.target.lerp(fly.target,.18);if(t>=1)fly=null;}if(controls)controls.update();if(renderer)renderer.render(scene,camera);};
loadValidation();
start();
