import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";
const $=id=>document.getElementById(id);
let index,buffer,worker,renderer,scene,camera,points,earth,selected=-1,speeds;
const AU_KM=149597870.7, AU_DAY_KMS=1731.45683633;
const view=$("orbit-view");
function format(v,d=3){return Number.isFinite(v)?v.toLocaleString(undefined,{maximumFractionDigits:d}):"not reported";}
function init3D(){
 scene=new THREE.Scene();scene.background=new THREE.Color("#f7f6f2");
 camera=new THREE.PerspectiveCamera(42,view.clientWidth/Math.max(view.clientHeight,260),.01,100);
 camera.position.set(0,0,5.3);
 renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});
 renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.7));renderer.setSize(view.clientWidth,view.clientHeight);
 view.replaceChildren(renderer.domElement);
 scene.add(new THREE.AmbientLight(0xffffff,1.5));
 const sun=new THREE.Mesh(new THREE.SphereGeometry(.045,20,14),new THREE.MeshBasicMaterial({color:"#d58a28"}));scene.add(sun);
 const earthMesh=new THREE.Mesh(new THREE.SphereGeometry(.018,14,10),new THREE.MeshBasicMaterial({color:"#337fa0"}));scene.add(earthMesh);earth=earthMesh;
 const grid=new THREE.GridHelper(4,16,"#d9d7d0","#e6e4de");grid.rotation.x=Math.PI/2;scene.add(grid);
 const geometry=new THREE.BufferGeometry();
 geometry.setAttribute("position",new THREE.BufferAttribute(new Float32Array(0),3));
 points=new THREE.Points(geometry,new THREE.PointsMaterial({color:"#b94d24",size:2.4,sizeAttenuation:false}));
 scene.add(points);
 const ring=new THREE.Mesh(new THREE.RingGeometry(.99,1.001,160),new THREE.MeshBasicMaterial({color:"#9eb9c3",side:THREE.DoubleSide,transparent:true,opacity:.6}));
 ring.rotation.x=0;scene.add(ring);
 renderer.domElement.addEventListener("click",pick);
 new ResizeObserver(()=>{if(!renderer)return;const w=view.clientWidth,h=Math.max(view.clientHeight,260);camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);}).observe(view);
 let drag=false,lastX=0,lastY=0;
 renderer.domElement.addEventListener("pointerdown",e=>{drag=true;lastX=e.clientX;lastY=e.clientY;renderer.domElement.setPointerCapture(e.pointerId);});
 renderer.domElement.addEventListener("pointermove",e=>{if(!drag)return;camera.position.applyAxisAngle(new THREE.Vector3(0,1,0),(e.clientX-lastX)*.006);camera.position.applyAxisAngle(new THREE.Vector3(1,0,0),(e.clientY-lastY)*.006);lastX=e.clientX;lastY=e.clientY;camera.lookAt(0,0,0);});
 renderer.domElement.addEventListener("pointerup",()=>drag=false);
 camera.lookAt(0,0,0);animate();
}
function animate(){requestAnimationFrame(animate);if(renderer)renderer.render(scene,camera);}
function runModel(){
 const days=Number($("epoch-slider").value);
 $("epoch-label").textContent=(days>0?"+":"")+days+" days from catalogue epoch";
 worker.postMessage({buffer:buffer.slice(0),offsetDays:days});
}
function draw(result){
 const pos=new Float32Array(result.positions);speeds=new Float32Array(result.speeds);
 points.geometry.dispose();points.geometry=new THREE.BufferGeometry();
 points.geometry.setAttribute("position",new THREE.BufferAttribute(pos,3));
 points.geometry.computeBoundingSphere();
 earth.position.set(...result.earth);
 if(selected>=0)inspect(selected);
}
function pick(event){
 const rect=renderer.domElement.getBoundingClientRect(),mouse=new THREE.Vector2(((event.clientX-rect.left)/rect.width)*2-1,-((event.clientY-rect.top)/rect.height)*2+1);
 const ray=new THREE.Raycaster();ray.params.Points.threshold=.035;ray.setFromCamera(mouse,camera);
 const hit=ray.intersectObject(points)[0];if(hit)inspect(hit.index);
}
function inspect(i){
 if(!index||!points.geometry.attributes.position)return;
 selected=i;const p=points.geometry.attributes.position;const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
 const earthPos=earth.position;
 $("object-name").textContent=index.objects[i].name;
 $("object-class").textContent="JPL SBDB class: "+(index.objects[i].class||"not reported")+" · calculated position";
 $("sun-distance").textContent=format(Math.hypot(x,y,z))+" AU";
 $("earth-distance").textContent=format(Math.hypot(x-earthPos.x,y-earthPos.y,z-earthPos.z))+" AU";
 $("heliocentric-speed").textContent=format(speeds[i]*AU_DAY_KMS,2)+" km/s";
 $("object-size").textContent=index.objects[i].diameter_km==null?"not reported":format(index.objects[i].diameter_km,3)+" km";
 $("object-h").textContent=index.objects[i].H==null?"not reported":format(index.objects[i].H,2);
}
function search(){
 const q=$("object-search").value.trim().toLowerCase(),root=$("search-results");root.replaceChildren();if(!q)return;
 index.objects.map((o,i)=>({o,i})).filter(v=>(v.o.name+" "+v.o.id).toLowerCase().includes(q)).slice(0,12).forEach(({o,i})=>{
  const b=document.createElement("button");b.type="button";b.textContent=o.name;b.setAttribute("role","option");b.addEventListener("click",()=>{inspect(i);root.replaceChildren();$("object-search").value=o.name;});root.append(b);
 });
}
async function start(){
 try{
  const [meta,raw]=await Promise.all([fetch("neo-index.json").then(r=>{if(!r.ok)throw Error("neo-index.json HTTP "+r.status);return r.json();}),fetch("neo-orbits.bin").then(r=>{if(!r.ok)throw Error("neo-orbits.bin HTTP "+r.status);return r.arrayBuffer();})]);
  index=meta;buffer=raw;$("catalogue-count").textContent=meta.count.toLocaleString()+" near-Earth asteroids · JPL SBDB";
  init3D();worker=new Worker("neo-worker.js");worker.onmessage=e=>draw(e.data);worker.onerror=e=>$("catalogue-count").textContent="Orbital worker error: "+e.message;
  $("epoch-slider").addEventListener("input",runModel);$("object-search").addEventListener("input",search);runModel();
 }catch(error){$("catalogue-count").textContent="Catalogue unavailable";view.textContent="The JPL near-Earth catalogue could not be loaded: "+error.message;}
}
start();