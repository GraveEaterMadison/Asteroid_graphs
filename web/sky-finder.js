"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  let data=null, city=null, sensorHeading=null, manualHeading=0, sensorActive=false, lastOrientation=null;
  const compass=(deg)=>{const dirs=["N","NE","E","SE","S","SW","W","NW"];return dirs[Math.round((((deg%360)+360)%360)/45)%8];};
  const norm=(deg)=>((deg%360)+360)%360;
  const nearest=(lat,lon)=>data.cities.map(c=>({...c,distance:2*6371*Math.asin(Math.sqrt(Math.sin((lat-c.latitude)*Math.PI/360)**2+Math.cos(lat*Math.PI/180)*Math.cos(c.latitude*Math.PI/180)*Math.sin((lon-c.longitude)*Math.PI/360)**2))})).sort((a,b)=>a.distance-b.distance)[0];
  function status(message){$("sky-finder-status").textContent=message;}
  function render(){
    if(!city)return;
    const target=city.apophis;
    $("sky-bearing").textContent=compass(target.azimuth_deg)+" · "+target.azimuth_deg.toFixed(1)+"°";
    $("sky-altitude").textContent="Altitude "+target.altitude_deg.toFixed(1)+"° · "+(target.altitude_deg<0?"below horizon":"above horizon")+" at closest approach";
    const moon=city.moon_calibration;
    $("sky-moon-info").textContent=moon&&moon.available?"Moon calibration window: "+moon.date_utc+" UTC · "+compass(moon.azimuth_deg)+" "+moon.azimuth_deg.toFixed(1)+"° azimuth, altitude "+moon.altitude_deg.toFixed(1)+"°.":"No Moon calibration window: "+(moon&&moon.reason?moon.reason:"not available")+".";
    updateArrow();
  }
  function updateArrow(){
    if(!city)return;
    const bearing=city.apophis.azimuth_deg;
    const activeHeading=sensorActive&&sensorHeading!==null?sensorHeading:manualHeading;
    const delta=norm(bearing-activeHeading);
    const svg=document.querySelector(".sky-compass-ring svg");
    svg.style.transform="rotate("+delta+"deg)";
    $("sky-manual-value").textContent=norm(activeHeading).toFixed(0)+"° · "+compass(activeHeading);
    $("sky-manual-guidance").textContent=sensorActive&&sensorHeading!==null?"Turn "+compass(delta)+" ("+Math.round(delta)+"° clockwise) to face Apophis.":"Manual view: arrow points to the target bearing relative to north.";
  }
  function selectCity(c,extra=""){
    city=c; render();
    status("Reference location: "+c.name+(extra?" · "+extra:"")+". Horizons epoch: "+new Date(data.epoch_utc).toLocaleString()+".");
  }
  function orientation(event){
    if(event.absolute===false&&!Number.isFinite(event.webkitCompassHeading))return;
    let h=Number.isFinite(event.webkitCompassHeading)?event.webkitCompassHeading:
      (Number.isFinite(event.alpha)?norm(360-event.alpha):null);
    if(h===null)return;
    const screenAngle=Number(window.screen.orientation&&window.screen.orientation.angle||0);
    sensorHeading=norm(h+screenAngle);lastOrientation=event;updateArrow();
  }
  $("sky-enable-sensors").addEventListener("click",async()=>{
    try{
      if(typeof DeviceOrientationEvent==="undefined"){status("This browser does not expose orientation sensors. Use the manual compass.");return;}
      if(typeof DeviceOrientationEvent.requestPermission==="function"){
        const permission=await DeviceOrientationEvent.requestPermission();
        if(permission!=="granted"){status("Motion permission was not granted. Use the manual compass.");return;}
      }
      window.addEventListener("deviceorientationabsolute",orientation,true);
      window.addEventListener("deviceorientation",orientation,true);
      sensorActive=true;status("Waiting for a compass heading. Hold the phone flat and move it in a figure-eight if needed.");
    }catch(error){status("Sensors unavailable: "+error.message+". Use the manual compass.");}
  });
  $("sky-use-location").addEventListener("click",()=>{
    if(!navigator.geolocation){status("Location is unavailable in this browser. Choose a city manually.");return;}
    status("Requesting location permission…");
    navigator.geolocation.getCurrentPosition(({coords})=>{
      const c=nearest(coords.latitude,coords.longitude);
      selectCity(c,"nearest precomputed city, approximately "+Math.round(c.distance)+" km away");
    },(error)=>status("Location unavailable: "+error.message+". Choose a city manually."),{enableHighAccuracy:true,timeout:12000,maximumAge:60000});
  });
  $("sky-manual-heading").addEventListener("input",(event)=>{sensorActive=false;sensorHeading=null;manualHeading=Number(event.target.value);updateArrow();});
  $("sky-check-moon").addEventListener("click",()=>{
    if(!city){$("sky-moon-result").textContent="Choose a reference city first.";return;}
    if(!sensorActive||!lastOrientation||sensorHeading===null){$("sky-moon-result").textContent="Enable sensors and point the phone at the Moon first. The manual slider cannot measure sensor accuracy.";return;}
    const moon=city.moon_calibration;
    if(!moon||!moon.available){$("sky-moon-result").textContent="No usable Moon position is available for this location during the flyby window.";return;}
    const error=Math.abs(((sensorHeading-moon.azimuth_deg+540)%360)-180);
    $("sky-moon-result").textContent="Heading differs from the Moon azimuth at "+moon.date_utc+" UTC by "+error.toFixed(1)+"°. "+(error<=15?"Within 15° for this check.":"Recalibrate the compass away from magnetic interference and try again.");
  });
  fetch("sky-data.json",{cache:"no-store"}).then(r=>{if(!r.ok)throw new Error("Sky ephemeris data unavailable");return r.json();}).then(json=>{
    data=json;
    const preferred=$("city-select").value;
    selectCity(data.cities.find(c=>c.id===preferred)||data.cities[0]);
    $("city-select").addEventListener("change",()=>{const c=data.cities.find(x=>x.id===$("city-select").value);if(c)selectCity(c);});
  }).catch(error=>status(error.message+". The rest of the almanac remains available."));
})();
