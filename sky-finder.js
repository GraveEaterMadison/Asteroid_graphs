"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const norm = (deg) => ((deg % 360) + 360) % 360;
  const signedDelta = (target, current) => ((target-current+540)%360)-180;
  const compass = (deg) => ["N","NE","E","SE","S","SW","W","NW"][Math.round(norm(deg)/45)%8];
  const roseRotation = (heading) => -norm(heading);
  const moonVisibility = (altitude) => altitude >= 0 ? "above the horizon" : "below the horizon";
  const isCovered = (distanceKm) => Number.isFinite(distanceKm) && distanceKm <= 200;
  const turnInstruction = (target,current) => {
    const delta=signedDelta(target,current), amount=Math.round(Math.abs(delta));
    return amount===0?"You are facing the target.":"Turn "+(delta>0?"right ":"left ")+amount+"°";
  };
  const tiltInstruction = (targetAltitude,phonePitch) => {
    if(!Number.isFinite(phonePitch))return "Phone tilt unavailable";
    const delta=targetAltitude-phonePitch;
    return Math.abs(delta)<3?"Phone tilt is aligned.":"Tilt phone "+(delta>0?"up ":"down ")+Math.round(Math.abs(delta))+"°";
  };
  function trueHeadingFromSensor(event,declination,screenAngle=0) {
    if(Number.isFinite(event.webkitCompassHeading))return norm(event.webkitCompassHeading+declination+screenAngle);
    if(event.absolute===true && Number.isFinite(event.alpha))return norm(360-event.alpha+screenAngle);
    return null;
  }
  function moonPosition(date,lat,lon,height=0) {
    const A=window.SkyLibraries?.Astronomy;
    if(!A)throw new Error("Local astronomy library is unavailable");
    const place=new A.Observer(lat,lon,height);
    const eq=A.Equator(A.Body.Moon,date,place,true,true);
    const hz=A.Horizon(date,place,eq.ra,eq.dec,"normal");
    return {azimuth_deg:norm(hz.azimuth),altitude_deg:hz.altitude,ra_deg:eq.ra,dec_deg:eq.dec};
  }
  function declinationAt(date,lat,lon,height=0) {
    const G=window.SkyLibraries?.geomagnetism;
    if(!G)throw new Error("WMM2025 magnetic model is unavailable");
    return G.model(date,{allowOutOfBoundsModel:true}).point([lat,lon,height/1000]).decl;
  }
  function nearest(lat,lon,cities) {
    return cities.map(c=>({...c,distance:2*6371*Math.asin(Math.sqrt(Math.sin((lat-c.latitude)*Math.PI/360)**2+Math.cos(lat*Math.PI/180)*Math.cos(c.latitude*Math.PI/180)*Math.sin((lon-c.longitude)*Math.PI/360)**2))})).sort((a,b)=>a.distance-b.distance)[0];
  }
  let data=null,city=null,observer=null,locationDistanceKm=0,sensorHeading=null,manualHeading=0,sensorActive=false,lastOrientation=null,magneticDeclination=0,phonePitch=null;
  function status(message){$("sky-finder-status").textContent=message;}
  function setCompassAvailable(available) {
    $("sky-compass").hidden=!available;
    $("sky-manual-heading").disabled=!available;
    if(!available){
      $("sky-bearing").textContent="Not covered";
      $("sky-altitude").textContent="No direction is shown for this location.";
      $("sky-manual-guidance").textContent="The nearest reference city is more than 200 km away.";
    }
  }
  function renderMoonNow() {
    if(!observer)return null;
    const moon=moonPosition(new Date(),observer.latitude,observer.longitude,observer.altitude_m);
    $("sky-moon-info").textContent="Now · "+compass(moon.azimuth_deg)+" "+moon.azimuth_deg.toFixed(1)+"° azimuth · altitude "+moon.altitude_deg.toFixed(1)+"° — "+moonVisibility(moon.altitude_deg)+".";
    return moon;
  }
  function render() {
    if(!city)return;
    try{magneticDeclination=declinationAt(new Date(),observer.latitude,observer.longitude,observer.altitude_m);}
    catch(error){magneticDeclination=0;status("WMM2025 correction unavailable: "+error.message+". Magnetic heading cannot be corrected.");}
    if(!isCovered(locationDistanceKm)){setCompassAvailable(false);return;}
    setCompassAvailable(true);
    $("sky-bearing").textContent=compass(city.apophis.azimuth_deg)+" · "+city.apophis.azimuth_deg.toFixed(1)+"° true";
    $("sky-altitude").textContent="Altitude "+city.apophis.altitude_deg.toFixed(1)+"° · "+(city.apophis.altitude_deg<0?"below horizon":"above horizon")+" at closest approach";
    updateArrow();
  }
  function updateArrow() {
    if(!city||!isCovered(locationDistanceKm))return;
    const heading=sensorActive&&sensorHeading!==null?sensorHeading:manualHeading;
    const delta=signedDelta(city.apophis.azimuth_deg,heading);
    document.querySelector(".sky-compass-ring svg").style.transform="rotate("+delta+"deg)";
    document.querySelector(".sky-compass-rose").style.transform="rotate("+roseRotation(heading)+"deg)";
    const bearingText=sensorActive&&sensorHeading!==null?turnInstruction(city.apophis.azimuth_deg,heading):"Target bearing "+city.apophis.azimuth_deg.toFixed(1)+"° true";
    $("sky-manual-value").textContent=norm(heading).toFixed(0)+"° true · "+compass(heading);
    $("sky-manual-guidance").textContent=bearingText+" · "+tiltInstruction(city.apophis.altitude_deg,phonePitch);
  }
  function selectCity(c,distance=0) {
    city=c;observer={latitude:c.latitude,longitude:c.longitude,altitude_m:c.altitude_m};locationDistanceKm=distance;
    render();
    if(distance>200)status("The finder doesn't cover this location yet. The nearest reference city is "+c.name+", "+Math.round(distance)+" km away. No arrow is shown.");
    else status("Reference location: "+c.name+" · WMM2025 magnetic declination "+(magneticDeclination>=0?"+":"")+magneticDeclination.toFixed(1)+"°. Directions are corrected to true north.");
  }
  function orientation(event) {
    const heading=trueHeadingFromSensor(event,magneticDeclination,Number(window.screen.orientation?.angle||0));
    if(heading===null)return;
    sensorHeading=heading;
    if(Number.isFinite(event.beta))phonePitch=Math.max(-90,Math.min(90,event.beta-90));
    lastOrientation=event;updateArrow();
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
      sensorActive=true;status("Waiting for a compass heading. Hold the phone upright and move it in a figure-eight to calibrate.");
    }catch(error){status("Sensors unavailable: "+error.message+". Use the manual compass.");}
  });
  $("sky-use-location").addEventListener("click",()=>{
    if(!navigator.geolocation){status("Location is unavailable. Choose a reference city manually.");return;}
    status("Requesting location permission…");
    navigator.geolocation.getCurrentPosition(({coords})=>{
      const c=nearest(coords.latitude,coords.longitude,data.cities);
      observer={latitude:coords.latitude,longitude:coords.longitude,altitude_m:coords.altitude||0};
      locationDistanceKm=c.distance;city=c;$("city-select").value=c.id;render();
      if(c.distance>200)status("The finder doesn't cover this location yet. The nearest reference city is "+c.name+", "+Math.round(c.distance)+" km away. No arrow is shown.");
      else status("Nearest reference city: "+c.name+" · "+Math.round(c.distance)+" km away. Its Horizons position is an approximation, not an exact local ephemeris.");
    },error=>status("Location unavailable: "+error.message+". Choose a reference city manually."),{enableHighAccuracy:true,timeout:12000,maximumAge:60000});
  });
  $("city-select").addEventListener("change",()=>{
    if(!data)return;
    const c=data.cities.find(x=>x.id===$("city-select").value);
    if(c)selectCity(c,0);
  });
  $("sky-manual-heading").addEventListener("input",event=>{
    sensorActive=false;sensorHeading=null;manualHeading=Number(event.target.value);updateArrow();
  });
  $("sky-check-moon").addEventListener("click",()=>{
    if(!observer){$("sky-moon-result").textContent="Choose a city or use your location first.";return;}
    try{
      const moon=renderMoonNow();
      if(moon.altitude_deg<0){$("sky-moon-result").textContent="The Moon is below the horizon now (altitude "+moon.altitude_deg.toFixed(1)+"°). Try again when it rises.";return;}
      if(!sensorActive||!lastOrientation||sensorHeading===null){$("sky-moon-result").textContent="The Moon is above the horizon. Enable phone sensors and point at it to check compass accuracy.";return;}
      const error=Math.abs(signedDelta(moon.azimuth_deg,sensorHeading));
      $("sky-moon-result").textContent="True-heading error against the Moon now: "+error.toFixed(1)+"°. "+(error<=15?"Within 15° for this check.":"Recalibrate away from magnetic interference and try again.");
    }catch(error){$("sky-moon-result").textContent="Moon position unavailable: "+error.message;}
  });
  window.SkyFinderMath={moonPosition,declinationAt,signedDelta,compass,roseRotation,isCovered,turnInstruction,tiltInstruction,trueHeadingFromSensor,nearest,moonVisibility};
  fetch("sky-data.json",{cache:"no-store"}).then(r=>{if(!r.ok)throw new Error("Sky ephemeris data unavailable");return r.json();}).then(json=>{
    data=json;
    const c=data.cities.find(x=>x.id===$("city-select").value)||data.cities[0];
    selectCity(c,0);
  }).catch(error=>status(error.message+". The rest of the almanac remains available."));
})();
