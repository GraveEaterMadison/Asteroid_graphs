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
  let data=null,city=null,observer=null,locationDistanceKm=0,sensorHeading=null,manualHeading=0,sensorActive=false,lastOrientation=null,magneticDeclination=0,phonePitch=null,pathPointIndex=24;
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
  function currentTarget(){return city?.sky_path?.points?.[pathPointIndex]||city?.apophis||null;}
  function renderSkyPath(){
    if(!city)return;
    const points=city.sky_path?.points||[],slider=$("sky-time-slider");
    if(points.length){
      slider.disabled=false;slider.max=String(points.length-1);
      pathPointIndex=Math.max(0,Math.min(points.length-1,pathPointIndex));slider.value=String(pathPointIndex);
      const target=currentTarget(),stamp=new Date(target.date_utc+" UTC"),mag=target.apparent_magnitude;
      $("sky-time-label").textContent=stamp.toLocaleString(undefined,{timeZone:city.timezone,dateStyle:"medium",timeStyle:"short"})+" · "+city.name;
      $("sky-brightness").textContent=mag==null?"Apparent V magnitude not reported by Horizons":"Apparent brightness: V "+mag.toFixed(1)+" mag (JPL Horizons)";
      $("sky-visibility").textContent=target.altitude_deg<0?"Below the horizon — not visible from "+city.name+" at this time.":mag==null?"Above the horizon; brightness unavailable, so naked-eye visibility cannot be assessed.":mag<=6?"Above the horizon · V "+mag.toFixed(1)+"; potentially visible to the naked eye under dark, clear skies.":"Above the horizon · V "+mag.toFixed(1)+"; not visible to the naked eye.";
      const x=az=>20+norm(az)/360*560,y=alt=>140-(alt+90)/180*130;
      const path=points.map((p,i)=>{const wrapped=i>0&&Math.abs(p.azimuth_deg-points[i-1].azimuth_deg)>180;return (i===0||wrapped?"M":"L")+x(p.azimuth_deg).toFixed(1)+" "+y(p.altitude_deg).toFixed(1);}).join(" ");
      $("sky-path-line").setAttribute("d",path);
      $("sky-path-point").setAttribute("cx",x(target.azimuth_deg));$("sky-path-point").setAttribute("cy",y(target.altitude_deg));
      $("sky-path-caption").textContent="Sky track in azimuth and altitude · 30-minute JPL Horizons samples · times shown in "+city.timezone+". Retrieved "+new Date(city.sky_path.fetched_at).toLocaleString()+". The dashed line is the horizon.";
    }else{
      slider.disabled=true;$("sky-time-label").textContent="Only the closest-approach snapshot is available for this city.";
      const target=city.apophis,mag=target.apparent_magnitude;
      $("sky-brightness").textContent=mag==null?"Apparent V magnitude not reported":"Apparent brightness: V "+mag.toFixed(1)+" mag (JPL Horizons)";
      $("sky-visibility").textContent=target.altitude_deg<0?"Below the horizon — not visible from "+city.name+" at closest approach.":mag!=null&&mag>6?"Above the horizon but not visible to the naked eye at closest approach.":"Above the horizon at closest approach; visibility depends on sky conditions.";
      $("sky-path-line").setAttribute("d","");$("sky-path-point").setAttribute("cx","300");$("sky-path-point").setAttribute("cy","75");
    }
  }
  function render() {
    if(!city)return;
    try{magneticDeclination=declinationAt(new Date(),observer.latitude,observer.longitude,observer.altitude_m);}
    catch(error){magneticDeclination=0;status("WMM2025 correction unavailable: "+error.message+". Magnetic heading cannot be corrected.");}
    if(!isCovered(locationDistanceKm)){setCompassAvailable(false);return;}
    setCompassAvailable(true);
    const target=currentTarget()||city.apophis;
    $("sky-bearing").textContent=compass(target.azimuth_deg)+" · "+target.azimuth_deg.toFixed(1)+"° true";
    $("sky-altitude").textContent="Altitude "+target.altitude_deg.toFixed(1)+"° · "+(target.altitude_deg<0?"below horizon":"above horizon");
    renderSkyPath();
    updateArrow();
  }
  function updateArrow() {
    if(!city||!isCovered(locationDistanceKm))return;
    const heading=sensorActive&&sensorHeading!==null?sensorHeading:manualHeading;
    const target=currentTarget()||city.apophis;
    const delta=signedDelta(target.azimuth_deg,heading);
    document.querySelector(".sky-compass-ring svg").style.transform="rotate("+delta+"deg)";
    document.querySelector(".sky-compass-rose").style.transform="rotate("+roseRotation(heading)+"deg)";
    const bearingText=sensorActive&&sensorHeading!==null?turnInstruction(target.azimuth_deg,heading):"Target bearing "+target.azimuth_deg.toFixed(1)+"° true";
    $("sky-manual-value").textContent=norm(heading).toFixed(0)+"° true · "+compass(heading);
    $("sky-manual-guidance").textContent=bearingText+" · "+tiltInstruction(target.altitude_deg,phonePitch);
  }
  function selectCity(c,distance=0) {
    city=c;observer={latitude:c.latitude,longitude:c.longitude,altitude_m:c.altitude_m};locationDistanceKm=distance;
    pathPointIndex=c.sky_path?.points?.length?Math.floor(c.sky_path.points.length/2):24;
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
  $("sky-time-slider").addEventListener("input",event=>{pathPointIndex=Number(event.target.value);render();});
  $("sky-add-calendar").addEventListener("click",()=>{
    if(!city?.sky_path?.points?.length){$("sky-share-status").textContent="A full Horizons path is not available for this city.";return;}
    const pts=city.sky_path.points,stamp=p=>new Date(p.date_utc+" UTC").toISOString().replace(/[-:]/g,"").replace(/\.\d{3}Z$/,"Z");
    const best=pts.reduce((a,b)=>b.altitude_deg>a.altitude_deg?b:a,pts[0]);
    const ics=["BEGIN:VCALENDAR","VERSION:2.0","PRODID:-//The Orbital Almanac//Apophis Sky Finder//EN","BEGIN:VEVENT","UID:apophis-2029-"+city.id+"@orbital-almanac","DTSTAMP:"+stamp(pts[0]),"DTSTART:"+stamp(pts[0]),"DTEND:"+stamp(pts[pts.length-1]),"SUMMARY:Apophis observing window — "+city.name,"DESCRIPTION:Best sampled altitude "+best.altitude_deg.toFixed(1)+" degrees; apparent V magnitude "+(best.apparent_magnitude==null?"not reported":best.apparent_magnitude.toFixed(1))+". JPL Horizons topocentric ephemeris.","END:VEVENT","END:VCALENDAR"].join("\r\n");
    const url=URL.createObjectURL(new Blob([ics],{type:"text/calendar;charset=utf-8"})),a=document.createElement("a");a.href=url;a.download="apophis-2029-"+city.id+".ics";a.click();URL.revokeObjectURL(url);
    $("sky-share-status").textContent="Calendar file prepared for "+city.name+".";
  });
  $("sky-share-card").addEventListener("click",async()=>{
    const target=currentTarget()||city?.apophis;if(!target||!city)return;
    const canvas=document.createElement("canvas");canvas.width=1200;canvas.height=630;
    const ctx=canvas.getContext("2d");ctx.fillStyle="#fff";ctx.fillRect(0,0,1200,630);ctx.strokeStyle="#171717";ctx.lineWidth=3;ctx.strokeRect(40,40,1120,550);
    ctx.fillStyle="#171717";ctx.font="600 30px Arial";ctx.fillText("THE ORBITAL ALMANAC · APOPHIS 2029",85,120);
    ctx.font="600 66px Georgia";ctx.fillText(city.name,85,225);ctx.fillText(compass(target.azimuth_deg)+" · "+target.azimuth_deg.toFixed(1)+"°",85,315);
    ctx.font="32px Arial";ctx.fillText("Altitude "+target.altitude_deg.toFixed(1)+"° · "+(target.altitude_deg<0?"BELOW HORIZON":"ABOVE HORIZON"),85,390);
    ctx.fillText("V magnitude "+(target.apparent_magnitude==null?"not reported":target.apparent_magnitude.toFixed(1)),85,455);
    ctx.font="22px Arial";ctx.fillStyle="#555";ctx.fillText("JPL Horizons · "+target.date_utc+" UTC",85,530);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,"image/png"));
    if(blob&&navigator.share&&navigator.canShare?.({files:[new File([blob],"apophis-sky-"+city.id+".png",{type:"image/png"})]})){
      await navigator.share({title:"Apophis sky view · "+city.name,files:[new File([blob],"apophis-sky-"+city.id+".png",{type:"image/png"})]});
    }else{const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="apophis-sky-"+city.id+".png";a.click();URL.revokeObjectURL(url);$("sky-share-status").textContent="Sky image downloaded.";return;}
    $("sky-share-status").textContent="Sky view shared.";
  });
  $("sky-time-slider").addEventListener("input",event=>{pathPointIndex=Number(event.target.value);render();});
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
