(() => {
"use strict";
const status=document.getElementById("analysis-status");
const base={paper_bgcolor:"#fff",plot_bgcolor:"#fff",font:{family:"IBM Plex Sans, Arial, sans-serif",color:"#171717",size:12},margin:{l:62,r:28,t:20,b:58},showlegend:false,xaxis:{showgrid:true,gridcolor:"#e4e4e4",zerolinecolor:"#c9c9c9",automargin:true},yaxis:{showgrid:true,gridcolor:"#e4e4e4",zerolinecolor:"#c9c9c9",automargin:true}};
const config={responsive:true,displaylogo:false,modeBarButtonsToRemove:["lasso2d","select2d"]},finite=v=>typeof v==="number"&&Number.isFinite(v);
function plot(id,data,axes={}){Plotly.newPlot(id,data,{...base,...axes},config);}
async function start(){try{
 if(!window.Plotly)throw Error("Plotly.js did not load. Check the network connection and reload.");
 const response=await fetch("neo-index.json");if(!response.ok)throw Error("The static near-Earth catalogue is unavailable (HTTP "+response.status+").");
 const index=await response.json(),objects=Array.isArray(index.objects)?index.objects:[],orbit=objects.filter(o=>[o.a,o.e,o.i].every(finite)),moid=objects.filter(o=>finite(o.moid)&&finite(o.H)),incl=objects.filter(o=>finite(o.i)).map(o=>o.i);
 plot("orbit-scatter",[{type:"scattergl",mode:"markers",x:orbit.map(o=>o.a),y:orbit.map(o=>o.e),text:orbit.map(o=>o.name),customdata:orbit.map(o=>o.i),marker:{size:5,opacity:.68,color:orbit.map(o=>o.i<10?0:o.i<30?1:o.i<60?2:3),cmin:0,cmax:3,colorscale:[[0,"#466d88"],[.2499,"#466d88"],[.25,"#8a7658"],[.4999,"#8a7658"],[.5,"#b65b31"],[.7499,"#b65b31"],[.75,"#6b6b7d"],[1,"#6b6b7d"]],showscale:true,colorbar:{title:"Inclination",tickvals:[0,1,2,3],ticktext:["0–10°","10–30°","30–60°",">60°"],thickness:12,len:.72}},hovertemplate:"%{text}<br>a = %{x:.4f} AU<br>e = %{y:.5f}<br>i = %{customdata:.2f}°<extra></extra>"}],{xaxis:{...base.xaxis,title:"Semimajor axis (AU)"},yaxis:{...base.yaxis,title:"Eccentricity",rangemode:"tozero"}});
 plot("moid-scatter",[{type:"scattergl",mode:"markers",x:moid.map(o=>o.moid),y:moid.map(o=>o.H),text:moid.map(o=>o.name),marker:{size:5,opacity:.68,color:"#b65b31"},hovertemplate:"%{text}<br>MOID = %{x:.6f} AU<br>H = %{y:.2f}<extra></extra>"}],{xaxis:{...base.xaxis,title:"Minimum orbit intersection distance (AU)",rangemode:"tozero"},yaxis:{...base.yaxis,title:"Absolute magnitude H"}});
 plot("inclination-histogram",[{type:"histogram",x:incl,nbinsx:36,marker:{color:"#466d88",line:{color:"#fff",width:1}},hovertemplate:"Inclination: %{x:.1f}°<br>Objects: %{y}<extra></extra>"}],{xaxis:{...base.xaxis,title:"Inclination (°)"},yaxis:{...base.yaxis,title:"Number of asteroids"}});
 status.textContent=objects.length.toLocaleString()+" catalogue objects · "+orbit.length.toLocaleString()+" orbital-shape records · "+moid.length.toLocaleString()+" MOID/H records · catalogue epoch "+(index.generated_utc||"not supplied")+".";
 }catch(error){status.textContent=error.message;}}
start();
})();