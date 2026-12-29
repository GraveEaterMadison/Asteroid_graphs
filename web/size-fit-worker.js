importScripts("power-law-fit.js");
"use strict";
self.onmessage=e=>{try{if(e.data?.fitOnly){self.postMessage({fit:PowerLawFit.scanPowerLaw(e.data.fitOnly)});return;}self.postMessage(PowerLawFit.runDiagnostics(e.data));}catch(err){self.postMessage({error:err?.stack||String(err)});}};
