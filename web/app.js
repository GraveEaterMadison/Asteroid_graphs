"use strict";

let siteData = null;

function formatNumber(value, digits = 0) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "not reported";
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(Number(value));
}

function localDateTime(iso, timeZone) {
  if (!iso) return "time unavailable";
  const date = new Date(iso);
  if (!Number.isFinite(date.getTime())) return "time unavailable";
  const options = { dateStyle: "medium", timeStyle: "short" };
  if (timeZone) options.timeZone = timeZone;
  return new Intl.DateTimeFormat(undefined, options).format(date);
}

function renderApproachScale(rows) {
  const plot = document.getElementById("approach-distance-plot");
  plot.replaceChildren();
  if (!Array.isArray(rows) || rows.length === 0) {
    const empty = document.createElement("p");
    empty.className = "chart-empty";
    empty.textContent = "No upcoming approach distances were returned by JPL.";
    plot.append(empty);
    return;
  }
  const minDistance = 10000;
  const maxDistance = 1000000;
  const minLog = Math.log10(minDistance);
  const maxLog = Math.log10(maxDistance);
  rows.slice(0, 10).forEach((item) => {
    const row = document.createElement("div");
    row.className = "scale-row";
    const name = document.createElement("span");
    name.className = "scale-name";
    name.textContent = item.name || item.designation || "Unnamed object";
    const track = document.createElement("div");
    track.className = "scale-track";
    const value = document.createElement("span");
    value.className = "scale-value";
    const distance = Number(item.distance_km);
    if (Number.isFinite(distance) && distance > 0) {
      const position = Math.max(0, Math.min(100,
        ((Math.log10(distance) - minLog) / (maxLog - minLog)) * 100));
      const dot = document.createElement("i");
      dot.style.left = position + "%";
      dot.setAttribute("aria-hidden", "true");
      track.append(dot);
      track.setAttribute("aria-label", formatNumber(distance) + " kilometres from Earth's centre");
      value.textContent = formatNumber(distance) + " km";
    } else {
      value.textContent = "not reported";
      track.setAttribute("aria-label", "Distance not reported");
    }
    row.append(name, track, value);
    plot.append(row);
  });
}

function renderApproaches(rows) {
  renderApproachScale(rows);
  const body = document.getElementById("approach-rows");
  if (!Array.isArray(rows) || rows.length === 0) {
    body.innerHTML = '<tr><td colspan="4" class="empty-state">JPL returned no upcoming records for this query.</td></tr>';
    return;
  }
  body.replaceChildren();
  rows.slice(0, 10).forEach((item) => {
    const row = document.createElement("tr");
    const name = document.createElement("td");
    const date = document.createElement("td");
    const distance = document.createElement("td");
    const size = document.createElement("td");
    name.textContent = item.name || item.designation || "Unnamed object";
    date.textContent = localDateTime(item.date_utc);
    distance.textContent = item.distance_km == null ? "not reported" : formatNumber(item.distance_km) + " km";
    if (item.diameter_km != null) {
      size.textContent = formatNumber(item.diameter_km, 3) + " km (measured)";
    } else if (item.diameter_estimate_km) {
      size.textContent = "~" + formatNumber(item.diameter_estimate_km.min, 3) + "–" +
        formatNumber(item.diameter_estimate_km.max, 3) + " km (estimated)";
    } else {
      size.textContent = "not reported";
    }
    row.append(name, date, distance, size);
    body.append(row);
  });
}

function countdownDisplay(targetTime, now = Date.now()) {
  const target = new Date(targetTime).getTime();
  if (!Number.isFinite(target)) {
    return { value: "Calculating", caption: "time until closest approach" };
  }
  const remaining = target - now;
  if (remaining <= 0) return { value: "Passed", caption: "closest approach has passed" };
  if (remaining < 86400000) return { value: "Less than a day", caption: "until closest approach" };
  const days = Math.ceil(remaining / 86400000);
  return { value: formatNumber(days), caption: days === 1
    ? "day until closest approach" : "days until closest approach" };
}

function renderApophis(approach) {
  if (!approach) throw new Error("Apophis approach data is missing");
  if (approach.distance_km === null || approach.distance_km === undefined) {
    throw new Error("Apophis distance is not reported");
  }
  const distance = Number(approach.distance_km);
  if (!Number.isFinite(distance)) throw new Error("Apophis distance is not reported");
  document.getElementById("apophis-distance").textContent = formatNumber(distance) + " km";
  const markerX = 405 + (distance / 42164) * 170;
  const marker = document.getElementById("apophis-marker");
  if (marker) marker.setAttribute("transform", "translate(" + markerX.toFixed(1) + ",230)");
  const leader = document.getElementById("apophis-leader");
  if (leader) {
    leader.setAttribute("x1", markerX.toFixed(1));
    leader.setAttribute("x2", (markerX + 52).toFixed(1));
  }
  ["apophis-svg-kicker-1", "apophis-svg-kicker-2", "apophis-svg-distance"].forEach((id) => {
    const label = document.getElementById(id);
    if (label) label.setAttribute("x", (markerX + 62).toFixed(1));
  });
  const svgDistance = document.getElementById("apophis-svg-distance");
  if (svgDistance) svgDistance.textContent = formatNumber(distance) + " km";
  document.getElementById("apophis-distance-detail").textContent =
    formatNumber(approach.distance_lunar, 2) + " lunar distances · " +
    formatNumber(approach.distance_au, 6) + " au";

  const target = new Date(approach.date_utc);
  if (!Number.isFinite(target.getTime())) throw new Error("Apophis UTC approach time is unavailable");
  const countdown = countdownDisplay(target, Date.now());
  document.getElementById("countdown").textContent = countdown.value;
  document.getElementById("countdown-caption").textContent = countdown.caption;
  document.getElementById("approach-date").textContent =
    localDateTime(approach.date_utc) + " · your device's local time";
}

function compassDirection(degrees) {
  if (!Number.isFinite(Number(degrees))) return "direction unavailable";
  const points = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return points[Math.round(((Number(degrees) % 360) / 45)) % 8];
}

function renderCityViews(views) {
  const select = document.getElementById("city-select");
  const city = (views || []).find((item) => item.id === select.value);
  if (!city) {
    document.getElementById("city-local-time").textContent = "not available";
    document.getElementById("city-timezone").textContent = "No Horizons result for this city";
    document.getElementById("city-direction").textContent = "not available";
    document.getElementById("city-altitude").textContent = "Sky position unavailable";
    document.getElementById("city-visibility-note").textContent =
      "Horizons did not return a usable observer ephemeris for this city.";
    return;
  }
  document.getElementById("city-local-time").textContent =
    localDateTime(siteData.apophis.approach.date_utc, city.timezone);
  document.getElementById("city-timezone").textContent = city.name + " · " + city.timezone;
  if (!city.available) {
    document.getElementById("city-direction").textContent = "not available";
    document.getElementById("city-altitude").textContent = city.reason || "Sky position unavailable";
    document.getElementById("city-visibility-note").textContent =
      "No topocentric sky position was returned by JPL Horizons for this city.";
    return;
  }
  const azimuth = Number(city.azimuth_deg);
  const altitude = Number(city.altitude_deg);
  document.getElementById("city-direction").textContent =
    compassDirection(azimuth) + " · " + formatNumber(altitude, 1) + "°";
  document.getElementById("city-altitude").textContent =
    "Azimuth " + formatNumber(azimuth, 1) + "° · apparent magnitude " +
    formatNumber(city.apparent_magnitude, 1);
  document.getElementById("city-visibility-note").textContent = altitude >= 0
    ? "Horizons places Apophis above the horizon at closest approach. Actual visibility depends on daylight, weather, and local obstructions."
    : "Horizons places Apophis below the horizon at closest approach in " + city.name + ".";
}

function birthdayDistance(a, b) {
  const reference = new Date(Date.UTC(2000, a.getUTCMonth(), a.getUTCDate()));
  const candidate = new Date(Date.UTC(2000, b.getUTCMonth(), b.getUTCDate()));
  const delta = Math.abs((candidate - reference) / 86400000);
  return Math.min(delta, 366 - delta);
}

function findBirthdayFlyby() {
  const input = document.getElementById("birthday-date");
  const output = document.getElementById("birthday-result");
  if (!input.value) {
    output.textContent = "Choose your birthday first. Your date stays in this browser.";
    return;
  }
  const birthday = new Date(input.value + "T00:00:00Z");
  const records = siteData.birthday_approaches || [];
  if (!records.length) {
    output.textContent = "The five-year JPL close-approach dataset is unavailable.";
    return;
  }
  const candidates = records.filter((item) => item.date_utc).map((item) => ({
    item,
    offset: birthdayDistance(birthday, new Date(item.date_utc))
  })).sort((a, b) => a.offset - b.offset ||
    new Date(a.item.date_utc) - new Date(b.item.date_utc));
  if (!candidates.length || candidates[0].offset > 7) {
    output.textContent = "No recorded close approach falls within a week of that calendar date in the next five years of this dataset.";
    return;
  }
  const match = candidates[0];
  const item = match.item;
  const proximity = match.offset === 0 ? "on your birthday" : match.offset + " day(s) from your birthday";
  const size = item.diameter_km != null
    ? formatNumber(item.diameter_km, 3) + " km measured"
    : item.diameter_estimate_km
      ? "~" + formatNumber(item.diameter_estimate_km.min, 3) + "–" +
        formatNumber(item.diameter_estimate_km.max, 3) + " km estimated"
      : "size not reported";
  output.textContent = (item.name || item.designation || "An asteroid") + " passes closest to Earth " +
    proximity + " — " + localDateTime(item.date_utc) + ". Distance: " +
    (item.distance_km == null ? "not reported" : formatNumber(item.distance_km) + " km") +
    "; size: " + size + ". The search uses the next five years of JPL CAD records.";
}

function renderSize(approach, comparison) {
  const size = document.getElementById("apophis-size");
  const detail = document.getElementById("size-comparison");
  if (approach.diameter_km != null) {
    const metres = Number(approach.diameter_km) * 1000;
    size.textContent = formatNumber(metres, 0) + " m";
    const reference = comparison && Number(comparison.reference_m);
    detail.textContent = Number.isFinite(reference) && reference > 0
      ? "Measured diameter · about " + formatNumber(metres / reference, 2) +
        " × the height of the " + comparison.reference + "."
      : "Measured diameter from JPL close-approach data.";
  } else if (approach.diameter_estimate_km) {
    size.textContent = "~" + formatNumber(approach.diameter_estimate_km.min * 1000, 0) +
      "–" + formatNumber(approach.diameter_estimate_km.max * 1000, 0) + " m (estimated)";
    detail.textContent = "Estimated from absolute magnitude H, assuming albedo 0.05–0.25.";
  } else {
    size.textContent = "not reported";
    detail.textContent = "JPL has not supplied a diameter or usable absolute magnitude.";
  }
}

function renderSentry(summary) {
  const status = summary && summary.status ? summary.status : "unavailable";
  const labels = {
    removed: "Removed from monitoring",
    listed: "Listed for monitoring",
    no_solutions: "No current solutions",
    unavailable: "Status unavailable"
  };
  const statements = {
    removed: "JPL removed Apophis from its impact-risk monitoring table on 21 February 2021.",
    listed: "JPL currently lists Apophis for impact monitoring; consult its record for dates and probabilities.",
    no_solutions: "JPL currently reports no impact solutions for Apophis.",
    unavailable: "JPL's current impact-monitoring status for Apophis is unavailable."
  };
  document.getElementById("sentry-label").textContent = labels[status] || labels.unavailable;
  document.getElementById("sentry-detail").textContent = statements[status] || statements.unavailable;
}

function scoutValue(value, digits=1) {
  return value === null || value === undefined || !Number.isFinite(Number(value))
    ? "not estimated"
    : new Intl.NumberFormat(undefined,{maximumFractionDigits:digits}).format(Number(value));
}

function renderScout(board) {
  const summary=document.getElementById("scout-summary");
  const root=document.getElementById("scout-board");
  root.replaceChildren();
  if (!board || board.available !== true) {
    summary.textContent="The latest Scout update is unavailable.";
    const empty=document.createElement("p");empty.className="scout-empty";
    empty.textContent="JPL Scout data could not be retrieved for this build. The rest of the almanac remains available.";
    root.append(empty);return;
  }
  const rows=Array.isArray(board.candidates)?board.candidates:[];
  if (!rows.length) {
    summary.textContent="JPL Scout currently reports no candidates on the confirmation page.";
    const empty=document.createElement("p");empty.className="scout-empty";
    empty.textContent="No unconfirmed objects are listed right now. Check again after the next hourly update.";
    root.append(empty);return;
  }
  summary.textContent=(board.count ?? rows.length)+" candidates in the latest JPL Scout summary · "+rows.length+" shown";
  rows.forEach(item=>{
    const row=document.createElement("article");row.className="scout-row";
    const object=document.createElement("div");object.className="scout-object";
    const name=document.createElement("strong");name.textContent=item.designation||"Temporary designation unavailable";
    const updated=document.createElement("small");updated.textContent=item.last_updated_utc?"Updated "+item.last_updated_utc+" UTC":"Update time not reported";
    object.append(name,updated);row.append(object);
    const metrics=[
      ["OBSERVATIONS",scoutValue(item.observations,0),"reported measurements"],
      ["BRIGHTNESS · V",scoutValue(item.brightness_vmag,1),"apparent magnitude"],
      ["CLOSEST DISTANCE",item.closest_distance_km==null?"not estimated":scoutValue(item.closest_distance_km,0)+" km",item.closest_distance_ld==null?"no estimate supplied":scoutValue(item.closest_distance_ld,2)+" lunar distances"],
      ["POSITION UNCERTAINTY",item.uncertainty_arcmin==null?"not reported":scoutValue(item.uncertainty_arcmin,2)+"′",item.uncertainty_next_day_arcmin==null?"one-day estimate not reported":scoutValue(item.uncertainty_next_day_arcmin,2)+"′ after one day"]
    ];
    metrics.forEach(([label,value,detail])=>{
      const cell=document.createElement("div");cell.className="scout-metric";
      const title=document.createElement("span");title.textContent=label;
      const strong=document.createElement("strong");strong.textContent=value;
      const small=document.createElement("small");small.textContent=detail;
      cell.append(title,strong,small);row.append(cell);
    });
    root.append(row);
  });
}

function renderUpdated(sources, generatedAt) {
  const latest = Object.values(sources || {}).map((source) => Date.parse(source.fetched_at))
    .filter(Number.isFinite).sort((a, b) => b - a)[0];
  const stamp = latest || Date.parse(generatedAt);
  document.getElementById("data-updated").textContent = Number.isFinite(stamp)
    ? "Data fetched: " + new Date(stamp).toLocaleString() +
      " · Page data built: " + new Date(generatedAt).toLocaleString()
    : "Data update time unavailable.";
}

async function shareApophisCard() {
  const status = document.getElementById("share-status");
  const approach = siteData.apophis.approach;
  const canvas = document.createElement("canvas");
  canvas.width = 1200;
  canvas.height = 630;
  const ctx = canvas.getContext("2d");
  await document.fonts.ready;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#171717";
  ctx.lineWidth = 2;
  ctx.strokeRect(42, 42, 1116, 546);
  ctx.fillStyle = "#171717";
  ctx.font = "600 28px 'IBM Plex Sans', Arial, sans-serif";
  ctx.fillText("THE ORBITAL ALMANAC", 88, 125);
  ctx.fillStyle = "#171717";
  ctx.font = "600 76px 'Source Serif 4', Georgia, serif";
  ctx.fillText("Apophis passes Earth", 88, 245);
  ctx.fillText("in April 2029", 88, 330);
  ctx.fillStyle = "#c9501c";
  ctx.font = "600 42px 'IBM Plex Sans', Arial, sans-serif";
  ctx.fillText(formatNumber(approach.distance_km) + " km from Earth's centre", 88, 415);
  ctx.fillStyle = "#5d5d5d";
  ctx.font = "26px 'IBM Plex Sans', Arial, sans-serif";
  ctx.fillText(localDateTime(approach.date_utc) + " · NASA/JPL data", 88, 520);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Could not create share image");
  const file = new File([blob], "apophis-2029.png", { type: "image/png" });
  const shareText = "Apophis's closest approach in April 2029: " +
    localDateTime(approach.date_utc) + ", " + formatNumber(approach.distance_km) +
    " km from Earth's centre. NASA/JPL data: " + location.href;
  if (navigator.canShare && navigator.canShare({ files: [file] }) && navigator.share) {
    await navigator.share({ title: "Apophis passes Earth in April 2029", text: shareText, files: [file] });
    status.textContent = "Share sheet opened.";
  } else if (navigator.share) {
    await navigator.share({ title: "Apophis passes Earth in April 2029", text: shareText, url: location.href });
    status.textContent = "Share sheet opened.";
  } else if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(shareText);
    status.textContent = "Share text copied. This browser does not support image sharing.";
  } else {
    status.textContent = "Sharing is not supported in this browser.";
  }
}

async function start() {
  try {
    const response = await fetch("data.json", { cache: "no-store" });
    if (!response.ok) throw new Error("Data request failed: " + response.status);
    siteData = await response.json();
    renderApophis(siteData.apophis && siteData.apophis.approach);
    renderApproaches(siteData.next_approaches);
    renderCityViews(siteData.apophis.city_views);
    renderSize(siteData.apophis.approach, siteData.apophis.size_comparison);
    renderSentry(siteData.apophis.sentry_summary);
    renderScout(siteData.scout);
    renderUpdated(siteData.sources, siteData.generated_at);
    document.getElementById("city-select").addEventListener("change", () =>
      renderCityViews(siteData.apophis.city_views));
    document.getElementById("birthday-search").addEventListener("click", findBirthdayFlyby);
    document.getElementById("share-card").addEventListener("click", () =>
      shareApophisCard().catch((error) => {
        document.getElementById("share-status").textContent =
          "Sharing failed: " + (error && error.message ? error.message : "unsupported browser");
      }));
  } catch (error) {
    renderScout({available:false});
    document.getElementById("data-error").hidden = false;
    document.getElementById("approach-rows").innerHTML =
      '<tr><td colspan="4" class="empty-state">Verified data is not available right now.</td></tr>';
    document.getElementById("approach-distance-plot").textContent =
      "The distance scale is unavailable because JPL data could not be loaded.";
    document.getElementById("data-updated").textContent =
      "Data update time: unavailable; no values have been estimated.";
  }
}

start();
