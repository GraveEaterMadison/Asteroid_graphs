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

function renderApproaches(rows) {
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

function renderApophis(approach) {
  if (!approach) throw new Error("Apophis approach data is missing");
  if (approach.distance_km === null || approach.distance_km === undefined) {
    throw new Error("Apophis distance is not reported");
  }
  const distance = Number(approach.distance_km);
  if (!Number.isFinite(distance)) throw new Error("Apophis distance is not reported");
  document.getElementById("apophis-distance").textContent = formatNumber(distance) + " km";
  document.getElementById("apophis-distance-detail").textContent =
    formatNumber(approach.distance_lunar, 2) + " lunar distances · " +
    formatNumber(approach.distance_au, 6) + " au";

  const target = new Date(approach.date_utc);
  if (!Number.isFinite(target.getTime())) throw new Error("Apophis UTC approach time is unavailable");
  const days = Math.ceil((target.getTime() - Date.now()) / 86400000);
  document.getElementById("countdown").textContent =
    days > 1 ? formatNumber(days) + " days" : days === 1 ? "Less than a day" :
      days === 0 ? "Less than a day" : "Passed";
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
    document.getElementById("city-direction").textContent = "—";
    document.getElementById("city-altitude").textContent = "Sky position unavailable";
    document.getElementById("city-visibility-note").textContent =
      "Horizons did not return a usable observer ephemeris for this city.";
    return;
  }
  document.getElementById("city-local-time").textContent =
    localDateTime(siteData.apophis.approach.date_utc, city.timezone);
  document.getElementById("city-timezone").textContent = city.name + " · " + city.timezone;
  if (!city.available) {
    document.getElementById("city-direction").textContent = "—";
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
  document.getElementById("sentry-label").textContent =
    summary && summary.label ? summary.label : "Status unavailable";
  document.getElementById("sentry-detail").textContent =
    summary && summary.detail ? summary.detail : "Check the official JPL Sentry record.";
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
  ctx.fillStyle = "#07111f";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#85e0d0";
  ctx.lineWidth = 5;
  ctx.strokeRect(42, 42, 1116, 546);
  ctx.fillStyle = "#85e0d0";
  ctx.font = "bold 30px system-ui";
  ctx.fillText("ASTEROID CLOSE WATCH", 88, 125);
  ctx.fillStyle = "#edf4fb";
  ctx.font = "bold 76px system-ui";
  ctx.fillText("APOPHIS · 2029", 88, 245);
  ctx.font = "42px system-ui";
  ctx.fillText(localDateTime(approach.date_utc), 88, 330);
  ctx.fillText(formatNumber(approach.distance_km) + " km from Earth's centre", 88, 405);
  ctx.fillStyle = "#a7b8c9";
  ctx.font = "26px system-ui";
  ctx.fillText("A predicted safe flyby · NASA/JPL data · " + location.href, 88, 520);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Could not create share image");
  const file = new File([blob], "apophis-2029.png", { type: "image/png" });
  const shareText = "Apophis's predicted 2029 close approach: " +
    localDateTime(approach.date_utc) + ", " + formatNumber(approach.distance_km) +
    " km from Earth's centre. NASA/JPL data: " + location.href;
  if (navigator.canShare && navigator.canShare({ files: [file] }) && navigator.share) {
    await navigator.share({ title: "Apophis 2029", text: shareText, files: [file] });
    status.textContent = "Share sheet opened.";
  } else if (navigator.share) {
    await navigator.share({ title: "Apophis 2029", text: shareText, url: location.href });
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
    document.getElementById("data-error").hidden = false;
    document.getElementById("approach-rows").innerHTML =
      '<tr><td colspan="4" class="empty-state">Verified data is not available right now.</td></tr>';
    document.getElementById("data-updated").textContent =
      "Data update time: unavailable; no values have been estimated.";
  }
}

start();
