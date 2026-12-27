"use strict";
function formatNumber(value, digits = 0) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "not reported";
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(Number(value));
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
    date.textContent = item.date_tdb || "date not reported";
    distance.textContent = item.distance_km == null ? "not reported" : formatNumber(item.distance_km) + " km";
    size.textContent = item.diameter_km == null ? "not reported" : formatNumber(item.diameter_km, 3) + " km";
    row.append(name, date, distance, size);
    body.append(row);
  });
}
function renderApophis(approach) {
  if (!approach) throw new Error("Apophis approach data is missing");
  if (approach.distance_km === null || approach.distance_km === undefined) throw new Error("Apophis distance is not reported");
  const distance = Number(approach.distance_km);
  if (!Number.isFinite(distance)) throw new Error("Apophis distance is not reported");
  document.getElementById("apophis-distance").textContent = formatNumber(distance) + " km";
  document.getElementById("apophis-distance-detail").textContent =
    formatNumber(approach.distance_lunar, 2) + " lunar distances · " +
    formatNumber(approach.distance_au, 6) + " au";
  const match = String(approach.date_tdb || "").match(/^(\d{4})-([A-Za-z]{3})-(\d{1,2})/);
  if (!match) throw new Error("Apophis approach date is unavailable");
  const month = new Date(match[2] + " 1, 2000").getMonth();
  if (!Number.isInteger(month)) throw new Error("Could not parse Apophis approach date");
  const target = new Date(Number(match[1]), month, Number(match[3]));
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const days = Math.round((target.getTime() - today.getTime()) / 86400000);
  document.getElementById("countdown").textContent =
    days > 1 ? formatNumber(days) + " days" : days === 1 ? "1 day" : days === 0 ? "Today" : "Passed";
  document.getElementById("approach-date").textContent =
    Number(match[3]) + " " + match[2] + " " + match[1] + " · date only (JPL time scale: TDB)";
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
async function start() {
  try {
    const response = await fetch("data.json", { cache: "no-store" });
    if (!response.ok) throw new Error("Data request failed: " + response.status);
    const data = await response.json();
    renderApophis(data.apophis && data.apophis.approach);
    renderApproaches(data.next_approaches);
    renderUpdated(data.sources, data.generated_at);
  } catch (error) {
    document.getElementById("data-error").hidden = false;
    document.getElementById("approach-rows").innerHTML =
      '<tr><td colspan="4" class="empty-state">Verified data is not available right now.</td></tr>';
    document.getElementById("data-updated").textContent =
      "Data update time: unavailable; no values have been estimated.";
  }
}
start();
