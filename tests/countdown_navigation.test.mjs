import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const app = fs.readFileSync("web/app.js", "utf8").replace(/\nstart\(\);\s*$/, "");
const context = vm.createContext({ Intl, Date, Number, Math });
vm.runInContext(app + "\nglobalThis.__countdownDisplay = countdownDisplay;", context);
const display = (offsetMs) => context.__countdownDisplay(
  new Date(1_000_000 + offsetMs).toISOString(), 1_000_000
);

assert.deepEqual(JSON.parse(JSON.stringify(display(3 * 86400000))), {
  value: "3", caption: "days until closest approach"
});
assert.deepEqual(JSON.parse(JSON.stringify(display(86400000))), {
  value: "1", caption: "day until closest approach"
});
assert.deepEqual(JSON.parse(JSON.stringify(display(23 * 60 * 60 * 1000))), {
  value: "Less than a day", caption: "until closest approach"
});
assert.deepEqual(JSON.parse(JSON.stringify(display(-1))), {
  value: "Passed", caption: "closest approach has passed"
});

const index = fs.readFileSync("web/index.html", "utf8");
assert.match(index, /id="countdown">Calculating<\/span><small id="countdown-caption">time until closest approach<\/small>/);

const navigation = fs.readFileSync("web/navigation.css", "utf8");
assert.match(navigation, /\.site-mark,\.site-mark:visited\{color:/);
assert.match(navigation, /\.nav-tab,\.nav-tab:visited\{color:/);
assert.match(navigation, /\.nav-tab\.active\{background:#171717;color:#fff\}/);
assert.match(navigation, /\.explorer-page \.nav-tab\.active\{color:#fff\}/);
assert.match(navigation, /\.explorer-page \.site-nav\{[^}]*background:#0b1220/);
assert.match(navigation, /\.explorer-page \.site-mark,\.explorer-page \.site-mark:visited,\.explorer-page \.nav-tab,\.explorer-page \.nav-tab:visited\{color:#e6edf7\}/);

const explorer = fs.readFileSync("web/explorer.html", "utf8");
assert.match(explorer, /href="navigation\.css"/);
console.log("Countdown and navigation tests passed.");
