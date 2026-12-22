"""Self-contained comparison of synthetic profiles and cross-sectional data."""

import json


def render(report: dict) -> str:
    """Embed human comparisons and paired errors, omitting raw trajectories."""
    data = {
        "profiles": report["organs"]["profiles"],
        "markers": report["markers"]["markers"],
        "source": report["markers"]["source"],
    }
    if "sensitivity" in report:
        panel = report["sensitivity"]
        data["paired"] = {
            "default": panel["pairs"][0]["mae"],
            "counts": panel["summary"],
            "n": len(panel["pairs"]),
        }
    if not data["profiles"]:
        raise ValueError("Expected at least one organ profile")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return _HTML.replace("__DATA__", payload.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Aging model validation · BioTwinBench</title>
<style>
* { box-sizing:border-box }
body { margin:0; background:#f3f6f5; color:#142e36; font:15px/1.5 system-ui,sans-serif;
       font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
main { max-width:1260px; margin:auto; padding:28px clamp(12px,3vw,40px) }
header,.row { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px }
header { color:#006e66; border-bottom:1px solid #c6d1d0; padding-bottom:12px; font-size:17px }
header small { color:#4c636b; text-transform:uppercase; letter-spacing:.06em; font-size:12px }
h1,h2,p { margin:0 }
h1 { font:normal clamp(34px,4vw,48px)/1.15 Georgia,serif; margin:18px 0 10px; letter-spacing:-.03em }
h2 { font-size:19px; margin-bottom:6px }
p,footer { color:#4c636b; font-size:14px }
.grid { display:grid; grid-template-columns:1.22fr 1fr; gap:16px }
section { background:white; padding:20px; border:1px solid #dce4e3; border-radius:14px;
          margin-top:16px; min-width:0 }
#finding { background:#173940; color:white; padding:14px 20px; margin-top:18px; border-radius:10px }
table { width:100%; border-collapse:collapse; font-size:14px; margin-top:10px }
th,td { text-align:right; padding:9px 6px; font-weight:500 }
thead th { font-size:12px; color:#4c636b }
th:first-child { text-align:left }
tbody tr { border-top:1px solid #e4ebea }
tr.active { background:#e6f6f2 }
td.best { font-weight:750; color:#006e66; text-decoration:underline; text-underline-offset:3px }
button { color:#006e66; background:none; border:0; cursor:pointer; text-align:left; padding:0;
         font:inherit; font-weight:650; min-height:28px }
button:hover { text-decoration:underline }
:focus-visible { outline:3px solid #2777ca; outline-offset:3px }
#plot { width:100%; height:265px; display:block }
#plot text { fill:#4c636b; font-size:11px }
.legend { display:flex; flex-wrap:wrap; gap:8px 16px; font-size:13px }
input { accent-color:#006e66 }
.note,details { margin-top:12px; font-size:13px }
summary { cursor:pointer; color:#006e66; font-weight:650 }
#markers { max-width:900px }
#markers td:last-child { font-weight:650; color:#844b25 }
footer { margin-top:18px }
@media(max-width:990px) {
 .grid { display:flex; flex-direction:column; gap:0 }
}
@media(max-width:540px) {
 section { padding:12px }
 table { font-size:12px }
 th,td { padding:8px 3px }
 thead th { font-size:11px }
 #markers { table-layout:fixed }
 #markers th:last-child { width:26% }
 #markers th:first-child { width:15% }
}
</style>
</head>
<body>
<main>
<header><b>BioTwinBench</b><small>Synthetic aging · Cross-sectional checks</small></header>
<h1>Aging model validation</h1>
<p>How closely does one simulated trajectory follow differences between age groups in human studies?
Each observed point describes a group of people. These data do not track how individuals changed over time.</p>
<noscript>Enable JavaScript to explore the data embedded in this report.</noscript>
<p id="finding"></p>
<div class="grid">
<section>
  <h2 id="title"></h2>
  <p id="index"></p>
  <svg id="plot" role="img"></svg>
  <div class="legend">
    <span>● Observed</span><b style="color:#006e66">━ Simulation</b>
    <label style="color:#844b25"><input id="linear" type="checkbox" checked> Linear</label>
    <label style="color:#58687b"><input id="constant" type="checkbox" checked> Constant</label>
  </div>
  <p id="interpretation" class="note" role="status"></p>
  <p id="paired" class="note" role="status"></p>
  <details>
    <summary>Values by age and source</summary>
    <table aria-label="Normalized values by age">
      <thead><tr><th>Age</th><th>Observed</th><th>Model</th><th>Linear</th><th>Constant</th></tr></thead>
      <tbody id="values"></tbody>
    </table>
    <p id="source" class="note"></p>
  </details>
</section>
<section>
  <h2>Mean absolute error</h2>
  <p>Select a readout to see its curve. The lowest error in each row is underlined. Units are index points.</p>
  <table aria-label="Mean absolute error by readout and reference stratum">
    <thead><tr><th>Readout · Group</th><th>Model</th><th>Linear</th><th>Constant</th></tr></thead>
    <tbody id="scores"></tbody>
  </table>
  <p class="note">Each series equals 100 at its reference age. All other ages count equally.
    The constant stays at 100. The line connects the reference point to the final simulated value
    and extends back to earlier ages.</p>
</section>
</div>
<section>
  <h2>Can age alone explain marker rankings?</h2>
  <p>For each stain, compare the order of organ systems by the ratio of older to middle-aged values.
  Observations measure staining. The model combines transiently and persistently senescent sites.
  A stain cannot establish the duration of senescence.</p>
  <table id="markers" aria-label="Marker pair concordance and curve permutations">
    <thead><tr><th>Stain</th><th>Model</th><th>Age only</th><th>Pooled curve</th><th>Assignments matching or beating model</th></tr></thead>
    <tbody id="orders"></tbody>
  </table>
  <p class="note" id="confounding"></p>
  <p class="note">Percentages show agreement across pairs of systems, with half credit for a predicted tie.
  Observed ties are excluded. The age-only control uses a straight line. The pooled control uses the same
  mean curve from all ten systems. Both keep the donor age bands for each tissue.</p>
  <p class="note">The last column counts every reassignment of model curves to systems, including the original,
  with age bands fixed. These counts are descriptive. Pairs share systems and the samples are small.</p>
  <p class="note" id="citation"></p>
</section>
<footer>Each source group is compared with the same synthetic baseline. Normalization hides absolute differences.
These checks cannot establish a biological mechanism or support individual predictions.</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {profiles,markers,source,paired} = JSON.parse($("data").textContent);
const names = new Map(Object.entries({grip:"Grip strength",filtration:"Kidney filtration",
 pulse_wave_velocity:"Pulse wave velocity",hemoglobin:"Hemoglobin"}));
const age = a => Array.isArray(a) ? a.join("–") : a;
const methods = ["model","linear","constant"];
const choices = [];
const plot = $("plot");
function add(row,tag,text) {
  const node = document.createElement(tag);
  node.textContent = text;
  row.append(node);
  return node;
}
function draw() {
  const {profile:p,stratum:s,title} = choices[selected];
  const width = plot.clientWidth, last = p.ages.length-1;
  const {model,linear,constant} = p.predictions;
  const values = [...model,...linear,...constant,...s.reference];
  const lo = Math.min(...values), span = Math.max(1,Math.max(...values)-lo);
  const x = i => 40+(width-65)*i/last;
  const y = v => 225-202*(v-lo)/span;
  function svg(tag,attrs,text="") {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    node.textContent = text;
    plot.append(node);
  }
  plot.replaceChildren();
  plot.setAttribute("aria-label",title+" indices by age. Exact values in the expandable table below.");
  for(let i=0;i<=4;i++) {
    const v = lo+i*span/4;
    svg("line",{x1:40,x2:width-25,y1:y(v),y2:y(v),stroke:"#dce4e3"});
    svg("text",{x:34,y:y(v)+4,"text-anchor":"end"},v.toFixed(1));
  }
  const stride = Math.max(1,Math.ceil(last*42/(width-65)));
  p.ages.forEach((a,i)=>{
    if (i===last || (i%stride===0 && last-i>=stride*.7))
      svg("text",{x:x(i),y:249,"text-anchor":"middle"},age(a));
  });
  function line(series,color,dash) {
    svg("polyline",{points:series.map((v,i)=>x(i)+","+y(v)).join(" "),stroke:color,
      "stroke-width":dash ? 2 : 3,fill:"none","stroke-dasharray":dash||"none"});
  }
  if ($("constant").checked) line(constant,"#69788c","2 4");
  if ($("linear").checked) line(linear,"#965429","7 4");
  line(model,"#00796e","");
  s.reference.forEach((v,i)=>svg("circle",{cx:x(i),cy:y(v),r:5,fill:"#142e36",stroke:"white","stroke-width":1.5}));
}
let selected = 0;
function pick(i) {
  selected = i;
  const {profile:p,stratum:s,title,key,group} = choices[i];
  choices.forEach(({button},j)=>{
    button.setAttribute("aria-pressed",j===i);
    button.closest("tr").classList.toggle("active",j===i);
  });
  $("title").textContent = title;
  $("index").textContent = "Index 100 at age "+age(p.anchor)+" · "+p.n_scored+" other ages or bands scored";
  $("source").textContent = p.source;
  const gap = s.scores.model.mae-Math.min(s.scores.linear.mae,s.scores.constant.mae);
  const limit = p.levels?.limit ?? (key==="filtration" ? "Body surface area indexing differs between sources." : "");
  $("interpretation").textContent = (gap===0 ? "The model ties the better control." :
    "Model error is "+Math.abs(gap).toFixed(2)+" index points "+(gap>0?"higher":"lower")+" than the better control.")+" "+limit;
  if (paired) {
    const first = paired.default[key][group];
    const better = paired.counts[key][group].lower_mae_counts.legacy;
    $("paired").textContent = "Mean absolute error was "+first.legacy.toFixed(2)+" with the earlier body model and "+
      first.model.toFixed(2)+" with tissue coupling. Coupling reduced error in "+better+" of "+paired.n+
      " paired runs with matching starting reserves. All runs use the same human reference.";
  }
  $("values").replaceChildren();
  p.ages.forEach((a,j)=>{
    const row = $("values").insertRow();
    add(row,"th",age(a)).scope="row";
    for (const curve of [s.reference,...methods.map(m=>p.predictions[m])]) add(row,"td",curve[j].toFixed(2));
  });
  draw();
}
for (const [key,profile] of Object.entries(profiles)) {
  for (const [group,stratum] of Object.entries(profile.strata)) {
    const title = (names.get(key) ?? key)+" · "+group;
    const row = $("scores").insertRow();
    const button = add(add(row,"th",""),"button",title);
    const i = choices.push({key,group,profile,stratum,title,button})-1;
    button.onclick = ()=>{
      pick(i);
      if (plot.getBoundingClientRect().top<0) $("title").scrollIntoView();
    };
    const errors = methods.map(m=>stratum.scores[m].mae);
    for (const e of errors) {
      const cell = add(row,"td",e.toFixed(2));
      if (e===Math.min(...errors)) cell.className="best";
    }
  }
}
const wins = choices.filter(({stratum:{scores:s}})=>s.model.mae<Math.min(s.constant.mae,s.linear.mae));
$("finding").textContent = "The model beats both simple controls in "+wins.length+" of "+choices.length+
  " comparisons.";
for (const [control,other] of [["linear","constant"],["constant","linear"]]) {
  const better = choices.filter(({stratum:{scores:s}})=>s[control].mae<Math.min(s.model.mae,s[other].mae));
  if (better.length) $("finding").textContent += " The "+control+" control is closest for "+
    better.map(c=>c.title.toLowerCase().split(" · ").reverse().join(" ")).join(" and ")+".";
}
let confounded = true;
for (const [marker,m] of Object.entries(markers)) {
  const row = $("orders").insertRow();
  add(row,"th",marker).scope="row";
  for (const key of ["model","age_only","pooled_age_only"])
    add(row,"td",(100*m.scores[key].concordance).toFixed(1)+"%");
  const p = m.label_permutation;
  add(row,"td",p.at_least_observed.toLocaleString("en-US")+" / "+p.permutations.toLocaleString("en-US"));
  if (m.scores.age_only.concordance<m.scores.model.concordance) confounded=false;
}
$("confounding").textContent = confounded ?
  "Age alone matches or exceeds the model for both stains. Different donor ages can create apparent agreement even without tissue-specific information." :
  "Different donor ages can create apparent agreement even without tissue-specific information.";
$("citation").textContent = source.citation+" · "+source.cores_per_tissue_per_age_group+" cores per tissue and age group · "+source.url;
$("linear").onchange = $("constant").onchange = draw;
window.addEventListener("resize",draw);
pick(0);
</script>
</body>
</html>
"""
