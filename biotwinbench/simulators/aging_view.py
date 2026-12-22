"""Generate a self-contained, offline explorer for annual cellular aging runs."""

from __future__ import annotations

import json

_TISSUE = (
    "functional",
    "stressed",
    "transient",
    "persistent",
    "vacant",
    "dna_damage",
    "epigenetic_drift",
    "telomere_attrition",
    "mitochondrial_damage",
    "proteotoxic_stress",
    "autophagy",
    "stem_reserve",
    "matrix_damage",
    "sasp",
    "repair_signal",
    "inflammatory_signal",
    "nutrient_stress",
    "immune_workload",
    "replicative_stress",
    "capacity",
)


def _series(rows, keys):
    # Store each field name just once per series. Omit nested transition records.
    return {key: [round(row[key], 8) for row in rows] for key in keys if key in rows[0]}


def render(runs: dict[str, dict], *, selected: str | None = None) -> str:
    """Compare runs on a common annual grid, keeping only the displayed series."""
    if not runs.get("baseline", {}).get("trajectory"):
        raise ValueError("A nonempty baseline trajectory is required")
    if selected is None:
        selected = (
            "impaired_clearance"
            if "impaired_clearance" in runs
            else next((name for name in runs if name != "baseline"), "baseline")
        )
    if not isinstance(selected, str) or selected not in runs:
        raise ValueError("The selected scenario must be present in runs")
    baseline = runs["baseline"]["trajectory"]
    ages = [row["age"] for row in baseline]
    if ages != list(range(ages[0], ages[0] + len(ages))):
        raise ValueError("Expected consecutive annual ages")
    systems = list(baseline[0]["tissues"])
    if not systems:
        raise ValueError("The baseline must include at least one organ system")
    data = {}
    for name, run in runs.items():
        rows = run["trajectory"]
        if [row["age"] for row in rows] != ages:
            raise ValueError(f"{name!r} ages do not match the baseline")
        data[name] = {
            "seed": run.get("seed"),
            "feedback": run.get("feedback", "original"),
            "arm": run.get("arm"),
            "change_age": run.get("change_age"),
            "mechanisms": run.get("mechanisms", {}),
            "injury": run.get("injury"),
            "systemic": _series([r["systemic"] for r in rows], baseline[0]["systemic"]),
            "tissues": {
                s: _series([r["tissues"][s] for r in rows], _TISSUE) for s in systems
            },
            "organs": {
                s: _series([r["organs"][s] for r in rows], baseline[0]["organs"][s])
                for s in systems
            },
        }
    # In a comparison, zero denotes a disabled feedback path. Do not add
    # unmodeled fields to a historical report containing only original runs.
    if any(run["feedback"] != "original" for run in data.values()):
        for run in data.values():
            if run["feedback"] == "original":
                for series in run["tissues"].values():
                    for key in ("immune_workload", "replicative_stress"):
                        series[key] = [0.0] * len(ages)
    # An injury-only reference isolates the mechanism in a combined run.
    reference = (
        "original_baseline"
        if selected == "baseline" and "original_baseline" in data
        else "baseline"
    )
    if (
        selected != "local_injury"
        and data[selected]["injury"]
        and data[selected]["injury"] == data.get("local_injury", {}).get("injury")
    ):
        reference = "local_injury"
    payload = json.dumps(
        {
            "ages": ages,
            "runs": data,
            "selected": selected,
            "initialReference": reference,
        },
        separators=(",", ":"),
        allow_nan=False,
    )
    # The HTML parser recognizes closing script tags even inside JSON strings.
    return _HTML.replace("__DATA__", payload.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Cellular aging · BioTwinBench</title>
<style>
:root { --ink:#142e36; --muted:#50646a; --line:#dce4e3; --teal:#006e66; --base:#82502e }
* { box-sizing:border-box }
body { margin:0; color:var(--ink); background:#f3f6f5; font:15px/1.5 system-ui,sans-serif;
       font-variant-numeric:tabular-nums }
main { max-width:1240px; margin:auto; padding:28px clamp(14px,3vw,40px) }
h1,h2,p { margin:0 }
h1 { font:normal clamp(32px,4.2vw,50px)/1.12 Georgia,serif; letter-spacing:-.035em; margin:16px 0 8px }
h2 { font-size:19px; font-weight:630; letter-spacing:-.02em }
p,footer { font-size:14px; color:var(--muted) }
header,.row { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px }
header { padding-bottom:12px; border-bottom:1px solid #c6d1d0 }
header b { display:flex; align-items:center; gap:8px; color:var(--teal); font-size:17px }
header small,label { font-size:12px; font-weight:650; letter-spacing:.05em; color:var(--muted) }
header small { text-transform:uppercase }
section,.controls { background:white; border:1px solid var(--line); border-radius:14px;
                    padding:20px 22px; min-width:0 }
.controls { display:grid; grid-template-columns:1fr 1fr .95fr 1.15fr; gap:12px 24px; margin:22px 0 16px;
            background:#173940; color:white; border:0 }
.controls label { color:#dfefec; display:block; margin-bottom:5px }
select { width:100%; max-width:100%; font:inherit; font-size:14px; color:var(--ink); padding:8px 10px;
         border-radius:7px; border:1px solid #bbc9c9; background:white; min-height:40px }
.controls > div { min-width:0 }
.age { display:grid; grid-template-columns:auto 1fr auto; align-items:center; gap:10px; height:40px;
       font-size:13px; color:#daece9 }
input { width:100%; margin:0; accent-color:#66ddc4; min-width:0; cursor:pointer }
output { color:#82e9ce; font-size:16px; line-height:1; padding-left:5px }
#assumption { grid-column:1/-1; color:#e4f3f1; font-size:14px }
.grid { display:grid; grid-template-columns:1.4fr 1fr; align-items:start; gap:16px }
.column { display:grid; gap:16px; min-width:0 }
#metric { width:auto; max-width:100%; background:#f5f8f8 }
#summary { display:flex; flex-wrap:wrap; gap:8px 24px; margin:14px 0 6px; color:var(--muted); font-size:13px }
#summary strong { display:block; color:var(--ink); font-weight:550; font-size:21px; line-height:1.4 }
#summary div:first-child strong { color:var(--teal) }
#summary div:first-child:before,#summary div:nth-child(2):before { content:""; display:inline-block;
    width:18px; margin:0 6px 3px 0; border-top:3px solid var(--teal) }
#summary div:nth-child(2):before { border-top:2px dashed var(--base) }
#chart { display:block; width:100%; height:234px; cursor:crosshair; overflow:visible; color:var(--muted) }
#chart text { fill:currentColor; font-size:12px }
#stack { display:flex; overflow:hidden; border-radius:6px; height:24px; margin:20px 0 12px;
         background:#f1f5f5 }
table { border-collapse:collapse; width:100%; margin-top:12px; font-size:14px }
th,td { padding:8px 0 8px 10px; text-align:right; font-weight:500 }
th:first-child { padding-left:0; text-align:left; overflow-wrap:anywhere }
td { white-space:nowrap }
thead th { color:var(--muted); font-size:12px }
tbody tr { border-top:1px solid #e7ecec }
td:first-of-type { color:var(--teal); font-weight:650 }
td:nth-of-type(2) { color:var(--muted) }
.dot { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:7px }
.note { margin-top:10px; font-size:13px }
#systems { display:grid; gap:2px; margin-top:12px }
button { display:grid; grid-template-columns:minmax(9em,1.8fr) 1fr 3.5em; gap:10px; align-items:center;
         border:0; background:transparent; border-radius:5px; padding:9px; cursor:pointer;
         font:inherit; font-size:14px; text-align:left; color:var(--ink) }
button:hover { background:#f2f6f6 }
button[aria-pressed=true] { background:#dcf3ed; font-weight:650; color:#005a53 }
button span:last-child { text-align:right }
.track { position:relative; background:#e3ebea; height:8px; border-radius:4px }
.track i { display:block; height:100%; border-radius:4px; background:#299789 }
.track b { position:absolute; width:2px; top:-3px; height:14px; background:var(--base) }
:focus-visible { outline:3px solid #2280dc; outline-offset:3px }
footer { border-top:1px solid #c6d1d0; margin-top:20px; padding-top:14px }
@media(max-width:960px) {
  .grid { grid-template-columns:1.1fr 1fr }
  section,.controls { padding:16px }
  table { font-size:13px }
  .controls { grid-template-columns:1fr 1fr }
}
@media(max-width:790px) {
  .grid { grid-template-columns:1fr }
  .column { display:contents }
  #composition { order:1 }
  #overview { order:2 }
  #body { order:3 }
  #mechanisms { order:4 }
  #physiology { order:5 }
}
@media(max-width:480px) {
  .controls { grid-template-columns:1fr }
  section { padding:14px 12px }
  th,td { padding-left:5px }
  #summary { gap:6px 14px }
  #summary strong { font-size:18px }
  #metric { width:100% }
  button { font-size:13px; gap:6px }
}
</style>
</head>
<body>
<main>
<header>
<b><svg width="28" height="28" viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="2"
        aria-hidden="true">
  <circle cx="10" cy="11" r="8"/><circle cx="18" cy="17" r="8"/>
  <circle cx="8" cy="10" r="1.4"/><circle cx="20" cy="18" r="1.4"/>
</svg>BioTwinBench</b>
<small>Synthetic model · Research only</small>
</header>
<h1>Cellular aging across organ systems</h1>
<p>Explore how changes in cell states, tissue damage and organ function interact under qualitative model assumptions.</p>
<noscript>Enable JavaScript to explore the annual trajectories stored in this file.</noscript>
<div class="controls">
  <div><label for="scenario">Selected scenario</label><select id="scenario"></select></div>
  <div><label for="reference">Reference scenario</label><select id="reference"></select></div>
  <div><label for="organ">Organ system</label><select id="organ"></select></div>
  <div>
    <label for="age">Model age <output id="year" for="age"></output></label>
    <div class="age"><span id="start"></span><input type="range" id="age" step="1"><span id="end"></span></div>
  </div>
  <p id="assumption" aria-live="polite"></p>
</div>
<div class="grid">
  <div class="column">
    <section>
      <div class="row">
        <h2>Trajectory</h2>
        <select id="metric" aria-label="Trajectory measure"></select>
      </div>
      <div id="summary" role="status"></div>
      <svg id="chart" role="img"></svg>
      <p class="note">Select a point on the chart or move the age slider to inspect a year.</p>
    </section>
    <section id="overview">
      <h2>Organ reserve</h2>
      <p>Select a system to explore it. Brown ticks mark reference reserve.</p>
      <div id="systems"></div>
    </section>
    <section id="body"><h2>Whole-body signals</h2>
      <p>Mean fractions summarize cell states across tissues.</p>
      <table aria-label="Whole-body signals"></table>
    </section>
  </div>
  <div class="column">
    <section id="composition">
      <h2>Cell states</h2><p id="focus"></p>
      <div id="stack" aria-hidden="true"></div>
      <table aria-label="Cell states"></table>
      <p class="note">Shares include vacant sites. Δ is selected minus reference. Differences in shares use percentage points (pp).</p>
    </section>
    <section id="mechanisms"><h2>Tissue mechanisms</h2>
      <p>Local indices on a scale of 0 to 1.</p>
      <table aria-label="Tissue mechanisms"></table>
      <p class="note">SASP is the senescence-associated secretory phenotype. Its signal can change independently of the fraction of senescent cells.</p>
    </section>
    <section id="physiology"><h2>Organ physiology</h2>
      <p>Simulated outputs in model units unless specified.</p>
      <table aria-label="Organ physiology"></table>
    </section>
  </div>
</div>
<footer>
  <p id="source"></p>
  These synthetic trajectories illustrate hypotheses. They do not support patient or population forecasts,
  life expectancy estimates, dosing decisions or claims about treatment efficacy.
</footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {ages, runs, selected, initialReference} = JSON.parse($("data").textContent);
const systems = Object.keys(runs.baseline.organs);
const reference = $("reference");
const comparison = () => runs[reference.value];
const scenario = $("scenario"), organ = $("organ"), age = $("age"), metric = $("metric");
const states = {functional:"#00796e",stressed:"#df9c2d",transient:"#776ab5",persistent:"#c34e42",vacant:"#b2bfc5"};
const shares = new Set([...Object.keys(states),"mean_persistent","mean_transient","mean_vacant"]);
const labels = new Map(Object.entries({
  faster_clearance_limited_renewal:"Faster clearance, limited renewal",
  no_circulating_sasp:"No circulating SASP", no_bystander:"No bystander stress",
  no_transient_support:"No transient repair support", mean_transient:"Mean transient senescence",
  nad_deficit:"NAD deficit", gut_spillover:"Gut spillover", neuro_brain:"Brain", immune_hematopoietic:"Immune & blood", metabolic_hepatic:"Metabolism & liver",
  gi_microbiome:"Gut & microbiome", integumentary_sensory:"Skin & sensory",
  reproductive_germline:"Reproductive & germline",
  transient:"Transient senescence", persistent:"Persistent senescence", vacant:"Vacant sites",
  dna_damage:"DNA damage", sasp:"SASP signal", stem_reserve:"Stem cell reserve",
  capacity:"Tissue capacity", reserve:"Organ reserve", mean_persistent:"Mean persistent senescence",
  mean_vacant:"Mean vacant sites", map_mmhg:"Mean arterial pressure", co_l_min:"Cardiac output",
  pwv_m_s:"Pulse wave velocity", lv_stiffness:"Left ventricular stiffness",
  cbf_ml_100g_min:"Cerebral blood flow", bbb_integrity:"Blood–brain barrier integrity",
  hsc_reserve:"Blood stem cell reserve", thymic_t_output:"Thymic T cell output",
  chip_vaf:"CHIP variant allele fraction", hb_g_dl:"Hemoglobin", platelet_k_ul:"Platelets",
  insulin_sens:"Insulin sensitivity", lsec_integrity:"Liver sinusoidal endothelial integrity",
  egfr_ml_min:"Estimated filtration rate", raas_tone:"RAAS tone", epo_output:"Erythropoietin output",
  aec2_telo_reserve:"Alveolar type II telomere reserve", dlco_frac:"Diffusing capacity fraction",
  pao2_mmhg:"Arterial oxygen pressure", lean_mass_kg:"Lean mass",
  myofiber_cox_intact:"COX-intact muscle fibers", bone_bmd_z:"Bone density Z score",
  grip_strength_kg:"Grip strength", portal_lps_load:"Portal LPS load",
  retinal_rpe_reserve:"Retinal pigment epithelium reserve", follicle_or_germline_reserve:"Germline reserve"
}));
const units = new Map(Object.entries({
  map_mmhg:"mmHg", co_l_min:"L/min", pwv_m_s:"m/s", cbf_ml_100g_min:"mL/100 g/min",
  hb_g_dl:"g/dL", platelet_k_ul:"10³/µL", egfr_ml_min:"mL/min", pao2_mmhg:"mmHg",
  lean_mass_kg:"kg", grip_strength_kg:"kg"
}));
const targets = new Map(Object.entries({
  clearance:"immune clearance of senescent cells",
  repair:"recovery from stress and repair of DNA, epigenetic and matrix damage",
  regeneration:"vacancy replacement and stem cell renewal",
  autophagy:"recovery of autophagy",
  secretion:"local SASP production",
  bystander:"stress in functional cells induced by inflammation",
  circulation:"the contribution of tissue SASP to systemic inflammation",
  transient_support:"the effect of transient senescence on vacancy replacement"
}));
const changes = r => Object.entries(r.mechanisms).filter(([,factor])=>factor!==1);
function describe(name) {
  const r = runs[name];
  const notes = [];
  if (r.feedback==="combined") notes.push("Immune workload and replicative stress act from age 20.");
  if (r.feedback==="immune") notes.push("Immune workload acts from age 20. Replicative stress is disabled and shown as zero.");
  if (r.feedback==="replication") notes.push("Replicative stress acts from age 20. Immune workload is disabled and shown as zero.");
  if (r.feedback==="original" && runs.original_baseline) notes.push("Both experimental feedback paths are disabled and shown as zero.");
  if (changes(r).length) {
    const start = r.change_age;
    const timing = start==null ? "" : (Number(age.value)<start ? "Starts at age " : "Active since age ")+start+" · ";
    notes.push(timing+"Model multipliers · "+changes(r).map(([key,factor])=>factor+"× "+(targets.get(key) ?? label(key))).join(", ")+".");
  }
  if (r.injury) {
    const {organ,age,fraction} = r.injury;
    notes.push(label(organ)+" injury at age "+age+" · "+(100*fraction).toFixed(1)+
      "% of functional sites shift to stress or vacancy.");
  }
  if (notes.length) return notes.join(" ");
  return assumptions.get(name) ?? "Model run with custom settings.";
}
const assumptions = new Map(Object.entries({
  baseline:"The model uses its default assumptions.",
  impaired_clearance:"The model reduces immune clearance of senescent cells.",
  impaired_repair:"The model reduces the capacity for repair.",
  reduced_secretory_signaling:"The model weakens secretory signaling from senescent cells."
}));
const label = k => labels.get(k) ?? (k.charAt(0).toUpperCase() + k.slice(1).replaceAll("_"," "));
const display = k => label(k) + (units.has(k) ? " (" + units.get(k) + ")" : "");
const current = () => runs[scenario.value];
const index = () => Number(age.value) - ages[0];
const groups = r => ({tissues:r.tissues[organ.value], organs:r.organs[organ.value], systemic:r.systemic});
const series = r => {
  const [group,key] = metric.value.split("/");
  return groups(r)[group][key];
};
function value(key, n, change=false) {
  const places = shares.has(key) || units.has(key) ? 2 : 3;
  const x = (shares.has(key) ? 100*n : n).toFixed(places);
  const suffix = shares.has(key) ? (change ? " pp" : "%") : "";
  return (change && Number(x)>0 ? "+" : "") + (Number(x)===0 ? Math.abs(x).toFixed(places) : x) + suffix;
}
function add(parent, tag, text="") {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function table(id, title, keys, selected, reference) {
  const target = document.querySelector("#"+id+" table");
  target.replaceChildren();
  const header = target.createTHead().insertRow();
  for (const name of [title,"Selected","Reference","Δ"]) add(header,"th",name).scope="col";
  const body = target.createTBody();
  for (const key of keys) {
    const row = body.insertRow(), field = add(row,"th",display(key));
    field.scope = "row";
    if (shares.has(key) && states[key]) {
      const dot = document.createElement("span");
      dot.className = "dot";
      dot.style.background = states[key];
      field.prepend(dot);
    }
    const a = selected[key][index()], b = reference[key][index()];
    add(row,"td",value(key,a));
    add(row,"td",value(key,b));
    add(row,"td",value(key,a-b,true));
  }
}

const chart = $("chart");
const left = 58, right = 18;
function drawChart() {
  const a = series(current()), b = series(comparison()), key = metric.value.split("/")[1];
  const width = chart.clientWidth, end = ages.length-1, i = index();
  const lower = Math.min(...a,...b), upper = Math.max(...a,...b);
  const span = Math.max(upper-lower, Math.abs(upper)*.02, .005);
  const lo = lower>=0 ? Math.max(0, lower-.1*span) : lower-.1*span;
  const hi = Math.max(upper+.1*span, lo+span);
  const x = j => left + (width-left-right)*(end ? j/end : .5);
  const y = n => 200-181*(n-lo)/(hi-lo);
  const axis = n => (shares.has(key) ? 100*n : n).toFixed(
    shares.has(key) ? (span>=.01 ? 1 : 2) : (span>=1 ? 1 : 3)) + (shares.has(key) ? "%" : "");
  const svg = (tag,attrs,text="") => {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    node.textContent = text;
    chart.append(node);
  };
  chart.replaceChildren();
  chart.setAttribute("aria-label",display(key)+" by model age, "+ages[0]+" to "+ages[end]+
    ". At age "+age.value+", "+value(key,a[i])+" selected, "+value(key,b[i])+" reference.");
  for (let j=0; j<=4; j++) {
    const n = lo+(hi-lo)*j/4;
    svg("line",{x1:left,x2:width-right,y1:y(n),y2:y(n),stroke:"#dde6e5"});
    svg("text",{x:left-10,y:y(n)+4,"text-anchor":"end"},axis(n));
  }
  const interval = [1,2,5,10,20,25,50,100].find(n=>n*(width-left-right)>=end*58) ?? end;
  const ticks = [0];
  for (let j=interval; j<=end-interval*.7; j+=interval) ticks.push(j);
  if (end) ticks.push(end);
  for (const at of ticks) {
    svg("text",{x:x(at),y:223,"text-anchor":"middle"},ages[at]);
  }
  const events = new Map();
  for (const run of [current(),comparison()]) {
    if (changes(run).length) events.set(run.change_age,"Change");
  }
  for (const run of [current(),comparison()]) {
    if (run.injury) {
      const year = run.injury.age;
      events.set(year,events.get(year)?.startsWith("Change") ? "Change + injury" : "Injury");
    }
  }
  let textY = 12;
  for (const [year,name] of events) {
    const j = ages.indexOf(year);
    if (j<0) continue;
    svg("line",{x1:x(j),x2:x(j),y1:17,y2:200,stroke:"#b6403b","stroke-dasharray":"3 4"});
    svg("text",{x:x(j),y:textY,"text-anchor":x(j)>width/2 ? "end" : "start"},name+" · "+year);
    textY += 15;
  }
  svg("line",{x1:x(i),x2:x(i),y1:17,y2:200,stroke:"#668387"});
  for (const [s,color,dash] of [[a,"#006e66",""],[b,"#82502e","6 5"]]) {
    if (dash && current()===comparison()) continue;
    svg("polyline",{points:s.map((v,j)=>x(j)+","+y(v)).join(" "),fill:"none",
      stroke:color,"stroke-width":dash ? 2 : 3,"stroke-dasharray":dash||"none"});
    svg("circle",{cx:x(i),cy:y(s[i]),r:4.5,fill:color,stroke:"white","stroke-width":1.5});
  }
}
function trajectory() {
  const a = series(current())[index()], b = series(comparison())[index()];
  const key = metric.value.split("/")[1];
  $("summary").replaceChildren();
  for (const [title,n,change] of [["Selected",a,false],["Reference",b,false],["Difference",a-b,true]]) {
    add(add($("summary"),"div",title),"strong",value(key,n,change));
  }
  drawChart();
}
function update() {
  const r = current(), a = groups(r), b = groups(comparison());
  $("year").value = age.value;
  const assumptions = $("assumption");
  assumptions.replaceChildren();
  for (const [role,name] of [["Selected",scenario.value],["Reference",reference.value]]) {
    const line = add(assumptions,"span");
    line.style.display = "block";
    add(line,"b",role+" · "+label(name)+" — ");
    line.append(describe(name));
  }
  $("source").textContent = [scenario.value,reference.value].map(name => {
    const run = runs[name];
    return [label(name),run.seed!=null ? "Seed "+run.seed : "",run.arm ? label(run.arm)+" arm" : "",
            run.feedback!=="original" ? label(run.feedback)+" feedback" : ""]
      .filter(Boolean).join(" · ");
  }).join(" vs. ")+ " · "+ages.length+" annual observations · "+systems.length+" organ systems";
  $("focus").textContent = label(organ.value)+" · Age "+age.value;
  $("stack").replaceChildren();
  for (const [key,color] of Object.entries(states)) {
    const bar = add($("stack"),"span");
    bar.style.width = 100*a.tissues[key][index()]+"%";
    bar.style.background = color;
  }
  table("composition","State",Object.keys(states),a.tissues,b.tissues);
  table("mechanisms","Index",Object.keys(a.tissues).filter(k=>!shares.has(k)),a.tissues,b.tissues);
  table("physiology","Output",Object.keys(a.organs),a.organs,b.organs);
  table("body","Measure",Object.keys(a.systemic),a.systemic,b.systemic);
  for (const button of $("systems").children) {
    const system = button.value;
    const reserve = r.organs[system].reserve[index()];
    const ref = comparison().organs[system].reserve[index()];
    button.setAttribute("aria-pressed",system===organ.value);
    button.setAttribute("aria-label",label(system)+", reserve "+reserve.toFixed(3)+", reference "+ref.toFixed(3));
    button.querySelector("i").style.width = 100*reserve+"%";
    button.querySelector("b").style.left = 100*ref+"%";
    button.lastChild.textContent = reserve.toFixed(3);
  }
  trajectory();
}
function changeOrgan() {
  const previous = metric.value;
  metric.replaceChildren();
  const fields = groups(current());
  for (const [group,name] of [["tissues","Local tissue"],["organs","Organ physiology"],["systemic","Whole body"]]) {
    const options = add(metric,"optgroup");
    options.label = name;
    for (const key of Object.keys(fields[group])) options.append(new Option(display(key),group+"/"+key));
  }
  metric.value = previous;
  if (!metric.value) metric.value = current().injury ? "tissues/functional" : "tissues/persistent";
  update();
}
function changeScenario() {
  const r = current(), injury = r.injury;
  if (injury) {
    organ.value = injury.organ;
    age.value = injury.age;
    metric.value = "tissues/functional";
  }
  changeOrgan();
}
for (const name of Object.keys(runs)) {
  scenario.add(new Option(label(name),name));
  reference.add(new Option(label(name),name));
}
scenario.value = selected;
reference.value = initialReference;
for (const s of systems) {
  organ.add(new Option(label(s),s));
  const button = add($("systems"),"button");
  button.value = s;
  add(button,"span",label(s));
  const track = add(button,"span");
  track.className="track";
  add(track,"i");
  add(track,"b");
  add(button,"span");
  button.onclick = () => {
    organ.value = s;
    changeOrgan();
    metric.focus();
  };
}
$("start").textContent = age.min = ages[0];
$("end").textContent = age.max = ages[ages.length-1];
age.value = Math.min(70,Number(age.max));
age.oninput = update;
scenario.onchange = changeScenario;
reference.onchange = update;
organ.onchange = changeOrgan;
metric.onchange = trajectory;
chart.onclick = e => {
  const f = (e.clientX-chart.getBoundingClientRect().left-left)/(chart.clientWidth-left-right);
  age.value = ages[0]+Math.round(f*(ages.length-1));
  update();
};
window.addEventListener("resize",drawChart);
changeScenario();
</script>
</body>
</html>
"""
