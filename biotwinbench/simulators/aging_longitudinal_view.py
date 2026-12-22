"""Offline comparison of repeated human measurements with simulated recovery."""

import json
from urllib.parse import urlsplit

from ..grader import _is_finite_number

_BRANCHES = ("original", "combined")
_METHODS = (*_BRANCHES, "flat", "full", "exponential")
_FLOWS = ("change_pp", "arrest_pp", "removal_pp", "replacement_pp")


def _source(url):
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError("Expected an HTTP or HTTPS study link")
    return url


def _number(value):
    if not _is_finite_number(value):
        raise ValueError("Expected a finite measurement or prediction")
    return value


def _day(point):
    day = point["day"]
    if type(day) is not int or day < 0:
        raise ValueError("Expected a nonnegative integer day")
    return day


def _series(series):
    row = {
        key: series[key]
        for key in ("id", "label", "study", "tissue", "age", "sample", "deficit")
    }
    if not 0 < _number(row["deficit"]) <= 1:
        raise ValueError("Expected a positive fractional deficit at most one")
    if row["tissue"] not in ("muscle", "liver"):
        raise ValueError("Expected a muscle or liver recovery series")
    points = []
    for visit in series["points"]:
        if type(visit["anchor"]) is not bool:
            raise ValueError("Expected a boolean anchor flag")
        point = {
            "day": _day(visit),
            "anchor": visit["anchor"],
            "observed": _number(visit["observed"]),
            "predictions": {k: _number(visit["predictions"][k]) for k in _METHODS},
            "sensitivity": {k: _number(visit["sensitivity"][k]) for k in _BRANCHES},
        }
        if "visit_mean_observed" in visit:
            point["visit_mean_observed"] = _number(visit["visit_mean_observed"])
        points.append(point)
    if not points or len({p["day"] for p in points}) != len(points):
        raise ValueError("Expected at least one visit with distinct days")
    return dict(row, source=_source(series["source"]), points=points)


def _comparison(result):
    row = {
        key: result[key]
        for key in ("feedback", "timing", "loss", "observed", "predicted")
    }
    if (
        row["feedback"] not in _BRANCHES
        or row["timing"] not in ("onset", "end")
        or row["loss"] not in ("measured", "equal")
        or row["observed"] not in ("higher", "lower", "tie")
        or row["predicted"] not in ("higher", "lower", "tie")
    ):
        raise ValueError("Unknown senescence comparison")
    for group in ("young", "older"):
        row[group] = {key: _number(result[group][key]) for key in _FLOWS}
    for key in ("older_minus_young_pp", "uninjured_older_minus_young_pp"):
        row[key] = _number(result[key])
    return dict(row, day=_day(result))


def render(report: dict) -> str:
    """Embed just the group comparisons, visit summaries and source references."""
    if not report["series"] or not report["senescence"]:
        raise ValueError("Expected recovery series and senescence comparisons")
    data = {
        "scope": report["scope"],
        "series": [_series(series) for series in report["series"]],
        "senescence": [_comparison(row) for row in report["senescence"]],
        "evidence": [
            {
                "study": row["study"],
                "finding": row["finding"],
                "limit": row["limit"],
                "source": _source(row["source"]),
            }
            for row in report["evidence"]
        ],
    }
    if "supplement" in report:
        data["supplement"] = _source(report["supplement"])
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return _HTML.replace("__DATA__", payload.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Recovery over time · BioTwinBench</title>
<style>
* { box-sizing:border-box }
[hidden] { display:none !important }
:root { --ink:#153038; --muted:#475f65; --rule:#d5e1df; --teal:#006e63; --purple:#6a4c95; --rust:#994616 }
body { margin:0; color:var(--ink); background:#f3f6f5; font:15px/1.5 system-ui,sans-serif;
       font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
main { max-width:1200px; margin:auto; padding:24px clamp(10px,3vw,36px) }
header,.controls,.legend { display:flex; align-items:center; flex-wrap:wrap; gap:12px 22px }
header { justify-content:space-between; color:var(--teal); font-size:17px;
         border-bottom:1px solid #bfcfcd; padding-bottom:12px }
header small,.tag { color:var(--muted); text-transform:uppercase; font-size:12px;
                    font-weight:650; letter-spacing:.07em }
h1,h2,h3,p { margin:0 }
h1 { font:normal clamp(32px,4vw,46px)/1.16 Georgia,serif; letter-spacing:-.035em; margin:20px 0 9px }
h2 { font-size:20px; letter-spacing:-.02em }
h3 { font-size:16px }
p,footer { color:var(--muted); font-size:14px }
p { margin-top:6px }
#scope { font-size:16px; max-width:96ch }
.tag { display:block; margin:24px 0 8px }
section { background:white; padding:20px; border:1px solid var(--rule); border-radius:14px; min-width:0 }
.controls { margin-top:14px }
label { display:flex; align-items:center; gap:8px; font-weight:600; max-width:100%; cursor:pointer }
select { min-width:0; cursor:pointer; font:inherit; color:var(--teal); background:white; border-radius:7px;
         border:1px solid #99b2b0; padding:8px }
a { color:var(--teal); font-weight:650; text-underline-offset:3px }
:focus-visible { outline:3px solid #266dc5; outline-offset:3px }
#sample,#window { padding:11px 14px; border-radius:8px; margin:14px 0;
                  background:#e9f5f1; color:var(--ink); font-size:15px }
.grid { display:grid; grid-template-columns:1.3fr 1fr; gap:24px }
.grid>div { min-width:0 }
.legend { gap:5px 14px; margin-top:8px; font-size:13px; font-weight:650 }
.legend span { display:inline-flex; align-items:center; gap:6px }
.legend i { width:10px; height:10px; background:currentColor }
.legend i.round { border-radius:50% }
.legend i.diamond { transform:rotate(45deg); width:9px; height:9px }
.legend i.ring { border:2px solid; border-radius:50%; background:white }
.original { color:var(--purple) }
.combined { color:var(--teal) }
.exponential { color:var(--rust) }
svg { display:block; width:100% }
svg text { fill:var(--muted); font-size:12px }
svg .day { fill:var(--ink); font-weight:650 }
.scroll { overflow-x:auto; margin-top:8px }
table { width:100%; border-collapse:collapse; font-size:14px }
th,td { text-align:right; padding:8px; font-weight:500; overflow-wrap:normal }
td { white-space:nowrap }
th:first-child { text-align:left }
thead th { color:var(--muted); font-size:12px; font-weight:650 }
tbody tr { border-top:1px solid #e4ebea }
tbody th,#visits td:first-of-type { font-weight:650 }
#visits { margin-top:16px }
#flows th { text-align:left }
#flows .pair { border-top:2px solid var(--rule) }
#window { background:#fff3e5; color:#633712 }
#directions { margin-bottom:16px }
.note,footer { font-size:13px; margin-top:14px }
article { display:grid; grid-template-columns:1fr 2fr 2fr; gap:16px;
          border-top:1px solid var(--rule); padding-top:14px; margin-top:14px }
article p { margin:0 }
@media(max-width:900px) {
 .grid,article { display:block }
 .grid>div+div { margin-top:16px }
 article p { margin-top:6px }
}
@media(max-width:550px) {
 section { padding:13px }
 label { display:block; width:100%; font-size:14px }
 select { display:block; width:100%; margin-top:4px }
 th,td { padding:7px 5px; font-size:12px }
 thead th { font-size:11px }
 .legend { font-size:12px }
}
@media print {
 body { background:white }
 .grid { display:block }
 .scroll { overflow:visible }
 table,article,svg { break-inside:avoid }
}
</style>
</head>
<body>
<main>
<header><b>BioTwinBench</b><small>Whole-body aging · Repeated measurements</small></header>
<h1>How closely does the model track recovery?</h1>
<p id="scope"></p>
<noscript>Enable JavaScript to explore the data embedded in this offline report.</noscript>
<span class="tag">01 · Muscle and liver</span>
<section>
<h2>Recovery after tissue loss</h2>
<p>Each visit shows the percentage of the initial gap closed. Zero means no recovery and 100% means a return
to baseline. Negative values show further loss. Values above 100% exceed baseline.</p>
<div class="controls">
  <label id="pick">Series <select id="series"></select></label>
  <label><span id="assignment">Initial loss</span> <select id="allocation">
    <option value="primary"></option><option value="swap"></option>
  </select></label>
  <label id="measureLabel">Observation <select id="measure">
    <option value="primary">Reported changes</option><option value="means">Visit means</option>
  </select></label>
</div>
<p id="sample" role="status"></p>
<div class="grid">
  <div>
    <h3>Gap closed by recovery day</h3>
    <div class="legend">
      <span><i class="round"></i>Observed</span><span class="original"><i></i>Original</span>
      <span class="combined"><i class="diamond"></i>Combined</span>
      <span class="exponential"><i class="ring"></i>Exponential</span>
    </div>
    <svg id="plot" role="img"></svg>
  </div>
  <div>
    <h3>Mean absolute error</h3>
    <p id="scored"></p>
    <table aria-label="Mean absolute error in percentage points">
      <thead><tr><th scope="col">Method</th><th scope="col">Gap</th><th scope="col">Baseline</th></tr></thead>
      <tbody id="errors"></tbody>
    </table>
    <p class="note">Both columns use percentage points. Baseline error equals gap error multiplied
    by the initial loss as a fraction of baseline.</p>
  </div>
</div>
<div class="scroll" tabindex="0" role="region" aria-label="Recovery visits">
  <table id="visits" aria-label="Percentage of initial gap closed at each visit">
    <thead><tr><th scope="col">Recovery day</th><th scope="col">Observed</th><th scope="col">Original</th>
      <th scope="col">Combined</th><th scope="col">Exponential</th><th scope="col">No recovery</th>
      <th scope="col">Full recovery</th></tr></thead>
    <tbody id="values"></tbody>
  </table>
</div>
<p class="note" id="anchor"></p>
<p id="alternate" hidden>Visit means change only the observed recovery percentages.
Model inputs and the conversion to baseline error still use the reported initial loss.</p>
<p>Repeated visits in the same group are dependent. Small initial losses can magnify differences on the gap scale.</p>
<p>Both simulations compare functional sites with an uninjured peer.
The combined model adds feedback from immune workload and replicative stress to the original model.</p>
<p>Volume and fibre area serve as proxies for functional sites. The model does not simulate the procedure,
rehabilitation or additional treatments. Differences between groups cannot establish treatment effects.</p>
</section>
<span class="tag">02 · Muscle senescence</span>
<section>
<h2>Did the older group show a larger change?</h2>
<p>Skiles et al. measured SA-β-Gal staining density in muscle. We compare the direction of the age difference
in marker change with the direction for simulated arrested sites, combining transient and persistent states.
The two measures have different units.</p>
<div class="controls">
  <label>Challenge timing <select id="timing">
    <option value="onset">Start of disuse</option><option value="end">End of disuse</option>
  </select></label>
  <label>Challenge size <select id="loss">
    <option value="measured">Type I fibre loss by group</option><option value="equal">10% in both groups</option>
  </select></label>
</div>
<p id="window" role="status"></p>
<h3>Direction of the age difference</h3>
<p>Higher and lower compare the older group’s change with the younger group’s change.
Numbers in parentheses show older minus younger net change per 100 simulated sites.
Uninjured peers age over the same interval.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Direction comparisons">
  <table id="directions" aria-label="Older versus younger changes">
    <thead><tr><th scope="col">Recovery day</th><th scope="col">Feedback</th>
      <th scope="col">Human marker</th><th scope="col">Challenged model</th>
      <th scope="col">Uninjured model</th></tr></thead>
    <tbody id="signs"></tbody>
  </table>
</div>
<h3>Simulated events per 100 sites</h3>
<p>Each row covers 14 days of disuse plus the indicated recovery days.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Age comparisons and model site counts">
  <table id="flows" aria-label="Cumulative simulated flows per 100 sites">
    <thead><tr><th scope="col">Recovery day</th><th scope="col">Feedback</th>
      <th scope="col">Group</th>
      <th scope="col">New arrests</th><th scope="col">Removals</th>
      <th scope="col">Net change</th><th scope="col">Replacements</th></tr></thead>
  </table>
</div>
<p class="note">Net change in arrested sites equals new arrests minus removals before rounding.
Replacements are counted separately. Marker changes alone cannot identify a human clearance rate.
The model does not distinguish macrophage subtypes.</p>
</section>
<span class="tag">03 · Human observations</span>
<section id="context">
<h2>Evidence by study</h2>
<p>Each study retains its own tissue, marker and measurement scale. These results are presented separately.</p>
</section>
<footer>Published group summaries · Retrospective comparison with fixed model rates.
The results cannot predict individual recovery or guide treatment. Source links require an internet connection.</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {scope,series,senescence,evidence,supplement} = JSON.parse($("data").textContent);
const labels = {original:"Original",combined:"Combined",exponential:"Exponential",flat:"No recovery",full:"Full recovery"};
const methods = Object.keys(labels);
const seriesMenu = $("series"), plot = $("plot");
function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function link(parent, data) {
  const source = add(parent,"a",data.study);
  source.href = data.source;
  source.target = "_blank";
  source.rel = "noopener noreferrer";
}
function draw(points) {
  const width = plot.clientWidth, height = 50+points.length*78;
  const values = points.flatMap(p=>[p.observed,p.original,p.combined,p.exponential]);
  const low = Math.min(0,...values), high = Math.max(100,...values);
  const span = high-low;
  const scale = 10**Math.floor(Math.log10(span/4));
  const step = scale*[1,2,2.5,5,10].find(n=>n*scale>=span/4);
  const first = Math.floor(low/step), last = Math.ceil(high/step);
  const x = v=>75+(width-105)*(v/step-first)/(last-first);
  plot.replaceChildren();
  plot.setAttribute("height",height);
  plot.setAttribute("aria-label","Gap closed by visit for "+series[seriesMenu.value].label+
    ". Observed and predicted values follow in the recovery table.");
  function svg(tag, attrs, text="") {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
    node.textContent = text;
    plot.append(node);
  }
  for (let i=first;i<=last;i++) {
    const v = i*step;
    svg("line",{x1:x(v),x2:x(v),y1:15,y2:height-27,stroke:v===0||v===100?"#88a09e":"#d5e1df"});
    svg("text",{x:x(v),y:height-8,"text-anchor":"middle"},v+"%");
  }
  points.forEach((p,i)=>{
    const y=49+i*78;
    svg("text",{x:0,y:y+4,class:"day"},"Day "+p.day);
    if (p.anchor) svg("text",{x:0,y:y+20},"Anchor");
    if (i) svg("line",{x1:0,x2:width,y1:y-39,y2:y-39,stroke:"#e4ebea"});
    svg("circle",{cx:x(p.observed),cy:y-21,r:5,fill:"var(--ink)"});
    svg("rect",{x:x(p.original)-5,y:y-12,width:10,height:10,fill:"var(--purple)"});
    svg("path",{d:"M "+x(p.combined)+" "+(y+1)+" l 6 6 -6 6 -6 -6 Z",fill:"var(--teal)"});
    svg("circle",{cx:x(p.exponential),cy:y+21,r:4.5,fill:"white",stroke:"var(--rust)","stroke-width":2});
  });
}
function recovery() {
  const s = series[seriesMenu.value], swapped = $("allocation").value==="swap";
  const available = s.points.every(p=>"visit_mean_observed" in p);
  $("measureLabel").hidden = !available;
  const means = available && $("measure").value==="means";
  $("alternate").hidden = !means;
  const points = s.points.map(p=>({
    ...p.predictions,...(swapped?p.sensitivity:{}),day:p.day,anchor:p.anchor,
    observed:means?p.visit_mean_observed:p.observed
  }));
  $("sample").replaceChildren();
  $("sample").append(s.tissue==="muscle"?"Muscle · ":"Liver · ");
  link($("sample"),s);
  if (available && supplement) {
    $("sample").append(" · ");
    link($("sample"),{study:"Table A3",source:supplement});
  }
  $("sample").append(" · "+s.label+" · Model age "+s.age+" · Initial loss "+(s.deficit*100).toFixed(1)+"% · "+s.sample);
  const fit = series.find(group=>group.tissue===s.tissue && group.points.some(p=>p.anchor));
  $("anchor").textContent = fit?"We fitted the "+s.tissue+" exponential curve to one anchor visit in "+
    fit.study+" ("+fit.label+", day "+fit.points.find(p=>p.anchor).day+").":"";
  const allocations = ["70% stressed, 30% vacant","100% vacant"];
  if (s.tissue==="liver") allocations.reverse();
  $("assignment").textContent = swapped?"Initial loss · alternate":"Initial loss · primary";
  $("allocation").options[0].text = allocations[0];
  $("allocation").options[1].text = allocations[1];
  $("values").replaceChildren();
  for (const p of points) {
    const row=$("values").insertRow();
    add(row,"th",p.day+(p.anchor?" · Anchor":"")).scope="row";
    for (const key of ["observed",...methods]) add(row,"td",p[key].toFixed(2)+"%");
  }
  const scored = points.filter(p=>!p.anchor);
  $("scored").textContent = scored.length?
    "Based on "+scored.length+(scored.length===1?" visit":" visits")+" in this series. Anchors are excluded.":
    "Only an anchor is available. This series has no scored visits.";
  $("errors").replaceChildren();
  for (const key of methods) {
    const row = $("errors").insertRow();
    add(row,"th",labels[key]).scope="row";
    const error = scored.reduce((sum,p)=>sum+Math.abs(p[key]-p.observed),0);
    for (const factor of [1,s.deficit])
      add(row,"td",scored.length?(factor*error/scored.length).toFixed(3):"—");
  }
  draw(points);
}
function flows() {
  const comparisons = senescence.filter(v=>v.timing===$("timing").value && v.loss===$("loss").value);
  for (const body of Array.from($("flows").tBodies)) body.remove();
  $("signs").replaceChildren();
  const direction = n=>Math.abs(n)<=1e-12?"tie":n>0?"higher":"lower";
  const title = s=>s[0].toUpperCase()+s.slice(1);
  const contrast = n=>" ("+(n>0?"+":"")+n.toPrecision(4)+")";
  const matches = comparisons.filter(v=>v.observed===v.predicted).length;
  const uninjured = comparisons.filter(v=>v.observed===direction(v.uninjured_older_minus_young_pp)).length;
  $("window").textContent = comparisons.length?
    "The model matches the observed direction in "+matches+" of "+comparisons.length+
      " comparisons. In a post hoc check, uninjured aging alone matches in "+uninjured+" of "+
      comparisons.length+". Direction alone provides weak evidence for the modeled response to disuse.":
    "This combination is unavailable.";
  for (const v of comparisons) {
    const sign = $("signs").insertRow();
    add(sign,"th","Day "+v.day).scope="row";
    add(sign,"td",labels[v.feedback]);
    add(sign,"td",title(v.observed));
    add(sign,"td",title(v.predicted)+contrast(v.older_minus_young_pp));
    const drift = v.uninjured_older_minus_young_pp;
    add(sign,"td",title(direction(drift))+contrast(drift));
    const body = $("flows").createTBody();
    const row = body.insertRow();
    row.className = "pair";
    for (const text of ["Day "+v.day,labels[v.feedback]]) {
      const heading = add(row,"th",text);
      heading.scope="rowgroup";
      heading.rowSpan=2;
    }
    for (const [name,g] of [["Younger",v.young],["Older",v.older]]) {
      const tr = g===v.young?row:body.insertRow();
      add(tr,"th",name).scope="row";
      for (const value of [g.arrest_pp,g.removal_pp,g.change_pp,g.replacement_pp])
        add(tr,"td",value.toPrecision(4));
    }
  }
}
$("scope").textContent=scope;
series.forEach((s,i)=>seriesMenu.add(new Option(s.study+" · "+s.label,i)));
const example = series.findIndex(s=>s.points.some(p=>p.anchor) && s.points.some(p=>!p.anchor));
if (example>=0) seriesMenu.selectedIndex=example;
for (const study of evidence) {
  const article = add($("context"),"article","");
  link(add(article,"h3",""),study);
  add(article,"p",study.finding);
  add(article,"p",study.limit);
}
seriesMenu.onchange=$("measure").onchange=$("allocation").onchange=recovery;
$("timing").onchange=$("loss").onchange=flows;
window.addEventListener("resize",recovery);
recovery();
flows();
</script>
</body>
</html>
"""
