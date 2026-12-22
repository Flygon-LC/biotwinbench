"""Offline comparison of simulated readouts and held-out GTEx tissue means."""

import json

_METHODS = ("coupled", "shared", "linear", "flat", "age_mean", "training")


def _pair_counts(ordering, methods):
    return {
        key: {
            k: v
            for k, v in ordering[key].items()
            if k in ("concordant", "pairs", "ties")
        }
        for key in methods
        if key in ordering
    }


def render(report: dict) -> str:
    """Embed only group-level contrasts, counts and evaluation summaries."""
    bands = report["bands"]
    if len(bands) != 4 or not report["genes"]:
        raise ValueError("Expected four age bands and at least one gene")
    genes = {}
    for gene, result in report["genes"].items():
        tissues = {}
        for key, tissue in result["tissues"].items():
            series = {k: tissue[k] for k in ("fit_n", "test_n", "observed")}
            predictions = {k: tissue["predictions"][k] for k in _METHODS}
            if any(
                len(v) != len(bands) for v in (*series.values(), *predictions.values())
            ):
                raise ValueError(f"Expected one value per age band for {gene} in {key}")
            tissues[key] = dict(
                series, tissue=tissue["tissue"], predictions=predictions
            )
        if not tissues:
            raise ValueError(f"Expected at least one tissue for {gene}")
        genes[gene] = {
            "tissues": tissues,
            "mae": {k: result["mae"][k] for k in _METHODS},
        }
        if "reverse_mae" in result:
            genes[gene]["reverse_mae"] = {k: result["reverse_mae"][k] for k in _METHODS}

        if "ordering" in result:
            genes[gene]["ordering"] = {
                band: _pair_counts(counts, ("coupled", "shared", "linear"))
                for band, counts in result["ordering"].items()
            }
        if "omit_one_mae" in result:
            genes[gene]["omit_one_mae"] = {
                system: {"coupled": errors["coupled"]}
                for system, errors in result["omit_one_mae"].items()
            }

    data = {"bands": bands, "genes": genes}
    if "excluded" in report:
        data["excluded"] = report["excluded"]
    if "donors" in report:
        data["donors"] = {k: report["donors"][k] for k in ("fit", "test")}
    if "independent_staining" in report:
        staining = report["independent_staining"]
        data["independent_staining"] = {
            "source": staining["source"],
            "ordering": _pair_counts(
                staining["ordering"], ("coupled", "shared", "linear", "training")
            ),
        }
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return _HTML.replace("__DATA__", payload.replace("<", r"\u003c"))


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Tissue RNA by age · BioTwinBench</title>
<style>
* { box-sizing:border-box }
body { margin:0; color:#142e36; background:#f3f6f5; font:15px/1.5 system-ui,sans-serif;
       font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
main { max-width:1260px; margin:auto; padding:26px clamp(10px,3vw,40px) }
header,.row { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px }
header { color:#006e66; padding-bottom:12px; border-bottom:1px solid #c6d1d0; font-size:17px }
header small { text-transform:uppercase; color:#4c636b; letter-spacing:.06em; font-size:12px }
h1,h2,p { margin:0 }
h1 { font:normal clamp(34px,4vw,48px)/1.15 Georgia,serif; letter-spacing:-.03em; margin:16px 0 8px }
h2 { font-size:19px }
p,footer { color:#4c636b; font-size:14px }
.controls { display:flex; flex-wrap:wrap; gap:10px 22px; margin-top:16px }
label { display:flex; gap:7px; align-items:center; cursor:pointer; font-weight:600; max-width:100%; white-space:nowrap }
select,button { font:inherit; color:#006e66; cursor:pointer }
select { background:white; border:1px solid #acbfbd; border-radius:7px; padding:8px; min-width:0 }
button { border:0; text-align:left; padding:0; background:none; min-height:29px; font-weight:650 }
button:hover { text-decoration:underline }
:focus-visible { outline:3px solid #2777ca; outline-offset:2px }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:16px }
section { margin-top:16px; padding:20px; background:white; min-width:0;
          border:1px solid #dce4e3; border-radius:14px }
section p { margin-top:6px }
.legend { display:flex; flex-wrap:wrap; align-items:center; gap:5px 14px; margin:12px 0 4px; font-size:13px }
input { margin:0; accent-color:currentColor }
.legend i { display:inline-block; width:17px; border-top:3px solid }
.legend label { gap:5px }
#plot { display:block; width:100%; height:242px }
#plot text { fill:#4c636b; font-size:12px }
table { width:100%; border-collapse:collapse; font-size:14px; margin-top:10px }
th,td { text-align:right; padding:8px 6px; font-weight:500 }
td { white-space:nowrap }
th:not(:first-child) { overflow-wrap:normal }
th:first-child { text-align:left }
thead th { color:#4c636b; font-size:12px; font-weight:650 }
tbody tr { border-top:1px solid #e4ebea }
tr.active { background:#e6f6f2 }
td.best { color:#006e66; font-weight:750; text-decoration:underline; text-underline-offset:3px }
#values th,#values td { padding-block:4px }
#values tr:nth-child(5) { border-top:2px solid #c6d1d0; color:#4c636b }
#values tr:last-child { color:#4c636b }
#scores th:first-child { width:44% }
#scores tbody th { font-weight:650 }
#scores span { font-weight:400; color:#4c636b; margin-left:8px }
#scores th[colspan] { text-align:center }
#scores #splits th { text-align:right; font-weight:500; padding-top:0 }
#scores td + td:nth-child(even) { border-left:1px solid #e4ebea }
#agreement,#pairs,#omitted { color:#142e36; font-weight:600 }
#pairs,#omitted { padding:10px 12px; background:#f3f6f5; border-radius:7px; margin-top:12px }
.note,footer { margin-top:15px; font-size:13px }
@media(max-width:1000px) { .grid { display:block } }
@media(max-width:550px) {
 section { padding:12px }
 table { font-size:12px }
 th,td { padding:8px 3px }
 thead th { font-size:11px }
 #scores th:first-child { width:auto }
 #scores span { display:block; margin-left:0 }
 #comparison th:first-child { width:31% }
 #comparison button { font-size:11px }
 #scores td,#scores th { padding-inline:2px }
}
@media(max-width:400px) {
 #scores span { display:none }
 #scores #splits th { font-size:10px }
 #scores td { font-size:11px }
}
</style>
</head>
<body>
<main>
<header><b>BioTwinBench</b><small>Synthetic aging · GTEx v8</small></header>
<h1>Human tissue RNA by age</h1>
<p>How closely does a model of senescence follow differences in RNA expression between age groups?
<span id="split">We calibrated each readout on one group of donors and tested it on a separate group.</span></p>
<noscript>Enable JavaScript to explore the data embedded in this report.</noscript>
<div class="controls">
  <label>Gene <select id="gene"></select></label>
  <label>Tissue <select id="tissue"></select></label>
</div>
<div class="grid">
<section>
  <h2 id="title" role="status"></h2>
  <p>Change in mean log₂(1 + TPM) from ages 20–39. Each group uses its own reference.</p>
  <div class="legend">
    <b>● Held out</b>
    <label style="color:#00796e"><input type="checkbox" checked id="coupled"><i></i> Model</label>
    <label style="color:#76559b"><input type="checkbox" checked id="shared"><i style="border-top-style:dotted"></i> Shared</label>
    <label style="color:#994a1c"><input type="checkbox" checked id="linear"><i style="border-top-style:dashed"></i> Linear age</label>
  </div>
  <svg id="plot" role="img"></svg>
  <table id="values" aria-label="RNA changes and donor counts by age">
    <thead><tr id="ages"><th>Age</th></tr></thead>
    <tbody id="series"></tbody>
  </table>
  <p id="omitted" role="status" hidden></p>
  <p class="note">Small donor groups can make tissue rankings unstable. A donor can contribute to several tissues
    and stays in the same group throughout.</p>
</section>
<section>
  <div class="row">
    <h2 id="heading"></h2>
    <label>Age <select id="band"></select></label>
  </div>
  <p>Ordered by the held-out change. Select a tissue to see its full curve.</p>
  <table id="comparison" aria-label="RNA changes at the same age across tissues">
    <thead><tr><th>Tissue</th><th>Held out</th><th>Model</th><th>Shared</th><th>Linear age</th></tr></thead>
    <tbody id="tissues"></tbody>
  </table>
  <p id="pairs" role="status" hidden></p>
  <p class="note">Both the model and linear age give equal weight to two nonnegative slopes.
    One uses all tissues and the other uses only the selected tissue. Each method fits its own slopes.
    The shared readout uses only the model slope fitted across tissues.</p>
</section>
</div>
<section>
  <h2>Mean absolute error across tissues</h2>
  <p>Lower is closer to held-out RNA. Each tissue and each age band above 39 counts equally.
    The lowest error in each column is underlined.</p>
  <p id="excluded" hidden></p>
  <p id="sensitivity" hidden>For the reverse split, we swapped the training and test donors and fit the slopes again.
    The curves above show the primary split.</p>
  <table id="scores" aria-label="Mean absolute error by method and gene">
    <thead><tr id="names"><th id="method">Method</th></tr><tr id="splits"></tr></thead>
    <tbody id="errors"></tbody>
  </table>
</section>
<section id="staining" hidden>
  <h2>Independent check against p16 staining</h2>
  <p>For liver, colon and lung, we compared the ordering of predicted CDKN2A changes from ages 20–39 to 60–69
    with the ordering of older-to-younger p16 staining ratios. Staining data played no role in calibration.</p>
  <p id="agreement"></p>
  <p>This exploratory comparison uses three overlapping tissue pairs. The older age bands differ between studies,
    and none of the staining contrasts was statistically significant. RNA estimates cannot be converted directly
    to staining percentages.</p>
  <p class="note" id="citation"></p>
</section>
<footer>Source · GTEx v8 adult bulk RNA. These cross-sectional means compare different donors at different ages.
RNA expression is a proxy for senescence. It cannot establish cell counts or support clinical predictions.</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {bands,genes,donors,excluded,independent_staining:staining} = JSON.parse($("data").textContent);
if (donors) $("split").textContent = "We calibrated the readouts on "+donors.fit+
  " donors and tested them on "+donors.test+" other donors.";
if (excluded && Object.keys(excluded).length) {
  $("excluded").hidden = false;
  $("excluded").textContent = "We excluded "+Object.values(excluded).join(" and ")+
    " because at least one age band had fewer than five donors in the training or test group.";
}
const methods = [
  ["coupled","Model","Simulation with 50% shared and 50% tissue slope"],
  ["shared","Shared","One simulation slope for all tissues"],
  ["linear","Linear age","Age with 50% shared and 50% tissue slope"],
  ["flat","No change","Zero in every band"],
  ["age_mean","Training mean","Average change across tissues in each band"],
  ["training","Tissue training data","Training change for each tissue and band"]
];
const lines = methods.slice(0,3);
const gene = $("gene"), tissue = $("tissue"), band = $("band"), plot = $("plot");
const current = () => genes[gene.value].tissues[tissue.value];
function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function draw() {
  const {observed,predictions} = current();
  const width = plot.clientWidth;
  const values = [...observed,...lines.flatMap(([m])=>predictions[m])];
  const min = Math.min(0,...values), max = Math.max(0,...values);
  const step = Math.max(1,Math.ceil((max-min)*100/4))/100;
  const low = Math.floor(min/step), high = Math.max(1,Math.ceil(max/step));
  const x = i => 46+(width-70)*i/(bands.length-1);
  const y = v => 205-182*(v/step-low)/(high-low);
  function svg(tag,attrs,text="") {
    const node = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    node.textContent = text;
    plot.append(node);
  }
  plot.replaceChildren();
  plot.setAttribute("aria-label",$("title").textContent+" by age. Values in the table below.");
  svg("rect",{x:x(+band.value)-22,y:5,width:44,height:233,fill:"#e6f6f2",rx:6});
  for (let i=low;i<=high;i++) {
    const v = i*step;
    svg("line",{x1:42,x2:width-12,y1:y(v),y2:y(v),stroke:i?"#dce4e3":"#899f9f"});
    svg("text",{x:36,y:y(v)+4,"text-anchor":"end"},v.toFixed(2));
  }
  bands.forEach((age,i)=>svg("text",{x:x(i),y:228,"text-anchor":"middle"},age));
  for (const [key,dash] of [["coupled","none"],["shared","2 4"],["linear","8 5"]]) {
    if (!$(key).checked) continue;
    svg("polyline",{points:predictions[key].map((v,i)=>x(i)+","+y(v)).join(" "),
      fill:"none",stroke:getComputedStyle($(key).parentNode).color,
      "stroke-width":key==="coupled"?3:2,"stroke-dasharray":dash});
  }
  observed.forEach((v,i)=>svg("circle",{cx:x(i),cy:y(v),r:5,fill:"#142e36",stroke:"white","stroke-width":1.5}));
}
function showTissue() {
  const t = current();
  $("title").textContent = gene.value+" · "+t.tissue;
  for (const button of $("tissues").querySelectorAll("button")) {
    const selected = button.value===tissue.value;
    button.setAttribute("aria-pressed",selected);
    button.closest("tr").classList.toggle("active",selected);
  }
  $("series").replaceChildren();
  function row(label,values) {
    const tr = $("series").insertRow();
    add(tr,"th",label).scope = "row";
    for (const v of values) add(tr,"td",v);
  }
  row("Held out",t.observed.map(v=>v.toFixed(3)));
  for (const [key,label] of lines) row(label,t.predictions[key].map(v=>v.toFixed(3)));
  row("Fit donors",t.fit_n);
  row("Test donors",t.test_n);
  const result = genes[gene.value];
  const omitted = result.omit_one_mae?.[tissue.value];
  $("omitted").hidden = !omitted;
  if (omitted) $("omitted").textContent = "For "+gene.value+", the model’s mean absolute error is "+
    result.mae.coupled.toFixed(4)+" across all tissues and "+omitted.coupled.toFixed(4)+
    " when scoring without "+t.tissue+". The model was not refitted.";
  draw();
}
function pairScores(ordering) {
  const scores = [];
  let hasTies = false;
  for (const [key,label] of methods) {
    if (!ordering[key]) continue;
    const {concordant,pairs,ties=0} = ordering[key];
    let score = label+" "+(concordant+ties/2)+" of "+pairs;
    if (ties) {
      hasTies = true;
      score += " ("+concordant+" concordant, "+ties+(ties===1?" tie)":" ties)");
    }
    scores.push(score);
  }
  return scores.join(" · ")+(hasTies?". Predicted ties count half.":"");
}
function compare() {
  const i = +band.value;
  const ordering = genes[gene.value].ordering?.[bands[i]];
  $("pairs").hidden = !ordering;
  if (ordering) $("pairs").textContent = "Tissue pairs matching the held-out order at ages "+
    bands[i]+" for "+gene.value+" · "+pairScores(ordering);
  const entries = Object.entries(genes[gene.value].tissues);
  entries.sort((a,b)=>b[1].observed[i]-a[1].observed[i]);
  $("tissues").replaceChildren();
  for (const [key,t] of entries) {
    const tr = $("tissues").insertRow();
    const button = add(add(tr,"th",""),"button",t.tissue);
    button.value = key;
    button.onclick = ()=>{
      tissue.value = key;
      showTissue();
      if (plot.getBoundingClientRect().top<0) $("title").scrollIntoView();
    };
    for (const values of [t.observed,...lines.map(([m])=>t.predictions[m])])
      add(tr,"td",values[i].toFixed(3));
  }
  showTissue();
}
function showGene() {
  const previous = tissue.value;
  const tissues = genes[gene.value].tissues;
  $("heading").textContent = gene.value+" across tissues";
  tissue.replaceChildren();
  for (const [key,t] of Object.entries(tissues)) tissue.add(new Option(t.tissue,key));
  if (Object.hasOwn(tissues,previous)) tissue.value = previous;
  compare();
}
bands.forEach((label,i)=>{
  add($("ages"),"th",label);
  if (i) band.add(new Option(label,i));
});
band.value = bands.length-1;
const columns = [];
for (const [name,{mae,reverse_mae}] of Object.entries(genes)) {
  gene.add(new Option(name,name));
  const heading = add($("names"),"th",name);
  columns.push(mae);
  if (reverse_mae) {
    $("sensitivity").hidden = false;
    $("method").rowSpan = 2;
    heading.colSpan = 2;
    add($("splits"),"th","Primary");
    add($("splits"),"th","Reverse");
    columns.push(reverse_mae);
  } else {
    heading.rowSpan = 2;
  }
}
for (const [key,label,description] of methods) {
  const row = $("errors").insertRow();
  add(add(row,"th",label),"span",description);
  for (const mae of columns) {
    const cell = add(row,"td",mae[key].toFixed(4));
    if (mae[key]===Math.min(...Object.values(mae))) cell.className="best";
  }
}
if (staining) {
  $("agreement").textContent = "Tissue pairs matching the staining order · "+pairScores(staining.ordering);
  $("citation").textContent = staining.source;
  $("staining").hidden = false;
}
gene.onchange = showGene;
tissue.onchange = showTissue;
band.onchange = compare;
for (const [key] of lines) $(key).onchange = draw;
window.addEventListener("resize",draw);
showGene();
</script>
</body>
</html>
"""
