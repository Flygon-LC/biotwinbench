"""Offline display of the tissue feedback experiment and human reference curves."""

import json

from ..grader import _is_finite_number

_BRANCHES = ("original", "immune", "replication", "combined")


def _scores(values, methods):
    row = {key: values[key] for key in methods}
    if not all(_is_finite_number(x) and x >= 0 for x in row.values()):
        raise ValueError("Expected finite nonnegative errors")
    return row


def _comparison(result, *, older):
    methods = (*_BRANCHES, "age", "constant")
    if not older:
        methods += ("training",)
    n = 3 if older else 6
    row = {
        k: result[k]
        for k in ("fit_cycle", "test_cycle", "fit_bands", "bands", "observed", "counts")
    }
    predictions = {key: result["predictions"][key] for key in methods}
    values = (row["observed"], *predictions.values())
    if any(
        len(seq) != n
        for seq in (row["fit_bands"], row["bands"], row["counts"], *values)
    ):
        raise ValueError("Expected one value per age band")
    if not all(type(x) is int and x > 0 for x in row["counts"]):
        raise ValueError("Expected positive counts")
    if not all(_is_finite_number(x) for seq in values for x in seq):
        raise ValueError("Expected finite measurements and predictions")
    return dict(row, predictions=predictions, mae=_scores(result["mae"], methods))


def render(report: dict) -> str:
    """Embed only the survey means, group counts, predictions and error summaries."""
    data = {
        "telomeres": {
            key: _comparison(report["telomeres"][key], older=key.startswith("older"))
            for key in ("primary", "reverse", "older", "older_reverse")
        },
        "rna": {
            gene: {
                split: _scores(result[split], (*_BRANCHES, "age", "training"))
                for split in ("mae", "reverse_mae")
            }
            for gene, result in report["rna"].items()
        },
        "organs": {
            name: _scores(result, (*_BRANCHES, "constant"))
            for name, result in report["organs"].items()
        },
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
<title>Tissue feedback and aging · BioTwinBench</title>
<style>
* { box-sizing:border-box }
:root { --ink:#153038; --muted:#475f65; --line:#d5e1df; --model:#006e63; --age:#984511 }
body { margin:0; background:#f3f6f5; color:var(--ink); font:15px/1.5 system-ui,sans-serif;
       font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
main { max-width:1210px; margin:auto; padding:24px clamp(10px,3vw,36px) }
header,.row,.legend { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px }
header { color:var(--model); padding-bottom:12px; border-bottom:1px solid #bfcfcd; font-size:17px }
header small,.tag { text-transform:uppercase; font-size:12px; letter-spacing:.07em; color:var(--muted); font-weight:650 }
h1,h2,p { margin:0 }
h1 { font:normal clamp(32px,4vw,47px)/1.16 Georgia,serif; letter-spacing:-.035em; margin:20px 0 9px }
h2 { font-size:19px; letter-spacing:-.02em }
p,footer { color:var(--muted); font-size:14px }
.lead { max-width:87ch; font-size:16px }
.controls { margin-top:20px; gap:12px 24px; justify-content:flex-start }
label { display:flex; gap:8px; align-items:center; font-weight:600; max-width:100%; cursor:pointer }
select { min-width:0; padding:9px; color:var(--model); background:white; border-radius:7px;
         border:1px solid #99b2b0; font:inherit; cursor:pointer }
:focus-visible { outline:3px solid #266dc5; outline-offset:3px }
#split { margin-top:10px }
.grid { display:grid; grid-template-columns:1.5fr 1fr; gap:16px }
section { padding:20px; margin-top:16px; border-radius:14px; background:white;
          min-width:0; border:1px solid var(--line) }
section p { margin-top:6px }
.legend { margin:12px 0 0; font-size:13px; font-weight:650; justify-content:flex-start; gap:4px 16px }
.legend span { display:flex; align-items:center; gap:6px }
.legend span::before { content:""; width:17px; border-top:3px solid }
.legend #observed::before { width:9px; height:9px; border:0; border-radius:50%; background:var(--ink) }
#prediction { color:var(--model) }
#age { color:var(--age) }
.legend #age::before { border-top-style:dashed }
#plot { width:100%; height:238px; display:block }
#plot text { font-size:12px; fill:var(--muted) }
#plot .axis { stroke:var(--line); stroke-width:1 }
.scroll { overflow-x:auto }
table { border-collapse:collapse; width:100%; font-size:14px }
th,td { text-align:right; padding:8px 6px; font-weight:500 }
th:first-child { text-align:left }
thead th { font-size:12px; font-weight:650; color:var(--muted) }
tbody tr { border-top:1px solid #e4ebea }
td { white-space:nowrap }
#detail th,#detail td { padding-block:5px }
#detail th:first-child { white-space:nowrap }
#scores { margin:10px 0 }
#scores td:last-child { width:28% }
#scores th { padding-left:10px }
#scores tbody th { font-weight:650 }
#scores tr.active { background:#e1f4ef; color:var(--model); box-shadow:inset 3px 0 var(--model) }
#scores tr.reference { color:var(--age); background:#fff6ed }
#status { padding:13px 16px; border-radius:9px; color:white; background:#183d44;
          font-size:15px; font-weight:550; margin:15px 0 }
#rules { margin:12px 0 4px; font-size:15px; line-height:1.5 }
#rules dt { font-weight:650; margin-top:9px }
#rules dd { font-size:14px; color:var(--muted); margin:2px 0 0 }
.tag { display:block; margin:24px 0 -8px }
.extras table { margin-top:8px }
.extras td:first-child,.extras th:first-child { min-width:118px }
.extras th:not(:first-child) { overflow-wrap:normal; min-width:82px }
.note,footer { margin-top:14px; font-size:13px }
footer { max-width:105ch }
@media(max-width:900px) {
 .grid { display:block }
 #scores td:last-child { width:auto }
}
@media(max-width:540px) {
 section { padding:13px }
 label { width:100%; justify-content:space-between }
 select { font-size:14px }
 th,td { font-size:12px; padding-inline:3px }
 thead th { font-size:11px }
 #scores th { padding-left:6px }
 #plot text { font-size:10px }
}
@media print {
 body { background:white }
 section { break-inside:avoid }
 .grid { display:block }
 #status { color:var(--ink); padding:0 }
 .scroll { overflow:visible }
}
</style>
</head>
<body>
<main>
<header><b>BioTwinBench</b><small>Whole-body aging · Model comparison</small></header>
<h1>Does tissue feedback improve the fit?</h1>
<p class="lead">Compare blood telomere measurements with predictions from a ten-system aging model.
We fit each curve on one NHANES survey cycle and test it on a separate cycle.</p>
<noscript>Enable JavaScript to explore the data stored in this offline report.</noscript>
<div class="row controls">
  <label>Test <select id="check">
    <option value="primary">Primary · All ages</option>
    <option value="reverse">Reverse · All ages</option>
    <option value="older">Ages 50–79 only</option>
    <option value="older_reverse">Reverse · Ages 50–79 only</option>
  </select></label>
  <label>Compare <select id="method"></select></label>
  <label>Show <select id="mode"><option value="values">T/S ratios</option>
    <option value="errors">Prediction errors</option></select></label>
</div>
<p id="split"></p>
<div class="grid">
<section>
  <h2 id="heading">Telomere signal by age</h2>
  <p id="explanation"></p>
  <div class="legend"><span id="observed">Observed</span><span id="prediction"></span><span id="age">Linear age</span></div>
  <svg id="plot" role="img"></svg>
  <div class="scroll" tabindex="0" role="region" aria-label="Decade values">
    <table id="detail" aria-label="Test means and estimates by age">
      <thead><tr><th scope="col">Age</th><th scope="col">People</th><th scope="col">Observed</th>
        <th scope="col" id="selected"></th><th scope="col" id="ageHeader">Linear age</th></tr></thead>
      <tbody id="values"></tbody>
    </table>
  </div>
  <p class="note">The observed T/S ratio compares telomere signal with a single-copy gene in white blood cells.
  Means use survey examination weights. Counts show the actual number of people.</p>
</section>
<section>
  <h2>Mean absolute error</h2>
  <p>Each test decade has equal weight. Smaller errors are better.
  A negative difference means less error than linear age.</p>
  <p id="status" role="status"></p>
  <table id="scores" aria-label="Telomere errors in T/S units">
    <thead><tr><th scope="col">Method</th><th scope="col">Error</th><th scope="col">Difference vs age</th></tr></thead>
    <tbody id="mae"></tbody>
  </table>
  <p id="caveat" hidden></p>
  <dl id="rules">
    <dt>Immune workload</dt>
    <dd>Two pools of senescent cells compete for clearance. Heavy demand slows subsequent clearance.</dd>
    <dt>Replicative stress</dt>
    <dd>Repeated turnover adds stress, limiting renewal and increasing modeled DNA damage and telomere loss.</dd>
  </dl>
  <p class="note">We fit a line from each model’s immune tissue telomere index to the survey means.
  Linear age uses the same procedure with age alone. The flat reference uses the mean of the fitting groups.
  Copying training means requires matching age bands.</p>
</section>
</div>
<span class="tag">Retrospective checks · Separate outcomes</span>
<section class="extras">
  <h2>GTEx tissue RNA</h2>
  <p>Mean absolute error in changes in mean log₂(1 + TPM) from ages 20–39 across eight tissues.
  The reverse check swaps donor groups and refits each method. RNA cannot establish senescent cell counts.</p>
  <div class="scroll" tabindex="0" role="region" aria-label="Gene comparisons">
    <table id="rna" aria-label="GTEx errors by gene and donor split"></table>
  </div>
</section>
<section class="extras">
  <h2>Organ function</h2>
  <p>Mean absolute error in index points. Each series equals 100 at its reference age or band.
  A constant index stays at 100. Compare methods within each row.</p>
  <div class="scroll" tabindex="0" role="region" aria-label="Organ comparisons">
    <table id="organs" aria-label="Organ profile errors by group"></table>
  </div>
</section>
<footer>NHANES 1999–2000 and 2001–2002 · GTEx v8 · Published organ profiles.
Each age group includes different people. Survey composition and measurement noise may affect these comparisons.
Small error differences do not establish a reliable advantage. The experimental feedback rates are synthetic assumptions.
These comparisons cannot predict an individual’s aging or treatment response.</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {telomeres,rna,organs} = JSON.parse($("data").textContent);
const labels = {combined:"Both mechanisms",original:"Original model",immune:"Immune workload",
  replication:"Replicative stress",age:"Linear age",constant:"Flat mean",training:"Training means"};
const check=$("check"), method=$("method"), mode=$("mode"), plot=$("plot");
const current = () => telomeres[check.value];
const format = v => v.toFixed(5);
const signed = v => Math.abs(v)<=1e-12?"0.00000":(v>0?"+":"")+format(v);
function cell(row, label, scope) {
  const element=document.createElement(scope?"th":"td");
  if (scope) element.scope=scope;
  element.textContent=label;
  row.append(element);
}
function draw() {
  const {observed,predictions,bands}=current();
  const errors=mode.value==="errors";
  const values=key=>predictions[key].map((v,i)=>errors?v-observed[i]:v);
  const model=values(method.value), age=values("age");
  const reference=errors?observed.map(()=>0):observed;
  const all=[...model,...age,...reference];
  const width=plot.clientWidth;
  const step=Math.max(1,Math.ceil((Math.max(...all)-Math.min(...all))*100/5))/100;
  const bottom=Math.floor(Math.min(...all)/step), top=Math.max(bottom+1,Math.ceil(Math.max(...all)/step));
  const x = i=>45+(width-66)*i/(bands.length-1);
  const y = v=>202-180*(v/step-bottom)/(top-bottom);
  function shape(tag,attrs,text="") {
    const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for (const [key,v] of Object.entries(attrs)) node.setAttribute(key,v);
    node.textContent=text;
    plot.append(node);
  }
  plot.replaceChildren();
  plot.setAttribute("aria-label",$("heading").textContent+" for "+labels[method.value]+
    " and linear age. Test data follow in the table.");
  for (let tick=bottom;tick<=top;tick++) {
    const v=tick*step;
    shape("line",{class:"axis",x1:42,x2:width-14,y1:y(v),y2:y(v)});
    shape("text",{x:38,y:y(v)+4,"text-anchor":"end"},v.toFixed(2));
  }
  bands.forEach((name,i)=>shape("text",{x:x(i),y:226,"text-anchor":"middle"},name));
  for (const [series,stroke,dash] of [[model,"var(--model)","none"],[age,"var(--age)","7 4"]]) {
    shape("polyline",{points:series.map((v,i)=>x(i)+","+y(v)).join(" "),fill:"none",
      "stroke-width":2.5,"stroke-dasharray":dash,stroke});
  }
  reference.forEach((v,i)=>shape("circle",{cx:x(i),cy:y(v),r:4.5,fill:"var(--ink)",stroke:"white","stroke-width":1}));
}
function update() {
  const test=current();
  const key=method.value, name=labels[key], errors=mode.value==="errors";
  $("split").textContent="Fit on "+test.fit_cycle+" · "+test.fit_bands.join(", ")+
    "  /  Test on "+test.test_cycle+" · "+test.counts.reduce((a,b)=>a+b,0).toLocaleString("en-US")+" people";
  $("prediction").textContent=name;
  $("selected").textContent=name+(errors?" error":"");
  $("ageHeader").textContent="Linear age"+(errors?" error":"");
  $("heading").textContent=errors?"Signed error by age":"Telomere signal by age";
  $("explanation").textContent=errors?"Prediction minus observed T/S. Positive values indicate overestimation.":
    "Observed and predicted mean T/S ratios in the test cycle.";
  $("observed").textContent=errors?"Zero error":"Observed";
  $("values").replaceChildren();
  test.bands.forEach((band,i)=>{
    const row=$("values").insertRow();
    cell(row,band,"row");
    cell(row,test.counts[i]);
    cell(row,format(test.observed[i]));
    for (const k of [key,"age"]) {
      const v=test.predictions[k][i];
      cell(row,errors?signed(v-test.observed[i]):format(v));
    }
  });
  const scores=test.mae;
  const difference=scores[key]-scores.age;
  $("status").textContent=name+" · "+format(scores[key])+" mean absolute error. "+
    (Math.abs(difference)<=1e-12?"Tied with linear age.":
      format(Math.abs(difference))+" "+(difference<0?"lower":"higher")+" than linear age.");
  const branches=["combined","original","replication","immune","age"];
  const below=branches.every(k=>test.predictions[k].every((v,i)=>v<test.observed[i]));
  const reversed=telomeres.older_reverse.mae, older=telomeres.older.mae;
  const flips=(older.combined-older.age)*(reversed.combined-reversed.age)<0;
  let note="";
  if (check.value==="primary" && below && branches.every(k=>Math.abs(scores[k]-scores.age)<=1e-12)) {
    note="Why the tie? All four model curves and linear age underestimate every test decade. "+
      "Each fit includes an intercept, so the average prediction equals the average fitting value. "+
      "The error here is simply the gap between cycle averages. Switch to prediction errors to see where the curves differ.";
  } else if (check.value.startsWith("older") && flips) {
    note="We fit on ages 20–49 only. For ages 50–79, swapping survey cycles reverses which has less error, "+
      "the combined model or linear age.";
  }
  $("caveat").hidden=!note;
  $("caveat").textContent=note;
  $("mae").replaceChildren();
  for (const [k,label] of Object.entries(labels)) {
    if (!(k in scores)) continue;
    const row=$("mae").insertRow();
    if (k===key) row.className="active";
    if (k==="age") row.className="reference";
    cell(row,label,"row");
    cell(row,format(scores[k]));
    cell(row,k==="age"?"—":signed(scores[k]-scores.age));
  }
  draw();
}
function choose() {
  const previous=method.value;
  method.replaceChildren();
  for (const [key,label] of Object.entries(labels))
    if (key!=="age" && key in current().mae) method.add(new Option(label,key));
  method.value=previous && previous in current().mae?previous:"combined";
  update();
}
function secondary(id,heading,rows,controls,digits) {
  const keys=["original","immune","replication","combined",...controls];
  const head=$(id).createTHead().insertRow();
  cell(head,heading,"col");
  for (const key of keys)
    cell(head,key==="constant"?"Constant index":labels[key],"col");
  const body=$(id).createTBody();
  for (const [name,mae] of rows) {
    const row=body.insertRow();
    cell(row,name,"row");
    for (const key of keys) cell(row,mae[key].toFixed(digits));
  }
}
secondary("rna","Gene · Split",Object.entries(rna).flatMap(([gene,result])=>[
  [gene+" · Primary",result.mae],[gene+" · Reverse",result.reverse_mae]]),["age","training"],4);
secondary("organs","Profile",Object.entries(organs),["constant"],2);
check.onchange=choose;
mode.onchange=method.onchange=update;
window.addEventListener("resize",draw);
choose();
</script>
</body>
</html>
"""
