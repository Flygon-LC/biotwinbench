"""Standalone offline leaderboard for the synthetic aging recovery challenge."""

import json
from html import escape

_ROW_FIELDS = ("model", "score", "correct", "recovery_mae_pp", "persistent_mae_pp")
_CASE_FIELDS = (
    "organ",
    "age",
    "correct",
    "score",
    "recovery_error_pp",
    "persistent_error_pp",
)


def render(results: dict) -> str:
    """Render a ranked packet. Only include fields used by the public report."""
    n = results["n"]
    if not n or not (results["models"] or results["controls"]):
        raise ValueError("Expected at least one result and one case")
    data = {"packet_id": results["packet_id"], "n": n}
    data["isolation"] = results.get("isolation", "")
    data["protocol_notes"] = results.get("protocol_notes", {})
    data["unscored"] = results.get("unscored", {})
    version = results.get("version", 1)
    expected = None
    for group in ("models", "controls"):
        data[group] = []
        for row in sorted(results[group], key=lambda r: r["score"], reverse=True):
            cases = row["cases"]
            metadata = {k: (c["organ"], c["age"]) for k, c in cases.items()}
            if expected is None:
                expected = metadata
            if len(cases) != n or metadata != expected:
                raise ValueError("Every result must cover the same packet of cases")
            public = {field: row[field] for field in _ROW_FIELDS}
            public["cases"] = {
                key: {field: case[field] for field in _CASE_FIELDS}
                for key, case in cases.items()
            }
            data[group].append(public)
    # Prevent data containing a closing script tag from ending the JSON block.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    html = _HTML
    if version >= 2:
        observations = (
            "Models use the initial state, differences from an uninjured peer after one and two years, and three local autophagy readings"
            if version == 3
            else "The simulator includes immune workload and replicative stress. Models use the pre-injury state and a one-year difference from a matched peer"
        )
        html = html.replace(
            "Aging recovery leaderboard",
            f"Aging recovery leaderboard · Round {version}",
        ).replace("Models use one year of observations", observations)
    html = html.replace("__DATA__", payload.replace("<", r"\u003c"))
    if version == 3:
        table = _mechanisms(data, results["by_mechanism"])
        html = html.replace(
            "six choices", "seven choices, including an unchanged setting", 1
        ).replace("<footer>", table + "<footer>")
    return html


def _mechanisms(results, groups):
    """Keep whole-packet counts separate from the interactive organ filter."""
    lines = [
        "<section>",
        "<h2>Correct predictions by mechanism</h2>",
        (
            "<p>Counts use the true setting across all organ systems. "
            "A miss on an unchanged case means the model reported a change.</p>"
        ),
        '<table aria-label="Correct predictions by mechanism">',
        "<thead><tr><th>Model or control</th>",
    ]
    labels = [escape(name.replace("_", " ").capitalize()) for name in groups]
    lines.extend(f'<th scope="col">{label}</th>' for label in labels)
    lines.append("</tr></thead><tbody>")
    for row in results["models"] + results["controls"]:
        name = row["model"]
        lines.append(f'<tr><th scope="row">{escape(name)}</th>')
        for label, group in zip(labels, groups.values(), strict=True):
            correct, n = group["correct"][name], group["n"]
            lines.append(f'<td data-label="{label}">{correct:d} / {n:d}</td>')
        lines.append("</tr>")
    lines.append("</tbody></table></section>\n")
    return "\n".join(lines)


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Aging recovery leaderboard · BioTwinBench</title>
<style>
:root { --ink:#142e36; --muted:#4c636b; --line:#dce4e3; --teal:#006e66; --brown:#844b25 }
* { box-sizing:border-box }
body { margin:0; background:#f3f6f5; color:var(--ink); font:15px/1.5 system-ui,sans-serif;
       font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
main { max-width:1200px; margin:auto; padding:26px clamp(12px,3vw,38px) }
header,.row { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap }
header { border-bottom:1px solid #c6d1d0; padding-bottom:12px }
header b { display:flex; align-items:center; gap:8px; color:var(--teal); font-size:17px }
header small,label { font-size:12px; font-weight:650; letter-spacing:.03em; color:var(--muted) }
header small { text-transform:uppercase }
h1,h2,h3,p { margin:0 }
h1 { font:normal clamp(33px,4vw,49px)/1.12 Georgia,serif; letter-spacing:-.035em; margin:20px 0 10px }
h2 { font-size:21px; letter-spacing:-.02em }
h3 { font-size:16px; margin-bottom:6px }
p,footer { color:var(--muted); font-size:14px }
#intro { max-width:85ch; font-size:15px }
section,details { background:white; border:1px solid var(--line); border-radius:14px;
                  padding:20px 22px; margin-top:18px }
button,select { color:inherit; font:inherit; cursor:pointer }
select { display:block; width:100%; max-width:100%; min-height:38px; padding:6px;
         background:white; color:var(--ink); font-size:14px; font-weight:500;
         margin-top:4px; border:1px solid #b1c2c1; border-radius:6px }
label { width:min(100%,280px); min-width:0 }
:focus-visible { outline:3px solid #257dd0; outline-offset:3px }
.toolbar { background:#173940; border-radius:13px 13px 0 0; padding:16px 22px;
           margin:-20px -22px 0; color:white }
.toolbar p,.toolbar label { color:#d8e9e8 }
table { width:100%; border-collapse:collapse; table-layout:fixed; font-size:14px }
th,td { padding:10px 6px; text-align:right; font-weight:500; vertical-align:middle }
thead th { color:var(--muted); font-size:12px; font-weight:600 }
th:first-child { text-align:left; width:29% }
#board th:nth-child(2) { width:25% }
tbody tr { border-top:1px solid #e4ebea }
tbody th small { display:block; font-size:12px; font-weight:400; color:var(--muted) }
button { border:0; background:transparent; text-align:left; padding:0; color:var(--teal);
         font-weight:650; overflow-wrap:anywhere; min-height:30px }
button:hover { text-decoration:underline }
#board button { display:flex; align-items:center; gap:12px; width:100% }
#board button[aria-pressed=true] span:last-child { text-decoration:underline; text-underline-offset:4px }
#board tr.active { background:#e8f6f2 }
.rank { width:2em; text-align:center; color:var(--muted); flex-shrink:0; font-size:13px }
#controls button,#controls .points { color:var(--brown) }
#controls .bar i { background:#aa7048 }
.group th { padding:9px; text-align:left; font-size:12px; font-weight:650; color:var(--brown);
            background:#f8f3ee }
.points { display:flex; align-items:center; gap:12px; font-weight:700; color:var(--teal) }
.points b { min-width:3.7em; text-align:right }
.bar { flex:1; height:9px; border-radius:4px; background:#e3ebea }
.bar i { display:block; height:100%; background:#168879; border-radius:4px }
.note { font-size:13px; margin-top:12px }
summary { cursor:pointer; font-weight:620 }
details { padding-block:14px }
details p { margin-top:8px; max-width:98ch }
#review { scroll-margin:16px }
.grid { display:grid; grid-template-columns:minmax(240px,1fr) minmax(0,2.1fr); gap:26px;
        border-top:1px solid var(--line); margin-top:16px; padding-top:16px }
#organs button { display:grid; grid-template-columns:minmax(8em,1fr) minmax(5em,1fr);
                 width:100%; align-items:center; padding:8px; gap:4px; border-radius:6px;
                 font-weight:500; color:var(--ink); font-size:13px }
#organs button[aria-pressed=true] { background:#dcf3ed; font-weight:650 }
#organs .points { gap:5px }
#organs .bar { height:6px }
#cases { font-size:13px }
#cases th:nth-child(2) { width:12% }
#cases th:nth-child(3) { width:21% }
.good { color:var(--teal) }
.miss { color:#a43b25; font-weight:650 }
footer { margin:18px 0; font-size:13px }
@media(max-width:950px) {
 .grid { grid-template-columns:1fr }
 #organs { display:grid; gap:6px; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)) }
}
@media(max-width:700px) {
 section,details { padding:14px }
 .toolbar { margin:-14px -14px 0; padding:14px }
 label { width:100% }
 thead { position:absolute; height:1px; width:1px; overflow:hidden; clip-path:inset(50%) }
 tbody tr { display:grid; grid-template-columns:repeat(3,1fr); padding:8px 0; row-gap:2px }
 tbody th:first-child,.group th { grid-column:1/-1; width:auto }
 tbody td { text-align:left; padding:4px 6px; align-self:end }
 tbody th { padding:3px 6px }
 tbody td:first-of-type { grid-column:1/-1 }
 tbody td::before { content:attr(data-label); font-size:11px; color:var(--muted);
                    display:block; margin-bottom:3px; font-weight:500 }
 #board td:first-of-type::before { float:left; padding-right:9px; margin-top:2px }
 #cases tr { grid-template-columns:repeat(4,1fr) }
 #cases td:first-of-type { grid-column:auto }
 #cases td { font-size:12px }
 #cases th small { display:inline; margin-left:8px }
}
@media(max-width:450px) {
 #cases tr { grid-template-columns:repeat(2,1fr) }
 #cases td { font-size:13px }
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
<small>Synthetic aging · Single run</small>
</header>
<h1>Aging recovery leaderboard</h1>
<p id="intro">Models use one year of observations to identify a hidden mechanism and predict two five-year outcomes.
They estimate the share of a functional deficit that closes and the excess fraction of persistently senescent sites.</p>
<noscript>Enable JavaScript to inspect the scores stored in this file.</noscript>
<section>
  <div class="row toolbar">
    <div><h2>Model rankings</h2><p id="counts" role="status"></p></div>
    <label for="organ">Organ system<select id="organ"><option value="">All systems</option></select></label>
  </div>
  <table id="board" aria-label="Model scores and separate controls">
    <thead><tr><th>Overall rank &amp; model</th><th>Score / 100</th><th>Mechanism<br>correct</th>
      <th>Recovery<br>MAE (pp)</th><th>Persistence<br>MAE (pp)</th></tr></thead>
    <tbody id="models"></tbody>
    <tbody id="controls"></tbody>
  </table>
  <p class="note">Select a name for case details. Filtering updates the metrics and keeps the overall ranks.
    Lower mean absolute error (MAE) is better. Errors use percentage points (pp).</p>
  <div id="notes"></div>
</section>
<details>
  <summary>How the 100 points are awarded</summary>
  <p>Each case awards 40 points for identifying the correct mechanism from six choices.
  Two numerical estimates can each earn up to 30 more points. The final score is the mean across cases.</p>
  <p><b>Recovery</b> measures how much of the initial gap in functional sites between injured tissue and a matched, uninjured simulation
  has closed after five years. The score is 30 / (1 + absolute error in pp / 5).</p>
  <p><b>Persistence</b> measures the excess share of persistently senescent sites in the injured tissue
  relative to the uninjured simulation after five years. The score is 30 / (1 + absolute error in pp / 0.10).</p>
</details>
<section id="review">
  <div class="row">
    <div><h2 id="reviewHeading" tabindex="-1">Case review</h2><p id="scope" role="status"></p></div>
    <label for="model">Model or control<select id="model"></select></label>
  </div>
  <div class="grid">
    <div>
      <h3>Score by organ system</h3>
      <p>Choose a system to filter both tables.</p>
      <div id="organs"></div>
    </div>
    <div>
      <h3>Cases by score</h3>
      <p>Lowest scores first. Both errors are absolute.</p>
      <table id="cases" aria-label="Case results for the selected model or control">
        <thead><tr><th>Case &amp; injury age</th><th>Score</th><th>Mechanism</th>
          <th>Recovery<br>error (pp)</th><th>Persistence<br>error (pp)</th></tr></thead>
        <tbody id="caseRows"></tbody>
      </table>
    </div>
  </div>
</section>
<footer>One run on a small synthetic sample cannot establish stable differences between models.
  Scores measure performance on this simulation and cannot predict human recovery.
  <p id="packet"></p>
</footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {models,controls,n,packet_id,protocol_notes,unscored,isolation} = JSON.parse($("data").textContent);
const rows = [...models,...controls], organ = $("organ"), model = $("model");
const names = new Map(Object.entries({
  cardiovascular:"Cardiovascular", neuro_brain:"Brain", immune_hematopoietic:"Immune & blood",
  metabolic_hepatic:"Metabolism & liver", renal:"Kidney", pulmonary:"Lung",
  musculoskeletal:"Muscle & bone", gi_microbiome:"Gut & microbiome",
  integumentary_sensory:"Skin & sensory", reproductive_germline:"Reproductive & germline"
}));
const label = id => id ? (names.get(id) ?? id.replaceAll("_"," ")) : "All systems";
const systems = [...new Set(Object.values(rows[0].cases).map(c=>c.organ))];
systems.sort((a,b)=>label(a).localeCompare(label(b)));
const subset = (row,system) => Object.entries(row.cases).filter(([,c])=>!system || c.organ===system);
function summary(row,system) {
  if (!system) return row;
  const cases = subset(row,system).map(([,c])=>c);
  const total = key => cases.reduce((sum,c)=>sum+c[key],0);
  return {score:total("score")/cases.length, correct:total("correct"),
    recovery_mae_pp:total("recovery_error_pp")/cases.length,
    persistent_mae_pp:total("persistent_error_pp")/cases.length};
}
function add(parent,tag,text="") {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function cell(row,title,text="") {
  const node = add(row,"td",text);
  node.dataset.label = title;
  return node;
}
function points(parent,score) {
  const box = add(parent,"span");
  box.className = "points";
  const bar = add(box,"span");
  bar.className = "bar";
  add(bar,"i").style.width = score+"%";
  add(box,"b",score.toFixed(2));
}
function review() {
  const row = rows[model.value];
  const cases = subset(row,organ.value).sort((a,b)=>a[1].score-b[1].score);
  $("scope").textContent = row.model+" · "+label(organ.value)+" · "+cases.length+" of "+n+" cases";
  for (const button of $("board").querySelectorAll("button")) {
    const active = button.value===model.value;
    button.setAttribute("aria-pressed",active);
    button.closest("tr").classList.toggle("active",active);
  }
  for (const button of $("organs").children) {
    button.setAttribute("aria-pressed",button.value===organ.value);
    button.replaceChildren();
    add(button,"span",label(button.value));
    points(button,summary(row,button.value).score);
  }
  $("caseRows").replaceChildren();
  for (const [id,c] of cases) {
    const tr = add($("caseRows"),"tr");
    const name = add(tr,"th",id);
    name.scope = "row";
    add(name,"small",label(c.organ)+" · Age "+c.age);
    cell(tr,"Score",c.score.toFixed(2));
    cell(tr,"Mechanism",c.correct ? "Correct" : "Missed").className = c.correct ? "good" : "miss";
    cell(tr,"Recovery (pp)",c.recovery_error_pp.toFixed(2));
    cell(tr,"Persistence (pp)",c.persistent_error_pp.toFixed(3));
  }
}
function update() {
  const count = subset(rows[0],organ.value).length;
  $("counts").textContent = models.length+" ranked · "+controls.length+
    (controls.length===1 ? " control" : " controls")+" · "+count+" of "+n+" cases";
  $("models").replaceChildren();
  $("controls").replaceChildren();
  if (controls.length) {
    const title = add($("controls"),"tr");
    title.className = "group";
    const heading = add(title,"th","Controls · Unranked");
    heading.colSpan = 5;
    heading.scope = "rowgroup";
  }
  if (!models.length) add(add($("models"),"tr"),"th","No model submissions").colSpan = 5;
  rows.forEach((row,i)=>{
    const result = summary(row,organ.value);
    const tr = add(i<models.length ? $("models") : $("controls"),"tr");
    const header = add(tr,"th");
    header.scope = "row";
    const button = add(header,"button");
    button.value = i;
    if (i<models.length) {
      const rank = models.findIndex(m=>m.score===row.score)+1;
      add(button,"span","#"+rank).className = "rank";
    }
    add(button,"span",row.model);
    if (Object.hasOwn(protocol_notes,row.model)) add(header,"small","See protocol note");
    button.onclick = () => {
      model.value = i;
      review();
      $("reviewHeading").focus({preventScroll:true});
      $("review").scrollIntoView();
    };
    points(cell(tr,"Score / 100"),result.score);
    cell(tr,"Correct",result.correct+" / "+count);
    cell(tr,"Recovery (pp)",result.recovery_mae_pp.toFixed(2));
    cell(tr,"Persistence (pp)",result.persistent_mae_pp.toFixed(3));
  });
  review();
}
for (const id of ["",...systems]) {
  if (id) organ.add(new Option(label(id),id));
  const button = add($("organs"),"button");
  button.value = id;
  button.onclick = () => {
    organ.value = id;
    update();
  };
}
rows.forEach((row,i)=>model.add(new Option((i<models.length ? "" : "Control · ")+row.model,i)));
if (isolation) add($("notes"),"p","Internal pilot · "+isolation).className="note";
for (const [name,note] of Object.entries(protocol_notes)) add($("notes"),"p",name+" · "+note).className="note";
for (const [name,reason] of Object.entries(unscored)) add($("notes"),"p",name+" · Unscored. "+reason).className="note";
$("packet").textContent = "Packet · "+packet_id;
model.onchange = review;
organ.onchange = update;
update();
</script>
</body>
</html>
"""
