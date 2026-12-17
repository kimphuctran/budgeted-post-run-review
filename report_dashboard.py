"""Generate a self-contained HTML dashboard from a completed quick replay."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

METRICS = ("cost", "detection_cost", "review_cost", "switch_cost", "reviews", "switches")


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {**row, **{key: float(row[key]) for key in METRICS}}
            for row in csv.DictReader(stream)
        ]


def build_report(run_dir: Path, output: Path) -> None:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    by_schema = read_rows(run_dir / "schema_summary.csv")
    sections = {"Overall": read_rows(run_dir / "summary.csv")}
    for row in by_schema:
        sections.setdefault(row["schema"], []).append(row)
    for name, rows in sections.items():
        policies = [row["policy"] for row in rows]
        if len(policies) != len(set(policies)) or not {
            "planning_no_review", "planning_selective_review", "regime_oracle"
        }.issubset(policies):
            raise ValueError(f"{name}: incomplete or duplicate policy results")
        for row in rows:
            if not all(math.isfinite(row[k]) and row[k] >= 0 for k in METRICS):
                raise ValueError(f"{name}: invalid metric")
            if not math.isclose(row["cost"], sum(row[k] for k in METRICS[1:4]), rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(f"{name}: inconsistent cost decomposition")
            if row["reviews"] > config["config"]["budget"] + 1e-8:
                raise ValueError(f"{name}: review budget exceeded")
    data = json.dumps({"sections": sections, "campaigns": config["campaigns"],
                       "tasks": len(config["task_ids"]), "horizon": config["config"]["horizon"],
                       "budget": config["config"]["budget"]}, allow_nan=False).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__REPORT_DATA__", data), encoding="utf-8")


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Adaptive control-chart selection | Replay report</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f8;color:#142c40;font:16px/1.5 system-ui,sans-serif}
header{background:#132d43;color:#fff;padding:22px max(4vw,24px);display:flex;justify-content:space-between;align-items:center;gap:20px}
header b{font-size:17px} header span{color:#c4d6e5;font-size:14px}
main{max-width:1440px;margin:auto;padding:28px 32px 32px} h1{font-size:32px;line-height:1.15;letter-spacing:-.7px;margin:0 0 8px}h2{font-size:20px;margin:0}
p{margin:0}.subtitle{color:#516779;font-size:15px}.top{display:flex;justify-content:space-between;align-items:end;gap:18px;margin-bottom:22px}.field{font-size:13px;font-weight:650;display:grid;gap:5px}
select{font:inherit;color:#142c40;padding:9px 36px 9px 12px;border:1px solid #bccbd5;border-radius:7px;background:white;min-width:220px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}.card,.panel{background:#fff;border:1px solid #d5e0e8;border-radius:12px;padding:18px 20px}
.kicker{font-size:13px;color:#516779}.value{font-size:31px;line-height:1.25;font-weight:700;font-variant-numeric:tabular-nums;margin:5px 0}.card small{color:#526a7c;font-size:12px}.accent{color:#087d79}
.panel{padding:21px 24px}.panelhead{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:16px}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:#526a7c}.dot{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}.detection{background:#287b92}.review{background:#dc9a37}.switch{background:#b89fce}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}th{text-align:left;color:#516779;font-size:12px;font-weight:650;border-bottom:1px solid #cbd9e2;padding:8px 10px}td{padding:9px 10px;border-bottom:1px solid #e6edf2}td.num,th.num{text-align:right}td:first-child{width:26%}td:nth-child(2){width:43%}.bar{height:16px;background:#edf2f5;border-radius:4px;display:flex;overflow:hidden}.segment{height:100%}.selected{background:#e8f5f1;font-weight:650}.oracle{color:#657b8c}tfoot td{border:0;font-size:12px;color:#526a7c}
.note{margin-top:17px;border-left:3px solid #8a9fad;background:#e6edf3;padding:11px 15px;color:#445b70;font-size:13px}.foot{margin-top:12px;color:#607587;font-size:12px}
@media(max-width:850px){.top,.panelhead{align-items:flex-start;flex-direction:column}.cards{grid-template-columns:repeat(2,1fr)}main{padding:20px 14px}.panel{overflow-x:auto}table{min-width:670px}}
</style>
</head>
<body>
<header><b>Adaptive control-chart selection</b><span>Kim Phuc Tran · Research replay</span></header>
<main>
<div class="top"><div><h1>Budgeted post-run review</h1><p class="subtitle" id="scope"></p></div><label class="field" for="schema">Data schema<select id="schema"></select></label></div>
<div class="cards">
<div class="card"><div class="kicker">Selective review · mean cost</div><div class="value accent" id="selective"></div><small>Planning with selective review</small></div>
<div class="card"><div class="kicker">No review · mean cost</div><div class="value" id="baseline"></div><small>Planning without review</small></div>
<div class="card"><div class="kicker">Reviews used per campaign</div><div class="value" id="reviews"></div><small id="budget-label"></small></div>
<div class="card"><div class="kicker">Cost difference vs. no review</div><div class="value" id="delta"></div><small>Selective minus no review</small></div>
</div>
<section class="panel">
<div class="panelhead"><div><h2>Policy comparison</h2><p class="subtitle">Mean costs per campaign · lower is better</p></div>
<div class="legend"><span><i class="dot detection"></i>Detection</span><span><i class="dot review"></i>Review</span><span><i class="dot switch"></i>Switching</span></div></div>
<table><thead><tr><th>Policy</th><th id="scale">Cost (from zero)</th><th class="num">Total cost</th><th class="num">Reviews</th><th class="num">Switches</th></tr></thead><tbody id="results"></tbody></table>
<p class="foot">Oracle uses the simulated true regime; it is a benchmark, not an available operating policy.</p>
</section>
<p class="note">This dashboard reports a small synthetic quick replay, not the full published study. Differences are descriptive; no statistical superiority is inferred.</p>
</main>
<script id="report-data" type="application/json">__REPORT_DATA__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("report-data").textContent);
const el=id=>document.getElementById(id);
const names={fixed_no_review:"Fixed chart · no review",myopic_no_review:"Myopic · no review",planning_no_review:"Planning · no review",myopic_periodic_review:"Myopic · periodic",planning_periodic_review:"Planning · periodic",planning_random_review:"Planning · random",planning_early_review:"Planning · early",planning_selective_review:"Planning · selective",regime_oracle:"Regime oracle"};
const schemaNames={Overall:"All schemas",continuous_univariate:"Continuous · univariate",continuous_multivariate:"Continuous · multivariate",binomial_univariate:"Binomial · univariate",poisson_univariate:"Poisson · univariate",multinomial_multivariate:"Multinomial · multivariate"};
for(const name of Object.keys(data.sections)){const option=document.createElement("option");option.value=name;option.textContent=schemaNames[name]||name;el("schema").append(option)}
const fmt=(n,d=4)=>n.toFixed(d);
function render(){
  const name=el("schema").value,rows=data.sections[name],byPolicy=Object.fromEntries(rows.map(r=>[r.policy,r]));
  const s=byPolicy.planning_selective_review,b=byPolicy.planning_no_review;
  el("scope").textContent=data.tasks+" synthetic tasks · "+data.campaigns+" campaigns per task · "+data.horizon+" runs per campaign · "+data.budget+" reviews maximum";
  el("selective").textContent=fmt(s.cost);el("baseline").textContent=fmt(b.cost);el("reviews").textContent=fmt(s.reviews,3)+" / "+data.budget;
  el("budget-label").textContent="Mean reviews / hard budget";
  const delta=s.cost-b.cost;el("delta").textContent=(delta>0?"+":"")+fmt(delta,5);
  const max=Math.max(...rows.map(r=>r.cost),1e-12);el("scale").textContent="Cost (0–"+fmt(max,3)+")";
  el("results").replaceChildren();
  for(const r of rows){
    const tr=document.createElement("tr");if(r.policy==="planning_selective_review")tr.className="selected";else if(r.policy==="regime_oracle")tr.className="oracle";
    const cell=(value,cls)=>{const td=document.createElement("td");if(cls)td.className=cls;td.textContent=value;tr.append(td);return td};
    cell(names[r.policy]||r.policy);const bar=document.createElement("div");bar.className="bar";bar.setAttribute("role","img");bar.setAttribute("aria-label","Cost "+fmt(r.cost));
    for(const [key,cls] of [["detection_cost","detection"],["review_cost","review"],["switch_cost","switch"]]){const seg=document.createElement("span");seg.className="segment "+cls;seg.style.width=(100*r[key]/max)+"%";seg.title=key+": "+fmt(r[key]);bar.append(seg)}
    const td=cell("");td.append(bar);cell(fmt(r.cost),"num");cell(fmt(r.reviews,3),"num");cell(fmt(r.switches,3),"num");el("results").append(tr);
  }
}
el("schema").addEventListener("change",render);render();
</script>
</body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/replay-dashboard.html"))
    args = parser.parse_args()
    build_report(args.run_dir, args.output)
