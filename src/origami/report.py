"""Portable HTML. No analytics, external assets, or raw examples."""

import json
from html import escape


def render(r, out):
    recipe = r["recipe"]
    cfg = recipe["config"]
    s = recipe["sources"]
    labels = r["skills"]
    tests = r["tests"]
    short = cfg["pilot"]
    fmt = lambda x: f"{x:+.3f}"

    def cell(t):
        return f"<td>{escape(str(t))}</td>"

    def table(cols, rows):
        return (
            '<div class="scroll"><table><thead><tr>'
            + "".join("<th>" + escape(str(t)) + "</th>" for t in cols)
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )

    def row(items, active=False):
        return (
            "<tr"
            + (' class="chosen"' if active else "")
            + ">"
            + "".join(cell(t) for t in items)
            + "</tr>"
        )

    def heat(x, scale):
        hue = "3,125,111" if x >= 0 else "199,78,39"
        return f'<td style="background:rgba({hue},{0.035 + 0.27 * abs(x) / scale:.3f})">{fmt(x)}</td>'

    mat = r["singles"]
    scale = max(1e-12, max(abs(x) for row_ in mat for x in row_))
    grid = table(
        ["Capability", *s],
        [
            "<tr>" + cell(name) + "".join(heat(v[j], scale) for v in mat) + "</tr>"
            for j, name in enumerate(labels)
        ],
    )
    from .geometry import geometry

    geo = geometry(r)
    details = ""
    if geo["pairs"]:
        rows = []
        for e in geo["pairs"]:
            rows.append(
                row(
                    [
                        e["left"] + " + " + e["right"],
                        f"{e['distance']:.4f}",
                        fmt(e["mean_residual"]),
                        *map(fmt, e["residual"]),
                    ]
                )
            )
        details = (
            "<section><h2>How sources interact</h2><p>Distance measures how differently the two sources affect skills when trained separately. The other columns show the extra gain from a 50/50 batch over the average of those separate effects. A negative value indicates less benefit than predicted by addition.</p>"
            + table(["Pair", "Distance", "Weighted extra", *labels], rows)
            + "</section>"
        )
    gate = table(
        [
            "Policy",
            "Batch counts",
            "Utility ↑",
            "Worst gain ↑",
            "Forecast MAE ↓",
            "Guard",
        ],
        [
            row(
                [
                    key,
                    " / ".join(map(str, v["counts"])),
                    fmt(v["utility"]),
                    fmt(min(v["gain"])),
                    f"{v['forecast_mae']:.3f}",
                    ("pass" if v["safe"] else "blocked")
                    if cfg["max_harm"] is not None
                    else "off",
                ],
                key == recipe["policy"],
            )
            for key, v in r["gate"].items()
        ],
    )
    test = ""
    if tests:
        test = table(
            ["Policy", "Loss ↓", "Utility ↑", "Worst gain ↑", *labels],
            [
                row(
                    [
                        key,
                        f"{v['mean']:.4f}",
                        fmt(v["utility"]),
                        fmt(min(v["gain"])),
                        *map(fmt, v["gain"]),
                    ],
                    key == "selected",
                )
                for key, v in tests.items()
            ],
        )
        test = (
            "<section><h2>Held-out performance</h2><p>Weighted loss and gains from the starting model. The selected policy was locked before scoring. Repeated recipes reuse the same run.</p>"
            + test
            + "</section>"
        )
    counts = recipe["counts"]
    warning = ""
    if cfg["steps"] > short:
        warning = f"<aside>Forecasts cover {short} updates. The final budget is {cfg['steps']}. Rankings can change with more training.</aside>"
    if tests and not tests["selected"]["within_tolerance"]:
        warning += "<aside>The selected model exceeded your harm tolerance on the test split. Review the losses before use.</aside>"
    if sum(counts) and min(counts) == 0:
        warning += "<aside>At least one source receives zero training rows. Check whether that fits your goal.</aside>"
    p = ["#0f7770", "#6557c4", "#c47726", "#4785bc", "#973f76", "#658333"]
    bar = "".join(
        f'<span style="background:{p[i]};flex:{w}"></span>'
        for i, w in enumerate(counts)
        if w
    )
    key = "".join(
        f'<span><i style="background:{p[i]}"></i>{escape(label)} <b>{n}/{cfg["batch"]}</b></span>'
        for i, (label, n) in enumerate(zip(s, counts))
    )
    controls = "".join(
        f'<label>{escape(name)} <output id="v{i}"></output><input aria-label="{escape(name)} share" type="range" min="0" max="100" step="any" value="{100 * n / cfg["batch"]:.8f}" id="s{i}"></label>'
        for i, (name, n) in enumerate(zip(s, counts))
    )
    data = json.dumps(
        dict(S=mat, P=r["pairs"], weights=r["weights"], risk=cfg["risk"]),
        allow_nan=False,
    )
    target = "Plan only" if not tests else "Tested"
    note = (
        "No model update"
        if not sum(counts)
        else recipe["policy"].capitalize() + " sampling"
    )
    n_calls = sum(x["steps"] for x in r["calls"])
    info = recipe["info"]
    title = escape(str(info.get("model", "Local experiment")))
    loss = escape(str(info.get("loss", "User-supplied loss")))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ORIGAMI · {title}</title>
<style>{CSS}</style>
<main><header><div><svg width="31" height="29" viewBox="0 0 32 29" aria-hidden="true"><path fill="#0d766c" d="M1 2L30 14 11 17Z"/><path fill="#8171d7" d="M11 17L30 14 7 28Z"/><path fill="#1c3042" d="M18 7L27 0 30 12Z"/></svg> ORIGAMI</div><small>LOCAL EXPERIMENT &nbsp; / &nbsp; {target.upper()}</small></header>
<div class="lead"><small>{title} &nbsp; · &nbsp; SEED {cfg["seed"]}</small>
<h1>{note}</h1><p>{escape(recipe["reason"])}</p><div class="bar">{bar}</div><div class="legend">{key}</div></div>
<div class="facts"><div><b>{r["grid_size"]:,}</b>Mixes considered</div><div><b>{r["planning_steps"]}</b>Planning updates</div><div><b>{recipe["steps"]}</b>Selected updates</div><div><b>{n_calls}</b>All updates</div></div>
{warning}{test}<section><h2>What each source teaches</h2><p>Measured change after {short} updates on one source. <strong>Green</strong> means lower loss. <em>Orange</em> means a regression. Units are {loss}.</p>{grid}<p style="margin:16px 0 0">Effective dimensions of the centered response profiles &nbsp; <b>{geo["effective_rank"]:.2f}</b> of {min(len(labels), len(s) - 1)} possible. Small samples can distort this estimate.</p></section>{details}
<section><h2>Explore a training mix</h2><p>Change the relative weights to forecast capability gains at {short} updates. The controls normalize automatically. This calculation leaves the saved model and recipe unchanged.</p>
<div class="lab"><div>{controls}<button id="reset">Reset weights</button></div><div><div id="summary" role="status"></div>
{table(["Capability", "Additive", "With pairs"] if r["pairs"] else ["Capability", "Additive"], ["<tr>" + cell(a) + '<td id="a' + str(j) + '"></td>' + ('<td id="p' + str(j) + '"></td>' if r["pairs"] else "") + "</tr>" for j, a in enumerate(labels)])}</div></div></section>
<section><h2>Validation decisions</h2><p>Counts follow the source order above. Utility blends weighted average gain with {cfg["risk"]:.0%} worst-capability gain. Forecast error compares the fitted response surface with a separate validation split.</p>{gate}</section>
<footer>Recipe digest &nbsp; {r["recipe_sha256"][:20]} &nbsp; · &nbsp; {r["seconds"]:.1f} seconds elapsed &nbsp; · &nbsp; ORIGAMI {r["version"]}</footer>
</main><script>const d={data};{JS}</script></html>"""
    out.write_text(html, encoding="utf8")


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#172c40;font:15px/1.55 system-ui,sans-serif}
main{max-width:1090px;margin:auto;padding:25px 4% 40px}header,header div,.legend,.facts,.bar{display:flex;align-items:center}
header{justify-content:space-between;margin-bottom:30px}header div{gap:10px;letter-spacing:3px;font-weight:800}
small{font-size:11px;letter-spacing:1.3px;font-weight:700;color:#52657a}
.lead,section{padding:26px 30px;background:white;border:1px solid #dde4ec;border-radius:16px}
.lead{background:#162e42;color:white;border:0}.lead p,.lead small{color:#c1d3dd}
h1{font-size:clamp(26px,4vw,42px);letter-spacing:-1.5px;margin:4px 0 0}h2{font-size:22px;letter-spacing:-.65px;margin:0}
p{margin:4px 0 19px;color:#506379;max-width:85ch}.bar{height:13px;gap:3px;border-radius:4px;overflow:hidden}.bar span{height:100%}
.legend{gap:10px 22px;flex-wrap:wrap;font-size:13px;margin-top:13px}.legend i{display:inline-block;width:11px;height:11px;margin-right:6px;border-radius:3px}
.facts{display:grid;grid-template-columns:repeat(4,1fr);padding:22px 0;color:#53657b;font-size:13px}.facts div{padding-left:17px;border-left:2px solid #d4dce4}
.facts b{font-size:25px;display:block;color:#172c40}aside{background:#fff3da;padding:12px 18px;border-left:3px solid #c47726;margin:0 0 12px}
section{margin-top:17px}table{border-collapse:collapse;width:100%;text-align:right;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:10px 13px;border-bottom:1px solid #e6ebef;white-space:nowrap}th:first-child,td:first-child{text-align:left;font-weight:600}
th{color:#485f74;background:#f4f7fa}td{color:#152e42}.scroll{overflow-x:auto}.chosen{background:#e1f4ee}
strong{color:#007068}em{color:#b35128;font-style:normal;font-weight:700}
.lab{display:grid;grid-template-columns:1fr 1.5fr;gap:36px}.lab>div{min-width:0}label{display:block;margin-bottom:12px;font-size:14px}
output{float:right;font-weight:700}input{width:100%;accent-color:#126f69;display:block;margin-top:6px}
button{background:#172e42;border:none;color:white;border-radius:8px;padding:10px 15px;cursor:pointer}
#summary{font-weight:650;margin-bottom:12px;color:#5147a0}footer{font-size:12px;color:#53657b;padding:22px 0;overflow-wrap:anywhere}
@media(max-width:700px){.facts{grid-template-columns:1fr 1fr;gap:15px}.lab{grid-template-columns:1fr}section,.lead{padding:18px}small{font-size:9px}header small{text-align:right;max-width:43%}}
@media print{body{background:white}section{break-inside:avoid}.scroll{overflow:visible}td,th{padding:5px;font-size:10px}*{print-color-adjust:exact}}
"""
JS = """
const el=id=>document.getElementById(id), inputs=d.S.map((_,i)=>el('s'+i));
const signed=x=>(x>0?'+':'')+x.toFixed(3);
function show(){
 const raw=inputs.map(x=>Number(x.value)), total=raw.reduce((a,b)=>a+b,0);
 const w=raw.map(x=>total?x/total:1/raw.length);
 w.forEach((x,i)=>el('v'+i).textContent=(100*x).toFixed(1)+'%');
 const z=d.weights.map((_,k)=>{
   let g=w.reduce((a,x,i)=>a+x*d.S[i][k],0);
   el('a'+k).textContent=signed(g);
   for(const {i,j,gain} of d.P)g+=4*w[i]*w[j]*(gain[k]-(d.S[i][k]+d.S[j][k])/2);
   if(d.P.length)el('p'+k).textContent=signed(g);
   return g;
 });
 const u=(1-d.risk)*z.reduce((a,x,k)=>a+x*d.weights[k],0)+d.risk*Math.min(...z);
 el('summary').textContent=(total?'':'Equal shares · ')+'Forecast utility '+signed(u);
}
inputs.forEach(x=>x.oninput=show);
el('reset').onclick=()=>{inputs.forEach(x=>x.value=x.defaultValue);show()};show();
"""
