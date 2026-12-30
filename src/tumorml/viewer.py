"""Render only the published cohort's row codes and model contributions."""

import json

from .data import MARKERS


def case_viewer(frame, cutoff):
    rows = [
        [
            int(idx),
            row.outcome,
            row.score,
            row.base,
            [row["phi_" + m] for m in MARKERS],
            [row["value_" + m] for m in MARKERS],
            [int(row["flag_" + m]) for m in MARKERS],
        ]
        for idx, row in frame.iterrows()
    ]
    data = json.dumps(
        {"rows": rows, "markers": MARKERS, "threshold": cutoff}, allow_nan=False
    ).replace("<", r"\u003c")
    return (
        """
<div class="viewer"><h3>逐例查看贡献</h3>
<label>分组 <select id="group"></select></label>
<label>公开数据行号 <select id="case"></select></label>
<p aria-live="polite" id="result"></p>
<div class="scroll"><table><thead><tr><th>肿标</th><th>处理后值</th><th>原表标记</th><th>负向 ← 贡献 → 正向</th><th>SHAP</th></tr></thead><tbody id="contrib"></tbody></table></div>
<p>AFP、CEA 单位为 ng/mL，另两项为 U/mL。贡献以对数几率表示，正值提高评分。图中的处理后值可能是截取边界。</p>
</div>
<script>
(() => {
 const data = """
        + data
        + """;
 const group=document.getElementById('group'), item=document.getElementById('case');
 const body=document.getElementById('contrib'), result=document.getElementById('result');
 const labels={FN:'漏检',FP:'误报',TP:'真阳性',TN:'真阴性'};
 for(const [code,label] of Object.entries(labels)){
   const n=data.rows.filter(r=>r[1]===code).length;
   if(n) group.add(new Option(label+' ('+n+')',code));
 }
 function render(){
   const [id,code,score,base,phi,values,flags]=data.rows.find(r=>r[0]===Number(item.value));
   const margin=phi.reduce((a,b)=>a+b,base);
   result.textContent='行号 '+id+' · '+labels[code]+' · 基线 '+base.toFixed(3)+' → 总对数几率 '+margin.toFixed(3)+' · 评分 '+score.toFixed(4)+' · 判阳阈值 '+data.threshold.toFixed(4);
   body.replaceChildren();
   const max=Math.max(...phi.map(Math.abs),0.000001);
   phi.forEach((p,i)=>{
     const row=body.insertRow();
     row.insertCell().textContent=data.markers[i];
     row.insertCell().textContent=values[i].toFixed(3);
     row.insertCell().textContent=['范围内','低于下限','高于上限'][flags[i]];
     const cell=row.insertCell(), bar=document.createElement('div');
     const width=Math.abs(p)/max*50;
     cell.style.background='linear-gradient(90deg,transparent 49.6%,#b9c5c7 49.6% 50.4%,transparent 50.4%)';
     bar.style.cssText='height:12px;width:'+width+'%;margin-left:'+(p<0?50-width:50)+'%;background:'+(p<0?'#1172b9':'#d92456');
     cell.append(bar);
     row.insertCell().textContent=(p>=0?'+':'')+p.toFixed(4);
   });
 }
 function update(){
   item.replaceChildren();
   for(const r of data.rows) if(r[1]===group.value) item.add(new Option(r[0],r[0]));
   render();
 }
 group.onchange=update; item.onchange=render; update();
})();
</script>"""
    )
