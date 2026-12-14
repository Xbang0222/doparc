const doc=JSON.parse($("data").textContent),groups=doc.groups;
const embedded=false;
if(!embedded)document.body.classList.add("web");
const suites={calendar:"手机实录 · 仅日期与间隔",field:"日食环境录音",us50:"美国 50 州 · 实录",transfer:"6 月 21 日 18 UTC · 开发回放",hold:"6 月 21 日 22 UTC · 留出回放",demo:"离线演示",user:"自有录音"};
const methods={trace:"人工描线",motion:"到达时间模型",harmonic:"谐波加权",autotrace:"自动描线",coherent:"连续音调增强",dense:"密集网格",broad:"放宽航速范围",ridge:"局部频谱对比",v1:"原始频谱",explore:"探索 · 位置与谐波",date:"前 6 万组",full:"全部初筛组"};
const failures={insufficient_distinct_tracks:"两架不同飞机的留出证据不足",spatially_ambiguous:"远处仍有接近的候选，或缺少远处对照",ambiguous_time_or_location:"其他时间或位置的解释也很接近",grid_boundary:"最优点落在搜索边界",no_coverage:"航迹无法同时覆盖两个窗口"};
const label=g=>[suites[g.suite]||g.suite,g.name,methods[g.profile]||g.profile].join(" / ");
const unique=a=>[...new Set(a)];
const safe=(o,k)=>Object.hasOwn(o,k)?o[k]:k;
let group=groups[0],current=doc.initial_pair||group.cases[0].pair,tab="inspect",selectedRows=[],active=null;
function options(id,items,value){
 const n=$(id);
 n.replaceChildren(...items.map(([key,name])=>new Option(name,String(key))));
 n.value=String(value);
 n.disabled=items.length<2;
}
function table(head,rows){
 return '<table><thead><tr>'+head.map(v=>'<th scope="col">'+esc(v)+'</th>').join("")+'</tr></thead><tbody>'+
 rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
}
const metric=(name,value,foot,tone="")=>'<div class="metric"><span>'+esc(name)+'</span><strong class="'+tone+'">'+esc(value)+'</strong><small>'+esc(foot)+'</small></div>';
const pass=(g,r)=>knownBad(g,r)?"已知误放行":r.accepted?"规则通过":"拒答";
function summarize(g){
 const rows=g.cases,standard=rows.filter(r=>r.same_site!==false&&"error_m" in r);
 const e=standard.map(r=>r.error_m).filter(finite),n=standard.length;
 return {n,e,count:rows.length,small:e.filter(d=>d<=250).length,hit:e.filter(d=>d<=1000).length,
         passed:rows.filter(r=>r.accepted).length,bad:rows.filter(r=>knownBad(g,r)).length,
         labelled:standard.some(r=>finite(r.matched)||typeof r.tracks_correct==="boolean"),
         joint:standard.filter(r=>r.joint_hit===true).length,
         two:standard.filter(r=>r.matched===2||r.tracks_correct).length,med:median(e),p90:percentile(e,.9)};
}
function numbers(g){
 const a=summarize(g),n=a.count;
 const paired=g.cases.length===1&&finite(g.cases[0].time_error_s);
 const timed=g.cases.filter(r=>finite(r.time_error_s)).map(r=>r.time_error_s);
 const calendar=g.suite==="calendar";
 const summary=a.n?[
  metric("首选 ≤ 1 km",a.hit+" / "+a.n,a.small+" 组在 250 m 内","sea"),
  metric("首选中位误差",distance(a.med),a.e.length+" 组有可比真值"),
  calendar?metric("时间与位置联合命中",a.joint+" / "+a.n,"两机正确 · 1 km 内 · 30 秒内"):
  paired?metric("起始时刻误差",num(g.cases[0].time_error_s,3)+" s","共享一个起点"):metric("首选 P90 误差",distance(a.p90),"包含远距离误配","warm")
 ]:[
  metric("样本数量",n,"无可比位置真值"),
  metric("两段均支持",g.cases.filter(r=>r.supported===2).length+" / "+n,"独立留出检验"),
  metric("拒答",n-a.passed+" / "+n,"按本组原规则")
 ];
 summary.push(metric("规则放行",a.passed+" / "+n,a.bad?"其中 "+a.bad+" 组已知误放行":"不等于已验证地点",a.bad?"red":""));
 $("numbers").innerHTML=summary.join("");
 $("note").textContent=g.note+(calendar?" 时间误差中位数 "+(timed.length?num(median(timed),1)+" 秒":"无数据")+"。":"");
}
function chosen(g){
 const filter=$("filter").value;
 return g.cases.filter(r=>({all:true,false:knownBad(g,r),pass:r.accepted,reject:!r.accepted,
    near:finite(r.error_m)&&r.error_m<=1000,far:r.error_m>1000,mixed:r.same_site===false})[filter]);
}
function jump(g,n=current,reset=true){
 group=g;current=n;
 if(reset)$("filter").value="all";
 options("suite",unique(groups.map(v=>v.suite)).map(k=>[k,safe(suites,k)]),g.suite);
 const pool=groups.filter(v=>v.suite===g.suite);
 options("kind",unique(pool.map(v=>v.kind)).map(k=>[k,pool.find(v=>v.kind===k).name]),g.kind);
 options("profile",pool.filter(v=>v.kind===g.kind).map(v=>[v.profile,safe(methods,v.profile)]),g.profile);
 numbers(g);
 selectedRows=chosen(g);
 const rows=selectedRows;
 $("empty").hidden=!!rows.length;
 $("detail").hidden=$("overview").hidden=!rows.length;
 if(!rows.length){active=null;return;}
 const first=rows.find(r=>r.pair===current)||rows[0];
 current=first.pair;
 options("pair",rows.map(r=>[r.pair,"第 "+pairID(r.pair)+" 组"]),current);
 const hasError=rows.some(r=>finite(r.error_m));
 $("plotTitle").textContent=hasError?"首选误差 · 对数刻度":"留出验证支持的片段数";
 $("overviewKey").textContent=hasError?"绿 ≤ 1 km　橙 > 1 km　红圈为误放行":"外圈代表规则放行";
 $("overviewText").textContent="显示 "+rows.length+" / "+g.cases.length+" 组。点击圆点检查。"+
    (rows.some(r=>r.same_site===false)?" × 为异址。":"")+" 上方统计始终覆盖本实验全组。";
 $("raw").innerHTML=table(["组号","首选误差","前 20 最小误差","两机均匹配","留出支持","远处分差","判断"],
 rows.map(r=>['<button class="link" data-show="'+r.pair+'">'+pairID(r.pair)+'</button>',r.same_site===false?"异址":distance(r.error_m),
 distance(r.best_20_m),r.matched!=null?(r.matched===2?"是":"否"):r.tracks_correct!=null?(r.tracks_correct?"是":"否"):"—",
 r.supported+"/2",num(r.far_gap,4),pass(g,r)]));
 $("raw").querySelectorAll("[data-show]").forEach(el=>el.onclick=()=>selectCase(Number(el.dataset.show)));
 selectCase(current);
}
function figOptions(){return {model:$("model").checked,split:$("split").checked};}
function drawPictures(){
 if(!active||tab!=="inspect")return;
 $("pictures").querySelectorAll("canvas").forEach(canvas=>{
  const data=active.charts[Number(canvas.dataset.index)];
  if(!data||!canvas.clientWidth)return;
  const draw=x=>spectrum(canvas,data,{...figOptions(),hover:x});
  draw();
  canvas.onpointermove=e=>draw(e.clientX-canvas.getBoundingClientRect().left);
  canvas.onpointerleave=()=>draw();
 });
}
function showEvidence(g,r){
 const isDay=Array.isArray(r.stats);
 const isTrace=isDay||r.charts.some(c=>c?.measured_hz)||r.checks.some(c=>"holdout" in c);
 $("evidenceTitle").textContent=isTrace?"人工描线与预测":"录音与预测";
 $("pictures").innerHTML=r.charts.map((d,i)=>{
  const c=r.checks[i],name="录音 "+(i===0?"A":"B");
  return '<figure>'+(d?'<canvas data-index="'+i+'" role="img" aria-label="'+name+' 的时间频率图与预测轨迹"></canvas>':'<p>无法唯一确定航段，省略此图。</p>')+
    '<figcaption><b>'+name+'</b><span>'+num(c.hz,1)+' Hz</span><strong class="'+(c.supported?"sea":"warm")+'">'+(c.supported?"留出支持":"未获支持")+'</strong></figcaption></figure>';
 }).join("")||"<p>本组没有可画的候选，已保留在统计分母里。</p>";
 $("saveFigure").disabled=!r.charts.some(Boolean);
 drawPictures();
 $("explain").textContent=(isTrace?"青色点为人工描线。":"亮色为实测频谱。拟合与留出片段分别扣除背景，颜色从 0 至 15 dB，超过上限同色。")+
  "橙色虚线为第一名的预测，蓝色为留出区，深色窄带为隔离区。横轴为相对录音起点的秒数。";
 const heading=isTrace?["录音","拟合误差","留出误差","支持"]:["录音","拟合分","留出增量","对比值","支持"];
 const testRows=r.checks.map((c,i)=>[i===0?"A":"B",...(isTrace?[num(100*c.train,2)+"%",num(100*c.holdout,2)+"%"]:
  [num(c.train_db),num(c.holdout_excess_db)+" dB",num(c.contrast)]),c.supported?"是":"否"]);
 $("tests").innerHTML='<h2>留出证据</h2><div class="scroll">'+table(heading,testRows)+'</div><p>'+
 (isTrace?"每段拟合和留出的相对均方根误差都要 ≤ 2%。":"预测主峰需比 48 条移调曲线的中位数高 ≥ 1 dB，标准化对比值 ≥ 2.5。"
 +(g.params.plan?.harmonic_weight?"拟合分含谐波奖励。":""))+"</p>";
 const gap=num(r.far_gap,5),threshold=g.params?.cfg?.margin??.05;
 $("rivals").innerHTML='<div class="row"><h2>远端竞争</h2><strong class="'+(r.far_gap>threshold?"sea":"warm")+'">差值 '+gap+'</strong></div>'+
 '<div class="mini" id="rivalPlot"></div><p>横轴为与首选的距离（对数）。'+(isDay?"纵轴为损失，越低越好。距离 ≥ 1 km 或时间差 > 30 s 的候选参与相对分差。":"纵轴为拟合分，越高越好。图中只画最终候选，分差另计各阶段的远处对手。")+
 ' 需大于 '+esc(threshold)+'。</p>';
 if(r.rivals.length)competition($("rivalPlot"),r.rivals,isDay);
 const stats=r.stats,stages=isDay?stats:stats.stages;
 $("stats").innerHTML=(isDay?"":'<p>首轮共同网格 '+integer(stats.shared_cells)+' · 有效双机网格 '+integer(stats.distinct_cells)+' · 检索耗时 '+num(stats.seconds??stats.coarse_s,2)+' 秒</p>')+
 (isDay?table(["空间步长 / m","时间步长 / s","候选组","有效组","计算点","耗时 / s"],stages.map(s=>[esc(s.spacing_m),esc(s.step_s),integer(s.groups),integer(s.valid),integer(s.points),num(s.seconds)])):
 table(["细化步长 / m","起点","有效候选"],(stages||[]).map(s=>[esc(s.step_m),integer(s.seeds),integer(s.valid)])));
}
function selectCase(n){
 current=n;
 const g=group,r=selectedRows.find(v=>v.pair===n);
 if(!r)return;
 active=r;
 $("pair").value=String(n);
 $("prev").disabled=selectedRows[0]===r;
 $("next").disabled=selectedRows.at(-1)===r;
 $("decision").textContent=pass(g,r);
 $("decision").className=knownBad(g,r)?"red":r.accepted?"blue":"warm";
 $("raw").querySelectorAll("[data-show]").forEach(el=>el.closest("tr").classList.toggle("chosen",Number(el.dataset.show)===n));
 errorPlot($("dots"),g,selectedRows,n,selectCase);
 const text=[];
 if(r.same_site===false)text.push("两段录音来自不同地点，没有共同真值。");
 else if(finite(r.error_m))text.push("首选误差 "+distance(r.error_m)+"。");
 else if(g.kind==="background")text.push("本组只含背景，没有飞机信号。");
 else if(!r.rivals.length)text.push("没有共同候选。");
 else text.push("没有位置真值，无法报告实际误差。");
 if(r.reused)text.push("本组在首轮演示中用过，不能算新样本。");
 if(typeof r.joint_hit==="boolean")text.push(r.joint_hit?"两机、位置和时间都命中。":"未同时命中两机、位置和时间。");
 if(finite(r.matched))text.push("命中 "+r.matched+" / 2 架飞机。");
 if(finite(r.time_error_s))text.push("起始时刻相差 "+num(r.time_error_s,3)+" 秒。");
 if(knownBad(g,r))text.push("本次通过了规则，但与已知条件矛盾。");
 else if(r.accepted)text.push("通过原规则，仍需独立验证。");
 else text.push("证据不足，保留排名供复核。");
 const reasons=r.reasons.map(k=>safe(failures,k));
 if(r.audit&&r.error_m>1000)reasons.push(r.audit.in_bank<2?"事后核对发现至少一架目标飞机未进入候选库":
  r.audit.usable?(r.audit.advantage<0?"事后核对时，真值附近的正确航班组合得分仍较低":"事后核对时，真值附近存在更高分，需检查剪枝"):"事后核对时，目标航段覆盖不足");
 $("caseText").style.borderColor=knownBad(g,r)?"var(--red)":r.accepted?"var(--blue)":"var(--warm)";
 $("caseText").innerHTML="<strong>"+esc(text.join(" "))+"</strong>"+(reasons.length?"<p>"+esc(reasons.join("。")+"。")+"</p>":"");
 const links=groups.filter(x=>x!==g&&x.suite===g.suite&&(x.profile===g.profile||x.kind===g.kind)&&x.cases.some(row=>row.pair===n));
 $("jump").replaceChildren(...links.map(x=>{
  const btn=document.createElement("button");
  btn.textContent="查看 "+(x.kind===g.kind?safe(methods,x.profile):x.name);btn.onclick=()=>jump(x,n);return btn;
 }));
 showEvidence(g,r);
}
function compare(scope=""){
 const names=unique(groups.map(g=>g.suite));
 options("scope",[["","全部数据集"],...names.map(k=>[k,safe(suites,k)])],scope);
 $("scope").onchange=()=>compare($("scope").value);
 const picked=groups.filter(g=>!scope||g.suite===scope);
 const rows=picked.map(g=>{
  const i=groups.indexOf(g);
  const m=summarize(g);
  return ['<button class="link" data-exp="'+i+'">'+esc(safe(suites,g.suite)+" · "+g.name)+'</button>',esc(safe(methods,g.profile)),
   m.n+"/"+m.count,m.n?m.hit+"/"+m.n:"—",m.labelled?m.two+"/"+m.n:"—",g.suite==="calendar"?m.joint+"/"+m.n:"—",distance(m.med),distance(m.p90),
   m.passed+"/"+m.count,'<span class="'+(m.bad?"red":"")+'">'+m.bad+'</span>'];
 });
 $("matrix").innerHTML=table(["数据与输入","方法","可比 / 全组","≤ 1 km","两机命中","日期联合命中","中位误差","P90","规则放行","已知误放行"],rows)+
 '<p>错时、错日、纯背景或异址被放行，或放行后已知飞机、时空条件不符，均计为误放行。未提供真值的样本不能认定为正确。点击行首查看原始证据。</p>';
 $("matrix").querySelectorAll("button").forEach(el=>el.onclick=()=>{switchTab("inspect");jump(groups[Number(el.dataset.exp)]);});
 const pairs=[];
 picked.forEach((g,i)=>picked.slice(i+1).forEach(v=>{
  if(g.suite!==v.suite)return;
  if(g.kind===v.kind||g.profile===v.profile&&["utc","tone","date"].includes(g.kind)&&["control","background","shift"].includes(v.kind))
   pairs.push([g,v]);
 }));
 const section=$("comparison");
 if(!pairs.length){section.innerHTML="<h2>添加可比实验</h2><p>用同一数据集与相同编号运行另一种方法，再用 dopgeo study 合并两份 study.json。</p>";return;}
 section.innerHTML='<h2>同组对比</h2><div class="row"><select id="compSelect" aria-label="比较组合"></select><small>空心为前者，实心为后者</small></div><div id="overlay"></div><p id="diff"></p>';
 options("compSelect",pairs.map(([a,b],i)=>[i,label(a)+" → "+(a.profile===b.profile?b.name:safe(methods,b.profile))]),0);
 const draw=()=>{
  const [a,b]=pairs[Number($("compSelect").value)];
  const ref=new Map(a.cases.map(r=>[r.pair,r]));
  const r=b.cases.filter(row=>ref.has(row.pair));
  if(!r.length){$("overlay").textContent="无相同编号。";$("diff").textContent="";return;}
  const common=r.filter(c=>finite(c.error_m)&&finite(ref.get(c.pair).error_m));
  const reduced=common.filter(c=>c.error_m<ref.get(c.pair).error_m).length;
  const worse=common.filter(c=>c.error_m>ref.get(c.pair).error_m).length;
  $("diff").textContent=(common.length?"在 "+common.length+" 组有双份位置真值的样本中，后者 "+reduced+" 组误差更小，"+worse+" 组更大。":"两边没有共同位置真值，仅对照留出支持数。")+
   " 横轴为样本编号。点击进入后者复核。多项设置同时变化，无法归因到单项。";
  errorPlot($("overlay"),b,r,null,n=>{switchTab("inspect");jump(b,n);},a.cases);
 };
 $("compSelect").onchange=draw;draw();
}
function method(){
 options("paramSelect",groups.map((g,i)=>[i,label(g)]),groups.indexOf(group));
 const update=()=>{
  const g=groups[Number($("paramSelect").value)];
  $("how").textContent=g.note;
  $("params").textContent=JSON.stringify(g.params,null,2);
 };
 $("paramSelect").onchange=update;update();
 $("provenance").textContent=doc.sources?.join(" · ")||"报告只包含匿名统计与评分证据。";
}
function switchTab(k){
 tab=k;
 for(const v of ["inspect","compare","method"])$(v).hidden=v!==k;
 document.querySelectorAll("[data-tab]").forEach(btn=>btn.setAttribute("aria-pressed",String(btn.dataset.tab===k)));
 if(k==="compare")compare();else if(k==="method")method();else jump(group,current,false);
}
function download(blob,name){
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),4000);
}
function exportCSV(){
 const head=["suite","kind","profile","pair","same_site","error_m","time_error_s","matched","tracks_correct","joint_hit","reused","accepted","supported","far_gap","reasons"];
 const quote=v=>{
  let s=String(Array.isArray(v)?v.join("|"):v??"");
  if((typeof v==="string"||Array.isArray(v))&&/^[\s]*[=+@-]/.test(s))s="'"+s;
  return '"'+s.replaceAll('"','""')+'"';
 };
 const lines=[head.join(",")];
 for(const g of groups)for(const row of g.cases)lines.push(head.map(k=>quote(g[k]??row[k])).join(","));
 download(new Blob(["\ufeff"+lines.join("\r\n")],{type:"text/csv;charset=utf-8"}),"dopgeo-cases.csv");
}
function exportFigure(){
 const c=document.createElement("canvas");c.width=2000;c.height=710;
 const ctx=c.getContext("2d");ctx.fillStyle="#fff";ctx.fillRect(0,0,c.width,c.height);
 ctx.fillStyle="#192d42";ctx.font="600 29px sans-serif";
 ctx.fillText("dopgeo   /   "+label(group)+"   /   "+pairID(active.pair)+"   /   "+pass(group,active),36,55);
 active.charts.forEach((d,i)=>{
  if(!d)return;
  const panel=document.createElement("canvas");
  spectrum(panel,d,{...figOptions(),width:480,height:226});
  const x=32+i*976;
  ctx.font="23px sans-serif";ctx.fillText((i?"B":"A")+"   "+num(active.checks[i].hz,1)+" Hz  ·  "+(active.checks[i].supported?"留出支持":"未获支持"),x,109);
  ctx.drawImage(panel,x,130,960,452);
 });
 ctx.font="21px sans-serif";
 ctx.fillText(($("model").checked?"橙色虚线为预测。":"已隐藏预测。")+($("split").checked?" 首尾蓝区为留出。":" 已隐藏分区。")+
 (group.kind==="day"?" 青色点为人工描线。":" 背景为分区处理后的频谱，色阶 0 至 15 dB。")+" 首选误差 "+distance(active.error_m),36,630);
 ctx.fillText((doc.sources||["dopgeo · research use"]).join("  /  "),36,672,1930);
 c.toBlob(blob=>{if(blob)download(blob,"dopgeo-"+group.kind+"-"+group.profile+"-"+pairID(active.pair)+".png");},"image/png");
}
function start(){
 document.querySelectorAll("[data-tab]").forEach(el=>el.onclick=()=>switchTab(el.dataset.tab));
 $("suite").onchange=e=>jump(groups.find(g=>g.suite===e.target.value));
 $("kind").onchange=e=>{
  const pool=groups.filter(g=>g.suite===group.suite&&g.kind===e.target.value);
  jump(pool.find(g=>g.profile===group.profile)||pool[0]);
 };
 $("profile").onchange=e=>jump(groups.find(g=>g.suite===group.suite&&g.kind===group.kind&&g.profile===e.target.value));
 $("filter").onchange=()=>jump(group,current,false);
 $("reset").onclick=()=>jump(group);
 $("pair").onchange=e=>selectCase(Number(e.target.value));
 $("next").onclick=()=>selectCase(selectedRows[selectedRows.indexOf(active)+1].pair);
 $("prev").onclick=()=>selectCase(selectedRows[selectedRows.indexOf(active)-1].pair);
 $("split").onchange=$("model").onchange=drawPictures;
 $("csv").onclick=exportCSV;
 $("json").onclick=()=>download(new Blob([JSON.stringify(doc)],{type:"application/json"}),"study.json");
 $("saveFigure").onclick=exportFigure;
 $("print").onclick=()=>window.print();
 $("tableButton").onclick=()=>{
  $("raw").hidden=!$("raw").hidden;
  $("tableButton").setAttribute("aria-expanded",String(!$("raw").hidden));
  $("tableButton").textContent=$("raw").hidden?"查看明细表":"收起明细表";
 };
 let frame;
 window.addEventListener("resize",()=>{
  cancelAnimationFrame(frame);
  frame=requestAnimationFrame(()=>{
   if(tab==="inspect"&&active)selectCase(current);
   if(tab==="compare"&&$("compSelect"))$("compSelect").onchange();
  });
 });
 jump(group);
}
window.addEventListener("error",e=>{$("error").hidden=false;$("error").textContent="无法绘制完整记录。"+e.message;});
start();
