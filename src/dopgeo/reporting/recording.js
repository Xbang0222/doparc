const recording=JSON.parse($("data").textContent),search=recording.search;
const messages={
 no_passage:"没有选出可连续追踪的过飞声音。尽量保留接近和远离的完整过程。",
 single_pass:"这次只检查了一次过飞，并且给了大致范围。还需独立的过飞或其他证据才能确认地点。",
 weak_endpoints:"候选能拟合中间部分，但留出的开头或结尾未能充分支持它。",
 too_short:"没有满 10 秒的片段。可以试试保留过飞前后声音的原始文件。",
 insufficient_passages:"能连续追踪的独立过飞不足两次。请保留原音，补充同一固定地点的其他过飞。",
 missing_clock:"缺少可用的录制时刻。提供每个文件首个音频样本的日期、时间和时区。直播可再指定延迟范围。",
 missing_archive:"本次仅检查音频。要核对飞行记录，还需要对应日期的公开航迹库。",
 missing_dates:"共同时间范围跨入缺少航迹的日期。请补齐 UTC "+recording.missing_dates.join("、")+" 的轨迹及飞机表。",
 no_coverage:"没有覆盖全部片段的有效航迹组合。缺少记录不能排除现场曾有飞机。",
 insufficient_distinct_tracks:"首尾音频没能支持足够多架不同的飞机。",
 spatially_ambiguous:"相隔至少 1 公里的其他位置也符合这段声音，无法唯一选择。",
 time_ambiguous:"不同时间偏移的结果过于接近，无法确认延迟。",
 time_boundary:"最佳时间正好落在搜索边界，需要更宽的时间范围再复核。",
 grid_boundary:"最佳位置落在搜索网格边缘，附近仍可能有更合适的候选。",
 uncalibrated_wide_search:"大范围搜索会产生巧合。即便通过内部检查，也需要独立证据才能确认地点。"
};
const elapsed=s=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const clockName={supplied:"手动时刻",unknown:"时间未知",metadata:"创建时间待核实"};
function showSummary(){
 const n=recording.selected,regional=Number.isFinite(recording.area_radius_m);
 $("title").textContent=search?(search.accepted?"有候选通过了内部检查，地点仍待核实":"证据不足，无法确认地点"):
 n>1?"选出 "+n+" 段声音，可进一步核对航迹":n?"只找到一段可用声音":"尚未找到可用于定位的过飞组合";
 $("message").textContent=search?"第一候选在 "+n+" 段中有 "+search.supported+" 段通过首尾检查，要求至少 "+search.min_events+" 段。":"音调持续下降可能与飞机接近后远离有关，车辆、鸟声或音乐也可能产生相似变化。";
 if(regional){
   const range="限定在半径 "+num(recording.area_radius_m/1000,2)+" 公里内。";
   if(search){
     $("title").textContent=search.checks.length?"单次过飞有候选，地点仍待核实":"没有找到可核对的航迹";
     $("message").textContent=range+(search.checks.length?(search.supported?"候选通过首尾检查。":"首尾支持不足。"):"这段录音与现有航迹未能配对。");
   }else{
     $("message").textContent=range+"本次只检查声音，未进行区域搜索。";
   }
 }
 if(search){
   const names={"carrier-path":"连续主音 · 区域对照",v1:"原始频谱",fine:"细网格频谱","carrier-fine":"连续主音 · 研究对照"};
   $("message").textContent+="　"+(names[recording.profile??"v1"]??"研究方案")+"。";
   if(search.endpoint_gate!=null){
     const aligned=search.checks.filter(c=>c.endpoint?.supported).length;
     $("message").textContent+=" 两端分别核对时，"+aligned+" 段在 ±"+search.endpoint_hz+" Hz 内有稳定谱峰。"+(search.endpoint_gate?"通过附加检查，仍需独立证据。":"未同时满足原检查和附加检查。");
   }
 }
 if(recording.recover_short){
   const recovered=recording.passages.filter(p=>p.selected&&p.local).length;
   $("message").textContent+=" 短窗补查额外选中 "+recovered+" 段，检索保留完整上下文。";
 }
 $("tips").innerHTML=recording.reasons.map(k=>"<li>"+esc(messages[k]||k)+"</li>").join("");
 const total=recording.files.reduce((a,f)=>a+f.duration_s,0);
 $("totals").innerHTML=[["原始文件",recording.files.length+" 个"],["累计时长",elapsed(total)],["选中片段",n+" 段"],["首尾通过",search?search.supported+" 段":"未核对"]].map(([k,v])=>'<div class="metric"><span>'+k+'</span><strong>'+esc(v)+'</strong></div>').join("");
 $("weak").hidden=recording.minimum_curve!==null;
 $("layer").disabled=!search?.charts.some(Boolean);
 $("detail").hidden=!recording.passages.length;
 $("meta").textContent=recording.files.map(f=>"文件 "+f.file+" · "+(f.video?"视频":"录音")+" · "+f.codec+" · "+integer(f.sample_rate)+" Hz · "+f.channels+" 声道 · "+num(f.duration_s,1)+" 秒 · "+clockName[f.clock]).join("　/　");
 $("fileTitle").textContent="检查明细 · "+recording.windows.length+" 段";
 const cells=recording.windows.map(w=>{
   const item=recording.passages.find(p=>p.selected&&p.file===w.file&&p.start_s===w.start_s);
   const r=w.tracks[0];
   return "<tr><td>文件 "+w.file+"</td><td>"+elapsed(w.start_s)+" – "+elapsed(w.start_s+w.duration_s)+"</td><td>"+num(w.quality)+"</td><td>"+num(100*r.continuity,0)+"%</td><td>"+num(100*r.harmonic_fraction,0)+"%</td><td>"+num(w.detector)+"</td><td>"+(item?'<b class="tag">'+(item.local?"补选":"选中")+'</b>':"—")+"</td></tr>";
 });
 $("list").innerHTML=cells.length?"<table><thead><tr><th>来源</th><th>起止时间</th><th>曲线分</th><th>连续性</th><th>谐波支持</th><th>分类分</th><th>选择</th></tr></thead><tbody>"+cells.join("")+"</tbody></table>":"";
}
function drawPassages(){
 const overlay=$("layer").value==="model";
 $("passages").replaceChildren();
 const painters=[];
 recording.passages.forEach((w,i)=>{
  const figure=document.createElement("figure"),info=w.tracks[0],d=overlay?search?.charts[i]:w.chart;
  const check=search?.checks[i];
  const tag=overlay?(check?.supported?"通过首尾检查":"首尾支持不足"):(w.selected?"曲线分 "+num(w.quality):"未选中 · 仅示例");
  figure.innerHTML='<figcaption><b>文件 '+w.file+" · "+elapsed(w.start_s)+" – "+elapsed(w.start_s+w.duration_s)+'</b><span>'+tag+'</span></figcaption>';
  $("passages").appendChild(figure);
  if(!d){figure.append("无可唯一对应的曲线");return;}
  const cv=document.createElement("canvas");figure.append(cv);
  cv.setAttribute("aria-label","文件 "+w.file+" 的频谱与"+(overlay?"航迹预测":"自动描线"));
  const paint=hover=>spectrum(cv,d,{model:$("model").checked,split:$("split").checked,hover});
  cv.onpointermove=e=>paint(e.clientX-cv.getBoundingClientRect().left);
  cv.onpointerleave=()=>paint();painters.push(paint);
  const text=document.createElement("p");
  text.textContent=overlay?"拟合频率 "+num(check.hz,1)+" Hz · 留出段超出对照 "+num(check.holdout_excess_db,1)+" dB":
      "观测到 "+info.supported_frames+" / "+info.frames+" 帧 · 谐波支持 "+num(100*info.harmonic_fraction,0)+"%";
  if(overlay&&check.endpoint){
    const {hits,counts}=check.endpoint;
    text.textContent+=" · ±"+search.endpoint_hz+" Hz 内的亮峰，开头 "+hits[0]+"/"+counts[0]+" 帧，结尾 "+hits[1]+"/"+counts[1]+" 帧";
  }
  if(w.local){
    const t=w.start_s+w.local.start_s;
    text.textContent+=" · 补查区间 "+elapsed(t)+" – "+elapsed(t+w.local.duration_s)+"，整段曲线分 "+num(w.local.whole_quality);
  }
  figure.append(text);
 });
 // A single figure temporarily spans both columns. Measure after all figures are attached.
 painters.forEach(paint=>paint());
 $("guide").textContent=overlay?"亮处代表声音突出，橙线由第一候选预测。中间用于拟合，两侧留作核对。"+(search?.endpoint_hz?"附加检查要求首尾各至少六成帧的局部强峰贴近橙线，只作诊断。":""):"橙线只标记有观测支持的音调，断点表示证据较弱。中间用于选段和拟合，首尾留作核对。曲线分只用于排序，不能换算成命中概率。";
}
function drawClock(){
 if(!search||search.clock_trials.length<2)return;
 $("timing").hidden=false;
 $("lag").textContent=finite(search.lag_s)?"最佳延迟约 "+num(search.lag_s,1)+" 秒":"无法确定唯一延迟";
 const trials=search.clock_trials.filter(a=>finite(a.score)).sort((a,b)=>a.lag_s-b.lag_s);
 if(!trials.length){$("trials").textContent="可用航迹不足";return;}
 const w=Math.max(210,$("trials").clientWidth),lo=recording.clock.low,hi=recording.clock.high;
 const min=Math.min(...trials.map(a=>a.score)),max=Math.max(...trials.map(a=>a.score));
 const x=v=>51+(w-69)*(v-lo)/(hi-lo),y=s=>122-99*(s-min)/(max-min||1);
 let html="";
 for(const t of new Set([min,(min+max)/2,max]))html+=svgLine(51,y(t),w-18,y(t))+svgText(44,y(t)+3,num(t,3),"end");
 for(const t of [lo,(lo+hi)/2,hi])html+=svgText(x(t),147,t+" s","middle");
 for(const a of trials)html+='<circle cx="'+x(a.lag_s)+'" cy="'+y(a.score)+'" r="3.4" fill="'+(search.plausible_lags_s.includes(a.lag_s)?"var(--warm)":"var(--blue)")+'"><title>'+a.lag_s+" s · "+num(a.score,4)+'</title></circle>';
 graph($("trials"),w,155,"各时间差的最高得分，橙色表示接近最佳",html);
}
$("download").onclick=()=>{const url=URL.createObjectURL(new Blob([$("data").textContent],{type:"application/json"})),a=document.createElement("a");a.href=url;a.download="analysis.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1500)};
$("print").onclick=()=>window.print();
for(const id of ["model","split","layer"])$(id).onchange=drawPassages;
showSummary();drawPassages();drawClock();
window.addEventListener("resize",()=>{drawPassages();drawClock()});
