// The chart functions have no model or file dependencies. All distances are relative.
const $=id=>document.getElementById(id);
const finite=Number.isFinite;
const integer=n=>finite(n)?n.toLocaleString("en-US"):"—";
const num=(n,d=2)=>finite(n)?n.toFixed(d):"—";
const distance=n=>!finite(n)?"—":n>=1000?(n>=100000?integer(Math.round(n/1000)):num(n/1000,2))+" km":num(n,1)+" m";
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const median=xs=>percentile(xs,.5);
function percentile(xs,p) {
 if(!xs.length)return null;
 const x=xs.slice().sort((a,b)=>a-b),i=(x.length-1)*p;
 return x[Math.floor(i)]+(x[Math.ceil(i)]-x[Math.floor(i)])*(i%1);
}
const pairID=n=>String(n).padStart(2,"0");
const knownBad=(g,r)=>r.accepted&&(["control","background","shift"].includes(g.kind)||r.same_site===false||r.error_m>1000||r.joint_hit===false||r.tracks_correct===false||(finite(r.matched)&&r.matched<2));
const symbol=(g,r)=>knownBad(g,r)?"var(--red)":r.same_site===false?"var(--dim)":!finite(r.error_m)?"var(--blue)":r.error_m<=1000?"var(--sea)":"var(--warm)";
const svgText=(x,y,s,align="start")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'">'+esc(s)+'</text>';
const svgLine=(x,y,a,b,col="var(--edge)",dash="")=>'<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+col+'" stroke-dasharray="'+dash+'"/>';
function graph(node,width,height,name,body){
 node.innerHTML='<svg role="group" aria-label="'+esc(name)+'" style="height:'+height+'px" viewBox="0 0 '+width+' '+height+'">'+body+'</svg>';
}
function errorPlot(node,g,rows,selection,onSelect,other) {
 const w=Math.max(248,node.clientWidth),h=170,left=56,right=w-10,bottom=h-30;
 const hasDistance=rows.some(r=>finite(r.error_m))||(other?.some(r=>finite(r.error_m))??false);
 const step=(right-left)/rows.length;
 const upper=Math.max(7,Math.ceil(Math.log10(Math.max(1,...[...rows,...(other||[])].map(r=>r.error_m||0)))));
 const y=d=>bottom-9-(hasDistance?Math.max(0,Math.log10(Math.max(1,d)))/upper:d/2)*(bottom-25);
 let svg="";
 for(const [value,name] of hasDistance?[[1,"≤1 m"],[100,"100 m"],[1000,"1 km"],[1e5,"100 km"],[1e7,"1 万 km"]]:[[0,"0 段"],[1,"1 段"],[2,"2 段"]]){
  svg+=svgLine(left,y(value),right,y(value),value===1000?"var(--sea)":"var(--edge)",value===1000?"4 3":"");
  svg+=svgText(left-6,y(value)+4,name,"end");
 }
 const peer=new Map((other||[]).map(r=>[r.pair,r]));
 rows.forEach((r,i)=>{
  const x=left+step*(i+.5),v=hasDistance?r.error_m:r.supported,yy=finite(v)?y(v):bottom+3;
  const fill=symbol(g,r),focus=selection===r.pair;
  const hint="第 "+pairID(r.pair)+" 组 · "+(r.same_site===false?"异址":hasDistance?distance(v):v+" 段支持")+" · "+(r.accepted?"放行":"拒答");
  svg+='<g role="button" tabindex="0" data-pair="'+r.pair+'" aria-label="'+esc(hint)+'"><title>'+esc(hint)+'</title>';
  svg+='<rect x="'+(x-step/2)+'" y="3" width="'+step+'" height="'+(h-4)+'" rx="4" fill="'+(focus?"var(--soft)":"transparent")+'"/>';
  if(focus)svg+=svgLine(x,4,x,bottom+5,"var(--blue)","2 3");
  const compare=peer.get(r.pair),prev=hasDistance?compare?.error_m:compare?.supported;
  if(finite(prev)&&finite(v)){
   svg+=svgLine(x,yy,x,y(prev),"var(--dim)");
   svg+='<circle cx="'+x+'" cy="'+y(prev)+'" r="5" fill="var(--sheet)" stroke="var(--dim)" stroke-width="1.5"/>';
  }
  if(finite(v)){
   svg+='<circle cx="'+x+'" cy="'+yy+'" r="'+Math.min(5,step*.37)+'" fill="'+fill+'"/>';
   if(r.accepted)svg+='<circle cx="'+x+'" cy="'+yy+'" r="7" fill="none" stroke="'+fill+'" stroke-width="1.6"/>';
  }else svg+=svgText(x,bottom+2,r.same_site===false?"×":"–","middle");
  if(step>18||focus||(i%Math.ceil(20/step)===0&&Math.abs(i-rows.findIndex(r=>r.pair===selection))*step>14))svg+=svgText(x,h-6,pairID(r.pair),"middle");
  svg+="</g>";
 });
 graph(node,w,h,hasDistance?"首选位置误差，纵轴对数刻度":"通过留出验证的片段数",svg);
 node.querySelectorAll("g[data-pair]").forEach(el=>{
  el.onclick=()=>onSelect(Number(el.dataset.pair));
  el.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();el.click();}};
 });
}
function competition(node,rows,loss) {
 const w=Math.max(node.clientWidth,230),h=149,L=52,R=w-12,B=h-31;
 const values=rows.map(r=>r.value),min=Math.min(...values),max=Math.max(...values);
 const last=Math.max(3,Math.ceil(Math.log10(Math.max(...rows.map(r=>r.distance_m),1))));
 const x=d=>L+Math.log10(Math.max(1,d))/last*(R-L);
 const y=v=>B-((v-min)/(max-min||1))*(B-18);
 const ticks=[...new Set([0,Math.floor(last/2),last])];
 let svg="";
 for(const v of new Set([min,(min+max)*.5,max])){
  svg+=svgLine(L,y(v),R,y(v))+svgText(L-6,y(v)+4,num(v,loss?5:3),"end");
 }
 for(const n of ticks){
  const d=10**n;
  svg+=svgText(x(d),h-6,n===0?"≤1 m":d>=1000?integer(d/1000)+" km":d+" m",n===last?"end":"middle");
 }
 svg+=svgLine(x(1000),6,x(1000),B,"var(--dim)","3 3");
 [...rows].reverse().forEach((r,i)=>{
  const n=rows.length-i;
  svg+='<circle cx="'+x(r.distance_m)+'" cy="'+y(r.value)+'" r="'+(n===1?5:3.6)+'" fill="'+(n===1?"var(--blue)":"var(--warm)")+'" opacity=".88"><title>第 '+n+' 名 · '+distance(r.distance_m)+' · '+num(r.value,6)+(loss?" · "+num(r.offset_s,3)+" s":"")+'</title></circle>';
 });
 graph(node,w,h,"最终候选相对距离与分数",svg);
}
const palette=[[13,32,53],[21,56,83],[22,93,123],[33,146,147],[114,198,159],[243,223,138],[255,248,219]];
function heatmap(data){
 const raw=atob(data.pixels),surface=document.createElement("canvas");
 surface.width=data.width;surface.height=data.height;
 const ctx=surface.getContext("2d"),pixels=ctx.createImageData(data.width,data.height);
 for(let j=0;j<data.width*data.height;j++){
  const level=(raw.charCodeAt(j>>1)>>(j%2?0:4))&15;
  const s=level/15*(palette.length-1),a=Math.floor(s),b=Math.ceil(s);
  for(let k=0;k<3;k++)pixels.data[4*j+k]=palette[a][k]+(palette[b][k]-palette[a][k])*(s-a);
  pixels.data[4*j+3]=255;
 }
 ctx.putImageData(pixels,0,0);
 return surface;
}
function spectrum(canvas,d,{model=true,split=true,width,height,hover}={}) {
 const w=width||Math.max(220,canvas.clientWidth),h=height||canvas.clientHeight||210;
 const scale=width?1:Math.min(3,window.devicePixelRatio||1);
 canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
 const ctx=canvas.getContext("2d");ctx.scale(scale,scale);
 const L=43,R=w-12,T=25,B=h-27;
 const X=t=>L+(t-d.t0)/(d.t1-d.t0)*(R-L),Y=f=>B-(f-d.f0)/(d.f1-d.f0)*(B-T);
 ctx.fillStyle="#102439";ctx.fillRect(0,0,w,h);
 ctx.font='11px ui-monospace,monospace';
 if(d.pixels){
  if(!canvas._data||canvas._data!==d){canvas._heat=heatmap(d);canvas._data=d;}
  ctx.drawImage(canvas._heat,L,T,R-L,B-T);
 }
 ctx.lineWidth=1;ctx.textAlign="right";
 for(let i=0;i<4;i++){
  const f=d.f0+(d.f1-d.f0)*i/3;
  ctx.fillStyle="#b7cbdc";ctx.fillText(num(f,0),L-6,Y(f)+4);
  ctx.fillStyle="#ffffff20";ctx.fillRect(L,Y(f),R-L,1);
 }
 ctx.fillStyle="#b7cbdc";ctx.fillText("Hz",L-6,16);
 const n=w>350?4:3;
 for(let i=0;i<=n;i++){
  const t=d.t0+(d.t1-d.t0)*i/n;
  ctx.textAlign=i===n?"right":i===0?"left":"center";
  ctx.fillText(num(t,1)+(i===n?" s":""),X(t),B+18);
 }
 if(split){
  ctx.textAlign="center";
  for(const [a,b] of [[d.t0,d.held[0]],[d.held[1],d.t1]]){
   ctx.fillStyle="#65b4ff24";ctx.fillRect(X(a),T,X(b)-X(a),B-T);
   ctx.fillStyle="#9bd5ff";ctx.fillText("留出",X((a+b)/2),16);
  }
  ctx.fillStyle="#b7cbdc";ctx.fillText("拟合",X((d.train[0]+d.train[1])/2),16);
  for(const [a,b] of [[d.held[0],d.train[0]],[d.train[1],d.held[1]]]){
   ctx.fillStyle="#071221b8";ctx.fillRect(X(a),T,X(b)-X(a),B-T);
  }
 }
 const timeAt=i=>d.t?d.t[i]:d.t0+(d.t1-d.t0)*i/(d.model_hz.length-1);
 if(d.measured_hz){
  ctx.fillStyle="#7fe1cf";
  d.measured_hz.forEach((f,i)=>{ctx.beginPath();ctx.arc(X(timeAt(i)),Y(f),2.4,0,Math.PI*2);ctx.fill();});
 }
 if(model){
  ctx.beginPath();
  d.model_hz.forEach((f,i)=>{
   if(d.observed&&!d.observed[i])return;
   const x=X(timeAt(i));if(!i||(d.observed&&!d.observed[i-1]))ctx.moveTo(x,Y(f));else ctx.lineTo(x,Y(f));
  });
  ctx.strokeStyle="#112036ce";ctx.lineWidth=3.8;ctx.stroke();
  ctx.strokeStyle="#ff9951";ctx.lineWidth=2;ctx.setLineDash([6,3]);ctx.stroke();ctx.setLineDash([]);
 }
 if(finite(hover)){
  const x=Math.max(L,Math.min(R,hover)),t=d.t0+(x-L)/(R-L)*(d.t1-d.t0);
  const idx=d.model_hz.reduce((k,_,i)=>Math.abs(timeAt(i)-t)<Math.abs(timeAt(k)-t)?i:k,0);
  const text=num(timeAt(idx),2)+" s"+(model&&(!d.observed||d.observed[idx])?"  "+num(d.model_hz[idx],1)+" Hz":"");
  ctx.fillStyle="#eaf6ff";ctx.fillRect(x,T,1,B-T);
  ctx.fillStyle="#102439";ctx.fillRect(0,0,w,T);
  ctx.fillStyle="#eaf6ff";ctx.textAlign="center";ctx.fillText(text,w/2,16);
 }
}
