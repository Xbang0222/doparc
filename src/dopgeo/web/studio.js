"use strict";
const $=id=>document.getElementById(id);
const mode=()=>$("form").elements.mode.value;
const files=[];
const manual=()=>mode()!=="sound"&&$("clock").value==="manual";
const bytes=n=>n>1024**2?(n/1024**2).toFixed(1)+" MiB":Math.ceil(n/1024)+" KiB";
const elem=(type,txt,css="")=>{
 const el=document.createElement(type);
 if(txt!=null)el.textContent=txt;
 if(css)el.className=css;
 return el;
};
function timezone(stamp){
 const dt=stamp?new Date(stamp):new Date();
 const m=Number.isNaN(dt.getTime())?0:-dt.getTimezoneOffset();
 return (m<0?"-":"+")+String(Math.floor(Math.abs(m)/60)).padStart(2,"0")+":"+String(Math.abs(m)%60).padStart(2,"0");
}
function resetOutput(){
 $("report").removeAttribute("src");$("open").removeAttribute("href");
 $("report").hidden=$("open").hidden=$("feedback").hidden=$("error").hidden=true;
}
function settings(){
 const search=mode()!=="sound",near=mode()==="near",custom=search&&$("delay").value==="custom";
 $("area").hidden=!near;$("timing").hidden=!search;$("bounds").hidden=!custom;
 for(const id of ["lat","lon","radius"]){$(id).required=near;$(id).disabled=!near;}
 for(const id of ["low","high"]) {$(id).required=custom;$(id).disabled=!custom;}
 $("clockHint").textContent=manual()?"填写第一个音频样本的时间和时区。时区初值取自这台电脑，可修改。":"仅在创建时间与录音起点一致时使用。转发、剪辑或导出会改变它。";
 $("defaultDelay").textContent=near?"检查前后 2 秒":"按提供的时间核对";
 for(const group of document.querySelectorAll(".stamp")){
   group.hidden=!manual();
   for(const el of group.querySelectorAll("input"))el.disabled=!manual();
 }
 $("submit").textContent=search?"开始核对":"开始检查";
}
function list(){
 $("files").replaceChildren();
 const n=files.length;
 $("drop").classList.toggle("compact",n>0);
 $("pickText").textContent=n?"添加文件":"选择录音或视频";
 $("amount").textContent=n+" 个文件，共 "+bytes(files.reduce((t,x)=>t+x.file.size,0));
 $("filesHeader").hidden=!n;
 files.forEach((row,i)=>{
  const li=elem("li"),head=elem("div",null,"fileRow"),name=elem("b",(i+1)+". "+row.file.name);
  name.title=row.file.name;
  const remove=elem("button","移除","link");
  remove.type="button";remove.setAttribute("aria-label","移除文件 "+(i+1));
  remove.onclick=()=>{files.splice(i,1);resetOutput();list();};
  head.append(name,elem("small",bytes(row.file.size)),remove);
  const stamps=elem("div",null,"stamp"),a=elem("label","开始时间"),b=elem("label","UTC 时区");
  const dt=elem("input"),zone=elem("input");
  dt.type="datetime-local";dt.required=true;dt.step="0.001";dt.value=row.start;
  zone.type="text";zone.pattern="(?:\\+|-)(?:(?:0[0-9]|1[0-3]):[0-5][0-9]|14:00)";zone.required=true;
  zone.value=row.zone;zone.placeholder="+08:00";zone.title="例如 +08:00 或 -04:00";
  dt.oninput=()=>{row.start=dt.value;if(!row.override)row.zone=zone.value=timezone(row.start);};
  zone.oninput=()=>{row.zone=zone.value;row.override=true;};
  a.append(dt);b.append(zone);stamps.append(a,b);li.append(head,stamps);$("files").append(li);
 });
 settings();
}
function focusOutput(){
 $("feedback").hidden=false;
 $("feedback").focus({preventScroll:true});$("feedback").scrollIntoView({block:"nearest"});
}
function fail(reason){
 resetOutput();$("activity").hidden=true;$("status").textContent="";
 $("heading").textContent="检查未完成";$("error").hidden=false;$("error").textContent=reason;
 focusOutput();
}
function add(items){
 if($("controls").disabled||!items.length)return;
 resetOutput();
 const next=Array.from(items);
 if(files.length+next.length>6)return fail("最多 6 个文件，请减少选择的数量。");
 const size=files.reduce((v,x)=>v+x.file.size,0)+next.reduce((v,x)=>v+x.size,0);
 if(size>=2*1024**3)return fail("文件合计需小于 2 GiB。");
 if(next.some(x=>!x.size))return fail("选中了空文件，请重新选择。");
 for(const file of next)files.push({file,start:"",zone:timezone(),override:false});
 list();
}
$("pick").onchange=e=>{add(e.target.files);e.target.value="";};
$("drop").onclick=()=>$("pick").click();
$("clear").onclick=()=>{files.length=0;resetOutput();list();};
for(const type of ["dragover","drop"]){
 window.addEventListener(type,e=>e.preventDefault());
}
$("drop").ondragover=e=>{e.preventDefault();$("drop").classList.add("over");};
$("drop").ondragleave=()=>$("drop").classList.remove("over");
$("drop").ondrop=e=>{e.preventDefault();$("drop").classList.remove("over");add(e.dataTransfer.files);};
$("form").onchange=e=>{
 if(e.target.id!=="pick")resetOutput();
 settings();
};
function requestBody(){
 const fd=new FormData(),m=mode();
 if(!files.length)throw Error("先选择一段录音或视频。");
 if(m==="near"&&files.length!==1)throw Error("区域核对只接受一个文件。多个文件请用联合检查。");
 for(const row of files){
   fd.append("file",row.file,"media");
   if(manual())fd.append("start",row.start+row.zone);
 }
 fd.append("mode",m);fd.append("recover",$("recover").checked?"1":"0");
 if(m!=="sound"){
   fd.append("fetch",$("fetch").checked?"1":"0");
   for(const id of ["clock","delay"])fd.append(id,$(id).value);
   if(m==="near")for(const id of ["lat","lon","radius"])fd.append(id,$(id).value);
   if($("delay").value==="custom")for(const id of ["low","high"])fd.append(id,$(id).value);
 }
 return fd;
}
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function json(url,opts){
 let res;
 try{res=await fetch(url,opts);}catch{throw Error("无法连接本机服务，请检查运行窗口。");}
 if(res.status===413)throw Error("本次传输超过 2 GiB，请减少文件。");
 const item=await res.json().catch(()=>({}));
 if(!res.ok)throw Error(item.error||"任务不可用，请刷新后再试。");
 return item;
}
$("form").onsubmit=async event=>{
 event.preventDefault();
 if($("controls").disabled)return;
 resetOutput();
 try{
  const body=requestBody();
  $("controls").disabled=true;$("heading").textContent="正在检查";$("activity").hidden=false;
  $("status").textContent="正在把文件交给本机分析服务";focusOutput();
  const key=document.querySelector('meta[name="dopgeo"]').content;
  const data=await json("/jobs",{method:"POST",headers:{"X-Dopgeo":key},body});
  if(!/^[0-9a-f]{32}$/.test(data.id))throw Error("未能确认任务编号。");
  const url="/jobs/"+data.id;
  for(;;){
    const state=await json(url);
    if(state.state==="failed")throw Error(state.message);
    if(state.state==="done"){
      $("activity").hidden=true;$("heading").textContent="分析完成";
      $("status").textContent="选中 "+state.selected+" 段，"+(state.searched?"已核对航迹。":"未进行航迹搜索。");
      $("open").href=$("report").src=url+"/index.html";
      $("open").hidden=$("report").hidden=false;
      $("feedback").scrollIntoView({block:"start"});break;
    }
    if(!["queued","running"].includes(state.state))throw Error("无法读取任务状态。");
    $("status").textContent=state.message;
    await pause(850);
  }
 }catch(e){fail(e.message);}
 finally{$("controls").disabled=false;}
};
settings();
