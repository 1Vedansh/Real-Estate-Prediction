"use strict";
const $ = id => document.getElementById(id);
const money = new Intl.NumberFormat("en-US", {style:"currency",currency:"USD",maximumFractionDigits:0});
const signed = n => (n < 0 ? "−" : "+") + money.format(Math.abs(n));
const themeButton = $("theme");
function theme(value){
  document.documentElement.dataset.theme=value;
  themeButton.innerHTML=value==="dark"?"☀ <span>Light mode</span>":"☾ <span>Dark mode</span>";
  themeButton.setAttribute("aria-label",value==="dark"?"Switch to light mode":"Switch to dark mode");
}
theme(localStorage.getItem("valuation-theme") || (matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"));
themeButton.onclick=()=>{const next=document.documentElement.dataset.theme==="light"?"dark":"light";theme(next);localStorage.setItem("valuation-theme",next);};
const fields = {}, sliders = {};
let catalog, revision=0;
function control(parent,key,labelText,type,options){
  const box=document.createElement("div"), label=document.createElement("label");
  const input=document.createElement(options?"select":"input");input.id="field-"+key.replaceAll(" ","-");label.htmlFor=input.id;label.textContent=labelText;
  if(options){options.forEach(([value,text])=>input.add(new Option(text,value)));input.required=true;}
  else {input.type=type;input.min=key.endsWith("Square Feet")?"1":"0";input.step="1";input.placeholder="Unknown";}
  fields[key]=input;box.append(label,input);parent.append(box);return box;
}
function area(key,label,limit){
  const block=document.createElement("div");block.className="rangefield";$("sliders").append(block);
  const head=control(block,key,label+" (ft²)","number");head.className="rangehead";
  const range=document.createElement("input");range.type="range";range.min=1;range.max=limit;range.step=1;range.setAttribute("aria-label",label+" in square feet");block.append(range);
  const numeric=fields[key];
  function sync(){
    range.max=Math.max(limit,Number(numeric.value)||0);range.value=numeric.value || range.min;
    range.style.setProperty("--fill",100*(range.value-range.min)/(range.max-range.min)+"%");
    range.setAttribute("aria-valuetext",numeric.value?numeric.value+" square feet":"Unknown. Use the slider to set a value.");
  }
  range.oninput=()=>{numeric.value=range.value;sync();};
  numeric.addEventListener("input",sync);sliders[key]=sync;
}
function clearResult(message){
  $("price").textContent="—";$("low").textContent="—";$("high").textContent="—";
  $("comparison").hidden=true;$("scenario").hidden=true;$("status").textContent=message;
}
function dirty(){revision++;clearResult("Details changed. Estimate again to see the result.");$("notice").textContent="";}
function selectProfile(){
  revision++;
  const index=$("example").value, row=index===""?{"Sale Month":1,"Sale Year":2019}:catalog.examples[Number(index)];
  Object.entries(fields).forEach(([key,input])=>{input.value=row[key] ?? "";});
  Object.values(sliders).forEach(sync=>sync());$("observed").value=row.Actual ?? "";
  $("context").open=index==="";$("notice").textContent="";
  $("profileHint").textContent=index===""?"Choose location codes and a sale date. Blank attributes use the fitted model’s missing-value rules.":"Edits retain the other recorded attributes of this sale.";
  clearResult(index===""?"Enter a property to calculate its estimate.":"Calculating…");
  if(index!=="")calculate();
}
async function calculate(reveal=false){
  const current=++revision, selected=$("example").value;
  clearResult("Calculating…");$("notice").textContent="";
  try{
    const response=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({example:selected===""?null:Number(selected),fields:Object.fromEntries(Object.entries(fields).map(([k,el])=>[k,el.value])),observed:$("observed").value})});
    const data=await response.json();
    if(current!==revision)return;
    if(!response.ok)throw Error(data.error || "Prediction unavailable.");
    $("price").textContent=money.format(data.estimate);$("low").textContent=money.format(data.low);$("high").textContent=money.format(data.high);
    const date=new Date(Number(fields["Sale Year"].value),Number(fields["Sale Month"].value)-1);
    $("status").textContent=date.toLocaleDateString("en-US",{month:"long",year:"numeric"})+" · "+(selected===""?"Custom property":"Sale "+String(Number(selected)+1).padStart(2,"0"));
    $("comparison").hidden=data.actual===null;
    if(data.actual!==null){$("actual").textContent=money.format(data.actual);$("gap").textContent=signed(data.actual-data.estimate);
      $("flag").textContent=data.flag?"⚑  Outside historical range · review sale":"✓  Inside historical range";$("flag").className=data.flag?"warn":"";}
    $("scenario").hidden=data.original===null || Math.abs(data.estimate-data.original)<.5;
    if(!$("scenario").hidden)$("scenario").textContent=signed(data.estimate-data.original)+" compared with the unedited property's estimate.";
    if(reveal && matchMedia("(max-width:680px)").matches)$("resultTitle").scrollIntoView({block:"start"});
  }catch(error){if(current!==revision)return;clearResult("Check the property details and try again.");$("notice").textContent=error.message;}
}
async function init(){
  const response=await fetch("/api/catalog");if(!response.ok)throw Error("Could not load the property catalog.");
  catalog=await response.json();
  const picker=$("example");catalog.examples.forEach((row,i)=>picker.add(new Option("Sale "+String(i+1).padStart(2,"0")+"  ·  "+row.Bedrooms+" beds  ·  "+row["Building Square Feet"].toLocaleString("en-US")+" ft²",i)));picker.add(new Option("Custom property",""));
  area("Building Square Feet","Building area",6000);area("Land Square Feet","Land area",20000);
  ["Bedrooms","Rooms","Age"].forEach((k,i)=>control($("counts"),k,["Bedrooms","Total rooms","Age (years)"][i],"number"));
  Object.entries(catalog.codes).forEach(([k,values],i)=>control($("codes"),k,["Property class","Township code","Neighborhood"][i],"",[["","Choose…"],...values.map(v=>[v,v])]));
  control($("period"),"Sale Month","Sale month","",Array.from({length:12},(_,i)=>[i+1,new Date(2019,i,1).toLocaleDateString("en-US",{month:"long"})]));
  control($("period"),"Sale Year","Sale year","",Array.from({length:7},(_,i)=>[2013+i,2013+i]));
  $("form").addEventListener("input",e=>{if(e.target!==picker)dirty();});
  $("form").addEventListener("invalid", e=>{if($("context").contains(e.target))$("context").open=true;},true);
  $("form").onsubmit=e=>{e.preventDefault();calculate(true);};picker.onchange=selectProfile;$("reset").onclick=selectProfile;selectProfile();
}
init().catch(e=>{clearResult("Could not load the local estimator.");$("notice").textContent=e.message;});
