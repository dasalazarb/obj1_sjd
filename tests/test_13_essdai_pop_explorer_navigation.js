// Synthetic DOM-free navigation smoke test (node tests/test_13_essdai_pop_explorer_navigation.js).
// This tests event handlers and range math with a minimal DOM stub, not browser rendering.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const template = fs.readFileSync(path.join(__dirname,
  "../src/_internal/block_A/_13_essdai_pop_explorer/explorer.html"),"utf8");
const script = template.match(/<script>\s*([\s\S]+?)<\/script>/)[1];
const labels = {within_threshold_observed:"Within threshold",worsening_observed:"Worsening",
  improvement_observed:"Improvement",intermittent_observed:"Intermittent"};
const colors = {Pop1:"#d62728",Pop2:"#ff7f0e",Unclassifiable:"#808995"};
const makePatient=(id,pattern3,pattern5)=>({id,index_source:"official_baseline",
  patterns:{3:pattern3,5:pattern5},visits:[
    {t:0,delta:0,essdai:1,esspri:1,pop:"Pop2",episode:"E1",date:"2020-01-01"},
    {t:4,delta:4,essdai:5,esspri:5,pop:"Pop1",episode:"E2",date:"2024-01-01"}]});
const payload={thresholds:[3,5],labels,colors,total:2,insufficient:1,
  patients:[makePatient("SYN-A","worsening_observed","within_threshold_observed")],
  esspri:{total:2,insufficient:1,patients:[makePatient("SYN-B","improvement_observed","within_threshold_observed")]}};
class Element {
  constructor(){this.children=[];this.style={};this.dataset={};this.attrs={};this.events={};this.textContent="";
    this.classList={add:()=>{},toggle:()=>{}};this.offsetWidth=50;this.offsetHeight=30;}
  append(...items){this.children.push(...items)}
  replaceChildren(){this.children=[]}
  setAttribute(k,v){this.attrs[k]=String(v)}
  addEventListener(k,fn){this.events[k]=fn}
  querySelector(selector){return this.children.flatMap(c=>c instanceof Element?[c,...c.descendants()]:[])
    .find(c=>c.attrs.class===selector.slice(1))}
  descendants(){return this.children.flatMap(c=>c instanceof Element?[c,...c.descendants()]:[])}
  createSVGPoint(){return {x:0,y:0,matrixTransform(){return {x:this.x,y:this.y}}}}
  getScreenCTM(){return {inverse(){return {}}}}
  setPointerCapture(){this.captured=true}
  hasPointerCapture(){return this.captured}
  releasePointerCapture(){this.captured=false}
}
const ids=new Map();
const get=id=>{if(!ids.has(id))ids.set(id,new Element());return ids.get(id)};
get("payload").textContent=JSON.stringify(payload);
const win=new Element();
const context=vm.createContext({document:{getElementById:get,createElement:()=>new Element(),
  createElementNS:()=>new Element(),querySelectorAll:()=>[]},window:win,innerWidth:1200,innerHeight:800,setTimeout:fn=>fn()});
vm.runInContext(script,context);
const run=code=>vm.runInContext(code,context);
const range=()=>JSON.parse(run("JSON.stringify(view)"));
const initial=range();
assert.equal(get("panels").children.length,4);
assert.equal(run("metric"),"ESSDAI");
get("zoomin").onclick();
assert(range().x1-range().x0<initial.x1-initial.x0);
assert(range().y1-range().y0<initial.y1-initial.y0);
const zoomed=range();
let chart=get("panels").children[0].children[1];
const event=(x,y)=>({clientX:x,clientY:y,pointerId:1,button:0,preventDefault(){}});
chart.events.pointerdown(event(300,130));
win.events.pointermove(event(220,170));
win.events.pointerup(event(220,170));
assert(range().x0>zoomed.x0);
assert(range().y0>zoomed.y0);
get("resetAxes").onclick();
assert.deepEqual(range(),initial);
get("zoomAxes").onchange({target:{value:"x"}});
get("boxzoom").onclick();
chart=get("panels").children[0].children[1];
chart.events.pointerdown(event(180,90));
win.events.pointermove(event(420,170));
win.events.pointerup(event(420,170));
assert(range().x1-range().x0<initial.x1-initial.x0);
assert.equal(range().y0,initial.y0);assert.equal(range().y1,initial.y1);
const boxed=range();
chart=get("panels").children[0].children[1];
chart.events.wheel({...event(300,150),deltaY:-100});
assert(range().x1-range().x0<boxed.x1-boxed.x0);
get("metrics").children[1].events.click();
assert.equal(run("metric"),"ESSPRI");
assert.equal(run("patients[0].id"),"SYN-B");
assert.equal(range().y0,-10);assert.equal(range().y1,10);
assert(get("metricNote").textContent.includes("Not clinical response thresholds"));
get("thresholds").children[1].events.click();
assert.equal(run("threshold"),5);
run('choose("SYN-B")');
assert(get("detailText").textContent.includes("ESSPRI"));
get("reset").onclick();
assert.equal(run("metric"),"ESSDAI");assert.equal(run("threshold"),3);
assert.deepEqual(range(),initial);
console.log("PASS: synchronized zoom, pan, box zoom, axis restriction, wheel, metric, threshold and reset");
