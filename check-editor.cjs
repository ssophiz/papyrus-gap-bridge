// Run on this repository's bundled synthetic editor. No private input or network.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const file = require('node:path').join(__dirname,'Papyrus-One-Point.html');
const html = fs.readFileSync(file,'utf8');
assert.ok(!/https?:\/\/|file:\/\/|<script[^>]*src=/i.test(html));
function element(){
  const ctx=new Proxy({createImageData(w,h){return {data:new Uint8ClampedArray(4*w*h)}}},
      {get:(t,k)=>t[k]||(()=>{})});
  return {checked:false,options:[],add(o){this.options.push(o)},setAttribute(){},
    getBoundingClientRect(){return {width:580,height:330,top:0,left:0}},
    getContext(){return ctx}};
}
const dom=Object.fromEntries(Array.from(html.matchAll(/\bid="([^"]+)"/g),m=>[m[1],element()]));
const env=vm.createContext({
  document:{documentElement:{},createElement:element,getElementById:id=>dom[id]},
  window:{addEventListener(){},devicePixelRatio:2},navigator:{language:'en'},
  Option:function Option(label){this.textContent=label},assert
});
for(const s of html.matchAll(/<script>([\s\S]+?)<\/script>/g))vm.runInContext(s[1],env);
vm.runInContext(`
  assert.equal(data.length,4);
  for(let i=0;i<data.length;i++){
    select(i);
    assert.ok(placed && sim);
    const saved=csvText();
    $("probe").onclick();
    assert.equal(csvText(),saved);
    assert.match($("probeResult").textContent,/of 2 shifts feasible/);
    const choices=[];
    for(const step of [1,-1]){
      try{choices.push(pinPath(d,j,y+step))}catch(e){assert(e instanceof RangeError)}
    }
    let count=0, largest=0;
    for(let k=0;k<path.length;k++){
      if(k===j)continue;
      let change=Math.max(0,...choices.map(seq=>Math.abs(seq[k]-path[k])));
      count+=Number(change>=1);largest=Math.max(largest,change);
    }
    assert.ok($("probeResult").textContent.includes(", "+count+" columns"));
    assert.ok($("probeResult").textContent.includes(largest.toFixed(1)+" px"));
    if(largest>0){$("jump").onclick();assert.ok(pointer)}
    assert.equal(csvText(),saved);
    $("undo").onclick();assert.ok($("probe").disabled&&$("jump").hidden);
    assert.ok(!placed);
    $("show").onclick();assert.equal(csvText(),saved);
    $("lang").onclick();$("probe").onclick();
    assert.ok($("probeResult").textContent.includes('픽셀'));
    $("lang").onclick();
    const [lo,hi]=bounds(j);
    apply(j,lo);$("probe").onclick();assert.ok($("probeResult").textContent.length>5);
    apply(j,hi);$("probe").onclick();assert.ok($("probeResult").textContent.length>5);
    apply(j,hi+2);assert.ok($("probe").disabled);
  }
`,env);
console.log('OK · 4 synthetic cases, shifts, boundaries, languages and unchanged CSV');
