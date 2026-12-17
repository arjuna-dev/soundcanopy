const {Forest,parts,decode,defaults,harmony}=require('./engine.js')
const data=require('../work/lab/data.json'),bank=decode(data.bank),assert=require('node:assert/strict')
const l=new Float32Array(128),r=l.slice()
function make(i){let f=new Forest(bank,data.pitches,data.contours);f.jump(i);return f}
function run(e,s){
 let power=0
 for(let i=0;i<Math.ceil(s*24000/128);i++){e.block(l,r);for(let y of l)power+=y*y}
 assert(Number.isFinite(power))
 return Math.sqrt(power/(s*24000))
}
for(let i=1;i<9;i++){
 let e=make(i),calls=0,events=0
 const call=e.call.bind(e),event=e.event.bind(e)
 e.call=function(n,type,...rest){if(type==='chord'&&n!==null){assert(harmony[e.chord].includes(n));calls++}call(n,type,...rest)}
 e.event=function(){assert(Math.abs(e.beat-e.step/2)<.0001);events++;event()}
 let a=run(e,6);let targets=e.targets.join(),prior=e.clock;e.hold=true
 let b=run(e,3)
 assert.equal(e.targets.join(),targets);assert(e.clock-prior>=72000);assert(b>.005);assert(e.lock<.01)
 e.hold=false;run(e,3)
 console.log(i,events,calls,e.relay.swaps,a.toFixed(3),b.toFixed(3))
 if(e.mode.includes('a'))assert(calls>10)
 if(e.mode.includes('d'))assert(e.relay.swaps>10)
}
for(let i of [3,5,6]){
 let e=make(i);Object.assign(e.cfg,{melody:0,bed:0,bass:0,chords:110})
 if(i===5)e.cfg.reach=0
 let g=run(e,3)
 console.log('Harmony only',i,g)
 assert(g>.015)
 if(i===5)e.relay.paths.forEach((v,j)=>assert.equal(v.now.b.n,e.targets[j]))
 e.cfg.chords=0;run(e,1);assert(run(e,.5)<.001)
}
