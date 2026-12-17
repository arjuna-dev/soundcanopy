// The audio clock runs at a fixed rate. Only score time follows BPM.
const SR=24000, TAU=2*Math.PI, hz=n=>440*2**((n-69)/12)
const clamp=x=>Math.min(1,Math.max(0,x)), smooth=x=>(x=clamp(x),x*x*(3-2*x))
const parts=[
 ['First call','The original opening, in its own time.',44],
 ['Flock chords','Each bird takes a note of the chord. The calls overlap, then leave space for the next group.',32,'a'],
 ['Birdsong','Several birds pass the vocal line between them. Listen for the answer across the stereo field.',32,'v'],
 ['Wind choir','The same gust feeds the bass, the chord and the voice. Narrow the bands to bring the pitches forward.',32,'w'],
 ['Rain rhythm','Drops on a car roof, canvas and a puddle form the pulse. The rain behind them falls freely.',32,'r'],
 ['Spectral relay','The strongest nearby bands carry the tune. A different band takes over as the pitch travels.',32,'d'],
 ['Motion','Surf carries the bass, wind carries the chord and rain follows the voice. Hold the notes to let the bands widen.',32,'m'],
 ['Flock and rain','The flock outlines the chords while the rain plays the beat. Listen for the lead bird above them.',32,'avr'],
 ['Full forest','The full song combines the birds, rain, moving resonances and spectral relay. Adjust each layer as it plays.',128,'avrmd']
]
const defaults={tempo:108,human:0,bed:66,melody:78,chords:94,bass:65,density:67,tuning:82,birds:68,rhythm:78,focus:80,reach:2,boost:66,relay:68,resonance:85}
const harmony={D:[38,54,57,62],A:[33,52,57,61],Bm:[35,54,59,62],G:[31,50,55,59],Em7:[40,52,55,59,62],A7:[33,52,55,61],G6:[31,52,55,59],Asus:[33,52,57,62]}
// One chord per bar. Half beats mark the intended syllables, independent of the recording's drift.
const changes='D A Bm G D A Em7 A7 D A Bm G D A Em7 A D A Em7 G6 Em7 G6 Asus A D A G Em7 G6 Asus Asus A'.split(' ')
const lines=[
 [57,57,57,59,57,57,57,59,57],[52,52,54,54,54,54,49,50],
 [54,54,54,54,54,57,54,52],[50,52,54,54,54,47,49,50],
 [57,57,59,57,57,57,59,57],[52,52,54,54,54,49,50],
 [54,54,54,54,54,57,54,52],[50,54,52,54,54,47,49,50],
 [47,52,54,55,54,50],[57,55,54,49,47,50,50,52,50],
 [50,52,52,55,54,50],[57,55,54,50,52,54,52],
 [47,52,54,55,54,50],[57,55,54,49,47,50,49],
 [47,49,52,54,55,54,50],[57,55,54,50,52,54,52]]
const times={9:[0,1,2,3,5,7,9,11,12],8:[0,1,2,4,6,8,10,12],7:[0,1,2,4,6,8,12],6:[0,1,2,3,4,6]}
const tune=Array(256).fill(null)
lines.forEach((line,j)=>line.forEach((n,k)=>{tune[16*j+(j>=9&&j%2?[0,2,4,6,7,8,12,13,14]:times[line.length])[k]]=n}))
function decode(bank){
 const result={}
 for(const [key,value] of Object.entries(bank)){
  const raw=atob(value),a=new Float32Array(raw.length/2)
  for(let i=0;i<a.length;i++)a[i]=((raw.charCodeAt(2*i)|raw.charCodeAt(2*i+1)<<8)<<16>>16)/32768
  result[key]=a
 }
 return result
}
class Band {
 constructor(){this.x=this.y=0;this.n=0;this.energy=0;this.gain=0}
 set(n,width){
  const f=hz(n),r=Math.exp(-Math.PI*width/SR)
  this.c=r*Math.cos(TAU*f/SR);this.s=r*Math.sin(TAU*f/SR);this.g=Math.sqrt(1-r*r)
 }
 tick(u){
  const x=this.x
  this.x=x*this.c-this.y*this.s+u*this.g
  this.y=x*this.s+this.y*this.c
  return this.x
 }
}
// Each candidate is an analytic band of the live input. Rotation translates its
// center by a few Hz. Old and new candidates overlap during a handoff.
class Relay{
 constructor(){
  this.pool=Array.from({length:55},(_,i)=>{
   const b=new Band();b.n=i+40;b.set(b.n,Math.max(4,hz(b.n)*.019));return b})
  this.paths=Array.from({length:6},()=>({now:null,old:null}))
  this.swaps=0
 }
 select(i,n,reach,boost){
  const p=this.paths[i]
  let best=-1,b
  for(const c of this.pool){
   const d=Math.abs(c.n-n)
   if(d>reach)continue
   const score=(.0001+c.energy)**.36*(1-.55*d/(reach+.01))*(p.now?.b===c?1.48:1)
   if(score>best){best=score;b=c}
  }
  if(!b)return
  if(p.now?.b!==b){
   if(p.now)this.swaps++
   p.old=p.now;p.now={b,x:1,y:0};p.mix=0
  }
  const q=p.now,angle=TAU*(hz(n)-hz(b.n))/SR
  q.c=Math.cos(angle);q.s=Math.sin(angle)
  q.amp=(.22+boost*1.3)/Math.sqrt(.025+b.energy*2)
 }
 shift(q){
  if(!q)return 0
  const x=q.x
  q.x=q.c*x-q.s*q.y;q.y=q.s*x+q.c*q.y
  return (q.b.x*q.x-q.b.y*q.y)*q.amp
 }
 tick(u){
  for(let j=0;j<this.pool.length;j++){
   const b=this.pool[j];b.tick(u);b.energy+=.00085*(b.x*b.x+b.y*b.y-b.energy)
  }
 }
 get(i){
  const p=this.paths[i]
  p.mix=Math.min(1,p.mix+1/1152)
  if(p.mix===1)p.old=null
  return this.shift(p.now)*p.mix+this.shift(p.old)*(1-p.mix)
 }
}
class Forest {
 constructor(bank,pitches,contours){
  this.contours=contours
  this.a=bank;this.pitches=pitches;this.cfg={...defaults};this.seed=329;this.clock=0
  this.voices=[];this.loop=false;this.hold=false;this.end=false;this.play=false
  this.fx=new Float32Array(11100);this.jump(0)
 }
 rand(){this.seed=(Math.imul(this.seed,1664525)+1013904223)>>>0;return this.seed/4294967296}
 jump(id,beat=0){
  this.id=id;this.mode=parts[id][3]||'';this.len=parts[id][2];this.beat=beat
  this.end=false;this.step=Math.floor(beat*2)-1;this.due=beat;this.voices.length=0
  this.bands=Array.from({length:7},()=>new Band());this.relay=new Relay()
  this.energy=0;this.lock=this.hold?0:1;this.age=0;this.lead=57;this.chord='D'
  this.fx.fill(0)
  for(let i=0;i<this.step+1;i++)if(tune[i])this.lead=tune[i]
  this.tones();this.nextDrop=0;this.nextCall=0
 }
 tones(){
  const [root,...notes]=harmony[this.chord]
  this.targets=[this.lead+12,this.lead+24,root+12,...notes,notes[0]+12].slice(0,7)
 }
 sound(key,speed,level,pan,delay=0,limit=Infinity){
  const x=this.a[key],size=Math.min(x.length-1,limit*SR*speed)
  this.voices.push({x,speed,pos:-delay*SR*speed,size,l:level*Math.sqrt(1-pan),r:level*Math.sqrt(1+pan)})
 }
 call(note,role,delay=0){
  const i=Math.floor(this.rand()*this.pitches.length),n=this.pitches[i]
  const natural=this.hold||note==null
  const target=natural?n:note+36
  const ratio=natural?1:2**((target-n)/12)
  const vol=this.cfg.birds*.01*(role==='lead'?.64*this.cfg.melody/100:.39*this.cfg.chords/100)
  const left=(4-this.beat%4)*60/this.cfg.tempo-delay
  this.sound('bird'+i,ratio,vol,this.rand()*1.76-.88,delay,natural?.75:Math.min(.68,Math.max(.06,left)))
  if(!natural){const v=this.voices.at(-1);v.contour=this.contours[i];v.remaining=Math.min(.68,left)*SR}
 }
 event(){
  const k=this.step,mode=this.mode,c=this.cfg
  const hit=tune[k]
  if(this.hold)return
  const before=this.lead,prev=this.chord
  this.chord=changes[Math.floor(k/8)]||'D'
  if(hit)this.lead=hit
  this.tones()
  if(before!==this.lead||prev!==this.chord)this.energy=1
  if(mode.includes('v')&&hit)this.call(hit,'lead')
  if(mode.includes('a')){
   const g=harmony[this.chord].slice(1)
   const j=(Math.floor(k/2)+Math.floor(k/8))%g.length
   if(k%2===0||this.rand()<c.density/160){
    if(c.density>0&&(k%8===0||this.rand()<.39+c.density/110))this.call(g[j],'chord')
    if(this.rand()<c.density/125)this.call(g[(j+1)%g.length],'chord',60/c.tempo/16)
    if(k%8===0&&c.density>40)this.call(g[(j+2)%g.length],'chord',60/c.tempo/8)
   }
  }
  if(mode.includes('r')){
   const kind=[0,2,1,2,0,2,1,2][k%8]
   const v=c.rhythm*.01
   this.sound('hit'+kind+Math.floor(this.rand()*7),kind===0?.73:1,[1.25,.78,.46][kind]*v,(kind-1)*.22)
   for(let i=0;i<3;i++)this.sound('hit2'+Math.floor(this.rand()*7),.86+this.rand()*.28,.14*v,this.rand()*1.8-.9,this.rand()*.059)
   if(k%8===5)this.sound('hit0'+Math.floor(this.rand()*7),.82,.6*v,.05,.25*60/c.tempo)
  }
 }
 update(){
  const c=this.cfg,m=this.mode
  this.lock+=((this.hold?0:1)-this.lock)*.011
  this.energy*=.995
  if(this.hold&&this.clock>=this.nextCall&&(m.includes('a')||m.includes('v'))){
   this.call(null,m.includes('a')?'chord':'lead');this.nextCall=this.clock+SR*(.27+this.rand()*.91)
  }
  if(this.hold&&m.includes('r')&&this.clock>=this.nextDrop){
   this.sound('hit'+Math.floor(this.rand()*3)+Math.floor(this.rand()*7),1,.28*c.rhythm/100,this.rand()-.5)
   this.nextDrop=this.clock+SR*(.065+this.rand()*.32)
  }
  const solo=m==='w',mix=m.length>1
  for(let i=0;i<7;i++){
   const b=this.bands[i],n=this.targets[i]||this.targets[3]
   if(!b.n)b.n=n
   if(!this.hold)b.n+=(n-b.n)*(solo?.29:i<2?.075:.042)
   const sharp=(solo?1:.48+.52*this.energy)*this.lock*c.focus/100
   const width=2+(i<2?96:58)*Math.exp(-4.6*sharp)
   b.set(b.n,width)
   const gain=[.29,.17,.17,.143,.143,.143,.089][i]*(i<2?c.melody:i===2?c.bass:c.chords)/100
   b.gain+=(gain*(.41+.59*this.lock)*(m==="m"?1.23:1)*(mix?.76:1)*c.resonance/100-b.gain)*.15
   if(i<6&&m.includes('d')&&this.age%1280<128&&!this.hold)
    this.relay.select(i,Math.round(n),c.reach,c.boost/100)
  }
 }
 block(L,R){
  for(let j=0;j<L.length;j++){
   if(this.beat>=this.len){
    if(this.loop)this.jump(this.id)
    else if(this.id<parts.length-1)this.jump(this.id+1)
    else this.end=true
   }
   if(this.end){L[j]=R[j]=0;continue}
   const c=this.cfg,m=this.mode,a=this.a,t=this.clock++
   if(!this.id){
    const q=Math.round(this.beat*SR*60/108)
    L[j]=a.intro0[q]||0;R[j]=a.intro1[q]||0;this.beat+=108/60/SR;continue
   }
   if(this.beat>=this.due&&this.step+1<this.len*2){
    this.step++;this.event();this.due=(this.step+1)/2+(this.rand()-.5)*.12*c.human/100
   }
   if(this.age%128===0)this.update()
   const wind=a.wind[t%a.wind.length],sea=a.sea[t%a.sea.length],rain=a.rain[t%a.rain.length]
   const field=.48*wind+.43*sea+.38*rain,ambient=c.bed/100
   let l=ambient*(field+.22*a.rain[(t+45931)%a.rain.length]),r=ambient*(field+.29*a.sea[(t+72117)%a.sea.length])
   if(m!=='a'&&m!=='v'&&m!=='avr'){
    const bg=a.trees[t%a.trees.length]*ambient*.26*(.6+.4*Math.sin(t*.000062))
    l+=bg;r+=.54*bg
   }
   if(m.includes('w')||m.includes('m')){
    for(let i=0;i<7;i++){
     const b=this.bands[i],src=m==='w'?wind:i<2?.44*rain+.56*wind:i===2?sea:i%2?wind:.6*sea+.4*rain
     const v=b.tick(src)*b.gain,pan=i<3?.03:i%2?.45:-.45
     l+=v*(1+pan);r+=v*(1-pan)
    }
   }
   if(m.includes('d')){
    this.relay.tick(field)
    let sum=0
    for(let i=0;i<6;i++)sum+=this.relay.get(i)*(i<2?c.melody*.0021:i===2?c.bass*.0016:c.chords*.00114)
    sum*=this.lock*c.relay/100*(m==='d'?1:.59)
    l+=sum;r+=sum
   }
   let dl=0,dr=0
   for(let i=this.voices.length-1;i>=0;i--){
    const v=this.voices[i],p=v.pos
    if(p>=v.size){this.voices.splice(i,1);continue}
    if(p>=0){
     const k=p|0,s=(v.x[k]+(p-k)*(v.x[k+1]-v.x[k]))*Math.min(1,(v.size-p)/(260*v.speed))
     dl+=s*v.l;dr+=s*v.r
    }
    let speed=v.speed
    if(v.contour&&p>=0){
     const j=p/64,h=j|0,z=v.contour
     speed*=1+((z[h]||1)*(1-j+h)+(z[h+1]||1)*(j-h)-1)*c.tuning/100
     if(--v.remaining<420)v.size=Math.min(v.size,p+Math.max(0,v.remaining)*speed)
    }
    v.pos+=speed
   }
   const d=t%this.fx.length,echo=this.fx[d]
   this.fx[d]=(dl+dr)*.5+echo*.26
   l+=dl+.23*echo;r+=dr+.21*this.fx[(d+1739)%this.fx.length]
   const fade=(m.length>3?.64:m.length>1?.81:m==="d"?.84:1)*smooth(this.age++/(.27*SR))*smooth((this.len-this.beat)/.28)
   L[j]=fade*.88*Math.tanh(l*1.39);R[j]=fade*.88*Math.tanh(r*1.39)
   this.beat+=c.tempo/60/SR
  }
 }
}
if(typeof module!=='undefined')module.exports={Forest,parts,decode,defaults,harmony,hz}
// The browser runs at 48 kHz. Preserve the 24 kHz field clock.
function stereo(e,l,r){
 if(!e.left){e.left=new Float32Array(l.length/2);e.right=e.left.slice();e.l=0;e.r=0}
 e.block(e.left,e.right)
 for(let i=0;i<e.left.length;i++){
  l[i*2]=(e.l+e.left[i])*.5;r[i*2]=(e.r+e.right[i])*.5
  l[i*2+1]=e.l=e.left[i];r[i*2+1]=e.r=e.right[i]
 }
}
function control(e,d){
 if(d.serial!=null)e.serial=d.serial; if(d.cfg)Object.assign(e.cfg,d.cfg)
 if('loop' in d)e.loop=d.loop
 if('hold' in d){
  if(e.hold&&!d.hold){
   e.chord=changes[Math.max(0,Math.floor(e.step/8))]||'D'
   for(let k=e.step;k>=0;k--)if(tune[k]){e.lead=tune[k];break}
   e.tones();e.energy=1
  }
  e.hold=d.hold
 }
 if('id' in d)e.jump(d.id,d.beat||0)
 if('play' in d)e.play=d.play
}
function report(e){return {serial:e.serial,id:e.id,beat:e.beat,lead:e.lead,chord:e.chord,swaps:e.relay.swaps,end:e.end,clock:e.clock}}
if(typeof AudioWorkletProcessor!=='undefined'){
 class Player extends AudioWorkletProcessor{
  constructor(){super();this.n=0;this.port.onmessage=({data:d})=>{
   if(d.bank)this.e=new Forest(d.bank,d.pitches,d.contours)
   control(this.e,d)
  }}
  process(_,out){
   if(this.e?.play){
    stereo(this.e,...out[0])
    if(++this.n%7===0||this.e.end)this.port.postMessage(report(this.e))
    if(this.e.end)this.e.play=false
   }
   return true
  }
 }
 registerProcessor('fieldwork',Player)
}
