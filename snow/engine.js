// Shared by the offline render and the audio thread. Positions use score seconds.
const rate=48000, tau=Math.PI*2, clamp=x=>Math.min(1,Math.max(0,x))
function ease(x){x=clamp(x);return x*x*(3-2*x)}
function row(rows,t){let i=0;while(i+1<rows.length&&rows[i+1][0]<=t)i++;return rows[i]}
class Snow {
 constructor(score,song,field){
  this.s=score;this.song=song;this.field=field;this.bpm=score.bpm;this.hold=false;this.seek(0)
 }
 seek(t){
  this.t=t;this.water=Math.round(Math.max(0,t-this.s.woods+5)*rate)
  this.cursor=Math.round(t*rate);this.last=this.cursor;this.age=0
  this.bands=Array.from({length:5},()=>({x:0,y:0,n:null}))
  this.sharp=0;this.focus=0;this.speed=this.bpm/108;this.steps=0
 }
 // Match adjacent pieces by their waveform so tempo changes preserve pitch.
 grain(){
  const ideal=Math.round(this.t*rate),src=this.song
  this.last=this.cursor
  let best=ideal,score=-Infinity
  if(Math.abs(ideal-this.cursor)>1){
   for(let k=Math.max(0,ideal-620);k<=ideal+620;k+=4){
    let xy=0,xx=1e-10
    for(let j=0;j<960;j+=16){
     const a=src[(k+j)*2],b=src[(this.last+j)*2]
     xy+=a*b;xx+=a*a
    }
    const q=xy/Math.sqrt(xx)-Math.abs(k-ideal)*.000001
    if(q>score){score=q;best=k}
   }
  }
  this.cursor=best;this.age=0
 }
 tune(m){
  const v=row(this.s.voice,m)[1],g=row(this.s.chords,m)[1]
  const target=[v+12,v+24,g[0]+12,g[2],g[g.length-1]]
  let motion=0
  for(let i=0;i<5;i++){
   const b=this.bands[i]
   if(b.n===null)b.n=target[i]
   if(!this.hold){
    const d=target[i]-b.n
    motion=Math.max(motion,Math.abs(d)*(i<2?1:.48))
    b.n+=d*(1-Math.exp(-128/rate/(i<2?.087:.22)))
   }
  }
  // The centers stay fixed on hold. As their velocity falls, the same
  // filters gradually widen. Each still receives fresh water samples.
  this.focus=Math.max(this.focus*Math.exp(-128/rate/.94),clamp(motion/1.2))
  this.sharp=(this.sharp||0)+(this.focus-(this.sharp||0))*.033
  for(let i=0;i<5;i++){
   const b=this.bands[i],f=440*2**((b.n-69)/12)
   const width=(i<2?95:53)*Math.exp(-3.25*this.sharp)+2
   const a=Math.exp(-Math.PI*width/rate)
   b.c=a*Math.cos(tau*f/rate);b.s=a*Math.sin(tau*f/rate)
   b.level=Math.sqrt(1-a*a)*[.245,.179,.106,.085,.075][i]
  }
 }
 block(L,R){
  for(let j=0;j<L.length;j++){
   const t=this.t,m=t-this.s.woods
   if(t>=this.s.end){L[j]=R[j]=0;continue}
   this.speed+=(this.bpm/108-this.speed)*.00042
   let l=0,r=0
   if(m<2.9){
    if(this.age>=1920)this.grain()
    const w=ease(this.age/960),a=this.last*2,b=this.cursor*2
    const env=1-ease((m+.3)/3)
    l=((1-w)*this.song[a]+w*this.song[b])*env
    r=((1-w)*this.song[a+1]+w*this.song[b+1])*env
    this.last++;this.cursor++;this.age++
   }
   if(m>=-5){
    if((this.steps++%128)===0)this.tune(m-10)
    const i=(this.water++%(this.field.length/2))*2
    const u=this.field[i],v=this.field[i+1]
    let x=u,y=v
    for(let k=0;k<5;k++){
     const b=this.bands[k],pan=[.48,.56,.38,.67,.28][k]
     const old=b.x
     b.x=old*b.c-b.y*b.s+(u*pan+v*(1-pan))*b.level
     b.y=old*b.s+b.y*b.c
     x+=b.x*2*pan;y+=b.x*2*(1-pan)
    }
    const env=1.17*ease((m+5)/5)*(1-ease((m-96)/5))
    l+=x*env;r+=y*env
   }
   L[j]=.93*Math.tanh(l/.93);R[j]=.93*Math.tanh(r/.93)
   this.t+=this.speed/rate
  }
 }
}
if(typeof module!=='undefined')module.exports=Snow
