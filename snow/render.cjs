const fs=require('fs'),Snow=require('./engine.js'),dir='work/snow/'
const read=name=>new Float32Array(fs.readFileSync(dir+name+'.raw').buffer)
const score=JSON.parse(fs.readFileSync(dir+'score.json')),engine=new Snow(score,read('song'),read('field'))
let y=new Float32Array(Math.round(score.end*48000)*2),l=new Float32Array(128),r=l.slice()
for(let i=0;i<y.length;i+=256){
 engine.block(l,r)
 for(let j=0;j<128;j++){y[i+2*j]=l[j];y[i+2*j+1]=r[j]}
}
if(!y.every(Number.isFinite))throw Error('invalid mix')
fs.writeFileSync(dir+'mix.raw',y)
