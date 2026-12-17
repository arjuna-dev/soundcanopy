const fs=require('fs'),{Forest,decode,parts}=require('./engine.js')
const data=JSON.parse(fs.readFileSync('work/lab/data.json'))
const engine=new Forest(decode(data.bank),data.pitches,data.contours)
const file=fs.openSync('work/lab/default.raw','w')
let stats=parts.map(()=>[0,0,0])
const l=new Float32Array(128),r=l.slice(),z=new Float32Array(256)
while(!engine.end){
 engine.block(l,r)
 const s=stats[engine.id]
 for(let i=0;i<128;i++){z[2*i]=l[i];z[2*i+1]=r[i];s[0]+=l[i]**2;s[1]++;s[2]=Math.max(s[2],Math.abs(l[i]))}
 fs.writeSync(file,z)
}
fs.closeSync(file)
stats.forEach(([sum,n,p],i)=>console.log(parts[i][0],Math.sqrt(sum/n).toFixed(3),p.toFixed(3)))
