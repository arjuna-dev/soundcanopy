const pw=require('playwright-core');
(async()=>{
const b=await pw.chromium.launch({executablePath:'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true,args:['--mute-audio']})
try{
const p=await b.newPage({viewport:{width:1280,height:900}});
p.on('pageerror',e=>console.log(e));p.on('console',m=>console.log(m.text()));
await p.goto('file://'+process.cwd()+'/outputs/Canopy.html')
await p.screenshot({path:'work/page.png'})
await p.click('#play')
await p.waitForFunction(()=>playing,{},{timeout:6000});
console.log(await p.evaluate(()=>[time(),...tracks.map(x=>x.duration)]))
for(const label of ['Still','Phase','Two ears','Scan']){
 await p.getByRole('button',{name:label,exact:true}).click()
 await p.waitForTimeout(220)
 console.log(await p.evaluate(()=>[time(),mode,...gains.map(x=>x.gain.value)]))
}
await p.click('#play')
await p.getByRole('button',{name:'Motion'}).click()
await p.waitForTimeout(180)
console.log(await p.evaluate(()=>[time(),playing]))
await p.click('#restart')
await p.waitForTimeout(200)
console.log(await p.evaluate(()=>[time(),playing]))
await p.setViewportSize({width:390,height:850})
await p.screenshot({path:'work/mobile.png',fullPage:true})
console.log(await p.evaluate(()=>[document.body.scrollWidth,innerWidth]))
}finally{await b.close()}
})()
