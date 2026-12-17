# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2","scipy>=1.14","soundfile>=0.13","pillow>=11"]
# ///
"""Run uv run snow/build.py from the project root. Requires node and ffmpeg.
The time axis uses performance seconds at 108 BPM. Edit notes below by ear.
Canopy.py supplies spectral brushes. No original recording needed.
"""
import sys,json,base64,subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'outputs'))
import Canopy as c
out=root/'outputs'
tmp=root/'work/snow'
tmp.mkdir(exist_ok=True,parents=True)
BPM=108
# Silence between phrases is a held address in the forest.
phrases=[
'2.04 A 2.34 A 2.61 A 2.83 b 3.48 A 4.02 A 4.62 A 5.12 B 5.47 A 5.92',
'7.08 E 7.39 E 7.74 F# 8.38 F# 8.96 F# 9.45 F# 9.78 C# 10.29 D 10.82',
'11.94 F# 12.21 F# 12.54 F# 13.13 F# 13.65 F# 14.17 A 14.51 F# 15 E 15.59',
'16.56 D 16.84 E 17.26 F# 17.81 F# 18.36 F# 18.67 b 19.18 C# 19.7 D 20.13',
'21.34 A 21.65 A 22.01 b 22.51 A 23.04 A 23.54 A 24.08 B 24.49 A 24.95',
'26.08 E 26.38 E 26.79 F# 27.36 F# 27.83 F# 28.12 C# 28.59 D 29.73',
'30.73 F# 31.04 F# 31.34 F# 31.87 F# 32.45 F# 32.98 A 33.29 F# 33.82 E 35.12',
'35.52 D 35.77 F# 36 E 36.28 F# 36.88 F# 37.35 b 37.96 C# 38.18 D 39.81',
'39.91 b 40.11 E 40.4 F# 40.7 G 41 F# 41.56 D 42.85',
'43.43 A 43.94 G 44.42 F# 44.87 C# 45.35 b 45.58 D 46.49 D 46.95 E 47.19 D 48.61',
'49.23 D 49.51 E 49.79 E 50.04 G 50.39 F# 50.97 D 52.3',
'52.74 A 53.29 G 53.85 F# 54.2 D 54.73 E 54.98 F 57.29 E 58.02',
'58.59 b 58.82 E 59.1 F# 59.37 G 59.71 F# 60.24 D 61.21',
'62.11 A 62.52 G 63.06 F# 63.52 C# 63.96 b 64.29 D 65.98 C# 66.3',
'67.72 b 68.01 C# 68.18 E 68.44 F# 68.78 G 69.01 F# 69.43 D 70.41',
'71.32 A 71.94 G 72.42 F# 72.83 D 73.49 E 74.06 F 75.28 E 76.94']
notes=dict(zip('b C# D E F F# G A B'.split(),[47,49,50,52,53,54,55,57,59]))
voice=[]
for line in phrases:
 a=line.split()
 for i in range(0,len(a)-1,2):
  voice.append([float(a[i]),notes[a[i+1]],float(a[i+2])-float(a[i])])
voicings={'D':[38,50,57,62,66],'A':[33,45,52,57,61,64],'Bm':[35,47,54,59,62,66],
 'G':[43,50,55,59,62,67],'Em7':[40,47,52,55,62,64],'A7':[33,45,52,55,61,64],
 'Asus':[33,45,52,57,62,64],'G6':[43,50,55,59,64,67]}
changes=[(2.81,'D'),(5,'A'),(7.36,'Bm'),(9.79,'G'),(12.17,'D'),(14.55,'A'),(16.98,'Em7'),(19.78,'A7'),
(22,'D'),(24.29,'A'),(26.71,'Bm'),(28.83,'G'),(30.99,'D'),(33.37,'A'),(35.93,'Em7'),(38.8,'A'),
(41,'D'),(43.32,'A'),(45.48,'Em7'),(47.32,'G6'),(49.62,'Em7'),(51.98,'G6'),(54.22,'Asus'),(56.96,'A'),
(59.36,'D'),(61.95,'A'),(64.52,'G'),(66.51,'Em7'),(68.95,'G6'),(71.36,'Asus'),(75.32,'A')]
chords=[[t,voicings[k]] for t,k in changes]
def paint():
 c.randomize(18)
 song=c.blank(80/c.B)
 lead=song.copy()
 prev=57
 for i,(t,n,d) in enumerate(voice):
  a=c.reed(t/c.B,n,d/c.B,prev)
  c.place(lead,t/c.B,a,.141 if d>.35 else .104,.09*np.sin(t))
  if 20<t<36 or t>59:
   c.place(lead,(t+.057)/c.B,c.reed(t/c.B,n+12,d/c.B,prev+12),.028,.51)
  prev=n
 for i,(t,g) in enumerate(chords):
  end=chords[i+1][0] if i+1<len(chords) else 77
  count=round((end-t)*1.8)
  for j in range(count):
   at=t+j*(end-t)/count
   if j%2==0:c.place(song,at/c.B,c.twig(g[0],1.32),.143 if j==0 else .09)
   for k,n in enumerate(g[1:] if j%2==0 else g[-3:][::-1]):
    c.place(song,(at+.016*k)/c.B,c.twig(n,min(1.23,end-at+.2)),c.rand(.053,.079)*[1,.57,.74,.53][j%4],-.36+.17*k)
   c.place(song,at/c.B,c.knock(j%2==0),.075 if j%2==0 else .032)
   c.place(song,(at+.29)/c.B,c.drop(c.rand(1350,3500)),.034,c.rand(-.8,.8))
   if j%2:c.place(song,(at+.32)/c.B,c.twig(g[-1]+12,.47),.034,.63)
 song=c.room(song,.27)+c.room(lead,.34,2.6)
 intro=c.opening()[:c.samples(44*c.B)]
 intro*=np.interp(np.arange(len(intro))/c.SR,[0,6,19,22,24],[1.22,1,.76,1.22,1.22])[:,None]
 music=np.concatenate([intro,song])
 c.randomize(33)
 layers,sky=c.forest(140/c.B)
 field=.049*layers[0]+.041*layers[1]+.031*layers[2]+.021*layers[3]+.93*sky
 c.place(field,97/c.B,c.bird(0),.125,.4)
 for name,x in [('song',music),('field',field)]:
  c.limit(x).astype('<f').tofile(tmp/(name+'.raw'))
  subprocess.run(['ffmpeg','-loglevel','error','-y','-f','f32le','-ar','48000','-ac','2','-i',str(tmp/(name+'.raw')),'-b:a','224k',str(tmp/(name+'.mp3'))],check=True)
if __name__=='__main__':
 if '--pack' not in sys.argv:paint()
 config=dict(voice=voice,chords=chords,bpm=BPM,intro=44*c.B,woods=44*c.B+77,end=44*c.B+77+101)
 (tmp/'score.json').write_text(json.dumps(config))
 subprocess.run(['node','snow/render.cjs'],cwd=root,check=True)
 x=np.fromfile(tmp/'mix.raw','<f').reshape(-1,2)
 sf.write(out/'Snow.wav',x,48000,subtype='PCM_24')
 c.spectrum(x,3200,570).save(tmp/'map.jpg',quality=93)
 html=(root/'snow/player.html').read_text()
 for key,file in [('MAP','map.jpg'),('SONG','song.mp3'),('FIELD','field.mp3')]:
  html=html.replace('@'+key+'@',base64.b64encode((tmp/file).read_bytes()).decode())
 (out/'Snow.html').write_text(html.replace('@SCORE@',json.dumps(config)).replace('@ENGINE@',(root/'snow/engine.js').read_text()))
