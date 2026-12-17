exec(open('notes.py').read().split('for t in')[0])
from scipy.signal import stft
from PIL import Image,ImageDraw
for l,r in [(216,226),(226,236),(236,246)]:
 f,t,z=stft(y[(l-213)*s:(r-213)*s],s,nperseg=2400,noverlap=2280,nfft=12000)
 a=20*np.log10(1e-8+abs(z[:1200]))
 a+=np.linspace(0,18,len(a))[:,None]
 im=Image.fromarray(np.uint8(np.clip((a[::-1]+66)*5.5,0,255))).convert('RGB')
 d=ImageDraw.Draw(im,'RGBA')
 for i in np.arange(0,2001,50):
  d.line((i,0,i,1200),fill=(255,100,50,90 if i%200==0 else 40))
  if i%100==0:
   for j in (0,600,1100):d.text((i+2,j),str(l+i/200),fill='orange')
 for k in range(100,2400,100):
  j=1200-k/2
  d.line((0,j,2000,j),fill=(0,255,255,45))
  d.text((2,j),str(k),fill='cyan')
 im.save(f'{l}.jpg',quality=94)
