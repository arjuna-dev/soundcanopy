# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2","scipy>=1.14","soundfile>=0.13"]
# ///
"""Run uv run lab/build.py. The worklet and command line renderer use the same engine."""
import base64,json,subprocess,html,io
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
here=Path(__file__).resolve().parent
root=here.parent
work=root/'work/lab'
work.mkdir(parents=True,exist_ok=True)
rate=24000
def norm(x,r=.1):
    return np.tanh(x*r/(np.std(x)+1e-9))
def read(code,lo=65,hi=10400):
    x,s=sf.read(next((here/'assets').glob(f'*-{code}-*.wav')))
    x=signal.resample_poly(x,80,147)
    return signal.sosfilt(signal.butter(3,[lo,hi],fs=rate,btype='bandpass',output='sos'),x)
def fade(x,n):
    x=x.copy()
    w=np.sin(np.linspace(0,np.pi/2,n))**2
    x[:n]*=w;x[-n:]*=w[::-1]
    return x
def loop(ids,lo,hi):
    # Crossfade at every seam including the wrap.
    ys=[norm(read(i,lo,hi)) for i in ids]
    h={70:103423,42:110011,210:101137,1300:106557}.get(lo,105600)
    z=np.zeros(h*len(ys))
    for j,y in enumerate(ys):
        z[(j*h+np.arange(len(y)))%len(z)]+=fade(y,len(y)-h)
    return z
bank={}
def add(k,x):
    bank[k]=base64.b64encode((np.clip(x,-1,1)*32767).astype('<i2').tobytes()).decode()
for k,ids,l,h in [('wind',[117504,117773],70,4700),('sea',[182613,125966],42,5900),
                    ('rain',[157149,202898,117625],210,10700),('trees',[187769,223127],1300,7900)]:
    add(k,loop(ids,l,h))
x,s=sf.read(root/'outputs/Canopy.wav',frames=round(rate*2*44*60/108))
# A preview of the actual introduction, shown only before playback.
f,t,z=signal.stft(x[:,0],s,nperseg=4096,noverlap=3072)
r=np.geomspace(11000,45,450)*4096/s
mag=abs(z[r.astype(int),:1100])
v=np.clip((20*np.log10(mag+1e-8)+81)/57,0,1)
rgb=np.uint8(np.stack([6+249*v**2,28+187*np.sin(v*1.86),27+147*np.sin(v*2.61)],axis=-1))
preview=base64.b64encode(subprocess.check_output(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1100x450','-i','pipe:0','-frames:v','1','-f','mjpeg','-q:v','3','pipe:1'],input=rgb.tobytes())).decode()
for i in range(2):add('intro'+str(i),signal.resample_poly(x[:,i],1,2))
# Trim single field calls and measure the energy weighted median ridge in log pitch.
pitches=[]
contours=[]
for code,spans in [(181132,[(.36,.79),(.96,1.32),(3.10,3.69),(3.94,4.38)]),
                   (182795,[(0,.29),(.56,.94),(1.22,1.67),(2,2.35)]),
                   (122616,[(.03,.36),(.36,.69),(2.56,2.96),(3.10,3.76),(3.94,4.36)]),
                   (223127,[(.08,.52),(.68,1.03),(3.91,4.24)])]:
    y=read(code,1550,7800)
    for a,b in spans:
        x=fade(y[int(a*rate):int(b*rate)],340)
        f,t,z=signal.stft(x,rate,nperseg=512,noverlap=448,nfft=2048)
        p=abs(z).max(0)**3
        m=69+12*np.log2(np.maximum(1,f[abs(z).argmax(0)])/440)
        order=m.argsort()
        n=float(m[order][np.searchsorted(p[order].cumsum(),p.sum()/2)])
        # Smooth the dominant ridge and store a local speed correction.
        # A confidence weight leaves the breath between whistles alone.
        from scipy.ndimage import gaussian_filter1d,median_filter
        conf=np.minimum(1,(p/p.max())**.5*6)
        local=gaussian_filter1d(median_filter(m,5),2)
        contours.append(np.round(2**(np.clip(n-local,-5,5)*conf/12),5).tolist())
        add('bird' +str(len(pitches)),norm(x,.135));pitches.append(round(n,3))
# Draw rain accents from actual transients on three surfaces.
for j,(code,lo,hi) in enumerate([(73260,50,620),(117625,380,5100),(202898,2300,10200)]):
    x=read(code,lo,hi)
    ids=signal.find_peaks(abs(x),distance=5500)[0]
    ids=sorted((i for i in ids if 250<i<len(x)-5500),key=lambda i:-abs(x[i]))[:7]
    for k,i in enumerate(ids):
        y=x[i-200:i+5100]*np.exp(-np.arange(5300)/[2050,1210,790][j])
        add(f'hit{j}{k}',norm(fade(y,94),.105))
data=dict(pitches=pitches,bank=bank,contours=contours)
(work/'data.json').write_text(json.dumps(data))
page=(here/'index.html').read_text().replace('@ENGINE@',(here/'engine.js').read_text()).replace('@DATA@',json.dumps(data))
page=page.replace('@PREVIEW@',preview).replace('@CREDITS@',html.escape((here/'assets/credits.txt').read_text()))
(root/'outputs/Fieldwork.html').write_text(page)
subprocess.run(['node',str(here/'render.cjs')],cwd=root,check=True)
y=np.fromfile(work/'default.raw','<f').reshape(-1,2)
assert np.isfinite(y).all()
sf.write(root/'outputs/Fieldwork.wav',y,rate,subtype='PCM_24')
