# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "scipy>=1.14", "soundfile>=0.13", "pillow>=11"]
# ///
"""Canopy. Run with uv run Canopy.py. All sound originates in spectral drawings.
Numbers in the score are quarter beats and MIDI pitches (60 = middle C).
The reference recording is not used at render time. Optional ffmpeg makes the player.
"""
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal, fft
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from PIL import Image, ImageDraw, ImageFont
import shutil, subprocess, base64, time

# Edit here, then render. Acoustic details such as leaf impacts stay in seconds.
BPM = 108
SEED = 8319
TRANSPOSE = 0
MOTION = 1.0                 # 0 for an untouched forest, 1 for full movement
LEAD, STRINGS, DRIZZLE = 1., 1., 1.
OUT = Path(__file__).resolve().parent
SR = 48000
B = 60 / BPM
SONG, WOODS, END = 44, 100, 184
TAU = 2*np.pi
def samples(s): return round(s*SR)
def hz(n): return 440*2**((np.asarray(n)+TRANSPOSE-69)/12)
def unit(x): return np.clip(x,0,1)
def ease(x):
    v=unit(x)
    return v*v*(3-2*v)
def rms(x): return np.sqrt(np.mean(x*x)+1e-18)
def line(t,knots): return np.interp(t,*zip(*knots))
def ramp(t,l,r,a,b): return ease((t-l)/a)*ease((r-t)/b)
def aircut(x,f,kind='highpass',n=2):
    return signal.sosfilt(signal.butter(n,f,kind,fs=SR,output='sos'),x,axis=0).astype('f')
def randomize(k):
    global rng,rand
    rng=np.random.default_rng(SEED+k)
    rand=rng.uniform

# Each row is one column of the spectrogram. Curves have continuously integrated
# phase. The short Hann spectrum is the antialiased brush for a fractional bin.
# Wide brushes instead paint independent random phases under a moving mask.
class Paper:
    def __init__(self,seconds,n=2048):
        self.n=n
        self.h=n//8
        self.length=samples(seconds)
        self.t=np.arange(int(np.ceil(self.length/self.h))+1)*self.h/SR
        self.F=np.arange(n//2+1)*SR/n
        self.z=np.zeros((len(self.t),len(self.F)),np.complex64)
    def stroke(self,freq,level,phase=None):
        f=np.broadcast_to(freq,self.t.shape)
        ph=np.cumsum(f)*(TAU*self.h/SR)-f*(np.pi*self.h/SR)
        ph+=rand(0,TAU) if phase is None else phase
        k=f*self.n/SR
        i=np.rint(k).astype(int)[:,None]+np.arange(-5,6)
        u=k[:,None]-i
        shape=.5*np.sinc(u)+.25*(np.sinc(u-1)+np.sinc(u+1))
        s=level*np.exp(1j*ph)*(.5*self.n)
        ok=(i>0)&(i<self.n//2)
        self.z[np.arange(len(f))[:,None],i.clip(0,self.n//2)]+=shape*s[:,None]*ok
    def mist(self,f,w,amp,lo=0,hi=17000):
        i=slice(max(1,int(lo*self.n/SR)),min(self.n//2,int(hi*self.n/SR)+1))
        d=(self.F[i][None,:]-np.asarray(f).reshape(-1,1))/np.asarray(w).reshape(-1,1)
        mask=np.exp(-.5*d**2)
        mask/=np.sqrt(np.sum(mask**2,axis=1,keepdims=True)+1e-12)
        shape=(len(self.t),mask.shape[1])
        noise=rng.standard_normal(shape,dtype='f')+1j*rng.standard_normal(shape,dtype='f')
        self.z[:,i]+=noise*(mask*(self.n*.71)*np.asarray(amp).reshape(-1,1))
    def read(self):
        # Overlap add a centered inverse transform. Four overlapping Hann
        # pairs at any sample give a squared window sum of 3.
        n,h=self.n,self.h
        tmp=fft.irfft(self.z,axis=1)
        tmp=np.roll(tmp,n//2,axis=1)*signal.windows.hann(n,sym=False).astype('f')/3
        y=np.zeros(len(tmp)*h+n,'f')
        for j in range(n//h):
            a=tmp[j::n//h].reshape(-1)
            y[j*h:j*h+len(a)]+=a
        y=y[n//2:n//2+self.length]
        k=min(120,len(y)//3)
        y[:k]*=np.linspace(0,1,k)
        y[-k:]*=np.linspace(1,0,k)
        return y

def blank(beats): return np.zeros((samples(beats*B),2),'f')
def place(dst,beat,x,vol=1.,pan=0.):
    i=samples(beat*B)
    if i<0: x=x[-i:]; i=0
    n=min(len(x),len(dst)-i)
    if n<=0: return
    if x.ndim==2: dst[i:i+n]+=x[:n]*vol
    else:
        for c,sign in [(0,-1),(1,1)]:
            a=i+round(max(0,-sign*pan)*.00047*SR)
            m=min(n,len(dst)-a)
            if m>0: dst[a:a+m,c]+=x[:m]*(vol*np.sqrt(1+sign*pan))
def room(x,wet=.24,size=1.8):
    # Distant canopy reflections, a different impulse for each ear.
    out=x.copy()
    for c in range(2):
        t=np.arange(samples(size))/SR
        ir=rng.normal(size=len(t))*np.exp(-7*t/size)*ease((t-.022)/.05)
        ir=aircut(aircut(ir,4800,'lowpass'),230)
        ir/=np.linalg.norm(ir)
        for d,v in [(.038,.33),(.079,.24),(.122,.18),(.193,.12)]:
            ir[samples(d*rand(.94,1.06))]+=v
        out[:,c]+=wet*signal.oaconvolve(ir,.74*x[:,c]+.26*x[:,1-c])[:len(x)]
    return out

# Small natural gestures. Each entry is a path through time and frequency.
CALLS=[
 [(0,.142,[1650,1920,2220,2280,2100,1460],.92),
  (.173,.215,[1320,1420,1640,2090,2420,2540,2510,2460,2160],1),
  (.425,.096,[2300,2350,1980,1550,1360],.68),
  (.537,.068,[1820,2030,1620,1600],.45)],
 [(0,.235,[2920,2910,2610,2080,2020,2320],1),
  (.30,.14,[2800,2720,2330,2100],.7)],
 [(0,.09,[1870,1980,2390,2610],1),(.108,.065,[2430,1710,1580],.72),
  (.22,.08,[1620,2200,2420],.77),(.31,.06,[2230,1420],.45)],
 [(0,.38,[1200,1350,1480,1460,1420,1430,1420,1370,1300,840],1),
  (.465,.195,[1050,1140,1160,1160,1010],.75)],
 [(j*.078,.058,[2900,3150,2870,2090],.8-.068*j) for j in range(7)]]
def bird(kind,pitch=1.,stretch=1.):
    paths=CALLS[kind]
    y=np.zeros(samples((paths[-1][0]+paths[-1][1]+.04)*stretch),'f')
    for start,dur,contour,v in paths:
        d=dur*stretch
        p=Paper(d,512)
        t=p.t
        s=unit(t/d)
        f=PchipInterpolator(np.linspace(0,1,len(contour)),contour)(s)*pitch
        f*=1+.009*np.sin(TAU*t*rand(24,40))+.003*rng.normal(size=len(t))
        env=v*np.sin(np.pi*s)**.69*(.91+.09*np.sin(51*t+2))
        p.stroke(f,env)
        p.stroke(f*2.008,env*(.085+.09*s))
        p.stroke(f*3,env*.023)
        p.mist(f*1.05,.15*f,.105*env)
        i=samples(start*stretch)
        y[i:i+p.length]+=p.read()
    return y
def drop(freq,d=.12,mode=0):
    p=Paper(d,512 if freq>600 else 1024)
    t=p.t
    e=ramp(t,0,d,.002,d*.42)*np.exp(-t*4/d)
    f=freq*(1+.39*(1-np.exp(-t*22/d))) if mode==0 else freq*(1+.95*np.exp(-t*17/d))
    p.stroke(f,e)
    p.stroke(f*1.59,.25*e)
    p.mist(2.1*freq,1.14*freq,.63*e*np.exp(-t*70))
    return p.read()
def wash(seconds,kind,side):
    # Cloud shapes at three different scales. Short tiles overlap by half.
    d=2.4
    y=np.zeros(samples(seconds),'f')
    for j in range(-1,int(seconds/(d/2))+1):
        p=Paper(d,4096 if kind==0 else 2048)
        t=p.t
        u=t+j*d/2
        shift=np.sin(1.83*u+.5*side)+.5*np.sin(4.8*u+side)
        if kind==0:
            p.mist(108+22*shift,70,1,35,460)
            p.mist(275+52*shift,90,.36,60,810)
            p.mist(630+138*shift,174,.11,130,1530)
        if kind==1:
            p.mist(396+80*shift,216,.84,100,1360)
            p.mist(888+127*shift,354,.67,200,2400)
            p.mist(1880+370*shift,485,.31,350,4200)
        if kind==2:
            p.mist(1700+320*shift,750,.8,600,5300)
            p.mist(4470+440*shift,1550,.61,1350,10500)
            p.mist(9460,2400,.32,3700,16800)
        seg=p.read()*np.sin(np.pi*unit(np.arange(p.length)/p.length))
        i=samples(j*d/2)
        y[max(i,0):min(i+len(seg),len(y))]+=seg[max(0,-i):min(len(seg),len(y)-i)]
    y=aircut(y,[48,124,940][kind])
    return y/rms(y)
def forest(beats,rich=True):
    # Four independent wind and brook layers plus a moving surface of rain.
    seconds=beats*B
    layers=[]
    for k in [0,1,1,2]:
        x=blank(beats)
        for c in range(2):
            w=wash(seconds,k,c)
            t=np.arange(len(w))/SR
            a=rand(0,TAU)
            x[:,c]=w*(.89+.17*np.sin(t*1.7+a)+.15*np.sin(t*.65+a)+.09*np.sin(t*3.8))
        layers.append(x)
    sky=blank(beats)
    for j in range(int(seconds*(22 if rich else 8))):
        f=2**rand(8.25,12.5)
        place(sky,rand(0,beats),drop(f,rand(.04,.155)),rand(.02,.42)**2*.43,rand(-.97,.97))
    if rich:
        for j in range(int(seconds*1.03)):
            place(sky,rand(0,beats),bird(int(rng.integers(5)),rand(.62,1.72),rand(.68,1.6)),rand(.009,.045),rand(-.93,.93))
        for j in range(int(seconds*2.1)):
            d=rand(.18,1.05)
            p=Paper(d,1024)
            t=p.t
            f=rand(3510,7300)*(1+.012*np.sin(41*t))
            e=np.sin(np.pi*unit(t/d))**.7*(.5+.5*np.sin(TAU*rand(17,61)*t))**3
            p.stroke(f,e)
            p.mist(f,95,.28*e)
            place(sky,rand(0,beats),p.read(),rand(.002,.012),rand(-.95,.95))
    return layers,sky

# I. The expanding brush splits into curved filaments, resolves to a scale
# tone, then opens again. Each pass occupies a narrower band of time.
def seed(note,d,spread):
    p=Paper(d,1024)
    t=p.t
    u=unit(t/d)
    f=hz(note)
    bell=np.sin(np.pi*u)**.84
    for j in range(-3,4):
        curve=(.027+.93*(2*u-1)**2)*spread
        q=f*2**(j*curve/5+.045*np.sin(5*np.pi*u+j)*(1-u))
        p.stroke(q,bell*(.46 if j==0 else .155)*(1+.31*np.cos((j*7+16)*u)))
    p.stroke(f*(2.71-1.71*u**.43),.14*bell**2)
    p.mist(f*(1+.6*u),.13*f,.18*bell)
    return p.read()
def opening():
    randomize(1)
    x=blank(SONG+1)
    call=bird(0)
    place(x,.28,call,.123,-.12)
    for beat,k,n,s,v,pan in [(2.4,1,.91,.89,.058,.64),(3.62,2,.9,1.03,.074,-.68),
        (5.1,0,.86,1.17,.077,.29),(5.83,4,1.22,.93,.035,-.4),(6.81,3,.72,1.32,.093,-.15)]:
        place(x,beat,bird(k,n,s),v,pan)
    for i in range(67):
        b=7+31*np.sqrt(rand())
        place(x,b,bird(int(rng.integers(5)),rand(.6,1.35),rand(.57,1.46)),rand(.014,.053),rand(-.99,.99))
    for i in range(2):
        w=wash(39*B,i,0)
        t=np.arange(len(w))/SR/B
        place(x,0,w,ease((t-1.2)/11)*(.008+.015*ease((t-18)/20)),.52-i)
    scale=[0,2,4,7,9,11]
    for layer,(start,step,d,base,amp) in enumerate([(11,1.5,4.4,36,.149),(18,1,3.3,48,.093),
            (23.5,.75,2.7,48,.078),(28,.5,1.65,48,.066),(32,.333333,1.12,60,.057),(35,.25,.88,60,.048)]):
        for j,b in enumerate(np.arange(start,38.5,step)):
            note=base+12*(j//6)+scale[j%6]
            pan=.82*np.sin(j*1.53+layer*1.2)
            place(x,b,seed(note,d*B,rand(.51,1.35)),amp*(1-.32*unit((note-66)/22)),pan)
    # A low pressure wave underneath the rising lattice.
    p=Paper(15*B,4096)
    u=unit(p.t/(15*B))
    p.stroke(hz(24+12*u**2),.14*u**1.3)
    p.mist(120+1250*u**3,100+780*u,.114*u**3)
    place(x,24,p.read())
    x=room(x,.31,2.25)
    t=np.arange(len(x))/SR/B
    x*=((1-ease((t-38.43)/.07))*(1+.35*ease((t-31)/7)))[:,None]
    # Copy the original call including its exact reflections.
    a=samples(40*B)
    m=min(samples(2.3*B),len(x)-a)
    x[a:a+m]=x[:m]*ease(np.arange(m)[::-1]/(.22*B*SR))[:,None]
    return x

# II. Measured phrase centers, with the short turns written as separate notes.
# Each row gives beat, pitch, length, weight. The last C releases into a scoop.
VOICE=[
 (0,57,1,.96),(1,55,.97,.88),(2,57,.32,.57),(2.33,59,.34,.75),(2.67,57,.33,.79),(3,55,.69,.76),
 (4,57,1,1),(5,55,.98,.9),(6,57,.32,.56),(6.33,59,.33,.78),(6.66,57,.34,.74),(7,55,.55,.82),
 (8,52,1,.96),(9,50,1,.78),(10,52,.34,.61),(10.34,53,.32,.65),(10.66,52,.34,.88),(11,50,.57,.71),
 (12,52,1,.99),(13,50,.97,.87),(14,52,.32,.62),(14.32,53,.37,.68),(14.69,52,.31,.85),(15,50,.48,.72),
 (16,57,1,1),(17,55,1,.91),(18,57,.33,.62),(18.33,59,.33,.78),(18.66,57,.34,.74),(19,55,.68,.83),
 (20,57,1,.98),(21,55,1,.86),(22,57,.38,.57),(22.51,55,.98,.71),
 (24,52,1,1),(25,50,.97,.84),(26,52,.36,.58),(26.36,53,.26,.56),(26.62,52,.37,.78),(27,50,.46,.69),
 (28,52,1,.91),(29,50,.7,.74),(30,52,.33,.56),(30.33,53,.34,.65),(30.67,52,.33,.86),(31,50,.42,.73),
 (31.45,48,.24,.62),(31.72,48,.26,.73),(32,48,1.39,.92),(33.4,48,.26,.58),(33.67,48,.31,.67),(34,50,1.39,.93),(35.4,50,.25,.57),(35.66,48,.33,.64),(36,52,1.4,.97),(37.4,50,.26,.57),(37.67,50,.32,.65),
 (38,53,1.37,.96),(39.39,52,.26,.65),(39.66,53,.34,.74),(40,55,1.37,.99),(41.41,52,.25,.55),(41.68,55,.31,.71),(42,57,.97,1.0),
 (43.45,55,.31,.98),(43.76,57,.23,.73),(44,59,1.36,1),(45.4,57,.26,.61),(45.66,59,.34,.83),
 (46,60,6.40,1.03),(52.4,59,.25,.65),(52.65,57,.28,.57),(53,60,.48,.74)]
GUITAR={
 'C':(36,48,52,55,60,64), 'Fmaj7':(41,48,53,57,60,64),
 'G':(43,47,50,55,59,67), 'Dm7':(38,50,57,60,65),
 'Am':(33,45,52,57,60,64), 'Em':(40,47,52,55,59,64),
 'Cadd9':(36,48,55,60,62,64)}
CHANGES=[(0,'C'),(8,'Fmaj7'),(16,'C'),(24,'Fmaj7'),(32,'Fmaj7'),(34,'C'),(36,'G'),
         (38,'Dm7'),(40,'Am'),(42,'Fmaj7'),(44,'Em'),(46,'C'),(52,'Cadd9'),(54,'C'),(56,None)]
def flight(t,b,n,d,prev):
    offset=(prev-n)*(.65 if abs(prev-n)<=4 else .24)
    scoop=offset*(1-ease(t/min(.122,d*.46)))
    if b in [0,4,8,20,24,38,40,46]: scoop-=1.18*np.exp(-t/.057)
    vib=(.058+.105*ease((t-.12)/.32))*np.sin(TAU*(4.83*t+.08*np.sin(t*6)+.121*b))
    return hz(n+scoop+vib-.09*ease((t-d+.115)/.12))
def reed(b,n,beats,prev):
    # A chest tone, two whistling cavities, and air that travels between them.
    d=beats*B
    p=Paper(d+.14,2048)
    t=p.t
    u=unit(t/d)
    f=flight(t,b,n,d,prev)
    e=ramp(t,0,d+.052,min(.044,.19*d),min(.124,.46*d+.03))
    e*=.79+.21*np.exp(-t*6)+.061*np.sin(t*15)+.038*np.sin(39*t)
    if beats>3:
        e*=line(u,[(0,1),(.22,.78),(.65,1.11),(1,.81)])
    p.stroke(f,.35*e)
    p.stroke(f*2,e*(.645+.12*np.cos(t*5.8)))
    p.stroke(f*3.001,e*(.23+.13*np.sin(3.14*u)))
    p.stroke(f*4.003,e*(.31+.11*np.sin(11*t)))
    p.stroke(f*(5+.11*np.exp(-t*21)),e*(.041+.11*np.exp(-t*6)))
    p.stroke(f*(6.01+.31*np.exp(-t*32)),e*.069)
    p.stroke(f*(2.006+.38*np.exp(-t*18)),e*.13*np.exp(-t*4))
    # A fine descending beak mark folds into the fourth harmonic.
    p.stroke(f*4*(1+.31*np.exp(-t*34)+.012*np.sin(72*t)),.31*e*np.exp(-t*10))
    p.stroke(f*8*(1-.22*np.exp(-t*39)+.009*np.sin(88*t)),.11*e*np.exp(-t*8))
    p.mist(3.12*f,.28*f,e*.142)
    p.mist(6.5*f,1.12*f,e*(.078+.15*np.exp(-t*11)))
    p.mist(2450+620*np.sin(3*u),870,e*.026)
    return p.read()
def twig(n,d):
    p=Paper(d,2048)
    t=p.t
    f=hz(n)*(1+.019*np.exp(-t*39)+.0017*np.sin(t*21))
    env=ramp(t,0,d,.005,d*.37)
    for j,(k,a,decay) in enumerate([(1,1,2.65),(2,.49,4),(3.006,.30,6),(4.015,.145,7),(5.42,.11,15),(8.05,.06,17)]):
        p.stroke(f*k,env*a*np.exp(-t*decay))
    p.stroke(f*(1+.28*np.exp(-t*32)),env*.39*np.exp(-11*t))
    p.mist(1700,1070,env*.5*np.exp(-41*t))
    return p.read()
def knock(deep):
    d=.37 if deep else .19
    p=Paper(d,1024)
    t=p.t
    e=ramp(t,0,d,.003,d*.54)*np.exp(-t*4/d)
    f=(58 if deep else 232)*(1+1.8*np.exp(-t*38))
    p.stroke(f,e)
    p.stroke(f*1.74,e*.37)
    p.mist(483 if deep else 1600,280 if deep else 880,e*(.26 if deep else 1.2))
    p.mist(5200,2100,e*.21)
    return p.read()
def music():
    randomize(2)
    g=blank(61)
    v=blank(61)
    rhythm=blank(61)
    for (b,ch),(end,_) in zip(CHANGES,CHANGES[1:]):
        chord=GUITAR[ch]
        for j in range(b,end):
            k=(j-b)%4
            if j>=54: continue
            if k in [0,2]:
                bass=chord[0] if k==0 else chord[0]+7
                place(g,j,twig(bass,1.95*B),.122 if k==0 else .075,.01)
                if k==0:
                    p=Paper((end-b+.28)*B,4096)
                    t=p.t
                    for i,n in enumerate(chord[1:]):
                        e=ramp(t,.024*i,p.t[-1],.32,.38)*(.86+.14*np.sin(t*6+i))
                        p.mist(hz(n),11,e*.019,50,620)
                        p.stroke(hz(n)*1.004,e*.013)
                    place(g,j,p.read(),1,.41 if b%16 else -.41)
            # A thumb stroke, a rake, and an answer from droplets on the other bank.
            picks=[(0,range(1,len(chord)),[1,.63,.87,.56][k])]
            if (j%2==1 or j%8==4) and j<52: picks.append((.58,[-1,-2,-3],.42))
            for off,indices,a in picks:
                for m,i in enumerate(indices):
                    start=j+off+.024*m+rand(-.009,.009)
                    dur=min(1.7,(end-start+.28)*B)
                    place(g,start,twig(chord[i]+rand(-.033,.033),dur),a*rand(.057,.084),(-.38 if off==0 else .49)+.045*m)
            if j%2==0 and j<52:
                place(g,j+.66,drop(hz(chord[-2]+12)/1.285,.24),.045,.67)
            if j%4==3 and j<32:
                place(g,j+.72,twig(chord[-1]+12,.43),.039,.55)
    prev=55
    for b,n,d,a in VOICE:
        place(v,b+.025,reed(b,n,d,prev),.147*a,.07*np.sin(.4*b))
        if b in [3,7,11,15,19,23,27,29,42,53]:
            place(v,b+.37,bird(2 if b%8==3 else 1,hz(n)*4/1900,.69),.024,.71 if b%8==3 else -.67)
        prev=n
    # A high, irregular double enters on the second pass like an answering bird.
    for b,n,d,a in VOICE:
        if 16<=b<32 or 39<b<46:
            p=Paper(d*B+.075,1024)
            t=p.t
            u=unit(t/(d*B+.073))
            f=hz(n+24)*(1+.108*np.exp(-t*27)-.086*u**8+.012*np.sin(t*54))
            e=np.sin(np.pi*u)**.78*(.8+.2*np.sin(34*t))
            p.stroke(f,e)
            p.stroke(2.01*f,.135*e)
            p.mist(1.5*f,245,.19*e)
            place(v,b+.084,p.read(),.038*a,.49*np.sin(b/4))
    for j in range(54):
        k=j%4
        dyn=(.56+.44*ease((j-2)/12))*(1-.74*ease((j-47)/6))
        if k in (0,2):
            place(rhythm,j,knock(True),.182*dyn,.015)
        if k in (1,3):
            place(rhythm,j+.009,knock(False),.074*dyn,-.18)
            for z in range(13):
                place(rhythm,j+rand(0,.097),drop(rand(1070,4170),.1),.021*dyn,rand(-.84,.84))
        for off,a in [(0,.46),(.56,1),(.79,.39)]:
            place(rhythm,j+off+rand(-.014,.014),drop(rand(1780,4900),rand(.073,.17)),.039*a*dyn,rand(-.83,.83))
        if j%8 in [6,7] and j<47:
            place(rhythm,j+.65,knock(True),.066,.06)
    for c in range(2):
        w=wash(59*B,2,c)
        t=np.arange(len(w))/SR/B
        rhythm[:len(w),c]+=w*(.007+.008*np.sin(np.pi*t)**4)*ramp(t,0,58,6,5)
    return room(g,.255)*STRINGS+room(v,.32,2.42)*LEAD+room(rhythm,.16,1.38)*DRIZZLE

# III. The only input to both experiments is the same synthetic forest.
# A short preview, a complete stop, then the whole phrase.
def paths(length):
    t=np.arange(length)/SR/B
    v=np.zeros((length,4),'f')
    pitch=np.zeros_like(v)
    for origin,stop in [(8,16),(20,76)]:
        prev=55
        for b,n,d,a in VOICE:
            if origin+b>=stop: break
            i=max(0,samples((origin+b)*B))
            j=min(length,samples((origin+b+d+.08)*B))
            u=(t[i:j]-origin-b)*B
            e=ramp(u,0,(d+.08)*B,min(.068,d*B*.24),min(.106,d*B*.38))
            pitch[i:j,0]=flight(u,b,n,d*B,prev)*2
            v[i:j,0]=e*(.67+.33*a)
            prev=n
        for (b,ch),(end,_) in zip(CHANGES,CHANGES[1:]):
            if b+origin>=stop or b>=54: break
            g=GUITAR[ch]
            for c,n in enumerate((g[0],g[2],g[-1]),1):
                start=origin+b+(c-1)*.074
                i,j=samples(start*B),samples((origin+end)*B)
                u=t[i:j]-start
                p=hz(n)
                pitch[i:j,c]=p*(1-.047*np.exp(-u*6)+.004*np.sin(u*5+c))
                v[i:j,c]=ramp(u,0,origin+end-start,.3,.38)*(.93+.07*np.cos(TAU*u))
    # Time where no particle follows the score. Air and rain continue.
    opening=ramp(t,8,16,1.7,.43)
    theme=ramp(t,20,74,1.05,1.54)
    gate=opening+theme
    gate*=1-ramp(t,34.64,36.1,.27,.19)
    v*=gate[:,None]
    return pitch,v
def travel(x,f,amount,span,seconds):
    """Build a moving displacement map in samples. For each overlapping
    patch, scan back and forth through a small piece of the source.
    The sine controls the *address* only. Samples always come from the field.
    A stationary patch has constant zero displacement, so y(t) = x(t).
    """
    length=len(x)
    h=samples(seconds/2)
    w=np.sin(np.arange(2*h)*np.pi/(2*h))**2
    phi=TAU*np.cumsum(f,dtype='d')/SR
    sweep=np.sin(phi)
    out=x.copy()
    radius=samples(span)
    for center in range(h,length-h,h):
        a=center-h
        b=center+h
        if np.max(amount[a:b])<=0: continue
        # Find strong local changes in the brook, orient each patch in
        # the direction of increasing pressure so the first cycle lines up.
        g=np.arange(center-h//3,center+h//3,4)
        left=x[g-radius]
        right=x[g+radius]
        delta=right-left
        target=g[np.argmax(abs(delta))]
        sign=np.sign(x[target+radius]-x[target-radius])
        idx=target+sign*radius*sweep[a:b]
        k=idx.astype(int)
        scan=x[k]+(idx-k)*(x[k+1]-x[k])
        # Only the fraction of particles in flight is replaced.
        out[a:b]+=((scan-x[a:b])*w*amount[a:b]).astype('f')
    return out
def scan(layers,sky,f,v,amount):
    # Different currents share the same score. Nothing is synthesized here.
    low,brook,eddy,leaves=layers
    out=sky*.81+leaves*.021
    for ear in (0,1):
        other=1-ear
        sources=[brook[:,ear],low[:,ear],eddy[:,ear],eddy[:,other]]
        for k,(src,depth,size,gain) in enumerate(zip(sources,[.000405,.00174,.00059,.000342],
                                             [.103,.236,.171,.143],[.041,.04,.021,.016])):
            sig=travel(src,f[:,k],v[:,k]*amount,depth,size) if amount else src
            out[:,ear]+=gain*sig
    return aircut(out,41)

def ears(field,f,v):
    # A second experiment. Conjugate phase rotations in the two ears
    # leave *each* input pixel's magnitude alone. The brush follows harmonics.
    # Most rain is shared. Some turns sideways only inside the pitch masks.
    n=8192
    h=n//8
    win=signal.windows.hann(n,sym=False).astype('f')
    bins=np.arange(n//2+1)*SR/n
    mono=field.mean(1)
    side=(field[:,0]-field[:,1])*.5
    y=np.zeros_like(field)
    for a in range(-n+h,len(y),h):
        l=max(a,0)
        r=min(a+n,len(y))
        w=win[l-a:r-a]
        i=int(np.clip(a+n//2,0,len(y)-1))
        if max(v[i])==0:
            y[l:r,0]+=mono[l:r]*w*w/3
            y[l:r,1]+=mono[l:r]*w*w/3
            continue
        brush=np.zeros(n//2+1)
        for c in range(4):
            fundamental=f[i,c]
            if fundamental<25 or v[i,c]==0: continue
            for harmonic in range(1,[5,3,2,2][c]+1):
                center=fundamental*harmonic
                width=max(15,center*.052)
                band=np.exp(-.5*((bins-center)/width)**4)
                brush=np.maximum(brush,v[i,c]*[1,.66,.51,.57][c]*band/(harmonic**.18))
        phase=np.exp(1j*(np.pi*.495)*brush)
        z=fft.rfft(mono[l:r]*w,n)
        for c,q in enumerate([phase,phase.conj()]):
            y[l:r,c]+=fft.irfft(z*q,n)[:len(w)]*w/3
    y[:,0]+=.27*side
    y[:,1]-=.27*side
    return y*1.25

def finale():
    randomize(3)
    duration=END-WOODS
    layers,sky=forest(duration)
    # A last call at the edge of the clearing, away from the center.
    place(sky,79.6,bird(0),.108,.48)
    f,v=paths(len(sky))
    dry=scan(layers,sky,f,v,0)
    moving=scan(layers,sky,f,v,MOTION)
    stereo=ears(dry,f,v*MOTION)
    t=np.arange(len(sky))/SR/B
    tail=(1-ease((t-78)/6))[:,None]
    return [s*tail for s in (moving,dry,stereo)]
