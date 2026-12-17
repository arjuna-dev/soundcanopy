import numpy as np, soundfile as sf
from scipy.signal import find_peaks
y,s=sf.read('ref.wav')
names='C C# D Eb E F F# G Ab A Bb B'.split()
def name(f):
 n=round(69+12*np.log2(f/440))
 return names[n%12]+str(n//12-1)
for t in np.arange(3,34.5,.25):
 n=5200
 a=np.abs(np.fft.rfft(y[round(t*s)-n//2:round(t*s)+n//2]*np.hanning(n),24000))
 p=find_peaks(a[65:650],distance=7)[0]+65
 p=p[a[p].argsort()[::-1][:8]]
 print('%6.2f'%(t+213),' '.join('%4s%3d %2d'%(name(f),f,a[f]) for f in p))
