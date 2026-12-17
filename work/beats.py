exec(open('notes.py').read().split('for t in')[0])
from scipy.signal import stft
f,t,z=stft(y,s,nperseg=960,noverlap=900)
a=np.maximum(0,np.diff(np.sqrt(abs(z[f>2500])),axis=1)).sum(0)
p=find_peaks(a,distance=58,prominence=np.percentile(a,70))[0]
print(' '.join(f'{213+t[i]:.3f}' for i in p if 3<t[i]<34 and a[i]>.85*np.percentile(a,97)))
