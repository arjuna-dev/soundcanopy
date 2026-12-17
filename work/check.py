import numpy as np, soundfile as sf
for f,b in [('work/tempo',124),('outputs',108)]:
 y,s=sf.read(f+'/Canopy.wav')
 t=lambda n:round(n*60/b*s)
 print(sf.info(f+'/Canopy.wav'))
 print('Repeat error',abs(y[:t(1.7)]-y[t(40):t(40)+t(1.7)]).max(),'silence peak',abs(y[t(38.51):t(40)]).max(),'max adjacent delta',abs(np.diff(y,axis=0)).max())
 assert len(y)==t(184)
 assert np.max(abs(y))<.87
 print('start and end',y[0],y[-1])
 print('peak',np.max(abs(y)))
