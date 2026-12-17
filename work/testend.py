import sys
sys.path.insert(0,'outputs')
import Canopy as c
import numpy as np
for name,y in zip(['moving','dry','phase','stereo'],c.finale()):
 print(name,len(y),np.max(abs(y)))
 c.sf.write('work/'+name+'.wav',y,c.SR,subtype='FLOAT')
 for i in range(0,84,8):
  x=y[c.samples(i*c.B):c.samples((i+8)*c.B)]
  print(i,round(c.rms(x),3),round(abs(x).max(),3))
