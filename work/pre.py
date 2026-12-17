import sys
sys.path.insert(0,'outputs')
import Canopy as c
import numpy as np
for fun in [c.opening,c.music]:
 y=fun()
 print(fun.__name__,len(y),np.max(abs(y)))
 c.sf.write('work/'+fun.__name__+'.wav',y,c.SR,subtype='FLOAT')
 for i in range(0,round(len(y)/c.SR/c.B),4):
  x=y[c.samples(i*c.B):c.samples((i+4)*c.B)]
  print(i,round(c.rms(x),3),round(abs(x).max(),3))
