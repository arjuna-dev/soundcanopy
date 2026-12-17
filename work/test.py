import sys
sys.path.insert(0,"outputs")
from Canopy import *
randomize(0)
for x in [bird(0),drop(1100),wash(5,0,0)]:
 print(rms(x),x.max())
p=Paper(1)
p.stroke(440,1)
a=p.read()
print(rms(a),a.max(),np.argmax(abs(np.fft.rfft(a))))
