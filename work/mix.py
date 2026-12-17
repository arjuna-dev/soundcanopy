import sys
sys.path.insert(0,'outputs')
import Canopy as c
a,v=c.arrange()
c.sf.write('outputs/Canopy.wav',a,c.SR,subtype='PCM_24')
c.print_score(a,v)
