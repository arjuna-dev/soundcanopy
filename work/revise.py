p='outputs/Canopy.py'
s=open('work/scan1.py').read()
s=s.replace('def finale():',open('work/phase.txt').read()+'def finale():')
s=s.replace('    stereo=ears','    phase=align(dry,f,v*MOTION)\n    stereo=ears').replace('(moving,dry,stereo)','(moving,dry,phase,stereo)')
s=s.replace('        scan=x[k]+(idx-k)*(x[k+1]-x[k])','''        scan=x[k]+(idx-k)*(x[k+1]-x[k])
        # Match the local level to the untouched texture, so motion can
        # be heard without relying on a jump in loudness.
        scan-=scan.mean()
        scan*=min(1.1,1.14*rms(x[a:b])/rms(scan))''')
s=s.replace('sky*.81+leaves*.021','sky*.84+leaves*.018')
s=s.replace('return aircut(out,41)','return aircut(out,41)')
open(p,'w').write(s)
