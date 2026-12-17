p='outputs/Canopy.py'
s=open(p).read().split('PLAYER = ')[0]
s=s.replace('from scipy.ndimage import maximum_filter1d','').replace('def spectrum(x,width,height):','def spectrum(x,width,height,low=48,high=14500):').replace('freq=np.geomspace(14500,48,height)','freq=np.geomspace(high,low,height)').replace('spectrum(y,864,317)','spectrum(y,864,317,900,8100) if j==0 else spectrum(y,864,317)').replace('    for j,x in enumerate(versions):','    for j,x in enumerate(versions):')
if 'w=ease(np.arange(len(x))' in s:
 s=s[:s.index('        w=ease(np.arange(len(x))')]+'''        if j==3:
            w=ease(np.arange(len(x))/(.45*SR))[:,None]
            x=w*x+(1-w)*versions[1]/1.41
        versions[j]=limit(1.41*x)
    tail=piece[i:]
    n=min(len(versions[0]),len(tail))
    tail[:n]=versions[0][:n]
'''+s[s.index('    piece[:i]=limit'):]
s=s.replace('import shutil, subprocess, base64, time','import shutil, subprocess, base64, time, io, tempfile, json')
s=s.replace('    for j,x in enumerate(versions):\n        # The original','    original=versions[1]\n    for j,x in enumerate(versions):\n        # The original').replace('x=w*x+(1-w)*versions[1]/1.41','x=w*x+(1-w)*original')
s=s.replace('    print(\'unused\')','')
s=s.replace('    from scipy.ndimage import maximum_filter1d','')
s=s.replace('    \n    t=np.linspace','    t=np.linspace')
s=s.replace('    VOICE','    VOICE')
s=s.replace('    <','    <')
open(p,'w').write(s+"\nPLAYER = r'''"+open('work/Player.txt').read()+"'''\n"+open('work/finish.txt').read())
