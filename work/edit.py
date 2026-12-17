p='outputs/Canopy.py'
s=open(p).read().replace('31.45,48,2.48,.9','31.45,48,.24,.62),(31.72,48,.26,.73),(32,48,1.39,.92),(33.4,48,.26,.58),(33.67,48,.31,.67').replace('34,50,1.58,.93),(35.61,48,.34,.56','34,50,1.39,.93),(35.4,50,.25,.57),(35.66,48,.33,.64').replace('36,52,1.54,.97),(37.6,50,.34,.55','36,52,1.4,.97),(37.4,50,.26,.57),(37.67,50,.32,.65').replace('38,53,1.44,.96),(39.52,52,.43,.65','38,53,1.37,.96),(39.39,52,.26,.65),(39.66,53,.34,.74').replace('40,55,1.47,.99),(41.56,52,.33,.56','40,55,1.37,.99),(41.41,52,.25,.55),(41.68,55,.31,.71')
s=s.replace('d+.095,min(.061,.29*d),min(.17,.48*d+.04)','d+.052,min(.044,.19*d),min(.124,.46*d+.03)').replace('p.stroke(f,.44*e)','p.stroke(f,.35*e)').replace('(.74+.12*np.cos','(.645+.12*np.cos').replace('(.22+.095*np.sin(11*t))','(.31+.11*np.sin(11*t))')
s=s.replace('    p.mist(3.12', '''    # A fine descending beak mark folds into the fourth harmonic.
    p.stroke(f*4*(1+.31*np.exp(-t*34)+.012*np.sin(72*t)),.31*e*np.exp(-t*10))
    p.stroke(f*8*(1-.22*np.exp(-t*39)+.009*np.sin(88*t)),.11*e*np.exp(-t*8))
    p.mist(3.12''')
s=s.replace('.15*a,.07', '.147*a,.07').replace('a*rand(.046,.069)','a*rand(.057,.084)').replace('(.146 if', '(.146 if').replace('.146 if k==0 else .078','.122 if k==0 else .075').replace('env*.36*np.exp(-41*t)','env*.5*np.exp(-41*t)').replace('(.005+.006*np.sin','(.007+.008*np.sin')
s=s.replace('    for j in range(54):','''    # A high, irregular double enters on the second pass like an answering bird.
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
    for j in range(54):''')
open(p,'w').write(s)
