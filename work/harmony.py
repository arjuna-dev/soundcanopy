exec(open('pitch.py').read().split('for k,')[0])
y,s=sf.read('other.wav')
for k,(l,r) in enumerate(zip(beats,beats[1:])):
 if k<32 and k%2:continue
 b=y[round((l-213+.065)*s):round((r-213)*s)]
 z=abs(np.fft.rfft(b*np.hanning(len(b)),s))
 p=find_peaks(z[75:530],distance=6)[0]+75
 p=p[z[p].argsort()[::-1][:10]]
 print(k, ' '.join(f'{name(i)}({i}){int(z[i])}' for i in p if z[i]>20))
