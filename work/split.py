import torch,soundfile as sf,numpy as np
from demucs.pretrained import get_model
from demucs.apply import apply_model
from pathlib import Path
torch.set_num_threads(5)
model=get_model('955717e8',repo=Path('.'))
model.eval()
mix,s=sf.read('raw.wav',dtype='float32')
x=torch.tensor(mix.T.copy())
mu=x.mean()
std=x.std()
with torch.no_grad():
 parts=apply_model(model,((x-mu)/std)[None],shifts=0,overlap=.25,progress=True)[0]*std
for name,part in zip(model.sources,parts):
 sf.write(name+'.wav',part.mean(0).numpy(),s)
