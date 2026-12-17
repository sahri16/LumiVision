from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset

def pairs(root):
    root=Path(root); exts={'.png','.jpg','.jpeg','.bmp'}
    def index(folder):
        result={}
        for p in folder.iterdir():
            if p.suffix.lower() in exts:
                if p.stem in result: raise ValueError(f'Duplicate stem: {p}')
                result[p.stem]=p
        return result
    low=index(root/'low'); high=index(root/'high')
    if not low or low.keys()!=high.keys(): raise ValueError(f'Unmatched or empty pairs in {root}')
    return [(low[k],high[k]) for k in sorted(low)]

def read(path): return np.array(Image.open(path).convert('RGB'))
def tensor(a): return torch.from_numpy(a.copy()).permute(2,0,1).float()/255

class Paired(Dataset):
    def __init__(self,items,size=128): self.items=items; self.size=size
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        a,b=self.items[i]; s=(self.size,self.size)
        return tuple(tensor(np.array(Image.open(p).convert('RGB').resize(s,Image.Resampling.BILINEAR))) for p in (a,b))
