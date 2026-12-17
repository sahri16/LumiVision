import argparse, random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import pairs,Paired
from models import build

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='datasets/LOL/our485'); p.add_argument('--model',choices=['cnn','unet'],default='cnn'); p.add_argument('--epochs',type=int,default=20); p.add_argument('--size',type=int,default=128); p.add_argument('--batch',type=int,default=8); p.add_argument('--device',default='auto'); a=p.parse_args()
    if min(a.epochs,a.batch)<1 or a.size<16: raise ValueError('Invalid training settings')
    random.seed(42); torch.manual_seed(42); device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    items=pairs(a.data); random.shuffle(items); n=max(1,int(len(items)*0.1+0.5)); assert len(items)>n
    train=DataLoader(Paired(items[n:],a.size),batch_size=a.batch,shuffle=True); val=DataLoader(Paired(items[:n],a.size),batch_size=a.batch)
    model=build(a.model).to(device); opt=torch.optim.Adam(model.parameters(),lr=.001); lossfn=torch.nn.L1Loss(); best=float('inf'); history=[]
    Path('checkpoints').mkdir(exist_ok=True); Path('results').mkdir(exist_ok=True)
    for epoch in range(a.epochs):
        model.train(); total=0
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad(); loss=lossfn(model(x),y); loss.backward(); opt.step(); total+=loss.item()*len(x)
        model.eval(); v=0
        with torch.no_grad():
            for x,y in val: v+=lossfn(model(x.to(device)),y.to(device)).item()*len(x)
        t=total/len(train.dataset); v/=len(val.dataset); history.append({'epoch':epoch+1,'train_l1':t,'val_l1':v}); print(f'Epoch {epoch+1}: train={t:.5f}, val={v:.5f}',flush=True)
        if v<best:
            best=v; torch.save(model.state_dict(),f'checkpoints/{a.model}.pt')
        pd.DataFrame(history).to_csv(f'results/{a.model}_history.csv',index=False)
    df=pd.DataFrame(history); ax=df.plot(x='epoch',y=['train_l1','val_l1']); ax.set_ylabel('L1 loss'); ax.figure.savefig(f'results/{a.model}_loss.png',dpi=180,bbox_inches='tight'); plt.close(ax.figure)
if __name__=='__main__': main()
