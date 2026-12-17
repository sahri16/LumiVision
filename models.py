import torch
from torch import nn

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())

class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(block(3,32),block(32,32),nn.Conv2d(32,3,3,padding=1),nn.Sigmoid())
    def forward(self,x): return self.net(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=block(3,16); self.mid=block(16,32); self.dec=block(48,16); self.out=nn.Conv2d(16,3,1)
    def forward(self,x):
        a=self.enc(x); b=self.mid(nn.functional.max_pool2d(a,2)); b=nn.functional.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
        return torch.sigmoid(self.out(self.dec(torch.cat([a,b],1))))

def build(name): return {'cnn':CNN,'unet':UNet}[name]()
