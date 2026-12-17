import cv2
import numpy as np

def enhance(rgb,method):
    if method=='Input': return rgb.copy()
    if method=='Gamma': return np.uint8(np.clip((rgb.astype(np.float32)/255)**0.45*255,0,255))
    if method=='Retinex':
        x=rgb.astype(np.float32)+1; illumination=cv2.GaussianBlur(x,(0,0),15); r=np.log(x)-np.log(illumination); lo,hi=np.percentile(r,[1,99]); return np.uint8(np.clip((r-lo)/max(hi-lo,1e-6)*255,0,255))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB); l,a,b=cv2.split(lab)
    if method=='Histogram': l=cv2.equalizeHist(l)
    elif method=='CLAHE': l=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
    else: raise ValueError(method)
    return cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2RGB)
