import torch
import numpy as np
from skimage.measure import label, regionprops

class Monitor:
    def __init__(self):
        self.tp=self.fp=self.fn=self.matches=self.targets=self.false_pixels=self.pixels=0
        self.ious=[];self.auc_prob=[];self.auc_gt=[]
    def update(self,prob,gt,threshold):
        assert torch.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
        
        for pred,truth in zip(prob.numpy()[:,0]>threshold,gt.numpy()[:,0]>.5):
            assert pred.shape==truth.shape
            tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
            self.tp+=tp;self.fp+=fp;self.fn+=fn;self.ious.append(tp/max(tp+fp+fn,1))
            pr=regionprops(label(pred,connectivity=2));tr=regionprops(label(truth,connectivity=2));used=set()
            for target in tr:
                for j,component in enumerate(pr):
                    if j not in used and np.linalg.norm(np.asarray(component.centroid)-target.centroid)<3:
                        used.add(j);self.matches+=1;break
            self.targets+=len(tr);self.false_pixels+=sum(int(v.area) for j,v in enumerate(pr) if j not in used);self.pixels+=truth.size

    def scores(self):
        return dict(IoU=100*self.tp/max(self.tp+self.fp+self.fn,1),
                    nIoU=100*float(np.mean(self.ious)),
                    F1=200*self.tp/max(2*self.tp+self.fp+self.fn,1),
                    Pd=100*self.matches/max(self.targets,1),
                    Fa_per_million=1e6*self.false_pixels/max(self.pixels,1),
                    samples=len(self.ious), matched=self.matches, targets=self.targets)
