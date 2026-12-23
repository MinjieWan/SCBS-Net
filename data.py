"""Dataset adapters for NUDT-MIRSDT and TSIRMT."""
from __future__ import annotations
import random
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
IMG_EXTS={".png",".jpg",".jpeg",".bmp",".tif",".tiff"}
def _numeric_key(path: Path):
    try: return (0, int(path.stem), path.name)
    except ValueError: return (1, 0, path.name)
def _files(folder: Path)->List[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS], key=_numeric_key)
class InfraredSequenceDataset(Dataset):
    def __init__(self, root:str, split:str="train", sequence_length:int=5, stride:int=1, resize:int|None=None, augment:bool=False, seed:int=2026, verbose:bool=False):
        self.root=Path(root).expanduser(); self.split=split; self.seq_len=sequence_length; self.stride=max(1,stride); self.resize=resize; self.augment=augment; self.seed=seed; self.verbose=verbose
        self.samples=[]; pairs=self._discover_sequences()
        if not pairs: raise RuntimeError(f"No image/mask sequences found under {self.root}")
        if not (self.root/self.split).is_dir() and self.split in {"train","val","test"}: pairs=self._split_sequences(pairs,self.split)
        for img_dir,mask_dir in pairs:
            imgs,masks=_files(img_dir),_files(mask_dir)
            if len(imgs)!=len(masks) or len(imgs)<self.seq_len: continue
            for start in range(0,len(imgs)-self.seq_len+1,self.stride): self.samples.append((imgs,masks,start))
        if not self.samples: raise RuntimeError(f"No valid {self.seq_len}-frame windows found for split={split}")
        if self.verbose: print(f"[{self.split}] sequences={len(pairs)} windows={len(self.samples)}")
    def _discover_sequences(self)->List[Tuple[Path,Path]]:
        root=self.root; split_root=root/self.split
        if (split_root/"images").is_dir() and (split_root/"masks").is_dir(): return self._pairs_from_image_root(split_root/"images",split_root/"masks")
        if split_root.is_dir():
            pairs=[(s/"images",s/"masks") for s in sorted(split_root.glob("Sequence*"),key=_numeric_key) if (s/"images").is_dir() and (s/"masks").is_dir()]
            if pairs: return pairs
        if (root/"images").is_dir() and (root/"masks").is_dir(): return self._pairs_from_image_root(root/"images",root/"masks")
        return [(s/"images",s/"masks") for s in sorted(root.glob("Sequence*"),key=_numeric_key) if (s/"images").is_dir() and (s/"masks").is_dir()]
    @staticmethod
    def _pairs_from_image_root(img_root:Path,mask_root:Path):
        return [(s,mask_root/s.name) for s in sorted(img_root.iterdir(),key=_numeric_key) if s.is_dir() and (mask_root/s.name).is_dir()]
    @staticmethod
    def _split_sequences(pairs,split):
        n=max(1,int(round(len(pairs)*0.8)))
        return pairs[:n] if split=="train" else (pairs[n:] or pairs[-max(1,len(pairs)//5):])
    def __len__(self): return len(self.samples)
    def _read(self,path,interp):
        image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if image is None: raise IOError(f"Cannot read {path}")
        if self.resize is not None: image=cv2.resize(image,(self.resize,self.resize),interpolation=interp)
        return image.astype(np.float32)/255.0
    def __getitem__(self,index):
        imgs,masks,start=self.samples[index]
        frames=np.stack([self._read(imgs[start+i],cv2.INTER_LINEAR) for i in range(self.seq_len)])
        target=self._read(masks[start+self.seq_len-1],cv2.INTER_NEAREST)
        if self.augment:
            rng=random.Random(self.seed+index)
            if rng.random()<0.5: frames,target=frames[...,::-1].copy(),target[...,::-1].copy()
            if rng.random()<0.25: frames,target=frames[...,::-1,:].copy(),target[...,::-1,:].copy()
            if rng.random()<0.35: frames=np.clip(frames*rng.uniform(0.85,1.15)+rng.uniform(-0.03,0.03),0,1)
        return torch.from_numpy(frames[None].astype(np.float32)),torch.from_numpy(target[None].astype(np.float32))
def build_dataset(root:str,split:str,**kwargs): return InfraredSequenceDataset(root=root,split=split,**kwargs)