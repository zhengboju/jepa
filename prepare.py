"""Prepare the public Diffusion Policy simulation Push-T v7 archive, without pickle."""
import argparse, hashlib, json, math, urllib.request, zipfile
from pathlib import Path
import cv2
import numpy as np
from numcodecs import blosc

URL='https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip'
SHA='63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9'
ROOT='pusht/pusht_cchi_v7_replay.zarr/'

def chunks(z, name):
    base=ROOT+name+'/'
    m=json.loads(z.read(base+'.zarray'))
    assert m['zarr_format']==2 and m['compressor']['id']=='blosc' and m['order']=='C' and not m['filters']
    shape, chunk=m['shape'],m['chunks']; assert shape[1:]==chunk[1:]
    for i in range(math.ceil(shape[0]/chunk[0])):
        key='.'.join(map(str,[i]+[0]*(len(shape)-1)))
        arr=np.frombuffer(blosc.decompress(z.read(base+key)),dtype=m['dtype']).reshape(chunk)
        yield arr[:min(chunk[0],shape[0]-i*chunk[0])]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dir',type=Path, required=True); a=p.parse_args(); d=a.dir; d.mkdir(parents=True,exist_ok=True)
    f=d/'pusht.zip'
    if not f.exists():
        print('Downloading Push-T from',URL,flush=True)
        tmp=d/'pusht.zip.part'; urllib.request.urlretrieve(URL,tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA: raise ValueError('Downloaded archive checksum mismatch')
        tmp.replace(f)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=SHA: raise ValueError('Archive checksum mismatch: '+str(f))
    with zipfile.ZipFile(f) as z:
        ends=np.concatenate(list(chunks(z,'meta/episode_ends'))); actions=np.concatenate(list(chunks(z,'data/action')))
        assert np.all(np.diff(ends)>0) and ends[-1]==len(actions) and np.isfinite(actions).all()
        out=np.lib.format.open_memmap(d/'images.npy',mode='w+',dtype='uint8',shape=(len(actions),3,48,48)); offset=0
        for batch in chunks(z,'data/img'):
            assert batch.min()>=0 and batch.max()<=255
            resized=np.stack([cv2.resize(b,(48,48),interpolation=cv2.INTER_AREA) for b in batch])
            out[offset:offset+len(batch)]=np.rint(resized).astype('uint8').transpose(0,3,1,2); offset+=len(batch)
        out.flush(); assert offset==len(actions)
    np.save(d/'actions.npy',actions); np.save(d/'ends.npy',ends)
    # Fixed whole-episode split for every training seed and baseline.
    ids=np.random.default_rng(1729).permutation(len(ends)); split={k:v.tolist() for k,v in zip(('train','val','test'), np.split(ids,[164,185]))}
    (d/'split.json').write_text(json.dumps(split,indent=2),encoding='utf8'); print({k:len(v) for k,v in split.items()},'frames:',offset)
if __name__=='__main__': main()
