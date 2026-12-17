"""Positive control: replay recorded expert actions from recorded starts, not a learned policy."""
import os, argparse, json, zipfile
from pathlib import Path
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
import numpy as np,gymnasium as gym,gym_pusht
from prepare import chunks
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--json',type=Path,required=True);a=p.parse_args()
with zipfile.ZipFile(a.data/'pusht.zip') as z: states=np.concatenate(list(chunks(z,'data/state')))
ends=np.load(a.data/'ends.npy');actions=np.load(a.data/'actions.npy');starts=np.r_[0,ends[:-1]];env=gym.make('gym_pusht/PushT-v0',obs_type='pixels');rows=[]
try:
    for eid in json.loads((a.data/'split.json').read_text())['test']:
        start=int(starts[eid]);end=int(ends[eid]);s=states[start].astype(float);env.reset(options={'reset_to_state':s});
        # gym-pusht resets by setting position BEFORE angle, translating a nonzero CoG.
        # Archive states are post-transform body origins. Restore origin AFTER angle.
        b=env.unwrapped;b.block.position=tuple(s[2:4]);b.space.reindex_shapes_for_body(b.block);assert np.allclose(b.block.position,s[2:4]);best=0.;success=False
        for cmd in actions[start:end]:
            _,_,term,trunc,info=env.step(cmd.astype(float));best=max(best,info['coverage']);success=bool(info['is_success']);
            if term or trunc:break
        rows.append(dict(episode=eid,peak=best,success=success))
finally:env.close()
s=dict(successes=sum(x['success'] for x in rows),episodes=len(rows),mean_peak=float(np.mean([x['peak'] for x in rows])));a.json.write_text(json.dumps(dict(summary=s,rows=rows),indent=2));print(s)
