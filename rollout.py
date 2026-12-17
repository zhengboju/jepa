"""Unseen resets, standard 95% PushT coverage; fixed terminal goal from TRAIN, not test."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
import gymnasium as gym
import gym_pusht
import cv2,numpy as np,torch
from train import Net,L

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True);p.add_argument('--ckpt',type=Path);p.add_argument('--json',type=Path,required=True);p.add_argument('--episodes',type=int,default=30);p.add_argument('--budget',type=int,default=150);p.add_argument('--first-seed',type=int,default=30000);a=p.parse_args();torch.set_num_threads(1)
    ends=np.load(a.data/'ends.npy'); train=json.loads((a.data/'split.json').read_text())['train'];eid=train[0];imgs=np.load(a.data/'images.npy',mmap_mode='r'); goal=torch.from_numpy(imgs[int(ends[eid])-1].copy())[None];model=None
    if a.ckpt:
        c=torch.load(a.ckpt,map_location='cpu',weights_only=True);model=Net(c['width']).eval();model.load_state_dict(c['model']);g=model.encode(goal)[1];mu=np.array(c['mean']); sd=np.array(c['std'])
    env=gym.make('gym_pusht/PushT-v0',obs_type='pixels'); rows=[]
    try:
        for seed in range(a.first_seed,a.first_seed+a.episodes):
            obs,info=env.reset(seed=seed);hold=info['pos_agent'].copy();peak=0.; success=False
            for t in range(a.budget):
                if model is not None and t%L==0:
                    rgb=np.rint(cv2.resize(obs.astype('float32'),(48,48),interpolation=cv2.INTER_AREA)).astype('uint8');x=torch.from_numpy(rgb.transpose(2,0,1).copy())[None];z=model.encode(x)[1];commands=(model.act(z,g).numpy().reshape(L,2)*sd+mu).clip(0,511)
                obs,_,term,trunc,info=env.step(hold if model is None else commands[t%L]);peak=max(peak,info['coverage']);success=bool(info['is_success']);
                if term or trunc: break
            rows.append(dict(seed=seed,success=success,steps=t+1,peak_coverage=peak))
    finally: env.close()
    summary=dict(episodes=len(rows),successes=sum(r['success'] for r in rows),mean_peak_coverage=float(np.mean([r['peak_coverage'] for r in rows])),budget=a.budget,goal_train_episode=eid,checkpoint=str(a.ckpt));print(json.dumps(summary),flush=True);a.json.write_text(json.dumps(dict(summary=summary,episodes=rows),indent=2),encoding='utf8')
if __name__=='__main__': main()
