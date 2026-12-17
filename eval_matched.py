"""Diagnostic: same starts, +20-frame image goals, and horizon as training.
Keep the historical green marker in observations; score the block against the
recorded future block polygon, NOT the standard green marker or pusher position.
"""
import argparse
import json
import os
import zipfile
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import cv2
import gymnasium as gym
import gym_pusht
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
import torch
from prepare import chunks
from train import Net, G, L


def polygon(b, pose):
    return pymunk_to_shapely(b.get_goal_pose_body(np.asarray(pose, dtype=float)), b.block.shapes)


def coverage(poly, target):
    return float(poly.intersection(target).area / target.area)


def starts_for_split(states, ends, ids, b):
    starts = np.r_[0, ends[:-1]]
    for eid in ids:
        # One fixed window per eligible episode, not handpicked after running models.
        rng = np.random.default_rng(10311 + eid)
        for t in rng.permutation(np.arange(starts[eid], ends[eid] - G)):
            target = polygon(b, states[t+G, 2:])
            initial = coverage(polygon(b, states[t, 2:]), target)
            if initial <= 0.80:
                yield eid, int(t), target, initial
                break


def reset_recorded(env, s):
    obs, _ = env.reset(options={'reset_to_state': s.astype(float)})
    b = env.unwrapped
    b.block.position = tuple(map(float, s[2:4]))  # angles are restored before final origin
    b.space.reindex_shapes_for_body(b.block)
    return b.get_obs()  # do not use the (pre-correction) reset pixels


def load_model(path):
    c = torch.load(path, map_location='cpu', weights_only=True)
    m = Net(c['width']).eval()
    m.load_state_dict(c['model'])
    return m, np.asarray(c['mean']), np.asarray(c['std']), c['step']


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--run', type=Path, required=True, help='smoke directory with sadl/ and no-supply/')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--checkpoint', choices=['best','last'], default='best')
    p.add_argument('--json', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with zipfile.ZipFile(a.data/'pusht.zip') as z:
        states = np.concatenate(list(chunks(z, 'data/state')))
    imgs = np.load(a.data/'images.npy', mmap_mode='r')
    actions = np.load(a.data/'actions.npy'); ends = np.load(a.data/'ends.npy')
    ids = json.loads((a.data/'split.json').read_text())[a.split]
    models = {k: load_model(a.run/k/(a.checkpoint+'.pt')) for k in ('sadl', 'no-supply')}
    rows = []; env = gym.make('gym_pusht/PushT-v0', obs_type='pixels'); b = env.unwrapped
    try:
        env.reset(seed=0)
        for eid, t, target, initial in starts_for_split(states, ends, ids, b):
            row = dict(episode=eid, frame=t, initial=initial, scores={})
            goal_img = torch.from_numpy(imgs[t+G].copy())[None]
            for key in ['expert', 'hold', *models]:
                obs = reset_recorded(env, states[t]); peak = initial
                if key in models:
                    m, mu, sd, _ = models[key]; g = m.encode(goal_img)[1]
                for step in range(G):
                    if key == 'expert': action = actions[t+step]
                    elif key == 'hold': action = states[t, :2]
                    else:
                        if step % L == 0:
                            rgb = np.rint(cv2.resize(obs.astype('float32'), (48,48), interpolation=cv2.INTER_AREA)).astype('uint8')
                            x = torch.from_numpy(rgb.transpose(2,0,1).copy())[None]; z = m.encode(x)[1]
                            commands = (m.act(z,g).numpy().reshape(L,2)*sd + mu).clip(0,511)
                        action = commands[step % L]
                    # Score a custom task with its own horizon/termination. Do not stop on
                    # the unrelated standard green target. The physics step has no autoreset.
                    obs, *_ = b.step(np.asarray(action, dtype=float))
                    score = coverage(pymunk_to_shapely(b.block, b.block.shapes), target)
                    peak = max(peak, score)
                row['scores'][key] = {'final':score,'peak':peak,'gain':peak-initial,'success':peak>0.95}
            rows.append(row)
    finally:
        env.close()
    if not rows: raise RuntimeError('No eligible windows')
    means = {k: {'hits':sum(r['scores'][k]['success'] for r in rows), **{s:float(np.mean([r['scores'][k][s] for r in rows])) for s in ('peak','gain','final')}} for k in rows[0]['scores']}
    summary = dict(checkpoint=a.checkpoint, steps={k: v[3] for k,v in models.items()}, split=a.split, eligible=len(rows), skipped=len(ids)-len(rows), budget=G,
                   mean_initial=float(np.mean([r['initial'] for r in rows])), policies=means)
    a.json.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2), encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
