"""Fail early if a GUI/global cv2 wins import resolution or simulation cannot step."""
import os
import sys
from pathlib import Path
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import cv2
import numpy as np
import gymnasium as gym
import gym_pusht  # registers environment
from numcodecs import blosc
import torch


def check():
    gui = next((s.split(':', 1)[1].strip() for s in cv2.getBuildInformation().splitlines()
                if s.strip().startswith('GUI:')), '')
    if gui.upper() != 'NONE':
        raise RuntimeError(f'Expected headless cv2; GUI={gui!r} from {cv2.__file__}')
    env = gym.make('gym_pusht/PushT-v0', obs_type='pixels')
    try:
        im, info = env.reset(seed=30000)
        assert im.shape == (96, 96, 3)
        _, _, _, _, details = env.step(np.array(info['pos_agent'], dtype=float))
        assert np.isfinite(details['coverage'])
    finally:
        env.close()
    print(f'HEADLESS_OK: cv2={cv2.__version__} GUI={gui} numpy={np.__version__} torch={torch.__version__}')


if __name__ == '__main__':
    if not Path(cv2.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f'cv2 not in this venv: {cv2.__file__}')
    check()
