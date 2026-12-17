import json, math, tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from train import Net, Data, L, G, supply, demand

class Checks(unittest.TestCase):
    def test_gradient_paths_and_common_shift(self):
        torch.manual_seed(7); h=(torch.randn(64,16)*.1+2).requires_grad_(); z=torch.randn(64,8,requires_grad=True);loss=supply(h,z,demand(z)); loss.backward();self.assertGreater(loss.item(),0);self.assertTrue(torch.isfinite(h.grad).all()); self.assertIsNone(z.grad);self.assertGreater((h.grad.mean(0)*h.detach().mean(0)).sum().item(),0)
    def test_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); ends=np.array([29,59,90]);np.save(d/'ends.npy',ends);np.save(d/'actions.npy',np.arange(180,dtype=np.float32).reshape(90,2));np.save(d/'images.npy',np.zeros((90,3,48,48),dtype='uint8'));(d/'split.json').write_text(json.dumps({'train':[0],'val':[1],'test':[2]}));data=Data(d,'cpu');
            for i in data.ids.values():self.assertTrue(np.array_equal(np.searchsorted(ends,i,side='right'),np.searchsorted(ends,i+G,side='right')))
            self.assertTrue(np.allclose(data.mu,[28,29])); x,y=data.batch(np.array([1,2]));self.assertEqual(x.shape,(6,3,48,48));self.assertEqual(y.shape,(2,L*2));del data
    def test_collapse_gate(self):
        h=torch.randn(20,12);z=torch.zeros(20,8);self.assertEqual(supply(h,z,demand(z)).item(),0.)
if __name__=='__main__':unittest.main()
