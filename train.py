"""Independent small action-conditioned JEPA with local/goal inverse control and optional SADL."""
import argparse, json, math, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
L,G=4,20

class Net(nn.Module):
    def __init__(self,w):
        super().__init__(); d=32; self.enc=nn.Sequential(nn.Conv2d(3,w,5,3,2),nn.SiLU(),nn.Conv2d(w,w*2,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(w*2*8*8,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,48)); self.proj=nn.Linear(48,d)
        self.dyn=nn.Sequential(nn.Linear(d+2*L,128),nn.SiLU(),nn.Linear(128,d)); self.actor=nn.Sequential(nn.Linear(2*d,128),nn.SiLU(),nn.Linear(128,2*L))
    def encode(self,x):
        h=self.enc((255.-x.float())/64.); return h,self.proj(h)
    def act(self,z,g): return self.actor(torch.cat((z,g-z),-1))
    def next(self,z,a): return z+self.dyn(torch.cat((z,a),-1))

def demand(z):
    # A variance target (not the official SIGReg); D(0) defined by the same smoothed std.
    return (1-(z.var(0,unbiased=False)+1e-4).sqrt()).relu().mean()

def cov(x):
    c=x-x.mean(0); return c,c.T@c/len(c)

def exc(x,c):
    n,d=x.shape; m=min(n-1,d); eye=torch.eye(d,device=x.device,dtype=x.dtype)
    energy=x.square().mean().clamp_min(1e-8)
    return torch.linalg.slogdet(eye+c/energy)[1]/(m*math.log1p(d/m))

def supply(h,z,dem):
    # SADL paper Eqs. 2-9. Float64, gamma=1, relative ridge=0.01. No projector gradient here.
    h=h.double(); z=z.detach().double(); hc,ch=cov(h); zc,cz=cov(z); n=len(z)
    def chol(c): return torch.linalg.cholesky(c+torch.eye(len(c),device=c.device,dtype=c.dtype)*(.01*c.diag().mean().clamp_min(1e-8)))
    q=((1-dem.detach().double()/.99).clamp(0,1)*exc(z,cz).clamp(0,1)).sqrt()
    cross=hc.T@zc/n; tmp=torch.linalg.solve_triangular(chol(ch),cross,upper=False); k=torch.linalg.solve_triangular(chol(cz),tmp.T,upper=False)
    eye=torch.eye(len(cz),device=h.device,dtype=h.dtype); tr=torch.linalg.slogdet(eye+k@k.T)[1]/(min(n-1,len(ch),len(cz))*math.log(2))
    cap=torch.minimum(exc(h,ch),tr).clamp_min(0); return ((q+1e-6).log()-(cap+1e-6).log()).relu().square().float()

class Data:
    def __init__(self,d,device):
        self.img=np.load(d/'images.npy',mmap_mode='r'); self.actions=np.load(d/'actions.npy'); self.dev=device
        self.ends=np.load(d/'ends.npy'); self.starts=np.r_[0,self.ends[:-1]]; split=json.loads((d/'split.json').read_text()); assert sorted(sum(split.values(),[]))==list(range(len(self.ends)))
        self.ids={k:np.concatenate([np.arange(self.starts[e],self.ends[e]-G) for e in ids]) for k,ids in split.items()}
        ai=np.concatenate([self.actions[self.starts[e]:self.ends[e]] for e in split['train']]); self.mu=ai.mean(0);self.sd=ai.std(0).clip(.001);self.norm=(self.actions-self.mu)/self.sd
    def batch(self,i):
        frames=np.concatenate([i,i+L,i+G]); x=torch.from_numpy(self.img[frames]).to(self.dev); y=torch.from_numpy(self.norm[i[:,None]+np.arange(L)].reshape(len(i),-1)).to(self.dev); return x,y

@torch.inference_mode()
def evaluate(m,data,key):
    m.eval(); count=0; err=np.zeros(4); feats=[]; motion=np.zeros(2); rng=np.random.default_rng(944); ids=data.ids[key]; other=rng.permutation(ids); scale=torch.tensor(data.sd,device=data.dev).repeat(L)
    for start in range(0,len(ids),96):
        i=ids[start:start+96]; x,y=data.batch(i); h,z=m.encode(x); s,t,g=z.chunk(3); bad=m.encode(torch.from_numpy(data.img[other[start:start+len(i)]+G]).to(data.dev))[1]; preds=[m.act(s,g),m.act(s,bad),m.act(s,s),torch.zeros_like(y)]; count+=len(i)
        err+=np.array([((v-y)*scale).square().sum().item() for v in preds]); motion+=np.array([(m.next(s,y)-t).square().sum().item(),(s-t).square().sum().item()]); feats.append(h[:len(i)].cpu())
    h=torch.cat(feats); vals=torch.linalg.eigvalsh(cov(h.double())[1]).clamp_min(0); p=vals/vals.sum().clamp_min(1e-30); rank=(-(p*p.clamp_min(1e-30).log()).sum()).exp().item()
    vals=(err/(count*2*L))**.5; return dict(zip(['rmse_px','shuffled_goal_rmse_px','current_as_goal_rmse_px','mean_action_rmse_px'],vals.tolist()),encoder_effective_rank=rank,latent_mse=motion[0]/(count*32),persistence_mse=motion[1]/(count*32),windows=count)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--variant',choices=['sadl','no-supply','bc'],default='sadl');p.add_argument('--steps',type=int,default=600);p.add_argument('--batch',type=int,default=40);p.add_argument('--width',type=int,default=12);p.add_argument('--seed',type=int,default=7);p.add_argument('--threads',type=int,default=2);p.add_argument('--eval-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); d=Data(a.data,a.device); ck=a.out/'best.pt'; a.out.mkdir(exist_ok=True,parents=True)
    if a.eval_only:
        state=torch.load(ck,map_location=a.device,weights_only=True);m=Net(state['width']).to(a.device);m.load_state_dict(state['model']);print(json.dumps(evaluate(m,d,'test'),indent=2));return
    if ck.exists(): raise FileExistsError(f'{ck} exists. Use a fresh --out or --eval-only.')
    m=Net(a.width).to(a.device); opt=torch.optim.AdamW(m.parameters(),lr=.001); best=float('inf'); trainloss=0.; logs=[]
    for step in range(1,a.steps+1):
        m.train(); idx=rng.choice(d.ids['train'],a.batch); x,y=d.batch(idx); h,z=m.encode(x);s,t,g=z.chunk(3); goal=F.mse_loss(m.act(s,g),y);loss=goal
        if a.variant!='bc':
            f=F.mse_loss(m.next(s,y),t.detach());local=F.mse_loss(m.act(s,t),y); dem=demand(z);loss=goal+local+.5*f+.2*dem
            if a.variant=='sadl':loss=loss+.05*supply(h,z,dem)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();trainloss+=loss.item()
        if step%max(1,a.steps//4)==0 or step==a.steps:
            val=evaluate(m,d,'val');logs.append(dict(step=step,mean_train_loss=trainloss/step,val=val)); print(step,'validation action RMSE',val['rmse_px'],flush=True)
            if val['rmse_px']<best:
                best=val['rmse_px'];torch.save(dict(model=m.state_dict(),width=a.width,variant=a.variant,seed=a.seed,step=step,mean=d.mu.tolist(),std=d.sd.tolist()),ck)
    # Save the actual final iterate BEFORE restoring the validation-selected best.
    torch.save(dict(model=m.state_dict(),width=a.width,variant=a.variant,seed=a.seed,step=a.steps,mean=d.mu.tolist(),std=d.sd.tolist()), a.out/'last.pt')
    state=torch.load(ck,map_location=a.device,weights_only=True);m.load_state_dict(state['model']);result=dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},torch=str(torch.__version__),params=sum(p.numel() for p in m.parameters()),best_step=state['step'],history=logs,test=evaluate(m,d,'test'));(a.out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result['test']),flush=True)
if __name__=='__main__':main()
