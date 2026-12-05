"""Offline check of a Studio SmolVLA export against recorded episodes (no hardware).
Feeds uint8 HWC frames like the runtime store, at 360p and upscaled 720p.

  PY=~/physical-ai-studio/application/backend/.venv/bin/python
  EXP=~/.local/share/physicalai/models/<model id>/exports/openvino $PY -I src/vla/check_studio_export.py GPU 0 1
"""
import os, sys, time, json, numpy as np, pandas as pd, av, glob
from physicalai.inference import InferenceModel
EXP=os.path.expanduser(os.environ.get("EXP","~/.local/share/physicalai/models/cee317ce-d36e-421a-84d5-c0b5e4ab2abb/exports/openvino"))
DS=os.path.expanduser(os.environ.get("DS","~/vla-recordings/place_2cam"))
device=sys.argv[1] if len(sys.argv)>1 else "GPU"
t=time.time(); m=InferenceModel(EXP, backend="openvino", device=device); print("load s",round(time.time()-t,1))
tasks=pd.read_parquet(f"{DS}/meta/tasks.parquet"); print(tasks)
data=pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(f"{DS}/data/**/*.parquet",recursive=True)))
epi=pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(f"{DS}/meta/episodes/**/*.parquet",recursive=True)))
tmap={int(r.task_index) if hasattr(r,'task_index') else i:n for i,(n,r) in enumerate(tasks.iterrows())}
def frames(cam, ep_row, idxs):
    vf=ep_row[f"videos/observation.images.{cam}/file_index"]; vc=ep_row[f"videos/observation.images.{cam}/chunk_index"]
    t0=ep_row[f"videos/observation.images.{cam}/from_timestamp"]
    path=glob.glob(f"{DS}/videos/observation.images.{cam}/chunk-{vc:03d}/file-{vf:03d}.mp4")[0]
    want={round(t0+i/30,3):i for i in idxs}; out={}
    with av.open(path) as c:
        for f in c.decode(video=0):
            ts=round(float(f.pts*f.time_base),3)
            for w,i in want.items():
                if abs(ts-w)<0.017 and i not in out: out[i]=f.to_ndarray(format="rgb24")
            if ts>max(want)+0.1: break
    return out
cams=["overhead camera ","end effector cam"]
for ep in [int(a) for a in sys.argv[2:]] or [0,30]:
    d=data[data.episode_index==ep].sort_values("frame_index"); er=epi[epi.episode_index==ep].iloc[0]
    task=tmap[int(d.task_index.iloc[0])]; n=len(d); idxs=[0, n//3, 2*n//3]
    fr={c:frames(c,er,idxs) for c in cams}
    for i in idxs:
        st=np.stack(d.state.iloc[i] if "state" in d else d["observation.state"].iloc[i])[None].astype(np.float32)
        for scale in (1,2):
            obs={"state":st,"task":[task]}
            for c in cams:
                img=fr[c][i]
                if scale==2: img=np.repeat(np.repeat(img,2,0),2,1)
                obs[f"images.{c}"]=img[None]
            m.reset(); t=time.time(); a=np.asarray(m.predict_action_chunk(obs)); dt=time.time()-t
            a=a.reshape(-1,6); gt=np.stack(d.action.iloc[i:i+len(a)].to_numpy())
            k=min(len(a),len(gt)); err=np.abs(a[:k]-gt[:k]).mean(0)
            print(f"ep{ep} '{task[-12:]}' f{i}/{n} {360*scale}p {dt*1000:.0f}ms  err/joint {np.round(err,1)}  mean {err.mean():.1f}")
