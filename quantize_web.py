"""Shrink the browser demo's models to 8 bits per weight; the page expands them back to fp32 when it loads.

Input: the fp32 graphs written by export_web.py, weights inside (models_fp32/{lm_step,lm_step_pairs,encoder,decoder}.onnx).
Output, per graph, in models/ (what the page fetches):
  <name>.onnx        the same graph; every large weight is external data in "<name>.bin", a file that is never shipped
  <name>.q8.json     manifest: the size of <name>.bin, the blob's parts, and per weight its place in <name>.bin, shape, kind and
                     place in the blob
  <name>.q8.<i>.bin  the blob, in parts of at most --part MiB
Kinds of weight in the blob:
  q8   int8 values q = round(W / s), -127..127, then one float32 scale s = max|W| / 127 per output channel: per column of a
       MatMul weight [in,out] (axis 1), per row of the embedding table, per output channel of a convolution (axis 0)
  f16  float16 values (graphs named in --f16)
  f32  float32 values as they are (large weights of any other use; none at present)
The page rebuilds <name>.bin as float32(q) * s (app.js, loadModel) and gives it to ONNX Runtime as the graph's external data, so
the graph computes in fp32 exactly as before, on weights that are rounded. Run on alice in the export environment:
  ~/omniglotProject/export_env/bin/python quantize_web.py           # convert, compare with the fp32 graphs, write ../test_vectors*.json
  ~/omniglotProject/export_env/bin/python quantize_web.py --eval    # also measure the rounding on the real models (GPU)

Checks. Always: the rebuilt graphs under onnxruntime (CPU) against the fp32 graphs on the export's test image (language-model
log-probabilities, encoder codes, decoded pixels); the rebuilt graphs' own numbers become test_vectors.json and
test_vectors_pairs.json, which the page repeats in the browser. --eval: the PyTorch models with the same rounded weights against
the unrounded ones: loss of the pretrained model on validation documents, loss of the pair model on the second image of
same-character pairs from the Omniglot evaluation set (one shared position order), and the autoencoder's codes and decoded pixels."""
import argparse,copy,json,sys,tempfile
from pathlib import Path
import numpy as np

MIN=4096                                                                                                                # bytes; smaller weights stay inside the graph
def qdq(w,axis):
    """float32 array -> int8 values, float32 scale per channel along axis, and the float32 array the page rebuilds."""
    red=tuple(i for i in range(w.ndim) if i!=axis);s=(np.abs(w).max(red,keepdims=True)/127).astype(np.float32);s[s==0]=1
    q=np.clip(np.rint(w/s),-127,127).astype(np.int8);return q,s.reshape(-1),q.astype(np.float32)*s
def convert(onnx,src,dst,ref,name,part,f16):
    from onnx import numpy_helper
    m=onnx.load(str(src/f'{name}.onnx'));use={};tensors=[];blob=bytearray();fp=bytearray();count={}
    for nd in m.graph.node:
        for i,x in enumerate(nd.input):use.setdefault(x,[]).append((nd.op_type,i))
    for t in m.graph.initializer:
        w=numpy_helper.to_array(t)
        if w.dtype!=np.float32 or w.nbytes<MIN:continue
        u=use.get(t.name,[]);axis=1 if w.ndim==2 and u and all(x==('MatMul',1) for x in u) else 0 if u and ((w.ndim==2 and all(x==('Gather',0) for x in u)) or (w.ndim==4 and all(x==('Conv',1) for x in u))) else None
        rec=dict(name=t.name,shape=list(w.shape),offset=len(fp),data=len(blob))
        if f16:rec['kind']='f16';h=w.astype(np.float16);blob+=h.tobytes();fp+=h.astype(np.float32).tobytes()
        elif axis is None:rec['kind']='f32';blob+=w.tobytes();fp+=w.tobytes()
        else:q,s,r=qdq(w,axis);rec.update(kind='q8',axis=axis);blob+=q.tobytes();blob+=b'\0'*(-len(blob)%4);rec['scales']=len(blob);blob+=s.tobytes();fp+=r.tobytes()
        blob+=b'\0'*(-len(blob)%4);count[rec['kind']]=count.get(rec['kind'],0)+w.size;tensors.append(rec)
        t.ClearField('raw_data');t.ClearField('float_data');del t.external_data[:];t.data_location=onnx.TensorProto.EXTERNAL
        for k,v in (('location',f'{name}.bin'),('offset',rec['offset']),('length',w.nbytes)):e=t.external_data.add();e.key=k;e.value=str(v)
    graph=m.SerializeToString();(dst/f'{name}.onnx').write_bytes(graph);(ref/f'{name}.onnx').write_bytes(graph);(ref/f'{name}.bin').write_bytes(fp)        # ref: the graph with its rebuilt weights, for onnxruntime here
    for f in dst.glob(f'{name}.q8.*'):f.unlink()
    P=part*2**20;parts=[f'{name}.q8.{i}.bin' for i in range(-(-len(blob)//P))]
    for i,f in enumerate(parts):(dst/f).write_bytes(blob[i*P:(i+1)*P])
    (dst/f'{name}.q8.json').write_text(json.dumps(dict(bin=f'{name}.bin',bin_bytes=len(fp),blob_bytes=len(blob),parts=parts,tensors=tensors)))
    print(f"{name}: {(src/f'{name}.onnx').stat().st_size/1e6:.1f} MB fp32 -> graph {len(graph)/1e6:.2f} MB + blob {len(blob)/1e6:.1f} MB in {len(parts)} part(s); weights "+', '.join(f'{k} {v/1e6:.2f}M' for k,v in count.items()))

def logsm(x):m=x.max(-1,keepdims=True);return x-m-np.log(np.exp(x-m).sum(-1,keepdims=True))
def graphs_check(a,E,ort,meta):
    """The rebuilt graphs against the fp32 ones on the export's test image, and the page's test vectors from the rebuilt ones."""
    og=np.load(a.omniglot);rng=np.random.default_rng(0);idx=np.flatnonzero(np.array([str(c) for c in og['classes']])[og['labels']]=='Tengwar/character03');x=og['images'][idx[0]:idx[0]+1];x2=og['images'][idx[1]:idx[1]+1]
    b=meta['batch'];order=np.stack([np.arange(64)]+[rng.permutation(64) for _ in range(b-1)]);S=lambda d,n:ort.InferenceSession(str(d/f'{n}.onnx'),providers=['CPUExecutionProvider'])     # the export's orders
    F={n:S(a.src,n) for n in ('encoder','decoder')};Q={n:S(a.ref,n) for n in ('encoder','decoder')};enc=lambda s,im:E.fsq_ids(s['encoder'].run(None,dict(image=(im[:,None]/255).astype(np.float32)))[0])
    dec=lambda s,ids,rv:s['decoder'].run(None,dict(q=np.repeat(E.q6(ids,rv),b,0)))[0][:1];full=np.ones((1,64),bool);half=np.zeros((1,64),bool);half[:,:32]=True
    cf,cq,ef,eq=enc(F,x),enc(Q,x),enc(F,x2),enc(Q,x2);rf,rq=dec(F,cq,full),dec(Q,cq,full)
    print(f'autoencoder, test images: codes equal to the fp32 encoder {100*np.mean(np.concatenate([cf==cq,ef==eq])):.1f}%; decoded image (same codes) max |difference| {255*np.abs(rf-rq).max():.2f} of 255, half revealed {255*np.abs(dec(F,cq,half)-dec(Q,cq,half)).max():.2f}')
    steps=[0,1,31,63];out={}
    for name,cache,ex in (('lm_step',meta['cache'],None),)+((('lm_step_pairs',meta['pairs']['cache'],eq),) if 'pairs' in meta else ()):
        E.CACHE=cache;lp=[]
        for d in (a.src,a.ref):
            s=S(d,name);lp.append(logsm(E.teacher_forced(E.Runner(lambda f:s.run(None,f),b),np.repeat(cq,b,0),order,None if ex is None else np.repeat(ex,b,0))[:2]));del s
        f,q=lp;tgt=np.take_along_axis(np.repeat(cq,2,0),order[:2],1);nll=lambda p:-np.take_along_axis(p,tgt[...,None],2)[...,0].mean();kl=(np.exp(f)*(f-q)).sum(-1);top=np.argsort(-q[1],-1)[:,:12]
        print(f'{name}, {2*64} teacher-forced steps on the test image: loss fp32 {nll(f):.4f} / 8-bit {nll(q):.4f} nats per code; most likely code agrees on {100*np.mean(f.argmax(-1)==q.argmax(-1)):.1f}% of steps; KL(fp32 || 8-bit) mean {kl.mean():.5f}, max {kl.max():.5f} nats')
        out[name]=[dict(step=j,ids=top[j].tolist(),logp=[round(float(v),5) for v in q[1,j,top[j]]]) for j in steps]
    w=a.dst.parent;(w/'test_vectors.json').write_text(json.dumps(dict(image=x[0].reshape(-1).tolist(),codes=cq[0].tolist(),order=order[1].tolist(),decoded=np.round(rq[0,0]*255).astype(int).reshape(-1).tolist(),steps=out['lm_step'])))
    if 'lm_step_pairs' in out:(w/'test_vectors_pairs.json').write_text(json.dumps(dict(example=eq[0].tolist(),codes=cq[0].tolist(),order=order[1].tolist(),steps=out['lm_step_pairs'])))
    print('wrote',w/'test_vectors.json','and test_vectors_pairs.json (the rebuilt graphs\' own numbers)')

def torch_eval(a,meta):
    """The PyTorch models with the page's rounded weights against the unrounded ones."""
    import torch
    import docs as D,build_corpus as B
    from eval_omniglot import LM,load_ae,stream,code_cols,orders
    from build_sft_omniglot import alphabets
    home=Path.home()/'omniglotProject';og=np.load(a.omniglot);labels=og['labels'];classes=[str(c) for c in og['classes']];ev=alphabets(home/'data/raw/omniglot/images_evaluation.zip');rng=np.random.default_rng(1)
    evc=np.flatnonzero(np.array([c.split('/')[0] in ev for c in classes]));codes=np.load(home/'data/heldout/lm_eval/sketch50m_10b/omniglot_codes.npy').astype(np.int64)
    def both(run,streams,cols):
        res=[]
        for rounded in (False,True):
            sd=torch.load(run/'model_final.pt',map_location='cpu',weights_only=True);sd=sd['model'] if 'model' in sd else sd
            if rounded:sd={k:(torch.from_numpy(qdq(v.float().numpy(),0)[2]).to(v.dtype) if v.ndim==2 else v) for k,v in sd.items()}      # every matrix per row: per output channel, the embedding per token, as in the graph
            with tempfile.NamedTemporaryFile(suffix='.pt') as f:torch.save(sd,f.name);lm=LM(run,a.device,weights=Path(f.name))
            res.append(-lm.logp(streams,cols).astype(np.float64).mean(1));del lm,sd;torch.cuda.empty_cache()
        f,q=res;d=q-f;return f'loss fp32 {f.mean():.4f} / 8-bit {q.mean():.4f} nats per code, difference {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f} (SE over {len(d)} documents)'
    v=home/'data/pretrain_10b/val_mixed';man=json.loads((v/'manifest.json').read_text());toks=np.asarray(np.memmap(v/man['shards'][0]['tokens'],np.uint16,'r').reshape(-1,B.DOC_TOKENS)[:a.docs])
    if not a.skip_lm:print('pretrained model,',len(toks),'validation documents (mixed):',both(home/'spark-gpt/checkpoints'/meta['model'],toks,code_cols(B.IMAGES)),flush=True)
    if 'pairs' in meta and not a.skip_lm:
        k=rng.choice(evc,a.pairs);pick=np.array([rng.choice(np.flatnonzero(labels==c),2,replace=False) for c in k]);o=orders(rng,a.pairs)
        print('pair model,',a.pairs,'same-character pairs of Omniglot evaluation drawings, second image:',both(home/'spark-gpt/checkpoints'/meta['pairs']['model'],stream(codes[pick],np.stack([o,o],1),True),code_cols(2)[-D.POSITIONS:]),flush=True)
    ae=load_ae(a.ae,a.root,a.device);ix=np.load(a.root/'index.npz');val=np.flatnonzero(ix['split']==D.SPLITS['val']);corpus=np.load(home/'data/corpus32/images.npy',mmap_mode='r')
    def rounded(kind):                                                                                                    # a copy of the autoencoder with its large convolution weights stored as 8-bit or float16
        m=copy.deepcopy(ae)
        with torch.no_grad():
            for q in m.parameters():
                if q.ndim==4 and q.numel()*4>=MIN:w=q.detach().cpu().numpy();q.copy_(torch.from_numpy(w.astype(np.float16).astype(np.float32) if kind=='f16' else qdq(w,0)[2]))
        return m
    with torch.no_grad():
        for what,im in (('Omniglot evaluation drawings',og['images'][rng.choice(np.flatnonzero(np.isin(labels,evc)),a.images,replace=False)]),('corpus validation images',np.stack([corpus[i] for i in np.sort(rng.choice(val,a.images,replace=False))]))):
            x=torch.from_numpy(im)[:,None].float().to(a.device)/255;cf=ae.encode_tokens(x);rf=ae.decode_tokens(cf)
            for kind in ('q8','f16'):
                m=rounded(kind);cq=m.encode_tokens(x);d=255*(rf-m.decode_tokens(cf)).abs()
                print(f"autoencoder as {kind}, {len(im)} {what}: encoder codes equal to fp32 {100*(cf==cq).float().mean():.2f}%, images with every code equal {100*(cf==cq).all(1).float().mean():.1f}%; decoder pixels (same codes) mean |difference| {d.mean():.3f}, max {d.max():.1f} of 255",flush=True)

def main():
    here=Path(__file__).resolve().parent;home=Path.home()/'omniglotProject';p=argparse.ArgumentParser();p.add_argument('--src',type=Path,default=here/'models_fp32');p.add_argument('--dst',type=Path,default=here/'models')
    p.add_argument('--part',type=int,default=40,help='largest blob part, MiB');p.add_argument('--f16',nargs='*',default=[],help='graphs stored as float16 instead of 8-bit, e.g. encoder');p.add_argument('--skip-lm',action='store_true',help='with --eval: only the autoencoder');p.add_argument('--eval',action='store_true');p.add_argument('--only-eval',action='store_true')
    p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--ae',type=Path,default=home/'fsq_ae/artifacts/masked_w4_aug_ft2_seed0');p.add_argument('--root',type=Path,default=home/'data/pretrain_v1')
    p.add_argument('--docs',type=int,default=256);p.add_argument('--pairs',type=int,default=2000);p.add_argument('--images',type=int,default=2000);p.add_argument('--device',default='cuda');a=p.parse_args()
    import export_web as E                                                                                               # also puts pretrain/, fsq_ae/ and spark-gpt/ on the path
    meta=json.loads((here/'meta.json').read_text());a.ref=a.src/'rebuilt';names=['lm_step']+(['lm_step_pairs'] if 'pairs' in meta else [])+['encoder','decoder']
    if not a.only_eval:
        import onnx,onnxruntime as ort
        a.dst.mkdir(parents=True,exist_ok=True);a.ref.mkdir(parents=True,exist_ok=True)
        for n in names:convert(onnx,a.src,a.dst,a.ref,n,a.part,n in a.f16)
        graphs_check(a,E,ort,meta)
    if a.eval or a.only_eval:
        torch_eval(a,meta)
if __name__=='__main__':main()
