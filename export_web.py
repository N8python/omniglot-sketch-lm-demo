"""Export the image language model and the corpus autoencoder to ONNX for the browser demo (index.html, ONNX Runtime Web, WebGPU).

Run on alice in the export environment (the training env plus onnx, onnxscript, onnxruntime; nothing is installed into the training env):
  ~/omniglotProject/export_env/bin/python export_web.py            # -> models_fp32/{lm_step,encoder,decoder}.onnx, models_fp32/test_vectors.json, meta.json
  ~/omniglotProject/export_env/bin/python export_web.py --pairs    # -> models_fp32/lm_step_pairs.onnx, models_fp32/test_vectors_pairs.json, a "pairs" entry in meta.json
These fp32 graphs (weights inside, 220 MB per language model) are not what the page loads: quantize_web.py turns them into the
8-bit files in models/ and writes the test vectors the page checks itself against.

--pairs exports the pair-SFT model (sketch50m_10b_sft_pairs) for one-shot generation: the same step graph with a cache of 260,
because the stream is BOS, the example image (130 tokens), IMG_START and the new image's pairs (259 tokens before the last code).
Its check is teacher-forced on such a two-image stream (two drawings of one Omniglot evaluation character, same position order).

lm_step.onnx  One step of the language model with a key/value cache kept by the caller. Everything is fp32 and built from plain
              ops (the trainer's fused Triton kernels and flash-attn are replaced by matmul + softmax), fixed shapes (batch B = --batch, 4):
                tok   int32 [B,2]             the two new tokens
                cos   float [2,128], sin      RoPE rows of their positions n, n+1 (n = tokens already in the cache)
                mask  float [2,132]           additive attention mask: columns 0..129 the cache (0 where < n, else -1e9),
                                              columns 130,131 the two new tokens (causal)
                kc,vc float [16,B*2,130,128]  cached keys (after q/k-norm and RoPE) and values, per layer and kv head
              ->logits float [B,2,4375]       code logits after each of the two tokens
                nk,nv float [16,B*2,2,128]    the new tokens' keys and values; the caller writes the rows it keeps into the cache
              An image is at most 130 tokens before its last code (BOS, IMG_START, 64 (position, code) pairs), so the cache never overflows.
encoder.onnx  image float [1,1,32,32] in 0..1 -> z float [B,5,8,8], the encoder output BEFORE the quantizer. FSQ is done by the
              caller: digit = round(tanh(z) * (L-1)*(1-1e-3)/2) + L//2 per channel, levels L = 7,5,5,5,5; code = sum digit * basis.
decoder.onnx  q float [B,6,8,8] -> image float [B,1,32,32]. Channels 0..4 the code values (digit - L//2) / (L//2), zero where a
              position is hidden; channel 5 is 1 where hidden (RevealAutoencoder.decode_codes).

Checks printed at the end: the ONNX step loop (onnxruntime, CPU) against the real model on the GPU (bf16 body, as in all the
evaluation code) on one Omniglot image, teacher-forced; and the ONNX autoencoder against the PyTorch one."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
home=Path.home()/'omniglotProject';sys.path[:0]=[str(home/'pretrain'),str(home/'fsq_ae'),str(home/'spark-gpt')]
import docs as D,build_corpus as B

NL,H,KV,HD,DIM,T,CACHE=16,4,2,128,512,2,130;NEG=-1e9;LEVELS=(7,5,5,5,5);BASIS=(1,7,35,175,875)
def rms(x,w,eps=1e-6):return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps)*w
def rot(x,cos,sin):h=x.shape[-1]//2;return x*cos+torch.cat((-x[...,h:],x[...,:h]),-1)*sin

class Step(nn.Module):
    def __init__(s,sd,eps):
        super().__init__();p=lambda k:nn.Parameter(sd[k].float().clone(),requires_grad=False);s.eps=eps
        s.emb=p('embed_tokens.weight');s.norm=p('norm.weight');s.head=nn.Parameter(sd['lm_head.weight'][:D.CODES].float().t().contiguous(),requires_grad=False)
        for i in range(NL):
            a=f'layers.{i}.'
            for n,k in (('qkv','self_attn.qkv_proj.weight'),('o','self_attn.o_proj.weight'),('gu','mlp.gate_up_proj.weight'),('down','mlp.down_proj.weight')):setattr(s,f'{n}{i}',nn.Parameter(sd[a+k].float().t().contiguous(),requires_grad=False))
            for n,k in (('qn','self_attn.q_norm.weight'),('kn','self_attn.k_norm.weight'),('n1','input_layernorm.weight'),('n2','post_attention_layernorm.weight')):setattr(s,f'{n}{i}',p(a+k))
    def forward(s,tok,cos,sin,mask,kc,vc):
        x=F.embedding(tok,s.emb);nk=[];nv=[];c=cos[:,None];si=sin[:,None];m=mask[None,None]                                   # x [B,2,512]
        for i in range(NL):
            g=lambda n:getattr(s,f'{n}{i}');qkv=torch.matmul(rms(x,g('n1'),s.eps),g('qkv'))
            q=rot(rms(qkv[...,:H*HD].reshape(-1,T,H,HD),g('qn'),s.eps),c,si).permute(0,2,1,3).reshape(-1,H//KV,T,HD)                  # [B*KV, heads per kv head, T, d]
            k=rot(rms(qkv[...,H*HD:(H+KV)*HD].reshape(-1,T,KV,HD),g('kn'),s.eps),c,si).permute(0,2,1,3).reshape(-1,T,HD)              # [B*KV,T,d]
            v=qkv[...,(H+KV)*HD:].reshape(-1,T,KV,HD).permute(0,2,1,3).reshape(-1,T,HD)
            K=torch.cat([kc[i],k],1)[:,None];V=torch.cat([vc[i],v],1)[:,None]                                                         # [B*KV,1,132,d]
            att=torch.softmax(torch.matmul(q,K.transpose(-1,-2))*HD**-.5+m,-1);o=torch.matmul(att,V).reshape(-1,H,T,HD).permute(0,2,1,3).reshape(-1,T,H*HD)
            x=x+torch.matmul(o,g('o'));gu=torch.matmul(rms(x,g('n2'),s.eps),g('gu'));a,b=gu[...,:gu.shape[-1]//2],gu[...,gu.shape[-1]//2:];x=x+torch.matmul(a*torch.sigmoid(a)*b,g('down'))
            nk.append(k);nv.append(v)
        return torch.matmul(rms(x,s.norm,s.eps),s.head),torch.stack(nk),torch.stack(nv)

class GN(nn.Module):
    """GroupNorm from plain ops."""
    def __init__(s,g):super().__init__();s.g=g.num_groups;s.eps=g.eps;s.w=nn.Parameter(g.weight.detach().clone()[None,:,None,None],requires_grad=False);s.b=nn.Parameter(g.bias.detach().clone()[None,:,None,None],requires_grad=False);s.c=g.num_channels
    def forward(s,x):
        h,w=x.shape[2],x.shape[3];y=x.reshape(-1,s.g,(s.c//s.g)*h*w);mu=y.mean(-1,keepdim=True);y=y-mu;var=(y*y).mean(-1,keepdim=True)
        return (y*torch.rsqrt(var+s.eps)).reshape(-1,s.c,h,w)*s.w+s.b
class Silu(nn.Module):
    def forward(s,x):return x*torch.sigmoid(x)
class Up2(nn.Module):
    """Nearest-neighbour x2 upsampling from stack + reshape, so the decoder has no Resize node."""
    def forward(s,x):b,c,h,w=x.shape;x=torch.stack([x,x],-1).reshape(b,c,h,2*w);return torch.stack([x,x],3).reshape(b,c,2*h,2*w)
def plain(m):
    """A copy of a Sequential with GroupNorm, SiLU and Upsample written out in plain ops, recursively."""
    out=[]
    for l in m:
        if isinstance(l,nn.GroupNorm):out.append(GN(l))
        elif isinstance(l,nn.SiLU):out.append(Silu())
        elif isinstance(l,nn.Upsample):assert l.scale_factor==2 and l.mode=='nearest';out.append(Up2())
        elif hasattr(l,'net'):r=type(l).__new__(type(l));nn.Module.__init__(r);r.net=plain(l.net);out.append(r)
        else:out.append(l)
    return nn.Sequential(*out)

def rope_rows(n):
    inv=1./(1e6**(np.arange(0,HD,2,dtype=np.float32)/HD));f=np.outer(np.arange(n,n+T,dtype=np.float32),inv.astype(np.float32)).astype(np.float32);e=np.concatenate([f,f],-1);return np.cos(e).astype(np.float32),np.sin(e).astype(np.float32)
def step_mask(n):
    m=np.full((T,CACHE+T),NEG,np.float32);m[:,:n]=0
    for t in range(T):m[t,CACHE:CACHE+t+1]=0
    return m
class Runner:
    """The caller's side of lm_step.onnx, as the page does it: a cache per batch row, tokens fed two at a time."""
    def __init__(s,run,b):s.run=run;s.b=b;s.n=0;s.kc=np.zeros((NL,b*KV,CACHE,HD),np.float32);s.vc=np.zeros_like(s.kc)
    def feed(s,tok,keep):
        """tok int [b,2]; keep 1 or 2 = how many of the two tokens stay in the sequence. -> logits [b,2,4375]"""
        cos,sin=rope_rows(s.n);lg,nk,nv=s.run(dict(tok=np.asarray(tok,np.int32),cos=cos,sin=sin,mask=step_mask(s.n),kc=s.kc,vc=s.vc))
        s.kc[:,:,s.n:s.n+keep]=nk[:,:,:keep];s.vc[:,:,s.n:s.n+keep]=nv[:,:,:keep];s.n+=keep;return lg
def teacher_forced(runner,codes,order,example=None):
    """codes, order [b,64] -> code logits [b,64,4375], step j being the distribution of the code at position order[:,j] given the pairs before it.
    example [b,64] (pair model): that image goes in front, its pairs in the same order, then IMG_END and the new image's IMG_START."""
    b=len(codes);runner.feed(np.tile([B.BOS,D.IMG_START],(b,1)),2);out=[]
    if example is not None:
        for j in range(D.POSITIONS):runner.feed(np.stack([D.POS0+order[:,j],example[np.arange(b),order[:,j]]],1),2)
        runner.feed(np.tile([D.IMG_END,D.IMG_START],(b,1)),2)
    for j in range(D.POSITIONS):
        pos=D.POS0+order[:,j]
        if j==0:out.append(runner.feed(np.stack([pos,np.full(b,B.PAD)],1),1)[:,0])
        else:out.append(runner.feed(np.stack([codes[np.arange(b),order[:,j-1]],pos],1),2)[:,1])
    return np.stack(out,1)
def fsq_ids(z):
    """z float [b,5,8,8] -> code ids [b,64], as the page does it."""
    L=np.array(LEVELS,np.float32)[None,:,None,None];d=np.round(np.tanh(z)*((L-1)*(1-1e-3)/2))+np.array(LEVELS)[None,:,None,None]//2;return (d*np.array(BASIS)[None,:,None,None]).sum(1).reshape(len(z),-1).astype(np.int64)
def q6(ids,reveal):
    """ids [b,64], reveal bool [b,64] -> decoder input float [b,6,8,8]."""
    d=(ids[:,None]//np.array(BASIS)[None,:,None])%np.array(LEVELS)[None,:,None];h=np.array(LEVELS)[None,:,None]//2;q=((d-h)/h).astype(np.float32)*reveal[:,None];return np.concatenate([q,1-reveal[:,None].astype(np.float32)],1).reshape(len(ids),6,8,8).astype(np.float32)

def main():
    global CACHE
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=None,help='default: sketch50m_10b, or sketch50m_10b_sft_pairs with --pairs');p.add_argument('--pairs',action='store_true',help='export the pair-SFT model for one-shot generation (see the top of this file); the autoencoder graphs are not exported again');p.add_argument('--ae',type=Path,default=home/'fsq_ae/artifacts/masked_w4_aug_ft2_seed0');p.add_argument('--root',type=Path,default=home/'data/pretrain_v1')
    p.add_argument('--omniglot',type=Path,default=home/'data/heldout/omniglot.npz');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'models_fp32');p.add_argument('--opset',type=int,default=17);p.add_argument('--batch',type=int,default=4,help='images generated at once; fixed in the graphs so every shape is static');p.add_argument('--skip-export',action='store_true');a=p.parse_args()
    name='lm_step_pairs' if a.pairs else 'lm_step';CACHE=260 if a.pairs else 130;a.run=a.run or home/'spark-gpt/checkpoints'/('sketch50m_10b_sft_pairs' if a.pairs else 'sketch50m_10b')
    import onnx,onnxruntime as ort
    from eval_omniglot import LM,load_ae
    a.out.mkdir(parents=True,exist_ok=True);cfg=json.loads((a.run/'config.json').read_text());mc=cfg['model_config'];assert (mc['num_hidden_layers'],mc['num_attention_heads'],mc['num_key_value_heads'],mc['head_dim'],mc['hidden_size'],mc['rope_theta'])==(NL,H,KV,HD,DIM,1e6) and mc['num_experts']==0
    sd=torch.load(a.run/'model_final.pt',map_location='cpu',weights_only=True);sd=sd['model'] if 'model' in sd else sd;step=Step(sd,mc['rms_norm_eps']).eval();ae=load_ae(a.ae,a.root,'cpu');enc=plain(ae.encoder).eval();dec=plain(ae.decoder).eval()
    if not a.skip_export:
        ex=lambda m,args,name,i,o:torch.onnx.export(m,args,str(a.out/name),input_names=i,output_names=o,opset_version=a.opset,dynamo=False,do_constant_folding=True);b=a.batch
        with torch.no_grad():
            ex(step,(torch.zeros((b,T),dtype=torch.int32),torch.zeros(T,HD),torch.zeros(T,HD),torch.zeros(T,CACHE+T),torch.zeros(NL,b*KV,CACHE,HD),torch.zeros(NL,b*KV,CACHE,HD)),f'{name}.onnx',['tok','cos','sin','mask','kc','vc'],['logits','nk','nv'])
            if not a.pairs:ex(enc,(torch.zeros(1,1,32,32),),'encoder.onnx',['image'],['z']);ex(dec,(torch.zeros(b,6,8,8),),'decoder.onnx',['q'],['image'])
    for n in (name,'encoder','decoder'):
        m=onnx.load(str(a.out/f'{n}.onnx'));onnx.checker.check_model(m);ops={}
        for nd in m.graph.node:ops[nd.op_type]=ops.get(nd.op_type,0)+1
        print(n,f'{(a.out/f"{n}.onnx").stat().st_size/1e6:.1f} MB, opset {m.opset_import[0].version}, nodes {len(m.graph.node)}:',' '.join(f'{k}x{v}' for k,v in sorted(ops.items())))
    so=ort.SessionOptions();S={n:ort.InferenceSession(str(a.out/f'{n}.onnx'),so,providers=['CPUExecutionProvider']) for n in (name,'encoder','decoder')};run=lambda feeds:S[name].run(None,feeds)
    # ---- language model: ONNX step loop against the real model, one Omniglot evaluation image, teacher-forced, two position orders
    og=np.load(a.omniglot);rng=np.random.default_rng(0);idx=np.flatnonzero(np.array([str(c) for c in og['classes']])[og['labels']]=='Tengwar/character03');i=int(idx[0]);x=og['images'][i:i+1]
    with torch.no_grad():codes=ae.encode_tokens(torch.from_numpy(x)[:,None].float()/255).numpy();rec=ae.decode_tokens(torch.from_numpy(codes)).numpy();exc=ae.encode_tokens(torch.from_numpy(og['images'][idx[1]:idx[1]+1])[:,None].float()/255).numpy() if a.pairs else None   # exc: another drawing of the character, the example
    b=a.batch;codes2=np.repeat(codes,b,0);order=np.stack([np.arange(64)]+[rng.permutation(64) for _ in range(b-1)]);lg=teacher_forced(Runner(run,b),codes2,order,None if exc is None else np.repeat(exc,b,0))[:2];codes2=codes2[:2];order=order[:2];lp=lg-np.log(np.exp(lg-lg.max(-1,keepdims=True)).sum(-1,keepdims=True))-lg.max(-1,keepdims=True)
    lm=LM(a.run,'cuda');sys.path.insert(0,str(home/'pretrain'));from complete_image import next_code_logits;ref=np.empty_like(lg)
    for r in range(2):
        seq=[B.BOS,D.IMG_START]
        if a.pairs:seq+=[int(t) for j in range(64) for t in (D.POS0+order[r,j],exc[0,order[r,j]])]+[D.IMG_END,D.IMG_START]
        for j in range(64):seq.append(D.POS0+int(order[r,j]));ref[r,j]=next_code_logits(lm,torch.tensor([seq],device='cuda')).float().cpu().numpy()[0];seq.append(int(codes2[r,order[r,j]]))
    rp=ref-np.log(np.exp(ref-ref.max(-1,keepdims=True)).sum(-1,keepdims=True))-ref.max(-1,keepdims=True);tgt=np.take_along_axis(codes2,order,1)
    nll=lambda q:-np.take_along_axis(q,tgt[...,None],2)[...,0].mean();kl=(np.exp(rp)*(rp-lp)).sum(-1)
    print(f'language model, {2*64} teacher-forced steps: loss ONNX fp32 {nll(lp):.4f} / real model (bf16 body) {nll(rp):.4f} nats per code; most likely code agrees on {(lp.argmax(-1)==rp.argmax(-1)).mean()*100:.1f}% of steps; KL(real || ONNX) mean {kl.mean():.5f}, max {kl.max():.5f} nats; largest |log p| difference among each step\'s 20 likeliest codes {np.abs(np.take_along_axis(lp-rp,np.argsort(-rp,-1)[...,:20],-1)).max():.4f}')
    steps=[0,1,31,63];top=np.argsort(-lp[1],-1)[:,:12];tvs=[dict(step=j,ids=top[j].tolist(),logp=[round(float(v),5) for v in lp[1,j,top[j]]]) for j in steps];mp=a.out.parent/'meta.json';old=json.loads(mp.read_text()) if mp.exists() else {}
    if a.pairs:
        old['pairs']=dict(model=a.run.name,file=name,cache=CACHE);(a.out/'test_vectors_pairs.json').write_text(json.dumps(dict(example=exc[0].tolist(),codes=codes[0].tolist(),order=order[1].tolist(),steps=tvs)));mp.write_text(json.dumps(old,indent=1)+'\n');print('wrote',a.out/'test_vectors_pairs.json',mp);return
    # ---- autoencoder
    z=S['encoder'].run(None,dict(image=(x[:,None]/255).astype(np.float32)))[0];ids=fsq_ids(z);rb=lambda q:np.repeat(q,b,0);im=S['decoder'].run(None,dict(q=rb(q6(ids,np.ones((1,64),bool)))))[0][:1];rv=np.zeros((1,64),bool);rv[:,:32]=True
    with torch.no_grad():part=ae.decode_tokens(torch.from_numpy(codes),torch.from_numpy(rv)).numpy()
    imp=S['decoder'].run(None,dict(q=rb(q6(ids,rv))))[0][:1];print(f'autoencoder: codes equal to PyTorch {(ids==codes).mean()*100:.1f}%; decoded image max |difference| fully revealed {np.abs(im-rec).max():.2e}, half revealed {np.abs(imp-part).max():.2e}')
    tv=dict(image=x[0].reshape(-1).tolist(),codes=codes[0].tolist(),order=order[1].tolist(),decoded=np.round(rec[0,0]*255).astype(int).reshape(-1).tolist(),steps=tvs)
    meta=dict(batch=a.batch,model=a.run.name,autoencoder=a.ae.name,codes=D.CODES,positions=D.POSITIONS,pos0=D.POS0,img_start=D.IMG_START,img_end=D.IMG_END,bos=B.BOS,eos=B.EOS,pad=B.PAD,levels=LEVELS,basis=BASIS,layers=NL,kv_heads=KV,head_dim=HD,cache=CACHE,rope_theta=1e6,neg=NEG)
    if 'pairs' in old:meta['pairs']=old['pairs']
    (a.out/'test_vectors.json').write_text(json.dumps(tv));(a.out.parent/'meta.json').write_text(json.dumps(meta,indent=1)+'\n');print('wrote',a.out/'test_vectors.json',a.out.parent/'meta.json')
if __name__=='__main__':main()
