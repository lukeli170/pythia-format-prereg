"""Claude-3: from-scratch float64 GPT-NeoX passes (raw weights, no transformers model) against an R4 archive.
usage: referee_r4_claude3.py RUN verbs|city      Prints differences only, never an accuracy or an effect. Exit 1 on any disagreement.
Every row of every matched/mismatched/cut/control/rescue cell for verbs; first row of each country (x4 tasks) for city."""
import sys,json,itertools,math,os,time,collections,numpy as np,torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
torch.set_num_threads(4);torch.set_grad_enabled(False);torch.set_default_dtype(torch.float64)
run,fam=sys.argv[1:3];assert fam in('verbs','city');R=os.path.expanduser('~/r1-mini/');t0=time.time()
if run!='410m-s0': assert 'registered: https://github.com/lukeli170/' in open(R+'maintrack/r4/R4.sha256').read(),'not posted'
A=json.load(open(R+f'maintrack/r4/{"dev" if run=="410m-s0" else "results"}/{run}-{fam}.json'))
if A['status']=='below_gate': print('below the gate: no items to check');sys.exit(0)
assert A['dtype']=='float64' and A['step']==4000
sn=os.path.expanduser('~/.cache/huggingface/hub/models--')+A['repo'].replace('/','--')+'/snapshots/'+A['revision']+'/'
C=json.load(open(sn+'config.json'));L,H,W=C['num_hidden_layers'],C['num_attention_heads'],C['hidden_size'];dh=W//H;AT=L//2;p={}
for f in A['weight_files']: p.update(load_file(sn+f) if f.endswith('safetensors') else torch.load(sn+f,map_location='cpu',weights_only=True))
p={k.removeprefix('gpt_neox.'):v.double() for k,v in p.items() if v.is_floating_point()}
tok=AutoTokenizer.from_pretrained(A['repo'],revision='main' if run=='410m-s0' else A['revision'],local_files_only=True);assert len(tok)==50277,'empty tokenizer';enc=lambda s:tok.encode(s,add_special_tokens=False)
PAIRS=((':',' -'),('¦','^'))
if fam=='verbs': D=json.load(open(R+'stage0/items_icl.json'));TASKS=('v_past','v_ger','v_3sg','v_base');T0,N=100,100
else: D=json.load(open(R+'maintrack/phase1/items_familyB.json'));TASKS=('b_country','b_language','b_continent','b_capital');T0,N=0,210
def ln(x,n): m=x.mean(-1,keepdim=True);return (x-m)/torch.sqrt(((x-m)**2).mean(-1,keepdim=True)+C.get('layer_norm_eps',1e-5))*p[n+'.weight']+p[n+'.bias']
def lin(x,n): return x@p[n+'.weight'].T+p[n+'.bias']
r=int(dh*C.get('rotary_pct',.25));fr=1/10000**(torch.arange(0,r,2)/r)
def rot(x):
    a=torch.arange(x.shape[2])[:,None]*fr;c,z=torch.cat([a,a],-1).cos(),torch.cat([a,a],-1).sin();u=x[...,:r];return torch.cat([u*c+torch.cat([-u[...,r//2:],u[...,:r//2]],-1)*z,x[...,r:]],-1)
def fwd(ids,cuts=None,add=None,want=''):
    ids=torch.as_tensor(ids);B,n=ids.shape;x=p['embed_in.weight'][ids];att=[];zs=[]
    for l in range(L):
        q,k,v=lin(ln(x,f'layers.{l}.input_layernorm'),f'layers.{l}.attention.query_key_value').reshape(B,n,H,3*dh).transpose(1,2).split(dh,-1)
        ok=torch.ones(n,n,dtype=torch.bool).tril().expand(B,H,n,n).clone()
        for (cl,h),pos in (cuts or {}).items():
            if cl==l:
                for i,ks in enumerate(pos): ok[i,h,-1,ks]=False
        a=(rot(q)@rot(k).transpose(-1,-2)/math.sqrt(dh)).masked_fill(~ok,-torch.inf).softmax(-1);z=(a@v).transpose(1,2);zs.append(z[:,-1].clone())
        if want: att.append(a if want=='full' else a[:,:,-1])
        o=lin(z.reshape(B,n,-1),f'layers.{l}.attention.dense')
        if add is not None and l==AT: o=o.clone();o[:,-1]+=add
        x=x+o+lin(torch.nn.functional.gelu(lin(ln(x,f'layers.{l}.post_attention_layernorm'),f'layers.{l}.mlp.dense_h_to_4h')),f'layers.{l}.mlp.dense_4h_to_h')
    return (ln(x[:,-1],'final_layer_norm')@p['embed_out.weight'].T).log_softmax(-1),att,torch.stack(zs,1)
def row(it,d,q,zero=False):
    ids=[0];val=[]
    for k,v in ([] if zero else it['demos']): ids+=enc(k)+(enc(d) if d else []);val.append(len(ids));ids+=enc(' '+v)+enc('\n')
    n=len(ids);ids+=enc(it['query'])+(enc(q) if q else []);return dict(ids=ids,val=val,demo=list(range(1,n)),ch=[enc(' '+c)[0] for c in it['candidates']])
def rows(d,q,zero=False): return [row(x,d,q,zero) for t in TASKS for x in D[t][T0:T0+N]]
def groups(rs):
    g=collections.OrderedDict()
    for i,q in enumerate(rs): g.setdefault(len(q['ids']),[]).append(i)
    for ix in g.values():
        for a in range(0,len(ix),16): yield ix[a:a+16]
def lps(rs,cut=None,add=None):
    out=np.empty((len(rs),4))
    for ix in groups(rs):
        c={}
        for i,j in enumerate(ix):
            for lh,ks in (cut(j,rs[j]) if cut else {}).items(): c.setdefault(lh,[[] for _ in ix])[i]=ks
        out[ix]=fwd([rs[j]['ids'] for j in ix],c,None if add is None else add[ix])[0].gather(1,torch.tensor([rs[j]['ch'] for j in ix])).numpy()
    return out
x=np.random.default_rng(0).integers(1000,20000,(50,64));ids=np.c_[np.zeros(50,int),x,x];sc=np.zeros((2,L,H));J=np.arange(64)
for b in range(0,50,10):
    for l,a in enumerate(fwd(ids[b:b+10],want='full')[1]): sc[0,l]+=a[:,:,65+J,2+J].sum((0,2)).numpy()/3200;sc[1,l]+=a[:,:,1+J,J].sum((0,2)).numpy()/3200
allh=list(itertools.product(range(L),range(H)));I=sorted(allh,key=lambda h:(-sc[0][h],h))[:4];g=np.random.default_rng(302);rnd=[];el=[h for h in allh if h not in I and sc[0][h]<.1 and sc[1][h]<.2]
for l,_ in I:
    left=[h for h in el if h not in rnd];best=min({h[0] for h in left},key=lambda q:(abs(q-l),q));c=sorted(h for h in left if h[0]==best);rnd.append(c[g.integers(len(c))])
S=dict(scores=abs(sc-np.array(A['scores'])).max());same=dict(heads=I==[tuple(h) for h in A['induction']],random=rnd==[tuple(h) for h in A['random']],block=A['block']==AT)
pool=[h for h in allh if h not in I and sc[1][h]<.2];tot=ok=0;S.update(T=0,S=0,mass=0)
CUT={}
for cell in [f'{a}{j}/{c}' for a in(0,1) for j in(0,1) for c in('MC','UC')]:
    pr=PAIRS[int(cell[0])];d=pr[int(cell[1])];rs=rows(d,d if cell[3]=='M' else pr[1-int(cell[1])]);at={}
    for ix in groups(rs):
        a=torch.stack(fwd([rs[j]['ids'] for j in ix],want='last')[1],1).numpy()
        for i,j in enumerate(ix): at[j]=a[i]
    for nh,au in A['audits'].items():
        g=np.random.default_rng(307);er=[]
        for ix in groups(rs):
            for j in ix:
                q,a,ar=rs[j],at[j],au[cell]['control'][j];T=sum(a[h][q['val']].sum() for h in I);pm=g.permutation(len(pool));tri=np.array(list(itertools.combinations(sorted(set(q['demo'])-set(q['val'])),3)));M=np.array([a[pool[k]][tri].sum(1) for k in pm]);s=0.;cut=[]
                for k in range(int(nh),0,-1):
                    X=abs(M-(T-s)/k);u,v=divmod(int(X.argmin()),X.shape[1]);cut.append([*pool[pm[u]],*tri[v].tolist()]);s+=M[u,v];M[u]=np.inf
                tot+=1;ok+=cut==ar['cuts'];S['T']=np.maximum(S['T'],abs(T-ar['target']));S['S']=np.maximum(S['S'],abs(s-ar['removed']));er.append(abs(T-s))
                if int(nh)==A['n_control']: CUT.setdefault(cell,{})[j]=cut
        S['mass']=np.maximum(S['mass'],abs(np.mean(er)-au[cell]['mass_mae']))
four=max(c['mass_mae'] for c in A['audits']['4'].values());same['control count']=A['n_control']==(8 if four>.12 else 4);same[f'cuts {ok}/{tot}']=ok==tot
print({k:'%.1e'%v for k,v in S.items()},same,'%.0fs'%(time.time()-t0),flush=True)
def vec(z,hs): return sum(p[f'layers.{l}.attention.dense.weight'][:,h*dh:(h+1)*dh]@z[l,h] for l,h in hs)
if fam=='city':
    ans=[[D[t][i]['candidates'][D[t][i]['answer']] for t in TASKS] for i in range(N)];don={}
    for i in range(N): don.setdefault(ans[i][0],[y for y in range(N) if ans[y][0]!=ans[i][0] and ans[y][1]!=ans[i][1] and not any(w in ans[i] for t in TASKS for pr in D[t][y]['demos'] for w in pr)])
    same['donors']=don==A['donors'];key=lambda k:ans[k%N][0];seen={};[seen.setdefault(ans[i][0],i) for i in range(N)];pick=[N*k+i for k in range(4) for i in sorted(seen.values())]
else: don={'all':list(range(100))};key=lambda k:'all';pick=list(range(400))
V={};vd=0;res={};bad=0
for a in(0,1):
    for j in(0,1):
        d,q=PAIRS[a][j],PAIRS[a][1-j]
        for t in TASKS:
            Z=[]
            for qq in(d,q):
                rs=[row(y,d,qq) for y in (D[t][:100] if fam=='verbs' else D[t])];z=torch.empty(len(rs),L,H,dh)
                for ix in groups(rs): z[ix]=fwd([rs[k]['ids'] for k in ix])[2]
                Z.append(z)
            for c,dr in don.items():
                v=vec(Z[0][dr].mean(0),I);b=vec(Z[0][dr].mean(0),rnd);u=vec(Z[1][dr].mean(0),I);vs=[v,b*v.norm()/b.norm(),u*v.norm()/u.norm()];V[a,j,t,c]=vs
                ar=A['vectors'][f'{a}{j}/'][t];vd=np.maximum(vd,abs(np.array(ar if fam=='verbs' else ar[c])-torch.stack(vs).numpy()).max())
print('vectors %.1e'%vd,'%.0fs'%(time.time()-t0),flush=True)
def cmp(name,mine):
    global bad
    ar=np.array(A['cells'][name]['lp'])[pick];res[name]=abs(ar-mine).max();bad+=int((ar.argmax(1)!=mine.argmax(1)).sum())
sub=lambda rs:[rs[i] for i in pick];cmp('none',lps(sub(rows('',''))));wrong=[]
for a in(0,1):
    for j in(0,1):
        d,q=PAIRS[a][j],PAIRS[a][1-j];T=f'{a}{j}/';RM,RU=sub(rows(d,d)),sub(rows(d,q));cmp(T+'Z',lps(sub(rows('',d,True))))
        for m,rs in(('M',RM),('U',RU)):
            cmp(T+m,lps(rs));cmp(T+m+'I',lps(rs,lambda k,y:{h:y['val'] for h in I}));cmp(T+m+'C',lps(rs,lambda k,y:{(c[0],c[1]):c[2:] for c in CUT[T+m+'C'][pick[k]]}))
        for n,name in enumerate(('rescue','random','donor_u')): cmp(T+name,lps(RU,add=torch.stack([V[a,j,TASKS[k//N],key(k)][n] for k in pick])))
        wrong.append(abs(lps(RU,add=torch.stack([V[a,j,TASKS[(k//N+1)%4],key(k)][0] for k in pick]))-np.array(A['cells'][T+'rescue']['lp'])[pick]).max())
print('cells',len(res),'not compared',sorted(set(A['cells'])-set(res)),'| worst lp %.1e at %s | labels differ %d of %d'%(max(res.values()),max(res,key=res.get),bad,len(res)*len(pick)),'| wrong-task patch would differ by %.2f'%max(wrong),same)
good=all(v<=1e-6 for v in (*res.values(),vd,*S.values())) and not bad and all(same.values());print('VERDICT','AGREE' if good else 'DISAGREE','%.0fs'%(time.time()-t0));sys.exit(not good)
