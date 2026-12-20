"""Receiver-specific code readout. Parse syntax only, never run submitted code."""
import ast
import re
import numpy as np
from .reader import END,ids
from .reconstruction import forward

def support(c):
    # Backward def-use closure. Conservative union across branches and loops.
    tree=next(v for v in ast.parse(c['code']).body if isinstance(v,ast.FunctionDef) and v.name=='f')
    names=lambda node:{v.id for v in ast.walk(node) if isinstance(v,ast.Name) and isinstance(v.ctx,ast.Load)}
    need=set();marked=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Return):
            need.update(names(node));marked.add(node.lineno)
    for _ in range(12):
        old=need.copy()
        for node in ast.walk(tree):
            if not isinstance(node,(ast.Assign,ast.AugAssign,ast.For,ast.Expr,ast.If,ast.While)):continue
            stores={a.id for a in ast.walk(node) if isinstance(a,ast.Name) and isinstance(a.ctx,ast.Store)}
            if (stores&need or (isinstance(node,ast.Expr) and names(node)&need)
                    or (isinstance(node,(ast.If,ast.While,ast.For)) and any(isinstance(n,ast.Return) for n in ast.walk(node)))):
                marked.add(node.lineno)
                need.update(names(node.test if isinstance(node,(ast.If,ast.While)) else node.iter if isinstance(node,ast.For) else node))
        if old==need:break
    return need,marked,[v.arg for v in tree.args.args]

def pack_code(t,c,fmt):
    source=c['code'].rstrip()
    lead=['# Give the exact result as a Python literal.\n','# Predict Python interpreter output.\n','# Write the value of the function call.\n'][fmt]
    call=['assert f(','>>> f(','# f('][fmt]
    tail=[') ==',')\n',') returns'][fmt]
    s=source+'\n\n'+call+c['arg']+tail
    off=len(source)+2+len(call)
    need,lines,args=support(c)
    active=np.zeros(len(s),'f')
    for j,m in enumerate(re.finditer(r'[^\n]+',s)):
        if s.count('\n',0,m.start())+1 in lines:active[m.start():m.end()]=1
    span=ast.parse('f('+c['arg']+')').body[0].value.args
    for a,u in zip(args,span):
        if a in need:
            loc=lambda k:len(('f('+c['arg']+')').encode()[:k].decode())-2
            active[off+loc(u.col_offset):off+loc(u.end_col_offset)]=1
    enc=t.encode(s,add_special_tokens=False)
    head=ids(t,'<|startoftext|>'+lead)
    return dict(seq=head+enc.ids,start=len(head),offsets=enc.offsets,body=s,
                role=[int(any(active[i:j])) for i,j in enc.offsets])

def corrected(r,batch,mode,steps=32):
    mx=r.mx;n=len(batch);width=max(len(b['seq']) for b in batch)
    assert width<=224
    left=[width-len(b['seq']) for b in batch]
    source=mx.array([[124893]*l+b['seq'] for l,b in zip(left,batch)])
    valid=mx.arange(width)[None,:]>=mx.array(left)[:,None]
    role=mx.array([[0]*(l+b['start'])+b['role'] for l,b in zip(left,batch)],dtype=mx.float32)
    if mode=='reverse':role=1-role
    mask=mx.arange(width)[None,:]>=mx.array([l+b['start'] for l,b in zip(left,batch)])[:,None]
    x=source;states=r.m.make_cache()
    words=[];base=[];probs=[]
    for i in range(steps):
        z,h=forward(r,x,valid,states,1,True)
        z=z[:,0];h=h[:,0,:width].astype(mx.float32)
        k=mx.argpartition(-z,31,axis=1)[:,:32]
        v=mx.take_along_axis(z,k,axis=1)
        match=(k[:,:,None]==source[:,None,:]).astype(mx.float32)
        att=mx.softmax(mx.where(mask[:,:,None],h,-1e8),axis=1).mean(-1)
        # Combine direct and next-position copying with a signed, centered role correction.
        w=.65*att+.35*mx.concatenate([mx.zeros_like(att[:,:1]),att[:,:-1]],axis=1)
        mass=(match*w[:,None,:]).sum(-1)
        mu=(w*role).sum(1,keepdims=True)/w.sum(1,keepdims=True)
        joint=(match*(w*(role-mu))[:,None,:]).sum(-1)
        bonus=.25*mx.log1p(50*mass)
        if mode in ('orig','reverse'):bonus=bonus+.45*mx.sign(joint)*mx.log1p(50*mx.abs(joint))
        if mode=='zero':bonus=bonus*0
        x=mx.take_along_axis(k,mx.argmax(v+bonus,axis=1)[:,None],axis=1)
        words.append(x);base.append(mx.argmax(z,axis=1))
        probs.append(mx.take_along_axis(z,x,axis=1)[:,0]-mx.logsumexp(z,axis=1))
        valid=mx.concatenate([valid,mx.ones_like(x,dtype=mx.bool_)],axis=1)
    ys=mx.concatenate(words,1);u=mx.stack(base,axis=1);p=mx.stack(probs,axis=1)
    mx.eval(ys,u,p)
    out=[]
    for y,b,v in zip(np.asarray(ys),np.asarray(u),np.asarray(p)):
        toks=y.tolist()
        if END in toks:toks=toks[:toks.index(END)+1]
        out.append(dict(text=r.t.decode(toks).strip().split('\n')[0],tokens=toks,
                    native=b[:len(toks)].tolist(),logp=v[:len(toks)].tolist(),positions=width+steps-1))
    return out
