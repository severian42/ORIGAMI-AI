"""One causal LFM3 trajectory. Store query-to-source affinities at answer start."""
import numpy as np
from .reader import ids, END
from .reconstruction import forward
START='<|startoftext|>'
USER=START+'<|im_start|>user\n'
A='<|im_end|>\n<|im_start|>assistant\n<think></think>\n'
def prompt(t,c,task,style):
    if task=='math':
        body=c['body']+' '+c['q']
        leads=['Solve this math problem. Return only the final number.\n',
               'Calculate the answer carefully. Respond with a number only.\n',
               'Solve the following word problems.\nQ: Jo has 8 hats and gives away 3. How many remain?\nA: 5\nQ: ']
        tails=['Answer:','The answer is','\nA:']
    elif task=='code':
        body=c['code']+'\n\nf('+c['arg']+')'
        leads=['Evaluate the final Python call. Output only its Python literal repr, including quotes for strings.\n',
               'Trace the Python function exactly. Give only the return value as a valid Python literal.\n',
               'Predict Python results.\n>>> 3+5\n8\n>>> "cat".upper()\n\'CAT\'\n']
        tails=['Result:','Output:','\n']
    else:
        body=c['problem']
        leads=['Solve this problem. Return only the correct option letter.\n',
               'Track the relationships carefully. Choose the correct answer. Give its letter only.\n',
               'Choose the correct option.\nBlue is a\nOptions:\n(A) day\n(B) color\nAnswer: (B)\n']
        tails=['Answer: (','The correct option is (','\nAnswer: (']
    lead=ids(t,(USER if style!=2 else START)+leads[style])
    suffix=ids(t,(A if style!=2 else '')+tails[style])
    central=t.encode(body,add_special_tokens=False)
    return dict(seq=lead+central.ids+suffix,body=body,start=len(lead),offsets=central.offsets)

def generate(r,batch,cap,choices=None,read=True):
    mx=r.mx
    n=len(batch)
    width=max(len(v['seq']) for v in batch)
    assert width<=224 and width+cap<r.m.config.sliding_window,width
    left=[width-len(v['seq']) for v in batch]
    x=mx.array([[124893]*h+v['seq'] for h,v in zip(left,batch)])
    valid=mx.arange(width)[None,:]>=mx.array(left)[:,None]
    states=r.m.make_cache()
    ys=[];lp=[]
    for i in range(cap):
        z,ptr=forward(r,x,valid,states,1,read and i==0)
        z=z[:,0]
        if i==0:
            if read:att=ptr[:,0,:width,:].astype(mx.float32)
            top=mx.argpartition(-z,63,axis=1)[:,:64]
            val=mx.take_along_axis(z,top,axis=1)
        if choices is not None:
            assert cap==1
            opts=mx.array(choices)
            values=mx.take_along_axis(z,opts,axis=1)
            x=mx.take_along_axis(opts,mx.argmax(values,axis=1)[:,None],axis=1)
            lp.append(values.max(1)-mx.logsumexp(values,axis=1))
        else:
            x=mx.argmax(z,axis=1)[:,None]
            lp.append(z.max(1)-mx.logsumexp(z,axis=1))
        ys.append(x)
        valid=mx.concatenate([valid,mx.ones_like(x,dtype=mx.bool_)],axis=1)
    y=mx.concatenate(ys,axis=1);p=mx.stack(lp,axis=1)
    mx.eval(y,p,top,val,*([att] if read else []),*([values] if choices is not None else []))
    out=[];heads=[]
    for j,(v,tok,score) in enumerate(zip(batch,np.asarray(y),np.asarray(p))):
        toks=tok.tolist()
        if END in toks:toks=toks[:toks.index(END)+1]
        s=r.t.decode(toks).strip().split('\n')[0].strip()
        base=dict(text=s,tokens=toks,top=np.asarray(top[j]).tolist(),
                  val=np.asarray(val[j]).tolist(),length=len(v['seq']),positions=width+cap-1,
                  logp=score[:len(toks)].tolist())
        if choices is not None:base['scores']=np.asarray(values[j]).tolist()
        if read:
            a=left[j]+v['start']
            heads.append(np.asarray(att[j,a:a+len(v['offsets'])]).copy())
        out.append(base)
    return out,heads
