"""Offline binary relationship receiver. Frozen models, opt-in hidden writes."""
from pathlib import Path
import json
import numpy as np
from .synthesis_reader import MiniEncoder
from .residual import axes,measure,predict,routes


class ResidualReader:
    methods = ('direct','full','blind','split','signed','raw','unchanged')

    def __init__(self,model,t,kind,folder,encoder_path=None):
        from .residual_mlx import LiveReceiver
        import mlx.core as mx
        root=Path(folder)
        class FullReceiver(LiveReceiver):
            def logits(self,h):
                z=self.embed.as_linear(self.norm(h[:,-1]))
                return mx.concatenate([z[:,self.codes].astype(mx.float32),
                                       mx.argmax(z,axis=-1)[:,None].astype(mx.float32)],1)
        self.tokenizer=t
        self.fits=json.loads((root/'fits.json').read_text())
        self.embed=MiniEncoder(encoder_path)
        self.e=LiveReceiver(model,t,kind)
        self.hidden=FullReceiver(model,t,kind)
        self.depth=len(model.layers)//3
        self.p={}
        for mode in ['slot','split','blind','full']:
            name=mode if mode in ('blind','full') else mode+'_32'
            with np.load(root/f'{kind}_{name}.npz') as data:
                if self.depth!=int(data['depth']):raise ValueError('Incompatible checkpoint')
                if mode in ('blind','full'):
                    self.hidden.notes=mx.array(np.tile(data['text'],(12,1)))
                self.p[mode]=mx.array(data['p32'] if mode in ('blind','full') else data['p'])

    def compare(self,desks,method='direct'):
        """Each desk contains one query followed by two alternative requests."""
        import mlx.core as mx
        if method not in self.methods:raise ValueError(self.methods)
        if len(desks)!=2 or any(len(d)!=3 for d in desks):
            raise ValueError('Expected two desks of three requests each')
        lines=[s for d in desks for s in d]
        if any(not isinstance(s,str) or not s.strip() or len(s)>115 for s in lines):
            raise ValueError('Use short nonempty requests, at most 115 characters')
        x=measure(desks,self.embed(lines))[None]
        r=routes(x,axes(self.fits['signed']))
        ret=dict(method=method,positions=[int(r[0]//2)+1,int(r[0]%2)+1])
        if method=='direct':
            same=ret['positions'][0]==ret['positions'][1]
            return dict(ret,same=same,different=not same)
        if method in ('signed','raw'):
            b=mx.array((predict(x,self.fits[method])>0).astype(np.int32))
            s=self.e.issue(mx.array(r),self.depth,'summary',self.p['slot'],b)
        elif method=='unchanged':
            s=self.e.issue(mx.array(r),self.depth,method)
        else:
            e=self.hidden if method in ('blind','full') else self.e
            s=e.issue(mx.array(r),self.depth,'split',self.p[method])
        z=np.asarray(s)[0]
        if method in ('blind','full'):
            ret['greedy_first_tokens']=[self.tokenizer.decode([int(j)]) for j in z[:,2]]
        a,b=z[:,:2].argmax(1).tolist()
        return dict(ret,same=bool(a),different=bool(b),consistent=a!=b,yes_minus_no=(z[:,1]-z[:,0]).tolist())
