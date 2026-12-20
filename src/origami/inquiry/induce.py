"""One-prefill evidence views. Takes passage, question and proposed answers only."""
from .reader import ids
from .receiver_lfm import USER,A,START
import numpy as np
import re

def prepare(t,c,style=0):
    texts=[c['passage'],c['question'],*[v.strip() for v in c['options']]]
    if len(texts) not in (4,5) or any(not x.strip() or '<|' in x for x in texts):
        raise ValueError('Supply a passage, a question and two or three options without control markers.')
    if style==2:
        prefix=START+'Read each passage and answer the question.\nBen picked a hat.\nWhat did Ben pick?\n(A) coat\n(B) hat\nAnswer: (B)\n\n'
    else:
        prefix=USER+['Read the passage. Choose the correct option. Output only its letter.\n',
        'Follow the evidence and check who did what. Select the best answer.\n'][style]
    seq=ids(t,prefix);spans=[];offsets=[]
    for i,s in enumerate(texts):
        if i>0:seq+=ids(t,'\n' if i==1 else '\n('+chr(i+63)+')')
        # Keep all spans aligned to one tokenizer convention.
        z=t.encode(' '+s,add_special_tokens=False)
        spans.append((len(seq),len(seq)+len(z.ids)))
        seq+=z.ids
        offsets.append([(max(0,x-1),max(0,y-1)) for x,y in z.offsets])
    seq+=ids(t,[A+'Answer: (',A+'The best answer is (','\nAnswer: ('][style])
    if len(seq)>224:raise ValueError('Case exceeds 224 slots')
    return dict(seq=seq,spans=spans,offsets=offsets,parts=texts)

def letters(t,n):
    toks=[ids(t,chr(i+65)) for i in range(n)]
    assert all(len(z)==1 for z in toks)
    return [z[0] for z in toks]
