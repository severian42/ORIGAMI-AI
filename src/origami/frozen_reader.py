"""Thin reader for the G39 controlled grammar. Returns the original cited text too."""
from .frozen import facts, render
from .frozen_address import address
from .frozen_memory import select_rows


def focus(history,policy='graph'):
    """Return a shorter prompt and source row IDs. Assumes chronological last-write semantics."""
    rows,q=facts(history)
    if policy in ('root','single'):
        target,j=address(rows,q)
        if policy=='single':
            return render([rows[j]],target),[j]
        q2=target
        policy='graph'
    else:
        q2=q
    indices=select_rows(rows,q,policy)
    return render([rows[i] for i in indices],q2),indices


def complete(runtime,prompt):
    """Unmodified greedy completion. This bypasses all counterfactual construction."""
    ids=[124894]+runtime.encode(prompt)
    if len(ids)>16384:raise ValueError('Shorten the runtime input')
    h=runtime.model.model(runtime.mx.array([ids]))
    z=runtime.model.model.embed_tokens.as_linear(h[:,-1])
    return runtime.tok.decode([int(z.argmax(-1).item())])


def aligned_answer(runtime,text):
    """Two readings of a resolved question. Undo a label permutation on vocabulary scores."""
    from .frozen import chain_views
    views,lut=chain_views(text)
    ids,n=runtime.pack([[views.cross()[0],views.cross()[2]]])
    mx=runtime.mx
    if not all(n[0]==ids.shape[-1]):
        raise ValueError('Requires equal-length evidence')
    h=runtime.model.model(mx.array(ids[0]))[:,-1]
    z=runtime.model.model.embed_tokens.as_linear(h).astype(mx.float32)
    a,b=z[0],z[1]
    token={}
    for word in lut:
        v=runtime.encode(' '+word)
        if len(v)!=1:
            raise ValueError('Alignment requires single-token colors')
        token[word]=v[0]
    src=mx.array([token[w] for w in lut])
    dst=mx.array([token[lut[w]] for w in lut])
    b[src]=b[dst]
    return runtime.tok.decode([int((a+b).argmax().item())])


def reverse_answer(runtime, text):
    """Conventional ensemble. Valid only after removing superseded records."""
    rows,q=facts(text)
    if len({a for a,_,_ in rows})!=len(rows):
        raise ValueError('Reversing repeated bindings changes their meaning. Resolve the history first.')
    x,n=runtime.pack([[text,render(reversed(rows),q)]])
    if n[0,0]!=n[0,1]:
        raise ValueError('Use equal token counts for both passes')
    runtime_model=runtime.model.model
    hidden=runtime_model(runtime.mx.array(x[0]))[:,-1]
    scores=runtime_model.embed_tokens.as_linear(hidden).astype(runtime.mx.float32)
    return runtime.tok.decode([int((scores[0]+scores[1]).argmax().item())])
