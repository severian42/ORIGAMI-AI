"""Local one-sequence deployment with inspectable interventions."""
from time import perf_counter
from .reader import Frozen, LIMIT, STEPS
from .synthesis_runtime import validate
from .synthesis import result
from .reconstruction import K, LAYERS, GROUPS, prepare, generate
from .commit_runtime import CommitmentReader


class ReconstructionReader:
    """One answer stream unless the explicit three-sequence comparator is chosen."""
    MODES = ('orig', 'pointer', 'text', 'single', 'three')

    def __init__(self, model, tokenizer, walk, settings, reference=None):
        self.reader = Frozen(model, tokenizer)
        self.walk = walk
        self.settings = settings
        self.reference = (None if reference is None else
                          CommitmentReader(model, tokenizer, walk, reference))
        for k, width in GROUPS.items():
            if settings[k]['group'] != k or len(settings[k]['w']) != width:
                raise ValueError('Readout dimension mismatch')

    def answer(self, case, mode='orig'):
        if mode not in self.MODES:
            raise ValueError('Unknown reconstruction mode')
        if mode == 'three':
            if self.reference is None:
                raise ValueError('G42 baseline settings required')
            out = self.reference.answer(case, 'cheap')
            return dict(out, mode=mode)
        start = perf_counter()
        validate(case)
        r = self.reader
        data = prepare(r.t, case, self.walk)
        prepared = perf_counter()
        if mode == 'single':
            w,p,_ = r.generate([data['prompt']])
            v = result(r,w[0],p[0])
            edits = []
        else:
            v = generate(r,[data],self.settings[mode])[0]
            boundary = next((i for i in range(len(v['tokens']))
                             if '\n' in r.t.decode(v['tokens'][:i+1]).lstrip()),len(v['tokens']))
            edits = [dict(position=i, before=old, after=new, score_margin=gap,
                          after_line=i>boundary)
                     for i,(old,new,gap) in enumerate(zip(v['native'],v['tokens'],v['margin']))
                     if old != new]
        done = perf_counter()
        flags = []
        if not v['finished']:
            flags.append('The output reached the generation limit.')
        if not data['marks'][:,4].any():
            flags.append('The proposed endpoint is missing from the packed evidence.')
        if not data['path']['binding']['observed']:
            flags.append('The document bridge used a fallback title.')
        if '<think>' in v['text']:
            flags.append('The output contains a reasoning fragment.')
        return dict(mode=mode,scheduled=mode in self.settings and 'first' in self.settings[mode],
                    answer=v['text'],raw=v['answer'],terminated=v['finished'],
                    documents=data['pair'],path=data['path'],edits=edits,warnings=flags,
                    work=dict(generations=1,positions=LIMIT+STEPS-1,decoding_rounds=STEPS,
                              extra_prefills=0,shortlist=0 if mode=='single' else K,
                              query_readouts=len(LAYERS)*STEPS if mode in ('orig','pointer') else 0),
                    seconds=dict(prepare=prepared-start,generate=done-prepared,total=done-start))
