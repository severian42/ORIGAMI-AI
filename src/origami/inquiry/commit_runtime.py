"""Frozen G42 reader. Public entry point for one-generation and verified budgets."""
from time import perf_counter
from .synthesis_runtime import validate
from .synthesis import direct, condition, represent, result, DIRECT
from .reader import Frozen, LIMIT, STEPS
from .search import pair
from .commitment import address, probes, prefix, measure, WIDTH, contrast
from .commit_policy import evaluate, features, BANKS, FORMATS


class CommitmentReader:
    """All modes consume the same local ten-document schema as G41."""

    MODES = ('single','single_synthesis','single_ordinary','cheap','standard',
             'standard_active','matched_active','orig')

    def __init__(self, model, tokenizer, walk, settings):
        self.reader = Frozen(model, tokenizer)
        self.walk = walk
        self.settings = settings

    def answer(self, case, mode='cheap'):
        if mode not in self.MODES:
            raise ValueError('Unknown budget or decision policy')
        start = perf_counter()
        validate(case)
        r = self.reader
        key = pair(case,self.walk)
        policy = None if mode.startswith('single') else self.settings['policies'][mode]
        if policy:
            formats = [FORMATS[i] for i in BANKS[policy['bank']]]
        else:
            formats = [dict(single=self.settings['single'],single_synthesis='residual_resolve',
                            single_ordinary='ordinary_resolve')[mode]]
        verify = bool(policy and policy['family'] != 'cpu')
        path = address(case,key) if policy or formats[0] not in DIRECT else None
        links = None if path is None else dict(ordinary=path['ordinary'],residual=path['binding'])
        prompts = [direct(r.t,case,key,k) if k in DIRECT else condition(r.t,case,key,links,k)
                   for k in formats]
        questions = probes(r.t,case,path) if verify else []
        ready = perf_counter()
        words,probs,_ = r.generate(prompts)
        proposals = [dict(result(r,y,p),pair=key,format=k)
                     for y,p,k in zip(words,probs,formats,strict=True)]
        generated = perf_counter()
        measurements = [[0.]*4 for _ in proposals]
        if verify:
            tokens = [prefix(r.t,z['text']) for z in proposals]
            measurements = measure(r,questions,[tokens])[0]
        checked = perf_counter()
        chosen = 0
        if policy:
            f = features(case,proposals,path,measurements)
            utilities = evaluate(f,policy)
            chosen = int(utilities.argmax())
            for i,z in enumerate(proposals):
                z['rank_score'] = float(utilities[i])
                if verify:
                    z['view_logp'] = measurements[i]
                    z['interaction'] = float(contrast(measurements[i]))
        warnings = []
        if not proposals[chosen]['finished']:
            warnings.append('The answer reached the output limit.')
        if path and not path['binding']['observed']:
            warnings.append('No shared mention was identified. The path uses a title fallback.')
        if verify and len({tuple(t) for t in tokens})<len(tokens):
            warnings.append('Some proposals share first-token evidence.')
        if len(set(v['text'] for v in proposals))>1:
            warnings.append('Proposals disagree. Inspect the sources.')
        if '<think>' in proposals[chosen]['text']:
            warnings.append('The selected text contains an unfinished reasoning trace.')
        end = perf_counter()
        return dict(mode=mode,answer=proposals[chosen]['text'],selected=chosen,
                    candidates=proposals,documents=key,path=path,warnings=warnings,
                    work=dict(generations=len(prompts),verification_prefills=len(questions),
                              positions=len(prompts)*(LIMIT+STEPS-1)+len(questions)*WIDTH,
                              decoding_rounds=STEPS),
                    seconds=dict(prepare=ready-start,generate=generated-ready,
                                 verify=checked-generated,rank=end-checked,total=end-start))
