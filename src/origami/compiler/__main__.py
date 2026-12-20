"""Local CLI. Requests are JSON so untrusted text is never treated as shell code."""
import argparse,json,sys
from pathlib import Path
from .core import Compiler

def read(path):
    return json.loads(Path(path).read_text() if path!='-' else sys.stdin.read())

def main():
    p=argparse.ArgumentParser(description='Compile named relationships from natural language, locally.')
    p.add_argument('--profile',help='Saved JSON profile. The included profile is used by default.')
    sub=p.add_subparsers(dest='action',required=True)
    for action,helptext in [('answer','Resolve a story, optionally using a local model'),('inspect','Inspect the inferred path'),('ask','Select a passage and answer a question'),('fit','Fit on a JSON list of labeled stories'),('adapt','Learn from a JSON list of labeled pairs'),('suggest','Prioritize pairs for labeling'),('demo','Run a local example')]:
        q=sub.add_parser(action,help=helptext)
        if action!='demo':q.add_argument('file',help='Input JSON path, or - for stdin')
        if action in ('fit','adapt'):q.add_argument('--out',required=True,help='New JSON profile')
        if action=='suggest':q.add_argument('--count',type=int,default=4)
        if action in ('answer','demo','ask'):q.add_argument('--model',choices=['smol','lfm'],required=action=='ask')
        if action in ('answer','demo'):
            q.add_argument('--fallback',action='store_true',help='Use the local model directly on unsupported inputs')
            q.add_argument('--explain',action='store_true')
    args=p.parse_args()
    try:
        obj=read(args.file) if args.action!='demo' else dict(text='June has the key. Miles has the coin. Miles and June traded belongings. What does June hold now?',choices=['key','coin'])
        model=None
        if getattr(args,'model',None):
            from ..integrated.model import Model
            model=Model.from_pretrained(args.model)
        if args.action=='fit':
            if args.profile:p.error('Use adapt to update a profile')
            c=Compiler.fit(obj);c.save(args.out);result=dict(saved=args.out,meta=c.meta)
        else:
            c=Compiler.load(args.profile)
            if args.action in ('demo','answer'):
                if args.fallback and model is None:p.error('--fallback requires --model')
                result=c.answer(obj['text'],obj['choices'],model=model,mode='direct' if args.fallback else 'safe')
                if not args.explain:result['status']=result.pop('diagnostics')['status']
            elif args.action=='inspect':result=c.compile(obj['text'],obj['choices'])
            elif args.action=='ask':result=c.ask(obj['question'],obj['docs'],model=model)
            else:
                from .adapt import adapt,suggest
                if args.action=='adapt':
                    updated=adapt(c,obj);updated.save(args.out);result=dict(saved=args.out,meta=updated.meta)
                else:result=suggest(c,obj,count=args.count)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (KeyError,IndexError,TypeError,ValueError,OSError,ImportError,RuntimeError) as exc:
        p.error(str(exc))

if __name__=='__main__':main()
