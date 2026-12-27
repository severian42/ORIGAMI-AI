# ORIGAMI · Recursive self-improvement for local LLMs

Teach a local model a skill using paired examples, a trusted check and explicit protection tests. Evolve can use prior repairs and approved adapters to guide practice. It keeps a history of successful and rejected updates. You decide which approved skills your application uses.

## Try the recorded demo

```bash
python -m pip install 'origami-local==9.0.0'
origami evolve demo
origami runtime --help
origami runtime init course.json
```

For local training choose `origami-local[apple]==9.0.0` on Apple Silicon or `origami-local[hf]==9.0.0` for PyTorch. The example applications ship in the source archive. Keep your training directory private. It can contain prompts and model outputs.

## What the runtime covers

The unified runtime supports checked courses, LoRA adapters, lightweight readers of frozen representations, offline decision replay and versioned serving. Its strongest guarantees concern specific checks you define. It can refuse an update or emit an incorrect draft. The application supplies task boundaries and independent verification. Compounding improvements remain experimental.

[Get started](https://github.com/severian42/ORIGAMI-AI) · [Learning runtime](https://github.com/severian42/ORIGAMI-AI/blob/v9.0.0/docs/RUNTIME.md) · [Forge example](https://github.com/severian42/ORIGAMI-AI/tree/v9.0.0/examples/forge)
