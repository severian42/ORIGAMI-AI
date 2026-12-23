# Provenance and distribution

The candidate uses the MIT license for original ORIGAMI code. The source includes the original MIT notice for the spectral toolkit in `src/origami/_v03/LICENSE`. The adapted MLX implementation in `src/origami/integrated/lfm3.py` retains the HuggingFace Team copyright and change notice and is covered by `src/origami/integrated/LICENSE` (Apache License 2.0). Both component licenses travel with the wheel.

The only bundled compiler profile, `src/origami/compiler/default.json`, is generated from invented examples by `tools/build_defaults.py`. This replaces the research profile and changes defaults for assignment and document ranking. The synthetic document ranker has no demonstrated accuracy on real collections. The optional RC1 calibration files, their training datasets, all base model weights, tokenizers and third-party training corpora are excluded. Model identifiers are references. Model owners set the terms for separately acquired checkpoints. This repository has no affiliation with the model providers.

The experimental geometry tools adapt ideas and numerical procedures from the MIT-licensed ORIGAMI ML v1.0.0 research toolkit, copyright (c) 2026 ORIG Research Programme. The same copyright and permission notice are reproduced in LICENSE. No external datasets, model outputs or weights from that distribution are bundled.

The optional D1 text reader is an ORIGAMI implementation for the local LiquidAI/d1-omni-600M checkpoint format. The distribution excludes Liquid AI checkpoint code, tokenizer files and parameters. Obtain the model separately under its provider's terms.
