# Operational boundaries

Use trusted local checkpoints, prompts, compiler bundles and relation files. Keep sensitive contents out of bug reports. Report vulnerabilities privately to the maintainer with a synthetic reproducer. Do not post credentials or disclose user data.

The portable HF loader requires safetensors and disables checkpoint Python code. Local lookup is the default. Explicit downloads use the Hugging Face client and its environment, including any configured credentials. Pin a trusted revision. Download sizes, conversion workspace, KV caches, tokenizer allocations and backend caches can exceed the estimated weight budget. Start small.

A transform contains derived information. Its SHA-256 detects accidental corruption. It provides neither secrecy nor proof of authorship. Store records and plans like the inputs. CLI prompts can remain in shell history. Protection covers specified probes only. Recheck behavior after any change to the model, tokenizer, dependencies, questions or downstream task. Never use automated activation edits for consequential decisions without separate validation and review.

## Local workbench

The live UI listens on IPv4 loopback. It checks Host, Origin, a per-launch header and JSON content type on model requests. Only the CLI can add a local checkpoint path. These checks do not secure a shared machine against other local users. Use it in a trusted, single-user environment. Never proxy it onto the internet. The server disables normal request logging and asks browsers to avoid caching the page. Your browser, extensions and backend may retain data. Exported JSON includes prompts, passage and outputs. Treat those files as sensitive. To share only the included artificial demos, use **origami ui --export demo.html**. Never share a saved live page or server token.

Runtime reply traces include final generated token IDs. These can reconstruct generated text, including special tokens hidden by normal decoding. Keep them private.

## Local evidence

Audit exports can contain prompts, answer strings, generated token IDs, activation coordinates and logits. Keep them private. Use a fresh private folder outside your checkout. Ignore patterns help with common names but do not cover every user-selected filename. Inspect the staged diff before committing. Never process an untrusted capture as an instruction or treat a checksum as proof of origin. No anonymous telemetry is required.
