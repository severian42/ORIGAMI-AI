# Contributing

Describe a real workflow and the failure a change addresses. Include one passing use case, a negative control and a check that unrelated records are preserved. Use invented inputs. Do not include prompts from private projects or model files. Run the [CPU checks](docs/RELEASE.md), then the full suite when optional extras are available. Reader changes also need the live checkpoint test. State model, cost and any new exclusions. Keep timing claims separate from functional checks.

See [public series maintenance](docs/MAINTAINERS.md) for branch policy, compatibility, versioning and the guarded release procedure. The first-class evidence package lives in src/origami/auditing. Keep the independent numerical verifier free of model and controller imports.
