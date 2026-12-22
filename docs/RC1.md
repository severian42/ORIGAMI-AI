# RC1 calibrated comparison API

[Current API reference](API.md) · [Developer guide](DEVELOPER_GUIDE.md)

**Learn and verify a removable adapter** with [Evolve, EvolveConfig and load_verified](EVOLVE.md). For full-weight training, see [the invariant repair policy](INVARIANTS.md).

Compatibility guide for existing installations only. The comparison engines require the original local calibration files. Set ORIGAMI_PROFILE_DIR to that directory. The files are excluded from this distribution. Use the [portable API](PORTABLE.md) for new sessions. The standalone joint fitter and synthetic demo remain available to everyone.

## Capture and store

Use a local model directory or a supported alias. The dense checkpoint is resolved under the local Hugging Face cache, and the 8-bit one in LM Studio. A profile matches the SHA-256 of the concatenated hex digests of config.json, tokenizer.json, then sorted model shards. Run `origami intrinsic profiles` to inspect availability. Variants with the same family name may be incompatible. The MLX guard checks active allocations against 24 GB at synchronization points. This is not an OS memory reservation.

`engine.measure(first, second)` returns a Measurement. Its first 15 features are matched cosines for five depths, each with mean direction, last lexical token and trailing newline. The next 12 compare neighboring depths symmetrically. The last eight measure overlap and relative set size of words, word bigrams, character triples and numbers. Plain spans have a 158-token limit. The frozen model reads through two thirds of its layers. Repeated calls incur encoder work.

For normalized training rating y, response coordinate j equals clip(16y − j, 0, 1) for j from 0 to 15. Fit ridge models on the 16 coordinates, pool adjacent violations and bound the estimated curve. Its mean times nine is the recovered score. Before constraints the average is algebraically scalar ridge at matched settings. The curve is not a calibrated confidence interval.

`from origami.intrinsic import Profile` gives a CPU reader of stored features. Use `Profile("smol").recover(measurement.features)` with readings from that exact checkpoint. The caller must track provenance of raw features. Records carry a profile digest and cannot be mixed across profiles.

`RelationMemory().put("name", relation)` returns a new snapshot. Hold the previous value for rollback. Use `replace=True` to change an existing key. `without(name)` returns a snapshot with the record removed. Save using `memory.save(path)` and load with `RelationMemory.load(path)`. Save uses atomic installation, no overwrite by default, on a filesystem supporting hard links. A checksum detects accidental damage. Keep untrusted files out. Up to 4,096 records. Names use ASCII letters and digits followed optionally by letters, digits, dot, dash or underscore.

## Decide with feedback

`Question("a", "b")` means a greater than b. `Question("a", 3)` means a above 3 on the 0–9 scale. Integer cutoffs 1–8 are accepted. Use `Budget(attempts=3, min_gap=0.5, min_margin=1.0, check_text=True)` or a smaller budget. This limit covers decision emissions only. Measurement and diagnostics are separate.

1. Resolve just the requested records. Missing inputs or scores within the gap yield need_evidence. Ties always require evidence.
2. If enabled, read rounded text digits first. For a single address, B is a constant placeholder. No hidden edit occurs. Preserve an acceptable response.
3. Otherwise reconstruct using the mixed writer for comparisons or local writer for a threshold. If needed and allowed, retry once with the alternate writer. No more than three paired attempts, including the text check. Disabling text leaves two possible attempts.
4. A usable answer requires two opposite valid tokens, aligned signed margins and agreement with the direction of the stored scores. The latter is a deterministic guard. It never fills in a missing model answer. Exhaustion returns abstain. Each attempt, including failures, costs two reads.

`decision.trace` contains words, signed margins, route and rejection reason. `work` counts padded encoder and reader positions, suffix positions within the reader and emissions. Do not add suffix to reader. `seconds` is local elapsed time. A verified comparison concerns stored estimates only. A wrong estimate can pass.

## Intervene and audit

`engine.vectors(a, b)` interpolates each site's neighboring numeric anchors independently. For a single record the second displacement is zero. Internally the write preserves the old residual length and changes direction by normalizing the sum of its unit direction and the displacement. Only the selected positions at layer 12/36 or 8/24 are changed. The reader's later layers produce unrestricted first tokens. `engine.verify(a, b)` costs 28 emissions and reports byte-level score equality for repeat and restore, margins and possible interference. Call `engine.inspect()` for the separate binary interface test.

For exploratory questions use `page = engine.capture(pair_a, pair_b)` followed by `engine.ask(page, "Is A greater than B?", mode="mixed")`. Pairs contain two strings each. Modes are local, mixed, text or off. The raw page uses normalized values in [0,1]. This path does not apply the structured policy. Each new question costs a new reader pass. Neither path retains a KV cache.

## Recover from joint outcomes

The binary task uses two Desk objects, each containing a request and two examples. See [example](../examples/v20/compare.py). Ask if the matching examples have the same index. The optional Evidence store addresses desks explicitly and keeps their source strings in memory.

The public `fit_direction(train, labels, development, development_labels)` accepts arrays of shape (cases, 2 desks, 2 candidates, 15 cosines) and joint labels +1 for matching positions or −1 otherwise. Build each case from `engine.binary.measure(left, right)["cosines"]`. Keep training and development independent. Supply the returned direction via `engine.binary.compare(left, right, direction=d, mode="compact")`. Only relative sign is identifiable. Use `method="ridge"` or `method="single"` for controls. The CPU demo exercises this recovery with a planted synthetic relationship.
