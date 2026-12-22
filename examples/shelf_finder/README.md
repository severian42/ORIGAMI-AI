# Shelf Finder

> “I need both hands free while filming myself.”

**C4 · Tripod** is the first suggestion. A person at the lending desk can help even if the visitor never says “tripod.”

This example uses a frozen local language model to search a CSV inventory. ORIGAMI reads the hidden states. A small Python script combines them with text matching and returns up to three shelf locations. Staff decide what to lend. The app only knows the catalog you give it. It has no live stock or reservation data.

[Try it](#try-it) · [How it works](#how-it-works) · [Results](#what-worked) · [Bring your own inventory](#bring-your-own-inventory) · [Code](shelf.py)

## Try it

Get the [repository files](../../docs/START.md#scripts-and-notebooks) and open a terminal in `examples/shelf_finder`. Use an activated Python 3.11 or 3.12 environment. The example files live in the repository. The library comes from PyPI.

**First, try text search.** The bundled inventory contains 24 synthetic items.

~~~sh
python -m pip install "origami-local==2.0.1"
python shelf.py --brief "Tripod" "I need to borrow a tent"
~~~

**Now describe the job.** Use the same PyTorch dependencies as Evolve. This example runs on CPU. The first command below that includes `--download` permits fetching SmolLM2-135M.

~~~sh
python -m pip install "origami-local[evolve]==2.0.1"
python shelf.py --model smollm2-135m --download --brief "I need both hands free while filming myself" "I need to borrow a tent"
~~~

For a local checkpoint, replace `smollm2-135m` with the folder and omit `--download`. Once the model is cached, keep the alias and omit that flag.

~~~text
[hybrid] I need both hands free while filming myself
  C4  Tripod — Hold a camera steady.
  C3  Photo light box — Provide even lighting for product photography.
  E4  Spirit level — Check horizontal and vertical alignment.
[hybrid] I need to borrow a tent
  Ask staff. No close match.
~~~

The tripod is useful. The spirit level is a stretch. The best score has to clear the cutoff for a list to appear. Lower-ranked alternatives can be weak. If a model is missing or incompatible, check stderr and the method label. `[lexical]` means the text fallback ran.

**Use it in an app.** Omit `--brief` for one JSON object per request. Pass multiple quoted requests, or pipe up to 128 lines to `--stdin` to share one model load. The output includes the original `request`, `method`, `action` (`inspect` or `ask staff`) and `shortlist`. Each match is an existing catalog row. Inputs and outputs may contain private data.

~~~sh
python shelf.py --model smollm2-135m --method hybrid "My cardigan is covered in tiny bobbles"
python shelf.py --method lexical "My cardigan is covered in tiny bobbles"
~~~

## How it works

1. Join each item's title, use and example. For the lexical baseline, compare word and character n-grams with TF-IDF.
2. Read `session.layers` to discover usable depths. Use `session.states(texts, layer=depth, pooled=True)` to get one vector per text. [Try the batch example](../../docs/DEVELOPER_GUIDE.md#read-a-batch-of-hidden-states).
3. Subtract the mean **catalog** vector from both items and queries, normalize the rows and compute cosine similarities. The held-out queries do not define the center.
4. Choose a layer, score mixture and cutoff on [development requests](dev.csv). For this catalog the winning mixture used 75% vector similarity at block 7 and 25% character similarity. The weights of the model stay frozen.
5. If the best score is too low, ask staff. Never invent a new item. A score above the cutoff can still be wrong.

[Search implementation](shelf.py) · [Calibration and evaluation](evaluate.py) · [Saved policy](policy.json) · [Evaluation plan](PLAN.md)

## What worked

On [72 separate synthetic requests](holdout.csv), 48 had a catalog match and 24 had none. Sending a supported request to staff counts as a miss. The last row deliberately assigns each vector to the wrong item.

| Search | Correct first / 48 | Correct within three / 48 | False suggestions / 24 |
|---|---:|---:|---:|
| Character TF-IDF | 22 | 23 | 8 |
| Frozen states | 26 | 30 | 8 |
| Combined | **30** | **32** | **6** |
| Combined with shifted vectors | 1 | 12 | 4 |

The biggest change was on requests that described the job indirectly. The combined method found 11/24 versus 3/24 for text matching. On direct requests it found 21/24 versus 20/24. Overall it recovered ten shortlists and lost one. The aligned vectors helped here. We did not compare with a dedicated embedding model.

**Where it fails.** Six of 13 close mismatches triggered suggestions. Someone asking for a camera got a tripod. The same developer invented the inventory and requests. In a separate small 12-item catalog check with new calibration, the combined method found 5/12 supported items and suggested nothing on four unsupported requests. Frozen states alone found 9/12 and suggested items for 2/4 unsupported requests. Calibrate for the cost of a bad suggestion in your setting.

**Cost.** In the original CPU check, lexical scoring took about 4 ms for all 72 requests. Model setup took 1.85 s and the model and evaluation stage took 3.15 s. Timings exclude interpreter startup. The script re-encodes the catalog each invocation. Batch requests when possible.

### Reproduce the check

Use a fresh output folder and the same model. The evaluation script requires the model and stops on a mismatch. Run from `examples/shelf_finder`.

~~~sh
mkdir runs
python evaluate.py fit --model smollm2-135m --out runs/refit.json
python evaluate.py test --model smollm2-135m --policy runs/refit.json --out runs/test.json
python -m unittest -v
~~~

The tests run offline. For exact model replay on macOS or Linux, run `SHELF_MODEL=smollm2-135m python -m unittest -v` after caching the checkpoint. The [expected results](expected.json) include aggregate scores and item IDs in holdout row order. The recorded run used the dense [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) and ORIGAMI 1.9.0. A changed checkpoint, tokenizer or runtime may require recalibration.

## Bring your own inventory

Copy these headers exactly. Keep custom files in an untracked private directory such as `runs/`. Test reports include requests and the policy contains fingerprints of development prompts.

| File | Header | Constraints |
|---|---|---|
| [Catalog](catalog.csv) | `id,title,shelf,use,example` | 3–256 unique items. Reserve `-` for no match. Give a usage example for each item |
| [Development](dev.csv) | `expected,request` | Use item IDs or `-`. Include real near misses as well as valid requests |
| [Holdout](holdout.csv) | `expected,request,kind` | Separate requests. Use `kind` for breakdowns such as direct, indirect and unrelated |

Use nonempty fields up to 300 characters, up to 256 rows per file, and both supported and unmatched queries in each evaluation split. Keep paraphrases of one request in a single split. The evaluator rejects repeated request strings across splits but cannot detect every paraphrase. For a different dense model use its local path in all three commands. Fitting discovers its measured layers automatically. Optional `--layers` restricts the search to a subset.

~~~sh
python evaluate.py fit --catalog runs/items.csv --cases runs/dev.csv --model smollm2-135m --out runs/policy.json
python evaluate.py test --catalog runs/items.csv --cases runs/check.csv --model smollm2-135m --policy runs/policy.json --out runs/results.json
python shelf.py --catalog runs/items.csv --config runs/policy.json --model smollm2-135m --brief "I need a stable camera mount"
~~~

Changing the catalog requires a new policy. Fitting selects the default method from development data. Review its held-out misses and false suggestions before deploying. Use `--method lexical` to keep search model-free if the model adds no useful improvement.
