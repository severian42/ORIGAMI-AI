"""Real offline Transformers modules and locally generated safetensors fixtures."""

import pytest

torch = pytest.importorskip("torch")
hf = pytest.importorskip("transformers")
import origami


def create(root, family="bert", n=3):
    (root / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\none\ntwo\nthree\nfour\n"
    )
    hf.BertTokenizerFast(vocab_file=str(root / "vocab.txt")).save_pretrained(root)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        cfg = hf.AutoConfig.for_model(
            family,
            num_hidden_layers=4,
            hidden_size=12,
            num_attention_heads=3,
            intermediate_size=16,
            vocab_size=9,
            num_labels=n,
            max_position_embeddings=32,
            type_vocab_size=2,
        )
        hf.AutoModelForSequenceClassification.from_config(cfg).eval().save_pretrained(
            root, safe_serialization=True
        )


@pytest.mark.parametrize("family", ["bert", "roberta", "xlm-roberta", "deberta-v2"])
def test_live_classifier(tmp_path, family):
    create(tmp_path, family)
    with origami.from_classifier(tmp_path) as m:
        a = ("one two", "three")
        b = ("one two", "four")
        before = m.classify(a)
        assert m.labels == ("LABEL_0", "LABEL_1", "LABEL_2")
        assert len(m.measure(a, b)["last"]) == 3
        assert m.states([a, b]).shape == (2, 12)
        d = m.learn([(a, b)])
        assert m.classify(a, d)["restored"]
        result = m.sensitivity(a, b, target=m.classify(b)["label"])
        assert result.sites[-1]["matches_reference"] and result.position == "CLS"
        assert m.classify(a) == before
        assert not any(layer._forward_hooks for layer in m._session._backend.layers)
        assert all(not p.requires_grad for p in m._session._backend.model.parameters())
        with pytest.raises(ValueError):
            m.classify("one " * 99)
    with pytest.raises(RuntimeError):
        m.classify(a)
    with origami.from_classifier(tmp_path, layers=(1, 3, 4)) as other:
        with pytest.raises(ValueError, match="checkpoint"):
            other.classify(a, d)
        assert other.work["prefills"] == 0


def test_wrong_task(tmp_path):
    create(tmp_path, n=1)
    with pytest.raises(ValueError, match="distinct class"):
        origami.from_classifier(tmp_path)


def test_missing_head(tmp_path):
    from safetensors.torch import load_file, save_file

    create(tmp_path)
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    del state["classifier.weight"]
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="missing classification head"):
        origami.from_classifier(tmp_path)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("num_hidden_layers", 3, "block count"),
        ("num_hidden_layers", 5, "block count"),
        ("id2label", {"1": "yes", "2": "no", "3": "other"}, "label IDs"),
        ("label2id", {"bad": 1}, "mappings disagree"),
    ],
)
def test_bad_config(tmp_path, field, value, match):
    import json

    create(tmp_path)
    p = tmp_path / "config.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), **{field: value})))
    with pytest.raises(ValueError, match=match):
        origami.from_classifier(tmp_path)


def test_extra_block(tmp_path):
    from safetensors.torch import load_file, save_file

    create(tmp_path)
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    state["bert.encoder.layer.4.extra.weight"] = torch.ones(1)
    save_file(state, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="block count"):
        origami.from_classifier(tmp_path)


def test_cache_miss(monkeypatch):
    from origami.portable import classifier

    def absent(*args):
        raise FileNotFoundError("Set download=True")

    monkeypatch.setattr(classifier, "resolve_hf", absent)
    with pytest.raises(FileNotFoundError, match="offline") as failure:
        origami.from_classifier("uncached")
    assert "download=True" not in str(failure.value)
