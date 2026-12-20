import inspect
import pytest
from origami.inquiry.native_reader import NativeReader
from origami.inquiry import native_operator as op


def test_native_api_boundaries():
    sig = inspect.signature(NativeReader.plan)
    assert list(sig.parameters) == ["self", "messages", "proposal", "role", "method"]
    assert sig.parameters["method"].default == "replace"
    assert list(inspect.signature(op.transform).parameters) == ["pack", "p", "view"]
    assert list(inspect.signature(op.prepare).parameters) == ["engine", "ids", "length", "z"]


@pytest.mark.parametrize("bad", ["other", "", None])
def test_native_backbone(bad):
    with pytest.raises(ValueError):
        NativeReader(None, None, bad, None)


def test_native_modes_are_distinct():
    assert set(NativeReader.methods) == {
        "signed", "standard", "replace", "hard", "transfer", "preserve"
    }
