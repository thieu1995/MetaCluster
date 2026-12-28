import numpy as np
import pytest

from metacluster import LabelEncoder
from metacluster.utils import validator


def test_encoder_roundtrip():
    encoder = LabelEncoder()
    labels = ["b", "a", "a"]
    with pytest.raises(ValueError):
        encoder.transform(labels)
    with pytest.raises(ValueError):
        encoder.inverse_transform([0])
    encoded = encoder.fit_transform(labels)
    np.testing.assert_array_equal(encoded, [1, 0, 0])
    np.testing.assert_array_equal(encoder.inverse_transform(encoded), labels)
    with pytest.raises(ValueError, match="Unknown"):
        encoder.transform(["c"])


def test_validation_boundaries():
    assert validator.check_int("sample", np.int64(2), [2, 4]) == 2
    assert validator.check_float("sample", 2, (1, 3)) == 2.0
    assert validator.check_bool("flag", True)
    assert validator.check_str("name", "a", ["a"]) == "a"
    assert validator.check_tuple_int("counts", (1, 3)) == (1, 3)
    assert validator.check_tuple_float("x", [0.2, 1], [(0, 1), [1, 2]]) == [0.2, 1]
    with pytest.raises(ValueError):
        validator.check_int("sample", 1.5)
    with pytest.raises(ValueError):
        validator.check_float("sample", 2, (2, 4))
    with pytest.raises(ValueError):
        validator.check_tuple_int("counts", (1, 3), [[0, 2]])
    with pytest.raises(ValueError):
        validator.check_str("name", "b", ["a"])
    with pytest.raises(ValueError):
        validator.check_bool("flag", 1)
