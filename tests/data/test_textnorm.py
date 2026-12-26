import unicodedata

import pytest

from per_class_cert.data.textnorm import near_key


def test_near_key_basic():
    assert near_key("Hello, World!") == "hello world"
    assert near_key("  A   B\tC\n") == "a b c"


def test_near_key_nfkc_and_casefold():
    assert near_key("ＡＢＣ") == "abc"
    assert near_key("Straße") == "strasse"


def test_near_key_only_punctuation_is_empty():
    assert near_key("!!! ...") == ""


def test_near_key_is_idempotent():
    s = "Don't—stop  me; now!?"
    assert near_key(near_key(s)) == near_key(s)
