import os
import stat

from homelab_ai import keys


def test_keys_look_right_and_only_their_hash_is_kept():
    key, record = keys.new_key("node")
    assert key.startswith("hln_") and keys.key_id(key) == record["id"]
    assert key not in str(record)
    assert keys.matches(key, record)


def test_wrong_keys_do_not_match():
    key, record = keys.new_key("node")
    other, _ = keys.new_key("node")
    app_key, _ = keys.new_key("app")
    assert app_key.startswith("hla_")
    for wrong in (other, key[:-1] + ("A" if key[-1] != "A" else "B"), "", "hln_x", app_key):
        assert not keys.matches(wrong, record)
    assert not keys.matches(key, {})


def test_bearer_header():
    assert keys.from_header("Bearer abc") == "abc"
    assert keys.from_header("bearer  abc ") == "abc"
    assert keys.from_header("Basic abc") == ""
    assert keys.from_header(None) == ""


def test_record_file_is_private(tmp_path):
    _, record = keys.new_key("node")
    path = tmp_path / "state" / "node_key.json"
    keys.write_record(path, record)
    assert keys.read_record(path) == record
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    path.write_text("not json")
    assert keys.read_record(path) is None
