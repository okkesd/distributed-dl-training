from ddt.data import EOT, _cut_last_story, build_vocab, encode_file


def test_cut_last_story():
    b = b"bir hikaye" + EOT + b"\nikinci" + EOT + b"\nyarim kal"
    assert _cut_last_story(b) == b"bir hikaye" + EOT + b"\nikinci" + EOT + b"\n"


def test_vocab_and_encode(tmp_path):
    p = tmp_path / "t.txt"
    p.write_bytes(b"aab" + EOT + b"\nab" + EOT + b"\n")
    itos, cov = build_vocab(p, vocab_size=10)
    assert itos[-1] == "<unk>" and "\0" in itos and cov == 1.0
    enc = encode_file(p, itos)
    assert "".join(itos[i] for i in enc) == "aab\0\nab\0\n"
