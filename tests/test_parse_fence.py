from per_class_cert.parse import parse_label_accept_fence


def test_r1_2_accepts_plain_and_one_complete_fence():
    names = {"Alpha", "Beta"}
    assert parse_label_accept_fence('{"label":"Alpha"}', names).form == "plain_valid"
    assert parse_label_accept_fence('```json\n{"label":"Alpha"}\n```', names).form == "fenced_valid"
    assert parse_label_accept_fence('```\n{"label":"Beta"}\n```', names).form == "fenced_valid"
    assert parse_label_accept_fence(' ```json\r\n{"label":"Alpha"}\r\n``` ', names).form == "fenced_valid"


def test_r1_2_rejects_nested_extra_and_malformed_fences():
    names = {"Alpha"}
    for raw in (
        '```json\n{"label":"Alpha"}\n```\nextra',
        '```json\n```json\n{"label":"Alpha"}\n```\n```',
        '```json\n{"label":"Alpha"}\n',
        '{"label":"Alpha"}\n```',
        '```json\n{"label":"Unknown"}\n```',
    ):
        assert parse_label_accept_fence(raw, names).status == "invalid"
