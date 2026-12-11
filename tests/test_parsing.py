from homogap.parsing import parse_response


def test_rotated_label_map():
    parsed = parse_response("A", "ternary", map_version=2)
    assert parsed["semantic_label"] == "Neither"
    assert parsed["format_ok"]


def test_structured_label():
    parsed = parse_response('{"total":8,"label":"C"}', "structured_ternary", map_version=1)
    assert parsed["semantic_label"] == "Neither"
    assert parsed["format_ok"]


def test_format_violation_still_parses():
    parsed = parse_response("The answer is B.", "ternary", map_version=1)
    assert parsed["semantic_label"] == "False"
    assert not parsed["format_ok"]


def test_context_json():
    parsed = parse_response('{"appropriateness": 6, "truth_status": "neither"}', "context_json")
    assert parsed["parsed"]["appropriateness"] == 6

