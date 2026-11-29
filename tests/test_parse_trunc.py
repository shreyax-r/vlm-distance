from vlmdist.parse import parse_answer


def test_truncated_list_keeps_complete_objects():
    t = '{\n "obstacles": [\n {"obj": "chair", "d": 1.5, "o": 12},\n {"obj": "table", "d": 2.0, "o": 11},\n {"obj": "cha'
    e, ok = parse_answer(t)
    assert ok and [x["cls"] for x in e] == ["chair", "table"]


def test_garbage_still_fails():
    assert parse_answer("I see a room.") == ([], False)


def test_single_quoted_python_dict_answers():
    t = "{'obstacles': [{'obj': 'table', 'd': 1.5, 'o': 11, 'o': 11}]}"
    e, ok = parse_answer(t)
    assert ok and e[0]["cls"] == "table" and e[0]["d"] == 1.5
    e, ok = parse_answer("{'obstacles': [{'obj': 'table', 'd': 1.5, 'o': 11, 'clock': 11}]}")
    assert ok and len(e) == 1


def test_single_quoted_truncated_keeps_complete_objects():
    e, ok = parse_answer("{'obstacles': [{'obj': 'chair', 'd': 1.5, 'o': 12}, {'obj': 'tab")
    assert ok and [x["cls"] for x in e] == ["chair"]


def test_literal_eval_never_runs_code():
    assert parse_answer("{'obstacles': [__import__('os').system('echo hi')]}") == ([], False)


def test_list_with_one_object_is_not_lost():
    e, ok = parse_answer('[{"obj": "bed", "d": 1.1, "o": "11 o\'clock"}]')
    assert ok and len(e) == 1 and e[0]["cls"] == "bed"
    e, ok = parse_answer('[\n  {"obj": "chair", "d": 2, "o": 12}\n]')
    assert ok and len(e) == 1


def test_all_answer_shapes():
    for t, n in [('{"obstacles": [{"obj": "bed", "d": 1, "o": 12}, {"obj": "sofa", "d": 2, "o": 1}]}', 2),
                 ('[{"obj": "bed", "d": 1, "o": 12}, {"obj": "sofa", "d": 2, "o": 1}]', 2),
                 ('{"obstacles": []}', 0), ('[]', 0),
                 ('```json\n{"obstacles": [{"obj": "bed", "d": 1, "o": 12}]}\n```', 1),
                 ('{"obj": "bed", "d": 1, "o": 12}', 1),
                 ("Here it is: [{'obj': 'bed', 'd': 1, 'o': 12}] done", 1)]:
        e, ok = parse_answer(t)
        assert ok and len(e) == n, (t, e, ok)
