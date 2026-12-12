from maude_complaint_rag.data.ingest import build_search, normalize_record


def _record(**overrides):
    rec = {
        "mdr_report_key": "123",
        "report_number": "R-1",
        "date_received": "20240101",
        "event_type": "Malfunction",
        "product_problems": ["Break", "Break", "Crack"],
        "mdr_text": [
            {"text_type_code": "Description of Event or Problem", "text": "SCOPE BROKE."},
            {"text_type_code": "Additional Manufacturer Narrative", "text": "DEVICE TESTED."},
        ],
        "device": [{"device_report_product_code": "GCJ", "generic_name": "LAPAROSCOPE"}],
    }
    rec.update(overrides)
    return rec


def test_normalize_splits_event_and_manufacturer_text():
    row = normalize_record(_record())
    assert row["event_text"] == "SCOPE BROKE."
    assert row["mfr_text"] == "DEVICE TESTED."


def test_normalize_dedupes_problem_codes_in_order():
    assert normalize_record(_record())["problem_codes"] == ["Break", "Crack"]


def test_normalize_drops_record_without_event_text():
    rec = _record(mdr_text=[{"text_type_code": "Additional Manufacturer Narrative", "text": "X"}])
    assert normalize_record(rec) is None


def test_normalize_handles_missing_device_and_event_type():
    row = normalize_record(_record(device=None, event_type=""))
    assert row["product_code"] is None
    assert row["event_type"] is None


def test_build_search():
    s = build_search(["GCJ", "HET"], "20220101", "20251231")
    assert s == (
        "device.device_report_product_code:(GCJ OR HET) AND date_received:[20220101 TO 20251231]"
    )


def test_normalize_dedupes_repeated_narrative_entries():
    entry = {"text_type_code": "Description of Event or Problem", "text": "LOSS OF IMAGE."}
    row = normalize_record(_record(mdr_text=[entry, entry]))
    assert row["event_text"] == "LOSS OF IMAGE."
