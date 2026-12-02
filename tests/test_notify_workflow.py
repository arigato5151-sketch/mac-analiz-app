from data_pipeline.notify_workflow import _summary_section


def test_summary_section_extracts_only_requested_heading() -> None:
    summary = (
        "## IdDaa oran kapsamı\n- Eşleşmeyen: 2\n"
        "## Günlük Telegram raporu — 02.12.2026\n- Oranı olmayan maç: 2\n"
    )

    assert _summary_section(summary, "## IdDaa oran kapsamı") == (
        "## IdDaa oran kapsamı\n- Eşleşmeyen: 2"
    )
    assert _summary_section(summary, "## Günlük Telegram raporu").endswith(
        "- Oranı olmayan maç: 2"
    )
    assert _summary_section(summary, "## Missing") == ""
