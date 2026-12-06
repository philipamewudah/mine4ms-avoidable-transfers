import pytest

from mine4ms_tx.hindsight import RULES, mask_text


@pytest.mark.parametrize("rule", RULES, ids=[r.rule_id for r in RULES])
def test_rule_examples(rule):
    for e in rule.remove_examples:
        assert mask_text(e, "Q28").removed, f"{rule.rule_id} should remove: {e}"
    for e in rule.keep_examples:
        assert not mask_text(e, "Q28").removed, f"{rule.rule_id} should keep: {e}"


@pytest.mark.parametrize("text", ["Daughter called demanding transfer to hospital, nurse reassured.", "Sending resident out for eval per NP.",
                                  "Decision made to transfer to hospital.", "911 called.", "Will send to ER if temp rises.", "Order received to send out."])
def test_transfer_process_wording_is_kept(text):
    r = mask_text(text, "Q33")
    assert not r.removed and r.text == text and r.borderline        # kept, and listed for review


def test_history_fields_never_masked():
    t = "Admitted to the hospital for pneumonia last month."
    assert mask_text(t, "Q18").text == t and not mask_text(t, "Q18").removed
    assert mask_text(t, "Q28").removed


def test_abbreviation_split():
    r = mask_text("Pt has been transferred to St. Mary's Hospital. Dr. Lee notified.", "Q28")
    assert len(r.removed) == 1 and r.text == "Dr. Lee notified."
