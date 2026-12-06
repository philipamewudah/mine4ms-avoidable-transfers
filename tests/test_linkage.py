import numpy as np
import pandas as pd

from mine4ms_tx.linkage import facility_initials, link_messages, norm_id, norm_name, read_messages


def test_helpers():
    assert norm_id("RES_000123") == norm_id("123") == "123"
    assert norm_name("Smith", "Mary A") == norm_name("Mary Smith") == "mary smith"
    assert "FA" in facility_initials("Facility A")
    assert "FBNRC" in facility_initials("Facility B Nursing and Rehabilitation Center, LLC")
    assert "FCXYZ" in facility_initials("The Facility C at the XYZ")


def test_fixture_linkage(survey, fixture_paths):
    msgs = read_messages(fixture_paths[1])
    r = link_messages(msgs, survey.df, survey.groups, survey.t0, window_days=7)
    steps = r.audit["resident_link_steps"]
    assert steps.get("id_and_name", 0) > 0 and steps.get("name_exact", 0) > 0              # blank-ID message rows linked by name
    t0 = pd.to_datetime(survey.t0).dt.normalize()
    single = pd.Series(survey.groups).map(pd.Series(survey.groups).value_counts()).to_numpy() == 1
    for i, ms in enumerate(r.event_messages):
        for m in ms:
            assert m["dt"].normalize() < t0[i], "message on/after the transfer day leaked"
            assert m["dt"].normalize() >= t0[i] - pd.Timedelta(days=7)
            if single[i]:                                # POST-T0 text = after this resident's (only) transfer
                assert not m["text"].startswith("POST-T0")
    assert r.audit["message_assignment"]["same_or_after_t0_day"] > 0


def test_id_conflict_not_linked(survey, fixture_paths, tmp_root):
    msgs = read_messages(fixture_paths[1])
    one = msgs[msgs.id_key != ""].iloc[[0]].copy()
    one["name_key"], one["fac_key"] = "zzzz qqqq", "XYZ"
    r = link_messages(one, survey.df, survey.groups, survey.t0)
    assert r.audit["resident_link_steps"] == {"id_conflict": 1}
    r2 = link_messages(one, survey.df, survey.groups, survey.t0, use_facility=True)
    assert r2.audit["resident_link_steps"] == {"id_conflict": 1}
    assert not r.has_messages.any()


def test_blank_survey_id_reached_through_v11_resident(survey, fixture_paths):
    """An event whose Resident ID # is blank but that v11 attached to an ID-bearing resident gets that resident's messages."""
    import numpy as np
    msgs = read_messages(fixture_paths[1])
    df = survey.df.copy()
    g = np.asarray(survey.groups)
    multi = [r for r in set(g) if (g == r).sum() >= 2]
    r0 = multi[0]
    ev = np.where(g == r0)[0]
    df.loc[ev[0], "Resident ID #"] = np.nan                      # pretend this event had no ID (v11 grouping unchanged)
    res = link_messages(msgs, df, survey.groups, survey.t0)
    base = link_messages(msgs, survey.df, survey.groups, survey.t0)
    assert res.has_messages[ev].tolist() == base.has_messages[ev].tolist()
    assert res.audit["survey_residents_v11"] == len(set(g))
