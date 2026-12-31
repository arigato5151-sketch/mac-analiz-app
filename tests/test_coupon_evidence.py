from datetime import datetime, timezone

import pytest

from app.coupon_evidence import (
    checked_coupon_reason, coupon_evidence, nvidia_match_facts, reason_pattern, repeated_pattern, writing_focus,
    writing_plan, evidence_angle, pair_writing_plans,
)
from app.coupon_results import describe_coupon_market


def reasons(market, history=None):
    fixture = {
        "home_team_id": 1, "away_team_id": 2, "home_name": "Swansea", "away_name": "QPR",
        "kickoff": datetime(2025, 1, 1, tzinfo=timezone.utc),
    }
    rule = describe_coupon_market(market, **{k: v for k, v in fixture.items() if k != "kickoff"})
    analysis = {
        "forecast": {
            "score_matrix": [[.05, .05, .1], [.3, .15, .2], [.05, .1, 0]],
            "expected_home": 0.95, "expected_away": 0.90,
        },
        "history": history or [],
    }
    return coupon_evidence(fixture, analysis, {"market": market, "settlement": rule})


def test_qpr_under_counts_own_goals_and_opponent_concessions_across_venues():
    history = [
        {"status": "finished", "match_date": f"2024-12-{day:02d}T12:00:00Z",
         "home_team_id": h, "away_team_id": a, "home_score": x, "away_score": y}
        for day, (h, a, x, y) in enumerate([
            (2, 3, 0, 5), (4, 2, 4, 1), (2, 5, 1, 3), (6, 2, 4, 2),
            (1, 5, 3, 1), (4, 1, 1, 0), (1, 3, 3, 0),
        ], 1)
    ]
    history += [history[0], history[1] | {"status": "scheduled"},
                history[1] | {"match_date": "2025-01-02T12:00:00Z"}]
    options = reasons("QPR 1,5 gol alt", history)
    assert options["Son maçlarda QPR en fazla 1 gol attı"] == "3/4"
    assert options["Son maçlarda Swansea en fazla 1 gol yedi"] == "3/3"
    assert options["seçimin gerçekleşme olasılığı"] == "%70,0"
    assert options["seçimi bozan en olası skor"] == "1-2"
    assert "QPR beklenen gol" in options
    assert "Swansea beklenen gol" not in options


@pytest.mark.parametrize(("market", "support", "risk"), [
    ("Karşılıklı gol · Var", "1-2", "1-0"),
    ("Karşılıklı gol · Yok", "1-0", "1-2"),
    ("X2", "1-2", "1-0"),
    ("Maç sonucu 1 · Swansea", "1-0", "1-2"),
])
def test_market_scores_respect_result_rules(market, support, risk):
    options = reasons(market)
    assert options["seçimi destekleyen en olası skor"] == support
    assert options["seçimi bozan en olası skor"] == risk


def test_total_and_team_thresholds_use_distinct_score_distributions():
    assert reasons("2,5 gol üst")["seçimin gerçekleşme olasılığı"] == "%30,0"
    assert reasons("Swansea 1,5 gol alt")["seçimin gerçekleşme olasılığı"] == "%85,0"
    assert reasons("X2")["QPR galibiyeti"] == "%35,0"


@pytest.mark.parametrize("reason", [
    None, "", "C1M", "Güvenli seçim.", "Swansea has a high chance of scoring with 0.95 expected goals.",
    "Swansea için maç başına 3,20 gol beklentisi bu tercihi destekliyor.",
    "Swansea için 0,95 gol beklentisi 1,5 gol üst tercihini destekliyor.",
    "Swansea için 0,95 gol beklentisi var ve takım son 8 maçı kazandı.",
    "Swansea için 0,95 gol beklentisi bu tercihi garanti ediyor.",
    "Swansea takımı bu maçta temkinli bir oyun tercih edebilir.",
    "Swansea gol beklentisi 0,95. " * 15,
])
def test_bad_reasons_cannot_be_replaced_by_local_prose(reason):
    market = "Swansea 1,5 gol alt"
    candidate = {"market": market, "settlement": {"kind": "team_goals", "outcome": "alt"}}
    with pytest.raises(ValueError):
        checked_coupon_reason(reason, candidate, reasons(market))


def test_model_prose_survives_validation_verbatim():
    market = "Swansea 1,5 gol alt"
    candidate = {"market": market, "settlement": {"kind": "team_goals", "outcome": "alt"}}
    reason = "Swansea için gol beklentisi 0,95 düzeyinde kaldığından ikinci golü bulması zor görünüyor."
    assert checked_coupon_reason(reason, candidate, reasons(market)) == reason


def test_recent_form_in_natural_turkish_must_match_recorded_ratio():
    market = "2,5 gol üst"
    candidate = {"market": market, "settlement": {"kind": "total_goals", "line": 2.5, "outcome": "üst"}}
    facts = {"Son maçlarda Swansea maçlarında toplam en az 3 gol oldu": "4/5"}
    reason = "Swansea'nin son 5 maçın 4'ünde en az 3 gol görmesi üst tercihini destekliyor."
    assert checked_coupon_reason(reason, candidate, facts) == reason
    with pytest.raises(ValueError):
        checked_coupon_reason(reason.replace("4'ünde", "3'ünde"), candidate, facts)


@pytest.mark.parametrize(("value", "issue"), [
    (None, "göndermedi"),
    ("Üst bekliyorum.", "karakter"),
    ("St Johnstone and Hearts have 3.79 expected goals in this match.", "Türkçe"),
])
def test_rejected_prose_reports_which_check_failed(value, issue):
    with pytest.raises(ValueError, match=issue):
        checked_coupon_reason(value, {"market": "2,5 gol üst"}, {"Maç toplamı beklenen gol": "3,79"})


def test_hearts_team_name_in_turkish_reason():
    reason = "ST Johnstone ve Heart Of Midlothian maçında 3,79 gol beklentisi 2,5 sınırının üzerinde."
    candidate = {"market": "2,5 gol üst", "settlement": {"kind": "total_goals", "outcome": "üst"}}
    assert checked_coupon_reason(reason, candidate, {"Maç toplamı beklenen gol": "3,79"}) == reason


@pytest.mark.parametrize("frequency", ["%80", "yüzde 80", "son 5 maçının 4’ünde", "son 5 karşılaşmasının 4’ünde", "4/5"])
def test_verified_form_is_independent_of_notation(frequency):
    candidate = {"market": "2,5 gol üst", "settlement": {"kind": "total_goals", "line": 2.5, "outcome": "üst"}}
    facts = {"Son maçlarda Hearts maçlarında toplam en az 3 gol oldu": "4/5"}
    assert list(nvidia_match_facts(facts).values()) == ["%80"]
    reason = f"Hearts maçlarında en az 3 gol çıkması ({frequency}) üst tercihini destekliyor."
    assert checked_coupon_reason(reason, candidate, facts) == reason
    with pytest.raises(ValueError, match="%90"):
        checked_coupon_reason(reason.replace(frequency, "%90"), candidate, facts)


def test_st_johnstone_goal_pick_keeps_writing_inputs_focused():
    data = {"Maç toplamı beklenen gol": "3,79", "seçimin gerçekleşme olasılığı": "%73,0"}
    extra = {"Son maçlarda Hearts maçlarında toplam en az 3 gol oldu": "4/5",
             "seçimi destekleyen en olası skor": "1-2"}
    assert nvidia_match_facts(data | extra) == data


@pytest.mark.parametrize("claim", [
    "3.5'in üzeri bitecek ve maçın beklenen gol değeri 2.98, pazar çizgisini aştı.",
    "2,98 gol beklentisi 3,5 sınırından daha yüksek.",
    "2,98 gol beklentisi 3,5 sınırını aşıyor ve alt düşünülebilir.",
    "2,98 gol beklentisi 3,5 çizgisini destekliyor.",
])
def test_coventry_rejects_wrong_or_unspecified_direction(claim):
    facts = {"Maç toplamı beklenen gol": "2,98"}
    rule = {"kind": "total_goals", "outcome": "alt", "line": 3.5}
    assert nvidia_match_facts(facts, rule)["gol beklentisi ve pazar sınırı"] == "2,98 < 3,5"
    candidate = {"market": "3,5 gol alt", "settlement": rule}
    with pytest.raises(ValueError):
        checked_coupon_reason("Coventry ile Brentford maçında " + claim, candidate, facts)
    valid = "Coventry ile Brentford maçında 2,98 gol beklentisi 3,5 sınırının altında kalıyor."
    assert checked_coupon_reason(valid, candidate, facts) == valid


def test_discordant_mean_cannot_be_used_to_justify_an_under():
    facts = {"Maç toplamı beklenen gol": "3,58", "seçimin gerçekleşme olasılığı": "%61,2"}
    rule = {"kind": "total_goals", "outcome": "alt", "line": 3.5}
    assert nvidia_match_facts(facts, rule) == {"seçimin gerçekleşme olasılığı": "%61,2"}


def test_motherwell_under_does_not_imply_unlikely_to_score():
    rule = {"kind": "team_goals", "outcome": "alt", "line": 1.5}
    candidate = {"market": "Motherwell 1,5 gol alt", "settlement": rule}
    facts = {"Motherwell beklenen gol": "1,20"}
    with pytest.raises(ValueError, match="ilk gol"):
        checked_coupon_reason("Motherwell 1,20 ile 1,5 altında, gol olasılığı düşük.", candidate, facts)
    valid = "Motherwell için 1,20 gol beklentisi 1,5 eşiğinin altında ve ikinci gol ihtimali düşük."
    assert checked_coupon_reason(valid, candidate, facts) == valid


def test_names_and_numbers_cannot_disguise_repeated_coupon_text():
    first = reason_pattern(
        "Coventry Brentford maçında 3,5 gol pazar sınırı altında, beklenen gol 2,98, ihtimal %65,2.",
        "Coventry – Brentford",
    )
    for fixture, reason in (
        ("Ipswich – Chelsea", "Ipswich Chelsea maçında 3,5 gol pazar sınırı altında, beklenen gol 3,11, ihtimal %62,3."),
        ("Aberdeen – Motherwell", "Aberdeen Motherwell maçında Motherwell 1,5 gol pazar sınırı altında, beklenen gol 1,20, ihtimal %66,3."),
        ("ST Johnstone – Heart Of Midlothian",
         "ST Johnstone Heart Of Midlothian maçında 2,5 gol pazar sınırı üstü, beklenen gol 3,79, ihtimal %73,0."),
    ):
        assert repeated_pattern(reason_pattern(reason, fixture), [first])
    different = reason_pattern("Chelsea'nin son 5 maçının 4'ünde en az 3 gol çıktı.", "Ipswich – Chelsea")
    assert not repeated_pattern(different, [first])


@pytest.mark.parametrize("phrase", ["Son 5 maçta 4'ünde", "Son 5 maçında 4’ünde", "Son 5 maçta 4’ünde"])
def test_reject_malformed_game_count_even_when_numbers_match(phrase):
    facts = {"Son maçlarda Al Taawon maçlarında toplam en fazla 3 gol oldu": "4/5"}
    candidate = {"market": "3,5 gol alt", "settlement": {"kind": "total_goals", "line": 3.5, "outcome": "alt"}}
    with pytest.raises(ValueError, match="çekimi"):
        checked_coupon_reason(f"{phrase} Al Taawon'da 3 gol veya daha az görüldü.", candidate, facts)
    valid = "Al Taawon'un son 5 maçının 4’ünde toplam gol sayısı 3’ü aşmadı."
    assert checked_coupon_reason(valid, candidate, facts) == valid


def test_history_detects_reworded_goal_and_btts_templates():
    previous = [
        reason_pattern("Chelsea maçında 3,11 gol beklentisi 2,5 gol eşiğinin üzerinde.", "Ipswich – Chelsea"),
        reason_pattern("Dundee United'in %75,7 ve Celtic'in %84,1 gol atma olasılığı, karşılıklı gol seçimini güçlendiriyor.",
                       "Dundee Utd – Celtic"),
    ]
    assert repeated_pattern(reason_pattern(
        "Al Kholood – Al-Hazm maçında 3,71 gol beklentisi 2,5 eşiğinin üzerinde.", "Al Kholood – Al-Hazm"
    ), previous)
    assert repeated_pattern(reason_pattern(
        "Al-Ettifaq'ın %82,0 ve Al-Fayha'nın %80,0 gol atma olasılığı, karşılıklı gol tercihini güçlü bir şekilde desteklemektedir.",
        "Al-Ettifaq – Al-Fayha"
    ), previous)
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason("Son 5 maçta Al Kholood oyunlarında karşılıklı gol görüldü.",
                              {"market": "Karşılıklı gol · Var"}, {"Son maçlarda iki takım da gol attı": "5/5"})


def test_total_goals_cannot_be_attributed_to_one_club():
    facts = {"Son maçlarda Motherwell maçlarında toplam en fazla 3 gol oldu": "5/5"}
    candidate = {"market": "3,5 gol alt", "settlement": {"kind": "total_goals", "line": 3.5, "outcome": "alt"}}
    with pytest.raises(ValueError, match="tek takım"):
        checked_coupon_reason("Motherwell son 5 maçının tamamında attığı gol sayısı 3 veya daha az kaldı.",
                              candidate, facts)
    valid = "Motherwell'in son 5 maçının tamamında toplam gol sayısı 3’ü aşmadı."
    assert checked_coupon_reason(valid, candidate, facts) == valid


def test_double_chance_needs_both_figures_and_the_right_direction_of_inference():
    facts = {"beraberlik": "%26,7", "Motherwell galibiyeti": "%33,3"}
    candidate = {"market": "X2", "settlement": {"kind": "double_chance", "outcome": "X2"}}
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason("X2 seçimi, Motherwell galibiyet olasılığının %33,3 ve beraberlik ihtimalinin "
                              "%26,7 olarak değerlendirilmesini desteklemektedir.", candidate, facts)
    with pytest.raises(ValueError, match="yüzdeleriyle"):
        checked_coupon_reason("Motherwell'in %33,3 galibiyet olasılığı puan alma şansına işaret ediyor.", candidate, facts)
    valid = "Motherwell'in %33,3 galibiyet şansına %26,7 beraberlik olasılığı da ekleniyor."
    assert checked_coupon_reason(valid, candidate, facts) == valid
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason("Motherwell galibiyeti %33,3 ve beraberlik %26,7 oranında puan alabilir.", candidate, facts)


def test_matching_endings_with_different_subjects():
    earlier = reason_pattern("Estoril ve Alverca maçının 2,84 gol beklentisi 3,5 sınırının altında kalıyor.",
                             "Estoril – Alverca")
    later = reason_pattern("Nottingham Forest'in 1,18 beklenen golü Newcastle karşılaşmasında 1,5 sınırının altında kalıyor.",
                           "Newcastle – Nottingham Forest")
    assert repeated_pattern(later, [earlier])


def test_no_draw_fields_are_validated_against_their_own_evidence():
    candidate = {"match": "Estoril – Alverca", "market": "12",
                 "settlement": {"kind": "double_chance", "outcome": "12"}}
    probabilities = {"Estoril galibiyeti": "%27,3", "Alverca galibiyeti": "%48,4"}
    form = {"Son maçlarda Estoril berabere kalmadı": "4/5"}
    counts = {}
    brief, sources = writing_plan(candidate, probabilities | form, counts)
    assert sources == [probabilities, form, probabilities]
    assert sum(counts.values()) == 1
    for key in ("gerekce_1", "gerekce_3"):
        assert all(p in brief[key]["Soru"] for p in probabilities.values())
    assert "4’ünde" in brief["gerekce_2"]["Soru"]
    reason = "Estoril'in galibiyet şansı %27,3, Alverca'nın ise %48,4 olarak hesaplanıyor."
    assert checked_coupon_reason(reason, candidate, sources[0]) == reason
    with pytest.raises(ValueError, match="eşleşmiyor"):
        checked_coupon_reason(reason.replace("Estoril", "x").replace("Alverca", "Estoril").replace("x", "Alverca"),
                              candidate, sources[0])
    with pytest.raises(ValueError, match="Eksik değerler: %48,4"):
        checked_coupon_reason("Estoril'in galibiyet şansı %27,3 iken Alverca daha önde.", candidate, sources[0])
    for sample in ("5 maçının 4’ünde", "beş maçının dördünde", "5 karşılaşmasının 4'ünde"):
        text = f"Estoril son {sample} berabere kalmadı."
        assert checked_coupon_reason(text, candidate, sources[1]) == text
        with pytest.raises(ValueError):
            checked_coupon_reason(text, candidate, sources[0])
        with pytest.raises(ValueError):
            checked_coupon_reason(text.replace("kalmadı", "kaldı"), candidate, sources[1])


def test_alternate_measured_evidence_does_not_add_speculative_scores():
    candidate = {"match": "Fulham – Arsenal", "market": "3,5 gol alt",
                 "settlement": {"kind": "total_goals", "outcome": "alt", "line": 3.5}}
    evidence = {"Maç toplamı beklenen gol": "3,05", "seçimi destekleyen en olası skor": "1-1"}
    brief, sources = writing_plan(candidate, evidence, {})
    assert sources[0] == sources[1] == sources[2]
    assert "1-1" not in str(brief)


@pytest.mark.parametrize(("direction", "line", "expected", "event", "probability"), [
    ("alt", 3.5, "3,05", "toplam en fazla 3 gol", "%63,5"),
    ("üst", 2.5, "3,25", "toplam en az 3 gol", "%63,1"),
])
def test_distribution_is_an_independent_source_when_recent_form_is_weak(direction, line, expected, event, probability):
    candidate = {"match": "Fulham – Arsenal", "market": f"{line} gol {direction}",
                 "settlement": {"kind": "total_goals", "line": line, "outcome": direction}}
    evidence = {"Maç toplamı beklenen gol": expected, "seçimin gerçekleşme olasılığı": probability}
    brief, sources = writing_plan(candidate, evidence, {})
    assert sources[1] == {event: probability}
    assert sources[0] == sources[2] and probability not in str(brief["gerekce_1"])
    text = f"Fulham ile Arsenal maçında {event} çıkma olasılığı {probability} olarak hesaplanıyor."
    assert checked_coupon_reason(text, candidate, sources[1]) == text
    for invalid in [text.replace(event, "gol"), text.replace(probability, "%81,2")]:
        with pytest.raises(ValueError):
            checked_coupon_reason(invalid, candidate, sources[1])


def test_match_range_accepts_natural_word_order_but_not_a_team_or_wrong_bound():
    candidate = {"market": "1,5 gol üst", "match": "Fulham – Arsenal",
                 "settlement": {"kind": "total_goals", "line": 1.5, "outcome": "üst"}}
    facts = {"toplam en az 2 gol": "%80,9"}
    for phrase in ("maçında en az 2 gol çıkma", "maçında toplamda en az 2 gol atılma",
                   "maçında toplam gol sayısının en az 2 olma"):
        text = f"Fulham ile Arsenal {phrase} olasılığı %80,9 olarak hesaplanıyor."
        assert checked_coupon_reason(text, candidate, facts) == text
    for phrase in ("maçında en az 2 gol atma", "maçında en fazla 2 gol çıkma",
                   "maçında en az 3 gol çıkma", "maçında gol çıkma"):
        with pytest.raises(ValueError):
            checked_coupon_reason(f"Fulham'ın Arsenal {phrase} olasılığı %80,9 olarak hesaplanıyor.", candidate, facts)


def test_three_distinct_angles_for_a_total_with_form_and_distribution():
    candidate = {"match": "Hibernian – ST Mirren", "market": "2,5 gol üst",
                 "settlement": {"kind": "total_goals", "line": 2.5, "outcome": "üst"}}
    evidence = {"Maç toplamı beklenen gol": "3,29", "seçimin gerçekleşme olasılığı": "%63,9",
                "Son maçlarda ST Mirren maçlarında toplam en az 3 gol oldu": "4/5"}
    brief, sources = writing_plan(candidate, evidence, {"expectation": 1})
    assert [evidence_angle(s) for s in sources] == ["form", "goal_mean", "goal_range"]
    assert "3,29" not in str(brief["gerekce_3"])
    assert "%63,9" in str(brief["gerekce_3"])
    form = "ST Mirren'ın son 5 maçının 4'ünde toplam en az 3 gol çıktı."
    assert checked_coupon_reason(form, candidate, sources[0]) == form
    for wrong in ("Hibernian", "Hibernian ile ST Mirren"):
        with pytest.raises(ValueError):
            checked_coupon_reason(form.replace("ST Mirren", wrong), candidate, sources[0])
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason("Hibernian – ST Mirren maçında maç toplamı beklenen gol 3,29 ve bu sayı 2,5 üzerinde bir tahmin olarak değerlendirilebilir.", candidate, sources[1])


def test_team_and_match_means_are_the_same_argument():
    keys = []
    for kind, subject, expected, line in [
        ("team_goals", "Hibernian", "2,03", 1.5), ("total_goals", "Maç toplamı", "3,22", 2.5)
    ]:
        rule = {"kind": kind, "line": line, "outcome": "üst"}
        keys.append(evidence_angle(nvidia_match_facts({f"{subject} beklenen gol": expected}, rule)))
    assert keys == ["goal_mean", "goal_mean"]


def test_plan_first_sources_together_for_coupons_109_and_110():
    def no_draw(fixture, home, away, draw, form):
        h, a = fixture.split(" – ")
        return ({"match": fixture, "market": "12", "settlement": {"kind": "double_chance", "outcome": "12"}},
                {h + " galibiyeti": home, a + " galibiyeti": away, "maçın berabere bitme olasılığı": draw} | form)

    def total(fixture, line, direction, mean, probability, form):
        return ({"match": fixture, "market": f"{line} gol {direction}",
                 "settlement": {"kind": "total_goals", "line": line, "outcome": direction}},
                {"Maç toplamı beklenen gol": mean, "seçimin gerçekleşme olasılığı": probability} | form)

    picks = [
        no_draw("Crystal Palace – Bournemouth", "%43,9", "%32,9", "%23,2", {}),
        no_draw("Estoril – Alverca", "%27,3", "%48,4", "%24,3", {"Son maçlarda Estoril berabere kalmadı": "4/5"}),
        total("Fulham – Arsenal", 3.5, "alt", "3,05", "%63,5", {}),
        total("Dundee Utd – Celtic", 2.5, "üst", "3,25", "%63,1",
              {"Son maçlarda Celtic maçlarında toplam en az 3 gol oldu": "4/5"}),
    ]
    counts = {}
    original = [writing_plan(candidate, facts, counts) for candidate, facts in picks]
    assert [evidence_angle(s[0]) for _, s in original] == ["outcomes", "form", "goal_mean", "goal_mean"]
    plans = pair_writing_plans(picks, 2)
    assert len({evidence_angle(s[0]) for _, s in plans}) == 4
    for (brief, sources), (old, previous) in zip(plans, original):
        for rank, source in enumerate(sources, 1):
            assert brief[f"gerekce_{rank}"] == old[f"gerekce_{previous.index(source) + 1}"]


def test_no_draw_can_be_explained_from_the_draw_mass_without_picking_a_side():
    data = reasons("12")
    candidate = {"match": "QPR – Swansea", "market": "12",
                 "settlement": {"kind": "double_chance", "outcome": "12"}}
    _, sources = writing_plan(candidate, data, {})
    risk = next(s for s in sources if evidence_angle(s) == "draw_risk")
    probability = next(iter(risk.values()))
    assert float(probability[1:].replace(",", ".")) + float(data["seçimin gerçekleşme olasılığı"][1:].replace(",", ".")) == 100
    winner = data["seçimin gerçekleşme olasılığı"]
    valid = f"QPR ile Swansea maçında beraberlik ihtimali {probability} iken bir tarafın kazanma olasılığı {winner}."
    assert checked_coupon_reason(valid, candidate, risk) == valid
    with pytest.raises(ValueError):
        checked_coupon_reason(valid.replace("beraberlik", "QPR galibiyeti"), candidate, risk)
    with pytest.raises(ValueError, match="eşleşmiyor"):
        checked_coupon_reason(valid.replace(winner, probability), candidate, risk)


def test_aberdeen_first_draft_must_link_draw_and_winner_to_their_percentages():
    c = {"match": "Aberdeen – Motherwell", "market": "12", "settlement": {"kind": "double_chance", "outcome": "12"}}
    data = {"Aberdeen galibiyeti": "%40,0", "Motherwell galibiyeti": "%33,3",
            "maçın berabere bitme olasılığı": "%26,7", "seçimin gerçekleşme olasılığı": "%73,3"}
    brief, sources = writing_plan(c, data, {})
    assert "%26,7" in brief["gerekce_2"]["Soru"] and "%73,3" in brief["gerekce_2"]["Soru"]
    valid = "Aberdeen ile Motherwell maçında bir tarafın kazanma ihtimali %73,3, beraberlik ihtimali ise %26,7."
    assert checked_coupon_reason(valid, c, sources[1]) == valid
    with pytest.raises(ValueError, match="stadyum"):
        checked_coupon_reason(valid.replace("maçında", "maçında X Stadyumu'nda"), c, sources[1])
    for invalid in [
        "Aberdeen ile Motherwell maçında beraberlik olasılığı sadece %26,7 olarak hesaplandı.",
        "Aberdeen ile Motherwell maçında beraberlik ihtimali %73,3, bir tarafın kazanma olasılığı %26,7.",
    ]:
        with pytest.raises(ValueError):
            checked_coupon_reason(invalid, c, sources[1])


@pytest.mark.parametrize("ending", [
    "olarak karşılanır", "olarak karşılanıyor", "olarak  karşılanmaktadır",
    "olarak karşımıza çıkıyor", "olarak gerçekleşir", "olarak yansıtılır",
])
def test_rejects_awkward_probability_verbs_even_when_both_numbers_are_correct(ending):
    pick = {"match": "AL Ittihad – Al Taawon", "market": "12",
            "settlement": {"kind": "double_chance", "outcome": "12"}}
    facts = {"maçın berabere bitme olasılığı": "%25,5", "bir tarafın kazanma olasılığı": "%74,5"}
    line = "AL Ittihad ile Al Taawon maçında beraberlik olasılığı %25,5 iken bir tarafın kazanma ihtimali %74,5"
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason(f"{line} {ending}.", pick, facts)
    for end in [".", " olarak hesaplandı."]:
        assert checked_coupon_reason(line + end, pick, facts) == line + end


def test_percentage_without_probability_noun_still_rejects_incorrect_predicate():
    pick = {"match": "Al-Ettifaq – Al-Fayha", "market": "1X",
            "settlement": {"kind": "double_chance", "outcome": "1X"}}
    facts = {"Al-Ettifaq galibiyeti": "%40,8", "beraberlik": "%22,9"}
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason("Al-Ettifaq için galibiyet %40,8 ve beraberlik %22,9 olarak gerçekleşir.", pick, facts)
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason("Al-Ettifaq için galibiyet %40,8, ise beraberlik %22,9.", pick, facts)


def test_btts_recent_form_is_not_head_to_head():
    candidate = {"market": "Karşılıklı gol · Var", "match": "Al Kholood – Al-Hazm",
                 "settlement": {"kind": "btts", "outcome": "yes"}}
    facts = {"Son maçlarda Al Kholood maçlarında iki takım da gol attı": "5/5"}
    valid = "Al Kholood'un son 5 maçının tamamında iki takım da gol attı."
    assert checked_coupon_reason(valid, candidate, facts) == valid
    for bad in (valid.replace("Al Kholood", "Al-Hazm"), valid[:-1] + " ve Al-Hazm de bu serinin parçasıdır."):
        with pytest.raises(ValueError, match="sahibi"):
            checked_coupon_reason(bad, candidate, facts)


def test_numbered_club_name_takes_its_spoken_genitive():
    pick = {"match": "Felgueiras 1932 – Estrela", "market": "12",
            "settlement": {"kind": "double_chance", "outcome": "12"}}
    facts = {"Son maçlarda Felgueiras 1932 berabere kalmadı": "5/5"}
    line = "Felgueiras 1932’nin son 5 maçının tamamında bir kazanan çıktı."
    assert checked_coupon_reason(line, pick, facts) == line
    with pytest.raises(ValueError, match="aynı bilgiyi"):
        checked_coupon_reason(line[:-1] + " ve beraberlik olmadı.", pick, facts)
    with pytest.raises(ValueError, match="Türkçe eki"):
        checked_coupon_reason(line.replace("’nin", "’nün"), pick, facts)


def test_unbroken_no_draw_streak_is_written_as_a_negative():
    c = {"match": "Newcastle – Nottingham Forest", "market": "12",
         "settlement": {"kind": "double_chance", "outcome": "12"}}
    brief, sources = writing_plan(c, {"Son maçlarda Newcastle berabere kalmadı": "5/5"}, {})
    assert "son 5 maçının hiçbirinde" in brief["Soru"]
    text = "Newcastle son 5 maçının hiçbirinde berabere kalmadı."
    assert checked_coupon_reason(text, c, sources[0]) == text


def test_double_chance_forecast_is_not_a_completed_result():
    candidate = {"market": "1X", "settlement": {"kind": "double_chance", "outcome": "1X"}}
    facts = {"Aston Villa galibiyeti": "%54,2", "beraberlik": "%21,8"}
    past = "Aston Villa galibiyeti %54,2 ve beraberlik %21,8, bu iki sonuç da Aston Villa'ya puan getirdi."
    with pytest.raises(ValueError, match="Oynanmamış"):
        checked_coupon_reason(past, candidate, facts)
    valid = "Aston Villa'nın puan alabileceği iki sonuca model galibiyet için %54,2, beraberlik için %21,8 pay veriyor."
    assert checked_coupon_reason(valid, candidate, facts) == valid


def test_btts_needs_a_joint_claim_and_correct_team_percentages():
    candidate = {"market": "Karşılıklı gol · Var", "match": "Crystal Palace – Bournemouth",
                 "settlement": {"kind": "btts", "outcome": "yes"}}
    data = {"Crystal Palace gol atma olasılığı": "%82,4", "Bournemouth gol atma olasılığı": "%77,2",
            "seçimin gerçekleşme olasılığı": "%63,6"}
    brief, sources = writing_plan(candidate, data, {})
    assert [evidence_angle(s) for s in sources] == ["scoring", "joint_scoring", "scoring"]
    assert "%82,4" not in str(brief["gerekce_2"])
    comparison = "Crystal Palace'in %82,4 gol atma olasılığı Bournemouth'un %77,2'sinden daha yüksektir."
    with pytest.raises(ValueError, match="karşılıklı golle"):
        checked_coupon_reason(comparison, candidate, sources[0])
    valid = "Crystal Palace için %82,4 ve Bournemouth için %77,2 gol ihtimali karşılıklı gol beklentisini güçlendiriyor."
    assert checked_coupon_reason(valid, candidate, sources[0]) == valid
    with pytest.raises(ValueError, match="eşleşmiyor"):
        swapped = valid.replace("%82,4", "%77,2").replace("Bournemouth için %77,2", "Bournemouth için %82,4")
        checked_coupon_reason(swapped, candidate, sources[0])
    joint = "Crystal Palace ile Bournemouth maçında karşılıklı gol ihtimali %63,6 olarak hesaplanıyor."
    assert checked_coupon_reason(joint, candidate, sources[1]) == joint
    with pytest.raises(ValueError, match="anlatım"):
        checked_coupon_reason(joint[:-1] + ", bu yüzde karşılıklı gol ifadesiyle ifade edilen olasılıktır.", candidate, sources[1])
    with pytest.raises(ValueError):
        checked_coupon_reason(joint.replace("%63,6", "%82,4"), candidate, sources[1])


def test_joint_goal_total_is_not_an_individual_scoring_claim():
    candidate = {"market": "2,5 gol üst", "settlement": {"kind": "total_goals", "line": 2.5, "outcome": "üst"}}
    facts = {"Son maçlarda Celtic maçlarında toplam en az 3 gol oldu": "4/5"}
    text = "Son 5 maçın 4’ünde Celtic ile rakip takımın attığı toplam gol sayısı en az 3 olmuştur."
    assert checked_coupon_reason(text, candidate, facts) == text
    with pytest.raises(ValueError, match="tek takımın"):
        checked_coupon_reason(text.replace("Celtic ile rakip takımın", "Celtic'in"), candidate, facts)


def test_focus_varies_by_measured_form_and_available_statistics():
    counts = {}
    rule = {"kind": "team_goals", "line": 1.5, "outcome": "üst"}
    data = {"Hearts beklenen gol": "2,03", "Son maçlarda ST Johnstone en az 2 gol yedi": "5/5",
            "seçimi destekleyen en olası skor": "1-2", "seçimi bozan en olası skor": "1-1"}
    first, form = writing_focus(data, rule, counts)
    assert first == "rakip savunma" and form == {"Son maçlarda ST Johnstone en az 2 gol yedi": "5/5"}
    second, forecast = writing_focus(data, rule, counts)
    assert first != second and forecast["Hearts beklenen gol"] == "2,03"
    weak = data | {"Son maçlarda ST Johnstone en az 2 gol yedi": "1/5"}
    assert writing_focus(weak, rule, {})[1] == forecast


def test_prior_fixtures_do_not_displace_team_expectation_with_a_single_score():
    from app.coupon_evidence import writing_brief

    rule = {"kind": "team_goals", "line": 1.5, "outcome": "alt", "side": "away"}
    candidate = {"match": "Newcastle – Nottingham Forest", "market": "Nottingham Forest 1,5 gol alt",
                 "settlement": rule}
    score = {"seçimi destekleyen en olası skor": "1-1"}
    data = score | {"Nottingham Forest beklenen gol": "1,18", "Son maçlarda Newcastle en fazla 1 gol yedi": "4/5"}
    topic, facts = writing_focus(data, rule, {"recent": 1, "expectation": 1})
    question = writing_brief(candidate, topic, facts)["Soru"]
    assert all(s in question for s in ("Nottingham Forest", "1,18", "1,5", "altında"))
    assert "1-1" not in str(facts)
    assert writing_focus(score, rule, {})[1] == score


def test_quoted_threshold_is_not_itself_a_statistical_justification():
    rule = {"kind": "total_goals", "line": 2.5, "outcome": "üst"}
    facts = nvidia_match_facts({"Maç toplamı beklenen gol": "3,11"}, rule)
    with pytest.raises(ValueError, match="sayısal"):
        checked_coupon_reason("Ipswich ile Chelsea arasında 2,5 gol üstü mantıklı görünüyor.",
                              {"market": "2,5 gol üst", "settlement": rule}, facts)


def test_winless_home_run_can_support_away_without_claiming_home_is_unbeaten():
    selection = {"market": "X2", "match": "Estoril – Alverca",
                 "settlement": {"kind": "double_chance", "outcome": "X2"}}
    source = {"Son maçlarda Estoril kazanamadı": "5/5"}
    correct = "Son 5 maçta Estoril kazanamadı, bu da Alverca'nın yenilmez kalma tercihini destekliyor."
    assert checked_coupon_reason(correct, selection, source) == correct
    with pytest.raises(ValueError, match="Galibiyetsiz"):
        checked_coupon_reason("Estoril son 5 maçında yenilmediği için Alverca bu maçta zorlanabilir.", selection, source)
    with pytest.raises(ValueError, match="Galibiyetsiz"):
        checked_coupon_reason("Estoril son 5 maçında yenilgi almadığı için Alverca bu maçta zorlanabilir.", selection, source)


def test_different_streaks_on_one_coupon_get_different_evidence():
    counts = {}
    writing_focus({"Son maçlarda ST Johnstone en az 2 gol yedi": "5/5"},
                  {"kind": "team_goals", "outcome": "üst", "line": 1.5}, counts)
    stats = {"Son maçlarda Estoril kazanamadı": "5/5", "beraberlik": "%24,3", "Alverca galibiyeti": "%48,4"}
    topic, facts = writing_focus(stats, {"kind": "double_chance", "outcome": "X2"}, counts)
    assert topic == "çifte şansı oluşturan iki sonuç"
    assert facts == {"beraberlik": "%24,3", "Alverca galibiyeti": "%48,4"}
    first = reason_pattern(
        "Son 5 maçta ST Johnstone en az 2 gol yedi ve bu durum Heart Of Midlothian'ın 1,5 gol üst seçimini desteklemektedir.",
        "ST Johnstone – Heart Of Midlothian",
    )
    second = reason_pattern(
        "Son 5 maçta Estoril kazanamadı ve bu durum Alverca'nın yenilmez kalma tercihini desteklemektedir.",
        "Estoril – Alverca",
    )
    assert repeated_pattern(second, [first])
    assert not repeated_pattern(reason_pattern(
        "Alverca galibiyetine verilen %48,4 paya %24,3 beraberlik ihtimali de ekleniyor.", "Estoril – Alverca"
    ), [first])


def test_unbeaten_and_double_chance_language():
    c = {"match": "Millwall – Wolves", "market": "1X", "settlement": {"kind": "double_chance", "outcome": "1X"}}
    facts = {"Millwall galibiyeti": "%44,8", "beraberlik": "%25,5"}
    for bad in ("Millwall puan alabileceği iki sonuç: galibiyeti %44,8, beraberlik %25,5.",
                "Millwall galibiyeti %44,8 ve beraberlik %25,5 ihtimali taşıyor ve puan alabileceği iki sonuç bu iki durumdur."):
        with pytest.raises(ValueError, match="tekrarlı"):
            checked_coupon_reason(bad, c, facts)
    source = {"Millwall yenilmeme olasılığı": "%70,3"}
    good = "Millwall için bu karşılaşmada yenilmeme olasılığı %70,3."
    assert checked_coupon_reason(good, c, source) == good
    with pytest.raises(ValueError):
        checked_coupon_reason(good.replace("Millwall", "Wolves"), c, source)


def test_team_goal_bound_cannot_become_exact():
    c = {"match": "Millwall – Wolves", "market": "Wolves 1,5 gol alt",
         "settlement": {"kind": "team_goals", "outcome": "alt", "line": 1.5}}
    with pytest.raises(ValueError, match="sınır"):
        checked_coupon_reason("Millwall son 5 karşılaşmasının 4’ünde bir gol yedi.", c,
                              {"Son maçlarda Millwall en fazla 1 gol yedi": "4/5"})


def test_short_unbeaten_claims_match_across_expanded_club_names():
    from app.coupon_evidence import reason_pattern
    first = reason_pattern("Leeds United için yenilmeme olasılığı %79,4.", "Leeds – Everton")
    assert first == reason_pattern("West Brom için yenilmeden ayrılma olasılığı %71,5.", "West Brom – Stoke")


def test_leeds_united_comparison_is_not_a_reason():
    c = {"market": "1X", "match": "Leeds – Everton", "settlement": {"kind": "double_chance", "outcome": "1X"}}
    with pytest.raises(ValueError, match="Karşılaştırma"):
        checked_coupon_reason("Leeds United kazanma şansı %56,5 ile maçın berabere bitme ihtimalini %22,9 karşılaştırır.",
                              c, {"Leeds galibiyeti": "%56,5", "beraberlik": "%22,9"})
    good = "Leeds oynadığı son 5 karşılaşmanın 4’ünden yenilgisiz ayrıldı."
    assert checked_coupon_reason(good, c, {"Son maçlarda Leeds yenilmedi": "4/5"}) == good


def test_live_reason_language_failures():
    c = {"market": "12", "match": "Watford – QPR", "settlement": {"kind": "double_chance", "outcome": "12"}}
    facts = {"Watford galibiyeti": "%48,2", "QPR galibiyeti": "%28,9"}
    with pytest.raises(ValueError, match="galibiyet"):
        checked_coupon_reason("Watford için %48,2, QPR için %28,9.", c, facts)
    good = "Galibiyet olasılığı Watford için %48,2, QPR için ise %28,9."
    assert checked_coupon_reason(good, c, facts) == good
    for bad in (
        "Burnley'nin son 5 maçının 4’ünde toplam en az 2 gol oldu ve bu maçların her birinde toplam gol sayısı en az 2 idi.",
        "Model Leeds United ve Everton maçında toplam en az iki gol olmasına yüzde yetmiş sette üç ihtimal veriyor diye biti toplam gol sayısının en az 2 olmasına yüzde yetmiş sette üç ihtı %77,3 ihtimal veriyor.",
    ):
        with pytest.raises(ValueError, match="tekrarlanıyor|talimat"):
            checked_coupon_reason(bad, {"market": "1,5 gol üst"}, {"toplam en az 2 gol": "%77,3"})


def test_team_range_has_the_actual_scorer_and_percentage():
    from app.coupon_evidence import pair_writing_plans, evidence_angle
    c = {"match": "West Brom – Stoke City", "market": "Stoke City 1,5 gol alt",
         "settlement": {"kind": "team_goals", "outcome": "alt", "line": 1.5, "side": "away"}}
    facts = {"Stoke City beklenen gol": "0,95", "seçimin gerçekleşme olasılığı": "%75,0"}
    _, sources = pair_writing_plans([(c, facts)], 1)[0]
    assert evidence_angle(sources[0]) == "team_range"
    good = "Stoke City için en fazla 1 gol atma olasılığı %75,0."
    assert checked_coupon_reason(good, c, sources[0]) == good
    with pytest.raises(ValueError):
        checked_coupon_reason(good.replace("Stoke City", "West Brom"), c, sources[0])


def test_winner_claim_requires_a_possessive_subject():
    c = {"match": "Leeds – Everton", "market": "12", "settlement": {"kind": "double_chance", "outcome": "12"}}
    data = {"Son maçlarda Leeds berabere kalmadı": "4/5"}
    bad = "Leeds United son 5 maçın 4’ünde bir kazanan çıktı."
    with pytest.raises(ValueError, match="tamlayan"):
        checked_coupon_reason(bad, c, data)
    good = "Leeds takımının oynadığı son 5 maçın 4’ünde bir kazanan çıktı."
    assert checked_coupon_reason(good, c, data) == good
