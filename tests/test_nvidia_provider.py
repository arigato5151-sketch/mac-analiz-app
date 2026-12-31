import json
import re

import pytest

from app import ai_match_analysis as ai
from app.components.data import AI_COUPON_ALLOWED_MODELS
from config.nvidia import NVIDIA_API_URL, NVIDIA_MODEL, NVIDIA_REASON_MODEL, nvidia_provider


def test_nvidia_model_matches_coupon_migration(monkeypatch):
    monkeypatch.setenv("NVIDIA_MODEL", "custom-analysis-model")
    assert nvidia_provider("test")["model"] == "custom-analysis-model"
    provider = nvidia_provider("test", coupons=True)
    label = f"{provider['name']}: {provider['model']}"
    assert label in AI_COUPON_ALLOWED_MODELS


def test_nvidia_fallback_after_google_failure(monkeypatch):
    calls = []

    def respond(url, **kwargs):
        calls.append(url)
        if "googleapis.com" in url:
            return type("Failed", (), {"status_code": 401, "ok": False, "json": lambda self: {}})()
        assert url == NVIDIA_API_URL + "/chat/completions"
        body = kwargs["json"]
        ctx = json.loads(body["messages"][1]["content"])
        assert body["model"] == (NVIDIA_REASON_MODEL if "Maç" in ctx else NVIDIA_MODEL)
        assert kwargs["timeout"] == (10, 60 if "Maç" in ctx else 90)
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        if "Maç" in ctx:
            assert set(ctx) == {"Maç", "Seçim", "İstatistik", "Soru"}
            assert "Türkçe" in body["messages"][0]["content"]
            index = (int(ctx["Maç"].split()[1]) - 1) * 2 + (1 if ctx["Seçim"] == "1X" else 2)
            assert body["response_format"]["json_schema"]["schema"]["required"] == ["gerekce_1", "gerekce_2", "gerekce_3"]
            for field in body["response_format"]["json_schema"]["schema"]["properties"].values():
                assert re.fullmatch(field["pattern"], "Beklenti 3,05 golle sınırın altında kalıyor.")
                assert not re.fullmatch(field["pattern"], "İlk cümle. İkinci cümle.")
            message = {"content": _writer_response(_reason(f"C{index}"))}
        else:
            assert body["response_format"]["type"] == "json_schema"
            schema = body["response_format"]["json_schema"]["schema"]
            assert schema["properties"]["selections"]["enum"] == ctx["valid_pairs"]
            message = {"content": json.dumps(_response())}
        payload = {"choices": [{"message": message, "finish_reason": "stop"}]}
        return type("Success", (), {"status_code": 200, "ok": True, "json": lambda self: payload})()

    monkeypatch.setattr(ai.requests, "post", respond)
    nim = nvidia_provider("test", coupons=True)
    assert ai.check_nvidia_coupons(nim) == 4
    assert len(calls) == 5
    original = ai.generate_ai_coupon_variants

    def with_google(context, **kwargs):
        kwargs["api_key"] = "test"
        result = original(context, **kwargs)
        assert all(c["ai_model"] == f"NVIDIA NIM: {NVIDIA_MODEL}" for c in result)
        return result

    monkeypatch.setattr(ai, "generate_ai_coupon_variants", with_google)
    assert ai.check_nvidia_coupons(nim) == 4
    assert len(calls) == 11


@pytest.mark.parametrize("failure", ["once", "twice", "invalid"])
def test_writer_reconnects_only_for_read_timeout(monkeypatch, failure):
    calls = []
    def write(ctx, provider):
        calls.append((ctx, provider["reason_timeout_seconds"]))
        if failure == "invalid":
            raise ai.MatchAnalysisAIError("invalid")
        if len(calls) == 1 or failure == "twice":
            raise ai.MatchAnalysisAIError("timeout") from ai.requests.ReadTimeout()
        return ["original"]
    monkeypatch.setattr(ai, "_write_nvidia_reason", write)
    args = ({"Maç": "A – B"}, nvidia_provider("test", coupons=True))
    if failure == "once":
        assert ai._timed_nvidia_reason(*args)[:2] == (["original"], 1)
    else:
        with pytest.raises(ai.MatchAnalysisAIError, match="invalid" if failure == "invalid" else "2 istekte"):
            ai._timed_nvidia_reason(*args)
    assert calls == [(args[0], t) for t in ([60] if failure == "invalid" else [60, 90])]


def test_nvidia_error_hides_account_details(monkeypatch):
    class Missing:
        ok = False
        status_code = 404
        text = "Not found for account private-id"

    monkeypatch.setattr(ai.requests, "post", lambda *a, **kw: Missing())
    with pytest.raises(ai.MatchAnalysisAIError, match="HTTP 404") as error:
        ai.check_nvidia_coupons(nvidia_provider("test", coupons=True))
    assert "private-id" not in str(error.value)


def _reason(ref):
    return {
        "C1": "Swansea maçında gol beklentisinin 1,10 ile sınırlı kalması temkini gerektiriyor.",
        "C2": "Cardiff açısından 1,10 gol beklentisi gol bulma şansını canlı tutuyor.",
        "C3": "Norwich'in evindeki 1,10 değeri bu maçta tek golü daha olası kılıyor.",
        "C4": "Model, Stoke hücumunun bu karşılaşmada 1,10 gol üretmesini bekliyor.",
        "C5": "Brentford kendi sahasında 1,10 beklenen golle rakip kalede etkili olabilir.",
    }.get(ref, "Bilinmeyen")


def _writer_response(reason):
    return json.dumps(dict.fromkeys(["gerekce_1", "gerekce_2", "gerekce_3"], reason))


@pytest.mark.parametrize("bad", ['{"gerekce_1":"tek"}', '{"gerekce_1":1,"gerekce_2":"x","gerekce_3":"y"}', "1. metin\n2. metin"])
def test_writer_requires_three_separate_text_fields(monkeypatch, bad):
    monkeypatch.setattr(ai, "generate_match_analysis", lambda *args, **kwargs: bad)
    with pytest.raises(ValueError):
        ai._write_nvidia_reason({}, nvidia_provider("test", coupons=True))


def _response(balanced=("C2", "C4"), mixed=("C1", "C3")):
    return {"selections": "balanced=" + ",".join(balanced) + "|mixed=" + ",".join(mixed)}


@pytest.mark.parametrize("has_alternative", [True, False])
def test_history_is_local_and_only_first_response_prose_can_be_saved(monkeypatch, has_alternative):
    prompts = []
    alternative = "Modelin Cardiff için öngördüğü 1,10 gol, ev sahibinin gol bulabileceğine işaret ediyor."

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        if "Maç" not in prompt:
            return json.dumps(_response())
        text = _reason("C" + prompt["Maç"].split()[-1])
        if prompt["Maç"] == "Maç 2" and has_alternative:
            return json.dumps({"gerekce_1": text, "gerekce_2": "Cardiff oyunlarında 1,10 gol beklentisi dikkat çekiyor.",
                               "gerekce_3": alternative})
        return _writer_response(text)

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    options = dict(api_key="", fallback_providers=[nvidia_provider("test", coupons=True)],
                   reason_history=lambda: [(_reason("C2").replace("1,10", "1,37"), "Maç 2")])
    if has_alternative:
        result = ai.generate_ai_coupon_variants(_quality_context([0.67] * 4), **options)
        assert result[0]["picks"][0]["ai_reason"] == alternative
        assert result[0]["picks"][0]["nvidia_reason_rank"] == 3
        assert "aynı kalıpla" in result[0]["picks"][0]["nvidia_first_issue"]
    else:
        with pytest.raises(ai.MatchAnalysisAIError, match="aynı kalıpla.*Otomatik tamamlama yapılmadı"):
            ai.generate_ai_coupon_variants(_quality_context([0.67] * 4), **options)
    assert len(prompts) == 5
    assert all("1,37" not in str(prompt) for prompt in prompts)


def test_same_mean_comparisons_in_mixed_coupon_are_not_distinct_even_when_paraphrased():
    # The second fixture's first (form) suggestion did not survive validation.
    # Its second draft shared the first fixture's evidence despite different wording.
    one = "Crystal Palace ve Bournemouth maçında beklenen toplam gol 3,22 olarak tahmin edilir ve bu rakam 2,5 sınırının üzerinde yer alır."
    two = "Hibernian – ST Mirren karşılaşmasında maç toplamı beklenen gol 3,29 ve bu sayı 2,5 üzerinde bir tahmin olarak değerlendirilebilir."
    other = "ST Mirren'ın son 5 maçının 4'ünde toplam en az 3 gol çıktı."
    options = [
        [(1, "A", ("a",))], [(1, "B", ("b",))],
        [(1, one, ai.reason_pattern(one, "Crystal Palace – Bournemouth"))],
        [(2, two, ai.reason_pattern(two, "Hibernian – ST Mirren"))],
    ]
    assert ai._distinct_reasons(options)[3] == (2, two)
    angles = {(2, 1): "goal_mean", (3, 2): "goal_mean", (3, 3): "form"}
    with pytest.raises(ValueError, match="aynı kalıpla"):
        ai._distinct_reasons(options, angles)
    options[3].append((3, other, ai.reason_pattern(other, "Hibernian – ST Mirren")))
    assert ai._distinct_reasons(options, angles)[3] == (3, other)


def test_prefer_distinct_verified_sources_across_both_coupons():
    options = [[(1, letter, (letter,))] for letter in "abcd"]
    options[2].append((2, "e", ("e",)))
    angles = {(0, 1): "goal_mean", (2, 1): "goal_mean", (2, 2): "goal_range"}
    assert ai._distinct_reasons(options, angles)[2] == (2, "e")
    options[2].pop()
    assert ai._distinct_reasons(options, angles)[2] == (1, "c")


def test_maximize_first_fields_without_trading_off_uniqueness():
    # Taking A immediately forces the other two off their first choices.
    options = [
        [(1, "a", ("a",)), (2, "b", ("b",))],
        [(1, "a", ("a",)), (2, "c", ("c",))],
        [(1, "c", ("c",)), (2, "d", ("d",))],
    ]
    assert ai._distinct_reasons(options) == {0: (2, "b"), 1: (1, "a"), 2: (1, "c")}


def test_first_percentage_schema_preserves_order_and_prevents_extra_totals():
    sentence = {"type": "string", "pattern": r"^[^.!?\r\n]+\.$"}
    facts = {"Hibernian galibiyeti": "%55,0", "ST Mirren galibiyeti": "%23,6"}
    schema = ai._first_reason_schema({"gerekce_1": {"İstatistik": facts}}, sentence)
    first = "Hibernian için %55,0, ST Mirren için %23,6 galibiyet ihtimali hesaplanıyor."
    assert re.fullmatch(schema["pattern"], first)
    assert not re.fullmatch(schema["pattern"], first[:-1] + ", toplam %78,6.")
    assert not re.fullmatch(schema["pattern"], "Hibernian için %23,6, ST Mirren için %55,0.")
    assert not re.fullmatch(schema["pattern"], first + " İkinci cümle.")
    assert ai._first_reason_schema({"İstatistik": {"Son maçlarda": "4/5"}}, sentence) == sentence


def test_first_draw_comparison_ends_at_winner_probability():
    facts = {"maçın berabere bitme olasılığı": "%25,5", "bir tarafın kazanma olasılığı": "%74,5"}
    sentence = {"type": "string", "pattern": r"^[^.!?\r\n]+\.$"}
    context = {"Maç": "AL Ittihad – Al Taawon", "gerekce_1": {"İstatistik": facts}}
    schema = ai._first_reason_schema(context, sentence)
    first = "AL Ittihad ile Al Taawon maçında beraberlik ihtimali %25,5, bir tarafın kazanma olasılığı ise %74,5"
    assert re.fullmatch(schema["pattern"], first + ".")
    assert not re.fullmatch(schema["pattern"], first + " olarak karşılanır.")
    assert not re.fullmatch(schema["pattern"], first.replace("bir tarafın", "bir " + "takım " * 40 + "tarafın") + ".")
    misplaced = first.replace(", bir", ", ise bir").replace("ise %", "%")
    assert not re.fullmatch(schema["pattern"], misplaced + ".")
    assert not re.fullmatch(schema["pattern"], first.replace("%25,5", "%74,5") + ".")
    assert not re.fullmatch(schema["pattern"], "Beraberlik ihtimali %25,5, bir tarafın kazanma şansı ise %74,5.")
    unsafe = ai._first_reason_schema(context | {"Maç": "Club (A) – B"}, sentence)
    assert "Club" not in unsafe["pattern"]


def test_first_scoring_comparison_must_name_the_market_before_the_percentages():
    facts = {"Felgueiras 1932 gol atma olasılığı": "%82,0", "Estrela gol atma olasılığı": "%74,5"}
    schema = ai._first_reason_schema({"İstatistik": facts}, {"type": "string", "pattern": r"^[^.!?\r\n]+\.$"})
    line = "Felgueiras 1932 için gol ihtimali %82,0, Estrela içinse %74,5."
    assert re.fullmatch(schema["pattern"], "Karşılıklı gol beklentisinde " + line)
    assert not re.fullmatch(schema["pattern"], line)


def test_complete_series_first_draft_requires_correct_genitive():
    facts = {"Olay": "Al-Fayha maçlarında toplam en az 2 gol",
             "İncelenen son maç sayısı": "5", "Olayın görüldüğü maç sayısı": "5"}
    sentence = {"type": "string", "pattern": r"^[^.!?\r\n]+\.$"}
    schema = ai._first_reason_schema({"gerekce_1": {"İstatistik": facts}}, sentence)
    line = "Al-Fayha'nın son 5 maçının tamamında toplam en az 2 gol oldu."
    assert re.fullmatch(schema["pattern"], line)
    assert not re.fullmatch(schema["pattern"], line.replace("maçının tamamında", "maçında her birinde"))
    facts["Olayın görüldüğü maç sayısı"] = "4"
    assert ai._first_reason_schema({"İstatistik": facts}, sentence) == sentence
    facts["Olay"] = "Al-Fayha berabere kalmadı"
    partial = ai._first_reason_schema({"İstatistik": facts}, sentence)
    line = "Al-Fayha'nın oynadığı son 5 maçın 4’ünde bir kazanan çıktı."
    assert re.fullmatch(partial["pattern"], line)
    assert not re.fullmatch(partial["pattern"], line.replace("4’ünde", "dörtünde"))
    assert not re.fullmatch(partial["pattern"], line.replace("4’ünde", "3’ünde"))
    assert not re.fullmatch(partial["pattern"], line.replace("bir kazanan çıktı", "beraber kalmadı"))
    facts["Olayın görüldüğü maç sayısı"] = "5"
    complete = ai._first_reason_schema({"İstatistik": facts}, sentence)
    line = "Al-Fayha'nın son 5 maçının tamamında bir kazanan çıktı."
    assert re.fullmatch(complete["pattern"], line)
    assert not re.fullmatch(complete["pattern"], line[:-1] + " ve beraberlik olmadı.")


def test_streak_can_be_avoided_only_with_alternative_evidence():
    prior = [("takımadı", "son", "sayı", "maçının", "tamamında", "yenilmedi")]
    pick = {"settlement": {"kind": "double_chance", "outcome": "1X"}}
    form = {"Son maçlarda Millwall yenilmedi": "5/5"}
    data = {"Millwall galibiyeti": "%44,8", "beraberlik": "%25,5"}
    assert ai._fresh_evidence(pick, form, prior) == form
    assert ai._fresh_evidence(pick, form | data, []) == form | data
    assert ai._fresh_evidence(pick, form | data, prior) == data


def test_previous_patterns_change_the_request_without_disclosing_past_reasons():
    prior = [("sayı", "olasılıkla", "özel"), ("takımadı", "galibiyeti", "sayı", "ve", "beraberlik", "sayı")]
    brief = {"gerekce_1": {"İstatistik": {"toplam en fazla 3 gol": "%71,0"}}}
    ai._vary_repeated_brief(brief, prior)
    pattern = ai._first_reason_schema(brief, {"pattern": "unused"})["pattern"]
    assert re.fullmatch(pattern, "AL Ittihad ile Al Taawon maçında toplam en fazla 3 gol olasılığı %71,0.")
    assert not re.fullmatch(pattern, "%71,0 olasılıkla toplam en fazla 3 gol bekleniyor.")
    assert "özel" not in str(brief)
    brief = {"İstatistik": {"beraberlik": "%23,6", "Felgueiras 1932 galibiyeti": "%45,7"}, "Soru": ""}
    ai._vary_repeated_brief(brief, prior)
    assert "ise" in brief["Soru"]
    pattern = ai._first_reason_schema(brief, {"pattern": "unused"})["pattern"]
    assert "puan alabileceği" not in brief["Soru"]
    assert re.fullmatch(pattern, "Felgueiras 1932 için beraberlik ihtimali %23,6, galibiyet şansı ise %45,7.")


def test_goal_range_first_draft_leads_with_the_exact_probability():
    schema = ai._first_reason_schema(
        {"gerekce_1": {"İstatistik": {"toplam en az 2 gol": "%77,6"}}},
        {"type": "string", "pattern": r"^[^.!?\r\n]+\.$"},
    )
    line = "%77,6 olasılıkla Estoril ile Alverca maçında toplam en az 2 gol bekleniyor."
    assert re.fullmatch(schema["pattern"], line)
    assert not re.fullmatch(schema["pattern"], line.replace("%77,6", "%78,6"))
    assert not re.fullmatch(schema["pattern"], "Model, " + line)
    assert not ai.repeated_pattern(ai.reason_pattern(line, "Estoril – Alverca"), [
        ai.reason_pattern("Model, Fulham – Arsenal maçında toplam en az 2 gol olma olasılığını %80,9 olarak sunar.",
                          "Fulham – Arsenal")
    ])


def test_replay_mixed_totals_uses_third_fact_if_form_fails(monkeypatch):
    context = _quality_context([0.624, 0.671, 0.639, 0.624])
    fixtures = ("Crystal Palace – Bournemouth", "Hibernian – ST Mirren")
    for i in (0, 2):
        match = context["matches"][i]
        match["match"] = fixtures[i // 2]
        club = "Crystal Palace" if not i else "ST Mirren"
        match["markets"][0].update(
            market="2,5 gol üst",
            settlement={"kind": "total_goals", "outcome": "üst", "line": 2.5},
            evidence={"Maç toplamı beklenen gol": "3,22" if not i else "3,29",
                      "seçimin gerçekleşme olasılığı": "%62,4" if not i else "%63,9",
                      f"Son maçlarda {club} maçlarında toplam en az 3 gol oldu": "4/5"},
        )
    mean = "Crystal Palace ile Bournemouth için toplam gol beklentisi 3,22 ile 2,5 sınırının üzerinde."
    distribution = "Model, Hibernian ile ST Mirren maçında toplam en az 3 gol çıkmasına %63,9 şans veriyor."
    calls = []

    def respond(prompt, **kwargs):
        calls.append(prompt)
        if "Maç" not in prompt:
            return json.dumps(_response())
        if prompt["Maç"] == fixtures[0]:
            assert "toplam en az 3 gol" in prompt["gerekce_1"]["İstatistik"]
            assert "Maç toplamı beklenen gol" in prompt["gerekce_3"]["İstatistik"]
            return _writer_response(mean)
        if prompt["Maç"] == fixtures[1]:
            return json.dumps({"gerekce_1": "Veri yok.",
                               "gerekce_2": "Hibernian – ST Mirren için öngörülen 3,29 gol, 2,5 eşiğini aşıyor.",
                               "gerekce_3": distribution})
        return _writer_response(_reason("C" + prompt["Maç"].split()[-1]))

    monkeypatch.setattr(ai, "generate_match_analysis", respond)
    _, mixed = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(calls) == 5
    # The mock returned a mean even for the probability question. Only its
    # third field corresponds to that data, so never count it as a first.
    assert [(p["nvidia_reason_rank"], p["ai_reason"]) for p in mixed["picks"]] == [(3, mean), (3, distribution)]
    assert "karakter" in mixed["picks"][1]["nvidia_first_issue"]
    assert "Gol aralığı" in mixed["picks"][0]["nvidia_first_issue"]
    assert not any(p["nvidia_first_valid"] for p in mixed["picks"])
    assert all(len(p["nvidia_skipped"]) == 2 for p in mixed["picks"])
    assert "Geçerliydi" in mixed["picks"][1]["nvidia_skipped"][1]


def test_first_reply_can_use_an_earlier_alternative_to_resolve_a_later_collision():
    # The first available A would block one of the other picks. No new
    # writing requests or locally generated sentences are needed.
    options = [
        [(1, "A", ("a",)), (2, "B", ("b",))],
        [(1, "A2", ("a",)), (2, "C", ("c",))],
        [(1, "C2", ("c",)), (2, "A3", ("a",))],
    ]
    assert ai._distinct_reasons(options) == {0: (2, "B"), 1: (1, "A2"), 2: (1, "C2")}
    with pytest.raises(ValueError, match="aynı kalıpla"):
        ai._distinct_reasons([options[1], options[2], options[1]])


@pytest.mark.parametrize("bad", [
    "invalid-json",
    '{"coupons":[]}',
    json.dumps(_response(balanced=("C1",))),
    json.dumps(_response()).replace('"selections"', '"evidence_id"'),
    json.dumps(_response(mixed=("C2", "C3", "C4"))),
    json.dumps(_response(balanced=("C1", "C3"), mixed=("C2", "C4"))),  # Inverted pair.
    json.dumps(_response(balanced=("C2", "C1"))),  # Same fixture within balanced.
    json.dumps(_response(mixed=("C1", "C4"))),  # Repeated across coupons.
    json.dumps(_response(mixed=("C1", "C999"))),
])
def test_incomplete_nvidia_pair_never_enters_automatic_pool(monkeypatch, bad):
    prompts = []

    def incomplete(context, **kwargs):
        prompts.append(context)
        return bad

    monkeypatch.setattr(ai, "generate_match_analysis", incomplete)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı"):
        ai.check_nvidia_coupons(nvidia_provider("test", coupons=True))
    assert len(prompts) == 1
    assert "correction" not in prompts[0] and prompts[0]["valid_pairs"]
    assert prompts[0]["requested_legs"] == 2


@pytest.fixture
def isolated_writer(monkeypatch):
    def write(ctx, provider):
        assert provider["name"] == "NVIDIA NIM" and "İddaa" not in str(ctx)
        return [_reason("C" + ctx["Maç"].split()[-1])]
    monkeypatch.setattr(ai, "_write_nvidia_reason", write)


def _quality_context(probabilities):
    return {"requested_legs": 2, "minimum_odds": 1.40, "matches": [
        {"match_id": i, "match": f"Maç {i}", "commentary": "Eski yorum", "markets": [{
            "candidate_id": str(i), "market": "Wrexham 1,5 gol alt" if i == 1 else "1X",
            "probability": p, "iddaa_odds": 1.65, "profiles": ["medium", "low"],
            "evidence": {"ev sahibinin beklenen golü": "1,10"},
        }]} for i, p in enumerate(probabilities, 1)
    ]}


@pytest.mark.parametrize("primary", ["", "google"])
def test_nvidia_excludes_marginal_picks_on_first_response_and_fallback(isolated_writer, monkeypatch, primary):
    context = _quality_context([0.503, 0.60, 0.74, 0.68, 0.66, 0.59999])
    prompts = []

    def generate(prompt, **kwargs):
        if kwargs["api_key"] == "google":
            raise ai.MatchAnalysisAIError("offline")
        prompts.append(prompt)
        assert [m["maç"] for m in prompt["maçlar"]] == ["Maç 2", "Maç 3", "Maç 4", "Maç 5"]
        assert "correction" not in prompt
        assert "Eski yorum" not in str(prompt)
        assert "valid_pairs" in kwargs["instructions_override"]
        for match in prompt["maçlar"]:
            for opt in match["seçenekler"]:
                assert opt["veriler"] == {"ev sahibinin beklenen golü": "1,10"}
                assert "evidence" not in opt and "reason" not in opt
        assert "evidence_id" not in kwargs["instructions_override"]
        assert "balanced=C3,C5|mixed=C2,C4" in prompt["valid_pairs"]
        return json.dumps(_response(balanced=("C3", "C5"), mixed=("C2", "C4")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key=primary, fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 1
    assert [p["probability"] for c in result for p in c["picks"]] == [0.74, 0.66, 0.60, 0.68]


def test_nvidia_never_lowers_floor_to_fill_missing_slot(monkeypatch):
    monkeypatch.setattr(ai, "generate_match_analysis", lambda *a, **kw: pytest.fail("no eligible pair"))
    with pytest.raises(ai.MatchAnalysisAIError, match="%60.*Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(
            _quality_context([0.503, 0.60, 0.64, 0.79]), api_key="",
            fallback_providers=[nvidia_provider("test", coupons=True)],
        )


@pytest.mark.parametrize("probabilities", [
    [0.652097, 0.6616696, 0.7442107, 0.7251815],  # Saved pair 79/80.
    [0.60, 0.90, 0.74, 0.74],  # Higher mean, lower product.
    [0.61, 0.61, 0.61001, 0.61],  # Same rounded product on the cards.
])
def test_nvidia_excludes_inverted_pair_from_first_prompt(isolated_writer, monkeypatch, probabilities):
    context = _quality_context(probabilities)
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        assert "correction" not in prompt
        assert "balanced=C1,C2|mixed=C3,C4" not in prompt["valid_pairs"]
        assert "balanced=C3,C4|mixed=C1,C2" in prompt["valid_pairs"]
        return json.dumps(_response(("C3", "C4"), ("C1", "C2")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 1
    assert [[p["match_id"] for p in c["picks"]] for c in result] == [[3, 4], [1, 2]]
    assert all(p["ai_reason"] == _reason(f"C{p['match_id']}") for c in result for p in c["picks"])


def test_equal_probability_and_only_low_profile_markets_are_allowed(isolated_writer, monkeypatch):
    context = _quality_context([0.80] * 4)
    for match in context["matches"]:
        match["markets"][0]["profiles"] = ["low"]

    def generate(prompt, **kwargs):
        assert "correction" not in prompt
        return json.dumps(_response())

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    balanced, mixed = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert [p["match_id"] for p in balanced["picks"]] == [2, 4]
    assert [p["match_id"] for p in mixed["picks"]] == [1, 3]


def test_nvidia_first_prompt_checks_odds_without_inverting_probability(isolated_writer, monkeypatch):
    # Reproduce coupons 81/82. Swapping entire groups would invert probability.
    context = _quality_context([0.6803, 0.6643, 0.6364, 0.615])
    for match, price in zip(context["matches"], [1.57, 1.65, 1.49, 1.51]):
        match["markets"][0]["iddaa_odds"] = price
    prompts = []

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        assert "correction" not in prompt
        assert "değerlerini çarp" not in kwargs["instructions_override"]
        assert "balanced=C1,C3|mixed=C2,C4" in prompt["valid_pairs"]
        assert "balanced=C1,C2|mixed=C3,C4" not in prompt["valid_pairs"]
        return json.dumps(_response(("C1", "C3"), ("C2", "C4")))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    result = ai.generate_ai_coupon_variants(
        context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
    )
    assert len(prompts) == 1
    assert [[p["match_id"] for p in c["picks"]] for c in result] == [[1, 3], [2, 4]]
    assert all(p["ai_reason"] == _reason(f"C{p['match_id']}") for c in result for p in c["picks"])


def test_nvidia_rejects_excessive_odds_even_if_display_totals_round_equal(isolated_writer, monkeypatch):
    context = _quality_context([0.68, 0.67, 0.63, 0.62])
    for match, price in zip(context["matches"], [1.50, 1.50, 1.49, 1.51]):
        match["markets"][0]["iddaa_odds"] = price
    def force_inverted(prompt, **kwargs):
        inverted = _response(("C1", "C2"), ("C3", "C4"))
        assert inverted["selections"] not in prompt["valid_pairs"]
        return json.dumps(inverted)

    monkeypatch.setattr(ai, "generate_match_analysis", force_inverted)
    with pytest.raises(ai.MatchAnalysisAIError, match="geçerli satır.*Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(
            context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
        )


def test_first_prompt_choices_do_not_fill_missing_model_picks(monkeypatch):
    prompts = []

    def incomplete(prompt, **kwargs):
        prompts.append(prompt)
        return json.dumps(_response(mixed=("C1",)))

    monkeypatch.setattr(ai, "generate_match_analysis", incomplete)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(
            _quality_context([0.71, 0.61, 0.70, 0.68, 0.74]), api_key="",
            fallback_providers=[nvidia_provider("test", coupons=True)],
        )
    assert len(prompts) == 1 and len(prompts[0]["valid_pairs"]) > 1


@pytest.mark.parametrize("legs,fixtures", [(2, 50), (10, 10), (10, 13), (10, 40)])
def test_large_pool_keeps_reproducible_first_prompt_options(legs, fixtures):
    allowed = {
        f"C{i}": {"match_id": i // 2, "probability": 0.65, "market": str(i), "iddaa_odds": 1.57}
        for i in range(2 * fixtures)
    }
    pairs = ai._nvidia_pairs(allowed, legs)
    assert pairs and pairs == ai._nvidia_pairs(allowed, legs)
    for pair in pairs:
        assert len(set(pair["balanced"] + pair["mixed"])) == 2 * legs
        for refs in pair.values():
            assert len({allowed[k]["match_id"] for k in refs}) == legs


def test_no_compatible_pair_does_not_send_a_request(monkeypatch):
    context = _quality_context([0.75, 0.69, 0.64, 0.61])
    for match in context["matches"]:
        match["markets"][0]["iddaa_odds"] = 3 * match["markets"][0]["probability"]
    monkeypatch.setattr(ai, "generate_match_analysis", lambda *a, **kw: pytest.fail("No valid options"))
    with pytest.raises(ai.MatchAnalysisAIError, match="çifti bulunamadı"):
        ai.generate_ai_coupon_variants(
            context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)]
        )


def test_match_requests_keep_their_original_provider_settings():
    assert nvidia_provider("test")["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


@pytest.mark.parametrize("failure", ["same_template", "other_fixture"])
def test_template_and_other_fixture_fail_without_retry_or_fill(monkeypatch, failure):
    context = _quality_context([0.67] * 4)
    names = ["Swansea", "Cardiff", "Norwich", "Stoke"]
    for match, name in zip(context["matches"], names):
        match["match"] = f"{name} – Rakip {name}"
    calls = []

    def generate(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps(_response())

    def write(ctx, provider):
        team = ctx["Maç"].split()[0]
        if failure == "other_fixture" and team == "Cardiff":
            return ["Cardiff için 1,10 gol beklenirken Stoke savunması zorlanıyor."]
        return [f"{team} için 1,10 gol beklentisi bu maçtaki tercihi destekliyor."]

    monkeypatch.setattr(ai, "_write_nvidia_reason", write)
    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı") as error:
        ai.generate_ai_coupon_variants(context, api_key="", fallback_providers=[nvidia_provider("test", coupons=True)])
    assert ("aynı kalıpla" if failure == "same_template" else "başka bir maçtan") in str(error.value)
    assert len(calls) == 1

@pytest.mark.parametrize("bad", ["", "The home team should score 1.10 goals in this match.", "Uydurma 7,20 beklenen gol var."])
def test_invalid_isolated_reason_stops_whole_pair(monkeypatch, bad):
    prompts = []
    def generate(prompt, **kwargs):
        prompts.append(prompt)
        if "Maç" not in prompt:
            return json.dumps(_response())
        if prompt["Maç"] == "Maç 1":
            return _writer_response(bad)
        return _writer_response(_reason("C" + prompt["Maç"].split()[-1]))

    monkeypatch.setattr(ai, "generate_match_analysis", generate)
    with pytest.raises(ai.MatchAnalysisAIError, match="Otomatik tamamlama yapılmadı"):
        ai.generate_ai_coupon_variants(_quality_context([0.65] * 4), api_key="",
                                       fallback_providers=[nvidia_provider("test", coupons=True)])
    assert len(prompts) == 5 and len({p["Maç"] for p in prompts[1:]}) == 4


def test_goal_range_after_both_percentage_positions():
    import re
    brief = {"Maç": "West Brom – Stoke City", "İstatistik": {"toplam en fazla 2 gol": "%64,2"}}
    ai._vary_repeated_brief(brief, [("sayı", "olasılıkla"), ("toplam", "gol", "sayı")])
    pattern = ai._first_reason_schema(brief, {"pattern": "unused"})["pattern"]
    assert re.fullmatch(pattern, "Model West Brom ile Stoke City maçında toplam gol sayısının en fazla 2 olmasına %64,2 ihtimal veriyor.")


def test_1x_subject_and_comparison_grammar():
    import re
    for facts, good, bad in [
        ({"West Brom galibiyeti": "%42,6", "beraberlik": "%28,9"},
         "West Brom için kazanma şansı %42,6, beraberlik ihtimali ise %28,9.",
         "West Brom için kazanma şansı %42,6 ise beraberlik ihtimali %28,9."),
        ({"Wrexham yenilmeme olasılığı": "%69,7"},
         "Wrexham için bu maçtan yenilmeden ayrılma olasılığı %69,7.",
         "Wrexham bu maçtan yenilmeden ayrılma olasılığı %69,7."),
    ]:
        pattern = ai._first_reason_schema({"İstatistik": facts}, {"pattern": "unused"})["pattern"]
        assert re.fullmatch(pattern, good)
        assert not re.fullmatch(pattern, bad)


def test_saved_market_history_changes_primary_sentence_structure():
    cases = [
        ({"Derby galibiyeti": "%45,0", "Blackburn galibiyeti": "%30,0"},
         "Galibiyet olasılığı Derby için %45,0, Blackburn için %30,0.",
         "Model Derby galibiyetine %45,0, Blackburn galibiyetine %30,0 şans veriyor."),
        ({"toplam en az 2 gol": "%75,0"},
         "Derby ile Blackburn maçında model %75,0 olasılıkla toplam en az 2 gol bekliyor.",
         "Derby ile Blackburn maçının toplam en az 2 gol ile bitme ihtimali %75,0."),
        ({"Blackburn için en fazla 1 gol atma olasılığı": "%75,0"},
         "Blackburn için en fazla 1 gol atma olasılığı %75,0.",
         "Model Blackburn için en fazla 1 gol atma ihtimalini %75,0 olarak hesaplıyor."),
    ]
    match = "Derby – Blackburn"
    for facts, old, new in cases:
        history = [ai.reason_pattern(old, match)]
        brief = {"Maç": match, "İstatistik": facts}
        ai._vary_repeated_brief(brief, history)
        schema = ai._first_reason_schema(brief, {"pattern": "unused"})
        assert re.fullmatch(schema["pattern"], new)
        assert not ai.repeated_pattern(ai.reason_pattern(new, match), history)


def test_history_guided_mean_is_bound_to_correct_team():
    brief = {"Maç": "Derby – Blackburn", "İstatistik": {
        "Blackburn beklenen gol": "1,12", "gol beklentisi ve pazar sınırı": "1,12 < 1,5"}}
    ai._vary_repeated_brief(brief, [("beklenen", "gol")])
    pattern = ai._first_reason_schema(brief, {"pattern": "unused"})["pattern"]
    good = "Blackburn için hesaplanan gol beklentisi 1,12 ile 1,5 gol sınırının altında kalıyor."
    assert re.fullmatch(pattern, good)
    assert not re.fullmatch(pattern, good.replace("Blackburn", "Derby"))


def test_score_alternative_is_not_a_score_probability():
    c = {"match": "Derby – Blackburn", "market": "3,5 gol alt",
         "settlement": {"kind": "total_goals", "outcome": "alt", "line": 3.5}}
    facts = {"seçimi destekleyen en olası skor": "1-1", "seçimin gerçekleşme olasılığı": "%75,0"}
    ctx = {"gerekce_3": {}}
    sources = [{}, {}, {}]
    ai._score_alternative(ctx, sources, facts, c, [("gol",)])
    assert sources[2] == facts
    good = "Derby ile Blackburn maçında 3,5 gol altı olasılığı %75,0 ve bu aralığa uyan örnek skor 1-1."
    assert ai.checked_coupon_reason(good, c, facts) == good
    with pytest.raises(ValueError):
        ai.checked_coupon_reason("Derby ile Blackburn maçında %75,0 olasılıkla 1-1 örnek skor ve 3,5 gol altı bekleniyor.", c, facts)
