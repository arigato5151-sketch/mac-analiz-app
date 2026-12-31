from datetime import date

from app.components import data
from db.db_client import DatabaseError


def test_reason_history_includes_pending_fixtures_in_save_order(monkeypatch):
    class Db:
        def select(self, table, **kwargs):
            assert table == "ai_coupon_selections"
            assert kwargs["limit"] == 100 and kwargs["order"] == "id.desc"
            assert kwargs["filters"] == {"ai_reason": "not.is.null"}
            return [{"ai_reason": "Yeni", "matches": {"home_team_id": 2, "away_team_id": 1}},
                    {"ai_reason": "Eski", "matches": None}]

    monkeypatch.setattr(data, "get_db", Db)
    assert data.load_recent_coupon_reasons({1: "A", 2: "B"}) == [("Yeni", "B – A"), ("Eski", "")]


def test_saved_odds_are_per_coupon_and_never_use_future_prices():
    runs = [
        {"id": i, "created_at": f"2026-12-27T{h}:00:00+03:00"}
        for i, h in enumerate((12, 13, 14), 1)
    ]
    selections = [{"id": i, "coupon_id": i, "match_id": 42} for i in (1, 2, 3)]

    class Db:
        def select_all(self, table, **kwargs):
            assert table == "odds_quote_history"
            filters = kwargs["filters"]
            if "id" in filters:
                assert filters["id"] == "in.(2,3)"
                return [{"id": 2}, {"id": 3}]
            assert filters["bookmaker"] == "eq.iddaa.com"
            assert kwargs["order"] == "captured_at.desc,id.desc"
            return [
                {"id": i, "match_id": 42, "captured_at": f"2026-12-27T{h}:00:00Z"}
                for i, h in [(3, 11), (2, 10), (1, 10)]
            ]

    assert data._coupon_quotes_at_creation(Db(), runs, selections) == {2: {"id": 2}, 3: {"id": 3}}

    class Unavailable:
        def select_all(self, *args, **kwargs):
            raise DatabaseError("unavailable")

    assert data._coupon_quotes_at_creation(Unavailable(), runs, selections) == {}


def test_successful_save_invalidates_cards_history_and_exclusions(monkeypatch):
    cleared = []

    class Db:
        def select_all(self, *args, **kwargs):
            return []

        def rpc(self, name, params):
            assert name == "create_ai_coupon_runs"
            return [{"coupon_id": 1}, {"coupon_id": 2}]

    monkeypatch.setattr(data, "get_authenticated_db", Db)
    for loader in [data.load_ai_coupon_runs, data.load_ai_coupon_history, data.load_ai_coupon_market_keys]:
        monkeypatch.setattr(loader, "clear", lambda item=loader: cleared.append(item))

    data.submit_ai_coupon_runs(
        request_id="test", session_id="test", coupon_date=date(2026, 12, 27),
        ai_model="Google Gemini: gemini-3.8-flash", coupons=[],
    )
    assert len(set(cleared)) == 3


def test_retry_reuses_request_and_shows_confirmation_after_rerun(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app import main, ai_match_analysis

    calls, requests, saved = [], [], []
    monkeypatch.setattr(main, "is_coupon_generator_authorized", lambda: True)
    monkeypatch.setattr(main, "get_optional_setting", lambda name: "test")
    monkeypatch.setattr(main, "_cached_analysis_for_match", lambda record, row: record)
    monkeypatch.setattr(main, "_model_markets", lambda *args: {"1X": 0.61, "2,5 gol üst": 0.57})
    monkeypatch.setattr(main, "load_ai_coupon_learning_summary", lambda: [])
    monkeypatch.setattr(main, "load_ai_coupon_runs", lambda day: saved)
    monkeypatch.setattr(main, "load_ai_coupon_market_keys", lambda ids: [])

    def generate(context, **kwargs):
        calls.append(context)
        return '{"coupons":[{"variant":"balanced","picks":[{"candidate_id":"C1","reason":"test"}]}]}'

    def submit(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            raise DatabaseError("timeout")
        for coupon in kwargs["coupons"]:
            saved.append({
                "variant": coupon["variant"], "created_at": "2026-12-27T10:00:00Z",
                "status": "pending", "selections": [
                    dict(p, model_probability=p["probability"], ai_reason=p["reason"])
                    for p in coupon["picks"]
                ],
            })

    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", generate)
    monkeypatch.setattr(main, "submit_ai_coupon_runs", submit)
    app = AppTest.from_string("""
from datetime import date
import pandas as pd
from app.main import render_auto_coupon
matches = [dict(id=i, home_team_id=i, away_team_id=i+2, status="scheduled",
                match_date="2099-01-01T15:00:00Z") for i in [1,2]]
analyses = [dict(match_id=i, ai_analysis="test", forecast={"score_matrix":[]}) for i in [1,2]]
teams = pd.DataFrame([dict(id=i, name=f"Takım {i}") for i in range(1,5)])
render_auto_coupon(matches, analyses, teams, date(2099,1,1))
""").run()
    assert not app.exception and not app.button[0].disabled
    app.button[0].click().run()
    assert "timeout" in app.error[0].value and not app.success
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(calls) == 1 and len(requests) == 2 and requests[0] == requests[1]
    assert len(saved) == 2 and all(len(row["selections"]) == 2 for row in saved)
    assert "kaydedildi" in app.success[0].value
    app.run()
    assert not app.success and len(requests) == 2


def test_price_filter_sends_only_matching_prices_to_provider(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app import main, ai_match_analysis

    calls = []
    monkeypatch.setattr(main, "is_coupon_generator_authorized", lambda: True)
    monkeypatch.setattr(main, "get_optional_setting", lambda name: "test")
    monkeypatch.setattr(main, "_cached_analysis_for_match", lambda record, row: record)
    monkeypatch.setattr(main, "_model_markets", lambda *args: {
        "1X": 0.61, "2,5 gol üst": 0.57, "3,5 gol üst": 0.55,
    })
    monkeypatch.setattr(main, "coupon_selection_odds", lambda quote, rule:
                        None if rule.get("line") == 3.5 else quote["price"])
    monkeypatch.setattr(main, "load_ai_coupon_learning_summary", lambda: [])
    monkeypatch.setattr(main, "load_ai_coupon_runs", lambda day: [])
    monkeypatch.setattr(main, "load_ai_coupon_market_keys", lambda ids: [])

    def generate(context, **kwargs):
        calls.append(context)
        return '{"coupons":[]}'

    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", generate)
    monkeypatch.setattr(main, "submit_ai_coupon_runs", lambda **kwargs: [])
    app = AppTest.from_string("""
from datetime import date
import pandas as pd
from app.main import render_auto_coupon
matches = [dict(id=i, home_team_id=i, away_team_id=i+2, status="scheduled",
                match_date="2099-01-01T15:00:00Z") for i in [1,2]]
analyses = [dict(match_id=i, ai_analysis="test", forecast={"score_matrix":[]}) for i in [1,2]]
quotes = [dict(match_id=i, price=1.5+i, captured_at="2099-01-01T10:00:00Z") for i in [1,2]]
render_auto_coupon(matches, analyses, pd.DataFrame(), date(2099,1,1), quotes)
""").run()
    app.checkbox[0].check().run()
    assert app.number_input[1].value == 1.40
    app.number_input[1].set_value(3.0).run()
    assert app.button[0].disabled and not calls
    assert "3.00" in app.warning[0].value
    app.number_input[1].set_value(2.50).run()
    assert not app.button[0].disabled
    app.button[0].click().run()
    assert not app.error and not app.exception and len(calls) == 1
    assert calls[0]["minimum_odds"] == 2.50
    for match in calls[0]["matches"]:
        assert match["odds_captured_at"] == "2099-01-01T10:00:00Z"
        options = match["available_ai_and_model_selections"]
        assert {o["market"] for o in options} == {"1X", "2,5 gol üst"}
        assert all(o["iddaa_odds"] == 1.5 + match["match_id"] for o in options)


def test_nvidia_only_never_reuses_another_providers_pending_coupon(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from app import main, ai_match_analysis
    from config.nvidia import NVIDIA_MODEL

    calls, submissions = [], []
    monkeypatch.setattr(main, "is_coupon_generator_authorized", lambda: True)
    monkeypatch.setattr(main, "get_optional_setting", lambda name: name)
    monkeypatch.setattr(main, "_cached_analysis_for_match", lambda record, row: record)
    monkeypatch.setattr(main, "_model_markets", lambda *args: {"1X": 0.61, "2,5 gol üst": 0.60})
    monkeypatch.setattr(main, "coupon_selection_odds", lambda quote, rule: 1.65)
    monkeypatch.setattr(main, "load_ai_coupon_learning_summary", lambda: [])
    monkeypatch.setattr(main, "load_ai_coupon_runs", lambda day: [])
    monkeypatch.setattr(main, "load_ai_coupon_market_keys", lambda ids: [])

    def generate(context, **kwargs):
        calls.append(kwargs["api_key"])
        assert context["minimum_odds"] == 1.40
        if kwargs["api_key"] == "NVIDIA_API_KEY" and calls.count("NVIDIA_API_KEY") == 1:
            raise ai_match_analysis.MatchAnalysisAIError("NVIDIA offline")
        if kwargs["api_key"] == "NVIDIA_API_KEY":
            return '{"selections":"balanced=C1,C3|mixed=C2,C4"}'
        return '{"coupons":[{"variant":"balanced","picks":[{"candidate_id":"C1","reason":"ok"}]}]}'

    def write(ctx, provider):
        home = ctx["Maç"].split(" – ")[0]
        if home + " yenilmeme olasılığı" in ctx.get("gerekce_1", ctx)["İstatistik"]:
            return [f"{home} için bu maçta yenilmeme olasılığı %80,0."]
        side = 0 if "1" in home else 1
        if "2,5" in ctx["Seçim"]:
            facts = ctx["gerekce_1"]["İstatistik"]
            if "toplam en az 3 gol" in facts:
                return [f"{home} maçında toplam en az 3 gol çıkma olasılığı {facts['toplam en az 3 gol']} olarak hesaplandı."]
            side += 2
        texts = [
            'Takım 1 için galibiyet olasılığı %50,0, beraberlik olasılığı ise %30,0.',
            'Beraberliğe verilen %30,0 paya Takım 2 galibiyetinin %50,0 olasılığı da ekleniyor.',
            'Takım 1 için 2-1 skor senaryosu toplam golün 2,5 üstünde kalmasını destekliyor.',
            'Takım 2 sahasında 2-1 galip gelirse en az 3 gol şartı karşılanır.',
        ]
        return [texts[side]]

    monkeypatch.setattr(main, "load_recent_coupon_reasons", lambda teams: [])
    monkeypatch.setattr(ai_match_analysis, "_write_nvidia_reason", write)

    def save(**kwargs):
        submissions.append(kwargs)
        if len(submissions) == 1:
            raise DatabaseError("timeout")

    monkeypatch.setattr(ai_match_analysis, "generate_match_analysis", generate)
    monkeypatch.setattr(main, "submit_ai_coupon_runs", save)
    app = AppTest.from_string("""
from datetime import date
import pandas as pd
from app.main import render_auto_coupon
matches = [dict(id=i, home_team_id=i, away_team_id=i+2, status="scheduled",
                match_date="2099-01-01T15:00:00Z") for i in [1,2]]
analyses = [dict(match_id=i, ai_analysis="test", forecast={"score_matrix":[[0.2,0.2],[0.2,0.1],[0.1,0.2]]}) for i in [1,2]]
teams = pd.DataFrame([dict(id=i, name=f"Takım {i}") for i in range(1,5)])
render_auto_coupon(matches, analyses, teams, date(2099,1,1))
""").run()
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert "timeout" in app.error[0].value
    app.checkbox[1].check().run()
    app.button[0].click().run()
    assert "NVIDIA offline" in app.error[0].value and len(submissions) == 1
    app.button[0].click().run()
    assert not app.exception and not app.error and app.success, [e.value for e in app.error]
    assert calls == ["GOOGLE_API_KEY", "NVIDIA_API_KEY", "NVIDIA_API_KEY"]
    assert any("ilk seçim yanıtı doğrulandı" in caption.value for caption in app.caption)
    assert any("4 seçimde birinci, 0 seçimde ikinci, 0 seçimde üçüncü" in caption.value for caption in app.caption)
    assert any("4/4" in caption.value for caption in app.caption)
    assert all("nvidia_skipped" not in p and "nvidia_first_valid" not in p
               for coupon in submissions[1]["coupons"] for p in coupon["picks"])
    assert "nvidia_reason_rank" not in submissions[1]["coupons"][0]["picks"][0]
    assert submissions[1]["coupons"][0]["picks"][0]["reason"] == (
        "Takım 1 için galibiyet olasılığı %50,0, beraberlik olasılığı ise %30,0."
    )
    assert submissions[1]["ai_model"] == f"NVIDIA NIM: {NVIDIA_MODEL}"
    assert submissions[0]["request_id"] != submissions[1]["request_id"]

    monkeypatch.setattr(main, "_model_markets", lambda *args: {"1X": 0.61, "2,5 gol üst": 0.503})
    app.run()
    assert not app.exception and app.button[0].disabled
    assert any("NVIDIA koşullarını" in warning.value for warning in app.warning)
    assert len(submissions) == 2
