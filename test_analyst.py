"""Тести: синтетичні дані з відомою «правдою» + перевірка на реальному датасеті + захист від вигаданих LLM чисел."""
import numpy as np
import pandas as pd
import pytest

import analyst as A


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(7)
    days = pd.date_range("2024-01-01", periods=60)
    rows = []
    for d in days:
        n = 100 if d < pd.Timestamp("2024-02-15") else 100
        for i in range(n):
            country = rng.choice(["UA", "PL", "DE"], p=[0.5, 0.3, 0.2])
            amt = 10 + rng.normal(0, 1)
            # «правда»: з 15.02 у PL середній чек падає вдвічі
            if country == "PL" and d >= pd.Timestamp("2024-02-15"):
                amt *= 0.5
            rows.append((d, country, rng.choice(["ios", "android"]), amt))
    return pd.DataFrame(rows, columns=["dt", "country", "platform", "amount"])


def test_explain_finds_planted_segment(synth):
    r = A.explain_metric_drop(synth, "amount", ("2024-02-01", "2024-02-14"), ("2024-02-15", "2024-02-28"), "sum", "dt", ["country", "platform"], llm=A.LLM())
    f = r["facts"]
    assert f["delta"] < 0
    top = f["key_drivers"][0]
    assert (top["dimension"], top["segment"]) == ("country", "PL")
    # без зміни кількості замовлень зміна має пояснюватись середнім чеком, а не обсягом
    d = f["decomposition"]
    assert abs(d["price_effect"]) > 10 * abs(d["volume_effect"])
    # контроль чисел: ефекти в сумі дорівнюють зміні
    assert d["volume_effect"] + d["price_effect"] == pytest.approx(f["delta"], abs=0.05)


def test_explain_matches_manual_calc(synth):
    r = A.explain_metric_drop(synth, "amount", ("2024-02-01", "2024-02-14"), ("2024-02-15", "2024-02-28"), "sum", "dt", ["country"])["facts"]
    base = synth[(synth.dt >= "2024-02-01") & (synth.dt <= "2024-02-14")].amount.sum() / 14
    assert r["base_value"] == pytest.approx(base, abs=0.01)


def test_hypotheses_detect_level_or_segment(synth):
    r = A.suggest_hypotheses(synth, "amount", "dt")["facts"]["hypotheses"]
    assert 1 <= len(r) <= 10
    assert any(h["type"] == "level_shift" or (h["type"] == "segment_gap" and h["segment"] == "PL") for h in r)
    assert all(h["check"] and h["title"] for h in r)


def test_eda_flags_missing_and_duplicates():
    df = pd.DataFrame({"user_id": [1, 2, 2, 4], "dt": ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-05"], "x": [1.0, None, None, 3.0]})
    df = pd.concat([df, df.iloc[[1]]])
    f = A.auto_eda(df)["facts"]
    assert f["duplicates"] == 2  # рядки 2 і 3 вже ідентичні + доданий дубль
    assert any("пропуски" in i for i in f["issues"])
    assert f["time"]["days_without_rows"] == ["2024-01-03", "2024-01-04"]


def test_verify_numbers_rejects_invented():
    facts = {"delta_pct": -7.4, "base_value": 3885.1}
    assert A.verify_numbers("Метрика впала на 7,4%, база 3 885", facts) == []
    assert A.verify_numbers("Метрика впала на 12%", facts) == [12.0]


class FakeLLM(A.LLM):
    def __init__(self, text):
        self.model, self.client, self._t = "fake", True, text

    def complete(self, task, facts):
        return self._t


def test_hallucinated_llm_text_is_replaced_by_template():
    facts = {"metric": "x", "agg": "sum", "base": ["a", "b"], "event": ["c", "d"]}
    out = A.narrate(FakeLLM("Виручка зросла на 999%"), "t", {"delta_pct": 5.0}, "ШАБЛОН")
    assert out["text"] == "ШАБЛОН" and out["unverified_numbers"] == [999.0]
    ok = A.narrate(FakeLLM("Виручка зросла на 5%"), "t", {"delta_pct": 5.0}, "ШАБЛОН")
    assert ok["text"] == "Виручка зросла на 5%" and ok["source"].startswith("llm")


def test_real_dataset_known_numbers():
    import os
    path = os.path.join(os.path.dirname(__file__), "payments_enriched.csv")
    if not os.path.exists(path):
        pytest.skip("немає демо-даних")
    df = pd.read_csv(path)
    f = A.explain_metric_drop(df, "amount_usd", ("2024-04-12", "2024-04-18"), ("2024-04-19", "2024-04-25"), "sum", "pay_dt", ["platform"])["facts"]
    # незалежна перевірка через чистий pandas
    d = df.assign(day=pd.to_datetime(df.pay_dt).dt.normalize())
    assert f["base_value"] == pytest.approx(d[(d.day >= "2024-04-12") & (d.day <= "2024-04-18")].amount_usd.sum() / 7, abs=0.01)
    assert f["event_value"] == pytest.approx(d[(d.day >= "2024-04-19") & (d.day <= "2024-04-25")].amount_usd.sum() / 7, abs=0.01)
    assert f["segments"]["platform"][0]["segment"] == "mobile"
