from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from scipy import stats

import freelm


# --------------------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description="AI-асистент аналітика: EDA, гіпотези, пояснення змін, summary")
    p.add_argument("csv")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eda")
    h = sub.add_parser("hypotheses"); h.add_argument("--metric", required=True); h.add_argument("--date-col")
    e = sub.add_parser("explain"); e.add_argument("--metric", required=True); e.add_argument("--agg", default="sum", choices=["sum", "count", "nunique"])
    e.add_argument("--base", nargs=2, required=True, metavar=("FROM", "TO")); e.add_argument("--event", nargs=2, required=True, metavar=("FROM", "TO"))
    e.add_argument("--date-col"); e.add_argument("--dims", nargs="*")
    s = sub.add_parser("summary"); s.add_argument("--metric", required=True); s.add_argument("--agg", default="sum", choices=["sum", "count", "nunique"])
    s.add_argument("--base", nargs=2, required=True); s.add_argument("--event", nargs=2, required=True); s.add_argument("--date-col")
    for sp in (p,):
        pass
    p.add_argument("--json", action="store_true", help="повний структурований вивід")
    a = p.parse_args(argv)
    df = load_table(a.csv)
    if a.cmd == "eda":
        r = auto_eda(df)
    elif a.cmd == "hypotheses":
        r = suggest_hypotheses(df, a.metric, a.date_col)
    elif a.cmd == "explain":
        r = explain_metric_drop(df, a.metric, tuple(a.base), tuple(a.event), a.agg, a.date_col, a.dims)
    else:
        ex = explain_metric_drop(df, a.metric, tuple(a.base), tuple(a.event), a.agg, a.date_col)
        r = executive_summary({a.metric: ex["facts"]})
    print(render(r, a.json))


def load_table(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def render(result: dict, as_json: bool) -> str:
    if as_json:
        return json.dumps(result, ensure_ascii=False, indent=2, default=str)
    i = result["interpretation"]
    return f"{i['text']}\n\n[джерело тексту: {i['source']}]"


# --------------------------------------------------------------------------- LLM-шар

class LLM:
    SYSTEM = (
        "Ти асистент продуктового аналітика. Пиши українською, коротко і по суті. "
        "Використовуй ТІЛЬКИ числа з наданого JSON. Не рахуй нові числа, не округлюй інакше, не вигадуй причин як факти: "
        "причини формулюй як гіпотези, які треба перевірити."
    )

    def __init__(self, model: str | None = None):
        self.model = model or "auto"  # freelm автоматично вибирає доступну безкоштовну модель
        self.client = freelm.FreeLLM.from_env() 

    @property
    def available(self) -> bool:
        return True

    def complete(self, task: str, facts: dict) -> str | None:
        prompt = f"{self.SYSTEM}\n\n{task}\n\nФАКТИ (JSON):\n{json.dumps(facts, ensure_ascii=False, default=str)}"
        try:
            return self.client.text(prompt)  # або self.client.chat(...)
        except Exception:
            return None


def _numbers(text: str) -> list[float]:
    out = []
    for m in re.findall(r"\d[\d\s ,.]*\d|\d", text):
        s = re.sub(r"[\s ]", "", m).replace(",", ".")
        parts = s.split(".")
        if len(parts) > 2:  # 1.234.567 -> тисячні розділювачі
            s = "".join(parts)
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _fact_numbers(obj: Any, acc: set[float] | None = None) -> set[float]:
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for v in obj.values():
            _fact_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _fact_numbers(v, acc)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and not math.isnan(obj):
        acc.add(float(obj))
    elif isinstance(obj, str):
        acc.update(_numbers(obj))
    return acc


def verify_numbers(text: str, facts: dict, tol: float = 0.011) -> list[float]:
    """Повертає числа з тексту, яких немає у фактах (з урахуванням округлення, відсотків і тисяч). Порожній список = ок."""
    known = _fact_numbers(facts)
    cands = set()
    for k in known:
        cands.update({k, abs(k), k * 100, k / 1000, k * 1000, k / 1e6})
    bad = []
    for n in _numbers(text):
        if n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10) or 1900 <= n <= 2100:
            continue
        if not any(abs(n - c) <= max(tol * abs(c), 0.051) for c in cands):
            bad.append(n)
    return bad


def narrate(llm: LLM, task: str, facts: dict, template: str) -> dict:
    """LLM-інтерпретація з перевіркою чисел; якщо LLM нема або вигадав числа, використовується шаблон."""
    text, source, unverified = template, "template", []
    try:
        out = llm.complete(task, facts)
    except Exception as e:  # мережа/ліміти не повинні ламати аналіз
        print(f"DEBUG LLM error: {type(e).__name__} | code={getattr(e, 'code', None)} | msg={getattr(e, 'message', str(e))}")
        out, source = None, f"template (LLM error: {type(e).__name__})"
    
    if out:
        unverified = verify_numbers(out, facts)
        if unverified:
            source = "template (LLM-текст відхилено: числа поза фактами)"
        else:
            text, source = out, f"llm:{llm.model}"
    return {"text": text, "source": source, "unverified_numbers": unverified}


# --------------------------------------------------------------------------- допоміжне

ID_LIKE = re.compile(r"(^id$|_id$|^id_|uuid|session_number)", re.I)


def fmt(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}".replace(",", " ")


def detect_columns(df: pd.DataFrame) -> dict:
    """Типізація колонок: дата, числова метрика, категорія, ідентифікатор, текст."""
    kinds: dict[str, str] = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            kinds[c] = "date"
        elif pd.api.types.is_numeric_dtype(s):
            kinds[c] = "id" if ID_LIKE.search(c) else "numeric"
        else:
            sample = s.dropna().astype(str).head(500)
            if len(sample) and re.search(r"(dt|date|time|_at)$", c, re.I):
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().mean() > 0.95:
                    kinds[c] = "date"
                    continue
            nun = s.nunique(dropna=True)
            kinds[c] = "category" if nun <= 60 or nun / max(len(s), 1) < 0.05 else "text"
        if kinds[c] == "numeric" and df[c].nunique() <= 12 and not pd.api.types.is_float_dtype(df[c]):
            kinds[c] = "category"  # малі цілі коди (1/2) краще як категорії
    return kinds


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    kinds = detect_columns(df)
    for c, k in kinds.items():
        if k == "date" and not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df, kinds


def main_date_col(df: pd.DataFrame, kinds: dict, prefer: str | None = None) -> str | None:
    if prefer:
        return prefer
    dates = [c for c, k in kinds.items() if k == "date"]
    return max(dates, key=lambda c: df[c].nunique()) if dates else None


# --------------------------------------------------------------------------- 1. Auto EDA


def auto_eda(df: pd.DataFrame, llm: LLM | None = None) -> dict:
    df, kinds = prepare(df)
    n = len(df)
    cols = []
    issues = []
    seen_sig: set = set()
    for c in df.columns:
        s = df[c]
        info = {"column": c, "type": kinds[c], "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                "missing_pct": round(s.isna().mean() * 100, 2), "unique": int(s.nunique(dropna=True))}
        if kinds[c] == "numeric":
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
            out = int(((s < lo) | (s > hi)).sum()) if iqr > 0 else 0
            info.update(min=float(s.min()), p25=float(q1), median=float(s.median()), mean=round(float(s.mean()), 4),
                        p75=float(q3), p95=float(s.quantile(0.95)), max=float(s.max()), outliers_3iqr=out,
                        skew=round(float(s.skew()), 2))
            if (s <= 0).sum() and c.lower().find("amount") >= 0:
                issues.append(f"{c}: {(s <= 0).sum()} невід'ємних/нульових значень суми")
            if 0.01 < out / max(n, 1) <= 0.05:
                issues.append(f"{c}: {out} викидів (>3·IQR), {out / n * 100:.1f}% рядків")
            elif out / max(n, 1) > 0.05:
                issues.append(f"{c}: {out / n * 100:.0f}% значень лежать за межею 3·IQR, розподіл, імовірно, багатомодальний (кілька тарифів/пакетів), а не помилки даних")
            if abs(info["skew"]) > 3:
                issues.append(f"{c}: сильно скошений розподіл (skew {info['skew']}), для опису краще медіана, ніж середнє")
        elif kinds[c] == "category":
            vc = s.value_counts(dropna=True)
            info["top_values"] = [{"value": str(k), "share_pct": round(v / n * 100, 2)} for k, v in vc.head(5).items()]
            if len(vc) and vc.iloc[0] / n > 0.85:
                issues.append(f"{c}: домінує значення «{vc.index[0]}» ({vc.iloc[0] / n * 100:.0f}% рядків), мало варіативності")
            rare = int((vc / n < 0.001).sum())
            sig = (len(vc), tuple((vc / n).round(4).head(3)))
            if sig in seen_sig:  # дублікат колонки (напр. код і назва країни)
                rare = 0
            seen_sig.add(sig)
            if rare >= 3:
                issues.append(f"{c}: {rare} рідкісних значень (<0.1%), можливі помилки введення")
        elif kinds[c] == "date":
            info.update(min=str(s.min()), max=str(s.max()))
        if info["missing_pct"] > 0:
            issues.append(f"{c}: пропуски {info['missing']} ({info['missing_pct']}%)")
        cols.append(info)

    dup = int(df.duplicated().sum())
    if dup:
        issues.append(f"{dup} повних дублікатів рядків")

    time_section = None
    dc = main_date_col(df, kinds)
    if dc:
        daily = df.groupby(df[dc].dt.normalize()).size()
        full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        gaps = [str(d.date()) for d in full.difference(daily.index)]
        med = daily.median()
        mad = (daily - med).abs().median() or 1
        z = 0.6745 * (daily - med) / mad
        spikes = [{"date": str(d.date()), "rows": int(daily[d]), "x_median": round(daily[d] / med, 1)} for d in z[z.abs() > 6].index][:8]
        jumps = daily.pct_change().replace([np.inf, -np.inf], np.nan).abs()
        time_section = {"date_column": dc, "from": str(daily.index.min().date()), "to": str(daily.index.max().date()),
                        "days": int(len(full)), "days_without_rows": gaps[:20], "median_rows_per_day": float(med),
                        "anomalous_days": spikes}
        if gaps:
            issues.append(f"{dc}: {len(gaps)} днів без жодного рядка у діапазоні")
        if spikes:
            issues.append(f"{dc}: {len(spikes)} аномальних днів за кількістю рядків (робастний z>6), напр. {spikes[0]['date']} ({spikes[0]['x_median']}× медіани)")
        last = daily.iloc[-1]
        if len(daily) > 7 and last < 0.5 * daily.iloc[-8:-1].median():
            issues.append(f"{dc}: останній день ({daily.index[-1].date()}) містить лише {last} рядків, ймовірно неповний")

    facts = {"rows": n, "columns": len(df.columns), "duplicates": dup, "issues": issues, "time": time_section,
             "columns_detail": cols}
    tmpl = _eda_template(facts)
    narr = narrate(llm or LLM(), "Склади короткий висновок про якість даних (до 8 пунктів) і що перевірити першим.", {k: facts[k] for k in ("rows", "columns", "duplicates", "issues", "time")}, tmpl)
    return {"facts": facts, "interpretation": narr}


def _eda_template(f: dict) -> str:
    lines = [f"Датасет: {fmt(f['rows'])} рядків, {f['columns']} колонок, дублікатів: {f['duplicates']}."]
    if f["time"]:
        t = f["time"]
        lines.append(f"Період за {t['date_column']}: {t['from']} – {t['to']} ({t['days']} днів), медіана {fmt(t['median_rows_per_day'])} рядків на день.")
    if f["issues"]:
        lines.append("Що привертає увагу:")
        lines += [f"- {i}" for i in f["issues"][:10]]
    else:
        lines.append("Явних проблем якості не виявлено.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- 2. Гіпотези


def _welch(a: np.ndarray, b: np.ndarray) -> float:
    if stats is None or len(a) < 5 or len(b) < 5:
        return float("nan")
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def _dedupe_binary(cands: list[dict]) -> list[dict]:
    """Для змінної з двома значеннями (premium/vip) гіпотеза про сегмент дзеркальна: лишаємо сильнішу."""
    best: dict[str, dict] = {}
    for h in cands:
        if h["type"] == "segment_gap" and (h["dimension"] not in best or h["score"] > best[h["dimension"]]["score"]):
            best[h["dimension"]] = h
    seen = {}
    for h in cands:
        if h["type"] == "segment_gap":
            seen.setdefault(h["dimension"], []).append(h)
    drop = {id(h) for dim, hs in seen.items() if len(hs) == 2 for h in hs if h is not best[dim]}
    return [h for h in cands if id(h) not in drop]


def suggest_hypotheses(df: pd.DataFrame, metric: str, date_col: str | None = None, llm: LLM | None = None, top: int = 10) -> dict:
    """Кандидати рахуються статистично; кожна гіпотеза містить цифри-докази та що перевірити."""
    df, kinds = prepare(df)
    dc = main_date_col(df, kinds, date_col)
    y = df[metric].astype(float)
    n, total = len(df), y.sum()
    cands: list[dict] = []

    # a) розриви між сегментами
    for c in [c for c, k in kinds.items() if k == "category" and c != metric]:
        g = df.groupby(c, observed=True)[metric].agg(["mean", "count", "sum"])
        for val, r in g.iterrows():
            if r["count"] < max(30, 0.005 * n):
                continue
            rest = y[df[c] != val]
            ratio = r["mean"] / rest.mean() if rest.mean() else np.nan
            if not np.isfinite(ratio) or 0.77 < ratio < 1.3:
                continue
            p = _welch(y[df[c] == val].values, rest.values)
            if not np.isnan(p) and p > 0.01:
                continue
            cands.append({"type": "segment_gap", "dimension": c, "segment": str(val), "metric_mean": round(float(r["mean"]), 3),
                          "rest_mean": round(float(rest.mean()), 3), "ratio": round(float(ratio), 2), "rows": int(r["count"]),
                          "share_of_total_pct": round(float(r["sum"] / total * 100), 1), "p_value": None if np.isnan(p) else float(f"{p:.2g}"),
                          "score": abs(math.log(ratio)) * math.log10(r["count"]),
                          "title": f"{c}={val}: середнє {metric} становить {ratio:.2f}× від середнього решти ({'вище' if ratio > 1 else 'нижче'})",
                          "check": f"Чи не пояснюється різниця складом сегмента (країна, платформа, тип продукту) або різною ціною/пакетом у «{val}»?"})
    cands = _dedupe_binary(cands)
    # b) концентрація
    for c in [c for c, k in kinds.items() if k == "category"]:
        sh = df.groupby(c, observed=True)[metric].sum().sort_values(ascending=False) / total
        if len(sh) > 2 and sh.iloc[0] > 0.35 and total > 0:
            cands.append({"type": "concentration", "dimension": c, "segment": str(sh.index[0]), "share_of_total_pct": round(float(sh.iloc[0] * 100), 1),
                          "rows_share_pct": round(float((df[c] == sh.index[0]).mean() * 100), 1), "score": float(sh.iloc[0]) * 3,
                          "title": f"{c}={sh.index[0]} дає {sh.iloc[0] * 100:.0f}% суми {metric}",
                          "check": f"Ризик залежності від «{sh.index[0]}»: який план диверсифікації або захисту цього сегмента?"})
    # c) «power users»: хвіст розподілу
    s = y.sort_values(ascending=False)
    top1 = s.head(max(1, int(n * 0.01))).sum() / total if total else 0
    if top1 > 0.05:
        cands.append({"type": "heavy_tail", "top1pct_share_pct": round(float(top1 * 100), 1), "score": float(top1) * 6,
                      "title": f"Верхній 1% рядків дає {top1 * 100:.0f}% суми {metric}",
                      "check": "Хто ці користувачі/замовлення і чим відрізняються від решти (канал, країна, тариф)?"})
    # d) час
    if dc:
        d = df.dropna(subset=[dc]).copy()
        d["day"] = d[dc].dt.normalize()
        daily = d.groupby("day")[metric].sum()
        full_days = daily.index[:-1] if len(daily) > 3 else daily.index  # останній день часто неповний
        daily = daily.loc[full_days]
        # ступінчаста зміна рівня
        best = None
        w = 10 if len(daily) >= 24 else 7
        for i in range(w, len(daily) - w):
            a, b = daily.iloc[i - w:i], daily.iloc[i:i + w]
            if a.mean() > 0:
                r = b.mean() / a.mean()
                if best is None or abs(math.log(r)) > abs(math.log(best[1])):
                    best = (daily.index[i], r, a.mean(), b.mean())
        lvl_p = _welch(daily.loc[:best[0] - pd.Timedelta(days=1)].tail(w).values, daily.loc[best[0]:].head(w).values) if best else float("nan")
        big = best and (best[1] > 1.5 or best[1] < 0.67)
        modest = best and (best[1] > 1.15 or best[1] < 0.87) and not np.isnan(lvl_p) and lvl_p < 0.001
        if big or modest:
            near = daily.loc[best[0] - pd.Timedelta(days=3):best[0] + pd.Timedelta(days=3)]
            step = (near / near.shift(1)).dropna()
            step_day = step.idxmax() if best[1] > 1 else step.idxmin()
            best = (step_day, best[1], best[2], best[3])
            cands.append({"type": "level_shift", "date": str(best[0].date()), "ratio": round(float(best[1]), 2), "before_daily": round(float(best[2]), 1),
                          "after_daily": round(float(best[3]), 1), "score": abs(math.log(best[1])) * 2.5,
                          "title": f"З {best[0].date()} середньоденний {metric} змінився у {best[1]:.1f}× (з {best[2]:.0f} до {best[3]:.0f})",
                          "check": "Чи збігається дата зі запуском кампанії, релізом, зміною трекінгу чи ціни? Чи змінилась кількість користувачів, чи їх активність?"})
        # день тижня
        dow = daily.groupby(daily.index.dayofweek).mean()
        if len(dow) == 7 and dow.min() > 0 and dow.max() / dow.min() > 1.25:
            names = ["пн", "вт", "ср", "чт", "пт", "сб", "нд"]
            cands.append({"type": "weekday", "best_day": names[int(dow.idxmax())], "worst_day": names[int(dow.idxmin())], "ratio": round(float(dow.max() / dow.min()), 2),
                          "score": math.log(dow.max() / dow.min()) * 2, "title": f"Тижнева сезонність: {names[int(dow.idxmax())]} у {dow.max() / dow.min():.2f}× вище за {names[int(dow.idxmin())]}",
                          "check": "Спланувати кампанії й промо під сильні дні; перевірити, чи слабкий день не втрата через UX/доставку."})
        # аномальні дні
        med = daily.median()
        mad = (daily - med).abs().median()
        if mad > 0:
            z = 0.6745 * (daily - med) / mad
            for dday, zz in z[z.abs() > 5].sort_values(key=abs, ascending=False).head(2).items():
                cands.append({"type": "anomaly_day", "date": str(dday.date()), "value": round(float(daily[dday]), 1), "median_day": round(float(med), 1),
                              "score": min(abs(float(zz)), 20) / 8,
                              "title": f"{dday.date()}: {metric} {daily[dday]:.0f} при медіані дня {med:.0f}",
                              "check": "Технічний збій, промо чи подія? Звірити з журналом релізів і маркетингових активацій."})
    # зсув структури: сегмент зникає або з'являється між першою і другою половиною періоду
    if dc:
        mid = d["day"].min() + (d["day"].max() - d["day"].min()) / 2
        first, second = d[d["day"] < mid], d[d["day"] >= mid]
        for c in [c for c, k in kinds.items() if k == "category" and c != metric][:8]:
            a, b = first.groupby(c, observed=True)[metric].sum(), second.groupby(c, observed=True)[metric].sum()
            sh = pd.concat([a / a.sum(), b / b.sum()], axis=1, keys=["a", "b"]).fillna(0)
            for val, r in sh.iterrows():
                shift = r["b"] - r["a"]
                if abs(shift) >= 0.05 and (r["b"] < 0.5 * r["a"] or r["b"] > 2 * r["a"]):
                    cands.append({"type": "mix_shift", "dimension": c, "segment": str(val), "share_first_half_pct": round(float(r["a"] * 100), 1),
                                  "share_second_half_pct": round(float(r["b"] * 100), 1), "split_date": str(mid.date()), "score": abs(float(shift)) * 6,
                                  "title": f"Структура зсунулась: частка {c}={val} у сумі {metric} {r['a'] * 100:.0f}% → {r['b'] * 100:.0f}% (після {mid.date()})",
                                  "check": f"Чи змінилось джерело трафіку або продукт? Різка зміна складу ({c}) зазвичай означає новий канал, партнера, ботів або зміну обліку."})
    cands.sort(key=lambda x: -x["score"])
    # не більше 3 однотипних, щоб список був різноманітним
    picked, cnt, sigs = [], {}, set()
    for h in cands:
        sig = (h["type"], h.get("ratio"), h.get("rows"), h.get("share_of_total_pct"), h.get("share_first_half_pct"), h.get("share_second_half_pct"))
        if h["type"] in ("segment_gap", "concentration", "mix_shift") and sig in sigs:
            continue  # та сама гіпотеза в дубльованій колонці (код і назва країни)
        sigs.add(sig)
        if cnt.get(h["type"], 0) >= 3:
            continue
        cnt[h["type"]] = cnt.get(h["type"], 0) + 1
        picked.append(h)
    picked = picked[:top]
    for i, h in enumerate(picked, 1):
        h["id"] = f"H{i}"
        h["score"] = round(float(h["score"]), 2)
    facts = {"metric": metric, "rows": n, "hypotheses": picked}
    tmpl = "\n".join(f"{h['id']}. {h['title']}.\n   Докази: " + ", ".join(f"{k}={v}" for k, v in h.items() if k not in ("id", "title", "check", "score", "type")) + f".\n   Що перевірити: {h['check']}" for h in picked)
    narr = narrate(llm or LLM(), "Сформулюй кожну гіпотезу одним-двома реченнями з цифрами-доказами та кроком перевірки.", facts, tmpl)
    return {"facts": facts, "interpretation": narr}


# --------------------------------------------------------------------------- 3. Пояснення зміни метрики

def explain_metric_drop(df: pd.DataFrame, metric: str, base: tuple[str, str], event: tuple[str, str], agg: str = "sum",
                        date_col: str | None = None, dims: list[str] | None = None, llm: LLM | None = None) -> dict:
    """Порівнює середньоденне значення метрики у базовому та цільовому періодах і розкладає зміну по сегментах."""
    df, kinds = prepare(df)
    dc = main_date_col(df, kinds, date_col)
    day = df[dc].dt.normalize()
    b0, b1, e0, e1 = [pd.Timestamp(x) for x in (*base, *event)]
    d0, d1 = (b1 - b0).days + 1, (e1 - e0).days + 1
    A = df[(day >= b0) & (day <= b1)]
    B = df[(day >= e0) & (day <= e1)]
    if A.empty or B.empty:
        raise ValueError("Один із періодів не містить даних")
    dims = dims or [c for c, k in kinds.items() if k == "category" and c != metric]

    def val(x: pd.DataFrame, days: int) -> float:
        v = {"sum": lambda: x[metric].sum(), "count": lambda: len(x), "nunique": lambda: x[metric].nunique()}[agg]()
        return float(v) / days

    m0, m1 = val(A, d0), val(B, d1)
    delta = m1 - m0
    res: dict[str, Any] = {"metric": metric, "agg": agg, "base": list(base), "event": list(event), "per_day": True,
                           "base_value": round(m0, 2), "event_value": round(m1, 2), "delta": round(delta, 2),
                           "delta_pct": round(delta / m0 * 100, 1) if m0 else None}
    if agg == "sum":  # обсяг × середній чек
        n0, n1 = len(A) / d0, len(B) / d1
        p0, p1 = A[metric].mean(), B[metric].mean()
        res["decomposition"] = {"rows_per_day_base": round(n0, 1), "rows_per_day_event": round(n1, 1),
                                "avg_value_base": round(float(p0), 3), "avg_value_event": round(float(p1), 3),
                                "volume_effect": round(float((n1 - n0) * p0), 2), "price_effect": round(float((p1 - p0) * n1), 2)}
    # крок чи тренд: перший день події проти 3 днів до
    series = df.assign(_d=day).groupby("_d").apply(lambda x: {"sum": x[metric].sum(), "count": len(x), "nunique": x[metric].nunique()}[agg], include_groups=False)
    if e0 in series.index and (series.loc[e0 - pd.Timedelta(days=3):e0 - pd.Timedelta(days=1)].mean() or 0) > 0:
        prev = series.loc[e0 - pd.Timedelta(days=3):e0 - pd.Timedelta(days=1)].mean()
        res["first_event_day_vs_prev3"] = {"date": str(e0.date()), "x": round(float(series.loc[e0] / prev), 2)}
    drivers = []
    segs: dict[str, list] = {}
    for c in dims:
        def per(x):
            g = x.groupby(c, observed=True)
            return {"sum": g[metric].sum(), "count": g.size(), "nunique": g[metric].nunique()}[agg]
        s0, s1 = per(A) / d0, per(B) / d1
        t = pd.concat([s0, s1], axis=1, keys=["b", "e"]).fillna(0)
        t["delta"] = t["e"] - t["b"]
        rows = []
        for v, r in t.sort_values("delta", key=abs, ascending=False).head(4).iterrows():
            contrib = r["delta"] / delta * 100 if delta else 0
            growth = (r["e"] / r["b"] - 1) * 100 if r["b"] else None
            row = {"segment": str(v), "base": round(float(r["b"]), 2), "event": round(float(r["e"]), 2), "delta": round(float(r["delta"]), 2),
                   "contribution_pct": round(float(contrib), 1), "growth_pct": None if growth is None else round(float(growth), 1),
                   "share_base_pct": round(float(r["b"] / t["b"].sum() * 100), 1) if t["b"].sum() else None,
                   "share_event_pct": round(float(r["e"] / t["e"].sum() * 100), 1) if t["e"].sum() else None}
            lift = contrib / row["share_base_pct"] if row["share_base_pct"] else None
            row["lift"] = None if lift is None else round(float(lift), 2)  # внесок / частка в базі: ≈1 означає «просто пливе разом із загальним трендом»
            rows.append(row)
            if abs(contrib) >= 15 and len(t) > 1 and lift is not None and (lift >= 1.4 or lift <= 0):
                drivers.append({"dimension": c, **row, "against_trend": lift <= 0})
        segs[c] = rows
    # частка змін, що припадає на найбільший сегмент (чим вона вища, тим «локальніша» причина)
    conc = {c: max(abs(r["contribution_pct"]) for r in rows) for c, rows in segs.items() if rows}
    res["segments"] = segs
    res["key_drivers"] = sorted(drivers, key=lambda d: -abs(d["contribution_pct"]))[:5]
    res["most_concentrated_dimension"] = max(conc, key=conc.get) if conc else None
    # ширина зміни: якщо всі сегменти ростуть приблизно однаково, причина системна, а не сегментна
    res["pattern"] = _pattern(res)
    tmpl = _drop_template(res)
    narr = narrate(llm or LLM(), "Поясни зміну метрики, назви сегменти з найбільшим внеском і сформулюй 2-3 гіпотези причини з кроками перевірки.", res, tmpl)
    return {"facts": res, "interpretation": narr}


def _pattern(r: dict) -> str:
    """Структурний висновок: зміна системна (рівномірна по сегментах) чи локальна."""
    growths = []
    for rows in r["segments"].values():
        for x in rows:
            if x["growth_pct"] is not None and (x["share_base_pct"] or 0) > 5:
                growths.append(x["growth_pct"])
    if len(growths) >= 4 and r["delta_pct"] is not None:
        spread = max(growths) - min(growths)
        if spread < 0.35 * abs(r["delta_pct"]) + 10:
            return "uniform"  # усі великі сегменти змінились однаково
    return "segment-specific" if r["key_drivers"] else "diffuse"


def _drop_template(r: dict) -> str:
    sign = "зріс" if r["delta"] > 0 else "впав"
    u = "в день"
    L = [f"{r['metric']} ({r['agg']}) {sign} з {fmt(r['base_value'], 1)} до {fmt(r['event_value'], 1)} {u} ({r['delta_pct']:+.1f}%): {r['base'][0]}–{r['base'][1]} → {r['event'][0]}–{r['event'][1]}."]
    d = r.get("decomposition")
    if d:
        main = "обсягом (кількістю рядків/подій)" if abs(d["volume_effect"]) > abs(d["price_effect"]) else "середнім значенням (чеком)"
        L.append(f"Розклад: обсяг {d['rows_per_day_base']}→{d['rows_per_day_event']} рядків/день дає {fmt(d['volume_effect'], 1)}, середнє {d['avg_value_base']}→{d['avg_value_event']} дає {fmt(d['price_effect'], 1)}; зміна пояснюється насамперед {main}.")
    f = r.get("first_event_day_vs_prev3")
    if f and (f["x"] > 1.5 or f["x"] < 0.67):
        L.append(f"Перший день періоду ({f['date']}) у {f['x']}× відрізняється від попередніх 3 днів: це схоже на ступінчасту зміну (запуск, збій, зміна трекінгу), а не на поступовий тренд.")
    if r["key_drivers"]:
        L.append("Найбільший внесок у зміну:")
        for k in r["key_drivers"][:4]:
            tail = ", проти загального тренду" if k.get("against_trend") else f", внесок у {k['lift']}× більший за частку сегмента в базі ({k['share_base_pct']}%)"
            L.append(f"- {k['dimension']}={k['segment']}: {k['delta']:+,.1f} ({k['contribution_pct']:.0f}% зміни), {k['base']:,.1f}→{k['event']:,.1f}{tail}".replace(",", " "))
    pat = r["pattern"]
    if pat == "uniform":
        L.append("Усі великі сегменти змінились приблизно однаково, тож причину варто шукати не в окремій країні чи платформі, а в загальних факторах: трафік, кампанія, зміна обліку даних, сезонність.")
    elif pat == "segment-specific":
        k = r["key_drivers"][0]
        mix = abs((k["share_event_pct"] or 0) - (k["share_base_pct"] or 0)) >= 20
        extra = (f" Частка сегмента змінилась {k['share_base_pct']}%→{k['share_event_pct']}%: це зсув структури, типово для нового каналу трафіку, партнера, ботів або зміни обліку."
                 if mix else " Почніть перевірку з нього (релізи, ціни, канали, регіональні події).")
        L.append(f"Зміна зосереджена в сегменті {k['dimension']}={k['segment']}.{extra}")
    else:
        L.append("Внесок розподілений по багатьох сегментах без явного лідера; потрібні додаткові розрізи (канал, версія застосунку).")
    return "\n".join(L)


# --------------------------------------------------------------------------- 4. Executive summary

def executive_summary(facts: dict, llm: LLM | None = None) -> dict:
    """facts: словник ключових метрик/висновків. Формат виводу: що сталось, чому важливо, що робити."""
    what, why, todo = [], [], []
    for k, v in facts.items():
        if isinstance(v, dict) and "delta_pct" in v:
            what.append(f"{k}: {fmt(v['base_value'], 1)} → {fmt(v['event_value'], 1)} ({v['delta_pct']:+.1f}%)")
            if v.get("key_drivers"):
                d = v["key_drivers"][0]
                why.append(f"{k}: головний внесок {d['dimension']}={d['segment']} ({d['contribution_pct']:.0f}% зміни)")
            if v.get("pattern") == "uniform":
                todo.append(f"{k}: перевірити загальні причини (кампанії, трекінг, сезонність), а не окремі сегменти")
            elif v.get("key_drivers"):
                todo.append(f"{k}: розібрати сегмент {v['key_drivers'][0]['segment']} (релізи, ціни, канали)")
        elif isinstance(v, (int, float)):
            what.append(f"{k}: {fmt(v, 2) if isinstance(v, float) else fmt(v)}")
        elif isinstance(v, list) and v and isinstance(v[0], str):
            why += v[:3]
    tmpl = "ЩО СТАЛОСЬ\n" + "\n".join(f"- {x}" for x in what) + "\nЧОМУ ЦЕ ВАЖЛИВО\n" + "\n".join(f"- {x}" for x in (why or ["Потребує перевірки"])) + "\nЩО РОБИТИ\n" + "\n".join(f"- {x}" for x in (todo or ["Уточнити причини, дослідити сегменти"]))
    narr = narrate(llm or LLM(), "Напиши executive summary для керівника: що сталось, чому це важливо, що робити далі (по 2-3 речення).", facts, tmpl)
    return {"facts": facts, "interpretation": narr}


if __name__ == "__main__":
    main()
