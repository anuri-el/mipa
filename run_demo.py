"""Прогін усіх функцій на реальних даних лабораторних (payments 11 330 рядків, registrations 202 383 рядки) -> demo_report.md"""
import pandas as pd, l4_analyst_freelm as A
pay = pd.read_csv("payments_enriched.csv")
reg = pd.read_csv("registrations_enriched.csv")
out = ["# Демо-звіт AI-асистента аналітика\n", "Усі числа пораховані pandas; режим тексту: шаблон (без LLM-ключа).\n"]
def sec(t, r): 
    out.append(f"\n## {t}\n\n```\n{r['interpretation']['text']}\n```\n_джерело тексту: {r['interpretation']['source']}_\n")
sec("1. Auto EDA: payments", A.auto_eda(pay))
sec("1b. Auto EDA: registrations", A.auto_eda(reg))
sec("2. Гіпотези: amount_usd (payments)", A.suggest_hypotheses(pay, "amount_usd"))
sp = A.explain_metric_drop(pay, "amount_usd", ("2024-04-12", "2024-04-18"), ("2024-04-19", "2024-04-25"), "sum", dims=["platform", "country_name", "feature_type_name", "gender"])
sec("3a. Пояснення змін: виручка, стрибок 19.04", sp)
dr = A.explain_metric_drop(pay, "amount_usd", ("2024-04-29", "2024-05-03"), ("2024-05-06", "2024-05-10"), "sum", dims=["platform", "country_name", "feature_type_name", "gender"])
sec("3b. Пояснення змін: виручка, спад у тижні з 06.05", dr)
rg = A.explain_metric_drop(reg, "user_id", ("2024-04-12", "2024-04-18"), ("2024-04-19", "2024-04-25"), "nunique", date_col="reg_dt", dims=["app", "country_name", "gender"])
sec("3c. Пояснення змін: нові користувачі, 19.04", rg)
sec("4. Executive summary", A.executive_summary({"Виручка (стрибок 19.04)": sp["facts"], "Нові користувачі (19.04)": rg["facts"], "Виручка (спад 06.05)": dr["facts"]}))
open("demo_report.md", "w", encoding="utf-8").write("\n".join(out))
