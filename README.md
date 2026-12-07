# AI-асистент продуктового аналітика

Цей інструмент — це CLI-прототип на Python, який автоматизує рутинні задачі аналітика: перевірку якості даних (EDA), генерацію гіпотез, пояснення змін метрик та підготовку executive summary. 

Головний принцип роботи: всі числа рахує код (pandas/scipy), а LLM лише формулює текст. Це гарантує відтворюваність результатів та унеможливлює галюцинації з цифрами. Інструмент працює навіть без API-ключа завдяки шаблонному резервуванню, але для отримання живих текстів підтримує безкоштовний API (через бібліотеку `freelm`).


1. Встановіть залежності:
   ```bash
   pip install pandas numpy scipy freelm
   
2. Для живого LLM-режиму отримайте безкоштовний ключ та експортуйте його:
   ```bash
   export FREELM_KEYLESS=1

   
   
Приклади використання

1. Автоматичний EDA:
python l4_analyst_freelm.py payments_enriched.csv eda

2. Генерація гіпотез для метрики:
python l4_analyst_freelm.py payments_enriched.csv hypotheses --metric amount_usd

3. Пояснення стрибка/падіння метрики (наприклад, 19 квітня):
python l4_analyst_freelm.py payments_enriched.csv explain --metric amount_usd --base 2024-04-12 2024-04-18 --event 2024-04-19 2024-04-25 --dims platform country_name

4. Запуск тестів:
python -m pytest test_analyst.py -q




python l4_analyst_freelm.py registrations_enriched.csv explain \
  --metric user_id --agg nunique \
  --base 2024-04-12 2024-04-18 \
  --event 2024-04-19 2024-04-25 \
  --date-col reg_dt \
  --dims country_name


python l4_analyst_freelm.py registrations_enriched.csv explain \
  --metric user_id --agg count \
  --base 2024-04-12 2024-04-18 \
  --event 2024-04-19 2024-04-25 \
  --date-col reg_dt \
  --dims country_name


python l4_analyst_freelm.py payments_enriched.csv explain \
  --metric amount_usd \
  --base 2024-04-29 2024-05-05 \
  --event 2024-05-06 2024-05-12 \
  --dims country_name
