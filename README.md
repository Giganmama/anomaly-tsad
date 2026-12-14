# Обнаружение аномалий в многомерных временных рядах промышленных датчиков

Вычислительный стенд к научно-исследовательской работе (НИТУ МИСИС, прикладная
математика). Сравниваются классические и нейросетевые методы обнаружения аномалий
без учителя на трёх промышленных бенчмарках.

Главный акцент — не на архитектуре моделей, а на **корректности протокола
оценивания**. В литературе по этой задаче качество систематически завышается:
протокол point-adjust превращает случайный скор в SOTA (Kim et al., AAAI 2022),
а простые линейные методы часто не уступают глубоким (Sarfraz et al., ICML 2024).
Стенд воспроизводит оба эффекта на реальных данных.

## Протокол

1. Обучение только на нормальных данных, хронологически, без перемешивания.
2. Нормировка по статистикам обучающей выборки; статистики теста не используются.
3. Скользящие окна **никогда** не пересекают границу между разными прогонами:
   окно, проехавшее через стык двух записей, содержит скачок, которого в данных
   не было, и смещает распределение скоров.
4. Порог калибруется по первым `n_cal` точкам потока **без использования меток**
   (квантиль скоров) — так систему калибруют при реальном внедрении.
   Калибровочный участок исключается из оценки.
5. Три запуска с разными seed; значимость различий — критерий Фридмана с
   апостериорным тестом Немени и критерий Уилкоксона с поправкой Холма.
   Единица наблюдения — сущность (прогон, машина), а не точка ряда.

Отдельно считается «оракульный» порог, максимизирующий F1 на тесте. Он
недостижим на практике и приводится только как верхняя граница.

## Метрики

| Группа | Метрики |
|---|---|
| Беспороговые | ROC-AUC, PR-AUC |
| Поточечные | precision, recall, F1 |
| Диапазонные | range-based precision/recall/F1 (Tatbul et al., NeurIPS 2018) |
| Affiliation | precision/recall/F1 (Huet et al., KDD 2022, официальная реализация) |
| Событийные | доля обнаруженных событий, задержка обнаружения, число ложных тревог |
| Контрольная | F1 под point-adjust — **только** для демонстрации завышения |

## Данные

| Датасет | Что это | Сущностей | Признаков | Доля аномалий |
|---|---|---|---|---|
| [SKAB](https://github.com/waico/SKAB) | водяной циркуляционный стенд Сколтеха, 1 Гц | 34 | 8 | 35 % |
| [SMD](https://github.com/NetManAIOps/OmniAnomaly) | телеметрия 28 серверов | 28 | 38 | 3,3 % |
| [TEP](https://doi.org/10.7910/DVN/6C3JR1) | симулятор химпроизводства, 20 типов отказов | 100 | 52 | 83 % |

Данные в репозиторий не включены: загружаются скриптами.

**Замечание по SKAB.** Обучение на файле `anomaly-free.csv`, как делают по
умолчанию, некорректно: он записан в другой конфигурации стенда (расход
125 против 32 л/мин, виброускорение 0,21 против 0,026 g), нормальные точки
тестовых файлов отстоят от обучающего распределения на 24 СКО, и любая модель
помечает аномалией весь тест. Здесь используется блочная кросс-валидация по
файлам, где это расхождение составляет 0,75 СКО.

**Замечание по TEP.** Отказ вводится на 161-й точке и держится до конца прогона,
поэтому аномальны 83 % точек и PR-AUC неинформативен — даже случайный скор
получает 0,93. Содержательны F1, диапазонные метрики и задержка обнаружения.

## Модели

- **Тривиальные контроли:** случайный скор, L2-норма, 1-NN, ошибка реконструкции
  PCA, наивный прогноз «следующее равно предыдущему».
- **Классические:** Isolation Forest, LOF, One-Class SVM.
- **Реконструкционные:** LSTM-автоэнкодер, USAD (Audibert et al., KDD 2020).
- **Прогнозные:** LSTM-предиктор.

## Установка

```bash
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install git+https://github.com/ahstat/affiliation-metrics-py.git
```

## Запуск

```bash
# данные
.venv/Scripts/python scripts/download_data.py --dataset skab
.venv/Scripts/python scripts/download_data.py --dataset smd
# TEP скачивается с Harvard Dataverse, затем:
.venv/Scripts/python scripts/prepare_tep.py --runs-per-fault 20

# тесты
.venv/Scripts/python -m pytest tests/ -q

# эксперименты, таблицы, рисунки
.venv/Scripts/python -m src.run_experiments --dataset skab --seeds 3
.venv/Scripts/python -m src.make_tables --dataset skab smd tep
.venv/Scripts/python -m src.figures --dataset skab smd tep
```

## Структура

```
src/eval/metrics.py     метрики всех групп, включая point-adjust
src/eval/protocol.py    разбиение на сегменты, нормировка, окна, выбор порога
src/eval/stats.py       Фридман, Немени, Уилкоксон с поправкой Холма
src/data/loaders.py     SKAB, SMD, TEP в едином формате Split
src/models/             base, baselines, classic, recon, forecast
src/runner.py           прогон модели; run_group обучает один раз на группу
                        сущностей с общей обучающей выборкой
src/run_experiments.py  полный прогон
src/make_tables.py      сводные таблицы и статистические выводы
src/figures.py          рисунки
src/streaming/bench.py  задержка, пропускная способность, память
tests/                  юнит-тесты метрик, протокола, моделей и статистики
```

## Тесты

Ключевой тест — `test_point_adjust_inflates_random_score`: он проверяет, что
реализация метрик воспроизводит результат Kim et al. — случайный скор под
point-adjust даёт F1 выше 0,9, а без него ниже 0,25. Если тест падает, метрикам
доверять нельзя. Также проверяется, что однократное обучение на группу
сущностей даёт в точности те же числа, что и переобучение на каждую.

## Источники

- Kim S. et al. Towards a Rigorous Evaluation of Time-Series Anomaly Detection.
  AAAI 2022. [arXiv:2109.05257](https://arxiv.org/abs/2109.05257)
- Sarfraz M.S. et al. Position: Quo Vadis, Unsupervised Time Series Anomaly
  Detection? ICML 2024. [arXiv:2405.02678](https://arxiv.org/abs/2405.02678)
- Huet A., Navarro J.M., Rossi D. Local Evaluation of Time Series Anomaly
  Detection Algorithms. KDD 2022. [arXiv:2206.13167](https://arxiv.org/abs/2206.13167)
- Audibert J. et al. USAD: UnSupervised Anomaly Detection on Multivariate Time
  Series. KDD 2020.
- Liu Q., Paparrizos J. The Elephant in the Room: Towards A Reliable Time-Series
  Anomaly Detection Benchmark. NeurIPS 2024.

## Лицензия

MIT (см. `LICENSE`). Датасеты распространяются под собственными лицензиями:
SKAB — GPL-3.0, TEP — CC0.
