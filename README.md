# Прогноз времени доставки еды

УрФУ · «Проектный практикум 1» · Кейс № 5 · Команда № 14

**Джас Павел Ярославович.** Индивидуальный проект. Я проанализировал данные, обучил и проверил модели, составил рекомендации для сервиса и подготовил презентацию.

[Ноутбук с расчётами](delivery.ipynb) · [Открыть в Colab](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb) · [Презентация](presentation.pdf)

## Какой срок показать покупателю

При оформлении заказа я прогнозирую, сколько минут пройдёт до вручения. Целевая переменная — `actual_delivery_time_minutes`. Для сравнения беру прогноз сервиса (ETA) из столбца `estimated_delivery_time_minutes`. Основная метрика MAE показывает, на сколько минут в среднем ошибается прогноз независимо от направления ошибки.

За 25–30 октября 2025 года в тест попали 10 000 заказов. Из них 178 отменили. На оставшихся **9 822 доставках** я сравнил оба прогноза с фактическим временем. У сервиса сумма абсолютных ошибок составила 55 397 минут. Получилось 55 397 / 9 822 ≈ **5,64 минуты** на доставку.

| Показатель | ETA сервиса | CatBoost |
|---|---:|---:|
| MAE, мин | 5,640 | 3,414 |
| Ошибка больше 5 минут | 3 982 (40,54%) | 2 413 (24,57%) |
| Срок занижен более чем на 5 минут | 3 818 (38,87%) | 1 248 (12,71%) |
| Срок завышен более чем на 5 минут | 164 (1,67%) | 1 165 (11,86%) |

MAE снизилась на **2,226 минуты (39,5%)**. Разница в числе крупных ошибок на тысячу доставок равна (3 982 − 2 413) × 1 000 / 9 822 ≈ **160**. На ту же тысячу доставок приходится на 262 крупных занижения меньше и на 102 крупных завышения больше. [Исходные суммы и расчёт долей](results/scorecard.csv) собраны в ячейке [[51]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=business).

На ранних доставках я проверил, что разметка `late_delivery` совпадает с опозданием больше чем на пять минут [[6]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=late_check). Для завышений взял такой же порог.

В половине случаев, когда CatBoost завышал срок, ошибка не превышала 2,87 минуты. Больше чем на 10 минут модель завысила срок в 65 случаях из 9 822 (0,66 %). Среди завышений больше пяти минут средняя величина ошибки оказалась близкой у CatBoost и сервиса (6,99 и 6,84 минуты). У модели такие завышения встречались примерно в семь раз чаще [[51]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=business).

На этих заказах у CatBoost на 2 570 крупных занижений меньше, но на 1 001 крупное завышение больше. Как завышенный срок влияет на решение клиента оформить заказ, по этим данным определить нельзя.

## Как проверял модели

По времени оформления я выделил 35 000 заказов для разработки, 5 000 для выбора модели и 10 000 для теста. Перед проверками оставлял зазор в шесть часов. Отдельно проверял, что даже при задержке записи на час после вручения ответы для обучения уже известны. В каждом окне обучал преобразования признаков только на прошлых заказах.

Из 4 254 ранних доставок составил справочник медианного времени готовки по типу заведения и числу позиций. Эти доставки исключил из обучения моделей. Фактическое время готовки текущего заказа, данные о курьере, статус и ETA в итоговый прогноз не входят. По журналам сервиса ещё нужно подтвердить, какие версии расстояния, погоды, пробок и ETA доступны в момент заказа.

### Как выбрал CatBoost

1. **7–11 октября.** Для каждого дня обучал модель на доступной к этому дню истории. В кросс-валидации (CV) усреднял MAE пяти дней с равным весом. Из 27 сочетаний первой сетки CatBoost лучший результат дали 240 деревьев глубины 4. Относительно 120 деревьев глубины 6 при том же шаге 0,08 ошибка снизилась на **1,70 секунды**. Затем проверил 360 деревьев.
2. **Расширенный поиск на тех же днях.** На каждом из восьми алгоритмов провёл по 60 попыток с RandomizedSearchCV и ещё по 60 с Optuna. В 960 попытках было 844 разных сочетания алгоритма и параметров. Ещё 109 раз менял по одному параметру. CatBoost с 640 деревьями глубины 3, шагом 0,08 и L2 = 3 обошёл вариант с 360 деревьями на 1,17 секунды по MAE.
3. **13–21 октября.** Для каждого из восьми алгоритмов сравнил настройки после уточнения границ сетки и после расширенного поиска на одних и тех же доставках. Здесь вариант с 640 деревьями уступил 360 деревьям на 0,11 секунды. За 17–21 октября отдельно проверил, как работает ежедневный выбор настроек по трём более ранним дням.
4. **Валидация.** Из 5 000 заказов я исключил 87 за последние шесть часов перед тестом и ещё 101 отменённый заказ. Сравнил 19 вариантов на 4 812 доставках с одинаковым весом каждого заказа. Минимальная MAE у CatBoost с 640 деревьями — 3,42223 минуты против 3,42787 у ближайшего варианта с 360 деревьями. Разница в **0,34 секунды** зависит от периода.
5. **Тест.** Переобучил выбранную модель на 34 395 доставках и сохранил прогнозы до чтения фактического времени тестовых заказов. Результаты за эти даты я уже видел в предыдущей версии проекта. Для независимой оценки нужны новые заказы. Все 612 штормовых доставок теста пришлись на один день. Без них MAE составила 4,985 минуты у ETA и 3,416 у модели.

Для слайда 5 я взял MAE трёх вариантов CatBoost на валидации из ячейки [[41]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=validate). Для перевода в секунды умножил исходные значения на 60 и затем округлил.

| Подбор параметров | Деревьев | Глубина | MAE, мин | MAE, с |
|---|---:|---:|---:|---:|
| GridSearchCV | 240 | 4 | 3,432 | 205,95 |
| Расширение сетки | 360 | 4 | 3,428 | 205,67 |
| Optuna с уточнением | 640 | 3 | 3,422 | 205,33 |

### Как время готовки влияет на прогноз

В ячейке [[44]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=explain_one) я посчитал для каждого признака среднее абсолютное значение SHAP на валидации. Наибольший вклад в прогноз внесли расстояние (5,718 минуты), оценка времени готовки (4,595 минуты) и расстояние с учётом уровня пробок (4,081 минуты).

Число **4,595 минуты** показывает, насколько в среднем оценка готовки сдвигала прогноз в ту или другую сторону. Чтобы узнать, как она повлияла на точность, я переобучил CatBoost без этого признака. Со справочником MAE на валидации оказалась ниже на **0,83 секунды** [[42]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=val_pair).

### Почему в основной модели нет фактического времени готовки

Клиенту нужен прогноз при оформлении заказа. Сколько времени кухня действительно потратила на этот заказ, можно узнать только после приготовления. В данных нет отметки, когда ресторан заполнил поле `restaurant_preparation_time_minutes`. Если подставить итоговую длительность при оформлении, модель получит сведения из будущего. Такое использование поля приведёт к утечке данных даже при разбиении по датам.

После выбора модели я отдельно проверил, что изменилось бы, если бы это время было известно заранее. В ячейке [[42]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=val_pair) я обучил копию CatBoost на тех же 29 403 доставках. В копиях данных заменил только оценку готовки по прошлым заказам на записанное время готовки конкретного заказа.

| На 4 812 доставках валидации | Основная модель со справочником | Фактическое время в эксперименте |
|---|---:|---:|
| MAE, мин | 3,42 | 2,06 |
| Срок завышен более чем на 5 минут | 603 (12,53 %) | 135 (2,81 %) |
| Срок занижен более чем на 5 минут | 558 | 113 |
| Всего ошибок больше 5 минут | 1 161 | 248 |

В эксперименте число крупных завышений снизилось на 468 случаев (77,6 %). Эта копия не участвовала в выборе модели и не применялась на тесте. В трёх строках валидации готовка даже превысила длительность всей доставки. Я сохранил их в обоих вариантах, чтобы сравнить одинаковые заказы.

### Что можно проверить дальше

Предлагаю обучить отдельную модель на завершённых заказах ресторана и передавать её прогноз времени готовки в CatBoost вместо медианы. Для каждого заказа при обучении такой прогноз нужно получать только по более ранним данным. На новых заказах я бы сравнил MAE двух вариантов. Отдельную модель готовки я пока не обучал. Результат 2,06 минуты относится только к эксперименту с фактическим временем.

## Где проверить цифры из презентации

Номера ячеек совпадают с [сохранённым ноутбуком](delivery.ipynb). Ссылки открывают соответствующие ячейки в Colab. Для диапазона ссылка ведёт к первой ячейке.

| Слайд | Что проверить | Где в ноутбуке |
|---|---|---|
| 1. Прогноз времени доставки еды | Тема проекта и ссылка на репозиторий. | [Раздел 1](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=task) |
| 2. Задача и метрика | Средняя ошибка сервиса за 25–30 октября. Сумма абсолютных ошибок составила 55 397 минут на 9 822 доставки. MAE равна 5,64 минуты. | [[47]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=control), [[51]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=business) |
| 3. Что я исправил после предзащиты | Единое разбиение по времени, зазор в 6 часов и 4 812 доставок для валидации. Проверка признаков и расширение сетки параметров. | [Раздел 18](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=feedback), [[4]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=calendar), [[11–12]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=windows), [[19–27]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=grid_space), [[41]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=validate) |
| 4. Сравнение девяти алгоритмов по MAE, мин | 19 вариантов. Ошибки на обучении, среднее и разброс по дням за 7–11 октября, результат на валидации. | [[11–12]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=windows), [[28–29]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=candidates), [[41]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=validate) |
| 5. Почему я выбрал CatBoost с 640 деревьями | MAE в минутах и секундах для 240, 360 и 640 деревьев. Сравнение моделей с 360 и 640 деревьями на разных датах. | [[19–30]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=grid_space), [[38]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=stability), [[41–42]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=validate) |
| 6. Как время готовки влияет на прогноз | Оценка по прошлым заказам, вклад трёх признаков по SHAP и отдельный эксперимент с фактическим временем готовки. | [[8–10]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=fields), [[44]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=explain_one), [[42]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=val_pair) |
| 7. Сравнение с сервисом за 25–30 октября | MAE сервиса и CatBoost на 9 822 доставках, доля ошибок больше 5 минут и величина завышений. | [[46–47]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=predict_holdout), [[51]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=business) |
| 8. Выводы и рекомендации | На тысячу доставок у CatBoost примерно на 160 крупных ошибок меньше. Отдельную модель для прогноза времени готовки я предлагаю проверить в будущем. | [[51]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=business), [[42]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=val_pair) |

## Как запустить

В [Colab](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb) выберите «Среда выполнения → Выполнить все». Ячейки [[1–2]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=packages) проверяют зависимости и подключают библиотеки. В Colab ноутбук открывается без файлов из `results/`. Чтобы воспользоваться сохранёнными журналами, загрузите их в папку `results/` до запуска.

Локально я использовал Python 3.12.14 и [эти версии библиотек](requirements.txt). В папке проекта выполните `python -m venv .venv`. Активируйте окружение через `source .venv/bin/activate` в Linux или macOS, в Windows PowerShell — `.\.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Откройте `delivery.ipynb` и выполните ячейки сверху вниз. Ячейка [[3]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=download) скачивает данные с Kaggle и проверяет SHA-256. Если загрузка недоступна, положите CSV версии 1 в `data/food_delivery_orders_dataset.csv`.

По умолчанию [[24]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=broad_run) читает [журнал поиска](results/search.csv), а [[27]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=refine) — [журнал уточнений](results/focus.csv). Если файла нет, соответствующий этап выполняется заново. Для полного пересчёта установите `use_logs = False` в [[24]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=broad_run) перед запуском. Это особенно важно при изменении условий поиска. Остальные этапы, включая обучение финальной модели, выполняются заново в обоих случаях.

Результаты записываются в `results/`. Для сверки подойдут `cv.csv`, `validation.csv` и `totals.csv`, которые появятся после запуска. В [receipt.json](results/receipt.json) записаны имя модели, число прогнозов и контрольные суммы файлов. Время выполнения и контрольная сумма заново обученной модели могут отличаться.

### Пример без повторного обучения

Понадобится [сохранённая модель со справочником](results/delivery.joblib). Загружайте только доверенные файлы joblib. Выполните [[1]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=packages), [[2]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=libs) и [[9]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=inference) с функциями `derive` и `predict`, затем в новой ячейке запустите пример.

```python
bundle = joblib.load('results/delivery.joblib')
order = pd.DataFrame([{
    'order_timestamp': '2025-11-01 13:15',
    'items_count': 3,
    'restaurant_type': 'Cafe',
    'distance_km': 2.0,
    'weather': 'Clear',
    'traffic_level': 'Medium'
}])
print(round(predict(bundle, order)[0], 2))
```

Для этого заказа получается **19,59 минуты**. В ячейке [[52]](https://colab.research.google.com/github/dzhas99/urfu/blob/main/delivery.ipynb#scrollTo=example) сравниваю два заказа на 2 и 12 км и проверяю обработку ошибок во входных данных.

## Источник данных

Razan Ihab, [Food Delivery Orders & ETA Logistics Dataset](https://www.kaggle.com/datasets/razanihababdellatif/food-delivery-orders-and-eta-logistics-dataset), версия 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Исходный CSV не изменён. Признаки, прогнозы и сводные таблицы рассчитаны в ноутбуке.
