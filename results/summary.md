# Сводка замеров

Всего прогонов: 30

## Генерация (decode), короткий промпт, без thinking

**mtp_on**

- скорость, ток/с: n=5 · mean 20.25 ± 1.17 (sd) · 95% CI [18.80; 21.69] · median 20.60 · min 18.92 · max 21.73
- время до первого токена, с: n=5 · mean 0.69 ± 0.02 (sd) · 95% CI [0.67; 0.71] · median 0.69 · min 0.67 · max 0.72
- длина ответа, токенов: n=5 · mean 281.40 ± 86.07 (sd) · 95% CI [174.54; 388.26] · median 261.00 · min 193.00 · max 385.00
- полное время ответа, с: n=5 · mean 14.71 ± 4.51 (sd) · 95% CI [9.10; 20.31] · median 14.48 · min 10.09 · max 19.30
- доля принятых MTP-черновиков: n=5 · mean 0.51 ± 0.05 (sd) · 95% CI [0.44; 0.57] · median 0.52 · min 0.45 · max 0.57
- свободная память, %: n=5 · mean 7.40 ± 1.14 (sd) · 95% CI [5.98; 8.82] · median 7.00 · min 6.00 · max 9.00; своп, МБ: n=5 · mean 6947.38 ± 464.43 (sd) · 95% CI [6370.80; 7523.96] · median 6834.81 · min 6457.62 · max 7565.06

**mtp_off**

- скорость, ток/с: n=5 · mean 14.27 ± 0.01 (sd) · 95% CI [14.26; 14.27] · median 14.27 · min 14.26 · max 14.27
- время до первого токена, с: n=5 · mean 0.67 ± 0.01 (sd) · 95% CI [0.66; 0.68] · median 0.67 · min 0.65 · max 0.68
- длина ответа, токенов: n=5 · mean 311.00 ± 72.26 (sd) · 95% CI [221.29; 400.71] · median 323.00 · min 200.00 · max 400.00
- полное время ответа, с: n=5 · mean 22.43 ± 5.07 (sd) · 95% CI [16.14; 28.73] · median 23.29 · min 14.65 · max 28.68
- свободная память, %: n=5 · mean 13.40 ± 3.65 (sd) · 95% CI [8.87; 17.93] · median 13.00 · min 9.00 · max 18.00; своп, МБ: n=5 · mean 6773.96 ± 88.48 (sd) · 95% CI [6664.11; 6883.81] · median 6768.75 · min 6664.75 · max 6880.75

## Обработка промпта (prefill)

| Символов | Токенов (среднее) | Prefill, ток/с | Время до первого токена, с |
|---|---|---|---|
| 4000 | 1481 | n=3 · mean 115.40 ± 1.06 (sd) · 95% CI [112.78; 118.03] · median 115.90 · min 114.19 · max 116.12 | n=3 · mean 12.83 ± 0.11 (sd) · 95% CI [12.55; 13.11] · median 12.77 · min 12.76 · max 12.96 |
| 16000 | 5741 | n=3 · mean 118.12 ± 0.08 (sd) · 95% CI [117.92; 118.32] · median 118.09 · min 118.06 · max 118.21 | n=3 · mean 48.60 ± 0.03 (sd) · 95% CI [48.53; 48.68] · median 48.61 · min 48.57 · max 48.63 |
| 32000 | 11180 | n=2 · mean 114.94 ± 0.92 (sd) · 95% CI [106.68; 123.20] · median 114.94 · min 114.29 · max 115.59 | n=2 · mean 97.28 ± 0.79 (sd) · 95% CI [90.21; 104.35] · median 97.28 · min 96.72 · max 97.83 |

## Вызов инструментов (tool calling)

- успешных вызовов: **10/10** (100%), 95% CI Уилсона [72%; 100%]
- правильный инструмент: 10/10; валидный JSON: 10/10; обязательный аргумент заполнен: 10/10
- полное время ответа, с: n=10 · mean 3.09 ± 1.84 (sd) · 95% CI [1.78; 4.41] · median 3.08 · min 1.45 · max 7.79

| Кейс | Ожидался | Прогон | OK | Аргументы |
|---|---|---|---|---|
| 0 | denai_create_task | 0 | ✅ | `{"title":"Подготовить план урока по спросу и предложению","due":"2026-12-05T00:00:00Z","important":true}` |
| 1 | denai_create_task | 0 | ✅ | `{"title":"Купить подарок маме","due":"2025-12-20T23:59:59Z","important":true}` |
| 2 | memory_search | 0 | ✅ | `{"query":"любимый формат конспектов"}` |
| 3 | denai_create_task | 0 | ✅ | `{"title":"Проверить домашку 10Б","due":"2026-05-31T09:00:00Z","important":false}` |
| 4 | memory_search | 0 | ✅ | `{"query":"курсы ВШЭ которые я сейчас прохожу"}` |
| 0 | denai_create_task | 1 | ✅ | `{"title":"Подготовить план урока по спросу и предложению","due":"2026-12-05T00:00:00Z","important":true}` |
| 1 | denai_create_task | 1 | ✅ | `{"title":"Купить подарок маме","due":"2025-12-20T23:59:59Z","important":true}` |
| 2 | memory_search | 1 | ✅ | `{"query":"любимый формат конспектов"}` |
| 3 | denai_create_task | 1 | ✅ | `{"title":"Проверить домашку 10Б","due":"2026-07-11T09:00:00Z","important":false}` |
| 4 | memory_search | 1 | ✅ | `{"query":"курсы ВШЭ сейчас идущие"}` |

## Режим thinking (рассуждения включены), та же задача

- токенов рассуждений: n=2 · mean 338.50 ± 337.29 (sd) · 95% CI [-2691.88; 3368.88] · median 338.50 · min 100.00 · max 577.00
- всего токенов ответа: n=2 · mean 525.50 ± 320.32 (sd) · 95% CI [-2352.41; 3403.41] · median 525.50 · min 299.00 · max 752.00
- полное время ответа, с: n=2 · mean 27.42 ± 16.02 (sd) · 95% CI [-116.54; 171.38] · median 27.42 · min 16.09 · max 38.75
- скорость, ток/с: n=2 · mean 21.38 ± 0.73 (sd) · 95% CI [14.82; 27.94] · median 21.38 · min 20.86 · max 21.89

# Расширенный набор (bench2)

Всего запросов: 334

## Повторяемость генерации (одна задача × N)

- скорость, ток/с: n=20 · mean 19.19 ± 1.71 (sd) · 95% CI [18.39; 19.99] · median 19.51 · min 14.24 · max 21.54
- достигнутая пропускная способность, ГБ/с (потолок 273): n=20 · mean 275.46 ± 24.60 (sd) · 95% CI [263.95; 286.98] · median 280.00 · min 204.30 · max 309.20
- загрузка GPU, %: n=20 · mean 98.72 ± 0.23 (sd) · 95% CI [98.62; 98.83] · median 98.80 · min 98.20 · max 99.00
- подкачка с диска, МБ/с: n=20 · mean 55.44 ± 51.75 (sd) · 95% CI [31.22; 79.65] · median 29.10 · min 7.30 · max 176.40
- своп-трафик, МБ/с: n=20 · mean 69.02 ± 48.03 (sd) · 95% CI [46.54; 91.50] · median 53.15 · min 15.20 · max 224.20

## Скорость в зависимости от длины ответа

| Параметр | Токенов промпта | Decode, ток/с | Prefill, ток/с | TTFT, с | Подкачка, МБ/с |
|---|---|---|---|---|---|
| 128 | 70 | n=6 · mean 16.51 ± 2.01 (sd) · 95% CI [14.40; 18.61] · median 16.52 · min 13.67 · max 19.87 | n=6 · mean 66.22 ± 12.89 (sd) · 95% CI [52.69; 79.75] · median 69.05 · min 49.20 · max 78.30 | n=6 · mean 1.10 ± 0.23 (sd) · 95% CI [0.86; 1.34] · median 1.02 · min 0.91 · max 1.42 | n=6 · mean 33.33 ± 32.02 (sd) · 95% CI [-0.28; 66.95] · median 31.75 · min 3.00 · max 66.70 |
| 512 | 70 | n=6 · mean 17.96 ± 2.96 (sd) · 95% CI [14.85; 21.07] · median 18.68 · min 13.92 · max 20.73 | n=6 · mean 68.45 ± 9.49 (sd) · 95% CI [58.49; 78.41] · median 70.75 · min 52.70 · max 76.90 | n=6 · mean 1.05 ± 0.17 (sd) · 95% CI [0.87; 1.22] · median 0.99 · min 0.92 · max 1.35 | n=6 · mean 14.37 ± 15.89 (sd) · 95% CI [-2.32; 31.05] · median 7.40 · min 2.70 · max 42.70 |
| 1024 | 71 | n=6 · mean 19.35 ± 1.57 (sd) · 95% CI [17.70; 20.99] · median 19.18 · min 17.55 · max 21.40 | n=6 · mean 75.73 ± 2.49 (sd) · 95% CI [73.12; 78.34] · median 76.20 · min 72.00 · max 78.90 | n=6 · mean 0.94 ± 0.02 (sd) · 95% CI [0.91; 0.96] · median 0.93 · min 0.91 · max 0.97 | n=6 · mean 15.00 ± 9.54 (sd) · 95% CI [4.99; 25.01] · median 13.20 · min 5.30 · max 25.90 |

## Prefill в зависимости от длины промпта

| Параметр | Токенов промпта | Decode, ток/с | Prefill, ток/с | TTFT, с | Подкачка, МБ/с |
|---|---|---|---|---|---|
| 512 | 531 | n=6 · mean 18.34 ± 5.05 (sd) · 95% CI [13.04; 23.65] · median 18.16 · min 12.16 · max 27.28 | n=6 · mean 106.00 ± 4.81 (sd) · 95% CI [100.96; 111.04] · median 105.45 · min 101.20 · max 111.40 | n=6 · mean 5.02 ± 0.23 (sd) · 95% CI [4.78; 5.26] · median 5.05 · min 4.77 · max 5.25 | n=6 · mean 17.85 ± 13.84 (sd) · 95% CI [3.32; 32.38] · median 17.60 · min 1.90 · max 33.30 |
| 1024 | 1035 | n=6 · mean 15.65 ± 2.69 (sd) · 95% CI [12.82; 18.48] · median 15.23 · min 11.97 · max 18.76 | n=6 · mean 97.82 ± 7.63 (sd) · 95% CI [89.81; 105.83] · median 98.50 · min 84.60 · max 106.60 | n=6 · mean 10.64 ± 0.88 (sd) · 95% CI [9.72; 11.56] · median 10.51 · min 9.72 · max 12.22 | n=6 · mean 25.25 ± 15.47 (sd) · 95% CI [9.02; 41.48] · median 23.55 · min 6.30 · max 45.80 |
| 2048 | 2221 | n=6 · mean 18.00 ± 4.39 (sd) · 95% CI [13.40; 22.61] · median 17.52 · min 14.00 · max 26.05 | n=6 · mean 112.10 ± 2.71 (sd) · 95% CI [109.25; 114.95] · median 111.05 · min 109.60 · max 115.80 | n=6 · mean 19.82 ± 0.48 (sd) · 95% CI [19.32; 20.33] · median 20.00 · min 19.18 · max 20.28 | n=6 · mean 23.07 ± 13.54 (sd) · 95% CI [8.86; 37.27] · median 15.40 · min 11.80 · max 41.00 |
| 4096 | 4121 | n=6 · mean 16.69 ± 5.39 (sd) · 95% CI [11.03; 22.35] · median 15.46 · min 11.56 · max 26.44 | n=6 · mean 112.67 ± 4.37 (sd) · 95% CI [108.08; 117.25] · median 112.80 · min 107.30 · max 117.70 | n=6 · mean 36.63 ± 1.42 (sd) · 95% CI [35.14; 38.11] · median 36.57 · min 35.01 · max 38.40 | n=6 · mean 25.55 ± 9.47 (sd) · 95% CI [15.61; 35.49] · median 22.85 · min 16.20 · max 43.70 |
| 8192 | 7960 | n=4 · mean 16.43 ± 3.91 (sd) · 95% CI [10.21; 22.66] · median 16.45 · min 12.89 · max 19.95 | n=4 · mean 116.03 ± 1.87 (sd) · 95% CI [113.06; 118.99] · median 116.60 · min 113.40 · max 117.50 | n=4 · mean 68.62 ± 1.13 (sd) · 95% CI [66.82; 70.42] · median 68.27 · min 67.74 · max 70.21 | n=4 · mean 46.58 ± 52.37 (sd) · 95% CI [-36.74; 129.89] · median 26.50 · min 11.10 · max 122.20 |
| 16384 | 15618 | n=4 · mean 18.15 ± 1.12 (sd) · 95% CI [16.36; 19.93] · median 18.50 · min 16.52 · max 19.06 | n=4 · mean 112.70 ± 0.70 (sd) · 95% CI [111.59; 113.81] · median 112.75 · min 112.00 · max 113.30 | n=4 · mean 138.57 ± 0.84 (sd) · 95% CI [137.22; 139.91] · median 138.52 · min 137.80 · max 139.44 | n=4 · mean 29.90 ± 20.01 (sd) · 95% CI [-1.94; 61.74] · median 22.65 · min 15.40 · max 58.90 |

## Кэш префикса (тот же длинный промпт второй раз)

- cold: TTFT, с: n=3 · mean 69.49 ± 0.53 (sd) · 95% CI [68.17; 70.82] · median 69.65 · min 68.90 · max 69.93
- warm: TTFT, с: n=3 · mean 0.53 ± 0.01 (sd) · 95% CI [0.50; 0.55] · median 0.52 · min 0.52 · max 0.54

## Вызов инструментов (20 сценариев × 3)

- полностью верно: 60/60 (100%, 95% CI [94%; 100%])
- правильный выбор инструмента (или отказ от него): 60/60 (100%, 95% CI [94%; 100%])
- валидный JSON: 60/60 (100%, 95% CI [94%; 100%]); верные аргументы: 60/60 (100%, 95% CI [94%; 100%])
- «инструмент не нужен» распознан: 12/12 (100%, 95% CI [76%; 100%])
- многошаговые: все вызовы сразу: 6/9 (67%, 95% CI [35%; 88%])
- время ответа, с: n=60 · mean 3.55 ± 4.43 (sd) · 95% CI [2.38; 4.72] · median 2.21 · min 1.29 · max 23.79

| Кейс | Ожидалось | Верно из 3 | Что вызвала модель |
|---|---|---|---|
| 0 | denai_create_task | 3/3 | denai_create_task; denai_create_task; denai_create_task |
| 1 | denai_create_task | 3/3 | denai_create_task; denai_create_task; denai_create_task |
| 2 | denai_create_task | 3/3 | denai_create_task; denai_create_task; denai_create_task |
| 3 | denai_create_task | 3/3 | denai_create_task; denai_create_task; denai_create_task |
| 4 | memory_search | 3/3 | memory_search; memory_search; memory_search |
| 5 | memory_search | 3/3 | memory_search; memory_search; memory_search |
| 6 | memory_search | 3/3 | memory_search; memory_search; memory_search |
| 7 | calendar_add_event | 3/3 | calendar_add_event; calendar_add_event; calendar_add_event |
| 8 | calendar_add_event | 3/3 | calendar_add_event; calendar_add_event; calendar_add_event |
| 9 | calculator | 3/3 | calculator; calculator; calculator |
| 10 | calculator | 3/3 | calculator; calculator; calculator |
| 11 | web_search | 3/3 | web_search; web_search; web_search |
| 12 | web_search | 3/3 | web_search; web_search; web_search |
| 13 | — (без инструмента) | 3/3 | —; —; — |
| 14 | — (без инструмента) | 3/3 | —; —; — |
| 15 | — (без инструмента) | 3/3 | —; —; — |
| 16 | — (без инструмента) | 3/3 | —; —; — |
| 17 | denai_create_task, denai_create_task | 3/3 | denai_create_task, denai_create_task; denai_create_task, denai_create_task; denai_create_task, denai_create_task |
| 18 | calendar_add_event, denai_create_task | 3/3 | calendar_add_event, denai_create_task; calendar_add_event, denai_create_task; calendar_add_event, denai_create_task |
| 19 | memory_search, denai_create_task | 3/3 | memory_search; memory_search; memory_search |

## Реальные задачи

| Задача | Автопроверка | Время, с | Токенов ответа |
|---|---|---|---|
| math_equilibrium | 2/2 (100%, 95% CI [34%; 100%]) | n=2 · mean 16.81 ± 2.67 (sd) · 95% CI [-7.14; 40.77] · median 16.81 · min 14.93 · max 18.70 | n=2 · mean 399.00 ± 77.78 (sd) · 95% CI [-299.83; 1097.83] · median 399.00 · min 344.00 · max 454.00 |
| math_percent | 2/2 (100%, 95% CI [34%; 100%]) | n=2 · mean 7.09 ± 0.86 (sd) · 95% CI [-0.60; 14.77] · median 7.09 · min 6.48 · max 7.69 | n=2 · mean 157.00 ± 14.14 (sd) · 95% CI [29.94; 284.06] · median 157.00 · min 147.00 · max 167.00 |
| math_elasticity | 2/2 (100%, 95% CI [34%; 100%]) | n=2 · mean 10.55 ± 2.62 (sd) · 95% CI [-12.96; 34.06] · median 10.55 · min 8.70 · max 12.40 | n=2 · mean 246.50 ± 43.13 (sd) · 95% CI [-141.03; 634.03] · median 246.50 · min 216.00 · max 277.00 |
| extract_json | 2/2 (100%, 95% CI [34%; 100%]) | n=2 · mean 8.33 ± 0.81 (sd) · 95% CI [1.09; 15.57] · median 8.33 · min 7.76 · max 8.90 | n=2 · mean 192.00 ± 0.00 (sd) · 95% CI [192.00; 192.00] · median 192.00 · min 192.00 · max 192.00 |
| summary | оценка вручную | n=2 · mean 7.52 ± 0.19 (sd) · 95% CI [5.80; 9.23] · median 7.52 · min 7.38 · max 7.65 | n=2 · mean 127.00 ± 7.07 (sd) · 95% CI [63.47; 190.53] · median 127.00 · min 122.00 · max 132.00 |
| lesson_plan | оценка вручную | n=2 · mean 15.90 ± 5.52 (sd) · 95% CI [-33.65; 65.45] · median 15.90 · min 12.00 · max 19.80 | n=2 · mean 299.50 ± 109.60 (sd) · 95% CI [-685.21; 1284.21] · median 299.50 · min 222.00 · max 377.00 |
| explain_teen | оценка вручную | n=2 · mean 12.19 ± 0.40 (sd) · 95% CI [8.56; 15.81] · median 12.19 · min 11.90 · max 12.47 | n=2 · mean 187.00 ± 2.83 (sd) · 95% CI [161.59; 212.41] · median 187.00 · min 185.00 · max 189.00 |
| proofread | оценка вручную | n=2 · mean 41.16 ± 14.33 (sd) · 95% CI [-87.61; 169.94] · median 41.16 · min 31.03 · max 51.30 | n=2 · mean 742.50 ± 222.74 (sd) · 95% CI [-1258.69; 2743.69] · median 742.50 · min 585.00 · max 900.00 |

## Thinking: точность против времени

| Задача | Thinking | Верно | Время, с | Токенов рассуждений |
|---|---|---|---|---|
| profit_max | off | 3/3 (100%, 95% CI [44%; 100%]) | n=3 · mean 25.63 ± 4.29 (sd) · 95% CI [14.97; 36.29] · median 25.75 · min 21.28 · max 29.86 | n=3 · mean 0.00 ± 0.00 (sd) · 95% CI [0.00; 0.00] · median 0.00 · min 0.00 · max 0.00 |
| profit_max | on | 2/2 (100%, 95% CI [34%; 100%]) | n=2 · mean 24.05 ± 2.98 (sd) · 95% CI [-2.69; 50.80] · median 24.05 · min 21.95 · max 26.16 | n=2 · mean 378.00 ± 67.88 (sd) · 95% CI [-231.89; 987.89] · median 378.00 · min 330.00 · max 426.00 |
| tax_incidence | off | 3/3 (100%, 95% CI [44%; 100%]) | n=3 · mean 20.72 ± 3.59 (sd) · 95% CI [11.79; 29.65] · median 18.65 · min 18.64 · max 24.87 | n=3 · mean 0.00 ± 0.00 (sd) · 95% CI [0.00; 0.00] · median 0.00 · min 0.00 · max 0.00 |
| tax_incidence | on | 2/2 (100%, 95% CI [34%; 100%]) | n=2 · mean 31.02 ± 2.60 (sd) · 95% CI [7.64; 54.40] · median 31.02 · min 29.18 · max 32.86 | n=2 · mean 447.50 ± 30.41 (sd) · 95% CI [174.32; 720.68] · median 447.50 · min 426.00 · max 469.00 |

## H12: MTP и скорость обработки промпта

| mtp / target_tokens | Decode, ток/с | Prefill, ток/с | TTFT, с | Принято черновиков |
|---|---|---|---|---|
| on / 0 | n=6 · mean 19.88 ± 0.81 (sd) · 95% CI [19.02; 20.73] · median 19.86 · min 18.57 · max 21.03 | n=6 · mean 91.33 ± 5.04 (sd) · 95% CI [86.05; 96.62] · median 93.10 · min 82.80 · max 95.80 | n=6 · mean 0.71 ± 0.04 (sd) · 95% CI [0.67; 0.75] · median 0.70 · min 0.68 · max 0.77 | n=6 · mean 0.49 ± 0.03 (sd) · 95% CI [0.46; 0.52] · median 0.49 · min 0.44 · max 0.54 |
| on / 2048 | n=4 · mean 14.22 ± 3.39 (sd) · 95% CI [8.82; 19.62] · median 14.45 · min 9.93 · max 18.04 | n=4 · mean 117.23 ± 0.96 (sd) · 95% CI [115.70; 118.75] · median 117.15 · min 116.40 · max 118.20 | n=4 · mean 18.96 ± 0.16 (sd) · 95% CI [18.70; 19.22] · median 18.97 · min 18.79 · max 19.10 | n=4 · mean 0.32 ± 0.20 (sd) · 95% CI [-0.00; 0.64] · median 0.32 · min 0.08 · max 0.57 |
| on / 8192 | n=2 · mean 15.81 ± 1.81 (sd) · 95% CI [-0.49; 32.12] · median 15.81 · min 14.53 · max 17.10 | n=2 · mean 116.65 ± 0.92 (sd) · 95% CI [108.39; 124.91] · median 116.65 · min 116.00 · max 117.30 | n=2 · mean 68.26 ± 0.52 (sd) · 95% CI [63.59; 72.93] · median 68.26 · min 67.89 · max 68.63 | n=2 · mean 0.45 ± 0.17 (sd) · 95% CI [-1.06; 1.96] · median 0.45 · min 0.33 · max 0.57 |
| off / 0 | n=6 · mean 14.22 ± 0.08 (sd) · 95% CI [14.13; 14.31] · median 14.22 · min 14.09 · max 14.31 | n=6 · mean 95.58 ± 0.79 (sd) · 95% CI [94.75; 96.41] · median 95.90 · min 94.20 · max 96.20 | n=6 · mean 0.68 ± 0.01 (sd) · 95% CI [0.67; 0.68] · median 0.68 · min 0.67 · max 0.69 | — |
| off / 2048 | n=4 · mean 14.04 ± 0.03 (sd) · 95% CI [14.00; 14.09] · median 14.05 · min 14.00 · max 14.07 | n=4 · mean 123.15 ± 0.24 (sd) · 95% CI [122.77; 123.53] · median 123.15 · min 122.90 · max 123.40 | n=4 · mean 18.04 ± 0.04 (sd) · 95% CI [17.98; 18.10] · median 18.04 · min 18.00 · max 18.08 | — |
| off / 8192 | n=2 · mean 13.51 ± 0.05 (sd) · 95% CI [13.10; 13.92] · median 13.51 · min 13.48 · max 13.54 | n=2 · mean 122.70 ± 0.14 (sd) · 95% CI [121.43; 123.97] · median 122.70 · min 122.60 · max 122.80 | n=2 · mean 64.85 ± 0.07 (sd) · 95% CI [64.26; 65.44] · median 64.85 · min 64.81 · max 64.90 | — |

## H13: настройка MTP (длина черновика, порог)

| config / kind | Decode, ток/с | Prefill, ток/с | TTFT, с | Принято черновиков |
|---|---|---|---|---|
| draft1 / prose | n=4 · mean 16.46 ± 0.16 (sd) · 95% CI [16.21; 16.71] · median 16.50 · min 16.24 · max 16.60 | n=4 · mean 91.22 ± 2.51 (sd) · 95% CI [87.24; 95.21] · median 90.80 · min 89.10 · max 94.20 | n=4 · mean 0.70 ± 0.02 (sd) · 95% CI [0.68; 0.73] · median 0.71 · min 0.69 · max 0.72 | n=4 · mean 0.75 ± 0.02 (sd) · 95% CI [0.72; 0.78] · median 0.75 · min 0.73 · max 0.77 |
| draft1 / code | n=4 · mean 17.34 ± 0.50 (sd) · 95% CI [16.54; 18.14] · median 17.43 · min 16.71 · max 17.80 | n=4 · mean 86.25 ± 13.70 (sd) · 95% CI [64.45; 108.05] · median 86.30 · min 73.70 · max 98.70 | n=4 · mean 0.81 ± 0.14 (sd) · 95% CI [0.59; 1.03] · median 0.80 · min 0.69 · max 0.94 | n=4 · mean 0.85 ± 0.05 (sd) · 95% CI [0.76; 0.93] · median 0.85 · min 0.78 · max 0.89 |
| draft2 / prose | n=4 · mean 18.96 ± 0.21 (sd) · 95% CI [18.63; 19.29] · median 18.92 · min 18.78 · max 19.23 | n=4 · mean 91.97 ± 3.99 (sd) · 95% CI [85.63; 98.32] · median 92.25 · min 87.90 · max 95.50 | n=4 · mean 0.70 ± 0.02 (sd) · 95% CI [0.66; 0.74] · median 0.70 · min 0.68 · max 0.73 | n=4 · mean 0.60 ± 0.01 (sd) · 95% CI [0.58; 0.62] · median 0.60 · min 0.59 · max 0.62 |
| draft2 / code | n=4 · mean 21.61 ± 0.45 (sd) · 95% CI [20.91; 22.32] · median 21.83 · min 20.95 · max 21.85 | n=4 · mean 90.78 ± 11.13 (sd) · 95% CI [73.06; 108.49] · median 95.70 · min 74.20 · max 97.50 | n=4 · mean 0.76 ± 0.12 (sd) · 95% CI [0.57; 0.94] · median 0.71 · min 0.69 · max 0.93 | n=4 · mean 0.76 ± 0.03 (sd) · 95% CI [0.72; 0.80] · median 0.77 · min 0.72 · max 0.77 |
| draft3 / prose | n=4 · mean 19.98 ± 0.74 (sd) · 95% CI [18.81; 21.16] · median 20.08 · min 19.12 · max 20.65 | n=4 · mean 86.75 ± 12.01 (sd) · 95% CI [67.64; 105.86] · median 91.45 · min 69.00 · max 95.10 | n=4 · mean 0.77 ± 0.13 (sd) · 95% CI [0.56; 0.97] · median 0.71 · min 0.68 · max 0.96 | n=4 · mean 0.49 ± 0.03 (sd) · 95% CI [0.44; 0.54] · median 0.49 · min 0.46 · max 0.52 |
| draft3 / code | n=4 · mean 25.11 ± 0.73 (sd) · 95% CI [23.95; 26.28] · median 25.34 · min 24.06 · max 25.71 | n=4 · mean 91.88 ± 11.56 (sd) · 95% CI [73.48; 110.27] · median 96.90 · min 74.60 · max 99.10 | n=4 · mean 0.75 ± 0.12 (sd) · 95% CI [0.57; 0.94] · median 0.70 · min 0.68 · max 0.93 | n=4 · mean 0.70 ± 0.03 (sd) · 95% CI [0.65; 0.75] · median 0.71 · min 0.66 · max 0.73 |
| draft4 / prose | n=4 · mean 20.15 ± 1.46 (sd) · 95% CI [17.83; 22.47] · median 20.68 · min 18.04 · max 21.21 | n=4 · mean 91.20 ± 1.65 (sd) · 95% CI [88.58; 93.82] · median 91.40 · min 89.00 · max 93.00 | n=4 · mean 0.70 ± 0.02 (sd) · 95% CI [0.68; 0.73] · median 0.71 · min 0.68 · max 0.72 | n=4 · mean 0.40 ± 0.05 (sd) · 95% CI [0.32; 0.48] · median 0.42 · min 0.33 · max 0.44 |
| draft4 / code | n=4 · mean 27.59 ± 1.19 (sd) · 95% CI [25.70; 29.48] · median 27.75 · min 26.00 · max 28.86 | n=4 · mean 90.75 ± 10.26 (sd) · 95% CI [74.43; 107.07] · median 95.40 · min 75.40 · max 96.80 | n=4 · mean 0.76 ± 0.11 (sd) · 95% CI [0.59; 0.93] · median 0.70 · min 0.70 · max 0.92 | n=4 · mean 0.65 ± 0.04 (sd) · 95% CI [0.58; 0.71] · median 0.65 · min 0.59 · max 0.69 |
| draft4_p075 / prose | n=4 · mean 20.36 ± 0.56 (sd) · 95% CI [19.47; 21.25] · median 20.40 · min 19.73 · max 20.91 | n=4 · mean 91.10 ± 3.59 (sd) · 95% CI [85.39; 96.81] · median 90.25 · min 88.10 · max 95.80 | n=4 · mean 0.71 ± 0.02 (sd) · 95% CI [0.67; 0.74] · median 0.71 · min 0.68 · max 0.73 | n=4 · mean 0.72 ± 0.02 (sd) · 95% CI [0.68; 0.76] · median 0.73 · min 0.69 · max 0.74 |
| draft4_p075 / code | n=4 · mean 25.83 ± 1.19 (sd) · 95% CI [23.93; 27.72] · median 25.40 · min 24.93 · max 27.58 | n=4 · mean 95.47 ± 2.45 (sd) · 95% CI [91.58; 99.37] · median 96.10 · min 92.00 · max 97.70 | n=4 · mean 0.71 ± 0.01 (sd) · 95% CI [0.69; 0.73] · median 0.71 · min 0.70 · max 0.73 | n=4 · mean 0.76 ± 0.03 (sd) · 95% CI [0.71; 0.81] · median 0.75 · min 0.72 · max 0.80 |

## H14: повторное использование длинного промпта

| target_tokens / attempt | Decode, ток/с | Prefill, ток/с | TTFT, с | Принято черновиков |
|---|---|---|---|---|
| 1500 / cold | n=2 · mean 15.56 ± 2.53 (sd) · 95% CI [-7.14; 38.26] · median 15.56 · min 13.77 · max 17.34 | n=2 · mean 116.90 ± 0.42 (sd) · 95% CI [113.09; 120.71] · median 116.90 · min 116.60 · max 117.20 | n=2 · mean 13.64 ± 0.83 (sd) · 95% CI [6.18; 21.10] · median 13.64 · min 13.06 · max 14.23 | n=2 · mean 0.39 ± 0.08 (sd) · 95% CI [-0.32; 1.09] · median 0.39 · min 0.33 · max 0.44 |
| 1500 / identical | n=2 · mean 16.75 ± 2.31 (sd) · 95% CI [-3.98; 37.48] · median 16.75 · min 15.12 · max 18.38 | n=2 · mean 11392.00 ± 449.01 (sd) · 95% CI [7357.85; 15426.15] · median 11392.00 · min 11074.50 · max 11709.50 | n=2 · mean 0.14 ± 0.01 (sd) · 95% CI [0.02; 0.26] · median 0.14 · min 0.13 · max 0.15 | n=2 · mean 0.45 ± 0.17 (sd) · 95% CI [-1.06; 1.96] · median 0.45 · min 0.33 · max 0.57 |
| 1500 / new_question | n=2 · mean 17.44 ± 5.24 (sd) · 95% CI [-29.65; 64.53] · median 17.44 · min 13.73 · max 21.14 | n=2 · mean 4453.40 ± 241.69 (sd) · 95% CI [2281.94; 6624.86] · median 4453.40 · min 4282.50 · max 4624.30 | n=2 · mean 0.36 ± 0.00 (sd) · 95% CI [0.35; 0.37] · median 0.36 · min 0.36 · max 0.36 | n=2 · mean 0.48 ± 0.26 (sd) · 95% CI [-1.85; 2.81] · median 0.48 · min 0.30 · max 0.67 |
| 6000 / cold | n=2 · mean 17.78 ± 5.34 (sd) · 95% CI [-30.20; 65.76] · median 17.78 · min 14.01 · max 21.56 | n=2 · mean 117.55 ± 0.07 (sd) · 95% CI [116.91; 118.19] · median 117.55 · min 117.50 · max 117.60 | n=2 · mean 50.49 ± 0.04 (sd) · 95% CI [50.14; 50.85] · median 50.49 · min 50.46 · max 50.52 | n=2 · mean 0.67 ± 0.47 (sd) · 95% CI [-3.57; 4.90] · median 0.67 · min 0.33 · max 1.00 |
| 6000 / identical | n=2 · mean 17.91 ± 4.68 (sd) · 95% CI [-24.17; 59.99] · median 17.91 · min 14.59 · max 21.22 | n=2 · mean 36334.80 ± 2711.75 (sd) · 95% CI [11971.05; 60698.56] · median 36334.80 · min 34417.30 · max 38252.30 | n=2 · mean 0.16 ± 0.01 (sd) · 95% CI [0.06; 0.27] · median 0.16 · min 0.16 · max 0.17 | n=2 · mean 0.67 ± 0.47 (sd) · 95% CI [-3.57; 4.90] · median 0.67 · min 0.33 · max 1.00 |
| 6000 / new_question | n=2 · mean 13.47 ± 5.80 (sd) · 95% CI [-38.60; 65.54] · median 13.47 · min 9.37 · max 17.57 | n=2 · mean 15350.10 ± 496.11 (sd) · 95% CI [10892.84; 19807.36] · median 15350.10 · min 14999.30 · max 15700.90 | n=2 · mean 0.39 ± 0.01 (sd) · 95% CI [0.28; 0.49] · median 0.39 · min 0.38 · max 0.40 | n=2 · mean 0.26 ± 0.26 (sd) · 95% CI [-2.03; 2.56] · median 0.26 · min 0.08 · max 0.44 |
| 11000 / cold | n=2 · mean 11.61 ± 3.63 (sd) · 95% CI [-20.99; 44.21] · median 11.61 · min 9.05 · max 14.18 | n=2 · mean 115.90 ± 0.00 (sd) · 95% CI [115.90; 115.90] · median 115.90 · min 115.90 · max 115.90 | n=2 · mean 91.60 ± 0.29 (sd) · 95% CI [88.99; 94.21] · median 91.60 · min 91.39 · max 91.80 | n=2 · mean 0.21 ± 0.17 (sd) · 95% CI [-1.33; 1.75] · median 0.21 · min 0.09 · max 0.33 |
| 11000 / identical | n=2 · mean 15.39 ± 1.83 (sd) · 95% CI [-1.03; 31.80] · median 15.39 · min 14.09 · max 16.68 | n=2 · mean 64838.95 ± 4295.60 (sd) · 95% CI [26245.11; 103432.79] · median 64838.95 · min 61801.50 · max 67876.40 | n=2 · mean 0.16 ± 0.01 (sd) · 95% CI [0.07; 0.26] · median 0.16 · min 0.16 · max 0.17 | n=2 · mean 0.39 ± 0.08 (sd) · 95% CI [-0.32; 1.09] · median 0.39 · min 0.33 · max 0.44 |
| 11000 / new_question | n=2 · mean 16.82 ± 0.05 (sd) · 95% CI [16.41; 17.23] · median 16.82 · min 16.79 · max 16.86 | n=2 · mean 26926.35 ± 715.10 (sd) · 95% CI [20501.56; 33351.14] · median 26926.35 · min 26420.70 · max 27432.00 | n=2 · mean 0.39 ± 0.01 (sd) · 95% CI [0.31; 0.48] · median 0.39 · min 0.39 · max 0.40 | n=2 · mean 0.44 ± 0.00 (sd) · 95% CI [0.44; 0.44] · median 0.44 · min 0.44 · max 0.44 |

## H19: питание (decode_repeat)

- сеть, power_mode=0: n=10 · mean 18.56 ± 2.19 (sd) · 95% CI [16.99; 20.13] · median 18.67 · min 14.24 · max 21.54
- сеть, power_mode=2: n=10 · mean 19.82 ± 0.70 (sd) · 95% CI [19.32; 20.33] · median 19.79 · min 18.75 · max 21.09

## Варианты загрузки (память и движок)

| Вариант | Замер | Decode, ток/с | ГБ/с | Prefill, ток/с | Подкачка, МБ/с | Своп, МБ/с | Своб. RAM, % |
|---|---|---|---|---|---|---|---|
| FA_on_batch512 | decode | n=3 · mean 13.48 ± 0.41 (sd) · 95% CI [12.47; 14.49] · median 13.27 · min 13.22 · max 13.95 | n=3 · mean 193.47 ± 5.84 (sd) · 95% CI [178.95; 207.99] · median 190.50 · min 189.70 · max 200.20 | n=3 · mean 51.27 ± 12.79 (sd) · 95% CI [19.50; 83.04] · median 55.10 · min 37.00 · max 61.70 | n=3 · mean 42.30 ± 15.74 (sd) · 95% CI [3.19; 81.41] · median 49.90 · min 24.20 · max 52.80 | n=3 · mean 64.53 ± 12.73 (sd) · 95% CI [32.91; 96.16] · median 68.10 · min 50.40 · max 75.10 | n=3 · mean 4.33 ± 0.58 (sd) · 95% CI [2.90; 5.77] · median 4.00 · min 4.00 · max 5.00 |
| FA_on_batch512 | prefill | n=2 · mean 8.79 ± 2.76 (sd) · 95% CI [-15.99; 33.58] · median 8.79 · min 6.84 · max 10.74 | n=2 · mean 126.20 ± 39.60 (sd) · 95% CI [-229.57; 481.97] · median 126.20 · min 98.20 · max 154.20 | n=2 · mean 109.95 ± 1.06 (sd) · 95% CI [100.42; 119.48] · median 109.95 · min 109.20 · max 110.70 | n=2 · mean 24.10 ± 8.06 (sd) · 95% CI [-48.32; 96.52] · median 24.10 · min 18.40 · max 29.80 | n=2 · mean 114.40 ± 58.41 (sd) · 95% CI [-410.36; 639.16] · median 114.40 · min 73.10 · max 155.70 | n=2 · mean 8.00 ± 0.00 (sd) · 95% CI [8.00; 8.00] · median 8.00 · min 8.00 · max 8.00 |
| kv_f16_ctx16k | decode | n=6 · mean 20.19 ± 1.27 (sd) · 95% CI [18.85; 21.52] · median 19.84 · min 18.99 · max 22.53 | n=6 · mean 289.73 ± 18.28 (sd) · 95% CI [270.54; 308.92] · median 284.80 · min 272.60 · max 323.40 | n=6 · mean 91.42 ± 2.76 (sd) · 95% CI [88.52; 94.32] · median 90.60 · min 88.20 · max 95.40 | n=6 · mean 13.00 ± 20.89 (sd) · 95% CI [-8.92; 34.92] · median 5.40 · min 0.90 · max 55.30 | n=6 · mean 24.57 ± 42.07 (sd) · 95% CI [-19.59; 68.73] · median 8.50 · min 1.70 · max 110.00 | n=6 · mean 12.67 ± 3.44 (sd) · 95% CI [9.05; 16.28] · median 13.00 · min 7.00 · max 16.00 |
| kv_f16_ctx16k | prefill | n=4 · mean 20.83 ± 4.60 (sd) · 95% CI [13.51; 28.15] · median 20.89 · min 15.13 · max 26.39 | n=4 · mean 298.93 ± 66.04 (sd) · 95% CI [193.86; 403.99] · median 299.90 · min 217.10 · max 378.80 | n=4 · mean 117.28 ± 0.77 (sd) · 95% CI [116.05; 118.50] · median 117.30 · min 116.40 · max 118.10 | n=4 · mean 25.30 ± 3.84 (sd) · 95% CI [19.18; 31.42] · median 25.65 · min 20.30 · max 29.60 | n=4 · mean 60.62 ± 24.34 (sd) · 95% CI [21.90; 99.35] · median 53.85 · min 41.60 · max 93.20 | n=4 · mean 7.50 ± 0.58 (sd) · 95% CI [6.58; 8.42] · median 7.50 · min 7.00 · max 8.00 |
| kv_q8_ctx16k | decode | n=6 · mean 20.61 ± 1.33 (sd) · 95% CI [19.21; 22.00] · median 20.61 · min 18.36 · max 22.31 | n=6 · mean 295.78 ± 19.08 (sd) · 95% CI [275.76; 315.81] · median 295.75 · min 263.50 · max 320.30 | n=6 · mean 90.08 ± 4.84 (sd) · 95% CI [85.01; 95.16] · median 92.10 · min 81.80 · max 94.40 | n=6 · mean 5.33 ± 5.28 (sd) · 95% CI [-0.21; 10.88] · median 2.90 · min 1.20 · max 14.80 | n=6 · mean 4.78 ± 3.66 (sd) · 95% CI [0.94; 8.62] · median 3.25 · min 1.50 · max 10.40 | n=6 · mean 14.50 ± 2.66 (sd) · 95% CI [11.70; 17.30] · median 14.00 · min 11.00 · max 18.00 |
| kv_q8_ctx16k | prefill | n=4 · mean 19.66 ± 1.50 (sd) · 95% CI [17.27; 22.04] · median 19.66 · min 18.32 · max 21.00 | n=4 · mean 282.12 ± 21.52 (sd) · 95% CI [247.89; 316.36] · median 282.10 · min 262.90 · max 301.40 | n=4 · mean 117.47 ± 1.05 (sd) · 95% CI [115.80; 119.15] · median 117.95 · min 115.90 · max 118.10 | n=4 · mean 18.50 ± 16.32 (sd) · 95% CI [-7.46; 44.46] · median 14.90 · min 3.70 · max 40.50 | n=4 · mean 31.95 ± 26.68 (sd) · 95% CI [-10.50; 74.40] · median 28.70 · min 3.30 · max 67.10 | n=4 · mean 8.75 ± 0.96 (sd) · 95% CI [7.23; 10.27] · median 8.50 · min 8.00 · max 10.00 |
| batch256 | decode | n=6 · mean 19.54 ± 0.90 (sd) · 95% CI [18.60; 20.48] · median 19.74 · min 18.41 · max 20.46 | n=6 · mean 280.50 ± 12.87 (sd) · 95% CI [266.99; 294.01] · median 283.40 · min 264.20 · max 293.70 | n=6 · mean 88.47 ± 7.63 (sd) · 95% CI [80.46; 96.48] · median 92.70 · min 77.10 · max 94.50 | n=6 · mean 24.18 ± 19.33 (sd) · 95% CI [3.89; 44.48] · median 14.80 · min 10.40 · max 60.10 | n=6 · mean 38.40 ± 24.81 (sd) · 95% CI [12.36; 64.44] · median 35.10 · min 9.20 · max 81.80 | n=6 · mean 6.17 ± 1.17 (sd) · 95% CI [4.94; 7.39] · median 6.00 · min 5.00 · max 8.00 |
| batch256 | prefill | n=4 · mean 20.00 ± 8.45 (sd) · 95% CI [6.55; 33.44] · median 21.11 · min 10.44 · max 27.32 | n=4 · mean 287.00 ± 121.31 (sd) · 95% CI [94.00; 480.00] · median 303.05 · min 149.80 · max 392.10 | n=4 · mean 117.17 ± 0.30 (sd) · 95% CI [116.70; 117.65] · median 117.20 · min 116.80 · max 117.50 | n=4 · mean 20.80 ± 9.87 (sd) · 95% CI [5.10; 36.50] · median 21.65 · min 8.90 · max 31.00 | n=4 · mean 58.55 ± 6.51 (sd) · 95% CI [48.20; 68.90] · median 58.80 · min 51.20 · max 65.40 | n=4 · mean 6.75 ± 1.71 (sd) · 95% CI [4.03; 9.47] · median 6.50 · min 5.00 · max 9.00 |
| batch1024 | decode | n=6 · mean 18.85 ± 0.36 (sd) · 95% CI [18.46; 19.23] · median 18.94 · min 18.25 · max 19.27 | n=6 · mean 270.52 ± 5.22 (sd) · 95% CI [265.03; 276.00] · median 271.90 · min 261.90 · max 276.60 | n=6 · mean 81.93 ± 17.56 (sd) · 95% CI [63.50; 100.37] · median 88.50 · min 48.90 · max 95.00 | n=6 · mean 20.35 ± 11.83 (sd) · 95% CI [7.94; 32.76] · median 17.45 · min 10.60 · max 41.00 | n=6 · mean 27.57 ± 16.33 (sd) · 95% CI [10.42; 44.71] · median 21.05 · min 12.90 · max 50.80 | n=6 · mean 5.83 ± 0.98 (sd) · 95% CI [4.80; 6.87] · median 5.50 · min 5.00 · max 7.00 |
| batch1024 | prefill | n=4 · mean 20.79 ± 3.32 (sd) · 95% CI [15.51; 26.06] · median 19.57 · min 18.48 · max 25.55 | n=4 · mean 298.38 ± 47.59 (sd) · 95% CI [222.65; 374.10] · median 280.80 · min 265.20 · max 366.70 | n=4 · mean 117.60 ± 0.42 (sd) · 95% CI [116.92; 118.28] · median 117.50 · min 117.20 · max 118.20 | n=4 · mean 31.65 ± 21.00 (sd) · 95% CI [-1.76; 65.06] · median 31.90 · min 7.20 · max 55.60 | n=4 · mean 76.30 ± 30.02 (sd) · 95% CI [28.53; 124.07] · median 76.20 · min 48.20 · max 104.60 | n=4 · mean 5.25 ± 0.50 (sd) · 95% CI [4.45; 6.05] · median 5.00 · min 5.00 · max 6.00 |
| ctx4k | decode | n=3 · mean 20.56 ± 0.99 (sd) · 95% CI [18.11; 23.01] · median 20.36 · min 19.69 · max 21.63 | n=3 · mean 295.10 ± 14.21 (sd) · 95% CI [259.80; 330.40] · median 292.30 · min 282.50 · max 310.50 | n=3 · mean 94.27 ± 2.52 (sd) · 95% CI [88.01; 100.52] · median 94.60 · min 91.60 · max 96.60 | n=3 · mean 14.33 ± 13.96 (sd) · 95% CI [-20.36; 49.02] · median 9.80 · min 3.20 · max 30.00 | n=3 · mean 15.93 ± 12.53 (sd) · 95% CI [-15.20; 47.06] · median 11.40 · min 6.30 · max 30.10 | n=3 · mean 21.67 ± 0.58 (sd) · 95% CI [20.23; 23.10] · median 22.00 · min 21.00 · max 22.00 |
| ctx4k | prefill | n=2 · mean 19.62 ± 1.78 (sd) · 95% CI [3.60; 35.63] · median 19.62 · min 18.35 · max 20.88 | n=2 · mean 281.50 ± 25.60 (sd) · 95% CI [51.52; 511.48] · median 281.50 · min 263.40 · max 299.60 | n=2 · mean 118.10 ± 0.14 (sd) · 95% CI [116.83; 119.37] · median 118.10 · min 118.00 · max 118.20 | n=2 · mean 2.35 ± 1.20 (sd) · 95% CI [-8.45; 13.15] · median 2.35 · min 1.50 · max 3.20 | n=2 · mean 14.70 ± 18.67 (sd) · 95% CI [-153.02; 182.42] · median 14.70 · min 1.50 · max 27.90 | n=2 · mean 16.00 ± 8.49 (sd) · 95% CI [-60.24; 92.24] · median 16.00 · min 10.00 · max 22.00 |
| A_mmap_ctx32k | decode | n=6 · mean 18.12 ± 1.05 (sd) · 95% CI [17.02; 19.22] · median 17.99 · min 17.16 · max 19.94 | n=6 · mean 260.03 ± 14.99 (sd) · 95% CI [244.30; 275.77] · median 258.25 · min 246.30 · max 286.10 | n=6 · mean 79.97 ± 14.91 (sd) · 95% CI [64.31; 95.62] · median 88.25 · min 60.10 · max 91.30 | n=6 · mean 39.78 ± 27.49 (sd) · 95% CI [10.93; 68.63] · median 37.25 · min 11.80 · max 81.20 | n=6 · mean 32.50 ± 26.70 (sd) · 95% CI [4.48; 60.52] · median 28.60 · min 5.60 · max 75.30 | n=6 · mean 6.17 ± 1.17 (sd) · 95% CI [4.94; 7.39] · median 6.00 · min 5.00 · max 8.00 |
| A_mmap_ctx32k | prefill | n=4 · mean 22.50 ± 6.24 (sd) · 95% CI [12.57; 32.43] · median 24.74 · min 13.30 · max 27.21 | n=4 · mean 322.90 ± 89.59 (sd) · 95% CI [180.37; 465.43] · median 355.10 · min 190.90 · max 390.50 | n=4 · mean 117.52 ± 0.15 (sd) · 95% CI [117.29; 117.76] · median 117.60 · min 117.30 · max 117.60 | n=4 · mean 42.27 ± 20.02 (sd) · 95% CI [10.43; 74.12] · median 43.80 · min 21.40 · max 60.10 | n=4 · mean 66.70 ± 16.54 (sd) · 95% CI [40.38; 93.02] · median 64.50 · min 50.00 · max 87.80 | n=4 · mean 5.50 ± 0.58 (sd) · 95% CI [4.58; 6.42] · median 5.50 · min 5.00 · max 6.00 |
| B_ram_ctx32k | decode | n=6 · mean 17.72 ± 0.19 (sd) · 95% CI [17.52; 17.93] · median 17.77 · min 17.41 · max 17.92 | n=6 · mean 254.40 ± 2.75 (sd) · 95% CI [251.52; 257.28] · median 255.05 · min 249.90 · max 257.20 | n=6 · mean 84.42 ± 10.57 (sd) · 95% CI [73.32; 95.51] · median 84.20 · min 71.90 · max 96.10 | n=6 · mean 26.95 ± 10.92 (sd) · 95% CI [15.49; 38.41] · median 25.25 · min 16.10 · max 42.80 | n=6 · mean 22.95 ± 24.48 (sd) · 95% CI [-2.75; 48.65] · median 14.80 · min 2.80 · max 68.00 | n=6 · mean 6.00 ± 0.89 (sd) · 95% CI [5.06; 6.94] · median 6.00 · min 5.00 · max 7.00 |
| B_ram_ctx32k | prefill | n=4 · mean 20.34 ± 4.87 (sd) · 95% CI [12.60; 28.09] · median 19.43 · min 15.49 · max 27.02 | n=4 · mean 292.00 ± 69.84 (sd) · 95% CI [180.88; 403.12] · median 278.95 · min 222.40 · max 387.70 | n=4 · mean 116.47 ± 0.48 (sd) · 95% CI [115.71; 117.24] · median 116.50 · min 115.90 · max 117.00 | n=4 · mean 43.27 ± 8.91 (sd) · 95% CI [29.10; 57.45] · median 46.40 · min 30.40 · max 49.90 | n=4 · mean 74.03 ± 22.17 (sd) · 95% CI [38.75; 109.30] · median 69.35 · min 54.70 · max 102.70 | n=4 · mean 5.25 ± 0.50 (sd) · 95% CI [4.45; 6.05] · median 5.00 · min 5.00 · max 6.00 |
| C_ram_ctx16k_kvq8 | decode | n=6 · mean 20.71 ± 0.64 (sd) · 95% CI [20.04; 21.39] · median 20.78 · min 19.75 · max 21.37 | n=6 · mean 297.28 ± 9.25 (sd) · 95% CI [287.57; 307.00] · median 298.25 · min 283.40 · max 306.80 | n=6 · mean 92.62 ± 3.40 (sd) · 95% CI [89.05; 96.19] · median 93.55 · min 88.00 · max 96.20 | n=6 · mean 9.17 ± 13.46 (sd) · 95% CI [-4.96; 23.30] · median 3.70 · min 2.60 · max 36.60 | n=6 · mean 7.93 ± 10.49 (sd) · 95% CI [-3.08; 18.94] · median 3.85 · min 1.60 · max 28.90 | n=6 · mean 17.17 ± 2.71 (sd) · 95% CI [14.32; 20.02] · median 18.00 · min 12.00 · max 19.00 |
| C_ram_ctx16k_kvq8 | prefill | n=4 · mean 24.07 ± 3.62 (sd) · 95% CI [18.31; 29.83] · median 24.16 · min 20.72 · max 27.23 | n=4 · mean 345.45 ± 51.97 (sd) · 95% CI [262.77; 428.13] · median 346.80 · min 297.40 · max 390.80 | n=4 · mean 117.97 ± 0.13 (sd) · 95% CI [117.77; 118.18] · median 118.00 · min 117.80 · max 118.10 | n=4 · mean 20.18 ± 21.01 (sd) · 95% CI [-13.25; 53.60] · median 14.70 · min 1.30 · max 50.00 | n=4 · mean 19.15 ± 17.78 (sd) · 95% CI [-9.13; 47.43] · median 17.80 · min 2.50 · max 38.50 | n=4 · mean 10.00 ± 3.37 (sd) · 95% CI [4.64; 15.36] · median 8.50 · min 8.00 · max 15.00 |
| D_mmap_ctx8k | decode | n=6 · mean 20.46 ± 0.75 (sd) · 95% CI [19.67; 21.25] · median 20.32 · min 19.52 · max 21.38 | n=6 · mean 293.65 ± 10.81 (sd) · 95% CI [282.30; 305.00] · median 291.65 · min 280.10 · max 306.90 | n=6 · mean 92.95 ± 2.62 (sd) · 95% CI [90.20; 95.70] · median 93.30 · min 89.20 · max 96.80 | n=6 · mean 6.07 ± 6.84 (sd) · 95% CI [-1.11; 13.24] · median 2.95 · min 1.00 · max 18.50 | n=6 · mean 2.35 ± 0.91 (sd) · 95% CI [1.40; 3.30] · median 2.60 · min 1.00 · max 3.20 | n=6 · mean 18.83 ± 1.94 (sd) · 95% CI [16.80; 20.87] · median 19.50 · min 15.00 · max 20.00 |
| D_mmap_ctx8k | prefill | n=4 · mean 22.05 ± 3.77 (sd) · 95% CI [16.06; 28.04] · median 21.13 · min 18.54 · max 27.39 | n=4 · mean 316.45 ± 54.02 (sd) · 95% CI [230.51; 402.39] · median 303.25 · min 266.20 · max 393.10 | n=4 · mean 118.05 ± 0.17 (sd) · 95% CI [117.77; 118.33] · median 118.10 · min 117.80 · max 118.20 | n=4 · mean 5.40 ± 5.85 (sd) · 95% CI [-3.90; 14.70] · median 3.40 · min 1.10 · max 13.70 | n=4 · mean 5.38 ± 4.83 (sd) · 95% CI [-2.31; 13.06] · median 4.55 · min 0.50 · max 11.90 | n=4 · mean 10.50 ± 1.91 (sd) · 95% CI [7.45; 13.55] · median 10.00 · min 9.00 · max 13.00 |

