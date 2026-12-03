#!/usr/bin/env python3
"""Summarise results/runs.jsonl into results/summary.md (stdlib only)."""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "results"
RUNS = RES / "runs.jsonl"
OUT = RES / "summary.md"

# Two-sided Student t critical values for 95% CI, by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 14: 2.145, 19: 2.093, 29: 2.045}


def desc(xs: list[float]) -> str:
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return "n=0"
    m = st.mean(xs)
    if n == 1:
        return f"n=1 · {m:.2f}"
    sd = st.stdev(xs)
    t = T95.get(n - 1) or T95[max(k for k in T95 if k <= n - 1)]
    half = t * sd / math.sqrt(n)
    return (f"n={n} · mean {m:.2f} ± {sd:.2f} (sd) · 95% CI [{m - half:.2f}; {m + half:.2f}] · "
            f"median {st.median(xs):.2f} · min {min(xs):.2f} · max {max(xs):.2f}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main() -> None:
    rows = [json.loads(l) for l in RUNS.read_text().splitlines() if l.strip()] if RUNS.exists() else []
    by = defaultdict(list)
    for r in rows:
        by[r["phase"]].append(r)
    out = ["# Сводка замеров", "", f"Всего прогонов: {len(rows)}", ""]

    dec = defaultdict(list)
    for r in by["decode"]:
        dec[r.get("variant")].append(r)
    if dec:
        out += ["## Генерация (decode), короткий промпт, без thinking", ""]
        for v, rs in dec.items():
            out += [f"**{v}**", "",
                    f"- скорость, ток/с: {desc([r['decode_tps'] for r in rs])}",
                    f"- время до первого токена, с: {desc([r['ttft_s'] for r in rs])}",
                    f"- длина ответа, токенов: {desc([r['completion_tokens'] for r in rs])}",
                    f"- полное время ответа, с: {desc([r['wall_s'] for r in rs])}"]
            acc = [r["draft_accepted"] / r["draft_total"] for r in rs if r.get("draft_total")]
            if acc:
                out.append(f"- доля принятых MTP-черновиков: {desc(acc)}")
            out.append(f"- свободная память, %: {desc([r.get('mem_free_pct') for r in rs])}; "
                       f"своп, МБ: {desc([r.get('swap_used_mb') for r in rs])}")
            out.append("")

    pre = defaultdict(list)
    for r in by["prefill"]:
        pre[r["target_chars"]].append(r)
    if pre:
        out += ["## Обработка промпта (prefill)", "",
                "| Символов | Токенов (среднее) | Prefill, ток/с | Время до первого токена, с |",
                "|---|---|---|---|"]
        for c, rs in sorted(pre.items()):
            toks = st.mean([r["prompt_tokens"] for r in rs])
            out.append(f"| {c} | {toks:.0f} | {desc([r.get('prefill_tps') for r in rs])} | "
                       f"{desc([r['ttft_s'] for r in rs])} |")
        out.append("")

    tl = by["tools"]
    if tl:
        k = sum(r["ok"] for r in tl)
        lo, hi = wilson(k, len(tl))
        out += ["## Вызов инструментов (tool calling)", "",
                f"- успешных вызовов: **{k}/{len(tl)}** ({k / len(tl):.0%}), 95% CI Уилсона [{lo:.0%}; {hi:.0%}]",
                f"- правильный инструмент: {sum(r['ok_name'] for r in tl)}/{len(tl)}; "
                f"валидный JSON: {sum(r['ok_json'] for r in tl)}/{len(tl)}; "
                f"обязательный аргумент заполнен: {sum(r['ok_arg'] for r in tl)}/{len(tl)}",
                f"- полное время ответа, с: {desc([r['wall_s'] for r in tl])}", ""]
        out += ["| Кейс | Ожидался | Прогон | OK | Аргументы |", "|---|---|---|---|---|"]
        for r in tl:
            args = (r.get("tool_calls") or [{}])[0].get("function", {}).get("arguments", "—")
            out.append(f"| {r['case']} | {r['expected']} | {r['round']} | {'✅' if r['ok'] else '❌'} | `{args}` |")
        out.append("")

    th = by["thinking"]
    if th:
        out += ["## Режим thinking (рассуждения включены), та же задача", "",
                f"- токенов рассуждений: {desc([r['reasoning_tokens'] for r in th])}",
                f"- всего токенов ответа: {desc([r['completion_tokens'] for r in th])}",
                f"- полное время ответа, с: {desc([r['wall_s'] for r in th])}",
                f"- скорость, ток/с: {desc([r['decode_tps'] for r in th])}", ""]

    out += extended()
    if any("power_condition" in r for r in load("bench2.jsonl")):
        g = defaultdict(list)
        for r in load("bench2.jsonl"):
            g[(r["power_condition"], r["block"])].append(r)
        out += ["## Условия питания", "", "| Условие | Блок | Decode, ток/с | Prefill, ток/с |", "|---|---|---|---|"]
        for (c, b), rs in g.items():
            out.append(f"| {c} | {b} | {desc([r['decode_tps'] for r in rs])} | {desc([r.get('prefill_tps') for r in rs])} |")
        out.append("")
    OUT.write_text("\n".join(out) + "\n")
    print(OUT.read_text())


def load(name: str) -> list[dict]:
    f = RES / name
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def pct(rs: list[dict], key: str) -> str:
    k = sum(bool(r.get(key)) for r in rs)
    lo, hi = wilson(k, len(rs))
    return f"{k}/{len(rs)} ({k / len(rs):.0%}, 95% CI [{lo:.0%}; {hi:.0%}])" if rs else "—"


def extended() -> list[str]:
    """Sections for bench2.jsonl (extended suite) and memtest.jsonl (memory hypothesis)."""
    out: list[str] = []
    rows = load("bench2.jsonl")
    by = defaultdict(list)
    for r in rows:
        by[r["block"]].append(r)
    if rows:
        out += ["# Расширенный набор (bench2)", "", f"Всего запросов: {len(rows)}", ""]
    if by["decode_repeat"]:
        rs = by["decode_repeat"]
        out += ["## Повторяемость генерации (одна задача × N)", "",
                f"- скорость, ток/с: {desc([r['decode_tps'] for r in rs])}",
                f"- достигнутая пропускная способность, ГБ/с (потолок 273): {desc([r.get('effective_bw_gbs') for r in rs])}",
                f"- загрузка GPU, %: {desc([r.get('gpu_util_mean') for r in rs])}",
                f"- подкачка с диска, МБ/с: {desc([r.get('pagein_mb_per_s') for r in rs])}",
                f"- своп-трафик, МБ/с: {desc([r.get('swap_mb_per_s') for r in rs])}", ""]
    for block, key, title in (("decode_length", "max_tokens", "Скорость в зависимости от длины ответа"),
                              ("prefill_sizes", "target_tokens", "Prefill в зависимости от длины промпта")):
        if by[block]:
            g = defaultdict(list)
            for r in by[block]:
                g[r[key]].append(r)
            out += [f"## {title}", "", "| Параметр | Токенов промпта | Decode, ток/с | Prefill, ток/с | TTFT, с | Подкачка, МБ/с |",
                    "|---|---|---|---|---|---|"]
            for v, rs in sorted(g.items()):
                out.append(f"| {v} | {st.mean([r['prompt_tokens'] for r in rs]):.0f} | {desc([r['decode_tps'] for r in rs])} | "
                           f"{desc([r.get('prefill_tps') for r in rs])} | {desc([r['ttft_s'] for r in rs])} | "
                           f"{desc([r.get('pagein_mb_per_s') for r in rs])} |")
            out.append("")
    if by["prefix_cache"]:
        g = defaultdict(list)
        for r in by["prefix_cache"]:
            g[r["attempt"]].append(r)
        out += ["## Кэш префикса (тот же длинный промпт второй раз)", ""]
        for a in ("cold", "warm"):
            out.append(f"- {a}: TTFT, с: {desc([r['ttft_s'] for r in g[a]])}")
        out.append("")
    if by["tools"]:
        rs = by["tools"]
        out += ["## Вызов инструментов (20 сценариев × 3)", "",
                f"- полностью верно: {pct(rs, 'ok')}",
                f"- правильный выбор инструмента (или отказ от него): {pct(rs, 'ok_names')}",
                f"- валидный JSON: {pct(rs, 'ok_json')}; верные аргументы: {pct(rs, 'ok_args')}",
                f"- «инструмент не нужен» распознан: {pct([r for r in rs if not r['expected']], 'ok')}",
                f"- многошаговые: все вызовы сразу: {pct([r for r in rs if len(r['expected']) > 1], 'complete_multi')}",
                f"- время ответа, с: {desc([r['wall_s'] for r in rs])}", "",
                "| Кейс | Ожидалось | Верно из 3 | Что вызвала модель |", "|---|---|---|---|"]
        g = defaultdict(list)
        for r in rs:
            g[r["case"]].append(r)
        for c, cr in sorted(g.items()):
            out.append(f"| {c} | {', '.join(cr[0]['expected']) or '— (без инструмента)'} | "
                       f"{sum(r['ok'] for r in cr)}/{len(cr)} | {'; '.join(', '.join(r['names']) or '—' for r in cr)} |")
        out.append("")
    if by["quality"]:
        g = defaultdict(list)
        for r in by["quality"]:
            g[r["task"]].append(r)
        out += ["## Реальные задачи", "", "| Задача | Автопроверка | Время, с | Токенов ответа |", "|---|---|---|---|"]
        for t, rs in g.items():
            auto = pct(rs, "auto_ok") if rs[0].get("auto_ok") is not None else "оценка вручную"
            out.append(f"| {t} | {auto} | {desc([r['wall_s'] for r in rs])} | {desc([r['completion_tokens'] for r in rs])} |")
        out.append("")
    if by["thinking"]:
        g = defaultdict(list)
        for r in by["thinking"]:
            g[(r["task"], r["mode"])].append(r)
        out += ["## Thinking: точность против времени", "", "| Задача | Thinking | Верно | Время, с | Токенов рассуждений |",
                "|---|---|---|---|---|"]
        for (t, m), rs in sorted(g.items()):
            out.append(f"| {t} | {m} | {pct(rs, 'auto_ok')} | {desc([r['wall_s'] for r in rs])} | "
                       f"{desc([r.get('reasoning_tokens') for r in rs])} |")
        out.append("")
    for block, keys, title in (("mtp_prefill", ("mtp", "target_tokens"), "H12: MTP и скорость обработки промпта"),
                               ("mtp_tune", ("config", "kind"), "H13: настройка MTP (длина черновика, порог)"),
                               ("prefix_reuse", ("target_tokens", "attempt"), "H14: повторное использование длинного промпта"),
                               ("sustained", ("i",), "H9: 20 длинных ответов подряд (нагрев)")):
        if by[block]:
            g = defaultdict(list)
            for r in by[block]:
                g[tuple(r[k] for k in keys)].append(r)
            out += [f"## {title}", "", f"| {' / '.join(keys)} | Decode, ток/с | Prefill, ток/с | TTFT, с | Принято черновиков |",
                    "|---|---|---|---|---|"]
            for key, rs in g.items():
                acc = [r["draft_accepted"] / r["draft_total"] for r in rs if r.get("draft_total")]
                out.append(f"| {' / '.join(map(str, key))} | {desc([r['decode_tps'] for r in rs])} | "
                           f"{desc([r.get('prefill_tps') for r in rs])} | {desc([r['ttft_s'] for r in rs])} | "
                           f"{desc(acc) if acc else '—'} |")
            out.append("")
    if any("power_ac" in r for r in rows):
        g = defaultdict(list)
        for r in rows:
            if r["block"] == "decode_repeat":
                g[("сеть" if r.get("power_ac") else "батарея") + f", power_mode={r.get('power_mode')}"].append(r)
        out += ["## H19: питание (decode_repeat)", ""] + [f"- {k}: {desc([r['decode_tps'] for r in rs])}" for k, rs in g.items()] + [""]
    mrows = [r for r in rows if r["block"] in ("memory", "engine", "kv_quant", "batch", "offload", "ctx")] + load("memtest.jsonl")
    if mrows:
        g = defaultdict(list)
        for r in mrows:
            g[(r["variant"], r["kind"])].append(r)
        out += ["## Варианты загрузки (память и движок)", "",
                "| Вариант | Замер | Decode, ток/с | ГБ/с | Prefill, ток/с | Подкачка, МБ/с | Своп, МБ/с | Своб. RAM, % |",
                "|---|---|---|---|---|---|---|---|"]
        for (v, k), rs in g.items():
            out.append(f"| {v} | {k} | {desc([r['decode_tps'] for r in rs])} | {desc([r.get('effective_bw_gbs') for r in rs])} | "
                       f"{desc([r.get('prefill_tps') for r in rs])} | {desc([r.get('pagein_mb_per_s') for r in rs])} | "
                       f"{desc([r.get('swap_mb_per_s') for r in rs])} | {desc([r.get('mem_free_pct') for r in rs])} |")
        out.append("")
    return out


if __name__ == "__main__":
    main()
