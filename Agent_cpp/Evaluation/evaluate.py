#!/usr/bin/env python3
"""Valuta offline i risultati di un benchmark dell'agente C++ (seconda parte, dopo run_benchmark.py).

Legge Evaluation/results/<name>/ (prodotta da run_benchmark.py) e confronta ogni run con la ground
truth (GT) salvata con la run (results/<name>/prompts.json). Non riesegue l'agente.

Punteggi, tutti in [0, 1] e calcolati solo se attesi per quella run:
    csv_score   lookup: somiglianza graduata con gt_data, deterministica. Stesso algoritmo di
                compare_dataframes_similarity_gt del progetto Python (confrontabile con il csv_iou della tesi).
                Atteso se la GT ha gt_data.
    text_score  analisi: giudice LLM (Ollama) con la rubrica GT del progetto Python
                (factual_accuracy e coverage, 1-5). Atteso se la GT ha gt_analysis e mode != lookup_only.
    vis_score   grafico: giudice LLM (Ollama) con la rubrica GT del progetto Python
                (axis, chart type, functional equivalence, explicit requirements). Senza immagini.
                Atteso se la GT ha gt_chart_config e mode == full.
Un punteggio non atteso resta vuoto (non 0). Le run con status crash, timeout, llm_error o
no_metadata sono problemi di infrastruttura: restano senza punteggi e vengono solo contate.

Ingressi (in Evaluation/results/<name>/):
    runs.csv                         indice delle run (separatore ';')
    prompts.json                     GT usata per la run
    <config>/rep<k>/<id>/metadata.json, result.csv, chart.png

Uscite (nella stessa cartella):
    scores.csv                       una riga per run (separatore ';')
    summary.csv                      una riga per config e per (config, difficoltà) (separatore ';')
    <run>/judge_analysis.json        giudizi salvati (cache): non vengono richiesti di nuovo al modello
    <run>/judge_vis.json

Opzioni (tra parentesi il default se non indicate):
    --name NOME          cartella Evaluation/results/NOME (obbligatoria)
    --configs A B ...    valuta solo queste config (tutte)
    --judge-model M      modello Ollama del giudice (obbligatorio senza --no-judge)
    --ollama-url URL     indirizzo base di Ollama (OLLAMA_HOST o http://127.0.0.1:11434)
    --think MODO         thinking di Ollama: auto | low | medium | high | true | false | off (auto)
    --timeout S          timeout in secondi per singola chiamata al giudice (600)
    --no-judge           solo punteggi deterministici (csv_*, vis_produced, vis_missing); text_score e
                         vis_score restano vuoti e non serve Ollama (no)
    --force              ignora la cache dei giudizi e rigiudica tutto (no)
    --sleep S            pausa in secondi tra due chiamate al giudice (0)
    --max-retries N      tentativi sugli errori temporanei: 5xx, timeout, rete (5)

Usa la libreria standard HTTP di Python verso Ollama (/api/chat): nessuna dipendenza extra né chiave API.

Esempi (dalla cartella Agent_cpp):
    python Evaluation/evaluate.py --name baseline_qwen --no-judge
    python Evaluation/evaluate.py --name baseline_qwen --judge-model mistral-5-nano
    python Evaluation/evaluate.py --name baseline_qwen --judge-model mistral-5-nano --think low --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_TIMEOUT = 600

EVALUATED_STATUSES = {"ok", "pipeline_error"}                   # run da valutare
INFRA_STATUSES = {"crash", "timeout", "llm_error", "no_metadata"}  # problemi di infrastruttura: niente punteggi

SCORE_COLUMNS = [
    "config", "rep", "prompt_id", "difficulty", "mode", "status",
    "csv_score", "csv_exact", "csv_rows_model", "csv_rows_gt", "csv_cols_matched",
    "text_score", "text_factual_accuracy", "text_coverage",
    "vis_score", "vis_axis", "vis_type", "vis_functional", "vis_produced", "vis_missing",
    "quality", "judge_error", "eval_error", "text_reasoning", "vis_reasoning",
]


# =============================================================================
# 1. csv_score: porting fedele di compare_dataframes_similarity_gt (Agent/utils.py)
#    Stessi pesi, soglie e normalizzazione. Unica differenza voluta: in normalize_dataframe_values le
#    colonne di testo vengono ripulite anche con il tipo stringa di pandas 3 (l'originale controlla
#    solo dtype == object, che con pandas 2 copre tutte le colonne di testo).
# =============================================================================

def normalize_dataframe_values(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizza i valori colonna per colonna: interi senza .0, decimali a 2 cifre, date YYYY-MM-DD,
    testo senza spazi ai bordi (come l'originale)."""
    if df is None or df.empty:
        return df

    df = df.copy()
    for col in df.columns:
        series = df[col]

        if pd.api.types.is_datetime64_any_dtype(series):
            df[col] = series.dt.strftime("%Y-%m-%d")
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().all() and not series.isna().all():
            if (numeric == numeric.round(0)).all():
                df[col] = numeric.astype(int)
            else:
                df[col] = numeric.round(2)
            continue

        try:
            dt = pd.to_datetime(series, errors="coerce", format="mixed")
            if dt.notna().all() and not series.isna().all():
                df[col] = dt.dt.strftime("%Y-%m-%d")
                continue
        except Exception:
            pass

        if series.dtype == object or pd.api.types.is_string_dtype(series):
            df[col] = series.astype(str).str.strip()

    return df


def compare_dataframes_similarity_gt(df_model: pd.DataFrame, df_gt: pd.DataFrame, atol: float = 1e-2) -> float:
    """Somiglianza graduata tra la tabella del modello e quella GT: colonne allineate per nome/valori,
    ordine delle righe ignorato, categorie binarie equivalenti, tabelle lunghe/larghe riconosciute."""
    if df_model is None or df_gt is None or df_model.empty or df_gt.empty:
        return 0.0

    direct = _compare_tables_direct_similarity(df_model, df_gt, atol=atol)
    long_wide = _best_long_wide_similarity(df_model, df_gt, atol=atol)
    return float(max(direct, long_wide))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _norm_col_name(name: Any) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    parts = [p for p in text.split("_") if p not in {"total", "sum", "monthly", "sale", "sales"}]
    return "_".join(parts) or text


def _name_similarity(a: Any, b: Any) -> float:
    a_norm = _norm_col_name(a)
    b_norm = _norm_col_name(b)
    if a_norm == b_norm:
        return 1.0
    a_parts = set(a_norm.split("_")) if a_norm else set()
    b_parts = set(b_norm.split("_")) if b_norm else set()
    jaccard = len(a_parts & b_parts) / len(a_parts | b_parts) if a_parts | b_parts else 0.0
    char_sim = SequenceMatcher(None, a_norm, b_norm).ratio()
    return max(jaccard, char_sim * 0.8)


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _as_float(value: Any) -> Optional[float]:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _canonical_text(value: Any) -> str:
    if _is_missing(value):
        return ""
    text = str(value).strip().lower()
    text = text.replace(" 00:00:00", "").replace("t00:00:00", "")
    text = re.sub(r"\s+", " ", text)
    return text


def _category_polarity(value: Any) -> Optional[int]:
    """Rappresentazioni binarie comuni (True/False, promo/non-promo, organic/non-organic) -> +1 / -1."""
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return 1 if bool(value) else -1

    text = _canonical_text(value)
    compact = re.sub(r"[^a-z0-9]+", "", text)
    if compact in {"false", "f", "no", "n", "0", "nonpromo", "nonpromotional", "nonorganic", "notpromo", "norganic"}:
        return -1
    if compact in {"true", "t", "yes", "y", "1", "promo", "promotional", "organic"}:
        return 1
    if compact.startswith("non") and ("promo" in compact or "organic" in compact):
        return -1
    return None


def _cell_similarity(a: Any, b: Any, atol: float = 1e-2) -> float:
    if _is_missing(a) and _is_missing(b):
        return 1.0
    if _is_missing(a) or _is_missing(b):
        return 0.0

    polarity_a = _category_polarity(a)
    polarity_b = _category_polarity(b)
    if polarity_a is not None and polarity_b is not None:
        return 1.0 if polarity_a == polarity_b else 0.0

    fa = _as_float(a)
    fb = _as_float(b)
    if fa is not None and fb is not None:
        diff = abs(fa - fb)
        if diff <= atol:
            return 1.0
        scale = max(abs(fa), abs(fb), 1.0)
        return _clamp01(1.0 - (diff / (0.25 * scale)))   # credito parziale per errori piccoli

    sa = _canonical_text(a)
    sb = _canonical_text(b)
    if sa == sb:
        return 1.0
    if sa[:7] == sb[:7] and (                             # YYYY-MM equivale a YYYY-MM-01
        (len(sa) == 7 and len(sb) == 10 and sb.endswith("-01")) or
        (len(sb) == 7 and len(sa) == 10 and sa.endswith("-01"))
    ):
        return 1.0
    return 0.0


def _column_value_similarity(s1: pd.Series, s2: pd.Series, atol: float = 1e-2, max_values: int = 80) -> float:
    vals1 = list(s1.dropna())[:max_values]
    vals2 = list(s2.dropna())[:max_values]
    if not vals1 or not vals2:
        return 0.0

    candidates = []
    for i, a in enumerate(vals1):
        for j, b in enumerate(vals2):
            sim = _cell_similarity(a, b, atol=atol)
            if sim > 0:
                candidates.append((sim, i, j))
    candidates.sort(reverse=True)

    used_i, used_j = set(), set()
    total = 0.0
    for sim, i, j in candidates:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        total += sim

    return _clamp01((2.0 * total) / (len(vals1) + len(vals2)))


def _column_pair_similarity(df1: pd.DataFrame, c1: Any, df2: pd.DataFrame, c2: Any, atol: float = 1e-2) -> float:
    name_score = _name_similarity(c1, c2)
    value_score = _column_value_similarity(df1[c1], df2[c2], atol=atol)
    return _clamp01(0.35 * name_score + 0.65 * value_score)


def _align_columns(df1: pd.DataFrame, df2: pd.DataFrame,
                   atol: float = 1e-2) -> Tuple[List[Tuple[Any, Any, float]], float]:
    pairs = []
    for c1 in df1.columns:
        for c2 in df2.columns:
            pairs.append((_column_pair_similarity(df1, c1, df2, c2, atol=atol), c1, c2))
    pairs.sort(reverse=True, key=lambda item: item[0])

    used_1, used_2 = set(), set()
    aligned: List[Tuple[Any, Any, float]] = []
    for score, c1, c2 in pairs:
        if c1 in used_1 or c2 in used_2:
            continue
        if score < 0.20:            # abbinamenti troppo deboli: contano come colonna mancante
            continue
        used_1.add(c1)
        used_2.add(c2)
        aligned.append((c1, c2, score))

    denom = len(df1.columns) + len(df2.columns)
    column_score = (2.0 * sum(s for _, _, s in aligned) / denom) if denom else 0.0
    return aligned, _clamp01(column_score)


def _soft_row_value_score(df1: pd.DataFrame, df2: pd.DataFrame,
                          aligned: List[Tuple[Any, Any, float]], atol: float = 1e-2) -> float:
    if not aligned:
        return 0.0

    denom_cols = max(len(df1.columns), len(df2.columns), 1)
    candidates = []
    for i, row1 in df1.iterrows():
        for j, row2 in df2.iterrows():
            sim_sum = 0.0
            for c1, c2, _ in aligned:
                sim_sum += _cell_similarity(row1[c1], row2[c2], atol=atol)
            row_sim = sim_sum / denom_cols
            if row_sim > 0:
                candidates.append((row_sim, i, j))

    candidates.sort(reverse=True)
    used_i, used_j = set(), set()
    soft_intersection = 0.0
    for row_sim, i, j in candidates:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        soft_intersection += row_sim

    return _clamp01((2.0 * soft_intersection) / (len(df1) + len(df2)))


def _compare_tables_direct_similarity(df1: pd.DataFrame, df2: pd.DataFrame, atol: float = 1e-2) -> float:
    df1 = normalize_dataframe_values(df1)
    df2 = normalize_dataframe_values(df2)
    if df1 is None or df2 is None or df1.empty or df2.empty:
        return 0.0

    aligned, column_score = _align_columns(df1, df2, atol=atol)
    row_count_score = min(len(df1), len(df2)) / max(len(df1), len(df2))
    structure_score = _clamp01(0.75 * column_score + 0.25 * row_count_score)
    row_value_score = _soft_row_value_score(df1, df2, aligned, atol=atol)
    return _clamp01(0.20 * structure_score + 0.80 * row_value_score)


def _is_numeric_series(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return False
    numeric = pd.to_numeric(series, errors="coerce")
    return bool(numeric.notna().mean() >= 0.9) if len(series) else False


def _is_binary_category_series(series: pd.Series) -> bool:
    vals = [v for v in series.dropna().unique().tolist()]
    if not vals or len(vals) > 4:
        return False
    mapped = [_category_polarity(v) for v in vals]
    return all(v is not None for v in mapped) and len(set(mapped)) >= 2


def _pivot_binary_long_table(df: pd.DataFrame) -> List[pd.DataFrame]:
    """Varianti "larghe" di una tabella "lunga" con una colonna categorica binaria."""
    if df is None or df.empty or len(df.columns) < 3:
        return []

    variants = []
    norm_df = normalize_dataframe_values(df)
    if norm_df is None or norm_df.empty:
        return []

    category_cols = [c for c in norm_df.columns if _is_binary_category_series(norm_df[c])]
    metric_cols = [c for c in norm_df.columns if _is_numeric_series(norm_df[c])]

    for category_col in category_cols:
        for metric_col in metric_cols:
            key_cols = [c for c in norm_df.columns if c not in {category_col, metric_col}]
            if not key_cols:
                continue
            try:
                work = norm_df.copy()
                work[category_col] = work[category_col].apply(
                    lambda v: "positive" if _category_polarity(v) == 1 else "negative"
                )
                pivot = work.pivot_table(
                    index=key_cols,
                    columns=category_col,
                    values=metric_col,
                    aggfunc="sum",
                    fill_value=0,
                ).reset_index()
                pivot.columns = [str(c) for c in pivot.columns]
                variants.append(pivot)
            except Exception:
                continue
    return variants


def _best_long_wide_similarity(df1: pd.DataFrame, df2: pd.DataFrame, atol: float = 1e-2) -> float:
    best = 0.0
    for wide in _pivot_binary_long_table(df1):
        best = max(best, _compare_tables_direct_similarity(wide, df2, atol=atol))
    for wide in _pivot_binary_long_table(df2):
        best = max(best, _compare_tables_direct_similarity(df1, wide, atol=atol))
    return best


def read_csv_text(text: Optional[str]) -> Optional[pd.DataFrame]:
    """CSV come stringa -> DataFrame; None se vuoto o illeggibile."""
    if not text or not str(text).strip():
        return None
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return None
    return None if df.empty else df


def score_csv(model_df: Optional[pd.DataFrame], gt_df: Optional[pd.DataFrame]) -> dict:
    """csv_score e diagnostica, come make_csv_evaluator_gt: nomi delle colonne in minuscolo su entrambe."""
    out = {"csv_score": 0.0, "csv_exact": False, "csv_rows_model": 0,
           "csv_rows_gt": 0 if gt_df is None else len(gt_df), "csv_cols_matched": 0}
    if model_df is None or gt_df is None or model_df.empty or gt_df.empty:
        return out

    model_df = model_df.copy()
    gt_df = gt_df.copy()
    model_df.columns = [str(c).lower() for c in model_df.columns]
    gt_df.columns = [str(c).lower() for c in gt_df.columns]

    score = compare_dataframes_similarity_gt(model_df, gt_df)
    aligned, _ = _align_columns(normalize_dataframe_values(model_df), normalize_dataframe_values(gt_df))
    out.update(csv_score=score, csv_exact=score >= 0.999, csv_rows_model=len(model_df),
               csv_cols_matched=len(aligned))
    return out


# =============================================================================
# 2. Giudici GT: prompt copiati senza modifiche da Agent/utils.py
#    (graffe raddoppiate perché vengono riempiti con str.format, come nell'originale)
# =============================================================================

# Da judge_analysis_gt
JUDGE_GT_PROMPT = """You are an expert evaluator comparing a generated data analysis to a reference (ground truth) analysis.

### REFERENCE ANALYSIS (Ground Truth)
{gt_analysis}

### GENERATED ANALYSIS
{generated_analysis}

### EVALUATION RUBRIC (Rate 1-5 for each)

**FACTUAL ACCURACY (1-5)**
Do the key numerical values and facts in the generated analysis match those in the reference?
Ignore differences in wording or style — only check whether the numbers and conclusions are correct.
[1=Major errors or missing key numbers, 3=Mostly correct with minor deviations, 5=All key facts accurate]

**COVERAGE (1-5)**
Does the generated analysis cover the main points and conclusions present in the reference?
[1=Missing most key points, 3=Main points covered, 5=All key points addressed]

Respond ONLY with valid JSON in this exact format:
{{
  "factual_accuracy": <1-5>,
  "coverage": <1-5>,
  "reasoning": "<brief explanation>"
}}"""

# VIS_JUDGE_PROMPT
VIS_JUDGE_PROMPT = """You are an expert data visualization evaluator. Your task is to assess whether a generated visualization achieves the same analytical purpose as a reference visualization.

## VISUALIZATION GOAL
{visualization_goal}

## REFERENCE (GROUND TRUTH)
Chart Configuration:
{gt_config}

Chart Code:
```python
{gt_code}
```

## GENERATED OUTPUT
Chart Configuration:
{gen_config}

Chart Code:
```python
{gen_code}
```

## EXPLICIT USER REQUIREMENTS
{explicit_requirements}

## EVALUATION CRITERIA

Rate each criterion on a scale of 1-5:

### 1. AXIS CORRECTNESS
Do X and Y axes use the SAME data columns as the reference?
- Column names must match exactly (case-insensitive)
- Axes cannot be swapped (x must be x, y must be y)
- Configs may use 'y_axis' (single column), 'y_axes' (list of columns for wide-format multi-series), or 'y_axis'+'group_by' (long-format multi-series). These are all valid multi-series approaches. If the reference uses 'group_by' and the generated uses 'y_axes' (or vice versa), focus on whether the SAME columns are ultimately visualized — not on the exact key name.
[1=Wrong columns, 3=Partial match, 5=Exact match]

### 2. CHART TYPE CORRECTNESS
Is the chart type the same as the reference?
- line, bar, scatter, area must match exactly
- Variations within type are acceptable (e.g., grouped bar vs stacked bar)
[1=Wrong type, 3=Similar type, 5=Exact match]

### 3. FUNCTIONAL EQUIVALENCE
Would the generated code produce a visually equivalent chart?
- Ignore import statements and variable naming
- Ignore code style/formatting differences
- Focus on: Will plt.show() produce the same visual output?
[1=Would fail/wrong output, 3=Minor visual differences, 5=Equivalent output]

### 4. EXPLICIT REQUIREMENTS COMPLIANCE
ONLY evaluate requirements that are non-null in EXPLICIT USER REQUIREMENTS.
For each non-null requirement, check if the generated code complies.
If all explicit requirements are null, give score of 5 (not applicable).
[1=Major violations, 3=Partial compliance, 5=Full compliance or N/A]

## OUTPUT FORMAT
Return ONLY valid JSON:
{{
  "axis_correctness": {{"score": <1-5>, "reasoning": "<brief>", "x_match": <true/false>, "y_match": <true/false>}},
  "chart_type": {{"score": <1-5>, "reasoning": "<brief>", "type_match": <true/false>}},
  "functional_equivalence": {{"score": <1-5>, "reasoning": "<brief>", "would_render": <true/false>}},
  "explicit_requirements": {{"score": <1-5>, "reasoning": "<brief>", "violations": []}}
}}"""

VIS_CRITERIA = ["axis_correctness", "chart_type", "functional_equivalence", "explicit_requirements"]


def prompt_hash(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:16]


def parse_judge_json(raw: str) -> Optional[dict]:
    """JSON della risposta: prima json.loads, poi il primo oggetto {...} nel testo. None se illeggibile."""
    if not raw:
        return None
    text = raw.strip().replace("```json", "").replace("```", "").strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except Exception:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start:end + 1])
            return value if isinstance(value, dict) else None
        except Exception:
            return None
    return None


def _vote(value: Any, default: float) -> float:
    """Voto 1-5 come numero; default se manca o non è un numero."""
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def build_text_prompt(gt_analysis: str, analysis: str) -> str:
    return JUDGE_GT_PROMPT.format(gt_analysis=gt_analysis, generated_analysis=analysis)


def text_score_from_judgment(parsed: Optional[dict]) -> dict:
    """Come judge_analysis_gt: ((factual + coverage) / 2 - 1) / 4, criterio mancante = 1."""
    if parsed is None:
        return {"text_score": 0.0, "text_factual_accuracy": None, "text_coverage": None,
                "text_reasoning": "Parse failed"}
    factual = _vote(parsed.get("factual_accuracy"), 1.0)
    coverage = _vote(parsed.get("coverage"), 1.0)
    return {"text_score": ((factual + coverage) / 2 - 1) / 4,
            "text_factual_accuracy": factual, "text_coverage": coverage,
            "text_reasoning": str(parsed.get("reasoning", ""))}


def has_explicit_requirements(requirements: Optional[dict]) -> bool:
    return bool(requirements and any(v is not None for v in requirements.values()))


def build_vis_prompt(goal: str, gt_config: dict, gt_code: str, gen_config: dict, gen_code: str,
                     requirements: Optional[dict]) -> str:
    """Riempie VIS_JUDGE_PROMPT come judge_visualization."""
    if requirements:
        req_display = "\n".join(
            f"- {k}: {v}" if v is not None else f"- {k}: (not specified - ignore)"
            for k, v in requirements.items())
    else:
        req_display = "None specified - ignore all styling requirements"
    return VIS_JUDGE_PROMPT.format(
        visualization_goal=goal,
        gt_config=json.dumps(gt_config, indent=2),
        gt_code=(gt_code or "")[:2000],
        gen_config=json.dumps(gen_config, indent=2),
        gen_code=(gen_code or "")[:2000],
        explicit_requirements=req_display,
    )


def vis_score_from_judgment(parsed: Optional[dict], explicit: bool) -> dict:
    """Come _parse_vis_judge_json + _compute_visualization_score: criterio mancante = voto 1;
    JSON illeggibile = 1 ovunque tranne explicit_requirements = 5 (N/A)."""
    if parsed is None:
        parsed = {c: {"score": 1, "reasoning": "Parse failed"} for c in VIS_CRITERIA}
        parsed["explicit_requirements"] = {"score": 5, "reasoning": "Parse failed - default N/A"}

    def crit(name: str) -> dict:
        value = parsed.get(name)
        return value if isinstance(value, dict) else {"score": 1, "reasoning": "Missing"}

    weights = {"functional_equivalence": 0.40 if explicit else 0.50, "axis_correctness": 0.25,
               "chart_type": 0.25, "explicit_requirements": 0.10 if explicit else 0.0}
    votes = {name: _vote(crit(name).get("score"), 1.0) for name in VIS_CRITERIA}
    score = sum(w * (votes[name] - 1) / 4.0 for name, w in weights.items())
    reasoning = " | ".join(f"{name}: {crit(name).get('reasoning', '')}" for name in VIS_CRITERIA[:3])
    return {"vis_score": score, "vis_axis": votes["axis_correctness"], "vis_type": votes["chart_type"],
            "vis_functional": votes["functional_equivalence"], "vis_reasoning": reasoning}


# =============================================================================
# 3. Chiamata al giudice: Ollama, ritentativi, cache su file
# =============================================================================

class JudgeError(Exception):
    """Il giudice non ha risposto (errore dopo i ritentativi): punteggio vuoto, non 0.
    transient=False per gli errori che non si risolvono riprovando (modello inesistente, richiesta non valida)."""

    def __init__(self, message: str, transient: bool = True):
        super().__init__(message)
        self.transient = transient


class OllamaHTTPError(RuntimeError):
    """Errore HTTP restituito da Ollama, con codice di stato esposto per is_transient."""

    def __init__(self, code: int, message: str):
        super().__init__(f"HTTP {code}: {message}")
        self.code = code


# Dopo questo numero di errori non temporanei di fila la valutazione si ferma: quasi sempre è un problema di
# configurazione (chiave, nome del modello) e continuerebbe a fallire su tutte le run.
MAX_CONSECUTIVE_FATAL = 3


_TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_TEXT = re.compile(r"\b(429|500|502|503|504)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|Too Many Requests|"
                             r"rate limit|timed? ?out|Timeout|Connection (reset|refused|aborted)|"
                             r"temporarily", re.IGNORECASE)


def is_transient(error: BaseException) -> bool:
    """Errori per cui vale la pena riprovare: limiti di richieste, errori del server, rete."""
    for attr in ("code", "status_code", "status"):
        code = getattr(error, attr, None)
        if isinstance(code, int):
            return code in _TRANSIENT_CODES          # c'è un codice HTTP: decide solo quello
    name = type(error).__name__
    if any(k in name for k in ("Timeout", "ConnectError", "ConnectionError", "ServerError")):
        return True
    return bool(_TRANSIENT_TEXT.search(str(error)))


def call_with_retries(call: Callable[[str], Tuple[str, dict]], prompt: str, max_retries: int,
                      sleep: Callable[[float], None] = time.sleep) -> Tuple[str, dict]:
    """Chiama il giudice; sugli errori temporanei riprova con attesa 2, 4, 8, ... s (massimo 60 s)."""
    attempt = 0
    while True:
        try:
            return call(prompt)
        except Exception as e:                      # noqa: BLE001 - qualunque errore dell'SDK
            attempt += 1
            transient = is_transient(e)
            if not transient or attempt > max_retries:
                raise JudgeError(f"{type(e).__name__}: {str(e)[:300]}", transient=transient) from e
            wait = min(2 ** attempt, 60)
            print(f"      giudice: {type(e).__name__} ({str(e)[:80]}), nuovo tentativo tra {wait} s "
                  f"({attempt}/{max_retries})", flush=True)
            sleep(wait)


def _ollama_chat_endpoint(ollama_url: str) -> str:
    """Normalizza URL come http://127.0.0.1:11434, .../api o .../api/chat in .../api/chat."""
    base = ollama_url.strip().rstrip("/")
    if base.endswith("/api/chat"):
        return base
    if base.endswith("/api"):
        return f"{base}/chat"
    return f"{base}/api/chat"


def make_ollama_judge(model: str, ollama_url: str = DEFAULT_OLLAMA_URL,
                      timeout: int = DEFAULT_TIMEOUT,
                      think: str = "auto") -> Callable[[str], Tuple[str, dict]]:
    """Funzione prompt -> (testo della risposta, token usati) che chiama Ollama (/api/chat).

    temperature=0 e risposta forzata in JSON (format='json').
    Con think='auto' prova in sequenza 'low', False e infine omette il campo 'think' se il
    modello/versione di Ollama lo rifiuta con HTTP 400, tenendo l'opzione che funziona per
    tutte le chiamate seguenti.
    """
    endpoint = _ollama_chat_endpoint(ollama_url)
    if think == "auto":
        think_options: List[Any] = ["low", False, None]
    elif think == "off":
        think_options = [None]
    elif think == "true":
        think_options = [True]
    elif think == "false":
        think_options = [False]
    else:
        think_options = [think]
    state = {"option": 0}

    def post(payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            raise OllamaHTTPError(e.code, err_body or str(e.reason)) from e

    def call(prompt: str) -> Tuple[str, dict]:
        while True:
            think_val = think_options[state["option"]]
            payload: dict = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
            }
            if think_val is not None:
                payload["think"] = think_val
            try:
                data = post(payload)
                break
            except OllamaHTTPError as e:
                if e.code == 400 and state["option"] < len(think_options) - 1:
                    state["option"] += 1
                    nxt = think_options[state["option"]]
                    print(f"      giudice: richiesta rifiutata (400), riprovo con think="
                          f"{'omesso' if nxt is None else nxt}", flush=True)
                    continue
                raise

        msg = data.get("message") or {}
        content = msg.get("content") or ""
        usage: dict = {
            "provider": "ollama",
            "ollama_url": endpoint,
            "think": think_options[state["option"]],
            "prompt_tokens": data.get("prompt_eval_count"),
            "output_tokens": data.get("eval_count"),
        }
        if msg.get("thinking"):
            usage["thinking_chars"] = len(msg["thinking"])
        return content, usage

    return call


class Judge:
    """Giudice con cache: un file JSON per giudizio nella cartella della run."""

    def __init__(self, call: Callable[[str], Tuple[str, dict]], model: str, max_retries: int = 5,
                 sleep_between: float = 0.0, force: bool = False,
                 sleep: Callable[[float], None] = time.sleep):
        self.call, self.model, self.max_retries = call, model, max_retries
        self.sleep_between, self.force, self.sleep = sleep_between, force, sleep
        self.api_calls = 0
        self._last_call: Optional[float] = None

    def judge(self, cache_path: Path, template: str, prompt: str) -> Tuple[Optional[dict], bool]:
        """(JSON letto o None se illeggibile, True se preso dalla cache). Solleva JudgeError."""
        phash = prompt_hash(template)
        if not self.force and cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("model") == self.model and cached.get("prompt_hash") == phash:
                    return cached.get("parsed"), True
            except Exception:
                pass                                 # cache rovinata: si rigiudica

        if self.sleep_between and self._last_call is not None:
            remaining = self.sleep_between - (time.monotonic() - self._last_call)
            if remaining > 0:
                self.sleep(remaining)
        try:
            raw, usage = call_with_retries(self.call, prompt, self.max_retries, self.sleep)
        finally:
            self._last_call = time.monotonic()
            self.api_calls += 1

        parsed = parse_judge_json(raw)
        cache_path.write_text(json.dumps({
            "model": self.model, "prompt_hash": phash,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "parsed": parsed, "raw_response": raw, "usage": usage,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return parsed, False


# =============================================================================
# 4. Valutazione di una run
# =============================================================================

def load_final_result(run_dir: Path) -> Optional[dict]:
    path = run_dir / "metadata.json"
    if not path.exists():
        return None
    return (json.loads(path.read_text(encoding="utf-8")).get("final_result") or {})


def model_data(run_dir: Path, final: dict) -> Optional[pd.DataFrame]:
    """Dati del lookup: final_result.data, con result.csv come riserva."""
    df = read_csv_text(final.get("data"))
    if df is None and (run_dir / "result.csv").exists():
        df = read_csv_text((run_dir / "result.csv").read_text(encoding="utf-8"))
    return df


def chart_code_of(final: dict) -> str:
    """Il codice del grafico è answer[-1] solo se c'è una chart_config e almeno due risposte;
    in modalità analysis answer[-1] è l'analisi."""
    answers = final.get("answer") or []
    if isinstance(answers, str):
        answers = [answers]
    if final.get("chart_config") and len(answers) >= 2:
        return str(answers[-1] or "")
    return ""


def is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def evaluate_run(row: dict, gt: dict, run_dir: Path, judge: Optional[Judge]) -> Tuple[dict, List[str]]:
    """Punteggi di una run e note per il terminale (es. 'cache')."""
    out: dict = {c: None for c in SCORE_COLUMNS}
    for key in ("config", "rep", "prompt_id", "difficulty", "mode", "status"):
        out[key] = row.get(key)
    notes: List[str] = []
    judge_errors: List[str] = []
    out["_judge_fatal"] = False

    status = row.get("status")
    if status not in EVALUATED_STATUSES:
        return out, notes                            # infrastruttura (o esito sconosciuto): niente punteggi

    final = load_final_result(run_dir)
    if final is None:
        out["eval_error"] = "metadata.json mancante"
        return out, notes

    mode = row.get("mode")
    df_model = model_data(run_dir, final)

    # --- lookup
    if gt.get("gt_data"):
        out.update(score_csv(df_model, read_csv_text(gt["gt_data"])))

    # --- analisi
    if gt.get("gt_analysis") and mode != "lookup_only":
        answers = final.get("answer") or []
        if isinstance(answers, str):
            answers = [answers]
        analysis = str(answers[0]).strip() if answers else ""
        if df_model is None or not analysis:
            out.update(text_score=0.0,
                       text_reasoning="Nessun dato dal lookup" if df_model is None else "Analisi vuota")
        elif judge is not None:
            try:
                parsed, cached = judge.judge(run_dir / "judge_analysis.json", JUDGE_GT_PROMPT,
                                             build_text_prompt(gt["gt_analysis"], analysis))
                out.update(text_score_from_judgment(parsed))
                if cached:
                    notes.append("cache")
            except JudgeError as e:
                judge_errors.append(f"analysis: {e}")
                out["_judge_fatal"] = out["_judge_fatal"] or not e.transient

    # --- grafico
    if gt.get("gt_chart_config") and mode == "full":
        out["vis_produced"] = (run_dir / "chart.png").exists()
        chart_config = final.get("chart_config") or {}
        code = chart_code_of(final)
        out["vis_missing"] = not chart_config
        if not chart_config or not code:
            out.update(vis_score=0.0, vis_reasoning="Grafico non prodotto (nessuna chart_config)"
                       if not chart_config else "Codice del grafico mancante")
        elif judge is not None:
            goal = gt.get("visualization_goal") or gt.get("prompt") or ""
            requirements = gt.get("explicit_requirements")
            try:
                parsed, cached = judge.judge(
                    run_dir / "judge_vis.json", VIS_JUDGE_PROMPT,
                    build_vis_prompt(goal, gt["gt_chart_config"], gt.get("gt_chart_code") or "",
                                     chart_config, code, requirements))
                out.update(vis_score_from_judgment(parsed, has_explicit_requirements(requirements)))
                if cached and "cache" not in notes:
                    notes.append("cache")
            except JudgeError as e:
                judge_errors.append(f"vis: {e}")
                out["_judge_fatal"] = out["_judge_fatal"] or not e.transient

    if judge_errors:
        out["judge_error"] = " || ".join(judge_errors)
    scores = [out[k] for k in ("csv_score", "text_score", "vis_score") if out[k] is not None]
    out["quality"] = sum(scores) / len(scores) if scores else None
    return out, notes


# =============================================================================
# 5. Riepilogo
# =============================================================================

def _mean(values: List[Any]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not is_nan(v)]
    return sum(vals) / len(vals) if vals else None


def _rate(values: List[Any]) -> Optional[float]:
    vals = [bool(v) for v in values if v is not None and not is_nan(v)]
    return sum(vals) / len(vals) if vals else None


def _std_between_reps(rows: List[dict], key: str) -> Optional[float]:
    """Deviazione standard (campionaria) delle medie per ripetizione; None con una sola ripetizione."""
    by_rep: dict = {}
    for r in rows:
        by_rep.setdefault(str(r.get("rep")), []).append(r.get(key))
    means = [m for m in (_mean(v) for v in by_rep.values()) if m is not None]
    if len(means) < 2:
        return None
    avg = sum(means) / len(means)
    return math.sqrt(sum((m - avg) ** 2 for m in means) / (len(means) - 1))


def summarize(rows: List[dict], timings: dict) -> List[dict]:
    """Una riga per config e una per (config, difficoltà)."""
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["config"], None), []).append(r)
        groups.setdefault((r["config"], r.get("difficulty")), []).append(r)

    statuses = sorted({r.get("status") or "" for r in rows})
    out = []
    for (config, difficulty), group in sorted(groups.items(),
                                              key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else int(kv[0][1]))):
        evaluated = [r for r in group if r.get("status") in EVALUATED_STATUSES]
        line: dict = {"config": config, "difficulty": "" if difficulty is None else difficulty,
                      "runs": len(group), "evaluated": len(evaluated)}
        for s in statuses:
            line[f"status_{s}"] = sum(1 for r in group if r.get("status") == s)
        for key in ("csv_score", "text_score", "vis_score", "quality"):
            line[f"{key}_mean"] = _mean([r.get(key) for r in evaluated])
            line[f"{key}_std_reps"] = _std_between_reps(evaluated, key)
        line["csv_exact_rate"] = _rate([r.get("csv_exact") for r in evaluated if r.get("csv_score") is not None])
        vis_rows = [r for r in evaluated if r.get("vis_produced") is not None]
        line["vis_produced_rate"] = _rate([r.get("vis_produced") for r in vis_rows])
        line["vis_missing_rate"] = _rate([r.get("vis_missing") for r in vis_rows])
        line["judge_errors"] = sum(1 for r in group if r.get("judge_error"))
        line["total_sec_mean"] = _mean([timings.get((r["config"], str(r["rep"]), r["prompt_id"]))
                                        for r in evaluated])
        out.append(line)
    return out


def _fmt(value: Any) -> Any:
    if value is None or is_nan(value):
        return ""
    if isinstance(value, float):
        return round(value, 4)
    return value


def write_csv(path: Path, rows: List[dict], columns: Optional[List[str]] = None) -> None:
    if columns is None:
        columns = []
        for r in rows:
            columns += [k for k in r if k not in columns]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _fmt(r.get(k)) for k in columns})


def print_summary(summary: List[dict]) -> None:
    print("\nRiepilogo per config:")
    for line in summary:
        if line["difficulty"] != "":
            continue
        def f(key):
            v = line.get(key)
            return "-" if v is None else f"{v:.3f}"
        excluded = line["runs"] - line["evaluated"]
        print(f"  {line['config']}: csv={f('csv_score_mean')} text={f('text_score_mean')} "
              f"vis={f('vis_score_mean')} quality={f('quality_mean')} | run valutate {line['evaluated']}, "
              f"escluse {excluded}, giudizi falliti {line['judge_errors']}")


# =============================================================================
# 6. main
# =============================================================================

def read_runs(results_dir: Path) -> List[dict]:
    path = results_dir / "runs.csv"
    if not path.exists():
        sys.exit(f"Non trovo {path}: hai lanciato run_benchmark.py con --name {results_dir.name}?")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def _float_or_none(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def evaluate_results(results_dir: Path, judge: Optional[Judge], configs: Optional[List[str]] = None,
                     quiet: bool = False) -> Tuple[List[dict], List[dict]]:
    """Valuta tutte le run di results_dir e scrive scores.csv e summary.csv. Restituisce (scores, summary)."""
    runs = read_runs(results_dir)
    if configs:
        runs = [r for r in runs if r.get("config") in set(configs)]
    gt_by_id = {p["id"]: p for p in json.loads((results_dir / "prompts.json").read_text(encoding="utf-8"))}
    timings = {(r["config"], str(r["rep"]), r["prompt_id"]): _float_or_none(r.get("total_sec")) for r in runs}

    scores: List[dict] = []
    interrupted = False
    stopped = None
    consecutive_fatal = 0
    try:
        for i, row in enumerate(runs, 1):
            label = f"[{i}/{len(runs)}] {row.get('config')} rep{row.get('rep')} {row.get('prompt_id')}"
            gt = gt_by_id.get(row.get("prompt_id"))
            if gt is None:
                result = {c: row.get(c) for c in ("config", "rep", "prompt_id", "difficulty", "mode", "status")}
                result["eval_error"] = "prompt_id non presente in prompts.json"
                scores.append(result)
                if not quiet:
                    print(f"{label}: {result['eval_error']}")
                continue
            run_dir = EVAL_DIR / row["run_dir"] if row.get("run_dir") else \
                results_dir / row["config"] / f"rep{row['rep']}" / row["prompt_id"]
            try:
                result, notes = evaluate_run(row, gt, run_dir, judge)
            except Exception as e:                   # noqa: BLE001 - una run rotta non ferma le altre
                result = {c: row.get(c) for c in ("config", "rep", "prompt_id", "difficulty", "mode", "status")}
                result["eval_error"] = f"{type(e).__name__}: {e}"[:300]
                notes = []
            fatal = bool(result.pop("_judge_fatal", False))
            scores.append(result)

            if not quiet:
                if result.get("status") not in EVALUATED_STATUSES:
                    print(f"{label}: {result.get('status')} (non valutata)")
                else:
                    def f(key):
                        v = result.get(key)
                        return "-" if v is None else f"{v:.3f}"
                    extra = (f" ({', '.join(notes)})" if notes else "") + \
                            (f" [giudice: {result['judge_error'][:160]}]" if result.get("judge_error") else "") + \
                            (f" [{result['eval_error']}]" if result.get("eval_error") else "")
                    print(f"{label}: csv={f('csv_score')} text={f('text_score')} vis={f('vis_score')}{extra}",
                          flush=True)

            consecutive_fatal = consecutive_fatal + 1 if fatal else 0
            if consecutive_fatal >= MAX_CONSECUTIVE_FATAL:
                stopped = result.get("judge_error")
                print(f"\nIl giudice ha restituito lo stesso tipo di errore {consecutive_fatal} volte di fila: "
                      f"mi fermo.\nUltimo errore: {stopped}\nControlla --ollama-url e --judge-model, "
                      f"oppure valuta senza giudice con --no-judge.")
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrotto: salvo le run già valutate.")

    summary = summarize(scores, timings)
    write_csv(results_dir / "scores.csv", scores, SCORE_COLUMNS)
    write_csv(results_dir / "summary.csv", summary)
    if interrupted:
        raise KeyboardInterrupt
    if stopped:
        raise JudgeError(stopped, transient=False)
    return scores, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Valutazione offline dei risultati del benchmark C++")
    ap.add_argument("--name", required=True, help="cartella Evaluation/results/NOME")
    ap.add_argument("--configs", nargs="+", help="valuta solo queste config (default: tutte)")
    ap.add_argument("--judge-model", help="modello Ollama del giudice (obbligatorio senza --no-judge)")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL,
                    help=f"URL base di Ollama (default {DEFAULT_OLLAMA_URL})")
    ap.add_argument("--think", default="auto",
                    choices=["auto", "low", "medium", "high", "true", "false", "off"],
                    help="impostazione thinking per Ollama (default auto: prova low -> false -> omesso)")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                    help=f"timeout in secondi per chiamata al giudice (default {DEFAULT_TIMEOUT})")
    ap.add_argument("--no-judge", action="store_true", help="solo punteggi deterministici, senza Ollama")
    ap.add_argument("--force", action="store_true", help="ignora la cache dei giudizi")
    ap.add_argument("--sleep", type=float, default=0.0, help="pausa in secondi tra due chiamate al giudice")
    ap.add_argument("--max-retries", type=int, default=5, help="tentativi sugli errori temporanei (default 5)")
    args = ap.parse_args()

    results_dir = EVAL_DIR / "results" / args.name
    if not results_dir.is_dir():
        sys.exit(f"Cartella non trovata: {results_dir}")

    judge = None
    if not args.no_judge:
        if not args.judge_model:
            sys.exit("Specifica il modello Ollama con --judge-model <modello> (oppure usa --no-judge)")
        judge = Judge(make_ollama_judge(args.judge_model, args.ollama_url, args.timeout, args.think),
                      args.judge_model, max_retries=args.max_retries,
                      sleep_between=args.sleep, force=args.force)
        print(f"Giudice Ollama: {args.judge_model} ({_ollama_chat_endpoint(args.ollama_url)}, think={args.think})")
    else:
        print("Giudice disattivato (--no-judge): solo punteggi deterministici")

    try:
        _, summary = evaluate_results(results_dir, judge, args.configs)
    except KeyboardInterrupt:
        print(f"Risultati parziali in {results_dir / 'scores.csv'}")
        sys.exit(130)
    except JudgeError:
        print(f"Risultati parziali in {results_dir / 'scores.csv'}")
        sys.exit(1)

    print_summary(summary)
    if judge is not None:
        print(f"Chiamate al giudice: {judge.api_calls}")
    print(f"Punteggi: {results_dir / 'scores.csv'}")
    print(f"Riepilogo: {results_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()