#!/usr/bin/env python3
"""Test di evaluate.py, senza chiamate all'API (il giudice è finto).

Uso (dalla cartella Agent_cpp):
    python Evaluation/test_evaluate.py        # oppure: pytest Evaluation/test_evaluate.py
"""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

GT_CSV = "Sold_Date,Total_Sales\n2021-11-01,12189.59\n2021-11-02,12946.21\n2021-11-03,11030.39\n2021-11-04,15082.07\n"


def df(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text))


# --------------------------------------------------------------------------- finti giudici

class FakeJudgeCall:
    """Risponde come Gemini: JSON per l'analisi o per il grafico, in base al prompt."""

    def __init__(self, text_votes=(5, 4), vis_vote=5, fail_times=0, fail_code=429):
        self.calls = 0
        self.text_votes, self.vis_vote = text_votes, vis_vote
        self.fail_times, self.fail_code = fail_times, fail_code

    def __call__(self, prompt: str):
        self.calls += 1
        if self.calls <= self.fail_times:
            err = RuntimeError("429 Too Many Requests" if self.fail_code == 429 else f"{self.fail_code} Bad Request")
            err.code = self.fail_code
            raise err
        if "factual_accuracy" in prompt and "axis_correctness" not in prompt:
            f, c = self.text_votes
            return json.dumps({"factual_accuracy": f, "coverage": c, "reasoning": "ok"}), {}
        v = self.vis_vote
        return json.dumps({k: {"score": v, "reasoning": "ok"} for k in ev.VIS_CRITERIA}), {}


def make_judge(call, **kw) -> ev.Judge:
    return ev.Judge(call, "finto-modello", sleep=lambda s: None, **kw)


# --------------------------------------------------------------------------- cartella di risultati finta

GT_PROMPTS = [
    {"id": "p01", "prompt": "Show me the sales in Nov 2021", "visualization_goal": "Daily sales",
     "gt_data": GT_CSV, "gt_analysis": "Total sales were 51,248.26 with a peak on Nov 4.",
     "gt_chart_config": {"chart_type": "line", "x_axis": "Sold_Date", "y_axis": "Total_Sales"},
     "gt_chart_code": "plt.plot(...)", "explicit_requirements": None, "difficulty": 1},
    {"id": "p02", "prompt": "Top stores", "visualization_goal": None,
     "gt_data": "store,revenue\n1,100\n2,90\n", "gt_analysis": "Store 1 leads.",
     "gt_chart_config": None, "gt_chart_code": None, "explicit_requirements": None, "difficulty": 2},
]

MODEL_CSV = "date,total_revenue\n2021-11-03,11030.39\n2021-11-01,12189.59\n2021-11-04,15082.07\n2021-11-02,12946.21\n"


def build_results(root: Path, runs: list) -> Path:
    """runs: lista di (config, rep, prompt_id, mode, status, final_result o None, chart_png)."""
    results = root / "results" / "test"
    results.mkdir(parents=True)
    (results / "prompts.json").write_text(json.dumps(GT_PROMPTS), encoding="utf-8")
    rows = []
    for config, rep, pid, mode, status, final, chart in runs:
        run_dir = results / config / f"rep{rep}" / pid
        run_dir.mkdir(parents=True)
        if final is not None:
            (run_dir / "metadata.json").write_text(json.dumps({"final_result": final}), encoding="utf-8")
        if chart:
            (run_dir / "chart.png").write_bytes(b"PNG")
        diff = next(p["difficulty"] for p in GT_PROMPTS if p["id"] == pid)
        rows.append({"config": config, "rep": rep, "prompt_id": pid, "difficulty": diff, "mode": mode,
                     "status": status, "total_sec": 10.0})
    with open(results / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    return results


def full_result(chart=True):
    final = {"data": MODEL_CSV, "answer": ["Total sales 51,248.26."], "chart_config": {}, "error": ""}
    if chart:
        final["chart_config"] = {"chart_type": "line", "x_axis": "date", "y_axis": "total_revenue"}
        final["answer"].append("plt.plot(data_df['date'], data_df['total_revenue'])")
    return final


# =========================================================================== test

def test_1_csv_colonne_rinominate_e_righe_mescolate():
    out = ev.score_csv(df(MODEL_CSV), df(GT_CSV))
    assert out["csv_score"] > 0.95, out
    assert out["csv_cols_matched"] == 2
    assert out["csv_rows_model"] == 4 and out["csv_rows_gt"] == 4


def test_2_csv_parziale_e_sbagliato():
    full = ev.score_csv(df(GT_CSV), df(GT_CSV))["csv_score"]
    missing_rows = ev.score_csv(df("Sold_Date,Total_Sales\n2021-11-01,12189.59\n2021-11-02,12946.21\n"),
                                df(GT_CSV))["csv_score"]
    missing_col = ev.score_csv(df("Sold_Date\n2021-11-01\n2021-11-02\n2021-11-03\n2021-11-04\n"),
                               df(GT_CSV))["csv_score"]
    wrong = ev.score_csv(df(GT_CSV.replace("12189.59", "1.0").replace("12946.21", "2.0")
                            .replace("11030.39", "3.0").replace("15082.07", "4.0")), df(GT_CSV))["csv_score"]
    assert full == 1.0
    assert 0.3 < missing_rows < 0.95, missing_rows
    assert 0.3 < missing_col < 0.95, missing_col
    assert wrong < missing_rows, (wrong, missing_rows)
    assert ev.score_csv(df(GT_CSV), df(GT_CSV))["csv_exact"] is True


def test_3_csv_vuoto():
    assert ev.score_csv(None, df(GT_CSV))["csv_score"] == 0.0
    assert ev.score_csv(df("a,b\n"), df(GT_CSV))["csv_score"] == 0.0
    assert ev.read_csv_text("") is None and ev.read_csv_text("   ") is None


def test_4_tabella_lunga_contro_larga():
    gt = df("month,promo,non_promo\n2023-01,100,200\n2023-02,150,250\n")
    model = df("month,promo_flag,revenue\n2023-01,True,100\n2023-01,False,200\n"
               "2023-02,True,150\n2023-02,False,250\n")
    assert ev.score_csv(model, gt)["csv_score"] > 0.9


def test_5_answer_meno_uno_non_e_codice_in_modalita_analysis():
    assert ev.chart_code_of({"answer": ["analisi"], "chart_config": {}}) == ""
    assert ev.chart_code_of({"answer": ["analisi", "codice"], "chart_config": {}}) == ""
    assert ev.chart_code_of({"answer": ["analisi"], "chart_config": {"chart_type": "bar"}}) == ""
    assert ev.chart_code_of({"answer": ["analisi", "codice"], "chart_config": {"chart_type": "bar"}}) == "codice"


def test_6_status_e_punteggi_attesi():
    sql_error = {"data": "", "answer": [], "chart_config": {}, "error": "Binder Error: column x"}
    runs = [
        ("base", 1, "p01", "full", "ok", full_result(), True),
        ("base", 1, "p02", "analysis", "ok", {"data": "store,revenue\n1,100\n2,90\n",
                                              "answer": ["Store 1 leads."], "chart_config": {}}, False),
        ("base", 2, "p01", "full", "pipeline_error", sql_error, False),
        ("base", 2, "p02", "analysis", "crash", None, False),
        ("base", 3, "p01", "full", "timeout", None, False),
        ("base", 3, "p02", "lookup_only", "llm_error", None, False),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        results = build_results(Path(tmp), runs)
        call = FakeJudgeCall(text_votes=(5, 4), vis_vote=5)
        scores, summary = ev.evaluate_results(results, make_judge(call), quiet=True)
        by = {(r["rep"], r["prompt_id"]): r for r in scores}

        ok = by[("1", "p01")]
        assert ok["csv_score"] > 0.95
        assert ok["text_score"] == ((5 + 4) / 2 - 1) / 4
        assert ok["vis_score"] == 1.0 and ok["vis_produced"] is True and ok["vis_missing"] is False

        analysis_only = by[("1", "p02")]
        assert analysis_only["vis_score"] is None           # nessun grafico atteso
        assert analysis_only["text_score"] is not None

        err = by[("2", "p01")]                               # pipeline_error: valutata
        assert err["csv_score"] == 0.0 and err["text_score"] == 0.0 and err["vis_score"] == 0.0
        assert err["vis_missing"] is True and err["vis_produced"] is False

        for key in (("2", "p02"), ("3", "p01"), ("3", "p02")):   # infrastruttura: niente punteggi
            r = by[key]
            assert r["csv_score"] is None and r["text_score"] is None and r["vis_score"] is None

        assert call.calls == 3                               # 2 giudizi per rep1/p01 + 1 per rep1/p02
        assert (results / "scores.csv").exists() and (results / "summary.csv").exists()
        line = next(s for s in summary if s["config"] == "base" and s["difficulty"] == "")
        assert line["runs"] == 6 and line["evaluated"] == 3


def test_7_cache_dei_giudizi():
    with tempfile.TemporaryDirectory() as tmp:
        results = build_results(Path(tmp), [("base", 1, "p01", "full", "ok", full_result(), True)])
        call = FakeJudgeCall()
        ev.evaluate_results(results, make_judge(call), quiet=True)
        assert call.calls == 2
        assert (results / "base" / "rep1" / "p01" / "judge_analysis.json").exists()
        ev.evaluate_results(results, make_judge(call), quiet=True)
        assert call.calls == 2                               # tutto dalla cache
        ev.evaluate_results(results, make_judge(call, force=True), quiet=True)
        assert call.calls == 4                               # --force: rigiudicato
        other = ev.Judge(call, "altro-modello", sleep=lambda s: None)
        ev.evaluate_results(results, other, quiet=True)
        assert call.calls == 6                               # modello diverso: cache non valida


def test_8_ritentativi_ed_errore_persistente():
    with tempfile.TemporaryDirectory() as tmp:
        results = build_results(Path(tmp), [("base", 1, "p02", "analysis", "ok",
                                             {"data": "store,revenue\n1,100\n2,90\n",
                                              "answer": ["Store 1 leads."], "chart_config": {}}, False)])
        call = FakeJudgeCall(fail_times=2)                   # due 429, poi risponde
        scores, _ = ev.evaluate_results(results, make_judge(call, max_retries=5), quiet=True)
        assert call.calls == 3 and scores[0]["text_score"] is not None and not scores[0]["judge_error"]

        call = FakeJudgeCall(fail_times=99)                  # sempre 429
        scores, _ = ev.evaluate_results(results, make_judge(call, max_retries=3, force=True), quiet=True)
        assert call.calls == 4                               # 1 + 3 ritentativi
        assert scores[0]["text_score"] is None and "analysis" in scores[0]["judge_error"]

        call = FakeJudgeCall(fail_times=99, fail_code=400)   # errore non temporaneo: nessun ritentativo
        scores, _ = ev.evaluate_results(results, make_judge(call, max_retries=3, force=True), quiet=True)
        assert call.calls == 1 and scores[0]["text_score"] is None


def test_9_json_illeggibile_e_criteri_mancanti():
    assert ev.text_score_from_judgment(None)["text_score"] == 0.0
    assert ev.text_score_from_judgment({"coverage": 5})["text_score"] == ((1 + 5) / 2 - 1) / 4
    assert ev.vis_score_from_judgment(None, explicit=False)["vis_score"] == 0.0
    partial = ev.vis_score_from_judgment({"chart_type": {"score": 5}}, explicit=False)["vis_score"]
    assert abs(partial - 0.25) < 1e-12                       # solo chart_type (peso 0.25) a 5
    assert ev.parse_judge_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert ev.parse_judge_json("testo {\"a\": 2} altro") == {"a": 2}
    assert ev.parse_judge_json("niente json") is None


def test_10_stop_dopo_errori_fatali_ripetuti():
    runs = [("base", 1, "p02", "analysis", "ok", {"data": "store,revenue\n1,100\n2,90\n",
                                                  "answer": ["Store 1 leads."], "chart_config": {}}, False)]
    runs += [("base", r, "p02", "analysis", "ok", runs[0][5], False) for r in range(2, 7)]
    with tempfile.TemporaryDirectory() as tmp:
        results = build_results(Path(tmp), runs)
        call = FakeJudgeCall(fail_times=99, fail_code=401)   # es. chiave non valida
        try:
            ev.evaluate_results(results, make_judge(call), quiet=True)
            assert False, "doveva fermarsi"
        except ev.JudgeError:
            pass
        assert call.calls == ev.MAX_CONSECUTIVE_FATAL        # si ferma dopo 3 run, non prova tutte e 6
        with open(results / "scores.csv", encoding="utf-8") as f:
            assert len(list(csv.DictReader(f, delimiter=";"))) == ev.MAX_CONSECUTIVE_FATAL


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK    {name}")
        except Exception as e:                               # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} test superati")
    sys.exit(1 if failed else 0)