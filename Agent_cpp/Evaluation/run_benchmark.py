#!/usr/bin/env python3
"""Esegue il benchmark dell'agente C++ e salva i risultati (nessuna valutazione).

Per ogni configurazione in Evaluation/configs/, per ogni ripetizione e per ogni prompt di
Evaluation/prompts.json lancia ./build/data_agent_cpp in un processo separato e salva in
Evaluation/results/<name>/<config>/rep<k>/<prompt_id>/:

    metadata.json      stato finale della run (sql, dati, analisi, grafico, tempi, token)
    <step>.json        tutti i candidati di ogni step
    result.csv         dati del lookup (Output/result.csv)
    chart.png          grafico (Output/chart.png), se prodotto
    log.txt            stdout + stderr dell'eseguibile
    meta.json          esito della run per il runner (stato, exit code, wall time, ...)

e l'indice di tutte le run in Evaluation/results/<name>/runs.csv (separatore ';').

Opzioni (tra parentesi il default se non indicate):
    --name NOME          cartella dei risultati in Evaluation/results/NOME (obbligatoria)
    --configs A B ...    config da eseguire, nomi dei file in Evaluation/configs/ senza .yaml (tutte)
    --prompts SEL        prompt da eseguire: posizioni '1-5,7' oppure id 'p03,p10' (tutti)
    --mode MODO          auto | full | analysis | lookup_only; auto = full se il prompt ha un
                         grafico atteso, altrimenti analysis (auto)
    --reps N             ripetizioni di ogni prompt (1)
    --timeout S          secondi massimi per una run, poi viene interrotta e segnata timeout (1800)
    --sleep S            pausa in secondi tra due run, utile con i limiti di richieste delle API (0)
    --resume             salta le run già completate (ok o pipeline_error) e riesegue le altre:
                         crash, timeout, llm_error (es. 429 dell'API) (no)
    --dry-run            stampa i comandi senza eseguirli né creare cartelle (no)
    --prompts-file FILE  file dei prompt (Evaluation/prompts.json)
    --binary FILE        eseguibile dell'agente (build/data_agent_cpp)

Esempi (dalla cartella Agent_cpp, dopo `make`):
    python Evaluation/run_benchmark.py --name prova --prompts 1-3
    python Evaluation/run_benchmark.py --name baseline_gemma --reps 3 --timeout 900 --resume
    python Evaluation/run_benchmark.py --name solo_lookup --mode lookup_only
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # cartella Agent_cpp
EVAL_DIR = ROOT / "Evaluation"
CACHE_DIR = ROOT / "cache" / "agent_runs"              # dove il C++ salva le run con --save
OUTPUT_DIR = ROOT / "Output"                           # dove il C++ scrive result.csv e chart.png

STEPS = {                                              # nome dello step -> prefisso delle colonne
    "decide_tool": "decide",
    "lookup_sales_data": "lookup",
    "analyzing_data": "analysis",
    "create_visualization": "vis",
}

# Esiti di una run: "ok" e "pipeline_error" (es. SQL sbagliato: è un risultato del modello, non un
# guasto) sono run completate; le altre (crash, timeout, llm_error, no_metadata) vengono rieseguite con --resume.
COMPLETED = {"ok", "pipeline_error"}

# Errori del servizio LLM (limite di richieste, rete, server): non dicono nulla sull'agente, quindi la run
# viene segnata llm_error invece di pipeline_error. agents-cpp in questi casi restituisce il testo
# dell'errore come risposta (es. "Error: Gemini API error: 429 | Too Many Requests").
LLM_ERROR_PATTERNS = re.compile(
    r"API error|\b429\b|Too Many Requests|rate limit|quota|\b50[234]\b|Service Unavailable|"
    r"Connection (refused|reset)|timed out|Could not connect",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- selezione

def select_prompts(prompts: list[dict], selection: str | None) -> list[dict]:
    """'1-5,7' (posizioni, da 1) oppure 'p03,p10' (id). None = tutti."""
    if not selection:
        return prompts
    by_id = {p["id"]: p for p in prompts}
    chosen: list[dict] = []
    for part in selection.split(","):
        part = part.strip()
        if not part:
            continue
        if part in by_id:
            chosen.append(by_id[part])
        elif re.fullmatch(r"\d+(-\d+)?", part):
            lo, _, hi = part.partition("-")
            lo, hi = int(lo), int(hi or lo)
            if lo < 1 or hi > len(prompts) or lo > hi:
                sys.exit(f"Selezione non valida '{part}': i prompt vanno da 1 a {len(prompts)}")
            chosen.extend(prompts[lo - 1:hi])
        else:
            sys.exit(f"Prompt sconosciuto: '{part}'")
    seen, unique = set(), []
    for p in chosen:                                   # niente doppioni, ordine del file
        if p["id"] not in seen:
            seen.add(p["id"])
            unique.append(p)
    return sorted(unique, key=lambda p: prompts.index(p))


def select_configs(names: list[str] | None) -> list[Path]:
    """Nomi dei file in Evaluation/configs/ (senza .yaml). None = tutti."""
    config_dir = EVAL_DIR / "configs"
    if not names:
        paths = sorted(config_dir.glob("*.yaml"))
        if not paths:
            sys.exit(f"Nessuna configurazione in {config_dir}")
        return paths
    paths = []
    for name in names:
        path = config_dir / f"{name.removesuffix('.yaml')}.yaml"
        if not path.exists():
            sys.exit(f"Configurazione non trovata: {path}")
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- controlli

def check_configs(paths: list[Path]) -> None:
    """Rifiuta le config con use_cache attivo: una run potrebbe riusare i risultati di un altro prompt."""
    try:
        import yaml
    except ImportError:
        print("Attenzione: PyYAML non installato, salto il controllo di use_cache nelle config.")
        return
    for path in paths:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        steps = cfg.get("steps") or {}
        on = [name for name, sc in steps.items() if (sc or {}).get("use_cache", True)]
        missing = [name for name in STEPS if name not in steps]
        if on or missing:
            sys.exit(f"{path.name}: use_cache deve essere false in tutti gli step "
                     f"(attivo o non indicato in: {', '.join(on + missing)})")


# --------------------------------------------------------------------------- una run

def run_id_for(name: str, config: str, rep: int, prompt_id: str) -> str:
    raw = f"{name}_{config}_r{rep}_{prompt_id}"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", raw)


def build_command(binary: Path, config: Path, entry: dict, run_id: str,
                  mode: str = "auto") -> tuple[list[str], str]:
    # auto: con un grafico atteso la run è completa, senza solo lookup + analisi (come nel benchmark della tesi).
    if mode == "auto":
        mode = "full" if entry.get("gt_chart_config") else "analysis"
    cmd = [str(binary), "--config", str(config),
           "--prompt", entry["prompt"],
           "--goal", entry.get("visualization_goal") or "",
           "--mode", mode,
           "--save", "--run-id", run_id]
    return cmd, mode


def clean_before_run(run_id: str) -> None:
    """Toglie i file di una run precedente, così non vengono scambiati per quelli nuovi."""
    for name in ("chart.png", "result.csv"):
        (OUTPUT_DIR / name).unlink(missing_ok=True)
    shutil.rmtree(CACHE_DIR / run_id, ignore_errors=True)


def collect_outputs(run_id: str, run_dir: Path) -> None:
    """Sposta la run salvata in cache e copia Output/ nella cartella del risultato."""
    cached = CACHE_DIR / run_id
    if cached.is_dir():
        for f in cached.iterdir():
            shutil.move(str(f), run_dir / f.name)
        cached.rmdir()
    for name in ("result.csv", "chart.png"):
        if (OUTPUT_DIR / name).exists():
            shutil.copy2(OUTPUT_DIR / name, run_dir / name)


def read_measures(run_dir: Path) -> tuple[str, dict]:
    """Esito e misure dallo stato finale salvato dal C++ (metadata.json)."""
    meta_path = run_dir / "metadata.json"
    if not meta_path.exists():
        return "no_metadata", {}
    state = json.loads(meta_path.read_text(encoding="utf-8")).get("final_result") or {}

    times = state.get("_step_timings_sec") or {}
    llm_times = state.get("_step_llm_timings_sec") or {}
    tokens = state.get("_step_llm_tokens") or {}
    m: dict = {"total_sec": state.get("_total_run_time_sec")}
    for step, short in STEPS.items():
        m[f"{short}_sec"] = times.get(step)
        m[f"{short}_llm_sec"] = llm_times.get(step)
        step_tok = tokens.get(step) or {}
        for role, tag in (("agent", ""), ("judge", "_judge")):
            t = step_tok.get(role) or {}
            m[f"{short}{tag}_tokens_in"] = t.get("prompt_tokens")
            m[f"{short}{tag}_tokens_out"] = t.get("completion_tokens")
            m[f"{short}{tag}_calls"] = t.get("calls")

    error = state.get("error") or ""
    m["error"] = error[:300]
    if not error:
        return "ok", m
    return ("llm_error" if LLM_ERROR_PATTERNS.search(error) else "pipeline_error"), m


def run_one(binary: Path, config: Path, entry: dict, rep: int, name: str,
            run_dir: Path, timeout: int, mode: str = "auto") -> dict:
    run_id = run_id_for(name, config.stem, rep, entry["id"])
    cmd, mode = build_command(binary, config, entry, run_id, mode)
    shutil.rmtree(run_dir, ignore_errors=True)    # niente file rimasti da una run precedente con lo stesso nome
    run_dir.mkdir(parents=True, exist_ok=True)
    clean_before_run(run_id)

    start = datetime.now()
    t0 = time.perf_counter()
    exit_code = None
    with open(run_dir / "log.txt", "w", encoding="utf-8") as log:
        try:
            exit_code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=timeout).returncode
            status = None
        except subprocess.TimeoutExpired:
            status = "timeout"
    wall = time.perf_counter() - t0

    collect_outputs(run_id, run_dir)
    measured_status, measures = read_measures(run_dir)
    if status is None:
        status = measured_status if exit_code == 0 else "crash"

    meta = {
        "config": config.stem, "rep": rep, "prompt_id": entry["id"],
        "difficulty": entry.get("difficulty"), "mode": mode, "run_id": run_id,
        "status": status, "exit_code": exit_code, "wall_sec": round(wall, 3),
        **measures,
        "started_at": start.isoformat(timespec="seconds"),
        "run_dir": str(run_dir.relative_to(EVAL_DIR)),
        "prompt": entry["prompt"], "command": cmd,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# --------------------------------------------------------------------------- indice

def write_index(results_dir: Path) -> list[dict]:
    """Ricostruisce runs.csv da tutti i meta.json (funziona anche dopo --resume o run interrotte)."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.glob("*/rep*/*/meta.json"))]
    if not rows:
        return rows
    columns: list[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns and k != "command"]
    with open(results_dir / "runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_summary(rows: list[dict]) -> None:
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    print("\nEsiti: " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())))
    for config in sorted({r["config"] for r in rows}):
        times = [r["total_sec"] for r in rows
                 if r["config"] == config and r["status"] in COMPLETED and r.get("total_sec") is not None]
        if times:
            print(f"  {config}: {len(times)} run completate, tempo medio {sum(times) / len(times):.2f} s")


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark dell'agente C++ (solo esecuzione e salvataggio)")
    ap.add_argument("--name", required=True, help="nome della cartella in Evaluation/results/")
    ap.add_argument("--configs", nargs="+", help="config da eseguire (nomi in Evaluation/configs/); default: tutte")
    ap.add_argument("--prompts", help="es. '1-5,7' oppure 'p03,p10'; default: tutti")
    ap.add_argument("--mode", default="auto", choices=["auto", "full", "analysis", "lookup_only"],
                    help="modalità dell'agente; auto (default) = full se il prompt ha un grafico atteso, "
                         "altrimenti analysis")
    ap.add_argument("--reps", type=int, default=1, help="ripetizioni (default 1)")
    ap.add_argument("--timeout", type=int, default=1800, help="secondi per singola run (default 1800)")
    ap.add_argument("--sleep", type=float, default=0.0, help="pausa in secondi tra due run")
    ap.add_argument("--resume", action="store_true",
                    help="salta le run già completate (ok, pipeline_error) e riesegue le altre")
    ap.add_argument("--dry-run", action="store_true", help="mostra i comandi senza eseguirli")
    ap.add_argument("--prompts-file", default=str(EVAL_DIR / "prompts.json"))
    ap.add_argument("--binary", default=str(ROOT / "build" / "data_agent_cpp"))
    args = ap.parse_args()

    binary = Path(args.binary)
    if not args.dry_run and not binary.exists():
        sys.exit(f"Eseguibile non trovato: {binary} (lancia prima `make`)")
    if re.search(r"[^A-Za-z0-9_.-]", args.name):
        sys.exit("--name può contenere solo lettere, numeri, '_', '-' e '.'")

    prompts_path = Path(args.prompts_file)
    all_prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    prompts = select_prompts(all_prompts, args.prompts)
    configs = select_configs(args.configs)
    check_configs(configs)

    results_dir = EVAL_DIR / "results" / args.name
    if not args.dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)
        # Copia di prompt e config usati: i file originali possono cambiare dopo la run.
        shutil.copy2(prompts_path, results_dir / "prompts.json")
        (results_dir / "configs").mkdir(exist_ok=True)
        for cfg in configs:
            shutil.copy2(cfg, results_dir / "configs" / cfg.name)

    total = len(configs) * args.reps * len(prompts)
    print(f"{len(configs)} config x {args.reps} rep x {len(prompts)} prompt = {total} run -> {results_dir}")

    done = 0
    for config in configs:
        for rep in range(1, args.reps + 1):
            for entry in prompts:
                done += 1
                run_dir = results_dir / config.stem / f"rep{rep}" / entry["id"]
                label = f"[{done}/{total}] {config.stem} rep{rep} {entry['id']}"

                meta_path = run_dir / "meta.json"
                if args.resume and meta_path.exists():
                    if json.loads(meta_path.read_text(encoding="utf-8")).get("status") in COMPLETED:
                        print(f"{label}: già completata, salto")
                        continue

                if args.dry_run:
                    cmd, _ = build_command(binary, config, entry, run_id_for(args.name, config.stem, rep, entry["id"]), args.mode)
                    print(f"{label}: " + " ".join(f"'{c}'" if (" " in c or not c) else c for c in cmd))
                    continue

                print(f"{label}: {entry['prompt'][:70]}", flush=True)
                meta = run_one(binary, config, entry, rep, args.name, run_dir, args.timeout, args.mode)
                extra = f" ({meta['error'][:80]})" if meta.get("error") else ""
                print(f"    -> {meta['status']} in {meta['wall_sec']:.1f} s{extra}", flush=True)
                write_index(results_dir)       # aggiornato dopo ogni run: si può guardare mentre gira

                if args.sleep and done < total:
                    time.sleep(args.sleep)

    if not args.dry_run:
        rows = write_index(results_dir)
        print_summary(rows)
        print(f"Indice: {results_dir / 'runs.csv'}")


if __name__ == "__main__":
    main()