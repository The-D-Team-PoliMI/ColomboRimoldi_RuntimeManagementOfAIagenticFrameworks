/**
 * @file main.cpp
 * @brief Entry point dell'agente C++ per l'analisi dati e la generazione di grafici.
 *
 * Flusso di esecuzione:
 * 1. Legge gli argomenti da riga di comando.
 * 2. Carica la configurazione da file YAML (--config) oppure usa i default di config.h.
 * 3. Sovrascrive i parametri YAML con eventuali opzioni passate da terminale (che hanno sempre la precedenza).
 * 4. Inizializza il client LLM globale (Ollama o Google) e il database DuckDB in memoria caricando i file Parquet dello schema.
 * 5. Esegue la pipeline tramite SalesDataAgent e stampa esito, tempi per step e token consumati.
 *    Eventuali errori della pipeline (es. query SQL errata) non causano un exit code diverso da 0,
 *    così gli script di valutazione possono registrarli come risultato del modello e non come crash.
 *
 * Argomenti da terminale:
 *   --config <file.yaml>   File di configurazione (sezioni agent, steps, schema, run).
 *   --prompt <testo>       Domanda dell'utente (sovrascrive run.prompt).
 *   --goal <testo>         Obiettivo del grafico; "" = nessun goal esplicito (si usa il prompt).
 *   --mode <modo>          Modalità della pipeline (sovrascrive run.agent_mode):
 *                            - full: routing LLM + lookup + analisi + grafico
 *                            - analysis: percorso fisso lookup + analisi (senza routing né grafico)
 *                            - lookup_only: esegue solo lo step lookup_sales_data
 *   --no-vis               Scorciatoia per --mode analysis.
 *   --lookup-only          Scorciatoia per --mode lookup_only.
 *   --run-id <id>          Identificativo della run (sovrascrive run.run_id).
 *   --save                 Salva i risultati della run in cache (run.save_results = true).
 *   --reuse-from <id>      Riusa i risultati di una run salvata in cache (sovrascrive run.reuse_from).
 *   -h, --help             Mostra la guida ai parametri ed esce.
 *
 * Esempi d'uso:
 *   ./build/data_agent_cpp --config config/run_config.yaml
 *   ./build/data_agent_cpp --config config/run_config.yaml --prompt "Top 5 stores by revenue" --no-vis
 *   ./build/data_agent_cpp --config config/run_config.yaml --save --run-id prova_01
 */

#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <agents-cpp/context.h>
#include <agents-cpp/llm_interface.h>
#include "config.h"
#include "data_agent.h"
#include "schema.h"
#include "utils.h"

using namespace agent_cpp;

static void print_usage(const char* prog){
    std::cerr <<
        "Uso: " << prog << " [opzioni]\n"
        "  --config <file.yaml>   configurazione (sezioni agent, steps, schema, run); senza, i default di config.h\n"
        "  --prompt <testo>       domanda dell'utente (sovrascrive run.prompt)\n"
        "  --goal <testo>         obiettivo del grafico; \"\" = nessun goal esplicito (si usa il prompt)\n"
        "  --mode <modo>          full | analysis | lookup_only (sovrascrive run.agent_mode)\n"
        "  --no-vis               come --mode analysis: lookup e analisi, senza routing e senza grafico\n"
        "  --lookup-only          come --mode lookup_only: solo lookup_sales_data\n"
        "  --run-id <id>          identificativo della run (sovrascrive run.run_id)\n"
        "  --save                 salva la run in cache (run.save_results = true)\n"
        "  --reuse-from <id>      riusa i risultati di una run in cache (run.reuse_from)\n"
        "  -h, --help             questo messaggio\n";
}

int main(int argc, char** argv){
    // --- 1. Argomenti da riga di comando: prima si leggono tutti, poi sovrascrivono lo YAML ---
    std::optional<std::string> config_path, cli_prompt, cli_goal, cli_mode, cli_run_id, cli_reuse_from;
    bool cli_save = false;

    for (int i = 1; i < argc; ++i){
        const std::string arg = argv[i];
        auto next = [&](std::optional<std::string>& out) -> bool {
            if (i + 1 >= argc){
                std::cerr << "Manca il valore dopo " << arg << "\n";
                return false;
            }
            out = argv[++i];
            return true;
        };
        bool ok = true;
        if (arg == "--config") ok = next(config_path);
        else if (arg == "--prompt") ok = next(cli_prompt);
        else if (arg == "--goal") ok = next(cli_goal);
        else if (arg == "--mode") ok = next(cli_mode);
        else if (arg == "--run-id") ok = next(cli_run_id);
        else if (arg == "--reuse-from") ok = next(cli_reuse_from);
        else if (arg == "--no-vis") cli_mode = "analysis";
        else if (arg == "--lookup-only") cli_mode = "lookup_only";
        else if (arg == "--save") cli_save = true;
        else if (arg == "-h" || arg == "--help"){ print_usage(argv[0]); return 0; }
        else {
            std::cerr << "Argomento sconosciuto: " << arg << "\n";
            ok = false;
        }
        if (!ok){
            print_usage(argv[0]);
            return 1;
        }
    }

    // --- 2. Configurazione: YAML se indicato, altrimenti i default di config.h ---
    AgentConfig config;
    RunParams run_params;
    DatabaseSchema schema;
    try {
        if (config_path){
            std::cout << "Loading configuration from: " << *config_path << "\n";
            std::tie(config, run_params, schema) = AgentConfig::from_yaml(*config_path);
        } else {
            // Senza YAML la chiave API viene solo dalla variabile d'ambiente.
            if (const char* env = std::getenv("GEMINI_API_KEY")) config.gemini_api_key = env;
            schema = DatabaseSchema::from_data_dir(config.data_dir);
        }
    } catch (const std::exception& e){
        std::cerr << "Errore di configurazione: " << e.what() << "\n";
        return 1;
    }

    // --- 3. Gli argomenti CLI hanno la precedenza sullo YAML ---
    if (cli_prompt) run_params.prompt = *cli_prompt;
    if (cli_goal) run_params.visualization_goal = *cli_goal;
    if (cli_run_id) run_params.run_id = *cli_run_id;
    if (cli_reuse_from) run_params.reuse_from = *cli_reuse_from;
    if (cli_save) run_params.save_results = true;
    if (cli_mode){
        if (*cli_mode != "full" && *cli_mode != "analysis" && *cli_mode != "lookup_only"){
            std::cerr << "Valore non valido per --mode: " << *cli_mode << " (ammessi: full, analysis, lookup_only)\n";
            return 1;
        }
        run_params.agent_mode = *cli_mode;
    }

    if (run_params.prompt.empty()){
        std::cerr << "Nessun prompt: indicalo con --prompt oppure in run.prompt nello YAML.\n";
        print_usage(argv[0]);
        return 1;
    }
    if (schema.tables.empty()){
        std::cerr << "Nessuna tabella nello schema (data_dir: " << config.data_dir << ").\n";
        return 1;
    }

    // --- 4. LLM globale: chiave API dalla configurazione (YAML o variabile d'ambiente), mai dal codice ---
    std::string api_key;
    if (config.provider == "google"){
        api_key = config.gemini_api_key;
        if (api_key.empty())
            std::cerr << "Attenzione: GEMINI_API_KEY non trovata (agent.gemini_api_key o variabile d'ambiente).\n";
    }

    auto llm = agents::createLLM(config.provider, api_key, config.model);
    if (config.provider == "ollama")
        llm->setApiBase(config.ollama_url);
    auto options = llm->getOptions();
    options.timeout_ms = 600000;
    llm->setOptions(options);

    auto context = std::make_shared<agents::Context>();
    context->setLLM(llm);

    std::cout << "Provider: " << config.provider << " | Model: " << config.model;
    if (config.provider == "ollama")
        std::cout << " | URL: " << config.ollama_url;
    std::cout << "\nPrompt: " << run_params.prompt << "\n"
              << "Visualization goal: " << (run_params.visualization_goal.empty() ? "(nessuno: si usa il prompt)" : run_params.visualization_goal) << "\n"
              << "Mode: " << run_params.agent_mode << "\n"
              << "------------------------------------------------------------\n";

    // --- 5. DuckDB ---
    duckdb_database db = nullptr;
    duckdb_connection con = nullptr;
    if (duckdb_open(nullptr, &db) == DuckDBError || duckdb_connect(db, &con) == DuckDBError || !init_database(con, schema)){
        std::cerr << "Errore inizializzazione DuckDB.\n";
        return 1;
    }

    // --- 6. Run ---
    RunOptions run_opts;
    run_opts.run_id = run_params.run_id.value_or("");
    run_opts.reuse_from = run_params.reuse_from.value_or("");
    run_opts.save_results = run_params.save_results;

    SalesDataAgent agent(context, config, schema, con);
    JsonObject result = agent.run(run_params.prompt, run_params.visualization_goal, run_params.agent_mode, run_opts);

    // --- 7. Risultati ---
    // Un errore della pipeline (es. SQL sbagliato) non è un crash: il codice di uscita resta 0 e la run è
    // comunque salvata, così il benchmark la valuta (csv = 0) come fa Python.
    if (result.contains("error") && result["error"].is_string() && !result["error"].get<std::string>().empty())
        std::cout << "\n[Pipeline Error]: " << result["error"].get<std::string>() << "\n";
    if (result.contains("answer") && result["answer"].is_array())
        std::cout << "Risposte generate: " << result["answer"].size() << "\n";
    if (result.contains("run_id"))
        std::cout << "Run ID: " << result["run_id"].get<std::string>() << "\n";

    if (result.contains("_total_run_time_sec")){
        const JsonObject step_times = result.value("_step_timings_sec", JsonObject::object());
        const JsonObject llm_times = result.value("_step_llm_timings_sec", JsonObject::object());
        const JsonObject tokens = result.value("_step_llm_tokens", JsonObject::object());
        std::cout << "\nTempo totale: " << result["_total_run_time_sec"].get<double>() << " s\n";

        // Ordine della pipeline (gli oggetti JSON sono in ordine alfabetico).
        for (const std::string step : {"decide_tool", "lookup_sales_data", "analyzing_data", "create_visualization"}){
            if (!step_times.contains(step))
                continue;   // step non eseguito (es. modalità analysis o lookup_only)
            std::cout << "  " << step << ": " << step_times.at(step).get<double>() << " s (LLM: "
                      << llm_times.value(step, 0.0) << " s)\n";

            if (!tokens.contains(step) || !tokens.at(step).is_object())
                continue;
            for (const char* role : {"agent", "judge"}){
                const JsonObject t = tokens.at(step).value(role, JsonObject::object());
                if (t.value("calls", 0) == 0)
                    continue;   // es. nessun giudice con eval: "none"
                std::cout << "      token " << (std::string(role) == "agent" ? "agente " : "giudice") << ": "
                          << t.value("prompt_tokens", 0LL) << " in, " << t.value("completion_tokens", 0LL)
                          << " out, " << t.value("calls", 0) << " chiamate\n";
            }
        }
    }

    duckdb_disconnect(&con);
    duckdb_close(&db);
    return 0;
}