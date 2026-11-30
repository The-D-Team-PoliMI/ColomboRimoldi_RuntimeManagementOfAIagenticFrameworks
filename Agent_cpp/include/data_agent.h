#pragma once
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include <agents-cpp/context.h>
#include <duckdb.h>
#include "cache.h"
#include "config.h"
#include "schema.h"
#include "steps.h"

namespace agent_cpp {

using JsonObject = nlohmann::json;
using StepResults = std::map<std::string, std::vector<JsonObject>>;

/**
 * @brief Opzioni di caching di una singola esecuzione.
 */
struct RunOptions {
    std::string run_id;         // Identificativo della run; vuoto = generato (8 caratteri esadecimali)
    std::string reuse_from;     // run_id da cui caricare i risultati degli step
    bool save_results = false;  // true = salva la run in cache
};

/**
 * @brief Orchestratore dell'agente: grafo degli step, Best-of-N, CoT, cache e misura dei tempi.
 */
class SalesDataAgent {
    public:
        /**
         * @param context Contesto con il client LLM.
         * @param config Configurazione globale e per step.
         * @param schema Schema del database.
         * @param con Connessione DuckDB già inizializzata.
         */
        SalesDataAgent(std::shared_ptr<agents::Context> context, const AgentConfig& config,
                       const DatabaseSchema& schema, duckdb_connection con);

        /**
         * @brief Run completa.
         * @param visualization_goal Obiettivo del grafico; vuoto = si usa il prompt.
         * @param mode "full", "analysis", "lookup_only".
         * @return Stato finale.
         * @throws std::invalid_argument se `mode` non è uno dei tre valori ammessi.
         */
        JsonObject run(const std::string& prompt, const std::string& visualization_goal = "",
                       const std::string& mode = "full", const RunOptions& opts = RunOptions());

    private:
        std::shared_ptr<agents::Context> context_;
        AgentConfig config_;
        DatabaseSchema schema_;
        duckdb_connection con_;
        RunCache cache_;
        StepResults cached_step_results_;            // Risultati caricati dalla cache per questa run
        StepResults current_run_step_results_;       // Tutti i candidati prodotti (o riusati) in questa run

        // Contesti per gli step con provider/modello diversi da quelli globali, creati alla prima richiesta.
        std::map<std::pair<std::string, std::string>, std::shared_ptr<agents::Context>> step_contexts_;

        // --- Cache ---
        StepResults load_cached_results(const std::string& prompt, const RunOptions& opts);
        std::optional<JsonObject> lookup_cached_step(const std::string& step_name, const JsonObject& state, const StepConfig& sc);
        void invalidate_downstream_cache(const std::string& step_name);
        void save_run_to_cache(const std::string& run_id, const std::string& prompt, const std::string& visualization_goal, 
                                const std::string& mode, const JsonObject& final_state);

        // --- Esecuzione degli step ---
        /** @brief Contesto da usare per lo step: quello globale, oppure uno dedicato se lo step ha override del modello. */
        std::shared_ptr<agents::Context> context_for_step(const StepConfig& sc);

        /** @brief Imposta temperatura, top_p e max_tokens del candidato sull'LLM dello step. */
        void apply_candidate_options(const std::shared_ptr<agents::Context>& ctx, const StepConfig& sc, double temp, double top_p);

        JsonObject invoke_step_raw(const std::string& step_name, const JsonObject& state, const std::shared_ptr<agents::Context>& ctx);

        /** @brief Un candidato: opzioni LLM, chiamata iniziale, iterazioni CoT, metadati _temperature/_top_p/... */
        JsonObject run_candidate(const std::string& step_name, const JsonObject& state, const StepConfig& sc,
                                 const std::shared_ptr<agents::Context>& ctx, int idx, double temp, double top_p, bool with_bon_param);

        /** @brief Punteggio di un candidato con il giudice dello step (analisi e grafico). Lookup: consenso a batch in execute_step_with_config. */
        double score_candidate(const std::string& step_name, const JsonObject& result, const JsonObject& state) const;

        /** @brief true se lo step ha un valutatore senza GT attivo (eval != "none"). */
        static bool has_evaluator(const std::string& step_name, const StepConfig& sc);

        JsonObject execute_step_with_config(const std::string& step_name, const JsonObject& state);

        // --- CoT ---
        JsonObject finalize_cot_diagnostics(JsonObject result, const JsonObject& base_state,
                                            const std::string& step_name, const JsonObject& diagnostics) const;
        JsonObject apply_cot_iterations(const std::string& step_name, const JsonObject& base_state,  const JsonObject& initial_result, 
                                        int cot_n, const std::shared_ptr<agents::Context>& ctx);
};

}