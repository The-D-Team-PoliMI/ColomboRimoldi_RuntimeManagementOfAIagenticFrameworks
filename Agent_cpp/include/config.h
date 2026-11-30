#pragma once
#include <optional>
#include <string>
#include <utility>
#include <tuple>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>
#include "schema.h"

namespace agent_cpp {

/**
 * @brief Iperparametri di un singolo step: Best-of-N, generazione, cache e CoT.
 */
struct StepConfig {
    int n = 1;                                   // numero di candidati BoN (1 = niente BoN)
    std::string bon_param = "temperature";       // parametro BoN: "temperature" | "top_p" 
    double temp_min = 0.1;
    double temp_max = 0.1;
    int max_tokens = 2000;
    double top_p_min = 1.0;
    double top_p_max = 1.0;
    int cot_n = 1;
    bool enabled = true;
    std::string eval_mode = "default";          // Valutatore per il BoN: "default" = attivo, "none" = disattivo 
    bool use_cache = true;                      // uso della cache
    std::string cache_mode = "auto";             // modalità cache: "auto" | "skip"
    std::string step_name = "";

    //  Override del modello per questo step (nullopt = eredita da AgentConfig)
    std::optional<std::string> provider = std::nullopt;
    std::optional<std::string> model = std::nullopt;

    /**
     * @brief coppia (temperature, top_p) dei candidati
     * 
     * Il parametro scelto varia linearmente tra min e max
     * l'altro resta al valore minimo. Con n <= 1 c'è un solo candidato.
     */
    std::vector<std::pair<double, double>> get_candidate_params() const;

    /** @brief Scrive la configurazione in json  */
    nlohmann::json to_json() const;
};

/**
 * @brief Parametri della singola esecuzione, dalla sezione `run` dello YAML.
 */
struct RunParams {
    std::string prompt = "";
    std::string visualization_goal = ""; // stringa vuota => si usa il prompt
    std::string agent_mode = "full";             // "full" | "analysis" | "lookup_only"
    std::optional<std::string> run_id = std::nullopt;
    bool save_results = false;
    std::optional<std::string> reuse_from = std::nullopt;
};

/**
 * @brief Configurazione globale dell'agente con i parametri per step.
 *
 * I default valgono solo se non si carica uno YAML;
 */
struct AgentConfig {
    std::string provider = "google";
    std::string model = "gemini-3.5-flash-lite";
    std::string ollama_url = "http://127.0.0.1:11434/api";
    std::string gemini_api_key = "";
    std::string data_dir = "../data";
    std::string cache_dir = "./cache/agent_runs";

    std::unordered_map<std::string, StepConfig> steps = {
        {"decide_tool", StepConfig{
            .temp_min = 0.1, .temp_max = 0.1, .max_tokens = 2000,
            .eval_mode = "none", .use_cache = false, .step_name = "decide_tool"}},
        {"lookup_sales_data", StepConfig{
            .temp_min = 0.1, .temp_max = 0.3, .max_tokens = 2000, .step_name = "lookup_sales_data"}},
        {"analyzing_data", StepConfig{
            .temp_min = 0.1, .temp_max = 0.7, .max_tokens = 3000, .step_name = "analyzing_data"}},
        {"create_visualization", StepConfig{
            .temp_min = 0.1, .temp_max = 0.5, .max_tokens = 2000, .step_name = "create_visualization"}}
    };

    /** @brief Configurazione di uno step; se lo step non esiste restituisce uno StepConfig di default. */
    const StepConfig& get_step_config(const std::string& step_name) const;

    /** @brief Configurazione modificabile di uno step (la crea se non esiste). */
    StepConfig& get_mutable_step_config(const std::string& step_name);

    /** @brief Scrive la configurazione in json */
    nlohmann::json to_json() const;

    /**
     * @brief Carica la configurazione da YAML.
     *
     * @param yaml_path Percorso del file YAML.
     * @return (configurazione, parametri della run, schema del database).
     * @throws std::runtime_error se il file manca, non è YAML valido o contiene un valore non valido
     */
    static std::tuple<AgentConfig, RunParams, DatabaseSchema> from_yaml(const std::string& yaml_path);
};

} 