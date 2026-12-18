#include "data_agent.h"
#include "timing.h"
#include "utils.h"
#include <agents-cpp/llm_interface.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace agent_cpp {

namespace fs = std::filesystem;

static constexpr double COT_SIMILARITY_THRESHOLD = 0.95;
static constexpr double CACHE_SIMILARITY_THRESHOLD = 0.3;
static constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

static bool has_error(const JsonObject& r){
    return r.contains("error") && r.at("error").is_string() && !r.at("error").get<std::string>().empty();
}

// 8 caratteri esadecimali casuali
static std::string generate_run_id(){
    std::random_device rd;
    std::ostringstream ss;
    ss << std::hex << std::setw(8) << std::setfill('0') << rd();
    return ss.str();
}

// Arrotonda a 4 decimali i punteggi salvati in _step_eval_scores
static double round4(double x){
    return std::isfinite(x) ? std::round(x * 10000.0) / 10000.0 : x;
}

// Scrive in result[key][step_name] il valore dello step, conservando le voci degli step precedenti.
static void record_step_value(JsonObject& result, const JsonObject& state, const char* key,
                              const std::string& step_name, const JsonObject& value){
    JsonObject values = state.value(key, JsonObject::object());
    values[step_name] = value;
    result[key] = values;
}

// Tempo (s) di uno step sommato a quello già registrato nella run, in result[key][step_name] (si somma solo il decide_tool)
static void accumulate_step_seconds(JsonObject& result, const JsonObject& state, const char* key,
                                    const std::string& step_name, double seconds){
    JsonObject values = state.value(key, JsonObject::object());
    const double previous = (values.contains(step_name) && values[step_name].is_number())
                          ? values[step_name].get<double>() : 0.0;
    values[step_name] = round3(previous + seconds);
    result[key] = values;
}

// Token di un ruolo (agente o giudice) sommati a quelli già registrati.
static JsonObject add_token_count(const JsonObject& previous, const TokenCount& c){
    auto get = [&](const char* k){ return previous.is_object() ? previous.value(k, 0LL) : 0LL; };
    return JsonObject{{"prompt_tokens", get("prompt_tokens") + c.prompt_tokens},
                      {"completion_tokens", get("completion_tokens") + c.completion_tokens},
                      {"calls", get("calls") + c.calls}};
}

// Token di uno step sommati a quelli già registrati nella run.
static void accumulate_step_tokens(JsonObject& result, const JsonObject& state, const std::string& step_name,
                                   const LLMTokenUsage& usage){
    JsonObject values = state.value("_step_llm_tokens", JsonObject::object());
    const JsonObject previous = (values.contains(step_name) && values[step_name].is_object())
                              ? values[step_name] : JsonObject::object();
    values[step_name] = JsonObject{
        {"agent", add_token_count(previous.value("agent", JsonObject::object()), usage.agent)},
        {"judge", add_token_count(previous.value("judge", JsonObject::object()), usage.judge)}};
    result["_step_llm_tokens"] = values;
}

// Indice del punteggio massimo; a parità il primo..
static size_t argmax(const std::vector<double>& scores){
    return static_cast<size_t>(std::ranges::max_element(scores) - scores.begin());
}

static std::string format_params(const std::vector<std::pair<double, double>>& params, const std::string& bon_param){
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < params.size(); ++i){
        const auto& [t, p] = params[i];
        if (i) ss << ", ";
        if (bon_param == "top_p") ss << p;
        else ss << t;
    }
    ss << "]";
    return ss.str();
}


SalesDataAgent::SalesDataAgent(std::shared_ptr<agents::Context> context, const AgentConfig& config,
                               const DatabaseSchema& schema, duckdb_connection con): 
                context_(std::move(context)), config_(config), schema_(schema), con_(con), cache_(config.cache_dir) {}

std::shared_ptr<agents::Context> SalesDataAgent::context_for_step(const StepConfig& sc){
    const std::string provider = sc.provider.value_or(config_.provider);
    const std::string model = sc.model.value_or(config_.model);
    if (provider == config_.provider && model == config_.model)
        return context_;

    const auto key = std::make_pair(provider, model);
    if (auto it = step_contexts_.find(key); it != step_contexts_.end())
        return it->second;

    // se il client non esiste, lo creiamo
    const std::string api_key = provider == "google" ? config_.gemini_api_key : "";
    auto llm = agents::createLLM(provider, api_key, model);
    if (provider == "ollama")
        llm->setApiBase(config_.ollama_url);
    auto opts = llm->getOptions();
    opts.timeout_ms = context_->getLLM()->getOptions().timeout_ms;   // stesso timeout dell'LLM globale
    llm->setOptions(opts);

    auto ctx = std::make_shared<agents::Context>();
    ctx->setLLM(llm);
    std::cout << "[" << sc.step_name << "] LLM dedicato: " << provider << " / " << model << "\n";
    step_contexts_[key] = ctx;
    return ctx;
}

void SalesDataAgent::apply_candidate_options(const std::shared_ptr<agents::Context>& ctx, const StepConfig& sc,
                                             double temp, double top_p){
    auto llm = ctx->getLLM();
    auto opts = llm->getOptions();
    opts.temperature = temp;
    opts.top_p = top_p;
    opts.max_tokens = sc.max_tokens;
    llm->setOptions(opts);
}

JsonObject SalesDataAgent::invoke_step_raw(const std::string& step_name, const JsonObject& state,
                                           const std::shared_ptr<agents::Context>& ctx){
    if (step_name == "decide_tool")
        return DecideTool(state, ctx);
    if (step_name == "lookup_sales_data")
        return LookupSalesData(state, ctx, schema_, con_);
    if (step_name == "analyzing_data")
        return AnalyzingData(state, ctx);
    if (step_name == "create_visualization")
        return CreateVisualization(state, ctx);
    return state;
}


JsonObject SalesDataAgent::finalize_cot_diagnostics(JsonObject result, const JsonObject& base_state,
                                                    const std::string& step_name, const JsonObject& diagnostics) const {
    result.erase("_cot_previous_response");
    result.erase("_cot_previous_chart_config");
    result.erase("_cot_execution_error");

    JsonObject per_step = base_state.value("_cot_diagnostics_per_step", JsonObject::object());
    if (result.contains("_cot_diagnostics_per_step") && result["_cot_diagnostics_per_step"].is_object())
        for (auto& [k, v] : result["_cot_diagnostics_per_step"].items())
            per_step[k] = v;
    per_step[step_name] = diagnostics;
    result["_cot_diagnostics_per_step"] = per_step;
    return result;
}

JsonObject SalesDataAgent::apply_cot_iterations(const std::string& step_name, const JsonObject& base_state, const JsonObject& initial_result,
                                                int cot_n, const std::shared_ptr<agents::Context>& ctx){
    const int requested_iterations = std::max(cot_n, 1);
    JsonObject diagnostics = {
        {"requested_iterations", requested_iterations},
        {"attempted_iterations", 1},
        {"executed_iterations", 1},
        {"early_stop", false},
        {"stop_reason", "requested_depth_reached"},
        {"similarity_threshold", COT_SIMILARITY_THRESHOLD},
        {"similarities", JsonObject::array()},
        {"final_similarity", nullptr}
    };

    if (requested_iterations <= 1)
        return finalize_cot_diagnostics(initial_result, base_state, step_name, diagnostics);

    JsonObject result = initial_result;
    std::string previous_output = extract_step_output(step_name, result);
    JsonObject previous_chart_config = result.value("chart_config", JsonObject::object());
    std::string execution_error = result.value("error", "");

    for (int cot_i = 1; cot_i < requested_iterations; ++cot_i){
        diagnostics["attempted_iterations"] = cot_i + 1;
        std::cout << "\n[" << step_name << "] CoT iteration " << (cot_i + 1)
                  << "/" << requested_iterations << ": starting refinement...\n";

        JsonObject iter_state = base_state;
        iter_state["_cot_previous_response"] = previous_output;
        if (step_name == "create_visualization" && previous_chart_config.is_object() && !previous_chart_config.empty())
            iter_state["_cot_previous_chart_config"] = previous_chart_config;
        iter_state["_cot_execution_error"] = execution_error;
        iter_state["error"] = "";

        JsonObject new_result;
        try {
            new_result = invoke_step_raw(step_name, iter_state, ctx);
        } catch (const std::exception& e) {
            diagnostics["early_stop"] = diagnostics["executed_iterations"].get<int>() < requested_iterations;
            diagnostics["stop_reason"] = "refinement_error";
            std::cout << "[" << step_name << "] CoT iteration " << (cot_i + 1)
                      << "/" << requested_iterations << " failed: " << e.what() << "\n";
            break;
        }

        diagnostics["executed_iterations"] = cot_i + 1;
        const std::string new_error = new_result.value("error", "");
        if (!new_error.empty()){
            std::cout << "[" << step_name << "] CoT iteration " << (cot_i + 1)
                      << "/" << requested_iterations << ": execution error — " << new_error << "\n";
            result = new_result;
            previous_output = extract_step_output(step_name, new_result);
            if (step_name == "create_visualization" && new_result.contains("chart_config") && new_result["chart_config"].is_object())
                previous_chart_config = new_result["chart_config"];
            execution_error = new_error;
            continue;
        }

        const std::string new_output = extract_step_output(step_name, new_result);
        const double ratio = sequence_similarity(previous_output, new_output);
        std::cout << std::fixed << std::setprecision(3)
                  << "[" << step_name << "] CoT iteration " << (cot_i + 1)
                  << "/" << requested_iterations << ": similarity=" << ratio << "\n";

        result = new_result;
        if (step_name == "create_visualization" && new_result.contains("chart_config") && new_result["chart_config"].is_object())
            previous_chart_config = new_result["chart_config"];
        execution_error = "";
        diagnostics["similarities"].push_back(ratio);
        diagnostics["final_similarity"] = ratio;

        if (ratio >= COT_SIMILARITY_THRESHOLD){
            diagnostics["early_stop"] = diagnostics["executed_iterations"].get<int>() < requested_iterations;
            diagnostics["stop_reason"] = "converged";
            std::cout << "[" << step_name << "] CoT early stop: output converged (similarity="
                      << ratio << " >= " << COT_SIMILARITY_THRESHOLD << ")\n\n";
            break;
        }
        previous_output = new_output;
    }
    return finalize_cot_diagnostics(result, base_state, step_name, diagnostics);
}


bool SalesDataAgent::has_evaluator(const std::string& step_name, const StepConfig& sc){
    return sc.eval_mode != "none" &&
           (step_name == "lookup_sales_data" || step_name == "analyzing_data" || step_name == "create_visualization");
}

double SalesDataAgent::score_candidate(const std::string& step_name, const JsonObject& result, const JsonObject& state) const {
    if (step_name == "analyzing_data"){
        std::string analysis;
        if(result.contains("answer") && result["answer"].is_array() && !result["answer"].empty() && result["answer"][0].is_string())
            analysis = result["answer"][0].get<std::string>();
        return judge_analysis_text(state.value("prompt", result.value("prompt", "")), state.value("sql_query", result.value("sql_query", "")), 
                                    state.value("data", result.value("data", "")), analysis, context_);
    }

    if (step_name == "create_visualization"){
        std::string code;
        if (result.contains("answer") && result["answer"].is_array() && !result["answer"].empty() && result["answer"].back().is_string())
            code = result["answer"].back().get<std::string>();
        std::string goal = state.value("visualization_goal", "");
        if (goal.empty())
            goal = state.value("prompt", "");
        return judge_visualization(goal, result.value("chart_config", JsonObject::object()), code,
                                   result.value("data", state.value("data", "")), context_);
    }
    return 0.0;
}

StepResults SalesDataAgent::load_cached_results(const std::string& prompt, const RunOptions& opts){
    if (!opts.reuse_from.empty()){
        auto loaded = cache_.load_all_step_results(opts.reuse_from);
        if (!loaded.empty())
            std::cout << "[SalesDataAgent] Loaded cached results from run: " << opts.reuse_from << "\n";
        else
            std::cerr << "[SalesDataAgent] Warning: no cached results found for run: " << opts.reuse_from << "\n";
        return loaded;
    }
    const bool any_step_uses_cache = std::ranges::any_of(config_.steps, [](const auto& entry){
        const StepConfig& sc = entry.second;
        return sc.enabled && sc.use_cache;
    });
    if (any_step_uses_cache){
        auto similar = cache_.find_similar_runs(prompt, 3, CACHE_SIMILARITY_THRESHOLD);
        if (!similar.empty()){
            std::cout << "[SalesDataAgent] Found " << similar.size() << " similar run(s), reusing: " << similar.front() << "\n";
            return cache_.load_all_step_results(similar.front());
        }
    }
    return {};
}

std::optional<JsonObject> SalesDataAgent::lookup_cached_step(const std::string& step_name, const JsonObject& state,
                                                             const StepConfig& sc){
    auto it = cached_step_results_.find(step_name);
    if (it == cached_step_results_.end() || it->second.empty()){
        if (!cached_step_results_.empty())
            std::cout << "[" << step_name << "] Cache miss\n";
        return std::nullopt;
    }

    const std::vector<JsonObject>& candidates = it->second;
    std::cout << "[" << step_name << "] Found " << candidates.size() << " cached result(s)\n";

    // "skip" prende il primo; "auto" con più candidati e un valutatore per candidato li rivaluta e prende l'argmax.
    size_t best_idx = 0;
    if (sc.cache_mode == "auto" && candidates.size() > 1 && has_evaluator(step_name, sc) && step_name != "lookup_sales_data"){
        std::vector<double> scores;
        for (const auto& c : candidates){
            double s = 0.0;
            try { s = score_candidate(step_name, c, state); } catch (...) { s = 0.0; }
            scores.push_back(s);
        }
        best_idx = argmax(scores);
        std::cout << "[" << step_name << "] Re-selected cached result " << (best_idx + 1) << "/" << candidates.size() << "\n";
    } else
        std::cout << "[" << step_name << "] Using cached result (" << sc.cache_mode << " mode)\n";

    JsonObject result = candidates[best_idx];

    if (has_error(result)){
        std::cout << "[" << step_name << "] Cached result contains an error, ignoring it\n";
        return std::nullopt;
    }

    result["prompt"] = state.value("prompt", "");
    result["visualization_goal"] = state.value("visualization_goal", "");

    // Lo step è stato riusato, non eseguito: tempo zero per questa run.
    accumulate_step_seconds(result, state, "_step_timings_sec", step_name, 0.0);
    accumulate_step_seconds(result, state, "_step_llm_timings_sec", step_name, 0.0);
    accumulate_step_tokens(result, state, step_name, LLMTokenUsage{});

    // LookupSalesData non gira: Output/result.csv va riscritto con i dati riusati.
    if (result.contains("data") && result["data"].is_string() && !result["data"].get<std::string>().empty())
        save_csv_artifact(result["data"].get<std::string>());
    if (step_name == "create_visualization")
        std::cout << "[" << step_name << "] Nota: Output/chart.png non viene rigenerato dalla cache\n";

    current_run_step_results_[step_name] = candidates;
    return result;
}

void SalesDataAgent::invalidate_downstream_cache(const std::string& step_name){
    static const std::vector<std::string> pipeline = {"lookup_sales_data", "analyzing_data", "create_visualization"};
    auto it = std::find(pipeline.begin(), pipeline.end(), step_name);
    if (it == pipeline.end())
        return;
    for (++it; it != pipeline.end(); ++it)
        if (cached_step_results_.erase(*it) > 0)
            std::cout << "[" << step_name << "] Step regenerated: discarding cached '" << *it << "'\n";
}

void SalesDataAgent::save_run_to_cache(const std::string& run_id, const std::string& prompt,
                                       const std::string& visualization_goal, const std::string& mode,
                                       const JsonObject& final_state){
    try {
        cache_.save_run(run_id, prompt, config_.to_json(), current_run_step_results_, final_state,
                        JsonObject{{"visualization_goal", visualization_goal}, {"mode", mode}});
        std::cout << "[SalesDataAgent] Run saved with ID: " << run_id << "\n";
    } catch (const std::exception& e){
        std::cerr << "[SalesDataAgent] Warning: failed to save run to cache: " << e.what() << "\n";
    }
}


JsonObject SalesDataAgent::run_candidate(const std::string& step_name, const JsonObject& state, const StepConfig& sc,
                                         const std::shared_ptr<agents::Context>& ctx, int idx,
                                         double temp, double top_p, bool with_bon_param){
    apply_candidate_options(ctx, sc, temp, top_p);
    if (sc.cot_n > 1)
        std::cout << "[" << step_name << "] CoT iteration 1/" << sc.cot_n << ": starting initial run...\n";

    JsonObject result = invoke_step_raw(step_name, state, ctx);
    result = apply_cot_iterations(step_name, state, result, sc.cot_n, ctx);   // con cot_n = 1 aggiunge solo le diagnostiche

    result["_temperature"] = temp;
    result["_top_p"] = top_p;
    if (with_bon_param)
        result["_bon_param"] = sc.bon_param;
    result["_run_idx"] = idx;
    return result;
}

JsonObject SalesDataAgent::execute_step_with_config(const std::string& step_name, const JsonObject& state){
    StepConfig sc = config_.get_step_config(step_name);
    sc.step_name = step_name;
    if (!sc.enabled){
        std::cout << "[" << step_name << "] Step disabled, skipping\n";
        return state;
    }

    if (sc.use_cache){
        if (auto cached = lookup_cached_step(step_name, state, sc))
            return *cached;
    }

    const auto step_start = Clock::now();
    llm_time_accumulator() = 0.0;
    llm_token_accumulator() = LLMTokenUsage{};

    const auto ctx = context_for_step(sc);
    const auto params = sc.get_candidate_params();
    const int n = static_cast<int>(params.size());
    const bool evaluate = has_evaluator(step_name, sc);

    std::vector<JsonObject> results;
    std::vector<double> scores;

    if (n == 1){
        const auto& [temp, top_p] = params[0];
        JsonObject result;
        try {
            result = run_candidate(step_name, state, sc, ctx, 0, temp, top_p, false);
        } catch (const std::exception& e){
            std::cout << "[" << step_name << "] Error: " << e.what() << "\n";
            result = state;
            result["error"] = e.what();
        }
        // il valutatore gira anche con n = 1: il punteggio viene solo registrato (nessuna scelta),
        // ma la chiamata al giudice costa tempo. Con `eval: "none"` nello YAML non viene chiamato.
        if (evaluate){
            if (step_name == "lookup_sales_data")
                scores = evaluate_csv_consensus({result.value("data", "")});   // con un candidato vale 1.0
            else {
                try { scores = {score_candidate(step_name, result, state)}; } catch (...) {}
            }
        }
        results.push_back(std::move(result));
    } else {
        // --- Best-of-N ---
        std::cout << "[" << step_name << "] Running best-of-" << n << " varying " << sc.bon_param << ": "
                  << format_params(params, sc.bon_param) << "\n";

        for (int i = 0; i < n; ++i){
            if (i > 0)
                std::cout << "\n\n";
            const auto& [temp, top_p] = params[static_cast<size_t>(i)];

            std::ostringstream varying_ss;
            varying_ss << (sc.bon_param == "top_p" ? top_p : temp);
            const std::string varying = varying_ss.str();

            if (step_name == "create_visualization")
                fs::remove("Output/chart.png");

            try {
                JsonObject result = run_candidate(step_name, state, sc, ctx, i, temp, top_p, true);
                if (step_name == "create_visualization" && fs::exists("Output/chart.png"))
                    fs::copy_file("Output/chart.png", "Output/chart_cand_" + std::to_string(i) + ".png",
                                  fs::copy_options::overwrite_existing);

                double score = 0.0;
                if (evaluate && step_name != "lookup_sales_data"){
                    try {
                        score = score_candidate(step_name, result, state);
                    } catch (const std::exception& e){
                        std::cout << "  Run " << (i + 1) << "/" << n << ": eval error: " << e.what() << "\n";
                        score = 0.0;
                    }
                    std::cout << std::fixed << std::setprecision(3) << "  Run " << (i + 1) << "/" << n
                              << " (" << sc.bon_param << "=" << varying << "): score=" << score << "\n";
                } else if (evaluate)
                    std::cout << "  Run " << (i + 1) << "/" << n << " (" << sc.bon_param << "=" << varying
                              << "): score=pending (batch eval)\n";
                else
                    std::cout << "  Run " << (i + 1) << "/" << n << " (" << sc.bon_param << "=" << varying
                              << "): done (no evaluator set)\n";

                results.push_back(std::move(result));
                scores.push_back(score);
            } catch (const std::exception& e){
                std::cout << "  Run " << (i + 1) << "/" << n << " failed: " << e.what() << "\n";
                JsonObject err = state;
                err["error"] = e.what();
                err["_temperature"] = temp;
                err["_top_p"] = top_p;
                err["_bon_param"] = sc.bon_param;
                err["_run_idx"] = i;
                results.push_back(std::move(err));
                scores.push_back(NEG_INF);
            }
        }
        if (evaluate && step_name == "lookup_sales_data"){
            std::vector<std::string> csvs;
            for (const auto& r : results)
                csvs.push_back(r.value("data", ""));
            scores = timed_llm_call([&]{ return evaluate_csv_consensus(csvs); });
            std::cout << "[" << step_name << "] Batch eval scores: [";
            for (size_t i = 0; i < scores.size(); ++i)
                std::cout << (i ? ", " : "") << std::fixed << std::setprecision(3) << scores[i];
            std::cout << "]\n";
        }
    }

    // se tutti i candidati falliscono prende il primo
    const bool all_failed = scores.empty() || std::all_of(scores.begin(), scores.end(), [](double s){ return s == NEG_INF; });
    const size_t best_idx = (n > 1 && !all_failed) ? argmax(scores) : 0;
    JsonObject best = results[best_idx];

    if (n > 1 && !all_failed){
        best["_best_idx"] = best_idx;
        best["_all_scores"] = scores;
        std::cout << "[" << step_name << "] Selected run " << (best_idx + 1) << "/" << n
                  << " (score=" << std::fixed << std::setprecision(3) << scores[best_idx] << ")\n";
    }

    if (step_name == "lookup_sales_data" && n > 1){
        const std::string data = best.value("data", "");
        if (!data.empty())
            save_csv_artifact(data);
    } else if (step_name == "create_visualization" && n > 1){
        const std::string win = "Output/chart_cand_" + std::to_string(best_idx) + ".png";
        if (fs::exists(win))
            fs::copy_file(win, "Output/chart.png", fs::copy_options::overwrite_existing);
        for (int i = 0; i < n; ++i)
            fs::remove("Output/chart_cand_" + std::to_string(i) + ".png");
    }

    if (!scores.empty()){
        std::vector<double> rounded;
        for (double s : scores)
            rounded.push_back(round4(s));
        record_step_value(best, state, "_step_eval_scores", step_name, JsonObject{
            {"scores", rounded}, {"best_idx", best_idx}, {"best_score", round4(scores[best_idx])}});
    }
    accumulate_step_seconds(best, state, "_step_timings_sec", step_name, elapsed_sec(step_start));
    accumulate_step_seconds(best, state, "_step_llm_timings_sec", step_name, llm_time_accumulator());
    accumulate_step_tokens(best, state, step_name, llm_token_accumulator());

    results[best_idx] = best;
    current_run_step_results_[step_name] = results;
    invalidate_downstream_cache(step_name);
    return best;
}


JsonObject SalesDataAgent::run(const std::string& prompt, const std::string& visualization_goal,
                               const std::string& mode, const RunOptions& opts){
    if (mode != "full" && mode != "analysis" && mode != "lookup_only")
        throw std::invalid_argument("Modalità non valida: '" + mode + "' (ammesse: full, analysis, lookup_only)");
    const bool lookup_only = (mode == "lookup_only");
    const bool no_vis = (mode != "full");   // "analysis" e "lookup_only": niente routing e niente grafico

    const std::string run_id = opts.run_id.empty() ? generate_run_id() : opts.run_id;
    current_run_step_results_.clear();
    cached_step_results_ = load_cached_results(prompt, opts);

    const auto run_start = Clock::now();   
    JsonObject state = {
        {"prompt", prompt},
        {"visualization_goal", visualization_goal},
        {"data", ""},
        {"sql_query", ""},
        {"chart_config", JsonObject::object()},
        {"answer", JsonObject::array()},
        {"tool_choice", "None"},
        {"error", ""}
    };

    if (lookup_only){
        std::cout << "[Agent] Running only lookup_sales_data\n";
        state = execute_step_with_config("lookup_sales_data", state);
    } else if (no_vis){
        // Percorso fisso senza routing LLM
        std::cout << "[Agent] Running agent without visualization\n";
        std::cout << "\n\nTool selected: lookup_sales_data\n";
        state = execute_step_with_config("lookup_sales_data", state);
        std::cout << "\n\nTool selected: analyzing_data\n";
        state = execute_step_with_config("analyzing_data", state);
        if (state.contains("answer") && state["answer"].is_array() && !state["answer"].empty())
            std::cout << "\nAgent response: " << state["answer"][0].get<std::string>() << "\n";
    } else {
        std::cout << "Running the graph...\n";
        std::set<std::string> executed_tools;
        const int max_iterations = 10;   // limite di sicurezza contro i loop del routing

        for (int iter = 0; iter < max_iterations; ++iter){
            state = execute_step_with_config("decide_tool", state);
            std::string next_tool = state.value("tool_choice", "end");

            // Guardrail deterministico: un tool già eseguito non viene ripetuto.
            if (executed_tools.contains(next_tool)){
                if (!executed_tools.contains("lookup_sales_data"))
                    next_tool = "lookup_sales_data";
                else if (!executed_tools.contains("analyzing_data"))
                    next_tool = "analyzing_data";
                else if (!executed_tools.contains("create_visualization") && !visualization_goal.empty())
                    next_tool = "create_visualization";
                else
                    next_tool = "end";
            }
            state["tool_choice"] = next_tool;

            if (next_tool == "end" || next_tool.empty()){
                std::cout << "[SalesDataAgent] Transizione verso END. Workflow completato.\n";
                break;
            }

            std::cout << "[SalesDataAgent] Routing verso il nodo: " << next_tool << "\n";
            state = execute_step_with_config(next_tool, state);
            executed_tools.insert(next_tool);

            if (has_error(state)){
                std::cerr << "[SalesDataAgent] Errore nel nodo " << next_tool << ": "
                          << state["error"].get<std::string>() << "\n";
                break;
            }
        }
        std::cout << "[Graph] Execution completed.\n";
    }

    state["_total_run_time_sec"] = round3(elapsed_sec(run_start));
    if (opts.save_results)
        save_run_to_cache(run_id, prompt, visualization_goal, mode, state);
    state["run_id"] = run_id;
    return state;
}

}