#include "config.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace agent_cpp{

std::vector<std::pair<double, double>> StepConfig::get_candidate_params() const{
    if (n <= 1)
        return {{temp_min, top_p_min}};

    // Valore i-esimo
    auto linspace = [this](double lo, double hi, int i){
        return lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
    };

    std::vector<std::pair<double, double>> params;
    params.reserve(n);
    for (int i = 0; i < n; ++i){
        if (bon_param == "top_p")
            params.emplace_back(temp_min, linspace(top_p_min, top_p_max, i));
        else
            params.emplace_back(linspace(temp_min, temp_max, i), top_p_min);
    }
    return params;
}

nlohmann::json StepConfig::to_json() const {
    // converte un std::optional in JSON: se l'optional contiene un valore restituisce quel valore, se è vuoto restituisce null.
    auto opt = [](const auto& o) -> nlohmann::json { return o ? nlohmann::json(*o) : nlohmann::json(nullptr); };
    return nlohmann::json{
        {"n", n}, {"bon_param", bon_param}, {"temp_min", temp_min}, {"temp_max", temp_max},
        {"max_tokens", max_tokens}, {"top_p_min", top_p_min}, {"top_p_max", top_p_max},
        {"provider", opt(provider)}, {"model", opt(model)},
        {"eval", eval_mode}, {"use_cache", use_cache}, {"cache_mode", cache_mode},
        {"cot_n", cot_n}, {"enabled", enabled}, {"step_name", step_name}
    };
}

const StepConfig& AgentConfig::get_step_config(const std::string& step_name) const {
    auto it = steps.find(step_name);
    if (it != steps.end())
        return it->second;
    static const StepConfig default_cfg;
    return default_cfg;
}

StepConfig& AgentConfig::get_mutable_step_config(const std::string& step_name){
    StepConfig& sc = steps[step_name];
    sc.step_name = step_name;
    return sc;
}

nlohmann::json AgentConfig::to_json() const {
    nlohmann::json steps_json = nlohmann::json::object();
    for (const auto& [name, sc] : steps)
        steps_json[name] = sc.to_json();
    return nlohmann::json{
        {"provider", provider}, {"model", model}, {"ollama_url", ollama_url}, {"steps", steps_json}
    };
}

namespace{

const std::vector<std::string> STEP_NAMES = {"decide_tool", "lookup_sales_data", "analyzing_data", "create_visualization"};

// Legge node[key] in `out` se la chiave c'è e non è null. In caso di tipo sbagliato l'errore indica la chiave.
template <typename T>
void read(const YAML::Node& node, const char* key, T& out, const std::string& where){
    const YAML::Node v = node[key];
    if (!v || v.IsNull())
        return;
    try {
        out = v.as<T>();
    } catch (const YAML::Exception&) {
        throw std::runtime_error("Valore non valido per '" + where + "." + key + "'");
    }
}

// Stessa cosa per i campi opzionali: con un valore presente, l'optional viene valorizzato.
template <typename T>
void read(const YAML::Node& node, const char* key, std::optional<T>& out, const std::string& where){
    T tmp{};
    const YAML::Node v = node[key];
    if (!v || v.IsNull())
        return;
    read(node, key, tmp, where);
    out = tmp;
}

//Controlla che un valore letto dallo YAML sia tra quelli ammessi
void require_one_of(const std::string& value, const std::set<std::string>& allowed, const std::string& where){
    if (allowed.count(value))
        return;
    std::string list;
    for (const auto& a : allowed)
        list += (list.empty() ? "" : ", ") + a;
    throw std::runtime_error("Valore '" + value + "' non valido per '" + where + "' (ammessi: " + list + ")");
}

// Applica a `sc` le chiavi di uno step
void apply_step_node(StepConfig& sc, const YAML::Node& sn, const std::string& where){
    read(sn, "n", sc.n, where);
    read(sn, "bon_param", sc.bon_param, where);
    read(sn, "temp_min", sc.temp_min, where);
    read(sn, "temp_max", sc.temp_max, where);
    read(sn, "max_tokens", sc.max_tokens, where);
    read(sn, "top_p_min", sc.top_p_min, where);
    read(sn, "top_p_max", sc.top_p_max, where);
    read(sn, "provider", sc.provider, where);
    read(sn, "model", sc.model, where);
    read(sn, "eval", sc.eval_mode, where);
    read(sn, "use_cache", sc.use_cache, where);
    read(sn, "cache_mode", sc.cache_mode, where);
    read(sn, "cot_n", sc.cot_n, where);
    read(sn, "enabled", sc.enabled, where);

    require_one_of(sc.bon_param, {"temperature", "top_p"}, where + ".bon_param");
    require_one_of(sc.cache_mode, {"auto", "skip"}, where + ".cache_mode");
    require_one_of(sc.eval_mode, {"default", "none"}, where + ".eval");
    if (sc.provider)
        require_one_of(*sc.provider, {"ollama", "google"}, where + ".provider");
    if (sc.n < 1)
        throw std::runtime_error("'" + where + ".n' deve essere >= 1");
    if (sc.cot_n < 1)
        throw std::runtime_error("'" + where + ".cot_n' deve essere >= 1");
}

bool is_known_step(const std::string& name){
    return std::find(STEP_NAMES.begin(), STEP_NAMES.end(), name) != STEP_NAMES.end();
}

}

std::tuple<AgentConfig, RunParams, DatabaseSchema> AgentConfig::from_yaml(const std::string& yaml_path_str){
    namespace fs = std::filesystem;
    const fs::path yaml_path = fs::absolute(yaml_path_str);
    if (!fs::exists(yaml_path))
        throw std::runtime_error("File di configurazione non trovato: " + yaml_path.string());

    YAML::Node root;
    try {
        root = YAML::LoadFile(yaml_path.string());
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("YAML non valido in " + yaml_path.string() + ": " + e.what());
    }
    const fs::path config_dir = yaml_path.parent_path();

    AgentConfig config;
    RunParams run_params;

    // Agentconfig:
    if (const YAML::Node a = root["agent"]){
        read(a, "model", config.model, "agent");
        read(a, "provider", config.provider, "agent");
        read(a, "ollama_url", config.ollama_url, "agent");
        read(a, "gemini_api_key", config.gemini_api_key, "agent");
    }
    require_one_of(config.provider, {"ollama", "google"}, "agent.provider");

    // Chiave nello YAML assente o null: si usa la variabile d'ambiente
    if (config.gemini_api_key.empty())
        if (const char* env = std::getenv("GEMINI_API_KEY"))
            config.gemini_api_key = env;

    // Steps:
    if (const YAML::Node s = root["steps"]){
        for (const auto& kv : s){
            const std::string step_name = kv.first.as<std::string>();
            if (!is_known_step(step_name)){
                std::cerr << "[AgentConfig::from_yaml] Attenzione: step sconosciuto '" << step_name << "' ignorato\n";
                continue;
            }
            apply_step_node(config.get_mutable_step_config(step_name), kv.second, "steps." + step_name);
        }
    }

    // Schema:
    std::string data_dir = config.data_dir;
    if (const YAML::Node sc = root["schema"])
        read(sc, "data_dir", data_dir, "schema");
    fs::path data_path(data_dir);
    if (!data_path.is_absolute())
        data_path = config_dir / data_path;
    config.data_dir = fs::weakly_canonical(data_path).string();

    DatabaseSchema schema;
    try {
        schema = DatabaseSchema::from_data_dir(config.data_dir);
    } catch (const std::exception& e) {
        std::cerr << "[AgentConfig::from_yaml] Attenzione: impossibile caricare lo schema da "
                  << config.data_dir << ": " << e.what() << "\n";
    }

    // Run:
    if (const YAML::Node r = root["run"]){
        read(r, "prompt", run_params.prompt, "run");
        read(r, "visualization_goal", run_params.visualization_goal, "run");
        read(r, "agent_mode", run_params.agent_mode, "run");
        read(r, "run_id", run_params.run_id, "run");
        read(r, "save_results", run_params.save_results, "run");
        read(r, "reuse_from", run_params.reuse_from, "run");
    }
    require_one_of(run_params.agent_mode, {"full", "analysis", "lookup_only"}, "run.agent_mode");
    return {config, run_params, schema};
}

} 