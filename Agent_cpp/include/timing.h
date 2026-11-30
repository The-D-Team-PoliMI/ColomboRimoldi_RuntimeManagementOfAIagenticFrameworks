#pragma once
#include <chrono>
#include <cmath>
#include <map>
#include <string>

namespace agent_cpp {

// Orologio usato per tutte le misure di tempo dell'agente
using Clock = std::chrono::steady_clock;

/**
 * @brief Secondi trascorsi da `start` a adesso, con i decimali (es. 1.734).
 */
inline double elapsed_sec(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Arrotonda a 3 cifre decimali
inline double round3(double x) {
    return std::round(x * 1000.0) / 1000.0;
}

/**
 * @brief Contatore globale del tempo speso nelle chiamate LLM dello step in corso
 *
 * Serve a separare il tempo del modello dal tempo totale dello step (DuckDB, parsing, cache...):
 * execute_step_with_config() lo azzera prima di ogni step e lo legge alla fine per _step_llm_timings_sec.
 * Restituisce un riferimento a una variabile `static` locale: un'unica istanza condivisa da tutto il programma
 */
inline double& llm_time_accumulator() {
    static double total = 0.0;
    return total;
}

/**
 * @brief Chi fa la chiamata LLM: l'agente (step, candidati, iterazioni CoT) oppure un giudice del Best-of-N.
 */
enum class LLMRole { Agent, Judge };

/**
 * @brief Token di un gruppo di chiamate LLM.
 */
struct TokenCount {
    long long prompt_tokens = 0;      // token in ingresso (prompt)
    long long completion_tokens = 0;  // token generati dal modello (thinking compreso, se il modello ragiona)
    int calls = 0;                    // chiamate LLM riuscite
};

/**
 * @brief Token usati dalle chiamate LLM dello step in corso, separati tra agente e giudici.
 */
struct LLMTokenUsage {
    TokenCount agent;   // step, candidati del Best-of-N, iterazioni CoT
    TokenCount judge;   // giudici dell'analisi e del grafico
};

/**
 * @brief Contatore globale dei token dello step in corso, gestito come llm_time_accumulator():
 * execute_step_with_config() lo azzera prima di ogni step e lo legge alla fine per _step_llm_tokens.
 */
inline LLMTokenUsage& llm_token_accumulator() {
    static LLMTokenUsage usage;
    return usage;
}

/**
 * @brief Somma all'accumulatore i token di una risposta: agents-cpp li restituisce in
 * LLMResponse::usage_metrics con le chiavi "prompt_tokens" e "completion_tokens".
 */
inline void add_token_usage(const std::map<std::string, double>& metrics, LLMRole role) {
    TokenCount& count = role == LLMRole::Judge ? llm_token_accumulator().judge : llm_token_accumulator().agent;
    if (auto it = metrics.find("prompt_tokens"); it != metrics.end())
        count.prompt_tokens += std::llround(it->second);
    if (auto it = metrics.find("completion_tokens"); it != metrics.end())
        count.completion_tokens += std::llround(it->second);
    ++count.calls;
}

/**
 * @brief Esegue una chiamata LLM e ne somma la durata a llm_time_accumulator() e i token
 * a llm_token_accumulator().
 *
 * Il tempo viene contato anche se la chiamata lancia un'eccezione (come in Python); i token solo
 * se arriva una risposta. Se `call` non restituisce una risposta LLM (es. il consenso IoU, che
 * restituisce i punteggi) i token non vengono toccati.
 * @param call Funzione/lambda senza argomenti.
 * @param role A chi attribuire i token: all'agente (default) o ai giudici (judge_chat).
 * @return Il valore restituito dalla chiamata.
 */
template <typename F>
auto timed_llm_call(F&& call, LLMRole role = LLMRole::Agent) {
    struct Guard {
        const Clock::time_point start = Clock::now();
        ~Guard() { llm_time_accumulator() += elapsed_sec(start); }
    };

    Guard guard;
    auto response = call();
    if constexpr (requires { response.usage_metrics; })
        add_token_usage(response.usage_metrics, role);
    return response;
}

}