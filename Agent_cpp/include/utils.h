#pragma once
#include <memory>
#include <string>
#include <vector>
#include <duckdb.h>
#include <nlohmann/json.hpp>
#include <agents-cpp/context.h>
#include "schema.h"

namespace agent_cpp{

using JsonObject = nlohmann::json;

/**
 * @brief Sostituisce tutte le occorrenze di una sottostringa all'interno di una stringa.
 * @param[in,out] str Stringa bersaglio da modificare.
 * @param from Sottostringa da cercare.
 * @param to Stringa sostitutiva.
 */
void replace_all(std::string& str, const std::string& from, const std::string& to);

/**
 * @brief Scrive il CSV in `Output/result.csv`, il file che gli step successivi (es. la visualizzazione) leggono.
 *
 * Va richiamata ogni volta che i dati "correnti" cambiano senza che LookupSalesData venga eseguito:
 * risultato preso dalla cache, oppure candidato vincitore del Best-of-N.
 * @param csv_content Contenuto CSV da salvare.
 * @return true se il file è stato scritto.
 */
bool save_csv_artifact(const std::string& csv_content);

/**
 * @brief Converte un risultato DuckDB in formato stringa CSV (RFC 4180) e lo salva in `Output/result.csv`.
 * @param result Struttura `duckdb_result` prodotta dall'esecuzione di una query.
 * @return std::string Contenuto completo della tabella in formato CSV.
 */
std::string query_result_to_csv(duckdb_result& result);

/**
 * @brief Tabella CSV letta come stringhe: intestazione e righe di dati.
 */
struct CsvTable {
    std::vector<std::string> columns;           // nomi delle colonne
    std::vector<std::vector<std::string>> rows; // dati
};

/**
 * @brief Legge un CSV completo.
 *
 * Virgole e a capo dentro le virgolette restano nel valore, `""` dentro un valore tra virgolette
 * diventa `"`. Gli spazi ai bordi delle celle vengono tolti e le righe vuote saltate; nomi e valori
 * restano come sono (nessuna normalizzazione).
 * @param csv Contenuto CSV.
 * @return Tabella vuota se il contenuto è vuoto.
 */
CsvTable parse_csv(const std::string& csv);

/**
 * @brief Inizializza il database DuckDB caricando in memoria le tabelle dai file Parquet definiti nello schema.
 * @param con Connessione attiva a DuckDB.
 * @param schema Schema contenente nomi e percorsi dei file Parquet.
 * @return true se tutte le tabelle sono state create correttamente, false in caso di errore SQL/IO.
 */
bool init_database(duckdb_connection con, const DatabaseSchema& schema);

/**
 * @brief Similarità in [0, 1] tra due stringhe: equivalente di difflib.SequenceMatcher(None, a, b).ratio().
 * @param s1 Prima stringa
 * @param s2 Seconda stringa
 * @return double 1.0 = stringhe identiche, 0.0 = completamente diverse.
 */
double sequence_similarity(const std::string& s1, const std::string& s2);

/**
 * @brief Valutatore a consenso per lookup_sales_data: per ogni candidato, IoU medio rispetto
 * a tutti gli altri candidati.
 * @param csv_list CSV dei candidati
 * @return Un punteggio per candidato.
 */
std::vector<double> evaluate_csv_consensus(const std::vector<std::string>& csv_list);

/**
 * @brief Giudice LLM dell'analisi.
 *
 * Usa lo stesso LLM dell'agente, con temperatura 0.2 e 1000 token;
 * La chiamata è misurata con timed_llm_call, quindi rientra nel tempo LLM dello step.
 * @return Punteggio in [0, 1]; 0.0 se l'analisi è vuota o la chiamata fallisce;
 *         -0.25 se il JSON del giudice non è leggibile.
 */
double judge_analysis_text(const std::string& prompt, const std::string& sql_query, const std::string& data,
                            const std::string& analysis, std::shared_ptr<agents::Context> context);

/**
 * @brief Giudice LLM della visualizzazione (adeguatezza, assi, codice, obiettivo; pesi 0.3/0.3/0.2/0.2).
 * @param visualization_goal Obiettivo del grafico.
 * @param chart_config Configurazione generata dal candidato.
 * @param chart_code Codice matplotlib generato dal candidato.
 * @param data_csv Dati dello step (CSV): da qui si ricavano colonne e prime 5 righe.
 * @return Punteggio in [0, 1]; 0.0 se configurazione o codice mancano, o se la chiamata fallisce.
 */
double judge_visualization(const std::string& visualization_goal, const JsonObject& chart_config, const std::string& chart_code,
                            const std::string& data_csv, std::shared_ptr<agents::Context> context);

}