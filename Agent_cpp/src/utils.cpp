#include "utils.h"
#include "timing.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <regex>
#include <sstream>
#include <vector>
#include <difflib.h>

namespace agent_cpp{

void replace_all(std::string& str, const std::string& from, const std::string& to){
    if (from.empty())
        return;
    size_t start_pos = 0;
    while((start_pos = str.find(from, start_pos)) != std::string::npos){
        str.replace(start_pos, from.length(), to);
        start_pos += to.length();
    }
}

bool save_csv_artifact(const std::string& csv_content){
    namespace fs = std::filesystem;
    fs::create_directories("Output");

    std::ofstream out_file("Output/result.csv");
    if (!out_file.is_open()){
        std::cerr << "[LookupSalesData] Errore apertura file in Output/result.csv\n";
        return false;
    }
    out_file << csv_content;
    return true;
}

// Formatta una cella CSV: se il valore contiene virgole, virgolette o a capo lo mette tra virgolette
// e raddoppia le virgolette interne, es. Portland, OR -> "Portland, OR" e Store "A" -> "Store ""A""".
static std::string csv_field(const std::string& value){
    if (value.find_first_of(",\"\n\r") == std::string::npos)
        return value;
    std::string out = "\"";
    for (char c : value){
        if (c == '"')
            out += '"';
        out += c;
    }
    return out + "\"";
}

std::string query_result_to_csv(duckdb_result& result){
    std::stringstream ss;
    idx_t col_count = duckdb_column_count(&result);
    idx_t row_count = duckdb_row_count(&result);

    for (idx_t col = 0; col < col_count; ++col){
        const char* name = duckdb_column_name(&result, col);
        ss << csv_field(name ? name : "") << (col < col_count - 1 ? "," : "");
    }
    ss << "\n";

    for (idx_t row = 0; row < row_count; ++row){
        for (idx_t col = 0; col < col_count; ++col){
            char* val = duckdb_value_varchar(&result, col, row);
            ss << csv_field(val ? val : "") << (col < col_count - 1 ? "," : "");
            if (val)
                duckdb_free(val);
        }
        ss << "\n";
    }

    std::string csv_content = ss.str();
    save_csv_artifact(csv_content);
    return csv_content;
}

bool init_database(duckdb_connection con, const DatabaseSchema& schema){
    for (const auto& table : schema.tables){
        std::string query = "CREATE TABLE " + table.name + " AS SELECT * FROM read_parquet('" + table.file_path + "');";
        duckdb_result res;
        if (duckdb_query(con, query.c_str(), &res) == DuckDBError){
            const char* err = duckdb_result_error(&res);
            std::cerr << "[LookupSalesData] Errore caricamento tabella " << table.name
                      << ": " << (err ? err : "unknown error") << std::endl;
            duckdb_destroy_result(&res);
            return false;
        }
        duckdb_destroy_result(&res);
    }
    return true;
}

// usa la libreria third_party/difflib
double sequence_similarity(const std::string& a, const std::string& b){
    difflib::SequenceMatcher<std::string> sm(a, b);
    return sm.ratio();
}


namespace {

// toglie gli spazi bianchi all'inizio e alla fine di una stringa, lasciando intatti quelli in mezzo
std::string trim_str(const std::string& s){
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos)
        return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}


// Controlla se una stringa è un numero completo e, se lo è, scrive il valore in out.
// Restituisce true solo se tutta la stringa è un numero finito.
bool parse_number(const std::string& s, double& out){
    if (s.empty())
        return false;
    try {
        size_t idx = 0;
        out = std::stod(s, &idx);
        return idx == s.size() && std::isfinite(out);
    } catch (...) {
        return false;
    }
}

// Converte un double in stringa con al massimo 15 cifre significative, senza zeri inutili in coda.
std::string format_number(double v){
    std::ostringstream ss;
    ss << std::setprecision(15) << v;
    return ss.str();
}

// Riconosce le date ISO
const std::regex& date_regex(){
    static const std::regex re(R"(^(\d{4})-(\d{2})(-(\d{2}))?([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$)");
    return re;
}

/**
 * Normalizza i valori colonna per colonna:
 *  - colonna tutta numerica: interi se tutti i valori sono interi, altrimenti arrotondati a 2 decimali;
 *  - colonna tutta di date: formato YYYY-MM-DD;
 *  - altrimenti: stringa senza spazi ai bordi (già fatto dal parser).
 */
void normalize_table(CsvTable& t){
    for (size_t c = 0; c < t.columns.size(); ++c){
        if (t.rows.empty())
            return;

        bool all_numeric = true, all_integer = true;
        for (const auto& row : t.rows){
            double v = 0.0;
            if (c >= row.size() || !parse_number(row[c], v)){
                all_numeric = false;
                break;
            }
            if (v != std::round(v))
                all_integer = false;
        }
        if (all_numeric){
            for (auto& row : t.rows){
                double v = std::stod(row[c]);
                row[c] = all_integer ? format_number(std::round(v)) : format_number(std::round(v * 100.0) / 100.0);
            }
            continue;
        }

        bool all_dates = true;
        for (const auto& row : t.rows){
            if (c >= row.size() || !std::regex_match(row[c], date_regex())){
                all_dates = false;
                break;
            }
        }
        if (all_dates){
            for (auto& row : t.rows){
                std::smatch m;
                std::regex_match(row[c], m, date_regex());
                const std::string day = m[4].matched ? m[4].str() : "01";
                row[c] = m[1].str() + "-" + m[2].str() + "-" + day;
            }
        }
    }
}

/**
 * Due righe combaciano se ogni coppia di celle confrontata è "uguale":
 * numeri con differenza <= atol, oppure stringhe uguali ignorando " 00:00:00", oppure YYYY-MM contro YYYY-MM-01.
 * @param r1, r2       Righe da confrontare.
 * @param col_indices  Coppie (colonna in r1, colonna in r2) da confrontare.
 * @param atol         Tolleranza assoluta per i valori numerici.
 */
bool row_cells_match(const std::vector<std::string>& r1, const std::vector<std::string>& r2,
                     const std::vector<std::pair<size_t, size_t>>& col_indices, double atol){
    for (const auto& [i1, i2] : col_indices){
        if (i1 >= r1.size() || i2 >= r2.size())
            return false;
        const std::string& a = r1[i1];
        const std::string& b = r2[i2];

        double v1 = 0.0, v2 = 0.0;
        if (parse_number(a, v1) && parse_number(b, v2) && std::abs(v1 - v2) <= atol)
            continue;

        std::string sa = a, sb = b;
        replace_all(sa, " 00:00:00", "");
        replace_all(sb, " 00:00:00", "");
        if (sa == sb)
            continue;

        // YYYY-MM equivale a YYYY-MM-01
        if (sa.size() >= 7 && sb.size() >= 7 && sa.substr(0, 7) == sb.substr(0, 7)){
            if ((sa.size() == 7 && sb.size() == 10 && sb.compare(7, 3, "-01") == 0) ||
                (sb.size() == 7 && sa.size() == 10 && sa.compare(7, 3, "-01") == 0))
                continue;
        }
        return false;
    }
    return true;
}

// CSV pronto per il confronto IoU: nomi delle colonne in minuscolo e valori normalizzati.
CsvTable parse_csv_string(const std::string& csv_str){
    CsvTable table = parse_csv(csv_str);
    for (auto& col : table.columns){
        std::transform(col.begin(), col.end(), col.begin(), [](unsigned char ch){ return std::tolower(ch); });
    }
    normalize_table(table);
    return table;
}

/**
 * IoU a livello di riga tra due tabelle, in [0, 1]:
 * righe abbinate / (righe t1 + righe t2 - righe abbinate). L'ordine delle righe non conta.
 * Colonne identiche e nello stesso ordine: confronto per posizione; altrimenti solo le colonne con lo
 * stesso nome; nessuna colonna in comune o tabella vuota: 0. 
 * @param t1, t2  Tabelle già normalizzate (parse_csv_string).
 * @param atol    Tolleranza assoluta per i valori numerici.
 */
double compare_csv_tables_iou(const CsvTable& t1, const CsvTable& t2, double atol = 0.05){
    if (t1.rows.empty() || t2.rows.empty())
        return 0.0;

    std::vector<std::pair<size_t, size_t>> col_indices;
    if (t1.columns == t2.columns){
        for (size_t i = 0; i < t1.columns.size(); ++i)
            col_indices.emplace_back(i, i);
    } else {
        for (size_t i = 0; i < t1.columns.size(); ++i){
            auto it = std::find(t2.columns.begin(), t2.columns.end(), t1.columns[i]);
            if (it != t2.columns.end())
                col_indices.emplace_back(i, static_cast<size_t>(it - t2.columns.begin()));
        }
        if (col_indices.empty())
            return 0.0;
    }

    // Abbinamento greedy: per ogni riga di t1 la prima riga libera di t2 che corrisponde.
    std::vector<bool> used(t2.rows.size(), false);
    size_t matched = 0;
    for (const auto& r1 : t1.rows){
        for (size_t j = 0; j < t2.rows.size(); ++j){
            if (!used[j] && row_cells_match(r1, t2.rows[j], col_indices, atol)){
                used[j] = true;
                ++matched;
                break;
            }
        }
    }
    size_t total = t1.rows.size() + t2.rows.size() - matched;
    return total > 0 ? static_cast<double>(matched) / static_cast<double>(total) : 0.0;
}

} // namespace

CsvTable parse_csv(const std::string& csv){
    CsvTable table;
    std::vector<std::string> cells;
    std::string cell;
    bool in_quotes = false;
    bool header_done = false;

    // Chiude la riga corrente: la prima riga non vuota è l'intestazione, le righe vuote si saltano.
    auto end_row = [&]{
        cells.push_back(trim_str(cell));
        cell.clear();
        if (!(cells.size() == 1 && cells[0].empty())){
            if (!header_done){
                table.columns = std::move(cells);
                header_done = true;
            } else
                table.rows.push_back(std::move(cells));
        }
        cells.clear();
    };

    // Un solo passaggio su tutto il testo: l'a capo chiude la riga solo fuori dalle virgolette,
    // quindi "riga1\nriga2" resta un valore unico (prima il testo veniva diviso in righe in anticipo).
    for (size_t i = 0; i < csv.size(); ++i){
        const char c = csv[i];
        if (c == '"'){
            if (in_quotes && i + 1 < csv.size() && csv[i + 1] == '"'){
                cell += '"';          // "" dentro le virgolette = una virgoletta nel valore
                ++i;
            } else
                in_quotes = !in_quotes;
        } else if (c == ',' && !in_quotes){
            cells.push_back(trim_str(cell));
            cell.clear();
        } else if (c == '\n' && !in_quotes)
            end_row();                // l'eventuale \r prima di \n lo toglie trim_str
        else
            cell += c;
    }
    if (!cell.empty() || !cells.empty())
        end_row();                    // ultima riga senza a capo finale
    return table;
}

std::vector<double> evaluate_csv_consensus(const std::vector<std::string>& csv_list){
    const size_t n = csv_list.size();
    if (n <= 1)
        return std::vector<double>(n, 1.0);

    std::vector<CsvTable> tables(n);
    std::vector<bool> has_data(n, false);
    for (size_t i = 0; i < n; ++i){
        has_data[i] = !trim_str(csv_list[i]).empty();
        if (has_data[i])
            tables[i] = parse_csv_string(csv_list[i]);
    }

    std::vector<double> scores(n, 0.0);
    for (size_t i = 0; i < n; ++i){
        if (!has_data[i])
            continue;
        double total = 0.0;
        int count = 0;
        for (size_t j = 0; j < n; ++j){
            if (i == j || !has_data[j])
                continue;
            total += compare_csv_tables_iou(tables[i], tables[j]);
            ++count;
        }
        scores[i] = count > 0 ? total / count : 0.0;
    }
    return scores;
}

namespace {

/**
 * Chiamata al giudice con temperatura 0.2 e 1000 token.
 * Usa lo stesso modello dell'agente e ne ripristina le opzioni all'uscita,
 * anche se la chiamata lancia un'eccezione. Il tempo viene sommato al tempo LLM dello step,
 */
std::string judge_chat(const std::shared_ptr<agents::Context>& context, const std::string& prompt){
    auto llm = context->getLLM();
    const auto orig_opts = llm->getOptions();

    struct RestoreOptions {
        std::function<void()> restore;
        ~RestoreOptions(){ restore(); }
    } guard{[&]{ llm->setOptions(orig_opts); }};

    auto judge_opts = orig_opts;
    judge_opts.temperature = 0.2;
    judge_opts.max_tokens = 1000;
    llm->setOptions(judge_opts);

    auto response = timed_llm_call([&]{ return llm->chat(prompt); }, LLMRole::Judge);
    return response.content;
}

// Estrae il primo oggetto JSON dalla risposta, togliendo eventuali code fence.
std::optional<JsonObject> extract_json(std::string raw){
    replace_all(raw, "```json", "");
    replace_all(raw, "```", "");
    const size_t start = raw.find('{');
    const size_t end = raw.rfind('}');
    if (start == std::string::npos || end == std::string::npos || end <= start)
        return std::nullopt;
    try {
        return JsonObject::parse(raw.substr(start, end - start + 1));
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

//Estrae dal JSON del giudice il voto di un singolo criterio.
// Se il voto non c'è o non è un numero, restituisce un valore di riserva.
double criterion_score(const JsonObject& j, const char* criterion, double missing_default){
    if (!j.contains(criterion) || !j[criterion].is_object())
        return missing_default;
    const auto& c = j[criterion];
    if (c.contains("score") && c["score"].is_number())
        return c["score"].get<double>();
    return missing_default;
}

const char* ANALYSIS_JUDGE_PROMPT = R"(You are an expert evaluator assessing a data analysis response.
For the evaluation is important you consider the information that was available for the analysis, if the SQL result is wrong or has missing data, this problem shouldn't affect the analysis score.

### CONTEXT
USER QUESTION: {prompt}
SQL QUERY: {sql_query}
SQL RESULTS:
{data}

### ANALYSIS TO EVALUATE
{analysis}

### EVALUATION RUBRIC (Rate 1-5 for each)

**CORRECTNESS (1-5)**
Does the analysis accurately interpret the SQL results? Are numerical values correct?
[1=Wrong, 3=Mostly correct, 5=Perfect]

**COMPLETENESS (1-5)**
Does it fully address all parts of the user's question using available data?
[1=Incomplete, 3=Main points covered, 5=Comprehensive]

**FAITHFULNESS (1-5)**
Does it only use information from SQL results? No hallucinated facts?
[1=Major hallucinations, 3=Minor issues, 5=Fully grounded]

### OUTPUT
Return ONLY valid JSON:
{
  "correctness": {"score": <1-5>, "reasoning": "<brief>", "issues": []},
  "completeness": {"score": <1-5>, "reasoning": "<brief>", "missing": []},
  "faithfulness": {"score": <1-5>, "reasoning": "<brief>", "hallucinations": []}
})";

const char* VIS_JUDGE_NO_GT_PROMPT = R"(You are an expert data visualization evaluator. Assess the quality of a generated visualization based on the data and the user's goal. There is NO reference visualization — evaluate standalone quality.

## VISUALIZATION GOAL
{visualization_goal}

## AVAILABLE DATA
Columns: {data_columns}
Sample rows:
{data_sample}

## GENERATED OUTPUT
Chart Configuration:
{gen_config}

Chart Code:
```python
{gen_code}
```

## EVALUATION CRITERIA

Rate each criterion on a scale of 1-5:

### 1. DATA SUITABILITY
Is the chart type appropriate for the data structure?
- Bar/column for categorical comparisons, line for time-series trends, scatter for correlations, area for cumulative values
- Does the data have enough points/categories for this chart type?
[1=Wrong chart type for data, 3=Acceptable, 5=Ideal choice]

### 2. AXIS MAPPING
Are the X and Y axes using appropriate columns from the data?
- The config may have 'y_axis' (single column), 'y_axes' (list of columns for wide-format multi-series), or 'y_axis'+'group_by' (long-format multi-series where series are filtered by a discriminator column). All are valid.
- Do the column names in the config actually exist in the data? For 'y_axes', each listed column must exist. For 'y_axis'+'group_by', both y_axis and group_by must exist as actual data columns.
- Are the axes semantically correct (e.g., time on X, measure on Y)?
- For comparison goals (A vs B for different years/categories): a single y_axis with group_by pointing to the discriminator column is correct; y_axes with columns that DON'T exist in data should score low.
[1=Wrong/missing columns, 3=Acceptable mapping or missing one series, 5=Perfect mapping with all required series]

### 3. CODE QUALITY
Will the matplotlib code execute correctly and produce a readable chart?
- Syntactically correct Python/matplotlib
- Proper data references, labels, and formatting
- Would plt.show() produce a clean output?
[1=Would fail/unreadable, 3=Minor issues, 5=Clean and correct]

### 4. GOAL ALIGNMENT
Does the visualization effectively address the user's goal?
- Does it show the right information to answer the user's question?
- Is the title/labeling informative?
[1=Misses the goal, 3=Partially addresses it, 5=Fully addresses the goal]

## OUTPUT FORMAT
Return ONLY valid JSON:
{
  "data_suitability": {"score": <1-5>, "reasoning": "<brief>"},
  "axis_mapping": {"score": <1-5>, "reasoning": "<brief>", "columns_exist": <true/false>},
  "code_quality": {"score": <1-5>, "reasoning": "<brief>", "would_render": <true/false>},
  "goal_alignment": {"score": <1-5>, "reasoning": "<brief>"}
})";

/**
 * Anteprima dei dati per il prompt del giudice del grafico:
 * intestazione + prime `max_rows` righe, ogni colonna allineata a destra alla sua cella più lunga.
 * @param csv          Dati dello step in formato CSV.
 * @param max_rows     Numero massimo di righe di dati da mostrare.
 * @param[out] columns_out  Nomi delle colonne (per {data_columns} del prompt).
 * @return Tabella come testo; "" se il CSV è vuoto.
 */
std::string format_data_sample(const std::string& csv, size_t max_rows, std::vector<std::string>& columns_out){
    const CsvTable table = parse_csv(csv);
    if (table.columns.empty())
        return "";
    columns_out = table.columns;

    // Intestazione + prime `max_rows` righe, stampate insieme.
    std::vector<std::vector<std::string>> rows{table.columns};
    for (size_t r = 0; r < table.rows.size() && r < max_rows; ++r)
        rows.push_back(table.rows[r]);

    std::vector<size_t> widths(columns_out.size(), 0);
    for (const auto& r : rows)
        for (size_t c = 0; c < r.size() && c < widths.size(); ++c)
            widths[c] = std::max(widths[c], r[c].size());

    std::ostringstream out;
    for (size_t r = 0; r < rows.size(); ++r){
        for (size_t c = 0; c < widths.size(); ++c){
            const std::string cell = c < rows[r].size() ? rows[r][c] : "";
            if (c > 0)
                out << ' ';
            out << std::setw(static_cast<int>(widths[c])) << cell;
        }
        if (r + 1 < rows.size())
            out << '\n';
    }
    return out.str();
}

} // namespace

double judge_analysis_text(const std::string& prompt, const std::string& sql_query, const std::string& data,
                           const std::string& analysis, std::shared_ptr<agents::Context> context){
    if (analysis.empty())
        return 0.0;

    std::string formatted = ANALYSIS_JUDGE_PROMPT;
    replace_all(formatted, "{prompt}", prompt);
    replace_all(formatted, "{sql_query}", sql_query);
    replace_all(formatted, "{data}", data.size() > 2000 ? data.substr(0, 2000) : data);
    replace_all(formatted, "{analysis}", analysis);

    try {
        const std::string raw = judge_chat(context, formatted);
        const JsonObject j = extract_json(raw).value_or(JsonObject::object());
        const double avg = (criterion_score(j, "correctness", 0.0) +
                            criterion_score(j, "completeness", 0.0) +
                            criterion_score(j, "faithfulness", 0.0)) / 3.0;

        for (const char* criterion : {"correctness", "completeness", "faithfulness"}){
            std::ostringstream score_str;
            score_str << criterion_score(j, criterion, 0.0);
            const std::string reasoning = (j.contains(criterion) && j[criterion].is_object())
                ? j[criterion].value("reasoning", "") : "Missing";
            std::cout << "  [text eval] " << criterion << ": " << score_str.str() << "/5 — " << reasoning << "\n";
        }
        return (avg - 1.0) / 4.0;
    } catch (const std::exception& e) {
        std::cerr << "Judge evaluation error: " << e.what() << "\n";
        return 0.0;
    }
}

double judge_visualization(const std::string& visualization_goal, const JsonObject& chart_config,
                           const std::string& chart_code, const std::string& data_csv, std::shared_ptr<agents::Context> context){
    if (chart_config.is_null() || chart_config.empty() || chart_code.empty())
        return 0.0;

    std::vector<std::string> columns;
    std::string sample = format_data_sample(data_csv, 5, columns);
    if (sample.size() > 1500)
        sample = sample.substr(0, 1500);
    std::string columns_str;
    for (size_t i = 0; i < columns.size(); ++i)
        columns_str += (i ? ", " : "") + columns[i];

    std::string formatted = VIS_JUDGE_NO_GT_PROMPT;
    replace_all(formatted, "{visualization_goal}", visualization_goal);
    replace_all(formatted, "{data_columns}", columns_str);
    replace_all(formatted, "{data_sample}", sample);
    replace_all(formatted, "{gen_config}", chart_config.dump(2));
    replace_all(formatted, "{gen_code}", chart_code.size() > 2000 ? chart_code.substr(0, 2000) : chart_code);

    try {
        const std::string raw = judge_chat(context, formatted);
        const JsonObject j = extract_json(raw).value_or(JsonObject::object());

        static const std::vector<std::pair<const char*, double>> weights = {
            {"data_suitability", 0.30}, {"axis_mapping", 0.30}, {"code_quality", 0.20}, {"goal_alignment", 0.20}};
        double total = 0.0;
        for (const auto& [criterion, weight] : weights){
            const double raw_score = criterion_score(j, criterion, 1.0);
            total += weight * (raw_score - 1.0) / 4.0;
            const std::string reasoning = (j.contains(criterion) && j[criterion].is_object())
                ? j[criterion].value("reasoning", "") : "Missing";
        std::ostringstream score_str;
        score_str << raw_score;
        std::cout << "  [vis eval] " << criterion << ": " << score_str.str() << "/5 — " << reasoning << "\n";
        }
        return total;
    } catch (const std::exception& e) {
        std::cerr << "No-GT visualization judge error: " << e.what() << "\n";
        return 0.0;
    }
}

}