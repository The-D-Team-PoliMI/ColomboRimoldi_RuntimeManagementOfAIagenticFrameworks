## Workflow:
   * **`decide_tool`**: Nodo router che valuta lo stato della conversazione e sceglie dinamicamente il prossimo strumento da invocare.
   * **`lookup_sales_data`**: Traduce la domanda in linguaggio naturale in una query SQL, la esegue sui file Parquet ed esporta il risultato in formato CSV.
   * **`analyzing_data`**: Genera un'analisi testuale accurata dei dati estratti.
   * **`create_visualization`**: Crea la visualizzazione grafica richiesta.

 **Chain-of-Thought**:
   
   Per migliorare l'output ogni nodo supporta un numero configurabile di iterazioni CoT: l'output prodotto dall'LLM viene raffinato iterativamente, anche gli eventuali errori prodotti dalla query o le eccezioni lanciate da matplotlib vengono iniettate nel prompt per forzare l'LLM a correggere il codice. Le iterazioni si fermano prima se due output consecutivi sono quasi identici.

 **Best-of-N**:

   Ogni nodo può generare N candidati variando temperatura o top_p; il migliore viene scelto da un valutatore senza ground truth: consenso tra i CSV dei candidati per `lookup_sales_data`, un giudice LLM per `analyzing_data` e `create_visualization`.

 **Cache**:

   Le run possono essere salvate e i risultati dei singoli nodi riusati in run successive (stessa run o run con un prompt simile).

 **Tempi e token**:

   Per ogni nodo vengono misurati il tempo totale, il tempo delle sole chiamate LLM e i token usati, separati tra agente e giudici.

---

## Struttura

```text
Agent_cpp/
├── CMakeLists.txt         
├── Makefile                
├── config/
│   └── run_config.yaml     # Configurazione della run: modello, parametri per-step, schema, prompt
├── include/
│   ├── cache.h             # Salvataggio e riuso delle run (RunCache)
│   ├── config.h            # Configurazione globale (provider, modello, API key) e per-step 
│   ├── data_agent.h        # Classe SalesDataAgent: orchestratore del grafo, Best-of-N, CoT e cache
│   ├── schema.h            # Strutture dati per il caricamento degli schemi YAML delle tabelle
│   ├── steps.h             # Dichiarazioni dei 4 nodi dell'agente e formattazione CoT
│   ├── timing.h            # Misura dei tempi e dei token delle chiamate LLM
│   └── utils.h             # CSV, valutatori (consenso e giudici LLM), utility
├── src/
│   ├── main.cpp            # Entry-point
│   ├── cache.cpp
│   ├── config.cpp          # Lettura dello YAML
│   ├── data_agent.cpp      
│   ├── schema.cpp         
│   ├── steps.cpp           
│   └── utils.cpp           
└── third_party/
    ├── difflib/            # Similarità tra stringhe (come difflib di Python)
    └── json/              
```

---

## Prerequisiti

Per compilare ed eseguire correttamente il progetto in ambiente Linux sono necessari:

* **Compilatore C++20** 
* **CMake**  **Make**
* **yaml-cpp** (libreria di sistema per il parsing della configurazione e degli schemi database)
* **Python 3** con `matplotlib`, `pandas` e `numpy` 

Per installare le dipendenze:
```bash
sudo apt update
sudo apt install build-essential cmake libyaml-cpp-dev python3 python3-matplotlib python3-pandas python3-numpy
```
* **agents-sdk (agents.cpp)** (posizionato in `../../agents-sdk` oppure `../../agents.cpp` rispetto alla cartella `Agent_cpp`)
* Un modello raggiungibile: **Ollama** in locale (es. `gemma4:e4b`) oppure **Gemini** con la chiave nella variabile d'ambiente `GEMINI_API_KEY` (mai nello YAML)

---

### Compilazione ed Esecuzione


```bash
make
```
*(La prima esecuzione impiegherà qualche secondo in più per scaricare ed estrarre automaticamente i binari di DuckDB).*

Dalla cartella `Agent_cpp`:
```bash
./build/data_agent_cpp --config config/run_config.yaml
./build/data_agent_cpp --config config/run_config.yaml --prompt "Show me the sales in Nov 2021" --mode analysis
```
Gli argomenti da riga di comando hanno la precedenza sullo YAML; `./build/data_agent_cpp --help` mostra tutte le opzioni (`--goal`, `--mode full|analysis|lookup_only`, `--save`, `--run-id`, `--reuse-from`).

I risultati vengono scritti in `Output/` (`result.csv`, `chart.png`); con `--save` la run viene salvata in `cache/agent_runs/<run_id>/`.