# Architektur: Lokaler KI-Text-Prüfer (`ARCHITECTURE.md`)

# Was es ist:
Dieses Dokument beschreibt den technischen Aufbau der Anwendung: **was** an welcher Stelle passiert, **wie** die einzelnen Schichten zusammenspielen und **wo** im Code (`ki_text_pruefer.py`) jede Komponente implementiert ist.

---

## 1. Systemübersicht & Schichtenmodell

Die Anwendung ist bewusst als **Single-File-Python-Monolith** (`ki_text_pruefer.py`, 2.525 Zeilen) ohne externen Server-Zwang gebaut. Alle Analysen laufen vollständig lokal; optionale Pakete (`pypdf`, `spacy`, `torch`/`transformers`, `nltk`) werden beim Start defensiv importiert und degradieren bei Fehlen sauber auf Fallbacks.

```mermaid
flowchart TB
    subgraph UI["Präsentationsschicht"]
        GUI["Tkinter GUI — launch_gui() (L1931–L2484)"]
        CLI["CLI-Einstieg — main() (L2491–L2525)"]
    end

    subgraph ORCH["Orchestrierung & Konfiguration"]
        CFG["Persistenz (~/.ki_text_pruefer_config.json) (L62–L107)"]
        DOC["analyze_document() (L1662–L1841)"]
        SEG["Stufe 0: segment_text() (L939–L1012)"]
        REP["Stufe 3: format_report_markdown() (L1844–L1924)"]
    end

    subgraph S1["Stufe 1: Passagen-Analyse — analyze_passage() (L1019–L1462)"]
        MODA["Modul A: Technik, ISBN/DOI (L362–L369, L468–L500)"]
        MODB["Modul B: Stil, AI-Slop, Struktur (L131–L303)"]
        MODC["Modul C: spaCy, Info-Theorie, Valenz, Hedges (L503–L776)"]
        SPANS["Span-Konfliktauflösung — resolve_spans() (L921–L932)"]
    end

    subgraph S2["Stufe 2: Optionale KI-Nachprüfung"]
        LM["Stufe 2a: Lokales Causal-LM (L779–L918, L1469–L1543)\nPPL + GLTR Top-10 + NLL-Std"]
        OLL["Stufe 2b: Lokales Ollama HTTP-API (L1547–L1655)\n/api/ps, /api/tags, /api/generate"]
    end

    subgraph STORE["Lokale Ressourcen & Prozess-Caches"]
        CACHES["_SPACY_CACHE / _PPL_MODEL_CACHE / _WORDNET_STATE (L378–L380)"]
        MODELS["Lokale Modell-Ordner (dbmdz/, laemmlein/)"]
    end

    GUI --> DOC
    CLI --> DOC
    GUI <--> CFG
    CLI --> CFG
    DOC --> SEG
    SEG --> S1
    S1 --> LM
    LM --> OLL
    OLL --> REP
    MODC <--> CACHES
    LM <--> CACHES
    LM <--> MODELS
```

---

## 2. Repository- & Dateistruktur

| Pfad | Rolle |
| :--- | :--- |
| `ki_text_pruefer.py` | Vollständige Anwendung (Regelwerke, Analyse-Pipeline, LM-/Ollama-Clients, GUI, CLI). |
| `dbmdz/` | Mitgeliefertes lokales Sprachmodell `dbmdz/german-gpt2` (Auto-Default, falls nichts anderes konfiguriert ist). |
| `laemmlein/` *(optional, lokal)* | Manuell heruntergeladenes `LSX-UniWue/LLaMmlein_1B`-Modell (nicht im Git-Repo). |
| `~/.ki_text_pruefer_config.json` | Benutzer-Konfiguration im Home-Verzeichnis (`ppl_model`, `use_perplexity`, `ppl_all_passages`, `use_ollama`, `ollama_model`, `sensitivity`). |
| `README.md` | Installations- und Bedienungsanleitung. |
| `DOKUMENTATION.md` | Fachliche Beschreibung aller Kennzahlen, Schwellenwerte und Bewertungslogik. |
| `ARCHITECTURE.md` | Dieses Dokument (technische Code-Landkarte). |

---

## 3. Datenmodell & Prozess-Caches

### Kern-Datenstrukturen (`ki_text_pruefer.py`, `L388–L426`)
- **`TextSpan` (`L388–L393`):** Repräsentiert eine einzelne farbig markierte Fundstelle innerhalb einer Passage (`start`, `end`, `category` aus `tech|phrase|structure|buzzword|human`, `priority`, `explanation`).
- **`PassageResult` (`L397–L409`):** Ergebnis eines analysierten Textblocks (`index`, `text`, `word_count`, `sentence_count`, `score`, `label`, `hard_tell`, `reasons`, `metrics`, `spans`, `ollama_note`, `perplexity`).
- **`DocumentReport` (`L413–L426`):** Gesamtergebnis über alle Passagen inkl. wortgewichteter Prozentanteile (`ai_share_percent`, `strong_ai_percent`, `gray_zone_percent`, `human_percent`), genutzter Backends und dokumentweiter Hinweise.

### In-Memory-Caches (`L378–L380`)
Damit wiederholte Analysen in der GUI schnell bleiben, werden teure Ressourcen pro Python-Prozess nur einmal initialisiert:
- **`_PPL_MODEL_CACHE` (`L378`):** Speichert pro Modellpfad das Tupel `(tokenizer, model, device, eff_max_len, tier)`.
- **`_SPACY_CACHE` (`L379`):** Speichert das geladene deutsche `spaCy`-Modell `(nlp, model_name)`.
- **`_WORDNET_STATE` (`L380`):** Speichert einmalig `(verfügbar, wordnet_modul)`, um wiederholte NLTK-Imports pro Passage zu vermeiden.

---

## 4. Komponenten-Karte: Was wird wie und wo gemacht?

### 4.1 Konfiguration & Modell-Erkennung (`L62–L107`)
- **Was:** Laden/Speichern der Nutzereinstellungen und Ermitteln des Perplexitäts-Modells.
- **Wo:** `load_user_config()` (`L65–L73`), `save_user_config()` (`L76–L85`), `get_saved_ppl_model()` (`L88–L107`).
- **Wie:** Liest `~/.ki_text_pruefer_config.json`. Ist dort kein gültiger Ordner hinterlegt, prüft `get_saved_ppl_model()` automatisch `Path(__file__).resolve().parent / "dbmdz"` (falls `config.json` existiert) und fällt erst danach auf die HuggingFace-ID `"dbmdz/german-gpt2"` zurück.

### 4.2 Regelwerke, Wortlisten & Profile (`L110–L375`)
- **Was:** Alle Kalibrierungsprofile, Regex-Muster und Wortlisten für Deutsch.
- **Wo:**
  - `SENSITIVITY_PROFILES` (`L110–L129`): Schwellenwerte (`gray_threshold`, `strong_threshold`) und `multiplier` für `Konservativ`, `Ausgewogen`, `Streng`.
  - `GERMAN_AI_PHRASES` (`L131–L187`, 55 Muster) & `MODERN_AI_STEM_PATTERNS` (`L189–L240`, 50 Stämme): AI-Slop-Floskeln, Buzzwords und Verben.
  - Strukturmuster (`L242–L298`): Satzanfangs-Konnektoren, Kopula-Ersatzverben, oberflächliche Nebensätze, Closer-Schlusssätze, negativer Parallelismus, dramatische Doppelpunkte, rhetorische Frage-Antwort-Muster, Rule of Three, Listen-Schablonen.
  - Semantik/Valenz/Mensch-Signale (`L300–L375`): `MODAL_PARTICLES`, `GERMAN_HEDGES`, `GERMAN_POSITIVE_SMOOTH_WORDS`, `GERMAN_NEGATIVE_STRONG_WORDS`, `CONCRETE_OBJECT_WORDS`, `CHATBOT_TECH_PATTERNS` (inkl. Flag `md_only`), `AUSTRIACISMS_HELVETISMS`.

### 4.3 Eingabe, PDF-Bereinigung & Segmentierung (`L451–L465`, `L939–L1012`)
- **PDF-Import (`extract_text_from_pdf`, `L451–L465`):** Extrahiert Seiten mit `pypdf`, fügt am Zeilenende getrennte Wörter zusammen (`(\w)-\n(\w)`), wandelt weiche Zeilenumbrüche in Leerzeichen um und normalisiert Leerraum.
- **Block-Segmentierung (`_split_long_paragraph` `L939–L974`, `segment_text` `L977–L1012`):**
  1. Trennt an Leerzeilen (`\n\s*\n+`).
  2. Zerschneidet überlange Absätze (> 250 Wörter) an Satzgrenzen in Blöcke von ~190–250 Wörtern.
  3. Bündelt kurze Absätze bis mindestens 110 Wörter (max. 250 Wörter) und klebt Restblöcke < 45 Wörter an den Vorgängerblock an.

### 4.4 Stufe 1: Passagen-Analyse (`analyze_passage`, `L1019–L1462`)
Jede Passage durchläuft drei Analysemodule, danach die menschlichen Gegensignale und die Span-Konfliktauflösung:

1. **Modul A — Technik & Zitation (`L1034–L1057`, `L468–L500`):**
   - Prüft `CHATBOT_TECH_PATTERNS` (überspringt Markdown-Syntaxmuster, wenn `is_markdown=True`).
   - Prüft ISBN-10 (`is_valid_isbn10`, `L468–L478`) und ISBN-13 (`is_valid_isbn13`, `L481–L486`) sowie DOIs (`check_isbns_and_dois`, `L489–L500`).
   - Treffer setzen `hard_tell = True`.
2. **Modul B — Stil, AI-Slop & Struktur (`L1059–L1180`):**
   - Wendet alle Regex-Listen mit `re.IGNORECASE` direkt auf dem Originaltext an (verhindert Unicode-Offset-Verschiebungen bei Inline-Markierungen) und sammelt `TextSpan`-Kandidaten.
3. **Modul C — Tiefere Linguistik, Informationstheorie & Psycholinguistik (`L1182–L1354`):**
   - `analyze_deep_linguistics()` (`L556–L695`): Nutzt das vorverarbeitete `spaCy`-`doc` (aus `nlp.pipe`) für Satzgrenzen (`sent_spans`), lexikalische Dichte, Syntaxbaum-Tiefe (`_token_depth`, `L503–L509`), Baumbreite, Branching-Faktor, Nominalphrasen-Dichte, POS-/UD-/Morphologie-Entropie (`_shannon_entropy`, `L512–L516`), Named Entities und optionale WordNet-Synsets (`_compute_optional_synsets`, `L519–L553`). Ohne `spaCy` greift ein Satz-/Wort-Regex-Fallback.
   - `compute_information_metrics()` (`L698–L714`): Shannon-Wort-Entropie und `zlib`-Komprimierungsrate.
   - `compute_valence_and_psycholinguistics()` (`L717–L776`): Polaritäts-Mittelwert/-Streuung, geglättet-positive vs. stark negative Wörter, Konkretheits-Index (abgemildert bei bereits aktivem Nominalstil-Malus).
   - Satzanfangs-Konnektoren, Nominalstil, TTR/Hapax, Burstiness-CV und Hedges.
4. **Menschliche Gegensignale (`L1356–L1407`):**
   - Prüft Ich- vs. Wir-Perspektive, direkte Zitate (non-greedy Regex `r"[„\"][^“\"\n]{10,}[“\"]"`), Modalpartikeln, hohe Entity-Dichte und starke negative Emotionswörter.
   - Halbiert den Bonus automatisch ab Score ≥ 30, damit generische Gegensignale keinen eindeutigen KI-Slop neutralisieren.
5. **Span-Konfliktauflösung (`resolve_spans`, `L921–L932`):**
   - Sortiert alle überlappenden `TextSpan`-Treffer nach `(-priority, start, -length)` und akzeptiert nur konfliktfreie Spans (höhere Priorität überschreibt niedrigere).

### 4.5 Stufe 2a: Lokales Sprachmodell (`L779–L918`, `L1469–L1543`)
- **Gerätewahl (`get_perplexity_device`, `L779–L784`):** Nutzt automatisch Apple Silicon `mps`, falls verfügbar, sonst `cpu`.
- **Modell-Loader (`load_perplexity_model`, `L787–L836`):**
  - Lädt `AutoTokenizer` + `AutoModelForCausalLM` (bei lokalen Ordnern mit `local_files_only=True`).
  - Aktiviert auf `mps` automatisch `torch_dtype=torch.float16`.
  - Begrenzt das Sliding-Window-Kontextlimit auf `min(max_pos, 2048)`.
  - Bestimmt anhand der Parameterzahl automatisch das Kalibrierungsprofil `tier`: `"modern_1b"` (≥ 400 Mio. Parameter, z. B. `LLaMmlein_1B`) vs. `"small_gpt2"` (< 400 Mio., z. B. `dbmdz/german-gpt2`, `LLaMmlein_120M`).
- **Single-Pass-Metriken (`compute_local_lm_metrics`, `L839–L913`):**
  - Läuft im `torch.inference_mode()` über Sliding Windows (`stride = max(64, max_len // 2)`).
  - Castet die relevanten Logits auf `float32` und berechnet **in einem Durchlauf** ohne Zusatzkosten:
    1. Perplexität (`exp(mean NLL)`)
    2. GLTR Top-10-Rank-Anteil (`torch.topk(..., k=10)`)
    3. Log-Prob-Burstiness (`stdev(token_nlls)`)
- **Score-Integration (`apply_perplexity_to_passage`, `L1469–L1543`):** Wendet die `tier`-spezifischen Schwellenwerte an, aktualisiert `passage.score` und klassifiziert das Label neu.

### 4.6 Stufe 2b: Ollama-Client (`L1547–L1655`)
- **Modell-Discovery (`fetch_ollama_models`, `L1552–L1583`; `format_ollama_chooser_items`, `L1586–L1593`):** Fragt lokal `GET /api/ps` (laufende Modelle → `[aktiv]`) und `GET /api/tags` (installierte Modelle) ab.
- **Zweitprüfung (`ollama_check_gray_zone`, `L1596–L1655`):** Sendet `POST /api/generate` mit `"format": "json"`, `temperature=0.1` und maximal 2.500 Zeichen Passage. Parst das JSON-Ergebnis (mit Non-greedy-Regex-Fallback) und kombiniert bisherigen Score und Ollama-Wahrscheinlichkeit 50/50.

### 4.7 Orchestrierung & Reporting (`L1662–L1924`)
- **`analyze_document()` (`L1662–L1841`):**
  - Erkennt automatisch `is_markdown` über `.md`-Endung.
  - Lädt `spaCy` (gecached) und verarbeitet alle Blöcke im Batch via `nlp.pipe(blocks)`.
  - Prüft vor jedem Schritt `cancel_event` und meldet Status über `progress_cb`.
  - Steuert Stufe 2a: Entweder alle Passagen (`ppl_all_passages`) oder Grauzone + auffälliges Vorfeld (`score >= gray_threshold * 0.5` ab 40 Wörtern). Kurze Passagen (`< 8` Tokens) werden als *übersprungen* statt als Fehler gezählt.
  - Steuert Stufe 2b: Läuft nur auf den nach Stufe 2a verbliebenen `Grauzone`-Passagen.
  - Aggregiert wortgewichtete Gesamtanteile und dokumentweite Hinweise (Textlänge, Regionalismen, Blocklängen-Gleichförmigkeit).
- **`format_report_markdown()` (`L1844–L1924`):** Formatiert den vollständigen Markdown-Bericht für GUI-Detailansicht, Datei-Export und CLI-`stdout`.

### 4.8 Benutzeroberfläche (Tkinter GUI, `L1931–L2484`) & CLI (`L2491–L2525`)
- **GUI-Layout (`launch_gui`):**
  - **2-zeilige Toolbar (`L1945–L2285`):** Datei-Import, Sensitivität, Analyse/Abbrechen, Export; Zeile 2 für Perplexität (Checkboxen, Pfad, Ordner-Dialog, Modelltest) und Ollama (Checkbox, Dropdown, Refresh `↻`).
  - **Status, Summary & Legende (`L2287–L2319`).**
  - **Dreigeteiltes `PanedWindow` (`L2321–L2480`):** Eingabefeld oben; unten links Inline-Highlighting (`highlighted_view`) + Infoleiste (`hover_lbl`); unten rechts Markdown-Detailbericht (`details_view`).
- **macOS-sicheres Hover & Tooltip (`L2391–L2466`):**
  - Statt `tag_bind("<Enter>")` (auf macOS Aqua bei `state=DISABLED` unzuverlässig) bindet `highlighted_view` direkt `<Motion>`, `<Button-1>`, `<Leave>` und `<MouseWheel>`.
  - `_hit_tag_at()` ermittelt per `index("@x,y")` und `bbox(idx)` exakt, ob der Mauszeiger auf einem `hit_*`-Span liegt, zeigt ein `Toplevel`-Tooltip am Cursor (`_show_tooltip`), setzt den Hand-Cursor und aktualisiert `hover_lbl`.
- **CLI (`main`, `L2491–L2525`):** Parst Flags (`--cli`, `--sensitivity`, `--perplexity`, `--ppl-all`, `--ppl-model`, `--ollama`, `--ollama-model`). Ohne `--cli` wird `launch_gui()` gestartet.

---

## 5. Threading-, Fortschritts- & Abbruch-Ablauf (GUI)

Damit die Tkinter-Oberfläche bei langen PDFs, Modell-Downloads oder Ollama-Abfragen niemals einfriert, laufen alle blockierenden Operationen in Hintergrund-Daemon-Threads; UI-Updates werden ausschließlich per `root.after(0, ...)` zurück in den Main-Thread marshalled:

```mermaid
sequenceDiagram
    participant U as Nutzer / Main-Thread (Tkinter)
    participant W as Worker-Thread (Daemon)
    participant E as analyze_document()

    U->>U: Klick "Analyse starten" (Button disable, Abbrechen enable)
    U->>U: save_user_config(...) + cancel_ev = threading.Event()
    U->>W: Thread starten
    W->>E: analyze_document(..., progress_cb, cancel_event)
    loop Pro Passage / Stufe
        E-->>U: root.after(0, status_var.set(msg))
        opt Nutzer klickt "Abbrechen"
            U->>E: cancel_ev.set()
            E->>E: Schleife sauber beenden (Teilergebnis)
        end
    end
    alt Erfolg
        E-->>W: DocumentReport
        W-->>U: root.after(0, render_report(report))
        U->>U: Highlighting + Details rendern, Buttons zurücksetzen
    else Unerwarteter Fehler
        W-->>U: root.after(0, on_error)
        U->>U: Fehlermeldung anzeigen, Buttons sicher reaktivieren
    end
```

*(Dasselbe Threading-Muster gilt für `on_test_ppl_model()` in `L2155–L2189` und `refresh_ollama_models()` in `L2237–L2285`.)*

---

## 6. Schnellreferenz: Wo ändere ich was?

| Ziel | Stelle in `ki_text_pruefer.py` |
| :--- | :--- |
| Neue KI-Slop-Wörter oder Phrasen ergänzen | `GERMAN_AI_PHRASES` (`L131–L187`), `MODERN_AI_STEM_PATTERNS` (`L189–L240`) |
| Sensitivitäts-Schwellenwerte anpassen | `SENSITIVITY_PROFILES` (`L110–L129`) |
| Gewichtung einzelner Regeln/Metriken feinjustieren | `analyze_passage()` (`L1019–L1462`) |
| Perplexitäts-/GLTR-Schwellen für 1B- vs. GPT-2-Modelle tunen | `apply_perplexity_to_passage()` (`L1469–L1543`) |
| Ollama-Prompt oder Score-Mischungsverhältnis ändern | `ollama_check_gray_zone()` (`L1596–L1655`) |
| Blockgröße bei langen Texten / PDFs ändern | `_split_long_paragraph()` & `segment_text()` (`L939–L1012`) |
| Farben, Legende, Tooltip oder Layout anpassen | `launch_gui()` (`L1931–L2484`) |
