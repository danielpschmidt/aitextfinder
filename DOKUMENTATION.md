# Dokumentation: Lokaler KI-Text-Prüfer (`ki_text_pruefer.py`)

## 1. Überblick & Zweck

Der **Lokale KI-Text-Prüfer** (`ki_text_pruefer.py`, 2.123 Zeilen) ist eine eigenständige Python-Anwendung zur **vollständig lokalen Analyse deutschsprachiger Texte** auf Indizien für KI-generierte Inhalte. Die Anwendung verarbeitet Direkteingaben sowie `.txt`-, `.md`- und `.pdf`-Dateien und kombiniert regelbasierte Mustererkennung, klassische Stilometrie, tiefere `spaCy`-Linguistik, Informationstheorie, Psycholinguistik sowie optional eine lokale **Perplexitätsmessung** (`dbmdz/german-gpt2`) und eine **LLM-Zweitprüfung via Ollama**.

Die App bietet zwei Betriebsmodi:
- **Grafische Oberfläche (GUI, Standard):** Tkinter-Desktop-Anwendung mit farblichem Inline-Highlighting, Hover-Erklärungen, Detailbericht und Markdown-/Text-Export.
- **Kommandozeilen-Modus (CLI):** Start über `--cli <datei>`, gibt den vollständigen Analysebericht als Markdown auf `stdout` aus.

---

## 2. Projektstruktur & Abhängigkeiten

| Pfad | Funktion |
| :--- | :--- |
| `ki_text_pruefer.py` | Gesamte Anwendungslogik (Segmentierung, Analyse-Engine, Perplexität, Ollama-Client, Markdown-Reporter, Tkinter-GUI, CLI). |
| `README.md` | Installations- und Kurzanleitung (fokussiert auf macOS Apple Silicon / Conda). |
| `dbmdz/` | Lokale Kopie des deutschen Sprachmodells `dbmdz/german-gpt2` (`GPT2LMHeadModel`, 12 Layer, 12 Attention-Heads, `n_embd=768`, Kontextlimit `n_positions=512`, `vocab_size=50265`) für Offline-Perplexitätsmessungen. |
| `~/.ki_text_pruefer_config.json` | Automatisch verwaltete Benutzerkonfiguration (speichert gewähltes Perplexitäts-Modell/Ordner, Perplexitäts-Flags, Sensitivitätsprofil und Ollama-Modell). |

### Optionale & erforderliche Pakete
- **Standardbibliothek:** `tkinter`, `argparse`, `re`, `math`, `statistics`, `zlib`, `json`, `threading`, `urllib.request`.
- **PDF-Import (optional):** `pypdf` (`PdfReader`).
- **Tiefere Linguistik (optional, sonst Regex-Fallback):** `spacy` + deutsches Modell (`de_core_news_lg`, `de_core_news_md` oder `de_core_news_sm`, automatisch in dieser Priorität geladen).
- **Lokale Perplexität (optional):** `torch` (mit automatischer Apple-Silicon-MPS-Erkennung) + `transformers`.
- **WordNet-Synsets (optional):** `nltk` mit `wordnet` und `omw-1.4` (`lang="deu"`).
- **LLM-Zweitprüfung (optional):** Lokal laufender Ollama-Server auf `http://localhost:11434`.

---

## 3. Analyse-Pipeline (End-to-End-Ablauf)

```mermaid
flowchart TD
    A["Eingabe (Direkteingabe / TXT / MD / PDF)"] --> B["Vorverarbeitung (PDF-Silbentrennung & Zeilenumbrüche)"]
    B --> C["Stufe 0: Segmentierung in Blöcke (110–250 Wörter)"]
    C --> D["Stufe 1: Passagen-Analyse (Module A, B, C + Gegensignale)"]
    D --> E{"Stufe 2a: Perplexität aktiv?"}
    E -- "Ja (Grauzone oder alle)" --> F["dbmdz/german-gpt2 Sliding Window (PPL → Score-Delta)"]
    E -- "Nein" --> G{"Stufe 2b: Ollama aktiv?"}
    F --> G
    G -- "Ja (verbleibende Grauzone)" --> H["Ollama /api/generate (50/50 Score-Kombination)"]
    G -- "Nein" --> I["Stufe 3: Dokumentweite Aggregation & Bericht"]
    H --> I
    I --> J["Ausgabe: GUI (Inline-Highlighting + Details) oder CLI (Markdown)"]
```

---

## 4. Detaillierte Funktionsweise der einzelnen Stufen

### 4.1 Eingabe & PDF-Vorverarbeitung (`extract_text_from_pdf`)
Beim Laden einer PDF-Datei extrahiert `pypdf` den Text seitenweise und bereinigt typische PDF-Artefakte:
1. Verbindet getrennte Wörter am Zeilenende (`(\w)-\n(\w)` → `\1\2`).
2. Ersetzt einzelne Zeilenumbrüche ohne vorangehendes Satzzeichen durch Leerzeichen.
3. Reduziert mehrfache Leerzeichen/Tabs auf ein einzelnes Leerzeichen.

### 4.2 Stufe 0: Intelligente Segmentierung (`segment_text`, `_split_long_paragraph`)
Damit statistische Kennzahlen stabil bleiben, wird der Text in gleichmäßige Analyse-Blöcke zerlegt:
- Trennung zunächst an Leerzeilen (`\n\s*\n+`).
- Überlange Absätze (> 250 Wörter, häufig bei PDFs) werden an Satzgrenzen in Blöcke von ~190–250 Wörtern gesplittet (Fallback auf 190-Wort-Chunks, falls keine Satzzeichen vorhanden sind).
- Kurze Absätze werden zusammengezogen, bis mindestens **110 Wörter** erreicht sind (Obergrenze **250 Wörter**).
- Ein verbleibender Restblock mit weniger als **45 Wörtern** wird an den vorherigen Block angehängt.

### 4.3 Stufe 1: Passagen-Analyse (`analyze_passage`)

Jede Passage erhält einen Score von **0 bis 100** sowie ein Label (`Unauffällig`, `Grauzone` oder `Stark KI-verdächtig`). Die Gewichtung richtet sich nach dem gewählten **Sensitivitätsprofil**:

| Profil | Grauzone ab | Stark KI-verdächtig ab | Score-Multiplikator | Einsatzbereich |
| :--- | :---: | :---: | :---: | :--- |
| **Konservativ** | 26,0 | 56,0 | `0.90` | Stark normierte Fachtexte (weniger Fehlalarme) |
| **Ausgewogen** *(Standard)* | 18,0 | 42,0 | `1.05` | Allgemeine, journalistische & akademische Texte |
| **Streng** | 12,0 | 32,0 | `1.25` | Maximale Empfindlichkeit für subtile Muster |

Die Bewertung erfolgt in drei Modulen plus menschlichen Gegensignalen:

#### Modul A: Technische & Zitations-Checks („Hard Tells“)
Treffer in diesem Modul setzen `hard_tell = True`, was die Passage unabhängig vom Multiplikator sofort als **Stark KI-verdächtig** einstuft und den späteren Mensch-Bonus deaktiviert:
- **Chatbot-Artefakte (`+42.0` je Musterkategorie):** Markdown-Überschriften (`# ...`), Fettdruck-Reste (`**...**`), Codeblöcke (```` ``` ````), Datums-Platzhalter (`20XX-XX-XX`), URL-Platzhalter (`INSERT_SOURCE_URL` u. ä.) sowie KI-UTM-Parameter (`utm_source=chatgpt.com`, `openai`, `copilot.com`, `referrer=grok.com`). Bei importierten `.md`-Dateien wird automatisch der Markdown-Modus aktiviert, sodass reguläre Markdown-Syntax (`#`, `**`, ```` ``` ````) nicht als Chatbot-Artefakt gewertet wird.
- **ISBN-Prüfsummen (`+45.0`):** Validiert gefundene ISBN-10 (Modulo 11) und ISBN-13 (Modulo 10). Ungültige Prüfsummen gelten als starkes Halluzinationsindiz.
- **DOI-Erkennung (nur Hinweis):** Listet gefundene DOIs (`10.xxxx/...`) zur manuellen Prüfung auf.

#### Modul B: Deutsche Stil-, Struktur- & Floskel-Checks
Alle Punkte in Modul B werden mit dem Profil-Multiplikator `mult` skaliert und pro Kategorie gedeckelt:
- **KI-Floskeln & AI-Slop-Phrasen (`GERMAN_AI_PHRASES`, 55 Muster):** z. B. *„es ist wichtig zu beachten/betonen, dass“*, *„spielt eine zentrale Rolle“*, *„in der heutigen schnelllebigen Welt“*, *„lassen Sie uns eintauchen“*, *„das volle Potenzial entfesseln“*, *„ein reicher Wandteppich / komplexes Geflecht“*, *„die Art und Weise, wie“*, *„ob Anfänger oder Profi:“*, *„auf ein neues Level heben“* (`+11.0 * mult` pro Treffer, max. `34.0`).
- **KI-Modewörter & Slop-Verben (`MODERN_AI_STEM_PATTERNS`, 50 Stämme):** z. B. *vielschichtig*, *ganzheitlich/holistisch*, *nahtlos*, *wegweisend*, *bahnbrechend*, *beispiellos*, *disruptiv*, *nuanciert*, *skalierbar*, *zukunftssicher*, *Gamechanger*, *Quantensprung*, *Herzstück*, *Eckpfeiler*, *Ökosystem*, *\*landschaft*, *entfessel\**, *navigier\**, *kultivier\**, *entschlüssel\**, *transformier\** (1 Treffer: `+4.5 * mult`, mehrere: `+5.0 * mult`, max. `24.0`).
- **Aufwertende Kopula-Ersatzverben (`COPULA_REPLACEMENT_PATTERNS`):** z. B. *fungiert als*, *dient als*, *verkörpert*, *spiegelt … wider* (`+7.5 * mult`, max. `18.0`).
- **Oberflächliche Nebensatz-Anhänge (`SUPERFICIAL_CLAUSE_PATTERNS`):** z. B. *„, was die Bedeutung … unterstreicht“*, *„, was wiederum“* (`+11.0 * mult`, max. `22.0`).
- **Schablonenhafte „Closer“-Schlusssätze (`CLOSER_SENTENCE_PATTERNS`):** Absatz-Endungen wie *„Dies zeigt, wie“*, *„Letztlich zeigt sich“*, *„Insgesamt …“* (`+9.0 * mult`, max. `18.0`).
- **Negativer Parallelismus (`NEGATIVE_PARALLELISM_PATTERNS`):** z. B. *„nicht nur …, sondern auch“*, *„kein X, sondern Y“*, *„es geht nicht darum …, sondern“*, *„das ist kein …, das ist …“* (`+9.0 * mult`, max. `20.0`).
- **Rule of Three (`RULE_OF_THREE_PATTERN`):** Dreier-Aufzählungen der Form `Wort, Wort und Wort` inkl. großgeschriebener Substantive wie *„Klarheit, Struktur und Relevanz“* (`+5.5 * mult`, max. `16.0`).
- **Listen-Schablonen (`LIST_STRUCT_PATTERN`):** Ab ≥ 2 Listenpunkten im Format `- **Begriff**` oder `- Begriff:` (`+5.5 * mult`, max. `18.0`).
- **Dramatische Doppelpunkt-Einleitungen (`DRAMATIC_COLON_PATTERNS`):** z. B. *„Das Ergebnis:“*, *„Die Wahrheit ist:“*, *„Die gute Nachricht:“*, *„Kurz gesagt:“* (`+6.5 * mult`, max. `15.0`).
- **Rhetorische Frage-Antwort-Schablonen (`RHETORICAL_QUESTION_PATTERNS`):** z. B. *„Doch was bedeutet das konkret?“*, *„Warum ist das so wichtig?“*, *„Wie gelingt das?“* (`+8.0 * mult`, max. `16.0`).
- **Typografie (Geviertstrich `—`):** Sowohl mit als auch ohne Leerzeichen (im Deutschen unüblich): 1 Treffer = `+4.0 * mult`, mehrere = `+6.0 * mult`, max. `18.0`.

#### Modul C: Tiefere Linguistik, Informationstheorie, Semantik & Psycholinguistik
- **Satzanfangs-Konnektoren:** Wenn ≥ 30 % der Sätze (ab 3 Sätzen) mit Konnektoren wie *Darüber hinaus*, *Zudem*, *Allerdings*, *Insbesondere*, *Dadurch* beginnen (`+5.0 * mult` pro Treffer, max. `16.0`).
- **Nominalstil:** ≥ 8 % abstrakte Substantivierungen auf `-ung/-heit/-keit/-tion/-ität` (ab 50 Wörtern) → `+11.0 * mult`.
- **Lexikalische Kennzahlen:** Type-Token-Ratio (TTR) > 0,72 (ab 130 Wörtern) → `+11.0 * mult`; alternativ Hapax-Legomena-Anteil < 0,48 (ab 100 Wörtern) → `+10.0 * mult`.
- **Burstiness (Satzlängen-Streuung, ab 3 Sätzen):** Variationskoeffizient `CV = stdev / mean`. `CV < 0.30` → `+20.0 * mult`; `CV < 0.45` → `+11.0 * mult`. Fehlen zusätzlich kurze (≤ 6 W.) und lange (≥ 28 W.) Sätze bei Ø 11–24 Wörtern (ab 4 Sätzen) → `+8.0 * mult`.
- **Informationstheorie (`compute_information_metrics`):** Berechnet Shannon-Wort-Entropie und `zlib`-Komprimierungsrate (ab 450 Zeichen und Ratio < 0,46 → `+7.0 * mult`).
- **Tiefere `spaCy`-Merkmale (`analyze_deep_linguistics`, nur bei installiertem deutschen Modell):**
  - Lexikalische Dichte (Anteil `NOUN/VERB/ADJ/ADV` ≥ 0,58, ab 80 W.) → `+7.0 * mult`
  - Gleichförmige Syntaxbaum-Tiefe (`tree_depth_cv < 0.22`, ab 4 Sätzen) → `+9.0 * mult`
  - Gleichförmige Syntaxbaum-Breite (`tree_width_cv < 0.24`, ab 4 Sätzen) → `+6.5 * mult`
  - Geringer Verzweigungsfaktor (`avg_branching_factor < 1.65`, ab 4 Sätzen) → `+5.0 * mult`
  - Hohe Nominalphrasen-Dichte (`noun_chunk_density >= 24.0` pro 100 W., ab 80 W.) → `+6.0 * mult`
  - Geringe Entropie der Universal-Dependencies-Relationen (`dep_entropy < 3.15`, ab 80 W.) → `+5.5 * mult`
  - Geringe morphologische Entropie (`morph_entropy < 3.40`, ab 80 W.) → `+5.0 * mult`
  - Geringe Wortarten-Entropie (`pos_entropy < 2.95`, ab 80 W.) → `+6.0 * mult`
  - Geringe Named-Entity-Dichte (`entity_density < 0.01`, ab 100 W.) → `+5.0 * mult`
  - Optional: Mittlere deutsche WordNet-Synsets pro Inhaltswort (`avg_synsets`, wird im Bericht ausgegeben).
- **Semantik / Hedges (`GERMAN_HEDGES`, 20 Muster):** Ab ≥ 3 Abschwächungen (*möglicherweise*, *tendenziell*, *weitgehend* …) und ≥ 2,2 % Dichte → `+2.5 * mult` pro Treffer, max. `11.0`.
- **Emotion, Valenz & Psycholinguistik (`compute_valence_and_psycholinguistics`):**
  - Geglättete positive Tonalität (≥ 3 positive Wörter wie *wertvoll*, *vielversprechend*, *konstruktiv* bei 0 stark negativen Wörtern, ab 70 W.) → `+7.5 * mult`.
  - Geringe Konkretheit (`concreteness_score < 0.25`, ab 70 W.; Verhältnis von Zahlen, konkreten Objekten und Named Entities zu abstrakten Substantivierungen) → `+6.5 * mult` (abgemildert auf `+3.0 * mult`, wenn bereits der Nominalstil-Check gegriffen hat, um Doppelbestrafung zu vermeiden).

#### Menschliche Gegensignale
- Fehlen Personalpronomen (*ich/wir/mein/unser*), direkte Zitate (≥ 10 Zeichen in Anführungszeichen) und echte Modalpartikeln (*halt, eben, mal, eigentlich, irgendwie, eh* …) vollständig (ab 80 W.) → `+7.0 * mult`.
- Andernfalls (und sofern kein `hard_tell` vorliegt) wird ein **Mensch-Bonus** von bis zu **−14,0 Punkten** abgezogen (bei bereits deutlichen KI-Signalen ab Score ≥ 30 wird der Bonus halbiert, damit ein generisches *„wir“* keinen offensichtlichen KI-Slop neutralisiert):
  - Ich-Perspektive (*ich/mein*): `−5.0` (bloßes *wir/unser*: nur `−2.0`)
  - Modalpartikeln: `−4.5` (ab 2 Treffern) bzw. `−2.0` (1 Treffer)
  - Direkte Zitate: `−4.5`
  - Hohe Named-Entity-Dichte (≥ 4 %): `−4.0`
  - Starke negative Emotionswörter (≥ 2, z. B. *frustrierend*, *absurd*, *mühsam*): `−5.0`

#### Inline-Highlighting & Konfliktauflösung (`resolve_spans`)
Alle Fundstellen im Text werden als `TextSpan` mit Start-/End-Offset, Kategorie und Priorität gesammelt. Bei Überlappungen gewinnt die höhere Priorität:
1. `tech` (Priorität 100, Rot `#f8b4b4`, unterstrichen): Technik-Artefakte & ungültige ISBNs
2. `phrase` (Priorität 70–80, Korallenrot `#f5c2c7`): KI-Floskeln, Kopula-Ersatzverben, oberflächliche Nebensätze
3. `structure` (Priorität 50–65, Orange `#ffe0b2`): Closer, negativer Parallelismus, Listen-Schablonen, Rule of Three, Satzanfangs-Konnektoren
4. `buzzword` (Priorität 40–45, Gelb `#fff0a8`): Modewörter, Hedges, Geviertstriche
5. `human` (Priorität 25–30, Grün `#c8e6c9`): Direkte Zitate & Modalpartikeln

---

### 4.4 Stufe 2a: Optionale lokale Perplexität, GLTR Top-10-Rank & NLL-Burstiness (`compute_local_lm_metrics`, `apply_perplexity_to_passage`)
- Lädt ein lokales Causal-LM (Standard: lokaler `dbmdz/`-Ordner neben dem Skript, gespeicherter Ordner oder `dbmdz/german-gpt2`, gecacht in `_PPL_MODEL_CACHE`) auf Apple Silicon **MPS** (falls verfügbar) oder **CPU** mit `torch.inference_mode()`.
- Extrahiert in einem einzigen Sliding-Window-Forward-Pass (Fenster = Modell-Kontextlimit, bei `german-gpt2` 512 Tokens; Stride = `max(64, max_len // 2)`) drei probabilistische Forensik-Metriken:
  1. **Perplexität (`PPL`):** $\exp(\min(20.0, \overline{\text{NLL}}))$ — `PPL < 25` (`+20 * mult`), `PPL < 40` (`+10 * mult`), `PPL > 70` (`−10.0`).
  2. **GLTR Top-10-Rank-Anteil (`lm_top10_ratio`):** Anteil der Tokens, die in den Top-10-Vorhersagen des Sprachmodells liegen — `≥ 72 %` (`+10 * mult`), `≥ 65 %` (`+5 * mult`), `< 50 %` (`−5.0`).
  3. **Log-Prob-Burstiness (`lm_nll_std`):** Standardabweichung der Token-NLLs — `< 2.25` deutet auf sehr glatte, gleichförmige KI-Prosa hin (`+7 * mult`).
- Läuft standardmäßig auf allen `Grauzone`-Passagen **sowie** auf auffälligen Vorfeld-Passagen ab der halben Grauzonen-Schwelle (`≥ gray_threshold * 0.5`, ab 40 Wörtern), um auch flüssige KI-Texte ohne offensichtliche Floskeln abzufangen (mit `--ppl-all` bzw. Checkbox „alle Passagen“ auf dem gesamten Dokument).

### 4.5 Stufe 2b: Optionale Ollama-Zweitprüfung (`ollama_check_gray_zone`)
- Prüft ausschließlich Passagen, die nach Stufe 1 (und ggf. Stufe 2a) noch in der **Grauzone** liegen.
- Sendet die ersten 2.500 Zeichen der Passage an `http://localhost:11434/api/generate` (Temperatur `0.1`, `"format": "json"`, ohne Streaming) mit einem Prompt als „forensischer Linguist“ und erwartet JSON: `{"ki_wahrscheinlichkeit": <0-100>, "begruendung": "<1 Satz>"}`.
- Kombiniert den bestehenden Passagen-Score und die Ollama-Einschätzung im Verhältnis **50/50** (`0.5 * score + 0.5 * ai_prob`) und klassifiziert die Passage neu.
- In der GUI liest `fetch_ollama_models` zusätzlich `/api/ps` (laufende Modelle, markiert mit `[aktiv]`) und `/api/tags` (installierte Modelle) aus.

### 4.6 Stufe 3: Dokumentweite Aggregation & Bericht (`analyze_document`, `format_report_markdown`)
- **Geschätzter KI-Textanteil (wortgewichtet):**
  $$\text{KI-Anteil (\%)} = \frac{W_{\text{stark}} + \sum_{p \in \text{Grauzone}} W_p \cdot \frac{\text{Score}_p}{100}}{W_{\text{gesamt}}} \cdot 100$$
- **Dokumentweite Hinweise:**
  - Warnung bei kurzen Texten (< 250 Wörter).
  - Hinweis bei fehlenden Regionalismen (Austriazismen/Helvetismen ab 300 Wörtern).
  - Hinweis bei sehr gleichmäßigen Blocklängen über das Dokument (≥ 4 Blöcke, `CV < 0.18`).
- **Bericht (`format_report_markdown`):** Enthält Metadaten, Gesamtanteile, methodischen Hinweis, dokumentweite Hinweise sowie pro Passage alle Einzelmetriken, Begründungen und bis zu 8 konkrete Text-Fundstellen.

---

## 5. Benutzeroberfläche (GUI) & CLI-Steuerung

### Grafische Oberfläche (`launch_gui`)
- **Toolbar Zeile 1:** PDF laden, Text/MD laden, Sensitivitäts-Dropdown, „Analyse starten“ (läuft asynchron in einem Daemon-Thread mit Live-Fortschritt und Fehlerbehandlung), „Abbrechen“, „Export…“ (`.md`/`.txt`).
- **Toolbar Zeile 2:** Perplexitäts-Checkboxen („Lokale Perplexität“, „alle Passagen“), Modellpfad-Feld, „Ordner wählen…“, „Modell laden/testen“; Ollama-Checkbox, Modell-Dropdown und Aktualisieren-Button (`↻`).
- **Arbeitsbereich:**
  - Oben: Eingabetextfeld (weißer Hintergrund, dunkle Schrift für Dark-Mode-Sicherheit).
  - Unten links: Farbige Inline-Markierung pro Passage inkl. Score-/PPL-Badge und **Hover-/Klick-Erklärungsleiste** am unteren Rand.
  - Unten rechts: Vollständiger Markdown-Detailbericht.

### Kommandozeilen-Parameter (`main`)
```bash
python ki_text_pruefer.py [--cli DATEI] \
  [--sensitivity {Konservativ,Ausgewogen,Streng}] \
  [--perplexity] [--ppl-all] [--ppl-model PFAD_ODER_ID] \
  [--ollama] [--ollama-model MODELL]
```
Ohne `--cli` startet automatisch die Tkinter-GUI.

---

## 6. Technische Hinweise & Architektur-Details

1. **Caching & Performance:** Sowohl das `spaCy`-Modell (`_SPACY_CACHE`), der WordNet-Verfügbarkeitsstatus (`_WORDNET_STATE`) als auch das Perplexitäts-Modell (`_PPL_MODEL_CACHE`) werden pro Sitzung nur einmal geladen. Passagen werden bei aktivem `spaCy` im Batch per `nlp.pipe()` verarbeitet.
2. **WordNet-Synsets (`avg_synsets`):** Wird bei vorhandenem NLTK-WordNet (`omw-1.4`) für die ersten 120 alphabetischen Tokens berechnet und als reine Info-Metrik im Bericht ausgewiesen (ohne direkte Score-Gewichtung).
3. **Sicherheit & Datenschutz:** Alle Analysen laufen vollständig lokal. Netzwerkverbindungen entstehen ausschließlich beim erstmaligen Herunterladen eines HuggingFace-Modells (sofern kein lokaler Ordner wie `dbmdz/` verwendet wird) sowie über `localhost:11434` bei aktivierter Ollama-Option.
