# Lokaler KI-Text-Prüfer (Deutsch) — Setup & Kurzanleitung

Dieses Tool prüft deutsche PDF-, Markdown- und Reintexte **komplett lokal** auf typische KI-Schreibmuster & AI-Slop, statistische Auffälligkeiten, tiefere linguistische Merkmale (`spaCy` + Semantik/Valenz/Psycholinguistik) sowie optional auf **Perplexität, GLTR Top-10-Rank & NLL-Burstiness** (z. B. mit `LSX-UniWue/LLaMmlein_1B` oder `dbmdz/german-gpt2`) und eine **Zweitprüfung über Ollama**.

> Eine vollständige technische Referenz aller Metriken, Schwellenwerte und Architektur-Details findest du in [DOKUMENTATION.md](DOKUMENTATION.md).

---

## 1. Voraussetzungen & saubere Installation (macOS Apple Silicon / M1 Max)

Um Paketkonflikte mit deiner bestehenden Anaconda-`base`-Umgebung zu vermeiden, empfiehlt sich eine eigene, native ARM64-Conda-Umgebung:

```bash
# 1. Neue native Apple-Silicon-Umgebung erstellen und aktivieren
CONDA_SUBDIR=osx-arm64 conda create -n ki-pruefer python=3.11 -c conda-forge
conda activate ki-pruefer

# 2. Basis-Pakete (PDF, GUI-Unterstützung & deutsches NLP) installieren
pip install pypdf spacy
python -m spacy download de_core_news_sm

# 3. Optional: Für lokale Perplexitäts- & GLTR-Messung (PyTorch mit Apple-Silicon-MPS + Transformers)
pip3 install torch torchvision torchaudio
pip install transformers huggingface_hub certifi sentencepiece

# 4. Optional: Für deutsche Synset-Bedeutungsvielfalt (WordNet via NLTK)
pip install nltk
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Kurztest für GPU-Beschleunigung (MPS) auf Apple Silicon

```bash
python -c "import torch; print('MPS verfügbar:', torch.backends.mps.is_available())"
```

*(Falls `True` ausgegeben wird, rechnet die Perplexitäts-Prüfung automatisch auf der GPU deines M1-Chips.)*

---

## 2. Vorbereitung der optionalen KI-Module

### A. Lokale Perplexität, GLTR Top-10-Rank & NLL-Burstiness

Die App unterstützt sowohl kompakte GPT-2-Modelle als auch moderne deutsche 1B+-Modelle und **kalibriert die Schwellenwerte automatisch** anhand der Modellgröße (`small_gpt2` vs. `modern_1b`). Auf Apple Silicon (MPS) wird automatisch speichersparend in `float16` geladen.

- **Empfohlen (modernes Deutsch, ~2,2 GB auf MPS):** `LSX-UniWue/LLaMmlein_1B` *(auch als schnelle `LSX-UniWue/LLaMmlein_120M`-Variante)*
- **Klassischer Leichtgewicht-Standard (~510 MB):** `dbmdz/german-gpt2`

**Variante 1 — Automatischer Download (im Terminal in einen lokalen Ordner):**

```bash
conda activate ki-pruefer
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export SSL_CERT_FILE=$(python -m certifi)

# Empfohlen: LLäMmlein 1B (Uni Würzburg)
python -c "from huggingface_hub import snapshot_download; snapshot_download('LSX-UniWue/LLaMmlein_1B', local_dir='./laemmlein')"

# Oder alternativ: dbmdz/german-gpt2
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('dbmdz/german-gpt2'))"
```

**Variante 2 — Manueller Offline-Ordner (falls Python den Download blockiert):**

1. Öffne im Browser `https://huggingface.co/LSX-UniWue/LLaMmlein_1B/tree/main` (oder `https://huggingface.co/dbmdz/german-gpt2/tree/main`).
2. Lade die Modell- & Tokenizer-Dateien (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, bei LLäMmlein zusätzlich `tokenizer.model`) in einen lokalen Ordner herunter.
3. Wähle diesen Ordner direkt in der App über den Button **„Ordner wählen…“** aus und prüfe ihn mit **„Modell laden/testen“**.
4. **Dauerhaft gemerkt & Auto-Erkennung:** Liegt ein `dbmdz`-Ordner direkt neben `ki_text_pruefer.py`, erkennt die App ihn automatisch als lokalen Standard-Ordner. Sobald du einen anderen Ordner (z. B. `laemmlein`) wählst, speichert das Tool ihn (zusammen mit deinem Sensitivitätsprofil, Perplexitäts- und Ollama-Einstellungen) dauerhaft in `~/.ki_text_pruefer_config.json`.

> **Hinweis zu Terminal-Meldungen:** Meldungen wie `attn.masked_bias | UNEXPECTED`, `loss_type=None` oder unter macOS `NOTE: Redirects are currently not supported in MacOs` (von `torch.distributed`) sind normal und können ignoriert werden. Lange Passagen werden automatisch per Sliding Window verarbeitet.

### B. Optional: Zweitprüfung über lokales Ollama

1. Stelle sicher, dass **Ollama** auf deinem Mac läuft und mindestens ein Modell geladen ist (z. B. `ollama pull llama3.2`).
2. In der GUI erkennt der Dropdown-Chooser laufende Modelle automatisch und markiert sie ganz oben mit `[aktiv]`. Mit dem **`↻`**-Button kannst du die Liste jederzeit aktualisieren.

---

## 3. Programm starten

### Grafische Oberfläche (Standard)

```bash
conda activate ki-pruefer
python ki_text_pruefer.py
```

### Terminal-Modus (CLI)

```bash
# Nur lokale Linguistik & Stilprüfung
python ki_text_pruefer.py --cli dokument.pdf

# Mit Sensitivitätsprofil und Perplexität auf allen Passagen (nutzt automatisch den gespeicherten oder lokalen dbmdz-Ordner)
python ki_text_pruefer.py --cli dokument.pdf --sensitivity Streng --perplexity --ppl-all

# Mit explizitem Modell-Ordner
python ki_text_pruefer.py --cli dokument.pdf --perplexity --ppl-model ~/Downloads/dbmdz

# Mit zusätzlicher Ollama-Zweitprüfung für Grauzonen-Passagen
python ki_text_pruefer.py --cli dokument.pdf --ollama --ollama-model llama3.2
```

---

## 4. Was `ki_text_pruefer.py` analysiert

Neben den Technik-/ISBN-Checks (inkl. automatischem **Markdown-Modus** für `.md`-Dateien, sodass reguläre Markdown-Syntax keinen Fehlalarm auslöst) wertet das Tool folgende Merkmalsgruppen aus:

- **Aktuelle KI-Slop-Wortlisten & Strukturmuster:** Über 50 typische deutsche KI-Floskeln & Buzzword-Stämme (*„lassen Sie uns eintauchen“*, *„Potenzial entfesseln“*, *„Wandteppich“*, *beispiellos*, *ganzheitlich*, *skalierbar*, *navigieren* …), dramatische Doppelpunkt-Einleitungen (*„Das Ergebnis:“*, *„Kurz gesagt:“*), rhetorische Frage-Antwort-Schablonen (*„Doch was bedeutet das konkret?“*), erweiterter negativer Parallelismus, Dreiergruppen-Aufzählungen (auch bei Substantiven), Closer-Schlusssätze und Geviertstriche (`—` mit und ohne Leerzeichen).
- **Detaillierte Syntax & Morphologie (`spaCy`):** Neben der Syntaxbaum-Tiefe erfasst das Tool **Baumbreite** (*Tree Width*) inkl. Streuung, **Verzweigungsfaktor** (*Branching Factor*), **Nominalphrasen-Dichte** (*Noun Chunks* pro 100 Wörter) sowie die Entropie der **Universal-Dependencies-Relationen** und **morphologischen Merkmale**.
- **Semantik & Hedges:** Erkennt abschwächende Formulierungen (*Hedges* wie *möglicherweise, tendenziell, gewissermaßen, weitgehend*), markiert sie direkt inline im Text und berechnet bei installiertem NLTK-WordNet (`omw-1.4`) zusätzlich die mittlere Bedeutungsvielfalt (*Synsets* pro Inhaltswort, als Info-Metrik).
- **Emotion, Valenz & Psycholinguistik:** Prüft auf geglättet-positive Tonalität ohne emotionale Ausschläge nach unten (starke negative/frustrierte Ausschläge wirken als menschliches Gegensignal) sowie auf einen **Konkretheits-Index** (konkrete Objekte, Zahlen, Named Entities vs. abstrakte Substantivierungen).
- **Informationstheorie & Probabilistik:** Berechnet immer lokal die Shannon-Wort-Entropie und die `zlib`-Komprimierungsrate. Bei aktivierter Stufe 2a liefert das lokale Sprachmodell in einem Durchlauf **Perplexität (`PPL`)**, **GLTR Top-10-Rank-Anteil** und **NLL-Streuung (Log-Prob-Burstiness)**.

---

## 5. Bedienung der Oberfläche Schritt für Schritt

1. **Text laden:** Über **„PDF laden…“**, **„Text/MD laden…“** oder direktes Einfügen ins obere Textfeld.
2. **Sensitivität wählen:**
   - `Konservativ`: Weniger Fehlalarme bei stark normierten Fachtexten.
   - `Ausgewogen` *(Standard)*: Für allgemeine, journalistische und akademische Texte.
   - `Streng`: Höchste Empfindlichkeit für subtile KI-Muster.
3. **Optionale Stufe 2 zuschalten:**
   - **Lokale Perplexität (Transformers):** Haken setzen; standardmäßig werden Grauzonen- und auffällige Vorfeld-Passagen geprüft, mit **„alle Passagen“** das gesamte Dokument. Über **„Ordner wählen…“** einmalig den lokalen Modell-Ordner (z. B. `LLaMmlein_1B` oder `dbmdz`) festlegen und mit **„Modell laden/testen“** vorab prüfen.
   - **Grauzone via Ollama prüfen:** Haken setzen und gewünschtes Modell aus dem Dropdown wählen (nutzt JSON-Modus für stabiles Parsing).
4. **Analyse starten, abbrechen & auswerten:**
   - Während längerer Läufe zeigt die Statuszeile den Live-Fortschritt je Passage an; über **„Abbrechen“** lässt sich die Analyse jederzeit sauber stoppen.
   - Im linken Ergebnisfenster bleiben unauffällige Passagen weiß; nur **konkrete Treffer** werden farbig markiert (**Rot** = Technik/ISBN, **Korallenrot** = Floskeln/Kopula, **Orange** = Satzschablonen/Closer/Fragen, **Gelb** = Modewörter/Hedges/Geviertstriche, **Grün** = menschliche Gegensignale wie Zitate oder Modalpartikeln).
   - Fahre mit der **Maus über eine markierte Stelle**, um direkt am Mauszeiger einen **Tooltip** sowie unten die Detailbegründung zu sehen.
   - Rechts findest du alle Einzelmetriken (TTR, Hapax, Burstiness-CV, Nominalstil, Entropie, Syntaxtiefe/-breite, Branching-Faktor, Noun Chunks, Hedges, Valenz, Konkretheit, Perplexität, Top-10-Rank, NLL-Std) und kannst den Bericht über **„Export…“** als `.md` oder `.txt` speichern.

---

## 6. Wichtige Hinweise zur Einordnung der Ergebnisse

- **Indizien, kein Beweis:** Linguistische Kennzahlen und Perplexitätswerte liefern Anhaltspunkte. Stark redigierte Texte, Übersetzungen oder stark standardisierte Fachtexte (z. B. Methodenteile) können Fehlalarme auslösen.
- **Textlänge:** Statistische Kennzahlen sind unter ~250–300 Wörtern weniger stabil. Lange Fließtexte ohne Leerzeilen (z. B. aus PDFs) werden automatisch an Satzgrenzen in Blöcke von ca. 150–250 Wörtern unterteilt.
- **Verlässlichstes Warnsignal:** Technische Chatbot-Reste (z. B. `utm_source=chatgpt.com`) und **ungültige ISBN-Prüfsummen** oder erfundene Literaturangaben sind deutlich aussagekräftiger als einzelne Stilmerkmale.

---

## 7. Häufige Probleme & schnelle Lösungen

- **`No module named 'torch'` / `'pypdf'` / `'spacy'`:** Du befindest dich wahrscheinlich noch in `base` statt in `ki-pruefer`. Führe `conda activate ki-pruefer` aus und starte das Skript erneut.
- **`is not a local folder and is not a valid model identifier list`:** Nutze **„Ordner wählen…“** mit den manuell heruntergeladenen Dateien von `dbmdz/german-gpt2` oder setze im Terminal `export SSL_CERT_FILE=$(python -m certifi)`.
- **Ollama-Liste ist leer:** Prüfe, ob die Ollama-App bzw. `ollama serve` lokal auf Port `11434` läuft, und klicke dann auf **`↻`**.
