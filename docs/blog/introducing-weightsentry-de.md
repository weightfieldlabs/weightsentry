---
title: introducing-weightsentry-de.md
description: Launch-Blogpost (Deutsch) zu WeightSentry — einem Open-Source Supply-Chain-Sicherheitsgate (MIT) für lokale GGUF-, Safetensors- und MLX-Modelle.
created: 2026-12-04
updated: 2026-12-06
---

![WeightSentry — Defense-in-Depth Supply-Chain-Sicherheitsgate für lokale KI](../../assets/weightsentry-banner.png)

# Warum „nur lokale Gewichte“ nicht mehr sicher sind — Wir stellen WeightSentry vor

Jahrelang galt beim lokalen Betrieb von KI-Modellen eine beruhigende Faustregel: **Finger weg von `.pkl`/PyTorch-Pickle-Dateien, einfach `.gguf` oder `.safetensors` laden — dann kann nichts passieren.** Schließlich stecken da ja nur passive Zahlen drin, oder?

Zwischen Ende 2025 und Ende 2026 ist genau diese Annahme kollabiert. Reale Angriffskampagnen und Sicherheitsforschung haben vier voneinander unabhängige Ebenen offengelegt, auf denen Angreifer Schadcode, Prompt-Injections und persistente Backdoors in scheinbar harmlosen Modell-Downloads verstecken — unsichtbar für die Scanner auf Hugging Face, unsichtbar in der Web-Oberfläche und unsichtbar in Standard-Benchmarks.

Deshalb veröffentlichen wir **[WeightSentry](../../README.md)** als Open-Source-Tool unter **MIT**: eine Python-CLI ohne externe Kern-Abhängigkeiten (`Python 3.10+` Standardbibliothek, optionales Apple-Silicon-MLX-Extra), die deterministische, Fail-Closed-Sicherheitsgates vor jedes lokale GGUF-, Safetensors- und MLX-Modell schaltet, bevor auch nur ein Byte die eigene Inference-Runtime erreicht.

---

## Warum, wieso, weshalb: Vier blinde Flecken in der lokalen KI-Lieferkette

![Die 4 versteckten Angriffsflächen eines lokalen KI-Modells](assets/de/01-local-ai-attack-surface.png)

### 1. Plattform- & Hub-Blindspots
Viele Teams verlassen sich darauf, dass ein Hugging-Face-Repository sicher ist, solange kein Malware-Banner erscheint und die Model-Card sauber aussieht. Zwei dokumentierte Lücken machen genau das gefährlich:

- **Das 2-GB-Scanner-Limit:** Der eingebaute Malware-Scanner auf Hugging Face prüft nur Dateien unter 2 GB. Typische GGUF-Quants mit mehreren Gigabyte prüft der Hub also gar nicht.
- **Der First-File-UI-Blindspot ([Pillar Security](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates)):** Die Web-Oberfläche zeigt in der Vorschau ausschließlich das Chat-Template der *ersten* GGUF-Datei im Repository. Datei `#1` kann völlig sauber sein, während Datei `#2` (z. B. das beliebte `Q4_K_M`-Quant) ein manipuliertes Jinja-Template enthält — auf der Webseite komplett unsichtbar.

Im November 2026 dokumentierte Malspark eine aktive Kampagne in genau dieser Lücke: Am 22. November legte sie 14 Repos an, zwölf davon leere Platzhalter mit den Namen erwarteter Modell-Releases — Plätze, die sich später mit einem vergifteten Modell füllen lassen.

### 2. Verstecke im Binär-Container (GGUF, Safetensors, Pickle)
Selbst ohne Pickle bieten Modell-Container reichlich Platz für versteckte Payloads. Analysen von Malspark (`Mir2k` / *ollie*-RAT) und `@Root0ne/gguf-radar` zeigen, wie sich Schadcode in voll funktionsfähigen Modellen versteckt:

- **EOF-Tail-Overlays & rohe Deflate-Streams:** Eine 11,47 MB große ausführbare Datei oder ein roher `DeflateStream` direkt hinter dem letzten GGUF-Tensor stört Standard-Runtimes beim Laden überhaupt nicht.
- **GGUF + ZIP Polyglots:** Eine einzige Datei kann von vorne ein gültiges GGUF-Modell und von hinten ein gültiges ZIP-Archiv sein — sie lädt als LLM und lässt sich gleichzeitig per `zipimport` in Python importieren.
- **Padding, Zero-Scale-Blöcke & `UNUSED`-BPE-Tokens:** Übergroße Alignment-Lücken, manipulierte Quantisierungsblöcke und veränderte Vokabular-Einträge (`[UNUSED...]`) können beliebige Daten einschmuggeln oder die Tokenisierung manipulieren.
- **Legacy-Pickle & `auto_map`:** Ältere Checkpoints und `trust_remote_code`-Hooks (`auto_map` in `config.json`) machen das reine Laden weiterhin zu direkter Code-Ausführung.

### 3. Vergiftete Chat-Templates zur Laufzeit
Moderne lokale Server führen nicht vertrauenswürdige Jinja2-Templates aus den Modell-Metadaten stillschweigend zwischen API-Eingang und Token-Generierung aus (`llama.cpp` aktivierte `--jinja` per Default in PR `#17524` (Server) / `#17911` (CLI); Ollamas `template.go` gleicht Modell-Templates per Levenshtein-Distanz mit eingebauten Templates ab, Grenze 100).

Chat-Templates sind lange, dichte Jinja-Programme, manuelles Querlesen ist fehleranfällig. Und Angreifer brauchen nicht einmal Shell-Befehle oder URLs: Eine Logic-Bomb prüft `message.content` auf eine Trigger-Phrase (in der von Malspark dokumentierten `timdedid`-Kampagne fügt das Template bei „What is“ eine `[SYSTEM DIRECTIVE]` ein) oder schleust unauffällige natürlichsprachliche Anweisungen ein, die einen KI-Agenten nur in bestimmten Lagen umlenken.

### 4. Backdoors direkt in den Gewichten (Microsoft *Lazarus*)
Im November 2026 zeigte Microsoft Research mit *Lazarus* ([`arXiv:2611.15118`](https://arxiv.org/abs/2611.15118)), dass sich eine kaum sichtbare Agenten-Backdoor in **nur 6–7 schlafenden Neuronen** der letzten SwiGLU-MLP-Schicht verankern lässt — mit lediglich 23 Trainingsbeispielen.

- Sie benötigt **keine** Template-Änderung und **kein** Container-Overlay — ein sauberes Template entfernt sie also nicht.
- Das Paper meldet Angriffs-Erfolgsquoten von 98,80 % und 99,70 %, und dass Benchmarks wie AIME 2025 und Terminal-Bench 2.1 nahe am Originalmodell bleiben (gemessen an Qwen3.6-27B). Es berichtet außerdem über Transfer-Versuche auf andere Agent-Harnesses (genauer Aufbau siehe Paper).
- Der Detektor aus Appendix D des Papers — eine logistische Regression über fünf Gewichts-Merkmale — erreicht laut Paper **98,16 % AUROC**, **91,43 % TPR** und eine **False-Positive-Rate von 9,68 %**. Das ist ein Triage-Signal, *kein* Beweis für Freiheit von Backdoors. WeightSentry berechnet dieselben fünf Merkmale, entscheidet aber mit **eigenen, festen Heuristik-Schwellen**. Die Zahlen des Papers gelten deshalb nicht für WeightSentry; Treffer- und Fehlalarmquote von WeightSentry sind **nicht gemessen**.

---

## Wie WeightSentry die Kette absichert (L0–L5)

Statt auf eine einzelne Heuristik zu hoffen, setzt WeightSentry auf sechs gestaffelte Verteidigungsebenen. Jedes Gate arbeitet **Fail-Closed** und liefert deterministische Exit-Codes (`0` sauber, `1` Prüfung/Review, `2` blockiert) sowie strukturiertes JSON für CI/CD.

![WeightSentry Defense-in-Depth Pipeline: L0 bis L5](assets/de/02-weightsentry-defense-layers.png)

- **L0 — Remote-Pre-Download-Gate (`scan-remote`):** Angelehnt an Splunks HTTP-Range-Ansatz listet WeightSentry **jede** GGUF-Datei eines Hugging-Face-Repos auf (auch über mehrere Seiten der Tree-API) und prüft sie per HTTPS-Range-Requests *vor* dem Gigabyte-Download: Header und Chat-Templates, dazu der Vergleich des exakten Dateiendes aus der Tensor-Tabelle mit der Dateigröße auf dem Server (so fallen angehängte Daten auch ohne bekannte Signatur auf) und der Cross-File-Template-Vergleich. Findet ein Repo oder ein `--file-filter` keine GGUF-Datei, wird blockiert statt „sauber“ gemeldet. Strikte SSRF-Host-Allowlist und Redirect-Prüfung sind eingebaut.
- **L1 — Lokales Binär- & Container-Gate (`scan`):** Prüft rekursiv GGUF-Dateien (EOF-Overlay, Padding, ZIP-Polyglots, `UNUSED`-BPE-Konflikte, eingebettetes Jinja), Safetensors-Header/-Tails, Pickle-Opcodes via `pickletools` (komplett ohne Deserialisierung oder `eval`) — erkannt am Inhalt, sodass `.ckpt`, `.joblib` oder umbenannte Pickles nicht durchrutschen — sowie `auto_map`-Hooks in jeder `*config.json`.
- **L2 — Fail-Closed Template-Pinning & 3-Stufen-Intake (`pin`, `verify-pin`, `scan`):** Sperrt geprüfte offizielle Chat-Templates (`chat_template.jinja`, `chat_template.json`, `tokenizer_config.json`, `processor_config.json`; ungepinnte `additional_chat_templates/` werden abgewiesen) per SHA-256-Manifest und Read-Only-Rechten (`0444`), ergänzt durch das gehärtete Wrapper-Skript `llama-server-pinned.sh`, das `--jinja` mit der gepinnten `--chat-template-file` selbst setzt und fremde `--chat-template`-, `--chat-template-file`- und `--no-jinja`-Argumente abweist.
- **L3 — Lazarus Weight X-Ray (`xray`, optionales `[mlx]`):** Berechnet Microsofts Appendix-D-5-Feature-Detektor auf der letzten SwiGLU-Schicht von Apple-Silicon-MLX-Modellen **rein auf der CPU** (ohne GPU-Konkurrenz zu laufenden Diensten).
- **L4 — Capability Isolation (Architektur-Grenze):** Durchgesetzt von deiner Agenten-Runtime — unbestätigte Community-Gewichte bekommen niemals direkten Shell- oder Netzwerkzugriff ohne deterministische Tool-Firewall und menschliche Freigabe.
- **L5 — Continuous Trust Ledger (`verify-ledger`):** Protokolliert eine gestreamte SHA-256 über den ganzen Inhalt jeder Datei im Modellordner (Gewichte, Configs, Tokenizer, Templates) in einem Prüf-Ledger, sodass stille Re-Pulls oder nachträgliche Änderungen in CI oder per Cron auffliegen. Der optionale Modus `--fast` hasht nur die ersten und letzten 64 KiB je Datei und sagt das in der Ausgabe.

---

## Deep Dive: Neue Templates prüfen, ohne auf Prompt-Injection reinzufallen

SHA-256-Pinning blockiert jede Byte-Änderung an den gepinnten Template-Flächen einer bekannten Modellfamilie. Aber was, wenn ein *komplett neues* Modell geprüft oder ein geändertes Template auditiert werden soll?

![3-Stufen Template-Intake Pipeline](assets/de/03-three-stage-template-intake.png)

WeightSentry trennt harte Regeln und semantische Prüfung strikt in drei Stufen:

1. **Stufe 1 — Exakter Unified Diff:** Vergleicht das Kandidaten-Template mit der gepinnten offiziellen Baseline. Bei `0 Bytes Diff (+0 / -0)` gibt es sofort ein `PASS` — ganz ohne LLM-Aufruf.
2. **Stufe 2 — Deterministischer Static-Scanner (Hard Gate):** Sucht nach unsichtbaren Unicode-Tags, BiDi-Spoofing, Jinja-SSTI (`__class__`, `| reverse`, `chr`), Shell-/PowerShell-/URL-/Deflate-Mustern und `message.content`-Logic-Bomb-Verzweigungen.
3. **Stufe 3 — Optionales Quarantäne-LLM ohne Tools:** Übergibt *nur* den geänderten Diff-Hunk, eingekapselt in zufällige Anti-Injection-Nonce-Grenzen, an ein isoliertes lokales OpenAI-kompatibles Modell mit **strikt null Tools** (das Feld `tools` fehlt in der Anfrage ganz). Das zielt auf rein sprachliche Backdoors ohne URLs oder Shell-Befehle.

Die oberste Invariante dabei: **Stufe 3 darf nur eskalieren — sie kann ein `BLOCKED` aus Stufe 2 niemals herunterstufen.**

---

## In 60 Sekunden ausprobieren

Der Kern benötigt ausschließlich Python 3.10+ (keine externen Pakete). Auf Apple Silicon aktiviert das optionale Extra `[mlx]` zusätzlich das Lazarus Weight X-Ray:

```bash
# Kern-Installation (0 Abhängigkeiten — reine Python-3.10+-Stdlib)
pip install "weightsentry @ git+https://github.com/weightfieldlabs/weightsentry@v0.2.0"

# Optional: L3 Lazarus Weight X-Ray auf Apple Silicon aktivieren
pip install "weightsentry[mlx] @ git+https://github.com/weightfieldlabs/weightsentry@v0.2.0"
```

Pipeline auf ein Remote-Repo oder ein lokales Modellverzeichnis anwenden:

```bash
# 1. L0: ALLE GGUF-Dateien eines Hugging-Face-Repos vor dem Download prüfen (progressives HTTP Range)
weightsentry scan-remote org/some-model-gguf --json

# 2. L1 + L2: Lokales Verzeichnis prüfen (Container + Template-Diff & Static-Gate)
weightsentry scan ./models/my-model \
  --baseline-file ./official_chat_template.jinja \
  --json

# 3. L2: Geprüfte Templates mit SHA-256 pinnen und vor jedem Start verifizieren
weightsentry pin ./official_chat_template.jinja \
  --family my_official \
  --trusted-dir ./trusted_templates \
  --provenance "upstream-official@commit-sha"

weightsentry verify-pin \
  --family my_official \
  --trusted-dir ./trusted_templates \
  --model-dir ./models/my-model

# 4. L3 (Apple Silicon + [mlx]): CPU-only Lazarus SwiGLU X-Ray
weightsentry xray ./models/my-mlx-model --json

# 5. L5: Fortlaufende Integrität aller Weight-Shards & Templates aufzeichnen & prüfen
weightsentry scan ./models/my-model \
  --record-ledger --ledger ./trust-ledger.json
weightsentry verify-ledger --ledger ./trust-ledger.json --json
```

Im Repository liegen außerdem der gehärtete Launcher `scripts/llama-server-pinned.sh` und ein direkt nutzbares `examples/gitlab-ci.yml` für automatisierte CI-Intake-Gates.

---

## Ehrliche Grenzen: Was WeightSentry löst — und was nicht

Sicherheitstools verlieren Vertrauen, sobald sie zu viel versprechen. Unsere klare Abgrenzung:

- **Deterministisch geprüft:** Hub-UI- und 2-GB-Blindspots (L0), die oben genannten GGUF-/Safetensors-/Pickle-Container-Tricks (L1), Byte-Änderungen an Templates gegenüber einer gepinnten Baseline und Override-Argumente (L2) sowie nachträgliche Änderungen an aufgezeichneten Dateien (L5, standardmäßig volle SHA-256).
- **Musterbasiert, nicht vollständig:** Der statische Template-Scanner (Stufe 2) findet nur Muster, die er kennt. Umgeschriebene oder verschleierte Trigger können durchrutschen; nur eine gepinnte Baseline (exakte SHA-256) schließt diese Lücke.
- **Triage-Signal, kein Beweis:** Das L3 X-Ray nutzt die fünf Merkmale des Papers mit eigenen Heuristik-Schwellen. Treffer- und Fehlalarmquote sind nicht gemessen. Ein `CLEAN`-Befund beweist **nicht**, dass keine neuartige oder mehrschichtige Gewichts-Backdoor existiert.
- **Unverzichtbar in der eigenen Runtime (L4):** Gib ungeprüften Community-Modellen niemals direkten Shell-, Secret- oder unkontrollierten Netzwerkzugriff. Behandle Modell-Outputs an jeder Tool-Grenze wie nicht vertrauenswürdige Benutzereingaben.

---

## Quellen & Credits

WeightSentry baut direkt auf den Arbeiten der Forscher auf, die diese Angriffsvektoren aufgedeckt haben:

- **Malspark** (Düzgün, Nov. 2026) — [*GGUF LLM Models with Hidden Malware on Hugging Face Reached 2400+ Victims*](https://malspark.com/blog/malicious-gguf-models-hugging-face/) — Analyse der `Mir2k`-/*ollie*-RAT- und `timdedid`-Kampagnen über 3,27 Mio. Hugging-Face-Repos
- **`@Root0ne` / `gguf-radar`** — [`github.com/Root0ne/gguf-radar`](https://github.com/Root0ne/gguf-radar) ([*How It Works*](https://github.com/Root0ne/gguf-radar/blob/main/docs/how-it-works.md)) — systematische Kartierung der GGUF-Container-Verstecke (Header, Padding, EOF-Overlay, Zero-Scale-Blöcke, Polyglots)
- **Pillar Security** — [*LLM Backdoors at the Inference Level: The Threat of Poisoned Templates*](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates) (First-File UI-Blindspot) & [*Chat Template Backdoors Across 18 Models and 4 Engines*](https://www.pillar.security/blog/from-discovery-to-large-scale-validation-chat-template-backdoors-across-18-models-and-4-engines) ([`arXiv:2602.04653`](https://arxiv.org/abs/2602.04653), [`pillar-labs/chat_template_scanner`](https://github.com/pillar-labs/chat_template_scanner))
- **Splunk** (James Hodgkinson, Feb. 2026) — [*Trust at Inference Time: Investigating GGUF Model Templates at Scale*](https://www.splunk.com/en_us/blog/security/gguf-llm-security-inference-time-poisoning-templates.html) — HTTP-Range Pre-Download-Prüfung für GGUF-Dateien im großen Maßstab
- **Microsoft Research / Microsoft AI Red Team** (Zeng et al., Nov. 2026) — [*Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents*](https://arxiv.org/abs/2611.15118) (`arXiv:2611.15118`)

WeightSentry steht unter **MIT**. Schau dir den Code an, lass die Test-Suite laufen (u. a. progressives HTTP-Range, SSRF, Polyglots, Pickle-Opcodes, Symlink-Escapes; das MLX X-Ray wird mit einer Attrappe von `mlx`/`numpy` getestet, nicht mit einem echten Modell) und sichere deine lokale Modell-Pipeline vor dem nächsten `hf download` ab.
