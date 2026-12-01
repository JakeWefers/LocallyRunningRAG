# Benchmark für Local Library

Die Studie vom 1. Dezember 2026 vergleicht Qwen3 1.7B und 4B als Sprachmodelle mit Qwen3 Embedding 0.6B und 4B. Jede Kombination beantwortete dieselben zehn Fragen in frischen Chats. Als Grundlage dienten 15 synthetische Dokumente.

- [Studie mit Qualitäts-, Speicher- und Laufzeitvergleich](studie.md)
- [Alle 40 Antworten, Punktzahlen, Suchanfragen, Belegpassagen und Messwerte](einzelergebnisse.csv)
- [Fragen, Sollantworten und Sollquellen](cases.json) sowie [Begründungen je Antwort](ratings.json)
- [Testdokumente](corpus/) und ursprüngliche Rohdaten für [Antworten, Abrufe und Speicherstichproben](archiv/cases.jsonl), [Indexierung](archiv/indexes.jsonl), [Versuchsparameter](archiv/runs.jsonl) und [macOS-Speicherdruck](archiv/pressure.jsonl)

## Bewertung

Die Sollantworten und die relevanten Dateien wurden vor dem Test festgelegt. Nach dem Lauf wurde jede Antwort von Hand gegen diese Vorgaben und die angezeigten Textpassagen geprüft. Die Punktzahlen in `ratings.json` stehen in der Reihenfolge Antwortqualität, Belegqualität und Begründung.

| Punkte | Antwortqualität | Belegqualität |
|---|---|---|
| 2 | Alle geforderten Fakten stimmen. Die Antwort enthält keinen wesentlichen Widerspruch. | Die Antwort erhält 2 Qualitätspunkte. Die anklickbaren Passagen tragen sämtliche wesentlichen Aussagen, einschließlich zusätzlicher sachlicher Behauptungen. |
| 1 | Mindestens ein geforderter Teil stimmt. Ein weiterer fehlt, ist falsch oder wird an anderer Stelle widersprochen. | Mindestens ein anklickbarer Verweis trägt einen Teil der Antwort. Für die volle Punktzahl fehlen Belege oder eine richtige, vollständige Antwort. |
| 0 | Die Antwort verfehlt die Frage oder erfindet die zentrale Angabe. | Es gibt keinen anklickbaren Verweis, der einen relevanten Teil der Antwort trägt. |

**Vollständig korrekt** entspricht 2 Punkten bei der Antwortqualität, **vollständig belegt** 2 Punkten bei der Belegqualität. Ein Verweis zählt als anklickbar, wenn die Antwort eine gültige Quellenmarke wie `[S1]` enthält und diese einem tatsächlich gelieferten Ausschnitt zugeordnet ist. Ob eine Sollquelle im Modellkontext lag und ob die Antwort sie zitiert, wurde separat erfasst. Eine im Klartext genannte Datei erhält dafür keine Belegpunkte.

- Bei **Q03** waren 21 Kalendertage Aufbewahrung und eine Wiederherstellungsübung pro Quartal gefordert. **1.7B + 0.6B** nannte beides korrekt und erhielt 2 Qualitätspunkte und 0 Belegpunkte. **4B + 0.6B** verlinkte zusätzlich die jeweilige Passage und erhielt in beiden Kategorien 2 Punkte.
- Bei **Q05** berechnete das 4B-Sprachmodell die Frist 06:28 richtig, verneinte aber die Fälligkeit um 06:35. Der Verweis stützte die Fristregel. Das ergab je 1 Punkt.
- Bei Fragen ohne Angabe im Material musste die Antwort die Lücke ausdrücklich benennen. Für volle Belegpunkte musste sie dazu den einschlägigen Abschnitt verlinken, etwa die Beschreibung der zuständigen Rolle im Notfallplan bei der Frage nach einem Namen.

## Lokal erneut ausführen

Die Befehle laufen vom Projektordner aus. Der erste prüft den Korpus und die Fallliste ohne Inferenz. Der zweite startet den Vergleich auf macOS und bricht bei kritischem Speicherdruck ab. Ollama muss laufen und die vier genannten Modelle müssen für den vollständigen Vergleich bereits lokal installiert sein.

```sh
.venv/bin/python -B benchmarks/run_benchmark.py --validate
.venv/bin/python -B benchmarks/supervise.py
```

Mit `--chat-model qwen3:4b --embedding-model qwen3-embedding:4b` am zweiten Befehl lässt sich ein einzelnes Paar messen. Der Runner nutzt den aktuellen App-Code und schreibt neue lokale Indizes und Messdaten nach `benchmarks/results/`. Für die Vergleichbarkeit verwendet er das Profil der ursprünglichen Studie mit 512 Embedding-Kontexttokens. Die App verwendet 2.048 Tokens für längere Passagen. Neue Antworten müssen gemäß der obigen Bewertungsregeln erneut geprüft werden.
