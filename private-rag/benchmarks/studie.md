# Lokaler RAG-Benchmark

1. Dezember 2026 · Mac mit 8 GiB gemeinsamem Arbeitsspeicher · Ollama 0.40.19

**Hauptergebnis.** In dieser Stichprobe brachte das 4B-Chatmodell den größeren Qualitätsgewinn. Beide 1.7B-Kombinationen übersprangen bei vier Fragen die Dokumentsuche und lieferten insgesamt je einen anklickbaren Quellenverweis. Sobald die Suche lief, waren bei allen Kombinationen die vorher festgelegten Sollquellen im Antwortkontext vertreten. Der größere Embedder brauchte in der Suchphase mehr RAM und verlängerte die Antwortzeit. Die Zahl vollständig belegter Antworten blieb bei jedem Chatmodell gleich.

**Was bei den Quellen schiefging.** Bei der Frage nach einem Namen riet das 1.7B-Modell ohne Suche eine Person samt Archiv. Bei der Frage nach der Ladekonsole nannte das 4B-Modell in beiden Kombinationen die passende Datei und den richtigen Wert im Klartext, aber ohne anklickbare Quellenmarke. Bei der Fristfrage berechnete das 4B-Modell 06:28 korrekt und gab trotzdem eine widersprüchliche Antwort zur Fälligkeit um 06:35. Ein Link allein reicht daher als Qualitätskriterium nicht aus.

**Was das für diesen Mac bedeutet.** Die sparsamste Kombination ist **1.7B-Chat + 0.6B-Embedding**. Für verlässlichere Quellen ist für diese App zuerst relevant, dass Dokumentfragen tatsächlich eine Suche auslösen und dass das Modell die belegenden Stellen anklickbar angibt. **4B-Chat + 0.6B-Embedding** liefert in diesem Test bessere Antworten, benötigt aber deutlich mehr Arbeitsspeicher. Beim Test mit GPU-Embedding meldete macOS in zwei Anläufen kritischen Speicherdruck. Der vollständige Vierer-Vergleich wurde daher unter einheitlichen CPU-Embedding-Einstellungen durchgeführt. Dabei lag die höchste beobachtete macOS-Speicherdruckstufe bei 2 (Warnstufe).

## Antwortqualität und Quellen

Die Kombinationen sind als **Chatmodell + Embedding-Modell** angegeben.

| Kombination | Qualitätspunkte | Vollständig korrekt | Dokumentsuche | Alle Sollquellen im Kontext | Anklickbare Quellen | Vollständig belegte Antworten |
|---|---:|---:|---:|---:|---:|---:|
| 1.7B + 0.6B | 13/20 | 5/10 | 6/10 | 6/10 | 1/10 | 1/10 |
| 1.7B + 4B | 12/20 | 4/10 | 6/10 | 6/10 | 1/10 | 1/10 |
| 4B + 0.6B | 18/20 | 8/10 | 10/10 | 10/10 | 7/10 | 4/10 |
| 4B + 4B | 18/20 | 8/10 | 10/10 | 10/10 | 7/10 | 4/10 |

## Speicher und Laufzeit

Die Spitzen wurden aus Ollamas Modellgrößen bei laufender Inferenz abgetastet. Chat- und Embedding-Spalte sind die jeweiligen Einzelspitzen. Die Gesamtsäule ist die höchste gleichzeitig beobachtete Summe der beiden Modelle. Die Swap-Spalte zeigt den höchsten macOS-Systemwert aus den Stichproben unmittelbar vor und nach den Fragen. GB verwendet hier Dezimaleinheiten, GiB binäre Einheiten. [Ollama-Modellstatus](https://docs.ollama.com/api/ps)

| Kombination | Modellspitze je Frage, GB | Chat, GB | Embedding bei Suche, GB | System-Swap, GiB | Median je Frage, s |
|---|---:|---:|---:|---:|---:|
| 1.7B + 0.6B | 1,43 | 1,43 | 0,53 | 4,36 | 7,1 |
| 1.7B + 4B | 2,25 | 1,43 | 2,25 | 4,33 | 18,9 |
| 4B + 0.6B | 3,14 | 3,14 | 0,53 | 4,41 | 15,8 |
| 4B + 4B | 3,14 | 3,14 | 2,25 | 4,49 | 27,3 |

**Indexieren**, separat gemessen und je Embedding-Modell einmal durchgeführt.

| Embedding-Modell | Passagen | Dauer, s | Modellspitze, GB |
|---|---:|---:|---:|
| qwen3-embedding:4b | 15 | 31,1 | 2,25 |
| qwen3-embedding:0.6b | 15 | 4,2 | 0,53 |

## Methode

- 15 synthetische Dokumente mit 15 indexierten Passagen je Embedding-Modell. Dieselben zehn Fragen wurden je Kombination einzeln in frischen Chats gestellt. Enthalten sind zwei Fragen ohne Antwort im Material, eine deutschsprachige Frage zu einer englischsprachigen Quelle, Verwechslungen durch ähnliche Kennungen und Vergleiche über zwei Dokumente.
- Alle Läufe verwendeten einen eingefrorenen Stand der App mit ihrer modellgesteuerten Dokumentsuche. Einstellungen waren 4.096 Chat-Kontexttokens, Temperatur 0, 1.024 Embedding-Dimensionen und ein Text pro Indexierungsbatch. Beide Embedder liefen auf der CPU mit 512 Kontexttokens, Microbatch 32 und Memory-Mapping. Die Chat-Modelle liefen mit der normalen Ollama-GPU-Zuteilung. Beide Chatmodelle verwendeten je Embedding-Modell denselben isolierten Index.
- Bewertung anhand vorab formulierter Sollantworten und Sollquellen. **2 Punkte** für korrekte, vollständige Antwort, **1** für richtige Teilantwort mit fehlender oder fehlerhafter Angabe, **0** für verfehlte Antwort oder erfundenen Kernfakt. Für die Quellenwertung ist **2** eine vollständige korrekte Antwort mit anklickbaren, tragenden Belegen für alle geforderten Fakten. **1** steht für einen anklickbaren Beleg, der wenigstens einen Teil trägt. **0** steht für fehlende oder unbrauchbare Links. Bei unbeantwortbaren Fragen kann der Beleg die Lücke im Material stützen.
- Im Vorlauf mit 0.6B-GPU-Embedding ergaben die 20 Antworten und anklickbaren Quellen exakt dieselben Texte und Links wie ihre CPU-Pendants im Hauptlauf. Beim GPU-Indexieren mit 0.6B meldete Ollama 0,89 GB.
- Ollamas laufende Modelle wurden etwa alle 200 ms abgefragt. Die Zahl ist eine vom Modellserver gemeldete Speichergröße. macOS-Swap erfasst das ganze System und nur Zeitpunkte vor und nach der Frage. Kurze Spitzen zwischen Messpunkten können fehlen.
- macOS-27.0.1-arm64-arm-64bit. Eine Wiederholung pro Frage und Kombination. Die kleine synthetische Stichprobe und der einzelne Rechner begrenzen die Übertragbarkeit. Die Laufzeit hängt auch vom wiederholten Laden der Modelle und vom Hintergrundbetrieb des Macs ab.

**Modellversionen**

- `qwen3-embedding:0.6b` · Q8_0 · ac6da0dfba84
- `qwen3-embedding:4b` · Q4_K_M · df5bd2e3c74c
- `qwen3:1.7b` · Q4_K_M · 8f68893c685c
- `qwen3:4b` · Q4_K_M · 359d7dd4bcda

Qwen listet 0.6B, 4B und 8B als Embedding-Varianten. Daher bezeichnet „kleiner Embedder“ im Versuch die 0.6B-Variante. [Qwen-Modellkarte](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Ollama-Modellvarianten](https://ollama.com/library/qwen3-embedding/tags)

[Einzelergebnisse als CSV](einzelergebnisse.csv)
