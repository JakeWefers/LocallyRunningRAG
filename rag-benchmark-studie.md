Local RAG Benchmark
December 1, 2026 · Mac with 8 GiB of unified memory · Ollama 0.40.19

The 4B chat model made the biggest difference. It searched the documents for all 10 questions and answered 8 correctly with either embedder. Upgrading from the 0.6B to the 4B embedder made responses slower without improving answer quality or citation coverage in this test.

| Chat + embedder | Fully correct | Clickable citations | Fully supported | Peak model memory | Median response |
|---|---:|---:|---:|---:|---:|
| 1.7B + 0.6B | 5/10 | 1/10 | 1/10 | 1.43 GB | 7.1 s |
| 1.7B + 4B | 4/10 | 1/10 | 1/10 | 2.25 GB | 18.9 s |
| 4B + 0.6B | 8/10 | 7/10 | 4/10 | 3.14 GB | 15.8 s |
| 4B + 4B | 8/10 | 7/10 | 4/10 | 3.14 GB | 27.3 s |

## Speicher und Laufzeit

Die Spitzen wurden aus Ollamas Modellgrößen bei laufender Inferenz abgetastet. Chat- und Embedding-Spalte sind die jeweiligen Einzelspitzen. Die Gesamtsäule ist die höchste gleichzeitig beobachtete Summe der beiden Modelle. Die Swap-Spalte zeigt den höchsten macOS-Systemwert aus den Stichproben unmittelbar vor und nach den Fragen. GB verwendet hier Dezimaleinheiten, GiB binäre Einheiten. [Ollama-Modellstatus](https://docs.ollama.com/api/ps)

| Kombination | Modellspitze je Frage, GB | Chat, GB | Embedding bei Suche, GB | System-Swap, GiB | Median je Frage, s |
|---|---:|---:|---:|---:|---:|
| 1.7B + 0.6B | 1,43 | 1,43 | 0,53 | 4,36 | 7,1 |
| 1.7B + 4B | 2,25 | 1,43 | 2,25 | 4,33 | 18,9 |
| 4B + 0.6B | 3,14 | 3,14 | 0,53 | 4,41 | 15,8 |
| 4B + 4B | 3,14 | 3,14 | 2,25 | 4,49 | 27,3 |

Every search retrieved the expected sources. The remaining challenge was getting the chat model to cite passages that actually supported its claims.

Method. Each combination answered the same 10 questions in fresh chats using 15 synthetic documents. Answers were graded against predefined facts and sources. A fully supported answer had to be correct and link to evidence for every material claim. In the CPU runs, indexing took 4.2 s with the 0.6B embedder and 31.1 s with the 4B embedder.

**Modellversionen**

- `qwen3-embedding:0.6b` · Q8_0 · ac6da0dfba84
- `qwen3-embedding:4b` · Q4_K_M · df5bd2e3c74c
- `qwen3:1.7b` · Q4_K_M · 8f68893c685c
- `qwen3:4b` · Q4_K_M · 359d7dd4bcda

 [Qwen-Modellkarte](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Ollama-Modellvarianten](https://ollama.com/library/qwen3-embedding/tags)

[Einzelergebnisse als CSV](rag-benchmark-einzelergebnisse.csv)
