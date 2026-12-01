# Projekt Morgenrot – Plan für einen lokalen Wissensassistenten

Dieses Dokument enthält ausschließlich erfundene Beispieldaten.

## Ziel

Das Projekt entwickelt einen Chat, der Fragen in natürlicher Sprache beantwortet und passende Abschnitte aus internen Dokumenten findet. Die Suche erfolgt semantisch: unterschiedliche Formulierungen sollen zu denselben relevanten Informationen führen.

## Architektur

Für die Unterhaltung ist Qwen3 4B vorgesehen. Für die Vektorisierung wird Qwen3-Embedding-0.6B mit 1024 Dimensionen eingesetzt. Die Dokumente und Vektoren werden lokal gespeichert. Alle Modellanfragen bleiben auf demselben Rechner.

## Zeitplan

Der Projektstart ist am 3. Juni 2026. Der erste Prototyp soll bis zum 24. Juni 2026 vorliegen. Nach einer Prüfung anhand von 20 bekannten Fragen ist ein interner Test ab dem 15. Juli 2026 geplant.

## Abnahme

Jede fachliche Antwort soll die verwendeten Dokumentstellen nennen. Fragen ohne Beleg müssen als nicht beantwortbar gekennzeichnet werden. Der Offline-Test besteht darin, WLAN abzuschalten und anschließend Dokumente zu importieren, Fragen zu stellen und eine frühere Unterhaltung fortzusetzen.

