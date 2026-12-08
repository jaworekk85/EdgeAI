# Zastosowania EdgeAI

Osobne wątki aplikacyjne korzystające ze wspólnego laboratorium.
Kamera/PV ma importer, maskowane ROI i ocenę CNN FP32/INT8 z progiem;
UAV czeka na wybór zadania.

| Wątek | Cel | Stan |
| --- | --- | --- |
| [Kamera + PV](camera_pv/README.md) | Zajętość parkingu i aktualność informacji przy ograniczonej energii | PV/koszty/harmonogramy zakończone; bazowa CNN przechodzi cel ≤1% błędnych „wolne” na UFPR04 i świeżym PUCPR, nie na UFPR05; mocniejsza augmentacja/szerszy ROI nie poprawiły celu; do przeglądu |
| [UAV](uav/README.md) | Percepcja i analiza danych z UAV | Miejsce na przyszły, osobno uzgodniony zakres |

## Granice

- `applications/<task>/`: dane specyficzne dla zadania, logika domenowa,
  konfiguracje, lokalne testy, symulacja i integracja aplikacji.
- `src/edge_ai/`: wspólne metody, wykonanie, pomiary, kontrolery i raportowanie.
  Aplikacja importuje `edge_ai`; rdzeń nie importuje aplikacji.
- `experiments/`: protokoły konkretnych badań, dodawane po ustaleniu zakresu.
- Duże dane i modele: ignorowane `data/` i `artifacts/`. Publiczne wyniki:
  nowe, niezmienne katalogi w `results/`, zgodnie z kontraktem `RunRecord`.
  Dane i integracje partnerów: wyłącznie ignorowane `private/` lub prywatny pakiet.

Zależności sprzętowe pozostają opcjonalne. Energia z modelu baterii/PV lub
założonych kosztów jest estymacją. Każdy etap ma osobny odbiór przed następnym;
status całości jest w [STATUS.md](../STATUS.md). Szerszy kontekst opisują
[kierunki laboratorium](../docs/kierunki_i_zastosowania.md).
