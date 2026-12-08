# Kamera parkingowa + PV

Cel: mały węzeł ocenia zajętość kilku miejsc i wysyła statusy do wspólnej bramki.
Badamy kompromis między energią, błędami i aktualnością informacji.
**Stan: CNN z maskowaniem ROI, osobnym doborem progu i INT8 oceniona na CPU;
pilot korekcji drobnych ruchów obrazu przyjęty; detektor odłożony.
Symulator baterii/PV oraz cztery dalsze porównania zakończone.
Poszerzenie treningu poprawiło oba widoki; bazowa CNN spełnia cel ≤1% błędnych
„wolne” na UFPR04 i świeżym PUCPR, nadal nie na UFPR05. Próby mocniejszej
augmentacji i szerszych konturów nie poprawiły tego celu — szczegóły poniżej.
Ocena wygody parkowania pozostaje nierozstrzygnięta.**
Nowszy kandydat MobileNet po rozszerzeniu danych spełnia cel na UFPR05 i CNR;
PUCPR nadal go nie spełnia. Porównanie trzech wariantów jest w planie rozwoju poniżej.
Adaptacja i firmware pozostają kolejnymi etapami.

## Bateria/PV — zakres pierwszego symulatora (2026-12-07)

Detektor i ocenę wygody odkładamy. Realizujemy stały harmonogram, bez adaptacji.
`energy_sim.py`: jawne budżety w J/W/Wh, rezerwa i próg ponownego uruchomienia,
sprawności ładowania/rozładowania, straty, ograniczenie pojemności, sen i wyłączenie.
Każdy ukończony cykl opłaca zdjęcie, korekcję, pięć inferencji i transmisję;
cały koszt rezerwujemy przed rozpoczęciem (bez modelu częściowo wykonanej operacji).
`energy_replay.py`: tylko najnowsza klatka nie późniejsza niż opłacony cykl,
maksymalnie 5 minut stara. Zachowujemy jej czas źródłowy, także przy powtórzeniu;
po 15 minutach status jest nieznany. Etykiety służą wyłącznie ocenie w chwilach
rzeczywistych klatek, bez interpolacji prawdy między nimi. Luki/noc nie odświeżają
statusu. Wirtualne cykle nadal kosztują energię przez całą dobę, także bez zdjęć
w zbiorze — wtedy nie mamy podstaw do oceny percepcji.
`energy_pilot.py`: zamrożone źródła, model/próg i [założenia](energy_plan.json),
12 scenariuszy, surowe ślady i wykres baterii. Krok PV 60 s, przejścia wyłączenia/
powrotu wewnątrz kroku, stały cykl co 5 minut. Profile PV są syntetyczne, bez
lokalizacji i powiązania z pogodą na zdjęciach. Wszystkie koszty sprzętowe są
ilustracyjnymi estymacjami, nie przeliczeniem czasu CPU na energię ani doborem sprzętu.
CPU oblicza prognozy zamrożoną FP32 CNN; bilans nalicza hipotetyczny koszt każdej
obserwacji osobno. Stałe źródłowe ROI; koszt korekcji naliczamy, ale jej błędów tu
nie symulujemy. Odbiór: zachowanie energii, brak ujemnej baterii, wyłączenia/powroty,
pokrycie i wiek informacji oraz wyniki warunkowe z jawnym udziałem nieznanych.

```sh
python -m applications.camera_pv.energy_pilot freeze
python -m applications.camera_pv.energy_pilot run --protocol <printed-protocol-directory>
```

Próba: 7 dni osi czasu, 539 klatek / 2695 wycinków z 5 dni train; luki pozostawiono.
**Wyłącznie przykładowe założenia:** bateria 1/3 Wh (start 80%, rezerwa 10%, powrót
20%, sprawności 90%), panel 0,25/1 W, derating PV 65%, sen 5 mW i wyłączenie 0,1 mW.
Cykl 2 J: wybudzenie 0,2 J, zdjęcie 0,4 J, korekcja 0,7 J, CNN 5×0,02 J,
radio 0,6 J. Ciągła praca wymaga w tym modelu 0,28 Wh/dobę na szynie zasilania.

| Profil syntetyczny | Wynik przy tych założeniach |
| --- | --- |
| Trójkątny dzień 6–18, pełny współczynnik | Wszystkie konfiguracje: 2016/2016 cykli, bez wyłączeń. |
| Dzień 8–16, współczynnik 0,08 | 1 Wh + 0,25 W: 924 cykle i 90,86 h wyłączenia; 1 Wh + 1 W: 1874 i 11,75 h. |
| Trzy dni bez generacji między zwykłymi dniami | Bateria 1 Wh: 16,01–17,65 h wyłączenia; 3 Wh: bez wyłączenia przez ten tydzień. |

Bateria 3 Wh przechodzi wszystkie te tygodniowe scenariusze bez wyłączenia, ale
w słabym profilu jej zapas nadal maleje. To **nie dowodzi samowystarczalności**
ani wystarczalności zimą. Przy nieprzerwanej pracy pokrycie etykietowanych klatek
wynosi 99,63%, dokładność publikowanego statusu 97,84%; średni wiek źródła podczas
ważności 6,62 min. Nie są to nowe metryki niezależnego testu CNN. Świeże statusy
zajmują tylko 27,39% pełnego tygodnia z powodu luk/nocy w danych; wyłączenia energii
raportujemy osobno. Warunkowa dokładność nie może ukrywać nieznanych statusów.
Bilans wszystkich 12 scenariuszy zamyka się z błędem poniżej 4×10⁻⁹ J.

Protokół lokalny: `artifacts/camera_pv_energy_protocol/20261206T232547451564Z_6383065af3/protocol.json`.
Wyniki: `artifacts/camera_pv_energy/20261206T232616873347Z_96fd88af6b/` — `report.md`,
`report.json`, `battery.png`/`.svg`, prognozy i osobne ślady CSV/JSON scenariuszy.
Ten punkt odniesienia przyjęto do dalszej serii poniżej; brak modelu zimnej/starzejącej się
baterii, losowych awarii radia i oceny percepcji nocą.

## Plan rozwoju

2026-12-07: zakończono trzy etapy: MobileNetV3-Small, poszerzenie danych i jego
kontynuację, następnie CNN pośrednią (30 914 parametrów). [Plan](transfer_plan.json).
RGB96 i normalizacja ImageNet; 38 361 różnych wycinków treningowych, w tym 24 000
CNRPark-EXT. ACPDS jest niedostępny (HTTP 403); CNR dodaje jeden parking i dziewięć
kamer. Oficjalny podział CNR po dniach i dawne role PKLot zachowano. Wspólny test:
25 365 identycznych wejść, po zamrożeniu wszystkich modeli i wyników kalibracji.

| Wariant | Parametry | Dokładność CNR | Błędne „wolne” UFPR05 |
| --- | ---: | ---: | ---: |
| MobileNet przed rozszerzeniem | 928 162 | 89,57% | 2,16% |
| MobileNet po rozszerzeniu | 928 162 | 99,67% | 0,11% |
| CNN pośrednia | 30 914 | 98,17% | Brak dopuszczalnego progu kalibracyjnego |

Dokładność dotyczy argmax; błędne „wolne” to zajęte / zgłoszone jako wolne przy
progu wybranym wyłącznie na kalibracji. Najlepszy kandydat to rozszerzony MobileNet:
na CNR 1/4580 błędnych „wolne”, wykrywalność wolnych 92,36%. Na PUCPR, pozostawionym
poza treningiem, nadal 1,70% błędnych „wolne” przy wykrywalności 63,47% — cel ≤1%
nie jest spełniony. CNN pośrednią blokują trudne kamery CNR01/07 już na kalibracji.
To porównanie recept z różnym treningiem wstępnym i budżetem uczenia. Raport:
`artifacts/camera_pv_transfer_assessment/20261207T214800745627Z_ebb0fd9d3b/report.md`.
Nowe ocenione dni PUCPR: 2012-09-14, 2012-10-17, 2012-11-09; w kolejnych świeżych
próbach wykluczamy już 12 dat. Próbę INT8 opisano niżej.
Bez automatycznej wymiany modelu, pruningu i firmware. Regresja: 459/8, lint OK.

2026-12-07: wybrany MobileNet sprawdzony z ruchem obrazu: 15 par UFPR05,
90 prób małego ruchu i 60 trudnych kontroli. Korekcja przyjęła 89/90 małych ruchów
i odrzuciła wszystkie kontrole. Dla przesunięcia −12/+8 px dokładność wzrosła
82,67% → 97,33% przy pełnym pokryciu; odrzucenie daje „nieznane”. To diagnostyka
rozwojowa FP32 na CPU, bez fizycznej paralaksy. [Plan](deployment_checks_plan.json).
Raport: `artifacts/camera_pv_mobilenet_motion/20261207T222220226357Z_96ad844a40/report.md`.
Symulacja energii: 144 warianty, najsłabszy modelowany tydzień PV Krakowa 2023
oraz tydzień bez PV. Przy hipotetycznych 0,05 J/ROI, 3 Wh i 1 Wp analiza co 5 min
przechodzi słaby tydzień bez wyłączeń (bateria 2,4 → 1,61 Wh); co minutę daje
95,83 h wyłączenia. Bez PV wariant co 5 min wyłącza się na 12,64 h. Koszty całego
węzła ×5 powodują wyłączenia także przy 5 min. To estymacje, bez pomiarów sprzętu
i dowodu całorocznej autonomii; czasu CPU nie przeliczamy na energię.
Raport: `artifacts/camera_pv_mobilenet_energy_estimates/20261207T222408758090Z_9dd49b34b0/report.md`.
Model INT8 i kompletny potok na MCU pozostają niezweryfikowane sprzętowo.
Regresja po tych kontrolach: 466 passed / 8 skipped; lint OK.

2026-12-08: [próba INT8](mobilenet_int8_plan.json) zakończona i odrzucona jakościowo.
1056 wycinków TRAIN do skal, osobna kalibracja progu, ten sam retrospektywny test.
ONNX zmalał 3,98 → 1,18 MB, lecz dokładność CNR spadła 99,67% → 73,21%, a UFPR05
99,36% → 64,87%. Nie znaleziono dopuszczalnego progu. Średni czas CPU: FP32 1,71 ms,
INT8 5,32 ms (jeden wątek, 768 pomiarów). Profil potwierdza część kerneli INT8;
graf zachowuje również operacje FP32. Na 32 wycinkach walidacyjnych wyłączenie
optymalizacji ORT daje identyczne logity INT8: pogorszenie występuje także przy
wykonaniu QDQ przez operatory zmiennoprzecinkowe. FP32 pozostaje kandydatem.
Ta próba PTQ nie obejmowała douczania. Kontynuację QAT opisano poniżej;
bez nowego testu niezależnego i deklaracji MCU/energii.
Raport: `artifacts/camera_pv_mobilenet_int8_assessment/20261207T231053927242Z_488e027ae1/report.md`.
Regresja: 470 passed / 8 skipped, lint OK.

2026-12-08: [QAT MobileNeta](qat_resume_plan.json) zakończony: sześć epok na tym
samym TRAIN, stałe oryginalne skale INT8, wybór epoki 6 wyłącznie na walidacji.
Po dwóch epokach wznowiono z zapisanych wag całkowitoliczbowych, odtwarzając
kopie float i restartując AdamW; nie był to nieprzerwany trening. Stan uczenia
z epok 3–6 zapisano przed eksportem. Epoka 4 przekroczyła dopuszczalny jeden krok
różnicy logitów i nie uczestniczyła w wyborze. Wybrany model ma identyczne logity
zoptymalizowanego i zwykłego QDQ na 32 próbkach; checkpoint odtwarza ONNX bajt w bajt.

Dokładność argmax na tych samych 25 365 wejściach retrospektywnych:

| Model | UFPR04 | UFPR05 | PUCPR | CNR łącznie |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 99,93% | 99,36% | 97,67% | 99,67% |
| INT8 PTQ | 81,31% | 64,87% | 78,44% | 73,21% |
| INT8 po QAT | 97,48% | 96,82% | 90,11% | 95,51% |

**Poprawa jest duża, ale model QAT nie spełnia wymagań zastosowania.** Osobna
kalibracja nadal nie znajduje wspólnego progu: ≤1% błędnych „wolne”, wykrywalność
wolnych ≥50%, co najmniej 50 wskazań na każdą kamerę. CNR01/02/07/09 nie przechodzą
nawet indywidualnie; pozostałe kamery przechodzą tylko diagnostyczny dobór osobnych
progów, który nie jest przyjętą polityką. FP32 pozostaje punktem odniesienia.
Plik nadal 1 175 412 B; wszystkie 913 160 wag macierzy zapisano INT8, ale część
operatorów wykonuje się w FP32. Zmieniono 148 563 kody wag i 7 698 biasów INT32.
Średni czas CPU FP32/QAT: 1,550/5,041 ms, mediany 1,192/4,360 ms (768 pomiarów
na model, jeden przypięty rdzeń/wątek). To nie pomiar energii ani kompilacja MCU.
Raport: `artifacts/camera_pv_qat_review/20261208T021742440659Z_b4e515c482/report.md`.
Diagnoza wrażliwych warstw jest opisana poniżej. Regresja tej próby: 477/8, lint OK.

2026-12-08: [diagnoza kwantyzacji](quantization_diagnostic_plan.json) zakończona.
Na 176 przykładach TRAIN i 32 VAL sprawdzono 101 pojedynczych miejsc kwantyzacji
aktywacji oraz 53 grupy wag/biasów. Wybór do potwierdzenia tylko według TRAIN.
Na pełnej walidacji (4895 przykładów): FP32 99,82%, PTQ 71,11%, QAT 97,04%;
osobne kontrole zaokrąglania wag/biasów i aktywacji: odpowiednio 97,00% i 48,09%.
Najbardziej wrażliwe są wyjście pierwszej Conv przed HardSwish (`getitem`) i wejście
pierwszej depthwise (`hardswish`). Zaokrąglenie tylko tych miejsc w pozostałej sieci
FP32 daje odpowiednio 51,44% i 54,22%. Kroki siatki 2,2393 i 1,1490 są zbyt grube
dla tej funkcji: na wybranych próbkach nie występuje tam obcinanie zakresu, a błąd
po zaokrągleniu jest duży. Efekty między warstwami nie sumują się liniowo.
To kontrole numeryczne, nie modele do wdrożenia; bez testu końcowego, progów,
uczenia i nowych skal. Raport:
`artifacts/camera_pv_quantization_diagnostic/20261208T125151017782Z_b419e44c85/report.md`.
Użytkownik przyjął diagnozę; próbę wariantu mieszanego opisano poniżej.
Regresja: 483 passed / 8 skipped, lint OK.

2026-12-08: [wariant mieszany](mixed_precision_plan.json) zakończony. Trzy wrażliwe
miejsca chroni FP32 w sześciu początkowych Conv: 2240 wag macierzy; pozostałe
910 920 zapisano INT8. Bez douczania, te same 1056 zdjęć TRAIN do nowych skal.
Plik 1 171 937 B; profil CPU potwierdza 24 QLinearConv i 1 QGemm na wejście,
przy zachowanym początku FP32 i pozostałych operatorach zmiennoprzecinkowych.
Dokładność na tych samych 25 365 wycinkach: UFPR04 98,31%, UFPR05 95,45%,
PUCPR 92,31%, CNR 98,43%. Względem QAT poprawa na CNR/PUCPR/UFPR04, spadek
na UFPR05; FP32 nadal lepszy. **Kalibracja nie znalazła wspólnego progu**;
CNR01/07 nie spełniają ograniczeń nawet osobno. Indywidualne progi pozostałych
kamer to diagnostyka, nie przyjęta polityka. Model nie zastępuje FP32.
Nowy pomiar jednego rdzenia/wątku, FP32/mixed: średnie 0,691/2,086 ms,
mediany 0,654/2,035 ms, 768 obserwacji/model. Dawne czasy QAT nie są pomiarem
porównawczym z tej sesji. Bez kompilacji MCU i pomiaru energii.
Raport: `artifacts/camera_pv_mixed_precision_review/20261208T140003593628Z_1eeb6473c8/report.md`.
Regresja: 488 passed / 8 skipped, lint OK. Jedna próba zakończona; dalsza recepta
wymaga kolejnego odbioru.

Późniejszy kierunek: adaptacja modelu ogólnego do konkretnego parkingu na zdjęciach
ze sprawdzonymi etykietami; podział po dniach, domieszka wcześniejszych danych,
test po kompresji i możliwość cofnięcia wersji. Trening okresowo na komputerze;
kamerka zbiera wybrane przykłady i wykonuje inferencję. Ten kierunek jest też
[badany dla parkingów](https://jpbarddal.github.io/assets/pdf/2025_BRACIS_PKLOT.pdf);
nie uruchamiamy teraz zbierania danych ani uczenia lokalnego.

2026-12-07: naprawa większej CNN zakończona: Conv/BatchNorm/ReLU, inicjalizacja
Kaiming i AdamW z regularyzacją tylko macierzy wag; 115 074 parametry, RGB64.
[Plan](normalized_plan.json). Sprawdzian 64 przykładów train przeszedł po 40 krokach
(100%, eval CE 0,0081); pełny fit rozpoczął się ze świeżych wag/statystyk BN.
Wybrano epokę 3 z 9, potem zamrożono próg 0,973913. Błędne „wolne” / wykrywanie
wolnych: UFPR04 0% / 97,33%, UFPR05 1,73% / 94,58%, nowe dni PUCPR 0,70% / 96,47%.
Uczenie działa, ale UFPR05 nadal nie spełnia celu ≤1%; bazowy model pozostaje
punktem odniesienia. Bazowy PUCPR na tych samych dniach: 0,41% / 98,52%.
Zmiany stabilizacji wykonano razem; nie izolowano ich przyczynowego wpływu.
Raport: `artifacts/camera_pv_larger_assessment/20261207T182208996250Z_4957d8f317/report.md`.
PUCPR 2012-09-13/10-13/11-10 są już ocenione: następne próby wymagają wykluczenia
wszystkich dziewięciu oglądanych dat. ONNX FP32 478 395 B; BN złożono do konwolucji.
Bez INT8/pruningu i wymiany modelu. Kolejna seria transferu jest opisana wyżej.

2026-12-07: zatwierdzono jedną większą CNN FP32: kanały 64/128/256/256,
113 922 parametry, depthwise-separable i wejście RGB64. Zachowujemy poprzednią
pulę danych, kolejność i sampling epoki oraz reguły treningu/kalibracji. Dodatkowy
etap zwiększa lokalne pole widzenia cech z 15 do 31 pikseli. [Plan](larger_plan.json)
i `larger_study.py` zamrażają próbę przed uczeniem; trzy nowe dni PUCPR wykluczają
wszystkie sześć wcześniej ocenionych dat. Próba zakończona: stop po 7 epokach,
wybrana epoka 1, wszystkie odpowiedzi walidacji „wolne”, balanced accuracy 50%
na obu kamerach; kalibracja nie znalazła dopuszczalnego progu. Wagi są skończone
i zmieniły się podczas uczenia. Nowe dni przygotowano jako surowe pliki, bez
oglądania pikseli/etykiet; nie uruchamiano testu ani INT8. To niepowodzenie tej
konstrukcji/recepty, nie rozstrzygnięcie o większych CNN. Audyt 64 wycinków train,
bez aktualizacji wag: niemal stałe cechy, 190/256 końcowych kanałów zerowych na tej
próbce i słabe gradienty wcześniejszych warstw. Tłumienie sygnału oraz regularyzacja
L2 są hipotezą mechanizmu; nie izolowano przyczyn. Propozycja: normalizacja/
inicjalizacja i mały sprawdzian uczenia przed kolejnym pełnym treningiem.
Audyt: `artifacts/camera_pv_learning_audit/20261207T180917736608Z_d9b600c7e3/report.md`.
Raport: `artifacts/camera_pv_larger_review/20261207T173813197342Z_ce2a277332/report.md`.

2026-12-07: [wstępny budżet sprzętu i modelu](hardware_estimate.md) porównuje
ESP32-S3, Grove Vision AI V2 i STM32N657. Propozycja: CNN 100–300 tys. parametrów,
INT8, 64–96 px, kontrola MAC/RAM i energii całego cyklu. To oszacowanie do przeglądu;
bez zakupów, nowego treningu i firmware. Pobór nakładki kamery we śnie może przekroczyć
dotychczasowe założenie 5 mW. Wybór PV wymaga pomiaru całego węzła.

2026-12-07: `confidence_audit.py` analizuje zapisane logity obu modeli: rozkłady
wyników dla poprawnych/błędnych decyzji, kalibrację prawdopodobieństw oraz zależność
błędu od wykrywania wolnych miejsc. Bez nowej inferencji, treningu czy dopasowania
progu. Na UFPR05 aż 20/26 bazowych błędnych „wolne” ma softmax ≥0,999; w wariancie
celowanym 6/30. Diagnostyczny próg 0,99 tego wariantu daje błędne „wolne” / wykrywanie
wolnych: UFPR04 0,08% / 90,74%, UFPR05 0,80% / 64,41%, PUCPR 0,47% / 90,36%.
To obserwacja po obejrzeniu testu, **nie zatwierdzona nowa polityka**. Propozycja:
osobny dobór konserwatywnej polityki na kalibracji, potem potwierdzenie na nowych
dniach. Softmax nie jest gwarantowanym prawdopodobieństwem; średnie ukrywają trudne
miejsca, a rozstawione w czasie klatki nie mierzą ciągłego czasu błędu.
Raport i wykresy: `artifacts/camera_pv_confidence/20261207T153104310692Z_0b52ae8832/report.md`.

2026-12-07: zakończono audyt pokrycia train/validation według
miejsca, klasy, pogody, pory i jasności obrazu (`coverage_audit.py`), następnie
jeden wariant z dodatkowymi przykładami wyłącznie z dni train i celowanym doborem
próbek (`targeted_study.py`). Zachowano bazowy kontur, łagodną augmentację i CNN
12 546 parametrów. [Protokół](targeted_plan.json) zamrożono po audycie, przed
uczeniem; kalibracja osobna. Nowe dni PUCPR wykluczają trzy wcześniej ocenione daty.
To świeże daty znanej już kamery/parkingu, nie nowy parking.

Audyt ujawnił 340 zajętych przykładów miejsc 38–40, zaledwie 54 w słonecznych
wczesnych/późnych godzinach zegara zbioru. Dodano 186 wycinków z 86 klatek dni
train; 14 361 unikalnych celów w puli, 16 685 pozycji w epoce po nadpróbkowaniu
(20% trudnych grup, zachowane wszystkie źródła, ograniczone powtórzenia obu klas).
Wybrano epokę 28. z 30, seed 7. Wynik przy osobno zamrożonym progu:

| Widok | Dokładność argmax: bazowy → celowany | Błędne „wolne”: bazowy → celowany |
| --- | ---: | ---: |
| UFPR04, retrospektywny | 98,28% → 99,25% | 0,93% → 1,05% |
| UFPR05, retrospektywny | 97,34% → 98,30% | 1,67% → 1,61% |
| PUCPR, trzy nowe dni | 97,94% → 96,53% | 0,48% → 1,60% |

Wykrywanie wolnych na UFPR05 wzrosło 79,62% → 95,52%, jednak **cel ≤1% błędów
wśród wskazań „wolne” nie przeszedł na żadnej kamerze nowego wariantu**. Usunięto
12 dawnych takich pomyłek i dodano 18 nowych. Wynik pokazuje lokalną poprawę i
pogorszenie transferu; bazowy model pozostaje punktem odniesienia. Bez kolejnego
treningu, poprawiania etykiet czy dobierania progu na teście. To jedna próba;
zmieniły się razem dane i sampling, nie izolowano ich wpływu. Raport:
`artifacts/camera_pv_targeted_assessment/20261207T140111908972Z_8c20b0e018/report.md`.

2026-12-07: wykonano dwie kolejne próby, po kolei: A — mocniejsza augmentacja
jasności/kontrastu/gammy i miękkich lokalnych cieni przy obecnym ROI; B — ta sama
augmentacja i kontur poszerzony o 20% na stronę. Ta sama CNN RGB64, seed 7 i podział
dni. [Plan](roi_study_plan.json) zamraża parametry przed treningiem; progi nadal
tylko na kalibracji. `photometric.py` realizuje zmiany treningowe z zachowaniem
czarnego tła/maski; `roi_inputs.py` przygotowuje wycinki i ślad wykluczeń;
`roi_study.py` zapisuje protokół, uczy A, potem B i dopiero ocenia oba zamrożone
warianty. Obejrzany UFPR jest retrospektywny. PUCPR, dotąd nieoglądany trzeci widok,
służył wyłącznie końcowej ocenie transferu; trzy dni wybrano z metadanych. Bez
dobierania zwycięzcy/poprawek na teście ani zmiany etykiety podejrzanego przypadku.

Obie próby: epoka 13. wybrana z 19, **12 546 parametrów**, jeden seed. Nowe
3590 etykiet PUCPR na 3 dniach oraz 9765 dawnych etykiet UFPR; pominięto wyłącznie
10/27 przypadków bez etykiety, jednakowo dla wszystkich modeli.

| Wariant | Błędne „wolne” UFPR04 | UFPR05 | Świeży PUCPR |
| --- | ---: | ---: | ---: |
| Dotychczasowy | 0,93% | 1,67% | 0,47% |
| A: augmentacja | 1,36% | 2,59% | 0,66% |
| B: augmentacja + kontekst | 3,59% | 2,78% | 3,88% |

To błędy **wśród wskazań „wolne” po osobno zamrożonym progu**, nie surowa
dokładność. A/B zwiększają wykrywanie wolnych na UFPR05 (92,18/94,89% wobec
79,62%), ale przekraczają cel ≤1% błędów. Na świeżym PUCPR dotychczasowy model
ma 98,61% argmax accuracy i 96,89% wykrywania wolnych przy progu; A/B mają
97,35/96,77% argmax accuracy. Bazowy model pozostaje punktem odniesienia.
Żadna z tych dwóch konkretnych receptur nie rozwiązała znanych trudnych przypadków
przy przyjętej kalibracji. To jeden seed i trzy świeże dni, nie ogólny dowód
przeciw augmentacji. Następna propozycja: audyt pokrycia trudnych widoków i światła
w train/validation, potem celowany dobór danych z osobno ustaloną oceną.
Raport: `artifacts/camera_pv_roi_assessment/20261207T015202396844Z_b7c15d44c8/report.md`.
Bez nowych pomiarów czasu/energii, INT8 ani integracji sprzętowej.

Naprawa generalizacji zakończona, do odbioru (cztery kroki z 2026-12-07): audyt 20 wejść
(hashe odtworzone, bez wykrytej rozbieżności wycinania; widoczne inne orientacje,
ciemne auta i cienie), poszerzenie danych, podział całymi dniami przed treningiem,
ocena osobno dla kamer. `multiview_data.py` wybiera dni/klatki po metadanych i
zapisuje źródła; `multiview.py` uczy jedną dotychczasową CNN i dobiera jeden globalny
próg na oddzielonych dniach kalibracji, z warunkami dla każdej kamery.
[Plan](multiview_plan.json): bez zmiany architektury/maskowania, seed 7, limit
20 tys. parametrów. Checkpoint według najgorszej kamery walidacji; bez czytania
testu przed zamrożeniem checkpointu i progu. UFPR05 nie ma już niepoznanych dni:
jej test jest jawnie retrospektywny i wyłączony z nowego treningu. UFPR04 ma nowe
odłożone dni poza wcześniejszym audytem. Brak douczania po wyniku końcowym.

Jedna próba, epoka 14. wybrana z 20, nadal **12 546 parametrów**. Trening obejmuje
14 175 etykiet, checkpoint 4895, kalibracja 4892, test 9765 na 12 dniach obu kamer.
Próg 0,9850422934 zamrożono przed testem; porównanie używa tych samych wejść FP32.

| Widok | Dokładność argmax: stara → nowa CNN | Błędne „wolne” po progu | Wykryte wolne miejsca po progu |
| --- | ---: | ---: | ---: |
| UFPR04 | 60,52% → 98,28% | 13/1396 = 0,93% | 97,05% |
| UFPR05 | 81,49% → 97,34% | 26/1554 = 1,67% | 79,62% |

**Cel ≤1% błędów wśród wskazań „wolne” nie przeszedł na UFPR05**, mimo przejścia
oddzielnej kalibracji. 17 z 26 takich błędów przypada na 2013-04-15; nie zmieniamy
progu po obejrzeniu testu. Obie kamery spełniają warunek wykrywania ≥50% wolnych
miejsc i ≥50 wskazań „wolne”. To empiryczne wyniki skorelowanych klatek jednego
parkingu, bez gwarancji dla nowej lokalizacji/nocy. Energia i INT8 nie były badane
w tej próbie; stare symulacje nadal zakładają pięć klasyfikacji na cykl.
Raport lokalny: `artifacts/camera_pv_multiview_assessment/20261207T005617998038Z_f37501fd91/report.md`.
Stan/proweniencja i pozostałe ścieżki: [STATUS](../../STATUS.md).
Audyt błędów wykonano: 39 błędnych „wolne”, 16 kontroli i 3 sekwencje; wszystkie
55 hashe wejść zgodne. 21/26 błędów UFPR05 dotyczy miejsc 38–40, wszystkie 13 UFPR04
dotyczy miejsca 28. W 38 przypadkach widać auto; jeden XML może być błędny (miejsce
37, 2013-04-12 17:25). To prowizoryczna ocena wizualna, bez zmiany etykiet/wyników.
Ciasne wycinki częściowo obcinają nadwozie, zmieniają się też światło/cienie;
ich wpływ nie został odizolowany. Propozycja: małe porównanie marginesu wycinka
na train/validation, bez zwiększania CNN. Obejrzany test nie jest już świeżym
testem dla następnej poprawki. Raport i sekwencje lokalne:
`artifacts/camera_pv_error_review/20261207T010837591921Z_0842bcd15a/report.md`.
`error_audit.py --assessment <directory>` eksportuje zapisane błędy/kontrole,
bez ponownej inferencji; użycie: `python -m applications.camera_pv.error_audit`.

```sh
python -m applications.camera_pv.multiview_data
python -m applications.camera_pv.multiview train --data <data-directory>
python -m applications.camera_pv.multiview decide --data <data-directory> --trained <trained-directory>
python -m applications.camera_pv.multiview assess --data <data-directory> --trained <trained-directory> --decision <decision-directory>
```

Każdy krok wypisuje nowy katalog z hashami i `complete.json`; nie nadpisuje
poprzednich wyników. `decide` czyta tylko kalibrację, a `assess` dopiero po
weryfikacji zamrożonej decyzji otwiera etykiety/obrazy testu do inferencji.
Czytnik uwzględnia źródłowe `point` i `Point`; tę różnicę formatu wykryto przed
uczeniem wag. Rewizja manifestu zachowuje identyczny dobór i surowe XML, bez
pomijania poprawnych konturów ani nadpisywania pierwszego przygotowania.

Seria zatwierdzona 2026-12-07: (1) godzinowy PVGIS 2023 dla Krakowa,
(2) koszty ×0,5/1/2/5, (3) stałe 5/10/15 min kontra reguła SOC 50%/25%,
(4) ta sama zamrożona CNN/próg na nowych miejscach UFPR05 i widoku UFPR04.
Wykonujemy kolejno, z osobnym protokołem/wynikiem każdego kroku; autoryzacja
obejmuje całą tę serię. [Założenia](robustness_plan.json) są ustalone przed próbą.
Architektura: `pvgis.py` zachowuje surową odpowiedź, parametry i hashe; nowy
`energy_study.py` korzysta z istniejącego bilansu baterii i przyjmuje godzinową
produkcję modelowaną, bez dodatkowego deratingu PV. Osobny `robustness_pilot.py`
zapisuje kolejne porównania, a `generalization.py` wybiera obrazy po metadanych
i ocenia CNN bez douczania. Rok PV i brazylijskie zdjęcia są osobnymi osiami;
ich zestawienie to jawny scenariusz, nie wspólna pogoda/miejsce. Reguła harmonogramu
widzi wyłącznie bieżący stan baterii. Krok 4: nowe miejsca na znanych dniach testu
to generalizacja przestrzenna, UFPR04 to nowy widok; bez nowego doboru progu.

Wszystkie cztery kroki wykonane, do przeglądu:

| Krok | Wynik |
| --- | --- |
| PVGIS: Kraków, rok 2023, południe/60°, straty 14% | 8760 godzin, modelowane 989,02 Wh/Wp/rok. Przy panelu 0,25 W: 499,58 h wyłączenia dla 1 Wh i 233,49 h dla 3 Wh; przy 1 W brak wyłączenia w tym roku i budżecie. |
| Wrażliwość kosztów ×0,5/1/2/5 | Skalowano wszystkie koszty, także sen. Dla 3 Wh + 1 W: 0 h wyłączenia przy bazie, 45,04 h przy ×2 i 918,76 h przy ×5. |
| Stałe 5/10/15 min i reguła SOC 50%/25% | W ustalonym styczniowym tygodniu brak wyłączeń; pokrycie etykiet 99,63/98,89/89,61% dla stałych interwałów. Osobne rozszerzenie roczne, bez zmiany reguły: 3 Wh + 0,25 W, stałe 5 min → 233,49 h wyłączenia, reguła SOC → 0 h. To nie jest roczna ocena jakości statusów. |
| Ta sama CNN na innych miejscach/widoku | Argmax: 100% na 200 znanych wycinkach, 77,84% na 1399 nowych miejscach i 42,11% na 672 wycinkach UFPR04. Przy starym konserwatywnym progu nowe miejsca mają 153 błędne wskazania „wolne” na 391 takich wskazań. |

Energia i produkcja PV pozostają estymowane. PVGIS bazuje na historycznych danych
meteorologicznych, bez lokalnego pomiaru panelu i cienia otoczenia. Straty 14% są
już w szeregu PV; nie dokładamy wcześniejszego deratingu 65%. W kroku 4 zachowano
model, wejście 64×64 i próg: 40 wybranych klatek znanych dni testowych oraz
24 klatki Sunny UFPR04 z 2012-12-17/24, wybrane po metadanych. UFPR04 przedstawia
ten sam fizyczny parking z innego miejsca. Dobre wyniki pięciu ROI nie oznaczają
przenoszenia na inne miejsca; nie douczano ani nie dostrajano progu po tej ocenie.

Zbiorczy raport, ilustracja i odnośniki do protokołów/śladów:
`artifacts/camera_pv_followup_summary/20261207T001352841676Z_57cb25b62c/report.md`
oraz `overview.png`/`.svg` w tym katalogu. Pełne wyniki czterech kroków są w
`camera_pv_profile`, `camera_pv_sensitivity`, `camera_pv_schedules` i
`camera_pv_generalization` pod ignorowanym `artifacts/`; rozszerzenie roczne
w `camera_pv_schedules_annual`. Kody `pvgis`, `robustness_pilot` i `generalization`
mają osobne polecenia pobrania/przygotowania, zamrożenia i wykonania (`--help`).
Odbiór serii przed kolejnym uczeniem lub pracą sprzętową.

Krok 1 przyjęty; po negatywnym wyniku kroku 2 użytkownik odłożył detektor.
Punkt odniesienia baterii/PV przyjęty; jego cztery dalsze porównania opisano powyżej.

| Kolejność | Zakres | Co sprawdzamy przy odbiorze |
| --- | --- | --- |
| 1. Drobne przesunięcia kamery — pilot przyjęty | Obraz wzorcowy, stałe otoczenie, dopasowanie i przenoszenie konturów; przy słabej jakości status nieznany. | Kontrolowane przesunięcia/obroty: błąd konturów i zajętości przed/po korekcji, odrzucanie złych dopasowań, czas CPU. |
| 2. Pilot detekcji aut — odłożony | Jeden gotowy detektor, bez treningu, na sześciu znanych przypadkach; wizualizacja ramek i przecięć z miejscami. | Słaby wynik opisano niżej; kod i dowody zachowane do odtworzenia. |
| 3. Bateria/PV — punkt odniesienia przyjęty | Symulator kosztów obserwacji, inferencji, radia i snu. | Bilans energii, przestoje i aktualność informacji; dalsza seria do przeglądu. |

Po każdym kroku przegląd przed następnym. Przed uruchomieniem należy zamrozić
konfigurację i kryteria oceny na danych rozwojowych; dotychczasowy test CNN pozostaje
poza strojeniem. Pilot detekcji jest inspekcją wykonalności, bez metryk detekcji
wymagających oznaczonych aut. Przecięcie ramki to sygnał do sprawdzenia, nie dowód
blokady ani miara wygody. Segmentacja i oszacowanie obszaru auta na ziemi pozostają
dalszymi opcjami, zależnymi od wyniku pilota i kosztów.

## Czy puste miejsce jest użyteczne? — pilot oznaczeń

`usability.py` przygotowuje szerszy, niemaskowany widok miejsca z sąsiedztwem
i pełną klatkę. To osobne zadanie od dotychczasowej zajętości. Na start oceniamy
**widoczną blokadę**, bez pomiarów szerokości w cm, manewrów ani wygody dla danego auta.

Etykiety: `occupied`, `empty_clear` (brak widocznej ingerencji, bez gwarancji
zmieszczenia auta), `empty_obstructed` (widoczna fizyczna ingerencja w puste miejsce)
i `unknown` (brak podstaw do oceny). `pending` oznacza brak przeglądu, nie piątą
klasę. Zasłonięcie rzutem dachu nie dowodzi blokady na ziemi; `unknown` jest
informacją o ograniczeniu obserwacji, nie automatycznym celem uczenia kolejnej klasy.

[Konfiguracja](usability_pilot.json): seed 7, 12 klatek, maksymalnie jedna z dnia;
tylko dotychczasowy train, mieszana zajętość, wybór naprzemiennie Rainy/Cloudy/Sunny.
Kontekst rozszerzamy o jeden wymiar miejsca na każdą stronę, przycinając do obrazu
i zapisując ten fakt. Zajętość PKLot służy wyłącznie do wyboru próbki i kontroli
rozbieżności; **nie wyznacza etykiety użyteczności**.

Pilot z 2026-12-06: 60 przypadków, 12 dni / 5 miejsc, 25 Sunny, 25 Cloudy, 10 Rainy;
12 kontekstów przyciętych na krawędzi obrazu. Wstępny przegląd wizualny asystenta:
33 occupied, 26 empty_clear, 1 unknown, **0 jednoznacznych empty_obstructed**.
Wysoki dostawczak zasłania granicę sąsiedniego miejsca; oceniono `unknown`.
Oceny są prowizoryczne, wymagają ludzkiego przeglądu. Próbka nie jest gotowa do
treningu/testu: brakuje dodatnich przykładów blokady i osobnego podziału całymi
dniami dla nowego zadania. Nie wytrenowano nowego klasyfikatora; istniejąca CNN
i jej wyniki pozostają punktem odniesienia dla zajętości.

```sh
python -m applications.camera_pv.usability prepare --prepared <development-data>
python -m applications.camera_pv.usability diagnostics --pilot <printed-pilot>
python -m applications.camera_pv.usability import-review --pilot <printed-pilot> --review <workspace-file.json>
```

Otwórz `review.html`, oceniaj miejsce zaznaczone konturem (można go wyłączyć),
uzupełnij osobę oceniającą i pobierz JSON przed zamknięciem karty. Skróty 1–4
wybierają etykietę; strzałki zmieniają przypadek. Blokada i `unknown` wymagają
uzasadnienia. Można wznowić własny przegląd z JSON. Pobrany plik skopiuj do
ignorowanego `artifacts/` wewnątrz repo przed importem. Strona działa offline,
nie wysyła obrazów ani ocen; import wiąże etykiety z hashem manifestu i tworzy
nową wersję z pochodzeniem, zamiast nadpisywać pilot. Dane prywatne pozostają
w drzewie `private/`. Przegląd asystenta ma oddzielne `review_kind=assistant_visual`;
formularz nie zamienia jego etykiet automatycznie w ludzkie.

Ślady lokalne:

- Formularz: `artifacts/camera_pv_usability/20261206T192127401083Z_d7961966f7/review.html`.
- Siatki do inspekcji: `artifacts/camera_pv_usability_diagnostics/20261206T192307984332Z_8d8446c0d9/`.
- Raport wstępnej oceny: `artifacts/camera_pv_usability_review/20261206T211324660547Z_080ea2ad4c/report.md`.

Poszerzenie przeglądu: [konfiguracja](usability_expanded.json) odczytuje wszystkie
miejsca z XML tych samych obrazów. Uwzględniono 600 oznaczeń na 15 klatkach;
268 miało źródłową zajętość 0. Wybrano 120 do inspekcji, obejmujących 37 różnych
ID miejsc. Limit rozkładamy naprzemiennie między klatkami, z seedowanym tasowaniem
ID, aby nie ograniczać próby do najniższych numerów. Rozszerzenie nie korzysta
z dawnych dni testowych. Uruchom `usability prepare` z
`--config applications/camera_pv/usability_expanded.json`.

Wstępna ocena asystenta: 110 bez widocznej blokady, 10 nieznanych, 0 potwierdzonych
blokad. Dachy/przody sąsiednich aut i mała rozdzielczość utrudniają ocenę granic.
To nie są zatwierdzone etykiety uczące. Przygotowano **6 przykładów z opisami**,
żeby dalsza rozmowa dotyczyła konkretnych obrazów zamiast ręcznego oznaczania całej
próbki przez użytkownika:
`artifacts/camera_pv_usability_shortlist/20261206T213124007428Z_fc1ef3c098/examples.html`.
Pełny przegląd:
`artifacts/camera_pv_usability_review/20261206T213123595942Z_b724a2073e/report.md`.
`usability shortlist --pilot <pilot> --review <assistant-review.json> --ids <ids...>`
zapisuje taką oddzielną, niezmienną listę ze źródłami i ocenami roboczymi.

Porównanie wcześniejszych i późniejszych klatek: `usability_temporal.py` dobiera
najbliższe ujęcia przed/po, około ±30 minut oraz najbliższe zmiany zajętości miejsca
i sąsiadów z XML, w granicach tego samego dnia treningowego i ±180 minut.
Sąsiedztwo jest heurystyką odległości środków obszarów w pikselach.
Zachowuje rzeczywiste odstępy czasu, źródła i hashe; nie interpoluje i nie dopasowuje
ruchu kamery. [Konfiguracja](usability_temporal.json) ogranicza okno i liczbę sąsiadów.

```sh
python -m applications.camera_pv.usability_temporal --shortlist <shortlist-directory>
```

Przejrzano 39 wycinków / 34 różne klatki dla sześciu przykładów. W **4 z 5
wątpliwych przypadków** widać użycie miejsca przez auto przy nadal obecnym podejrzanym
sąsiedzie; dostawczak niebiesko-biały pozostaje nieznany. Szósty to przypadek kontrolny.
To wstępna ocena asystenta: użycie przez konkretne auto nie określa luzu ani wygody.
Nadal brak potwierdzonej fizycznej blokady; wcześniejszych etykiet nie zmieniono.
Odbiór tego przeglądu przed dalszym eksperymentem lub uczeniem.
Sekwencje: `artifacts/camera_pv_usability_sequences/20261206T215739158423Z_5dab52186b/sequences.html`.
Wnioski: `artifacts/camera_pv_usability_temporal_review/20261206T215828204367Z_3fbec2192e/report.md`.

## Położenie miejsc i ruch kamery — pilot CPU

Zakres pierwszej implementacji: `alignment.py` przechowuje cechy ORB obrazu
wzorcowego, dopasowuje je w jawnie zaznaczonym stałym otoczeniu i estymuje małą
transformację podobieństwa (przesunięcie, obrót, ograniczona skala) przez RANSAC.
Kontrola liczby/rozrzutu zgodnych punktów, błędu, zakresu ruchu i zgodności stałego
otoczenia odrzuca słabe dopasowanie. Macierz prowadzi od wzorca do nowego obrazu;
odwrotne próbkowanie przywraca wycinki CNN do współrzędnych wzorca. Miejsce bez
kompletu widocznych pikseli lub z odrzuconym dopasowaniem ma status nieznany.
Wersjonowana mapa wiąże obraz, XML, kontury i maskę stałego otoczenia hashami.

Pilot `alignment_pilot.py`: zamrożony [plan](alignment_plan.json) i
[progi](alignment_config.json), CPU z jednym wątkiem, 15 istniejących dni train.
Wzorzec z tego samego dnia około 30 minut przed ocenianą klatką; jeśli brak
wcześniejszej, sama klatka. Kontrolowane ruchy obrazu oraz duże ruchy, pusta klatka
i zasłonięcie stałego otoczenia. Porównanie konturów i zamrożonej FP32 CNN bez
korekcji, po korekcji i przy znanej transformacji; raport obejmuje pokrycie oraz
odmowy. To test rozwojowy na syntetycznym ruchu obrazu i źródłowych konturach XML,
nie walidacja fizycznego ruchu kamery/paralaksy ani niezależny test CNN. Bez strojenia
po wyniku: progi i źródła są zapisywane przed uruchomieniem w osobnym protokole.

Instalacja opcjonalnych zależności: `python -m pip install -e ".[camera,onnx]"`.
OpenCV jest importowane dopiero przy pracy z obrazami; rdzeń działa bez niego.

```sh
python -m applications.camera_pv.alignment_pilot freeze
python -m applications.camera_pv.alignment_pilot run --protocol <printed-protocol-directory>
```

Wynik z 2026-12-06: 15 par klatek z 15 dni train, wszystkie wzorce wcześniejsze.
Zaakceptowano **89/90 małych ruchów**, odrzucono **60/60 trudnych kontroli**.
Jedna odmowa przy obrocie 1,5° wynikała ze zbyt skupionych punktów dopasowania.
Średni błąd konturów na zaakceptowanych klatkach: **11,08 → 0,37 px**;
95. percentyl średnich błędów klatek: 0,72 px. Spełniono zamrożone kryteria pilota.

| CNN FP32 argmax — wspólne 445 wycinków | Accuracy | Zajęte błędnie wskazane jako wolne |
| --- | ---: | ---: |
| Bez sztucznego ruchu obrazu | 98,88% | 5 |
| Po ruchu, bez korekcji | 95,73% | 17 |
| Po ruchu, z oszacowaną korekcją | 98,20% | 8 |
| Po ruchu, ze znaną transformacją (porównanie offline) | 98,88% | 5 |

Pokrycie po korekcji: **445/450** oznaczonych wycinków, pozostałe nieznane.
To wielokrotnie przekształcone 75 wycinków rozwojowych, nie nowy test generalizacji
ani ocena wcześniej dobranego konserwatywnego progu. Dopasowanie przy zapisanych
cechach wzorca: mediana 109 ms, p95 158 ms dla zaakceptowanych małych ruchów,
jeden wątek OpenCV. Osobno mediana przygotowania wzorca 64 ms i pojedynczego
prostowania obrazu 51 ms. Są to czasy hosta CPU, bez gwarancji izolacji obciążenia;
nie obejmują całego węzła i nie określają zużycia energii. Warto uwzględnić koszt
dopasowania w późniejszym harmonogramie obserwacji.

Lokalny protokół: `artifacts/camera_pv_alignment_protocol/20261206T222906082750Z_75e879ad9a/protocol.json`.
Wyniki, surowe czasy, źródła/hashowane mapy i ilustracje:
`artifacts/camera_pv_alignment/20261206T222917928856Z_b4d3e86b1d/` (`report.md`, `report.json`, `examples.html`).
Pilot korekcji przyjęty; detektor opisano poniżej.

## Detekcja aut — pilot CPU

Po odbiorze dopasowania: jeden gotowy SSDLite320/MobileNetV3 Large z wagami
COCO_V1 z [torchvision 0.24](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html),
bez treningu i zmiany istniejącej CNN. `detector.py` ładuje lokalne, sprawdzone wagi
i liczy przecięcia ramek z wielokątami; `detector_pilot.py` zamraża źródła, kod i
[ustawienia](detector_plan.json), wykonuje próbę i zapisuje obrazy do inspekcji.
Sześć ustalonych przypadków to pięć pełnych klatek; wspólną klatkę liczymy raz.
Detektor otrzymuje cały obraz, a nie wycinek miejsca. Wewnętrzne wejście 320×320,
ramki wracają do współrzędnych oryginału. Uwzględniamy klasy car/bus/truck,
score ≥0,35, NMS 0,55; sygnał przecięcia od 5% powierzchni miejsca dla jednej ramki.
To jawna heurystyka inspekcyjna, bez interpretacji w centymetrach ani jako wolna
powierzchnia; brak wykrycia nie oznacza wolnego miejsca. Bez strojenia po wyniku.
Pomiar CPU: batch 1, jeden wątek, rozgrzewka poza pięcioma powtórzeniami, surowe
czasy oraz próbkowane RSS całego procesu z bibliotekami/modelami/danymi.
Przegląd wizualny opisze wykryte/pominięte auta i pozorne blokady; brak oznaczeń
detekcji i fizycznej blokady wyklucza mAP oraz miarodajną ocenę skuteczności blokad.
Energia pozostaje niedostępna. Po tym kroku odbiór przed symulatorem PV.

```sh
python -m pip install -e ".[cpu,reporting]"
python -m applications.camera_pv.detector_pilot fetch
python -m applications.camera_pv.detector_pilot freeze --weights <printed-weights-directory>
python -m applications.camera_pv.detector_pilot run --protocol <printed-protocol-directory>
```

Wynik 2026-12-06: **tylko jedna detekcja pojazdu na pięciu pełnych klatkach**.
Wstępna inspekcja asystenta: wykryty 1 z 5 interesujących sąsiednich pojazdów;
to opis tych przykładów, nie pomiar recall. Niebiesko-biały dostawczak otrzymał
klasę car i score 0,764; ramka zajmuje 30,83% pustego pola, którego fizyczna
dostępność nadal jest nieznana. Cztery inne widoczne auta są pominięte — nie da się
więc ocenić fałszywych alarmów w czterech przypadkach z zaobserwowanym użyciem miejsca.
Brak przecięcia w przykładzie kontrolnym nie dowodzi niezawodności reguły.

Koszt: 3 440 060 parametrów, wagi 14 069 355 B; mediana wywołania CPU **207 ms**,
p95 226 ms, próbkowane RSS całego procesu **352 MiB** (nie sama pamięć modelu).
Powtórzenia dały identyczne detekcje. Sprawdzenie oficjalnym konstruktorem COCO_V1
z tymi samymi lokalnymi wagami dało identyczną ramkę i score dla dostawczaka.
Ten wariant pełnego obrazu 320×320 z progiem 0,35 jest niewystarczający w pilocie;
nie przesądza to o innych skalach ani modelach. Progów nie zmieniano, CNN pozostaje
punktem odniesienia; bez dalszego treningu lub eksperymentu na tym etapie.

Lokalny protokół: `artifacts/camera_pv_detector_protocol/20261206T224949715313Z_381cf429a8/protocol.json`.
Ramki, obrazy, czasy i RSS: `artifacts/camera_pv_detector/20261206T225010156595Z_4e1cdc28a3/`
(`report.json`, `report.md`, `examples.html`). Wnioski wizualne:
`artifacts/camera_pv_detector_review/20261206T225242851169Z_e7d723a28e/report.md`.

Obecna CNN rozpoznaje zajętość **znanego wycinka**. Geometrię pobieramy z XML PKLot;
nie wykrywamy automatycznie miejsc. Dla docelowego węzła proponujemy:

1. Przy instalacji zaznaczyć miejsca, nadać im stałe ID i zapisać wielokąty,
   rozdzielczość oraz obraz wzorcowy w wersjonowanej konfiguracji kamery.
2. Dopasowywać aktualny obraz do wzorca na podstawie nieruchomego otoczenia,
   np. krawężników i budynków; auta nie powinny być punktami odniesienia.
   Mały ruch może obsłużyć dopasowanie geometryczne, bez drugiej sieci.
   [OpenCV opisuje dopasowanie ECC](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)
   i [warunki stosowania homografii](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html).
3. Przenosić wielokąty do aktualnego obrazu, sprawdzić jakość dopasowania
   i widoczność miejsc, następnie wycinać ROI i uruchamiać CNN.
   Przy niewiarygodnym dopasowaniu lub dużej zmianie widoku: **status nieznany**,
   zachować czas ostatniej poprawnej obserwacji i zgłosić potrzebę kalibracji.

Wymagana jest kontrola jakości dopasowania i jego kosztu, także po wybudzeniu.
Paralaksa, mała liczba stałych szczegółów i zmiany oświetlenia ograniczają metodę;
homografia nie naprawi dowolnej zmiany położenia kamery. Automatyczne odkrywanie
układu miejsc może później wspomagać konfigurację na bramce. Pilot sprawdza małe
ruchy w płaszczyźnie obrazu; obsługa fizycznego przemieszczenia, docelowa konfiguracja
instalacyjna i integracja z żywą kamerą pozostają przyszłym zakresem.

## Klasyfikator w budżecie parametrów

RGB 64×64 → Conv3×3(32, stride 2) → DW3×3/PW1×1(64) → DW3×3/PW1×1(128)
→ global average pooling → 2 logity. DW ma stride 2, `groups=in_channels`;
ReLU, biasy, bez batch normalization. **12 546 parametrów przy limicie 20 000**,
4,16 mln częściowych FLOPs (sploty/linear; MAC=2 FLOPs).

Wejście to bounding box miejsca z obszarem poza konturem zamalowanym na czarno,
letterbox bilinear, RGB /255, mean/std=0,5. Geometria pochodzi z XML, nie z etykiety
zajętości. Manifest przygotowania 3 wiąże tryb maski i pozwala sprawdzić piksele;
starsze manifesty 1/2 i wycinki bez maskowania pozostają czytelne.

[Plan](quality_plan.json), [trening](quality_train_config.json),
[dni rozwojowe](quality_selection.json) i [nowy test](quality_holdout.json)
zamrożono przed treningiem i oceną. Jeden model, seed 7, Adam, batch 128,
maksymalnie 30 epok, patience 6; jasność ±15% i odbicie poziome tylko w treningu.
Nie powiększamy architektury ani nie stroimy po wyniku testowym.

| Rola | Dni | Klatki | Wolne / zajęte / bez etykiety |
| --- | ---: | ---: | ---: |
| Uczenie wag | 18 | 2312 | 5447 / 6103 / 10 |
| Wybór checkpointu | 3 | 294 | 163 / 1307 / 0 |
| Dobór końcowego progu | 3 | 429 | 867 / 1278 / 0 |
| Test, 2013-03-22 i 2013-04-09 | 2 | 231 | 199 / 955 / 1 |

Wybór checkpointu: najwyższy recall wolnych miejsc przy ≤1% błędów wśród wskazań
„wolne”, recall ≥50% i ≥50 wskazaniach. Remis: niższy udział błędów, potem niższa
cross entropy. Gdy żadna epoka nie spełnia warunków, wybór według niższego loss
pozostaje diagnostyką, nie zaliczeniem celu. Końcowy próg wybieramy na **innych
trzech dniach**, z najwyższym recall; remis rozstrzyga niższy udział błędów, potem
niższy próg. Brak rozwiązania jest jawny, bez zastępowania go progiem 0,5.
Score softmax nie jest skalibrowanym prawdopodobieństwem błędu.

INT8: jedna próba statycznego QDQ, MinMax, wagi per-channel, Conv/Gemm/MatMul.
Skale dopasowujemy na 256 równomiernie wybranych wycinkach **train**, bez użycia
etykiet. To inne dane i inna rola niż dni doboru progu decyzji. Próg INT8 dopasowujemy
osobno. Profil ORT potwierdza wykonanie operatorów całkowitoliczbowych; ocena
używa wspólnych `RunRecord`/`ResultStore`, schemat 7, bez fikcyjnej energii.
Sprawdzamy spadek accuracy ≤1 p.p. oraz osobno ryzyko i recall przy dobranym progu.

Ocena porównuje dawny model z prostokątnymi wycinkami z nowym przetwarzaniem tych
samych klatek/miejsc. To łączna zmiana danych, ROI i wyboru checkpointu; nie
przypisujemy poprawy jednemu czynnikowi. FP32 i INT8 dostają identyczne wejścia.
Są to oddzielone całe dni, nie w pełni chronologiczny podział wszystkich ról.

## Odtwarzanie aktualnego protokołu

Polecenia uruchamiaj z katalogu repo. Wszystkie etapy zapisują nowe katalogi;
`<protocol>`, `<trained>` itd. zastępuj ścieżkami wypisanymi przez poprzednie kroki.

```sh
python -m applications.camera_pv.quality freeze
python -m applications.camera_pv.official_data extract --catalog data/pklot_official/catalog_UFPR05_v1.json --selection applications/camera_pv/quality_selection.json
python -m applications.camera_pv.pklot prepare --source-root <source> --selection applications/camera_pv/quality_selection.json --source-description "Official PKLot; quality protocol"
python -m applications.camera_pv.quality train --protocol <protocol> --prepared <data>
python -m applications.camera_pv.quality quantize --protocol <protocol> --trained <trained>
python -m applications.camera_pv.quality decide --protocol <protocol> --trained <trained>
python -m applications.camera_pv.quality decide --protocol <protocol> --trained <int8-trained>
```

Po zamrożeniu obu modeli i progów: ekstrakcja z `quality_holdout.json`, następnie
`quality prepare-fresh --protocol <protocol> --source <fresh-source>` zapisuje dwa
manifesty: `box.json` i `masked.json`. Uruchom `benchmark --trained <model>
--evaluation <manifest>` dla starego modelu (box), nowego FP32 i INT8 (masked).
Dla INT8 dodaj `--baseline <new-fp32-run>`. `quality assess --protocol <protocol>
--decisions <fp32-decision> <int8-decision> --runs <old-run> <fp32-run> <int8-run>`
wiąże dane, checkpointy, kalibrację, progi i wyniki testowe. Żaden testowy obraz nie
jest ładowany w uczeniu, wyborze checkpointu, skal INT8 ani progów.

## Wyniki aktualnego protokołu

Wybrano epokę 7, trening zakończył się po 13 epokach. Osobny dobór progu dał
0/867 błędnych wskazań i 100% recall na dniach kalibracji, dla obu precyzji.
Progi zamrożone przed przygotowaniem testu: FP32 **0,9952208772039475**,
INT8 **0,9946310577718889**. Wyniki na tych samych 1154 oznaczonych wycinkach:

| Metoda | Accuracy | Błędne „wolne” / wszystkie wskazania „wolne” | Recall wolnych |
| --- | ---: | ---: | ---: |
| Dawny model, box, argmax | 95,93% | 20/192 = 10,42% | 86,43% |
| Dawny model, box, dawny próg | 91,85% | 7/119 = 5,88% | 56,28% |
| Nowy FP32, maska, argmax | 99,83% | 2/201 = 1,00% | 100,00% |
| Nowy FP32, maska, nowy próg | 97,23% | 0/167 = 0% | 83,92% |
| Nowy INT8, maska, argmax | 99,83% | 2/201 = 1,00% | 100,00% |
| Nowy INT8, maska, nowy próg | 97,49% | 0/170 = 0% | 85,43% |

Cel empiryczny ≤1% przy recall ≥50% i ≥50 wskazaniach został spełniony na teście
przez oba nowe modele z zamrożonym progiem. INT8 nie obniżył accuracy przy argmax
(spadek 0 p.p. przy limicie 1 p.p.). Nie uruchamiano QAT ani kolejnych kandydatów.
To **dwa słoneczne dni jednej kamery**; 0 błędów nie jest gwarancją przyszłej
niezawodności. Dane rozwojowe zawierały też chmury/deszcz. Kontur każdego miejsca
był stały w danych rozwojowych i występował z obiema klasami.

| Koszt, batch 1 | FP32 | INT8 |
| --- | ---: | ---: |
| Parametry | 12 546 | 12 546 |
| Plik ONNX | 68 390 B | 43 097 B |
| Średni czas modelu CPU | 0,367 ms | 0,630 ms |
| Szczytowy RSS procesu | 68,6 MiB | 69,8 MiB |

INT8 zmniejsza plik, ale na tym CPU jest wolniejszy; nie wykazaliśmy oszczędności
energii ani przyspieszenia MCU. Zaobserwowano QLinearConv i QGemm, kwantyzując
12 224/12 224 kwalifikujących się wag; nie oznacza to INT8 każdego operatora.
Największy pojedynczy wynik warstwy FP32 to 131 072 B. Nie jest to szczyt buforów
MCU: brakuje współistniejących tensorów, scratch i runtime. RSS obejmuje cały proces.
Pomiar: osobne procesy, sekwencyjnie, jeden wątek, 10 rozgrzewek. Energia pozostaje
niedostępna; generowanie maski z pełnej klatki i narzut progu są poza pomiarem.

Ślady lokalne, ignorowane przez Git:

- Protokół: `artifacts/camera_pv_quality_protocol/20261206T151239615419Z_9b3406e093/`.
- Dane rozwojowe: `data/camera_pv/20261206T151249007676Z_29757f4db6/`.
- FP32: `artifacts/camera_pv/20261206T152817979451Z_fc36985da4/prepared.json`.
- INT8: `artifacts/camera_pv_quality_int8/20261206T153158618902Z_9ec7d01961/prepared.json`.
- Ocena: `artifacts/camera_pv_quality_evaluation/20261206T153440547968Z_0f50286edb/`.
- Raport i odsyłacze do progów/pomiarów:
  `results/camera_pv_quality/20261206T154010162985Z_bfa128e248/report.md`.

Wcześniejsze wyniki rozwojowe, na innych dniach: mała CNN miała 97,64% accuracy,
a porównanie dwóch szerokości na kolejnych trzech dniach dało 94,92% / 95,59%.
Próg szerszej CNN ograniczył udział błędnych „wolne” do 3,40%, przy recall 77,57%:
`results/camera_pv_improvement/20261206T143711396383Z_f7405275ff/report.md`.
Te poznane dni nie są nowym testem i procentów nie porównujemy bezpośrednio.

## Oficjalne dane do pierwszego modelu

Z katalogu repo, z zainstalowanym projektem i opcjonalnym Pillow
(wersja w [zestawie CPU](../../docs/cpu_reference.md)):

```sh
python -m applications.camera_pv.official_data fetch
python -m applications.camera_pv.official_data catalog --camera UFPR05
python -m applications.camera_pv.official_data extract --catalog data/pklot_official/catalog_UFPR05_v1.json --selection applications/camera_pv/official_selection.json
python -m applications.camera_pv.pklot prepare --source-root <printed-source-path> --selection applications/camera_pv/official_selection.json --source-description "Official PKLot; UFPR05; 15 days; slots 1-5; original JPEG/XML"
python -m applications.camera_pv.pklot verify --prepared <printed-prepared-path>
```

Pobieranie zapisuje pełne [oficjalne archiwum](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/)
w `data/pklot_official/` (4 898 276 304 B, około 4,9 GB / 4,6 GiB). Wznawia
niekompletny cache tylko przy zgodnej tożsamości HTTP i poprawnym żądaniu zakresu.
Ukończony cache jest sprawdzany po SHA-256. Hash jest zaobserwowany lokalnie;
nie udajemy niezależnej sumy kontrolnej opublikowanej przez autorów.

Katalog archiwum zapisuje pary zdjęcie/XML, pogodę oraz anomalie nazw/daty.
Wyłączono dzień 2013-04-16, umieszczony w błędnym katalogu `2013-14-16`.
[Wybór oficjalny](official_selection.json) obejmuje 15 równomiernie rozłożonych
dat spośród spójnych dni UFPR05, następnie chronologicznie 9/3/3 dni.
`plan_selection` korzysta wyłącznie z dat/liczby klatek, bez odczytu etykiet.
Limit 154 zachowuje wszystkie dostępne klatki wybranych dni. Pięć miejsc ma stałe kontury.

| Podział | Zdjęcia | Wolne | Zajęte | Brak etykiety |
| --- | ---: | ---: | ---: | ---: |
| Train, 9 dni | 1194 | 3092 | 2872 | 6 |
| Validation, 3 dni | 294 | 163 | 1307 | 0 |
| Test, 3 dni | 416 | 438 | 1636 | 6 |

Razem 1904 zdjęcia i 9520 wycinków, z czego 9508 z etykietą. Oryginały z XML
zajmują około 535 MB; cache archiwum i wycinki są dodatkowe. Wybrane klatki:
1372 Sunny, 449 Cloudy, 83 Rainy. Walidacja nie zawiera deszczu; klasy w późniejszych
dniach są nierówne. Ocena modelu musi uwzględniać klasy i warunki, nie samą accuracy.

Przygotowanie z 2026-12-06: wszystkie 9520 wycinków sprawdzone względem źródeł,
XML i pikseli; źródła z metadanymi oraz przygotowany podzbiór razem około 764 MB,
oprócz cache archiwum. Manifest lokalny:
`data/camera_pv/20261206T022532069252Z_c97697433d/manifest.json`.

`unlabeled_policy: preserve` zachowuje brakujące oznaczenia jako `occupied: null`
z `occupancy_unavailable_reason`; 12 takich wycinków z 8 klatek pozostaje dostępnych,
ale należy je wyłączyć z uczenia nadzorowanego i metryk wymagających etykiety.
Domyślna polityka `error` nadal odrzuca brak etykiety. Niepoprawna wartość obecnego
atrybutu zawsze jest błędem. Manifest przygotowania ma schemat 2; starszy schemat 1 jest czytelny.

Importer działa też na lokalnym oryginalnym PKLot: `--source-root` wskazuje katalog
z podkatalogami `UFPR04`, `UFPR05` lub `PUCPR`, ze zdjęciem i XML o wspólnej nazwie.
[Konfiguracja](official_selection.json) jawnie przypisuje dni do train/validation/test,
miejsca oraz limit najwcześniejszych zdjęć na dzień. Nie losujemy pojedynczych klatek.

Każde przygotowanie tworzy nowy katalog `data/camera_pv/<id>/` (dla prywatnych
źródeł: `private/data/camera_pv/<id>/`). Zawiera wycinki PNG i `manifest.json`:
czas lokalny źródła bez założonej strefy, miejsce, etykietę lub jawny brak, kontur, zakres
wycięcia, hashe zdjęcia/XML/wycinka oraz Git i wersje. Wycinamy prostokąt obejmujący
kontur, bez obrotu i skalowania; może zawierać otoczenie miejsca. To przygotowanie
danych, nie pomiar inferencji ani `RunRecord`. `complete.json` powstaje po weryfikacji
źródeł, etykiet/geometrii i pikseli wycinków. Błędne przygotowania pozostają niekompletne.

`source.json` zachowuje tożsamość archiwum, konfigurację ekstrakcji, pochodzenie
i hashe niezmienionych bajtów JPEG/XML. Obrazy oraz cache pozostają ignorowane przez Git.
Testy bez sieci: `python -m pytest applications/camera_pv/tests -q`.

## Mała próbka techniczna

`python -m applications.camera_pv.fetch_sample` pobiera około 20 MB z
[przypiętego wyciągu innego repo](https://github.com/zincalex/POLO-CV/tree/1334d00b961423102f49e981065a57052b27e397/ParkingLot_dataset).
Z [sample_selection.json](sample_selection.json) daje 15 klatek / 45 wycinków;
służy sprawdzeniu importera. [Źródła](sample_sources.json) przypinają Git blob hashes.
Wyciąg zawiera konwersje PNG; zgodność z archiwum nie jest niezależnie potwierdzona.

## Proponowany przebieg

```text
zdjęcia jednej kamery + obszary miejsc + znaczniki czasu
  -> odtwarzanie chronologiczne -> harmonogram obserwacji -> klasyfikator
  -> statusy miejsc z czasem ostatniej obserwacji -> ocena użyteczności
                                + model baterii/PV i kosztów całego węzła
```

Polityka dostaje obraz dopiero przy obserwacji. Prawdziwe etykiety są dostępne
wyłącznie do treningu lub oceny, zgodnie z podziałem danych. Brak nowej obserwacji
oznacza starzenie informacji; brak łączności nie może wyglądać jak świeży status.

## Etapy i odbiór

1. **Dane i stały punkt odniesienia na CPU.** Mały podzbiór
   [PKLot](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/), jedna
   kamera, kilka miejsc. Import oznaczeń, wycinanie miejsc i chronologiczny manifest
   ze źródłami/hashami. Podział całymi dniami; trening małego klasyfikatora osobno
   od pomiarów. Odbiór: odtwarzalna ocena na osobnych dniach, macierz pomyłek,
   błędne wskazania „wolne”, czasy CPU i zapis pochodzenia danych/modelu.
   Importer, podzbiory i porównanie dwóch szerokości CNN z progiem są gotowe do odbioru.
2. **Symulacja energii i pracy w czasie.** Jawne parametry akumulatora, profil PV,
   straty i koszty wybudzenia, zdjęcia, inferencji, radia oraz snu. Stały harmonogram
   jako punkt odniesienia. Odbiór: sprawdzony bilans energii, ślad baterii, przestoje
   i aktualność statusów; wszystkie wartości energetyczne oznaczone jako estymowane.
3. **Adaptacja.** Porównanie kilku stałych harmonogramów, prostej reguły baterii
   i proponowanej polityki. Odbiór: porównanie przy wspólnych ograniczeniach błędów
   i aktualności; wyniki na oddzielonych dniach/scenariuszach i powtórzenia z seedami.

Po każdym etapie przegląd przed kolejnym. Na początek rzeczywiste obrazy;
losowanie przyjazdów i czasów postoju może później dać osobne, jawnie syntetyczne
scenariusze. Generowanie obrazów pojazdów nie jest potrzebne do pierwszego etapu.

## Ograniczenia i sprzęt

PKLot ma odstępy około 5 minut: nie wyznaczymy z niego sekundowych opóźnień
wykrycia zmian. Odstępy i brakujące dni pozostają rzeczywiste; nie interpolujemy
etykiet ani nie zakładamy niezmiennej zajętości przez przerwy. Czas przyjazdu między
zdjęciami pozostaje nieznany. Noc i zimę
trzeba ocenić na odpowiednich danych; model PV dla innej lokalizacji jest osobnym
scenariuszem, nie pomiarem warunków z fotografii.

Obecne narzędzia CPU, kompresji i raportowania są zapleczem. Symulator stałego
harmonogramu i porównanie reguły SOC są zaimplementowane; sterowanie działającym
węzłem pozostaje przyszłym zakresem. Firmware MCU, radio,
bramka i pomiary energii na urządzeniu to późniejszy zakres sprzętowy.
Zasady zapisu i granice rdzenia: [indeks aplikacji](../README.md).
