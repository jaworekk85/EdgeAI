# Wstępny budżet sprzętu i modelu — 2026-12-07

Status: bez zakupów; model i ograniczony wspólny test kamery/obrazu/Wi-Fi/JPEG
sprawdzone w emulatorze, fizyczny moduł pozostaje do weryfikacji.
Treningi opisuje [README](README.md#plan-rozwoju);
poniższe budżety sprzętu i energii pozostają estymacjami.

**Alternatywa2026-12-11 — segmentacja aut:** osobny pilot YOLO11n-seg na CPU,
nie objęty poniższymi testami emulatora klasyfikatora.2 876 848 parametrów;
hipotetyczne INT8 z biasINT32:2 903 176B; wszystkie parametryINT16:5 753 696B.
Największy pojedynczy tensor409 600 elementów nie określa szczytu RAM ani wsparcia
kwantyzacji.28 wycinków320×320 kosztuje nominalnie33,36mld MAC samych konwolucji/
warstw liniowych na zdjęcie. Brak wersji INT8, weryfikacji operatorów, pełnej pamięci
i pomiaru energii — nie potwierdzamy dopasowania tej sieci do ESP32-S3 ani autonomii PV.
[Wyniki i ograniczenia](../../artifacts/camera_pv_segmentation_review/20261211T162251227607Z_a16fba89da/report.md).
Przed douczaniem proponujemy etap oceny INT8 i budżetu całego cyklu: kamera,
wszystkie wycinki, łączenie, radio oraz sen. Dotychczasowy klasyfikator zachowany.

**Integracja 2026-12-09:** [test](esp32_system_plan.json) pobrał dwie klatki 640×360
z wirtualnej OV2640, przygotował wejścia na MCU, wykonał model i przesłał wyniki
oraz JPEG-y do lokalnego serwera przez emulowane Wi-Fi. Oba wejścia i wyniki
identyczne z CPU; odebrano zdjęcia 23 341 i 48 476 B, także po wymuszonym ponowieniu.
PSRAM: szczyt **2 959 148 B (2,82 MiB)**, minimalnie wolne **5 429 460 B (5,18 MiB)**.
Wewnętrzna sterta: szczyt **235 268 B**, minimalnie wolne **77 119 B**; obraz programu
**3 964 640 B**. Te dane zastępują wcześniejszy budżet samego modelu dla tego
ograniczonego programu. Nie obejmują TLS, trwałego bufora na brak sieci, korekcji
ruchu, usypiania/PV ani fizycznej OV3660/pinów/zasięgu. Brak sprzętowego czasu i energii.
Raport: `artifacts/camera_pv_esp32_system/20261209T210227011099Z_3c0ebcae4c/report.md`.

**Kontynuacja 2026-12-10:** kolejka zajmuje osobną partycję flash 3 MiB, aplikacja
ma limit około 5 MiB. Test sześciu zdjęć i późniejsze **200 cykli** z restartami,
ponowieniami i niedostępnym serwerem przeszły po naprawie odzyskiwania miejsca we flash:
szczyt PSRAM **2 959 008 B**, minimalnie wolne **5 429 600 B**; wewnętrzna sterta
minimalnie wolna **74 599 B**. Po cyklach wahania wolnej sterty wewnętrznej 136 B,
PSRAM 0 B; brak narastającego zużycia w tej próbie. Bufor ograniczony do 16 rekordów / 2 MiB, bez
nadpisywania oczekujących; nie sprawdzono jeszcze fizycznej trwałości flash.
Pełna ocena obróbki z urządzenia daje 98,80% trafności, 0,47% błędnych „wolne”
i 95,61% wykrywania wolnych — wartości słabsze od wcześniejszej obróbki treningowej.
[Wyniki i ograniczenia](README.md#plan-rozwoju).

**Obraz 1280×720 — porównanie CPU 2026-12-10:** większa klatka i łagodniejsze
skalowanie poprawiają wynik na ponownie użytym TEST (99,65% trafności, 0,23%
błędnych „wolne”, 98,87% wykrywania wolnych). Wybór na VAL zachował jednak wariant
dotychczasowy. Późniejsze potwierdzenie na 2400 miejscach z niewykorzystanych dni
daje 0,51% błędnych „wolne” dla 1280 wobec 1,02% dla 640; przy zachmurzeniu oba
pozostają na 1,20%, bez akceptacji do wdrożenia.

**Natywne odtwarzanie 1280×720 w emulatorze:** bufor DMA, skalowanie, model,
JPEG i Wi-Fi/HTTP: szczyt PSRAM **4 704 280 B (4,49 MiB)**, minimalnie wolne
**3 684 328 B (3,51 MiB)**. Wewnętrzna sterta 8-bit: minimalnie wolne **94 871 B**,
najmniejszy zaobserwowany największy blok **31 744 B**.16 prób zgodnych z CPU;
JPEG-y **75 059 / 147 985 B**, ponowienie po HTTP503 bez zmiany bajtów.
Fizyczne pobranie obrazu zastąpiono kopiowaniem dwóch klatek z flash: ograniczenie
wirtualnego sensora to 1 MiB. Program testowy **7 588 208 B** zawiera **3 686 400 B**
takich klatek i korzysta z większej partycji aplikacji, bez partycji trwałej kolejki.
Układ flash dla docelowego programu 1280 z kolejką, obsługa sensora, TLS oraz
fizyczna pamięć/czas/energia pozostają do sprawdzenia. Wynik nie zastępuje testu płytki.
[Zakres i pełne wyniki](README.md#plan-rozwoju).

**Kontrola emulatora 2026-12-09 — rozbieżność wyjaśniona:** program dla ESP32-S3
uruchomiono w ESP-EMU1.4.0, z 8 MiB flash i 8 MiB PSRAM. Przyczyną był sposób
zaokrąglania części stałych w symulacji CPU. [Poprawka](esp32_reference.py) dotyczy
obliczeń referencyjnych, bez zmiany wag, zakresów ani progu. Wszystkie **32/32 pary
liczb wyjściowych są teraz identyczne**, decyzje zgodne; wbudowany test też przechodzi.
W pliku modelu zmieniono tylko dwa bajty oczekiwanego wyniku tego testu.
Ponowny przegląd CPU całego TEST6017 zachował wszystkie decyzje i wcześniejsze metryki;
zgodność natywnego programu sprawdzono na 32 wejściach VAL, nie na całym TEST.
Model i runtime: szczyt PSRAM **2 239 148 B (2,14 MiB)**, minimalny zapas **6 149 460 B
(5,86 MiB)**. Szczyt zajętości wewnętrznej pamięci sterty 144 364 B, minimum wolne
227 679 B; to statystyki emulatora, nie pomiar całej pamięci fizycznej kamerki.
Obraz poprawionego programu samego modelu 4 979 584 B zawiera także 1 769 472 B wejść testowych. Kamera,
wycinanie/normalizacja obrazu, korekcja i radio nie wchodzą w ten program.
Raport: `artifacts/camera_pv_esp32_numeric_review/20261209T195311984803Z_ce196e1175/report.md`.
Brak pomiaru sprzętowego pamięci, czasu i energii. [Plan diagnozy](esp32_numeric_plan.json).

**Najnowsza kontrola 2026-12-09:** [pełne INT16 po douczaniu](esp32_int16_qat_plan.json):
plik **2 075 232 B**, wszystkie 53 macierze wag INT16 potwierdzone odczytem pliku.
Na tych samych 6017 wycinkach dokładność **99,52%** wobec 99,14% przed douczaniem
i 99,48% wcześniejszego źródła CPU. Próg dobrany osobno na CAL daje **0,34%**
błędnych „wolne” i wykrywalność **98,31%**; w deszczu **0,69%**. Wszystkie trzy
grupy pogody spełniają cel ≤1% na tym ponownie użytym zbiorze. Wagi i stałe mieszczą
się w ustalonych zakresach; zapis 53 zestawów stałych zweryfikowano niezależnie.
To kandydat do kontroli sprzętowej, bez zatwierdzenia do wdrożenia. Symulacja korzysta
z dokładniejszego trybu INT16 producenta; nie dowodzi zgodności wyników z płytką.
Rozmiar pliku nie jest zużyciem RAM całego potoku. Późniejszą kompilację i emulację
opisano powyżej; pamięć, czas i energia fizycznego urządzenia pozostają niesprawdzone.
Raport: `artifacts/camera_pv_esp32_int16_qat_review/20261209T122106885019Z_38dfb126eb/report.md`.

Co to oznacza dla płytki: znalezione wcześniej obcinanie stałych naprawiono i
sprawdzono w rzeczywistym pliku modelu. Plik ma już format ESP-DL dla ESP32-S3;
nie oznacza to jeszcze uruchomienia programu na urządzeniu. Program już zbudowano
i sprawdzono w emulatorze powyżej; pozostała kontrola pamięci całego
potoku. Dopiero pomiar na płytce określi rzeczywisty czas i energię.
Douczanie INT16 zachowuje ten sam format; nie wymaga kolejnej zamiany FP32 na INT16.
[Tryb INT16 producenta](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html).

**Wcześniejsza kontrola 2026-12-09:** [poprawiono zakres biasów](esp32_bias_repair_plan.json),
zachowując układ 6 konwolucji INT16 / 47 pozostałych operacji z wagami INT8.
Odczyt gotowego pliku potwierdza prawidłowe wartości wszystkich 16 wcześniej obcinanych
liczb. Jakość po trzech krótkich rundach uczenia pozostaje niewystarczająca:
**61,99%** na tych samych 6017 wycinkach, wobec 72,01% poprzedniej próby i 99,48%
oryginału. Brak dopuszczalnego progu CAL; ta wersja odrzucona. To nie potwierdza
niewystarczalności układu ani samego INT16. Późniejszy test całej sieci INT16 opisano
powyżej. Plik 1 102 960 B nie jest
dowodem zmieszczenia całego potoku na płytce. Nadal brak firmware i pomiaru energii.
Raport: `artifacts/camera_pv_esp32_bias_review/20261209T110717769812Z_f669a5f8d0/report.md`.

**Aktualizacja 2026-12-09:** powstał [natywny wariant INT8/INT16](esp32_native_plan.json)
dla ESP32-S3: 1 102 960 B, 6 konwolucji INT16 / 47 pozostałych operacji z wagami INT8.
Jakość jest jednak niewystarczająca: po trzech krótkich rundach douczania 72,01%
dokładności na tych samych 6017 wycinkach, wobec 99,48% oryginału; brak
dopuszczalnego progu kalibracyjnego. Zakup XIAO nadal nie jest uzasadniony tą wersją.
W jednej warstwie obcinanych jest 16 stałych z zakresu −1,138…1,359 do około
±0,000977; poprawkę zakresów sprawdzono w najnowszej kontroli powyżej, bez
przesądzania o niewystarczalności INT16 lub układu. Ta próba zmieniła także skale części INT8.
Brak firmware, potwierdzenia RAM i energii.
Raport: `artifacts/camera_pv_esp32_native_review/20261209T102339068592Z_c8d45bc3bc/report.md`.

**Kontrola 2026-12-08:** obecny lokalnie douczony MobileNet (ONNX 1 171 937 B)
nie przeszedł bezpośredniego przeniesienia przez ESP-PPQ 1.3.12 do ESP-DL.
Graf 412 operacji odczytano, lecz tracing CPU i próbny eksport bez nowej kwantyzacji
zatrzymują się na `classifier.bias_DequantizeLinear`. Sześć konwolucji FP32 nie ma
też kerneli float w [ESP-DL](https://github.com/espressif/esp-dl/blob/master/operator_support_state.md).
S3 wymaga kwantyzacji per-tensor, symetrycznej, ze skalami będącymi potęgami 2;
nasz graf ma 184 skale niebędące potęgami 2, 94 wektorowe i 89 niezerowych punktów zerowych.
[Wymagania narzędzia](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html).
INT8/INT16 dla ESP-DL oznaczałoby nowy wariant liczbowy i ponowny test jakości.
Zatem **nie potwierdzamy uruchomienia tego modelu na XIAO ESP32-S3 Sense**.
Nie budowano firmware: brak zgodnego artefaktu oraz lokalnego ESP-IDF/kompilatora.
Narzędzie i zależności pozostają w oddzielnym katalogu `artifacts`, główne środowisko
i źródłowy model niezmienione. [Powtarzalny skrypt](esp32_compatibility.py).
Raport/log: `artifacts/camera_pv_esp32_compatibility/20261208T215909571983Z_c36d422409/`.
Statyczny szacunek buforów surowego grafu bez fuzji: 4 121 256 B; stałe: 1 070 572 B.
To nie alokacja na MCU, górna granica ani dowód zmieszczenia w PSRAM; brak scratch,
runtime, korekcji obrazu i radia. Klatka 720p dodaje 1 843 200 B RGB565 lub 2 764 800 B RGB888.
Późniejsze próby natywnego zapisu INT8/INT16 i pełnego INT16 opisano powyżej.

Wybrany po treningach MobileNet ma 928 162 parametry i ONNX FP32 3 982 828 B.
Dla RGB96 szacunek INT8 to 948 944 B wag/biasów i 82 944 B żywych tensorów
(bez scratch, runtime i przetwarzania obrazu). Sam model wygląda na mieszczący się
w omawianym ESP32-S3 z 8 MB PSRAM / 8 MB flash, ale nie ma jeszcze skompilowanego
artefaktu MCU. Jedna klatka 1280×720 zajmuje 2 764 800 B RGB888 lub 1 843 200 B
RGB565. CPU-owego OpenCV/ORB nie przeniesiono: cały potok wymaga osobnego budżetu
buforów, portu korekcji i pomiaru na płytce. Wyniki ruchu obrazu i symulacji PV są
w [README](README.md#plan-rozwoju); nie potwierdzają rzeczywistego poboru energii.
Próba CPU z 2026-12-08 daje ONNX 8-bit 1 175 412 B (z metadanymi i pozostałymi
operatorami FP32), ale odrzucono ją za duży spadek jakości. Nie jest to gotowy model
MCU ani zamiennik FP32; mniejszy plik nie potwierdza oszczędności energii.
Kontynuacja QAT odzyskała część jakości przy tym samym rozmiarze pliku, ale nadal
nie spełnia kryterium błędnych „wolne”; średnio CPU 5,041 ms wobec FP32 1,550 ms.
Szczegóły w [README](README.md#plan-rozwoju). Skale i operatory pozostały z PTQ;
nie potwierdzono kompilacji, pamięci roboczej ani poboru energii na MCU.
Kolejny wariant chroni 2240 wag w początkowych Conv jako FP32, pozostawiając
910 920 wag INT8; ONNX 1 171 937 B. Poprawia część widoków, ale nadal nie spełnia
progu błędnych „wolne”. To artefakt CPU; zgodność takiego początku z runtime MCU
i jego rzeczywisty koszt pamięci/energii pozostają niesprawdzone.
Trzy epoki QAT tego wariantu poprawiły jakość i dały dopuszczalny próg dla
CNR/UFPR, ale test PUCPR nadal nie przechodzi. Rozmiar ONNX i część FP32 pozostały
takie same; trening na CPU z limitem dwóch wątków nie przydzielał pamięci CUDA.
Nie jest to dowód zapotrzebowania pamięci ani energii docelowej kamerki.
Zakładamy kilka znanych ROI, analizowanych kolejno, zdjęcie co 1–5 minut i wysyłkę
statusów. Całodobowa obserwacja, LTE w każdym węźle i strumieniowanie obrazu
wymagają innego budżetu. Podane zakresy modeli są oceną projektową, nie limitami
producentów ani wynikiem pomiarów naszego kodu na urządzeniach.

| Kandydat | Potwierdzone zasoby | Proponowany budżet modelu INT8 | Ocena |
| --- | --- | --- | --- |
| ESP32-S3, np. XIAO Sense | 8 MB PSRAM, 8 MB flash, kamera, Wi-Fi/BLE | Na start 0,1–0,5 mln parametrów; większy MobileNet rzędu kilku mln możliwy zależnie od pamięci i grafu | Najprostszy tani prototyp; koszt wielu ROI i obróbki obrazu wymaga pomiaru. |
| Grove Vision AI V2, HX6538 + Ethos-U55 | 2 MB SRAM + 512 KB TCM, 16 MB flash, osobna kamera CSI i radio/host | 0,5–3 mln; wyżej tylko po sprawdzeniu kompilacji, pamięci i energii | Ciekawy kandydat na wydajniejszy węzeł; uruchomienie własnego potoku z ROI/korekcją wymaga pracy. |
| STM32N657, np. STM32N6570-DK | 4,2 MB SRAM, NPU do 600 GOPS; DK dodaje 32 MB PSRAM | 1–10 mln z odpowiednią pamięcią zewnętrzną; większe grafy możliwe, nie są celem małego PV | Duży zapas, lecz DK jest kosztowną płytą laboratoryjną z peryferiami. Potrzebne osobne radio. |

Nie istnieje jeden maksymalny rozmiar modelu dla układu: decydują również MAC,
rozdzielczość, aktywacje, bufory obrazu, dostęp do pamięci i obsługa operatorów.
Większa liczba parametrów nie gwarantuje lepszej jakości ani większego kosztu
każdej inferencji. Maksimum pamięciowe nie jest maksimum sensownym energetycznie.

Punkt odniesienia: [benchmark Espressif](https://github.com/espressif/esp-dl/blob/master/models/imagenet_cls/README.md)
podaje MobileNetV2 INT8 przy 224×224 na ESP32-S3: 437,9 ms jednym rdzeniem,
389,7 ms dwoma, bez kosztu zdjęcia i radia. To nie czas naszej CNN. Pięć kolejnych
takich inferencji oznacza około 1,95 s samego modelu w konfiguracji dwurdzeniowej.
[Zoo ST](https://github.com/STMicroelectronics/stm32ai-modelzoo-services)
obejmuje na N6 także duże klasyfikatory; dostępność przykładu nie stanowi oceny
energetycznej naszej aplikacji.

## Nasza CNN i kompresja

Obecna CNN ma 12 546 parametrów. Obliczenie z kształtów warstw w `model.py`
daje 2 044 160 MAC na ROI RGB64, bez aktywacji/poolingu/preprocessingu.
Kontrola kształtów rzeczywistym przejściem CPU (bez danych parkingowych/treningu)
potwierdza 12 224 wagi i 322 biasy. Przy wagach INT8 i biasach INT32 to 13 512 B,
czyli 13,2 KiB; skale, wyrównanie i kontener dochodzą osobno. FP32: 50 184 B.

Dla porównania, hipotetyczne poszerzenie tych samych trzech etapów:

| Kanały | Parametry | MAC / RGB64 | MAC / RGB96 |
| --- | ---: | ---: | ---: |
| 32/64/128 — obecne | 12 546 | 2,04 mln | 4,60 mln |
| 64/128/256 | 45 570 | 6,19 mln | 13,92 mln |
| 96/192/384 | 99 074 | 12,42 mln | 27,95 mln |
| 128/256/512 | 173 058 | 20,76 mln | 46,71 mln |

To wyłącznie statyczna arytmetyka, bez implementacji/uczenia nowych wariantów.
Samo poszerzanie nie zwiększa pola widzenia cechy; warto rozważyć też głębokość
i redukcję rozdzielczości odpowiednią do obiektu. Proponowany kolejny budżet:
**100–300 tys. parametrów, INT8, wejście 64–96 px, orientacyjnie do 10–30 mln MAC
na ROI**. Projekt musi spełnić oba ograniczenia, nie tylko liczbę parametrów.

- INT8 wag i aktywacji jest punktem wyjścia; spadek jakości w trudnych grupach
  sprawdzamy po eksporcie. Wynik wcześniejszego INT8 nie przenosi się automatycznie
  na nowy model i runtime MCU.
- Przy 300 tys. parametrów same wagi zajmują około 0,3 MB INT8 vs 1,2 MB FP32.
  RAM na aktywacje i obrazy dochodzi osobno; ROI przetwarzamy sekwencyjnie,
  ponownie używając buforów i jednej kopii wag.
- Pruning kanałów/bloków może fizycznie zmniejszyć model i obliczenia. Maski
  zerowych wag przy zachowaniu gęstych tensorów nie dają automatycznie oszczędności.
  Nie zakładamy z góry procentu możliwej redukcji bez straty jakości.
- INT4 wymaga wsparcia operatorów/toolchainu i osobnej oceny. N6 obsługuje wybrane
  formaty w4a8; nie oznacza to dwukrotnego wzrostu szybkości całej aplikacji.
  [Ograniczenia Neural-ART](https://stm32ai-cs.st.com/assets/embedded-docs/stneuralart_operator_support.html).

Bufor 1280×720 to 2,76 MB RGB888 albo 1,84 MB RGB565. To znacznie więcej niż wagi
obecnej CNN. Obecna korekcja ORB/OpenCV jest pilotem CPU: nie mamy jej portu MCU.
Trzeba ocenić mniejsze obrazy referencyjne, koszt korekcji i zgodność ROI/masek.
ONNX Runtime na PC nie jest gotowym firmware; potrzebne eksport/kwantyzacja
docelowego runtime, kontrola operatorów i porównanie jego wyników.

Pamięć tensorów przy batch 1, INT8 i kolejnych ROI, bez narzutu runtime:

| Składnik | Obecna CNN, RGB64 | Hipotetyczne 96/192/384, RGB96 |
| --- | ---: | ---: |
| Parametry | 12 546 | 99 074 |
| Wagi INT8 + biasy INT32 | 13 512 B | 101 960 B |
| Wejście | 12 KiB | 27 KiB |
| Największa aktywacja warstwy | 32 KiB | 216 KiB |
| Największa para wejście + wyjście | 44 KiB | 270 KiB |
| Wszystkie wejście/wyjścia bez recyklingu, bez osobnych ReLU | 80,1 KiB | 486,4 KiB |

Para to analityczny punkt odniesienia przy fuzji/in-place ReLU i recyklingu
buforów, nie gotowa wielkość areny alokatora. Scratch kerneli (np. im2col),
akumulatory INT32, wyrównanie, metadane grafu, RTOS, stosy, sterownik kamery,
JPEG i Wi-Fi mogą istotnie zwiększyć zużycie. Ich dokładna wielkość zależy od
kompilatora/runtime i ustawień. Wagi mogą być czytane z flash lub kopiowane do RAM.

Cel do weryfikacji dla zoptymalizowanego MCU: jedna klatka RGB565 720p (1,76 MiB),
małe obrazy odniesienia/bieżący i maski dla korekcji, wycinanie/transformacja tylko
aktualnego ROI oraz jedna współdzielona arena CNN. Wstępna rezerwa całego potoku:
**3–6 MiB RAM** dla małego modelu, z limitem JPEG i zapasem na runtime/radio.
To budżet projektowy, nie wynik kompilacji ani dowód zmieszczenia się w PSRAM;
osobno trzeba spełnić limit szybkiej wewnętrznej SRAM i wymagania DMA.
Obecny CPU aligner sam przechowuje referencyjny RGB/gray/maskę i bieżący RGB/gray:
8 294 400 B przy 720p, przed piramidą ORB, deskryptorami, warpami i roboczymi
wektorami float64. Bez zmiany zarządzania obrazem ten potok nie mieści się na S3.
Zmniejszenie obrazu korekcji i bezpośrednia transformacja ROI wymagają osobnej
weryfikacji jakości; nie są tu zaimplementowane.

## Energia, PV i łączność

Jedna klatka/minutę znosi potrzebę dużego FPS, lecz czas aktywności nadal wpływa
na energię i opóźnienie statusu. Dla tej samej mocy 0,6 W obróbka 1 s kosztuje
0,6 J, a 10 s — 6 J. Porównujemy całkę mocy z całego cyklu, nie sam czas ani TOPS.
Szybszy akcelerator może oszczędzić energię mimo większej mocy chwilowej, ale jego
rozruch i pobór podczas snu również trzeba uwzględnić.

Przykład analityczny całego węzła: 0,6 W przez 5 s i 5 mW w pozostałym czasie.
Przy cyklu co 300 s wychodzi 0,358 Wh/dobę; co 60 s — 1,310 Wh/dobę na wejściu
węzła. To scenariusz, nie pomiar sprzętu; straty zasilania i ładowania dochodzą.

[Tabela Seeed](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/)
podaje dla Sense z nakładką deep sleep 3 mA przy 3,8 V: 11,4 mW, czyli 0,274 Wh/dobę
samego stałego czuwania. Przy powyższym aktywnym cyklu całkowite oszacowanie rośnie
do 0,509 Wh/dobę. Nie wolno użyć reklamowego prądu gołej płytki jako poboru całej
kamerki. Wersja kamery/płytki i sterowanie jej zasilaniem wymagają weryfikacji.
Niski pobór węzła wymaga kontroli zasilania kamery, pamięci i radia; samo usypianie
CPU może nie wystarczyć. Trzeba uwzględnić rozruch i ustalenie ekspozycji.

Dotychczasowy scenariusz repo: 2 J/cykl co 5 min + 5 mW snu daje około 0,28 Wh/dobę.
Kraków/PVGIS 2023 z 1 Wp i baterią 3 Wh przeszedł ten rok w modelu bazowym, lecz
przy podwojeniu wszystkich kosztów miał 45,04 h wyłączeń. Nie jest to gwarancja
zimowej autonomii ani uzasadnienie doboru panelu dla nowej płytki.
Źródło: wcześniejsze raporty `camera_pv_profile` i `camera_pv_sensitivity` opisane
w [README](README.md). Następny dobór PV wymaga zmierzonej energii cyklu i snu,
lokalnego cienia/śniegu oraz zapasu energii na kilka dni bez generacji.

Węzły wysyłają krótkie statusy do bramki: Wi-Fi przy dostępnym AP albo osobne
radio LoRa/sub-GHz przy innym zasięgu. Energię połączenia i retransmisji mierzymy.
Bramka może działać na Raspberry Pi z trwałym zasilaniem; Linux przy każdej
kamerce komplikuje mały budżet PV. Nie zakładamy ciągłego przekazywania pakietów
przez śpiące węzły. Weryfikacja jakości na nocnych zdjęciach pozostaje osobna.

## Koszt jednego prototypu

Szacowany detaliczny budżet brutto na jeden węzeł ESP32-S3 z Wi-Fi:

| Element | Rezerwa kosztu |
| --- | ---: |
| Płytka ESP32-S3 Sense z kamerą | 70–100 zł |
| Panel klasy 3–5 Wp, rozmiar do późniejszego potwierdzenia | 40–80 zł |
| Akumulator około 7–10 Wh | 30–60 zł |
| Ładowanie solarne, stabilizacja i sterowanie zasilaniem | 40–80 zł |
| Obudowa z oknem kamery, przewody i mocowanie | 50–100 zł |

Suma pozycji 230–420 zł; planistycznie **250–450 zł/węzeł**, bez bramki,
transportu, pracy/projektowania i instalacji. To orientacyjny koszt pierwszego
prototypu, nie gotowego całorocznego produktu. Funkcje ładowania zależne od
temperatury trzeba uwzględnić w docelowym układzie. LoRa z anteną: dodatkowa
rezerwa 40–110 zł i sprawdzenie interfejsów/pinów; nie wybrano modułu radiowego.
Wersja bez PV z zasilaniem USB pozwala zacząć próby obrazu za około 100–150 zł,
jeśli mamy zasilacz i obudowę laboratoryjną. Nie wycenia to montażu terenowego.

Kotwice cenowe sprawdzone 2026-12-07:
[Sense w Kamami](https://kamami.pl/xiao/1185392-xiao-esp32s3-sense-plytka-z-modulem-wifi-i-ble-esp32-s3-oraz-kamera-i-mikrofonem-5906623414970.html)
77,11 zł brutto, oczekiwanie na dostawę;
[panel 6 V / 3 W](https://sklep.msalamon.pl/produkt/panel-sloneczny-145x145mm-6v-3w/)
40,79 zł brutto;
[regulatory w Botland](https://botland.com.pl/507-panele-sloneczne)
przykłady 33,90–37,90 zł. Cena regulatora jest punktem odniesienia, nie potwierdzeniem
zgodności całego koszyka. DFRobot 5 V nie jest automatycznie zgodny z panelem 6 V;
trzeba dobrać wejściowe Voc, chemię baterii, prąd, pobór spoczynkowy i temperaturę.
Pozostałe zakresy są rezerwami budżetu, nie ofertami konkretnych części.

## Propozycja kolejności

MobileNet jako kolejny punkt odniesienia: [MobileNetV3-Small z wagami ImageNet](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
ma 2 542 856 parametrów w wersji 1000-klasowej. Lokalne zliczenie torchvision
0.24.1: wymiana ostatniej warstwy na dwie klasy daje 1 519 906 parametrów;
wymiana całego klasyfikatora na Linear(576,2), przy zachowaniu pretrained features,
daje **928 162 parametry**. Same parametry przy jednym bajcie to około 0,93 MB;
biasy/skale, aktywacje, obraz i runtime dochodzą osobno. To większy budżet niż
nasze 100–300k, lecz sensowny kandydat do sprawdzenia. Wagi nie zostały pobrane
i nie uruchomiono douczania. Potrzebne osobne ustalenie rozdzielczości/normalizacji
zgodnej z pretrainingiem, zamrożenia/odmrożenia cech oraz wsparcia operatorów
(HardSwish/SE) w docelowym runtime. Dowolne zwężenie modelu nie zachowuje zgodności
z oficjalnym checkpointem; transfer wymaga dopasowanej architektury i wag.

Profil architektury MobileNetV3-Small + Linear(576,2), batch 1, przed kompilacją MCU:

| Wejście | Wagi INT8 + biasy INT32 po złożeniu BN | Żywe tensory INT8 wg FX | MAC/ROI |
| --- | ---: | ---: | ---: |
| 64×64 | 948 944 B | 36 864 B | 4,90 mln |
| 96×96 | 948 944 B | 82 944 B | 10,46 mln |
| 128×128 | 948 944 B | 147 456 B | 18,24 mln |

FX wyznacza kształty i zwalnia wejścia po ostatnim użyciu, uwzględniając odnogi
residual/SE. To hipotetyczna pamięć tensorów INT8, **nie arena docelowego runtime**:
brakuje scratch, konwersji layoutu, narzutu kwantyzacji, kamery/JPEG, korekcji,
radia/RTOS, rozmieszczenia w SRAM i partycji flash. ESP-DL dokumentuje INT8
HardSwish/HardSigmoid/Mul oraz wymagane konwolucje depthwise, lecz lista operatorów
nie zastępuje kompilacji grafu. [Wsparcie operatorów](https://github.com/espressif/esp-dl/blob/master/operator_support_state.md).
Brak ESP-IDF/ESP-PPQ/ExecuTorch i płytki w środowisku: pełny budżet węzła oraz
energia pozostają niepotwierdzone. Pytanie do użytkownika dotyczy tego, czy taki
wstępny profil wystarcza do jego warunkowej zgody na douczanie CPU; fit nie ruszył.
Wyniki: `artifacts/camera_pv_mobilenet_budget/20261207T184855991263Z_2b20516415/report.md`.

Opcja pośrednia: kanały 32/64/128/128 z poprawioną normalizacją/inicjalizacją,
RGB64 i takim samym lokalnym polem 31 px — **30 914 parametrów**, około 2,32 mln
MAC/ROI. To projekt arytmetyczny, bez treningu; nie gwarantuje lepszej jakości.

1. Zachować bazowy model i wyniki większych prób; dobierać kolejne warianty według
   jakości oraz budżetu całego węzła. Wyniki FP32 większej CNN są w README.
2. Sprawdzić kompilowalność na ESP32-S3 i ewentualnie Grove V2, pamięć z obrazem
   i korekcją oraz jakość po eksporcie. Ostateczny wybór zależy od całego potoku.
3. Na jednej płytce zmierzyć energię pobudki/zdjęcia/korekcji/ROI/transmisji/snu,
   następnie wstawić pomiary do istniejącego symulatora Kraków/PV.

## Dane z kolejnych parkingów — propozycja

Większy trening nie zwiększa automatycznie rozmiaru modelu wdrożeniowego.
Priorytetem jest różnorodność lokalizacji, kamer, pogody i zasłonięć; kolejne
podobne klatki z tego samego widoku nie dają równie silnego sprawdzianu transferu.
[ACPDS](https://arxiv.org/html/2107.12207v1) zawiera 293 zdjęcia i 11 236 oznaczeń
miejsc z dziesiątek parkingów/ulic, z osobnymi parkingami train/validation/test;
autor nie zebrał scen ze śniegiem. [CNRPark-EXT](https://cnrpark.it/) dodaje
144 965 wycinków z dziewięciu kamer, ale jednego parkingu. Obecny PKLot obejmuje
dwa fizyczne parkingi, a UFPR04/05 to widoki tego samego obiektu.

Proponowana przyszła seria: audyt licencji/metadanych i zgodności etykiet,
wspólny format ROI, grupowanie według parkingu i dnia, deduplikacja oraz odłożenie
całych lokalizacji do kalibracji/testu przed treningiem. Zachować oficjalne podziały
ACPDS i jawnie oddzielić dawny, już oglądany PUCPR od niezależnego testu.
Docelowo potrzebne są także lokalne zdjęcia nocne/zimowe. Samo łączenie zbiorów
nie gwarantuje poprawy. W tej sesji nie pobierano ani nie mieszano nowych danych.

Źródła sprzętowe sprawdzone 2026-12-07:

- [XIAO Sense — wariant kamery i pamięć](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html).
- [Grove V2 — dokumentacja producenta](https://wiki.seeedstudio.com/grove_vision_ai_v2/)
  oraz [Arm — pamięć HX6538 i flash płytki](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/ml-based-embedded-computer-vision).
- [STM32N6](https://www.st.com/en/microcontrollers-microprocessors/stm32n6-series.html)
  i [DK z 32 MB PSRAM](https://www.st.com/resource/en/flyer/flstm32n6.pdf).
- [XIAO Sense w Botland](https://botland.com.pl/moduly-wifi-i-bt-esp32/22926-seeed-xiao-esp32-s3-sense-zestaw-z-kamera-ov3660-wifibluetooth-seeedstudio-113991115.html):
  oferta 69,90 zł brutto, oczekiwanie na dostawę; kamera w tytule OV3660.
- [STM32N6570-DK, msalamon](https://sklep.msalamon.pl/produkt/stm32n6570-dk-zestaw-uruchomieniowy-z-mikrokontrolerem-stm32n657x0h3q/):
  oferta 969 zł brutto; dostępność należy potwierdzić. Ceny płyt nie są kosztem
  kompletnej instalacji: osobno zasilanie PV/bateria, radio, obudowa i mocowanie.
