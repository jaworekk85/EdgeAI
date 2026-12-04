# Laboratorium EdgeAI i kierunki zastosowań

Stan kierunku na 4 grudnia 2026 r. **EdgeAI pozostaje ogólnym laboratorium do
rozwijania i badania AI na urządzeniach o ograniczonych zasobach.** Wspólne
narzędzia mają służyć konkretnym zastosowaniom oraz odtwarzalnym badaniom.
NVIDIA Jetson Orin Nano Super pozostaje pierwszą docelową platformą sprzętową.
UAV, kamery z fotowoltaiką i IoT są wątkami aplikacyjnymi; FPGA i mikrokontrolery
poszerzają warsztat sprzętowy.

## Jak wrócić do projektu po przerwie

- **Po co:** budować użyteczne systemy EdgeAI i ustalać, jakiej jakości, czasu,
  pamięci i energii wymagają w rzeczywistych warunkach.
- **Co działa:** pomiary i klasyfikacja obrazów na CPU, kompresja, diagnostyka
  INT8, raporty i odtwarzalne zapisy wyników. Ostatni krok to mieszany INT8
  z wynikiem 66% wobec 66,5% FP32 na 200 nowych obrazach.
- **Co planujemy:** prototypy aplikacji, adaptacyjny wybór modelu, zmienne warunki,
  pomiary na Jetsonie oraz osobno małe projekty FPGA i sensorowego IoT.
- **Co wybieramy dalej:** pierwszy scenariusz, dane i kryteria odbioru.
  Parking jest propozycją pierwszego demonstratora, a zakres współpracy UAV
  wymaga określenia zadania. Budżet i płytka FPGA pozostają otwarte.

[STATUS.md](../STATUS.md) wskazuje bieżący etap i przegląd. [Przewodnik możliwości](mozliwosci_i_eksperymenty.md)
opisuje narzędzia CPU, a [specyfikacja](../EDGE_AI_AGENT_RESEARCH_SPEC.md) określa
reguły rozwoju. Ten plan zapisuje kierunek i propozycję architektury; kolejne
implementacje i eksperymenty otrzymują osobne, ograniczone zakresy.

## Wspólny cel aplikacji i badań

Punktem wyjścia jest zadanie użytkownika, np. informacja o zajętości parkingu,
wynik inspekcji albo wykrycie nietypowej pracy urządzenia. Dobieramy model,
sprzęt i częstotliwość działania, a następnie sprawdzamy kompromis między
użytecznością wyniku a kosztem całego systemu.

Każdy wątek aplikacyjny powinien dawać działający prototyp z kryteriami odbioru.
Wybrane wątki mogą dodatkowo prowadzić do pytania naukowego, nowej metody,
porównań i analizy niepewności. Osobne badania teoretyczne lub metodologiczne
też mają tu miejsce. Nie każdy demonstrator wymaga nowego algorytmu lub publikacji.
Ogólny rdzeń pozostaje przydatny także dla przyszłych zadań spoza tej listy.

## Proponowana architektura laboratorium

| Część | Odpowiedzialność | Stan |
| --- | --- | --- |
| Wspólny rdzeń `src/edge_ai/` | Modele, eksport, wykonanie, pomiary, jakość, pochodzenie danych i raporty | Działa na CPU; kontrolery, perturbacje i sprzęt mają odrębne etapy |
| `applications/<task>/` | Dane wejściowe zadania, logika aplikacji, zdarzenia i integracja z API | Proponowana lokalizacja przyszłych prototypów |
| `hardware/fpga/<design>/` i `hardware/mcu/<design>/` | HDL, firmware, symulacje i instrukcje budowania | Proponowane lokalizacje przyszłych projektów sprzętowych |
| `experiments/` | Protokół badawczy, konfiguracje, porównania i odtwarzanie wyników | Istnieje przykład referencyjny; nowe badania wymagają wyboru |
| `private/` lub prywatny pakiet | Dane, konfiguracje, adaptery i wyniki konkretnego partnera | Obowiązuje izolacja od publicznego repo |

To plan granic odpowiedzialności; katalogi aplikacji i sprzętu powstaną wraz
z pierwszą zatwierdzoną implementacją. Adaptery wykonania, eksportu i pomiarów
sprzętowych rozwijamy w odpowiednich modułach rdzenia. Narzędzia Vivado, FINN,
firmware i biblioteki urządzeń pozostają poza obowiązkowym środowiskiem Python.
Na laptopie musi dać się sprawdzić logikę przez dane zapisane wcześniej,
symulację albo mock; akceptacja sprzętowa wymaga rzeczywistego urządzenia.

Przykładowy przepływ aplikacji:

```text
kamera lub czujnik → przygotowanie danych → model na wybranym urządzeniu
  → decyzja aplikacyjna → zdarzenie ze znacznikiem czasu → API lub MQTT → panel
                           ↘ osobny zapis pomiarów i pochodzenia wyników
```

Zdarzenia operacyjne i aktualny stan aplikacji mają własny zapis. Niezmienne
rekordy eksperymentów zachowują naukową historię przebiegów. API, panel i transport
komunikatów nie są częścią pętli mierzącej samą inferencję; pomiar całego systemu
obejmuje ich narzut w osobno oznaczonym zakresie.

## Praktyczna rola NVIDIA Jetson

Jetson jest głównym kandydatem do lokalnego przetwarzania bardziej wymagającej
wizji. Rodzina oferuje platformę CPU/GPU i ekosystem JetPack do zastosowań
brzegowych i robotyki. Konkretny model, środowisko i obsługę kamer dobieramy
do zadania. [Platforma NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)

| Zastosowanie Jetsona | Wynik użyteczny w praktyce | Co sprawdzamy |
| --- | --- | --- |
| Komputer wizyjny na UAV do inspekcji | Oznaczenie podejrzanych fragmentów infrastruktury, wybór klatek do przeglądu, ograniczenie przesyłania pełnego obrazu | Jakość wykrywania, opóźnienie, energia, masa i warunki chłodzenia zestawu |
| Analiza danych do mapowania | Segmentacja sceny lub wybór użytecznych obserwacji z obrazów | Jakość mapy/segmentacji i koszt przygotowania wyniku |
| Stacjonarna kontrola wizyjna | Lokalna ocena obiektów lub wykrywanie wad, także bez stałego internetu | Błędy i przeoczenia, czas odpowiedzi, stabilność dłuższej pracy |
| Bramka dla kamer i IoT | Agregacja zdarzeń, analiza trudniejszych przypadków, obsługa lokalnego panelu | Liczba obsłużonych źródeł, opóźnienie całego toru, pamięć i energia |

W UAV proponowana rola dotyczy komputera towarzyszącego do percepcji i analizy
danych; integracja ze sterowaniem lotem byłaby odrębnym zakresem. Dla rozmowy
z producentem pierwszym konkretem powinny być zadanie, przykładowe dane,
wymagana jakość, limit opóźnienia oraz budżet masy i zasilania.

Jetson może być stanowiskiem odniesienia dla parkingu lub lokalną bramką,
natomiast wybór go do pojedynczej kamery z PV zależy od bilansu energii całego
zestawu. Mały węzeł może potrzebować prostszego układu. Porównanie Jetsona,
FPGA i mikrokontrolera jest pytaniem do pomiaru dla konkretnego zadania.

Obsługa Jetsona nadal czeka na [fazę 3B i akceptację sprzętową](hardware_setup.md).
Istniejące czasy CPU i pliki ONNX nie ustalają wydajności, zgodności TensorRT
ani oszczędności energii na Jetsonie.

## Kandydaci na wątki aplikacyjne

### UAV do inspekcji i mapowania

Cel współpracy: pokazać, jaki wariant lokalnego AI spełnia wymagania wybranego
zadania na platformie partnera. Początek może korzystać z nagrania i publicznych
danych. Kolejne kroki to porównanie modeli na CPU, walidacja na Jetsonie i dopiero
potem uzgodniona integracja terenowa. Detekcja i segmentacja wymagają adapterów
danych oraz metryk, których obecny przykład klasyfikacyjny nie dostarcza.

Potencjalny wynik to raport inspekcyjny lub mapa oznaczonych obszarów, wraz
z pomiarami jakości, p95, energii i stabilności. Prace dotyczą ogólnych,
bezpiecznych zastosowań zgodnych z [granicami projektu](scope_and_boundaries.md).
Publiczny przykład ma działać bez danych i szczegółów konkretnej firmy.

### Kamera parkingowa z PV

Cel: kamera lokalnie ocenia zajętość miejsc i wysyła statusy do serwera;
aplikacja pokazuje dostępność wraz z czasem ostatniej obserwacji. Proponowany
pierwszy wariant obejmuje jedną nieruchomą kamerę i ręcznie wskazane obszary
miejsc. Mały klasyfikator ocenia wycinki obrazu. Publiczne dane startowe zawierają
np. wycinki zajętych i wolnych miejsc w różnych warunkach pogodowych.
[CNRPark+EXT](https://cnrpark.it/), [PKLot](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/)

Docelowe zdarzenie zawiera identyfikator miejsca, stan wolne/zajęte/niepewne,
czas obserwacji i wersję modelu. Po utracie łączności lub przekroczeniu czasu
ważności aplikacja oznacza dane jako nieaktualne. Wskazanie wolnego miejsca
opisuje obserwację, a dostępność w chwili dojazdu pozostaje niepewna. Wysyłanie
samych statusów ogranicza potrzebę transmisji obrazu.

Odbiór powinien uwzględniać zwłaszcza błędne wskazania „wolne”, opóźnienie
wykrycia zmiany, aktualność danych i zachowanie przy zasłonięciu obrazu.
Trening i ocenę rozdzielamy po dniach, a gdzie to możliwe także po kamerach lub
parkingach. Seryjne klatki z tego samego miejsca nie powinny zawyżać oceny.
Noc, opady, śnieg i nowa lokalizacja wymagają własnej walidacji.

PV oznacza fotowoltaikę. W tym zastosowaniu rozważamy ją wraz z magazynem energii
i układem zasilania. Bilans obejmuje kamerę, komputer, radio, przetwornice,
czuwanie i wybudzanie. Dla ilustracji:
założony średni pobór 1 W przez całą dobę daje 24 Wh/dobę, przed stratami.
To przykład rachunku, a nie zmierzony pobór proponowanego urządzenia.
Dobór panelu i akumulatora wymaga lokalizacji, okresu zimowego, zacienienia
i wymaganej liczby dni autonomii.

Wątek badawczy może dotyczyć wyboru częstotliwości zdjęć, modelu i transmisji
w zależności od baterii oraz zmian na parkingu. Mierzymy kompromis między
aktualnością informacji, błędami i energią. Najpierw powstaje stały harmonogram
jako punkt odniesienia, następnie ewentualna adaptacja z fazy 5.

### IoT i małe inteligentne czujniki

IoT obejmuje także dane inne niż obraz. Kandydaci to wykrywanie nietypowych
drgań lub dźwięku urządzenia, monitorowanie parametrów środowiska oraz prosty
czujnik zdarzeń, który budzi bardziej wymagający moduł. Pierwszy zakres może
ograniczać się do jednego czujnika, jednego zadania i publicznego nagrania.

| Skala | Proponowana rola | Pomiary |
| --- | --- | --- |
| Mikrokontroler i TinyML | Lokalna klasyfikacja krótkiego okna sygnału, sen i wybudzanie | RAM/flash, czas od zdarzenia do alarmu, przeoczenia i fałszywe alarmy na godzinę, energia cyklu |
| Bramka, np. Jetson | Agregacja wielu czujników, trudniejsze modele i łączenie danych z kamerą | Opóźnienie całego toru, liczba źródeł, pamięć i energia |
| Usługa i panel | Historia zdarzeń, dostępność urządzeń i aktualność danych | Utrata/duplikacja komunikatów, czas dostarczenia, bajty na dobę |

Jednym z kandydatów na środowisko MCU jest
[LiteRT for Microcontrollers](https://developers.google.com/edge/litert/microcontrollers/overview),
z implementacją w C++. Wymaga osobnego doboru modelu, operatorów i pamięci;
obecny backend ONNX Runtime nie stanowi gotowego firmware.
[MQTT](https://mqtt.org/) jest kandydatem do komunikacji zdarzeń w modelu
publish/subscribe; HTTP może wystarczyć w prostym prototypie. Wybór transportu
i radia nastąpi dla konkretnego zadania, bez dodawania zależności do rdzenia.

Dla pierwszego prototypu porównujemy prosty próg lub regułę z małym modelem.
Sprawdzamy, czy lokalne rozpoznawanie i wysyłanie zdarzeń daje użyteczną korzyść
po doliczeniu czujnika, obróbki sygnału, radia i czuwania. Awaria sieci powinna
prowadzić do jawnego stanu offline i kontrolowanego buforowania danych.

## FPGA i Verilog jako osobny tor sprzętowy

FPGA daje możliwość projektowania własnego toru obliczeń: arytmetyki
stałoprzecinkowej, równoległych operacji i potoków przetwarzania. Proponowany
początek to moduł mnożenia i akumulacji, mała warstwa liniowa, a następnie
niewielka sieć z modelem odniesienia w Pythonie. Testbench sprawdza poprawność
wyników, przepełnienia, reset i sterowanie przepływem danych.

Druga ścieżka to współprojektowanie kwantyzowanej sieci i akceleratora przy użyciu
Brevitas/FINN. FINN wymaga odpowiedniego przygotowania modelu i dopasowania
przepływu do sprzętu. Obecny MobileNet/ONNX nie jest automatycznie gotowym
projektem FPGA. [Przepływ FINN](https://finn-dev.readthedocs.io/en/latest/getting_started.html)

Do porównania przy zakupie: [Basys 3](https://digilent.com/shop/basys-3-amd-artix-7-fpga-trainer-board-recommended-for-introductory-users/)
do nauki logiki i Veriloga oraz [Zybo Z7](https://digilent.com/shop/zybo-z7-zynq-7000-arm-fpga-soc-development-board/)
łączące procesor ARM i FPGA z interfejsami obrazu. Przy wyborze pod FINN najpierw
sprawdzamy aktualnie wspieraną płytkę i wersje narzędzi: dokumentacja odnotowuje
wycofanie oficjalnego wsparcia PYNQ-Z1/Z2 przy przejściu na Vivado 2024.2.
[Wsparcie sprzętu FINN](https://finn-dev.readthedocs.io/en/latest/getting_started.html#retired-boards-pynq-z1-pynq-z2)

O wyborze zdecydują budżet, płytka ze szkolenia, cel nauki, zasoby pamięci/DSP,
interfejs kamery oraz zgodność narzędzi i licencji. Nie wybrano zestawu do zakupu.
Symulację małego modułu można zacząć przed zakupem płytki.

Wyniki sprzętowe powinny obejmować zgodność numeryczną, LUT/FF/BRAM/DSP,
osiągnięte taktowanie, opóźnienie i przepustowość wraz z transferami. Szacowanie
mocy przez narzędzie projektowe pozostaje estymacją; deklaracja oszczędności
energii wymaga pomiaru urządzenia. Symulacja RTL, zamknięcie czasowe projektu
i poprawne działanie na płytce są osobnymi krokami odbioru.

## Pytania teoretyczne i badania pod publikacje

| Kierunek | Pytanie badawcze | Potrzebne porównanie |
| --- | --- | --- |
| Adaptacyjna inferencja | Kiedy wybór modelu oszczędza zasoby po doliczeniu przełączeń? | Stały mały, stały duży, prosty próg, metoda proponowana i oracle offline |
| PV i IoT | Jak równoważyć energię, częstotliwość obserwacji i aktualność danych? | Stałe harmonogramy, proste reguły baterii i wybrana metoda adaptacyjna |
| Odporność | Kiedy kompresja pogarsza działanie i czy sygnał niepewności ostrzega o błędzie? | FP32 i kompresje na tych samych warunkach oraz osobnej ocenie terenowej |
| FPGA i TinyML | Jaka precyzja i równoległość wystarczą dla danego zadania? | Warianty arytmetyki/modelu z pomiarem jakości i kosztu całego toru |

Możliwy opis teoretyczny to wybór polityki działania minimalizującej koszt
energetyczny przy ograniczeniach jakości, opóźnienia, pamięci i aktualności.
Polityka korzysta z dostępnych obserwacji, np. baterii, poprzedniego działania
i sygnału niepewności; nie zna prawdziwej etykiety bieżącego wejścia. Oracle
korzystający z etykiet służy wyłącznie analizie offline. Model budżetu baterii
i pozyskiwania energii może być najpierw jawnie zdefiniowanym scenariuszem,
a później podlegać walidacji pomiarowej.

Przed badaniem określamy hipotezę i kryteria, oddzielamy dane doboru od oceny
końcowej, planujemy powtórzenia i analizę niepewności. Ablacje sprawdzają, który
składnik metody wnosi korzyść. Samo działające rozpoznawanie parkingu lub
przeniesienie modelu na FPGA jest osiągnięciem inżynierskim; wkład publikacyjny
wymaga pytania, przeglądu literatury i dowodów wykraczających poza demonstrator.

## Proponowane kamienie milowe i decyzje

1. **Wybrać jeden pierwszy scenariusz.** Parking jest kandydatem na demonstrator;
   dostępne zadanie i dane od partnera mogą uzasadnić pierwszeństwo UAV.
   Dla IoT alternatywą jest jedno zadanie na sygnale czujnika.
2. **Przejrzeć architekturę i kryteria odbioru.** Ustalić dane, błędy istotne
   dla użytkownika, opóźnienie, aktualność i ograniczenia sprzętu. Zapisać
   skończony zakres pierwszego prototypu.
3. **Zbudować statyczny punkt odniesienia na CPU.** Adapter zadania, odpowiednia
   metryka i odtwarzalny raport. Prosty demonstrator nie musi czekać na fazy 5/6.
4. **Uruchomić pomiary na Jetsonie po bramce 3B.** Zweryfikować jakość, eksport,
   rzeczywiste wykonanie i energię. W przypadku małego węzła osobno rozważyć MCU.
5. **Dodać wybraną adaptację i zmienne warunki.** Fazy 5 i 6 zachowują własne
   przeglądy. Dla PV/IoT zakres może wymagać dodatkowych działań: snu,
   harmonogramu pomiarów lub transmisji, których obecny plan kontrolera nie obejmuje.
6. **Wybrać badanie do publikacji.** Po sprawdzeniu literatury i wykonalności
   ustalić protokół i końcową ocenę. Wyniki pilota służą planowaniu.

Tor nauki FPGA może otrzymać osobny mały zakres: symulacja → przegląd → płytka
→ przegląd → integracja z wybranym zadaniem. Nie wymaga ukończenia całej ścieżki
Jetsona. Analogicznie sensorowy prototyp IoT można rozwijać niezależnie.

Bieżąca zmiana obejmuje zapis kierunku i propozycji do przeglądu. Kolejną decyzją
jest wybór pierwszego zakresu prac. Plan nie uruchamia zakupów, nowych
eksperymentów ani implementacji aplikacji.
Historyczny wynik INT8 nadal czeka na przegląd; fazy 3B/5/6 zachowują swoje bramki.
