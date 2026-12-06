# Kamera parkingowa + PV

Cel: mały węzeł ocenia zajętość kilku miejsc i wysyła statusy do wspólnej bramki.
Badamy kompromis między energią, błędami i aktualnością informacji.
**Stan: CNN z maskowaniem ROI, osobnym doborem progu i INT8 oceniona na CPU;
etap gotowy do przeglądu. Korekcja ruchu kamery pozostaje projektem.**
Symulator energii, adaptacja i firmware pozostają kolejnymi etapami.

## Położenie miejsc i ruch kamery — projekt docelowego węzła

Obecna CNN rozpoznaje zajętość **znanego wycinka**. Geometrię pobieramy z XML PKLot;
to nie jest automatyczne wykrywanie miejsc ani sprawdzenie odporności na ruch kamery.
Proponowany podział utrzymuje małą CNN:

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
układu miejsc może później wspomagać konfigurację na bramce. Te moduły są
**projektem, jeszcze nie implementacją**; obecne maskowanie ROI nie koryguje ruchu.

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

Obecne narzędzia CPU, kompresji i raportowania są zapleczem. Symulator wymaga
implementacji. Firmware MCU, radio,
bramka i pomiary energii na urządzeniu to późniejszy zakres sprzętowy.
Zasady zapisu i granice rdzenia: [indeks aplikacji](../README.md).
