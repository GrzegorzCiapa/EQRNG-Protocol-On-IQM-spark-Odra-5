# EQRNG na IQM Odra 5 – pomiary od nowa (v2)

*Polski poniżej · English version further down.*

## Cel

Powtórzenie rozstrzygające po uwagach promotora z 13.12.2026. W starej serii 3-kubitowej prywatny ciąg S_Q2
odrzucał test częstości w 100/100 blokach, a publiczny S_Q1 w 2/100. Celem jest ustalenie, skąd bierze się
niedobór jedynek (odczyt, bramki CZ, konkretny kubit fizyczny – podejrzewany QB5, kolejność CNOT czy rola
w protokole), oraz zebranie w pełni udokumentowanych pul losowości 3Q, 4Q i 5Q.

Wszystkie liczby w raportach są liczone z zapisanych plików paczek (`data/<kampania>/batch_*.json.gz`).
Wartości ze starej serii (z listopada 2026 r.) służą tylko do porównania i nie są nigdzie wpisywane do wyników.

## Różnice względem starej wersji

| Stara wersja | Nowa wersja |
|---|---|
| transpilacja `optimization_level=3` z automatycznym layoutem | stały `initial_layout` (tożsamość), `layout_method="trivial"`, `routing_method="none"`, `optimization_level=1`; asercje: 0 SWAP, liczba CZ = n−1 (EQ) albo 0, każda CZ na parze (QB3, peryferyjny) |
| ponowna transpilacja po błędzie sieci | obwody transpilowane raz przed kampanią, zapisane jako QPY z SHA-256; wznowienie ładuje ten sam plik |
| stałe role (QB1 = publiczny, QB2 = prywatny) | role losowane osobno dla każdego zaakceptowanego słowa (ziarno 256-bit z `secrets`, permutacja PCG64); SHA-256 ziarna w manifeście przed pomiarem, ujawnienie po kampanii; dodatkowo strumienie `S_QB*` ze stałym przypisaniem fizycznym |
| dekoder kolejności bitów oparty na konwencji | dekoder budowany wyłącznie z mapy zmierzonej w Fazie 0; w każdej paczce kontrola: najczęstszy wynik B_k musi być równy k, inaczej STOP |
| ścieżka RECOVERY odtwarzająca S_Q3 jako S_Q1⊕S_Q2 | usunięta; brak danych = brak paczki |
| tylko skumulowane checkpointy | jeden plik gzip JSON na paczkę + dziennik `acquisition_log.csv` (tylko dopisywanie) + manifest |
| kalibracja tylko z pierwszej paczki | pełna kalibracja (DQA + quality metric set) przed i po każdej paczce, flaga `calibration_changed` |
| zakodowane `TOTAL_SHOTS` | liczba strzałów i rund w YAML; manifest zapisuje plan i odcisk konfiguracji |
| odpytywanie co 15 s | co 2 s, ze znacznikami `t_submit`, `t_first_running`, `t_done`, `t_result` i czasami serwera |
| przebiegi ze SWAP | brak; transpilacja z SWAP przerywa program |
| próg CHSH 14,6% | usunięty |
| „certyfikowany klucz”, `eqrng_seed_pqc.hex` | brak; pula nazywa się „klucz kondycjonowany (dane testowe)” |
| testy NIST tylko na S_Q1 i S_Q2 | testy na wszystkich strumieniach: `S_pub`, każdy `S_priv_i`, `S_ctrl`, `S_QB*` |

## Sprzęt i oprogramowanie

- QPU: IQM Spark „Odra 5”, 5 kubitów w gwiazdę: środek QB3 (indeks Qiskit 2), peryferyjne QB1, QB2, QB4, QB5
  (indeksy 0, 1, 3, 4). Pary CZ: (QB1,QB3), (QB2,QB3), (QB3,QB4), (QB3,QB5).
- Serwer: `https://odra5.e-science.pl/cocos` (adres z `token.env`, bez tokenu w wynikach).
- Środowisko, w którym przetestowano kod: Python 3.12.14, qiskit 2.1.2, qiskit-aer 0.17.2,
  iqm-client 36.0.0 (z `iqm.qiskit_iqm`), numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, PyYAML 6.0.3,
  python-dotenv 1.2.4, pytest 9.2.0.
- Każdy plik Fazy 0, manifest i paczka zapisują wersje pakietów, nazwę backendu, URL serwera, architekturę
  (kubity i pary CZ) oraz hash commita kodu.

## Obwody

Wszystkie obwody mają 5 kubitów i 5 bitów klasycznych, a kubit fizyczny j jest zawsze mierzony do bitu j.
Dzięki temu jedna mapa z Fazy 0 dekoduje każdy obwód. Nieużywane kubity nie mają żadnych operacji i nie są mierzone.

- **EQ** – H na kontrolach, CX(c_i, p) w kolejności z konfiguracji (p = QB3), jawne pomiary aktywnych kubitów.
- **B_k** (k = 0 … 2^n−1) – stany bazowe; bit i indeksu k odpowiada `active[i]` (aktywne kubity rosnąco).
- **H** – H na wszystkich n aktywnych kubitach (kontrola obrotu bez bramek CZ).
- **Faza 0** – obwód pusty oraz X na każdym kubicie j; mierzone wszystkie 5 kubitów.

Zadanie: `[EQ, B0, EQ, B1, …, EQ, B_{2^n−1}, EQ, H]`, 2000 strzałów na obwód.

## Konfiguracje i budżet

| Kampania | Plik | Konfiguracje | Rundy | Zadania | Obwody/zadanie | Strzały łącznie | Strzały EQ |
|---|---|---|---|---|---|---|---|
| A (3Q) | `config/campaign_3q.yaml` | 12 (6 par peryferyjnych × 2 kolejności CNOT) | 6 | 72 | 18 | 2 592 000 | 1 296 000 |
| B (5Q) | `config/campaign_5q.yaml` | 4 cykliczne kolejności CNOT | 5 | 20 | 66 | 2 640 000 | 1 320 000 |
| C (4Q) | `config/campaign_4q.yaml` | 8 (wykluczony 1 peryferyjny × rosnąco/malejąco) | 5 | 40 | 34 | 2 720 000 | 1 360 000 |

Konfiguracje są wykonywane round-robin; kolejność w każdej rundzie losuje generator z ziarnem
`round_order_seed` zapisanym w YAML. Faza 0 (6 obwodów × 1000 strzałów) jest wykonywana przed kampanią,
przy każdym wznowieniu i po kampanii; mapy muszą być zgodne.

## Przebieg pomiarów (14.12.2026)

| Etap | Katalog | Paczki | Uwagi |
|---|---|---|---|
| Faza 0 (osobno) | `data/phase0/` | 1 zadanie | kryterium strict przeszło; mapa zgodna z konwencją Qiskit |
| A (3Q), tryb quick | `data_quick/A_3q_quick` | 12/12 | 200 strzałów na obwód |
| A (3Q) | `data/A_3q` | 72/72 | bez zmian kalibracji, mapa na końcu zgodna |
| B (5Q), C (4Q), tryb quick | `data_quick/B_5q_quick`, `data_quick/C_4q_quick` | 4/4, 8/8 | sprawdzenie zadań z 66 obwodami |
| B (5Q) | `data/B_5q` | 20/20 | bez zmian kalibracji, mapa na końcu zgodna |
| C (4Q) | `data/C_4q` | 40/40 | bez zmian kalibracji, mapa na końcu zgodna |

Wszystkie kampanie używały zestawu kalibracji `a842ec33-12c5-4a8e-8f66-363d99fc65d0`. Wyniki: `results/<kampania>/`
i `results/headline.json`; archiwum dla promotora: `EQRNG_dane_2026-12-14.zip` (suma SHA-256 w pliku `.sha256`).

## Schemat zapisu

```
data/<kampania>/
  campaign_manifest.json     plan, konfiguracja i jej odcisk, SHA-256 ziarna ról, dekoder, architektura, wersje
  acquisition_log.csv        jeden wiersz na paczkę (tylko dopisywanie, fsync)
  batch_XXXX.json.gz         job_id, konfiguracja, layouty, kalibracja przed/po (surowy JSON),
                             calibration_changed, counts + memory każdego obwodu, znaczniki czasu,
                             dane zadania z serwera, ponowienia, zdarzenia sieciowe, wyniki kontroli
  phase0/phase0_<start|resume|end>_<czas>.json.gz
  transpiled/circuits.qpy, transpiled_circuits.json   (QASM3, count_ops, głębokość, pary CZ, SHA-256)
  pending/                   job_id zapisany zaraz po wysłaniu (wznowienie bez ponownego wysyłania)
  roles_seed_reveal.json     ujawnione ziarno ról (po zakończeniu kampanii)
  campaign_summary.json
secrets/<katalog danych>/<kampania>_roles_seed.hex   ziarno ról przed ujawnieniem (poza gitem); osobno dla
                             data/, data_quick/ i data_sim/, a każdy świeży start kampanii losuje nowe ziarno
results/<kampania>/  analysis.json, tables/*.tex, figures/*.pdf, pool_<n>q.bin (+ manifest)
results/headline.json        każda liczba z opisem źródła
```

## Uruchomienie

Środowisko: `C:\Users\grzeg\miniconda3\envs\qml\python.exe` (w PowerShell warto ustawić
`$env:PYTHONIOENCODING="utf-8"`). Notatnik `uruchom.ipynb` jest tylko nakładką na poniższe polecenia.

```powershell
# 1. Testy (jednostkowe + runner + symulacja z wstrzykniętym błędem na QB5)
python -m pytest tests -q

# 2. Symulator (domyślnie data_sim/)
python run_phase0.py   --backend sim --sim-preset injected --criterion identification
python run_campaign.py --config config/campaign_3q.yaml --backend sim --sim-preset injected --phase0-criterion identification
python run_analysis.py --campaign-dir data_sim/A_3q --results-dir results_sim

# 3. QPU – tylko po zgodzie; bez --confirm-qpu skrypt odmawia
python run_phase0.py   --backend iqm --confirm-qpu
python run_campaign.py --config config/campaign_3q.yaml --backend iqm --confirm-qpu --quick   # data_quick/
python run_campaign.py --config config/campaign_3q.yaml --backend iqm --confirm-qpu           # data/
python run_analysis.py --campaign-dir data/A_3q --campaign-dir data/B_5q --campaign-dir data/C_4q --archive data
```

Przerwaną kampanię wznawia się tym samym poleceniem. Runner sprawdza odcisk konfiguracji i plan, ładuje ten sam
plik QPY, odbiera zadanie zapisane w `pending/` zamiast wysyłać je ponownie i powtarza Fazę 0. Po paczce ze
statusem innym niż `ok` kampania stoi, dopóki nie podasz `--allow-after-failure`.

Kryterium Fazy 0: `strict` (domyślne) wymaga, żeby w ≥90% strzałów obwodu X_j była dokładnie jedna jedynka,
na oczekiwanej pozycji. Przy realnych błędach odczytu wszystkich 5 kubitów może to nie przejść nawet przy
poprawnej mapie, dlatego istnieje jawnie wybierane kryterium `identification` (przyrost ≥0,30 względem obwodu
pustego, przesłuch ≤0,10). Użyte kryterium jest zapisywane w raporcie Fazy 0.

## Testy statystyczne

Nazwa w raportach: **„wybrane testy oparte na NIST SP 800-22”**, α = 0,01.

Zaimplementowane: Frequency (Monobit), Block Frequency, Runs, Longest Run of Ones, Binary Matrix Rank, DFT
(Spectral), Non-overlapping Template – **jeden szablon 000000001**, Overlapping Template, Maurer's Universal,
Serial, Approximate Entropy, Cumulative Sums (w przód i wstecz), Random Excursions, Random Excursions Variant.

Pominięte: **Linear Complexity** (koszt Berlekampa–Masseya w czystym Pythonie dla wszystkich strumieni i bloków
jest nieproporcjonalny do wartości diagnostycznej w tym badaniu).

Poprawki względem archiwum: Random Excursions (Variant) liczy cykle zgodnie z normą (J = liczba zer sumy
częściowej + 1, jeśli ciąg nie kończy się zerem), raportuje J i przy J < 500 oznacza test „poza zakresem”;
każdy test spoza zakresu stosowalności jest oznaczony „poza zakresem” i nie liczy się do zaliczonych.
Testy blokowe: kolejne, nienakładające się bloki po 12 000 bitów od początku strumienia. Analiza wielu ciągów:
K = 100 podciągów po 12 000 bitów (proporcja i jednorodność p-wartości). Wektory testowe z SP 800-22
są sprawdzane w `tests/test_nist.py`.

Inne analizy: macierz odczytu, kontrola H, EQ wszystkie/odrzucone/zaakceptowane, przewidywanie z macierzy
odczytu, korekcja odczytu (NNLS), ślad QB5 (grupowania, test z, Welch, OLS deficyt ~ kubit + pozycja CNOT;
istotność wymaga zgodności testu na łączonych strzałach i testu Welcha na poziomie konfiguracji), efekty
konfiguracji (jednorodność rund χ² dla każdej pary konfiguracja–kubit, różnice między konfiguracjami
i nadrozproszenie χ²/df, tabela para × kolejność CNOT), model QBER (odczyt + Σε_CZ z IRB bramki CZ – górne
oszacowanie pierwszego rzędu), korelacje, trzy niezależne ścieżki
post-processingu (von Neumann, XOR, SHA-256), min-entropia MCV (SP 800-90B §6.3.1), czasy i przepływność
względem wymagania 894,07 bit/s (96 B na epokę, łącze 10 Gb/s, rotacja co 1 GiB).

## Testy oprogramowania (`tests/`)

- `test_layouts.py`, `test_circuits.py` – plan kampanii, budżety, transpilacja wszystkich konfiguracji, asercje.
- `test_decode.py` – Faza 0 (mapa Qiskit i niestandardowa, strict/identification), kontrola B_k (z remisem).
- `test_roles.py` – powtarzalność i jednorodność ról, commit/reveal, nowe ziarno dla każdej nowej kampanii.
- `test_backend.py` – wybór metryki błędu CZ (IRB bramki CZ zamiast RB Cliffordów, obie orientacje pary).
- `test_nist.py` – wektory z SP 800-22, „poza zakresem”, post-processing, MCV.
- `test_runner_sim.py` – wznowienie, plik `pending`, błędy odpytania, zadanie z błędem, zmiana kalibracji,
  przestawiona kolejność bitów, STOP po złym dekoderze.
- `test_simulation_pipeline.py` – walidacja potoku na symulatorze: P(0|1) = 0,40 na QB5 i 0,05 na pozostałych, P(1|0) = 0,02,
  depolaryzacja CZ 0,02; potok odtwarza P(0|1) w ±0,02, wskazuje QB5, a S_pub i S_priv mają zbliżony udział
  jedynek; kryterium strict w Fazie 0 zatrzymuje pomiar.

## Ograniczenia

- Operator QPU widzi surowe wyniki pomiarów. Wszystkie dane są jawnymi danymi testowymi.
- Strumień kontrolny i pula (`pool_<n>q.bin`, „klucz kondycjonowany (dane testowe)”) są publikowane wyłącznie
  dla odtwarzalności i nie mogą służyć jako materiał kryptograficzny.
- Estymacja min-entropii (MCV) nie jest walidacją SP 800-90B.
- Testy statystyczne mogą wykryć odchylenia, ale nie dowodzą losowości.

## Publikacja danych

`python run_analysis.py … --archive data` tworzy `EQRNG_dane_<data>.zip` (paczki, dzienniki, manifesty, wyniki
analizy, bez `token.env`) oraz plik `.sha256` z sumą kontrolną.

---

# EQRNG on IQM Odra 5 – fresh measurements (v2)

## Purpose

A decisive repetition after the supervisor's remarks of 13.12.2026. In the old 3-qubit series the private stream
S_Q2 failed the frequency test in 100/100 blocks and the public S_Q1 in 2/100. The goal is to find where the
deficit of ones comes from (readout, CZ gates, a specific physical qubit – QB5 is suspected, CNOT order, or the
protocol role) and to collect fully documented 3Q, 4Q and 5Q randomness pools.

Every number in the reports is computed from the saved batch files. Values from the old series are for
comparison only and are never written into the results.

## Differences from the old version

The table in the Polish part lists them: fixed trivial layout with no routing and assertions instead of
`optimization_level=3`; one transpilation before the campaign (QPY + SHA-256); random roles per accepted word
with a committed 256-bit seed revealed afterwards, plus fixed-assignment `S_QB*` streams; a bit-order decoder
built only from the measured Phase 0 map with a per-batch basis check; no RECOVERY path; one gzip JSON per batch
plus an append-only log and a manifest; full calibration before and after every batch; shots and rounds in YAML;
2 s polling with timestamps; no SWAP runs; no CHSH threshold; no "certified key" or `eqrng_seed_pqc.hex`; tests
on all streams.

## Hardware and software

IQM Spark "Odra 5", 5-qubit star with centre QB3 (Qiskit index 2) and peripherals QB1, QB2, QB4, QB5
(indices 0, 1, 3, 4). Tested with Python 3.12.14, qiskit 2.1.2, qiskit-aer 0.17.2, iqm-client 36.0.0,
numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2. Package versions, backend name, server URL (no token),
architecture and code commit hash are stored in every Phase 0 file, manifest and batch.

## Circuits, configurations, budget

All circuits use 5 qubits and 5 clbits; physical qubit j is always measured into clbit j. EQ = H on the controls
then CX(c_i, QB3) in the configured order; B_k = basis states; H = Hadamard control; Phase 0 = empty circuit and
X on each qubit. A job is `[EQ, B0, EQ, B1, …, EQ, B_{2^n−1}, EQ, H]` at 2000 shots per circuit. Campaign A (3Q):
12 configurations × 6 rounds = 72 jobs; B (5Q): 4 cyclic orders × 5 rounds = 20 jobs; C (4Q): 8 configurations
× 5 rounds = 40 jobs. Totals are in the Polish table.

## Measurement log (14.12.2026)

Phase 0 passed with the strict criterion. Campaign A: 72/72 batches, B: 20/20, C: 40/40 (plus quick runs of
each in `data_quick/`), all on calibration set `a842ec33-12c5-4a8e-8f66-363d99fc65d0`, with matching start and
end bit maps. Results are in `results/`; the archive for the supervisor is `EQRNG_dane_2026-12-14.zip`.

## Running

See the PowerShell block in the Polish part. QPU runs require `--confirm-qpu`; `--quick` (1 round, 200 shots)
writes to `data_quick/`. An interrupted campaign is resumed with the same command: the runner checks the
configuration fingerprint, reuses the same QPY, collects the job stored in `pending/` instead of resubmitting,
and repeats Phase 0.

## Statistical tests

Reported as **"selected tests based on NIST SP 800-22"** (α = 0.01). Implemented: Frequency, Block Frequency,
Runs, Longest Run, Matrix Rank, DFT, Non-overlapping Template (single template 000000001), Overlapping
Template, Maurer's Universal, Serial, Approximate Entropy, Cumulative Sums, Random Excursions, Random Excursions
Variant. Skipped: Linear Complexity (cost of pure-Python Berlekamp–Massey across all streams and blocks).
Tests outside their applicability range are marked "poza zakresem" (out of range) and not counted as passed.

## Limitations

The QPU operator sees the raw results; all data are public test data. The control stream and the pool are
published only for reproducibility. The MCV min-entropy estimate is not an SP 800-90B validation.
