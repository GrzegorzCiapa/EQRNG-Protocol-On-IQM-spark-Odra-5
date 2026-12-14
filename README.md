# Splątany Kwantowy Generator Liczb Losowych (EQRNG) na procesorze IQM Odra 5

*Polski poniżej · English version further down.*

Implementacja, potok akwizycji oraz analiza eksperymentalna **Splątanego Kwantowego Generatora Liczb Losowych (EQRNG – Entangled Quantum Random Number Generator)** w wariantach **3-, 4- i 5-kubitowych** na nadprzewodzącym procesorze kwantowym **IQM Spark „Odra 5”** (Politechnika Wrocławska). Projekt stanowi część eksperymentalną pracy inżynierskiej poświęconej hybrydowym architekturom bezpieczeństwa łączącym technologie kwantowe (EQRNG, QKD) z kryptografią post-kwantową (PQC).

Podstawę teoretyczną stanowi protokół publicznego testowania losowości ciągów splątanych:
> J. E. Jacak, W. A. Jacak, W. A. Donderowicz, L. Jacak, *"Quantum random number generators with entanglement for public randomness testing"*, **Scientific Reports** 10, 164 (2020).

---

## Spis treści (PL)
1. [Idea protokołu i dopasowanie do sprzętu](#1-idea-protokołu-i-dopasowanie-do-sprzętu)
2. [Struktura repozytorium](#2-struktura-repozytorium)
3. [Obwody, kontrola pomiaru i plan kampanii](#3-obwody-kontrola-pomiaru-i-plan-kampanii)
4. [Wyniki eksperymentalne (14.12.2026)](#4-wyniki-eksperymentalne-14122026)
5. [Metody analizy i testy statystyczne](#5-metody-analizy-i-testy-statystyczne)
6. [Uruchomienie i testy oprogramowania](#6-uruchomienie-i-testy-oprogramowania)
7. [Schemat zapisu danych i ograniczenia](#7-schemat-zapisu-danych-i-ograniczenia)

---

## 1. Idea protokołu i dopasowanie do sprzętu

W protokole EQRNG rejestr $n \in \{3, 4, 5\}$ kubitów przygotowywany jest w stanie splątanym o parzystej sumie bitów modulo 2 poprzez bramki Hadamarda ($H$) na $n - 1$ kubitach sterujących oraz $n - 1$ bramek $\text{CNOT}$ skierowanych do jednego wspólnego kubitu parzystości:

$$\vert\Psi_n\rangle = \frac{1}{2^{(n-1)/2}} \sum_{x_1 \oplus x_2 \oplus \dots \oplus x_n = 0} \vert x_1 x_2 \dots x_n\rangle$$

Po pomiarze odrzucane są słowa o nieparzystej sumie bitów (wyznaczające sprzętowy QBER), a z zaakceptowanych słów parzystych tworzone są:
- **1 strumień publiczny (`S_pub`)** — przeznaczony do publicznych testów statystycznych,
- **$n - 2$ strumienie prywatne (`S_priv_1`, …)** — materiał źródłowy do kondycjonowania kluczy,
- **1 strumień kontrolny (`S_ctrl`)** — usuwany po weryfikacji parzystości w docelowym modelu protokołu.

Aby wyeliminować wpływ asymetrii pojedynczego kubitu fizycznego na konkretną rolę logiczną, role są **losowane niezależnie dla każdego zaakceptowanego słowa** (256-bitowe ziarno z `secrets`, permutacja PCG64) w schemacie *commit–reveal* (skrót SHA-256 ziarna zapisywany w manifeście przed startem kampanii, ujawnienie po jej zakończeniu). Niezależnie analizowane są strumienie fizyczne `S_QB1`–`S_QB5`.

### Procesor IQM Odra 5 i kompilacja bez `SWAP`
- **Architektura QPU:** 9 nadprzewodzących struktur transmonowych w topologii gwiazdy — **5 kubitów obliczeniowych** (`QB1`–`QB5`, indeksy Qiskit `0`–`4`) oraz **4 przestrajalne kubity sprzęgające** (*tunable couplers*). Centralnym kubitem jest **`QB3` (indeks `2`)**, bezpośrednio sprzężony z czterema kubitami peryferyjnymi: `QB1 (0)`, `QB2 (1)`, `QB4 (3)` i `QB5 (4)`. Natywne pary dwukubitowe `CZ`: `(QB1, QB3)`, `(QB2, QB3)`, `(QB3, QB4)`, `(QB3, QB5)`.
- **Sztywna transpilacja (`0 SWAP`):** Kubit parzystości jest na stałe przypisany do centralnego węzła `QB3`, a kompilacja używa `initial_layout = [0, 1, 2, 3, 4]`, `layout_method="trivial"`, `routing_method="none"` i `optimization_level=1`. Automatyczne asercje przerywają uruchomienie przy pojawieniu się jakiejkolwiek bramki `SWAP`, błędnej liczbie bramek `CZ` (wymagane dokładnie $n - 1$ dla `EQ` oraz $0$ dla obwodów kontrolnych) lub parze bez `QB3`. Obwody dla danej kampanii kompilowane są raz i zapisywane w formacie QPY wraz z sumą SHA-256.
- **Środowisko odniesienia:** Python 3.12.14, `qiskit` 2.1.2, `qiskit-aer` 0.17.2, `iqm-client` 36.0.0 (`iqm.qiskit_iqm`), `numpy` 2.5.4, `scipy` 1.18.1, `matplotlib` 3.11.2, `PyYAML` 6.0.3, `python-dotenv` 1.2.4, `pytest` 9.2.0.

---

## 2. Struktura repozytorium

```text
.
├── config/                    # Konfiguracje YAML: backend, Faza 0 oraz kampanie 3Q, 4Q, 5Q
├── eqrng/                     # Pakiet akwizycji i weryfikacji (obwody, transpilacja, dekoder, runner, symulator)
│   └── analysis/              # Moduły analityczne: odczyt, bias/OLS, korelacje, NIST, post-processing, MCV, raporty
├── tests/                     # 66 testów automatycznych (jednostkowe, wektory NIST, runner, pełny potok symulacji)
├── run_phase0.py              # Weryfikacja kolejności bitów (Faza 0)
├── run_campaign.py            # Akwizycja kampanii pomiarowej (QPU lub symulator) z obsługą wznawiania
├── run_analysis.py            # Pełna analiza danych, generowanie tabel LaTeX, wykresów PDF i archiwum
├── uruchom.ipynb              # Notatnik pomocniczy wywołujący skrypty CLI
└── README.md
```

Katalogi `data/`, `results/`, `secrets/` oraz plik `token.env` są wykluczone w `.gitignore` (surowe paczki pomiarowe i wyniki udostępniane są w archiwum wydania z sumą kontrolną SHA-256).

---

## 3. Obwody, kontrola pomiaru i plan kampanii

Wszystkie obwody korzystają z rejestru 5 kubitów i 5 bitów klasycznych z jednoznacznym mapowaniem pomiaru kubitu fizycznego $j$ do bitu klasycznego $j$. Nieużywane kubity nie mają żadnych operacji ani pomiarów.

- **`EQ`** — bramki $H$ na $n - 1$ kubitach sterujących, sekwencja `CX(c_i, QB3)` w kolejności określonej w konfiguracji oraz pomiar aktywnych kubitów.
- **`B_k`** ($k = 0, \dots, 2^n - 1$) — przygotowanie wszystkich stanów bazowych (pełna macierz pomyłek odczytu, w tym korelacje błędów odczytu).
- **`H`** — bramka $H$ na wszystkich $n$ aktywnych kubitach bez bramek dwukubitowych (kontrola kalibracji obrotu).
- **Faza 0** — obwód pusty oraz 5 obwodów z pojedynczą bramką $X$ na każdym kubicie (6 obwodów × 1 000 strzałów), uruchamiana przed kampanią, przy każdym wznowieniu oraz po zakończeniu; wyznacza empiryczną mapę dekodowania bitów.

Każde zadanie (*batch*) przeplata obwody `EQ` z kontrolami w schemacie `[EQ, B0, EQ, B1, …, EQ, B_{2^n-1}, EQ, H]` po **2 000 strzałów na obwód**. Konfiguracje wykonywane są w trybie *round-robin* z deterministyczną kolejnością w rundach (`round_order_seed` w YAML). Dla każdej paczki zapisywana jest pełna kalibracja przed i po wykonaniu (DQA + *quality metric set*, flaga `calibration_changed`), zgodność `counts` z `memory` oraz test dekodera na stanach `B_k`.

| Kampania | Plik YAML | Konfiguracje | Rundy | Paczki | Obwody / paczka | Strzały łącznie | Strzały `EQ` |
|---|---|---|---|---|---|---|---|
| `A_3q` (3Q) | `config/campaign_3q.yaml` | 12 (6 par peryferyjnych × 2 kolejności CNOT) | 6 | 72 | 18 | 2 592 000 | 1 296 000 |
| `C_4q` (4Q) | `config/campaign_4q.yaml` | 8 (4 trójki peryferyjne × kolejność rosnąca/malejąca) | 5 | 40 | 34 | 2 720 000 | 1 360 000 |
| `B_5q` (5Q) | `config/campaign_5q.yaml` | 4 cykliczne kolejności CNOT | 5 | 20 | 66 | 2 640 000 | 1 320 000 |

---

## 4. Wyniki eksperymentalne (14.12.2026)

Wszystkie trzy kampanie wykonano na procesorze IQM Odra 5 (`https://odra5.e-science.pl/cocos`) w ramach jednego zestawu kalibracji (`a842ec33-12c5-4a8e-8f66-363d99fc65d0`), przy 100% paczek ze statusem `ok`, 0 błędach dekodera, 0 niezgodnościach `counts`/`memory` i zgodnej mapie bitów z Fazy 0 na starcie i końcu każdej kampanii.

| Parametr | `A_3q` (3 kubity) | `C_4q` (4 kubity) | `B_5q` (5 kubitów) |
|---|---|---|---|
| Strzały `EQ` / zaakceptowane słowa parzyste | 1 296 000 / 1 208 805 | 1 360 000 / 1 228 798 | 1 320 000 / 1 154 359 |
| QBER łączny (odsetek słów nieparzystych) | **6,73%** | **9,65%** | **12,55%** |
| Udział jedynek w losowych rolach (zakres) | 49,35–49,43% | 49,10–49,17% | 48,65–48,79% |
| Liczba strumieni prywatnych ($n - 2$) | 1 (`S_priv_1`) | 2 (`S_priv_1..2`) | 3 (`S_priv_1..3`) |
| Pula po SHA-256 (`pool_<n>q.bin`, 512 → 256 b) | **75 520 B** (2 360 bloków) | **153 536 B** (4 798 bloków) | **216 384 B** (6 762 bloki) |
| Szybkość puli (czas rzeczywisty / serwer QPU) | 431,2 / 577,9 bit/s | 1 012,6 / 1 120,8 bit/s | 1 506 / 1 630 bit/s |
| Pokrycie progu modelu 894,07 bit/s (czas rzecz.) | 0,48× | 1,13× | 1,68× |

**Główne obserwacje:**
- **Źródła QBER i asymetrii bitowej:** Dominującą składową błędów parzystości jest asymetryczny błąd odczytu $P(0\vert{}1) \approx 2{,}4\text{–}4{,}0\%$ względem $P(1\vert{}0) \approx 0{,}2\text{–}0{,}65\%$, dopełniany przez błędy dwukubitowych bramek `CZ` (zgodność zmierzonego QBER z modelem odczyt + $\sum\varepsilon_{\mathrm{CZ}}$).
- **Wyrównanie ról losowych:** Permutacja ról na poziomie pojedynczych słów sprowadza różnicę udziału jedynek między `S_pub`, `S_priv_i` i `S_ctrl` do maksymalnie `0,15 p.p.`, przy korelacji wzajemnej dla $\text{lag} \neq 0$ mieszczącej się w 95% paśmie szumu białego.
- **Skuteczność post-processingu:** Surowe strumienie z powodu relaksacji $T_1$ i błędów odczytu nie przechodzą testów częstości. Po zastosowaniu ekstrakcji (`XOR-folding 2:1`, korektor von Neumanna lub kondycjonowanie `SHA-256`) wszystkie trzy kampanie zaliczają testy NIST zgodnie z oczekiwanym poziomem istotności $\alpha = 0{,}01$ (łącznie 2 przypadki $p < 0{,}01$ na 908 ocenionych wartości $p$, wobec ok. 9,1 oczekiwanych pod $H_0$).

---

## 5. Metody analizy i testy statystyczne

- **Diagnostyka sprzętowa:** pełne macierze pomyłek odczytu i korekcja NNLS, porównanie `EQ` vs `H` vs przewidywanie z odczytu, analiza niedoboru jedynek per kubit fizyczny / rola / pozycja w kolejności CNOT (testy $z$, Welcha oraz regresja OLS z automatyczną kontrolą zbalansowania planu), jednorodność rund $\chi^2$ i nadrozproszenie między konfiguracjami $\chi^2/\text{df}$, model QBER (odczyt + $\sum\varepsilon_{\mathrm{CZ}}$ z IRB), autokorelacja (`ACF`), korelacja wzajemna (`CCF`) i informacja wzajemna.
- **Wybrane testy oparte na NIST SP 800-22 ($\alpha = 0{,}01$):** wykonywane dla wszystkich strumieni (`S_pub`, każdy `S_priv_i`, `S_ctrl` oraz `S_QB*`) jako test pojedynczy (do $10^6$ bitów), analiza blokowa (kolejne bloki po 12 000 bitów) i analiza wielosekwencyjna ($K \le 100$ okien po 12 000 bitów).
  - *Zaimplementowane (14 testów):* Frequency (Monobit), Block Frequency, Runs, Longest Run of Ones, Binary Matrix Rank, DFT (Spectral), Non-overlapping Template (`000000001`), Overlapping Template, Maurer's Universal, Serial, Approximate Entropy, Cumulative Sums (forward/backward), Random Excursions, Random Excursions Variant.
  - *Pominięty:* Linear Complexity (wysoki koszt algorytmu Berlekampa–Masseya w czystym Pythonie dla pełnego zestawu strumieni i podciągów).
  - *Zasada raportowania:* każdy test niespełniający warunków stosowalności normy (np. $J < 500$ cykli w Random Excursions, $n < 387\,840$ w Maurer's Universal, $K < 55$ w analizie wielosekwencyjnej) oznaczany jest jako `poza zakresem` i nie jest wliczany do zaliczonych.
- **Post-processing i min-entropia:** trzy niezależne ścieżki — korektor von Neumanna, `XOR-folding 2:1` oraz kondycjonowanie `SHA-256 (512 → 256 bitów)`. Dolne ograniczenie min-entropii wyznaczane jest estymatorem MCV (NIST SP 800-90B §6.3.1) z weryfikacją warunku wsadu $H_{\text{in}} \ge 320$ bitów na blok 512-bitowy.
- **Analiza przepływności:** wyznaczanie szybkości generacji puli względem czasu rzeczywistego i czasu wykonania na serwerze QPU w odniesieniu do modelu referencyjnego `894,07 bit/s` (96 B na epokę ML-KEM przy łączu 10 Gb/s i rotacji co 1 GiB).

---

## 6. Uruchomienie i testy oprogramowania

### Konfiguracja dostępu do QPU (opcjonalnie dla trybu `--backend iqm`)
Utwórz w katalogu głównym plik `token.env` (ignorowany przez Git):

```env
IQM_SERVER_URL=[https://odra5.e-science.pl/cocos](https://odra5.e-science.pl/cocos)
IQM_TOKEN=twoj_token_dostepowy
```

### Polecenia CLI

```bash
# 1. Zestaw 66 testów automatycznych (układy, obwody, transpilacja, dekoder, role, NIST, runner, symulacja)
python -m pytest tests -v

# 2. Przebieg na lokalnym symulatorze (zapis do data_sim/ i results_sim/)
python run_phase0.py   --backend sim --sim-preset injected --criterion identification
python run_campaign.py --config config/campaign_3q.yaml --backend sim --sim-preset injected --phase0-criterion identification
python run_analysis.py --campaign-dir data_sim/A_3q --results-dir results_sim

# 3. Przebieg na fizycznym QPU (wymaga jawnej flagi --confirm-qpu; --quick zapisuje do data_quick/)
python run_phase0.py   --backend iqm --confirm-qpu
python run_campaign.py --config config/campaign_3q.yaml --backend iqm --confirm-qpu --quick
python run_campaign.py --config config/campaign_3q.yaml --backend iqm --confirm-qpu
python run_analysis.py --campaign-dir data/A_3q --campaign-dir data/B_5q --campaign-dir data/C_4q --archive data
```

Przerwaną kampanię wznawia się tym samym poleceniem: `CampaignRunner` sprawdza odcisk konfiguracji, wczytuje zapisany plik `circuits.qpy`, odbiera ewentualne zadanie z `pending/` bez ponownego wysyłania i ponawia Fazę 0. Po błędzie dekodera lub niepoprawnym statusie paczki wznowienie wymaga jawnej flagi `--allow-after-failure`.

Kryterium Fazy 0: domyślne `strict` wymaga $\ge 90\%$ strzałów z pojedynczą jedynką na właściwej pozycji; alternatywne `identification` (przyrost $\ge 0{,}30$ względem obwodu pustego, przesłuch $\le 0{,}10$) pozwala identyfikować kolejność bitów przy silniejszym szumie odczytu.

---

## 7. Schemat zapisu danych i ograniczenia

```text
data/<kampania>/
├── campaign_manifest.json          # Plan, konfiguracja i jej odcisk, SHA-256 ziarna ról, dekoder, wersje, commit Git
├── acquisition_log.csv             # Dziennik paczek (wyłącznie dopisywanie + fsync)
├── batch_XXXX.json.gz              # Kompletna paczka: job_id, kalibracja przed/po, counts, memory, czasy, kontrole
├── phase0/                         # Raporty Fazy 0 (start / resume / end)
├── transpiled/                     # circuits.qpy + transpiled_circuits.json (QASM3, głębokość, pary CZ, SHA-256)
├── pending/                        # Tymczasowy zapis job_id po wysłaniu (bezpieczne wznowienie)
├── roles_seed_reveal.json          # Ujawnione ziarno ról po zakończeniu kampanii
└── campaign_summary.json

results/<kampania>/
├── analysis.json                   # Kompletny raport analityczny
├── tables/*.tex                    # 15 automatycznie generowanych tabel LaTeX
├── figures/*.pdf                   # Wykresy diagnostyczne i rozkłady
└── pool_<n>q.bin (+ manifest.json) # Kondycjonowana pula testowa (SHA-256)
```

Polecenie `run_analysis.py ... --archive data` buduje archiwum `EQRNG_dane_<data>.zip` wraz z plikiem sumy kontrolnej `.sha256` (bez `token.env` i nieujawnionych plików z `secrets/`).

### Ograniczenia
- Operator QPU ma wgląd w surowe wyniki pomiarów; wszystkie zebrane dane są jawnymi danymi testowymi.
- Strumień kontrolny i pule `pool_<n>q.bin` udostępniane są wyłącznie dla odtwarzalności badań i nie mogą służyć jako materiał kryptograficzny w systemach produkcyjnych.
- Estymator MCV dostarcza dolnego ograniczenia min-entropii pojedynczego strumienia, lecz nie zastępuje pełnej certyfikacji NIST SP 800-90B.
- Zaliczenie testów statystycznych świadczy o braku wykrytych odchyleń, nie stanowi jednak dowodu losowości kryptograficznej.

---

# Entangled Quantum Random Number Generator (EQRNG) on IQM Odra 5

Implementation, fault-tolerant acquisition pipeline, and experimental evaluation of an **Entangled Quantum Random Number Generator (EQRNG)** in **3-, 4-, and 5-qubit** configurations on the **IQM Spark "Odra 5"** superconducting quantum processor (Wrocław University of Science and Technology). Developed as part of an engineering thesis on hybrid security architectures combining quantum technologies (EQRNG, QKD) with post-quantum cryptography (PQC).

Theoretical foundation:
> J. E. Jacak, W. A. Jacak, W. A. Donderowicz, L. Jacak, *"Quantum random number generators with entanglement for public randomness testing"*, **Scientific Reports** 10, 164 (2020).

---

## 1. Protocol & Hardware Mapping

In EQRNG, an $n$-qubit register ($n \in \{3, 4, 5\}$) is prepared in an even-parity entangled state by applying Hadamard gates to $n - 1$ control qubits followed by $n - 1$ CNOT gates targeting a single parity qubit. Odd-parity measurements are discarded (defining hardware QBER), while accepted even-parity words are split into **1 public stream (`S_pub`)**, **$n - 2$ private streams (`S_priv_1`, …)**, and **1 control stream (`S_ctrl`)**. To prevent per-qubit hardware bias from concentrating in a single protocol role, roles are randomly permuted per accepted word using a 256-bit seed (`secrets` + PCG64) under a SHA-256 commit–reveal scheme; fixed physical-qubit streams (`S_QB1`–`S_QB5`) are analyzed in parallel.

- **QPU Architecture:** IQM Spark "Odra 5" features 9 superconducting transmon elements in a star topology — **5 computational qubits** (`QB1`–`QB5`, Qiskit indices `0`–`4`) and **4 tunable couplers**, with **`QB3` (index `2`)** at the center coupled to peripheral qubits `QB1`, `QB2`, `QB4`, `QB5`.
- **Zero-SWAP Fixed Transpilation:** The parity qubit is pinned to central `QB3` with `initial_layout = [0, 1, 2, 3, 4]`, `layout_method="trivial"`, `routing_method="none"`, and `optimization_level=1`. Strict assertions enforce 0 `SWAP` gates, exact `CZ` counts ($n - 1$ for `EQ`, $0$ for controls), and `QB3` membership in every `CZ` pair. Circuits are transpiled once per campaign and stored as QPY with SHA-256 verification.
- **Tested Environment:** Python 3.12.14, `qiskit` 2.1.2, `qiskit-aer` 0.17.2, `iqm-client` 36.0.0 (`iqm.qiskit_iqm`), `numpy` 2.5.4, `scipy` 1.18.1, `matplotlib` 3.11.2, `PyYAML` 6.0.3, `python-dotenv` 1.2.4, `pytest` 9.2.0.

## 2. Circuits & Campaign Plan

Every circuit uses 5 qubits and 5 classical bits (physical qubit $j \to$ clbit $j$); idle qubits remain untouched and unmeasured:
- **`EQ`** — $H$ on controls, `CX(c_i, QB3)` in configured order, active measurements.
- **`B_k`** ($k = 0, \dots, 2^n - 1$) — full computational basis set (readout confusion matrix).
- **`H`** — $H$ on all $n$ active qubits without two-qubit gates (single-qubit rotation control).
- **Phase 0** — empty circuit + single-$X$ circuits on each qubit (6 circuits × 1,000 shots) executed at start, resume, and end to derive and verify the empirical bit-order decoder map.

Each batch interleaves `[EQ, B0, EQ, B1, …, EQ, B_{2^n-1}, EQ, H]` at 2,000 shots per circuit in deterministic round-robin order (`round_order_seed`), logging full pre/post calibration snapshots, `counts`/`memory` consistency, and per-batch `B_k` decoder checks.

## 3. Experimental Summary (14.12.2026)

All campaigns ran on calibration set `a842ec33-12c5-4a8e-8f66-363d99fc65d0` with 100% `ok` batches, zero calibration changes, zero decoder failures, and matching start/end Phase 0 bit maps:

| Campaign | Configs × Rounds (Batches) | `EQ` Shots / Accepted | QBER | Private Streams | SHA-256 Pool (`pool_<n>q.bin`) | Pool Rate (Wall / Server) |
|---|---|---|---|---|---|---|
| `A_3q` (3Q) | 12 × 6 (72) | 1,296,000 / 1,208,805 | **6.73%** | 1 | **75,520 B** (2,360 blocks) | 431.2 / 577.9 bit/s |
| `C_4q` (4Q) | 8 × 5 (40) | 1,360,000 / 1,228,798 | **9.65%** | 2 | **153,536 B** (4,798 blocks) | 1,012.6 / 1,120.8 bit/s |
| `B_5q` (5Q) | 4 × 5 (20) | 1,320,000 / 1,154,359 | **12.55%** | 3 | **216,384 B** (6,762 blocks) | 1,506 / 1,630 bit/s |

Across all 36 post-processed role streams (von Neumann, XOR-folding 2:1, SHA-256 512→256), only 2 out of 908 evaluated p-values fell below $\alpha = 0.01$ (expected $\approx 9.1$ under $H_0$), while all out-of-range tests are explicitly flagged and excluded from pass counts.

## 4. Analysis, Running & Testing

- **Statistical suite:** 14 selected tests based on NIST SP 800-22 ($\alpha = 0.01$; Linear Complexity omitted due to pure-Python Berlekamp–Massey runtime across all streams/sub-blocks), single-stream, 12,000-bit block frequency, and multi-sequence ($K \le 100$) evaluations, MCV min-entropy lower bound (NIST SP 800-90B §6.3.1), full readout confusion matrices + NNLS mitigation, QBER model (readout + $\sum\varepsilon_{\mathrm{CZ}}$ from IRB), OLS diagnostics with design-balance checks, ACF/CCF, and throughput vs. the 894.07 bit/s reference model.
- **Usage:** See the CLI commands in Section 6 above (`python -m pytest tests -v` executes all 66 automated tests; `--backend sim` runs locally without QPU access; `--backend iqm` requires `token.env` and `--confirm-qpu`).

## 5. Limitations

- The QPU operator observes raw measurement outcomes; all datasets are public test data.
- Control streams and conditioned pools (`pool_<n>q.bin`) are published strictly for reproducibility and must not be used as production cryptographic material.
- MCV min-entropy estimation is not a full NIST SP 800-90B validation, and passing statistical tests does not constitute a proof of cryptographic randomness.
