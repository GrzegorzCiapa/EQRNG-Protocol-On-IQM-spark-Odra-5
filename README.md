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
