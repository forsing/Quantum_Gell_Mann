# Quantum_Gell_Mann 



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Quantum Gell-Mann V1
Loto 7/39

OSNOVNA IDEJA

    Rekonstrukcija nedostajućih stanja pomoću naučene
    strukture i simetrije.

    Inspiracija:
        Gell-Mann
        SU(3)
        Simetrična reprezentacija
        Schwinger bosons
        Kvantna evolucija amplituda

    Ovo je moja prediktivna adaptacija matematičke strukture.
    Ne pretpostavlja se fizičko ponašanje Loto brojeva.

STRUKTURA STANJA

    Svaki broj pripada jednoj od tri promenljive klase.

    A:
        Brojevi prisutni u poslednjem poznatom kolu.

    B:
        Brojevi prisutni u pretposlednjem kolu,
        ali odsutni u poslednjem kolu.

    C:
        Brojevi odsutni iz oba prethodna kola.

    Kandidat se opisuje okupacionim stanjem:

        |a, b, c>

    gde važi:

        a + b + c = 7

    Broj mogućih stanja:

        C(7 + 3 - 1, 3 - 1) = 36.

    Stanja čine trougaonu strukturu simetrične
    reprezentacije SU(3).

    Klase zavise od konkretne istorije.
    Nema unapred propisanih zona brojeva.
    Nema unapred određenog broja elemenata po klasi.

KVANTNI DEO

    Šest kubita daje 64 bazna stanja.
    Aktivno je 36 stanja.

    Sedam objekata sa tri moguća unutrašnja stanja
    predstavljeno je u komprimovanom simetričnom prostoru.

    Ne formira se puni tenzorski proizvod registara.

    Generator prelaza:

        E_ij |n> =
            sqrt((n_i + 1) * n_j)
            |n + e_i - e_j>

    Hamiltonijan kombinuje hermitske generatore:

        E_ij + E_ji

    i dijagonalne Cartanove generatore.

    Koeficijenti se uče iz istorijskih odnosa
    okupacionih stanja.

    Qiskit izvršava:

        U(t) = exp(-i * t * H)

    Izlazna raspodela:

        Q(s) = |<s|U(t)|psi>|^2

    Stanje koje ranije nije opaženo može dobiti
    amplitudu preko kvantne evolucije.

    Nema projekcije amplituda u 7 x 39.
    Nema matrice W.
    Nema Ridge sloja.
    Nema klasifikatora.
    Nema slučajnog merenja.

UČENJE

    Uči se:
        globalna raspodela okupacionih stanja;
        uslovna raspodela prema prethodnom preklapanju;
        odnos između okupacionih komponenti;
        istorijska zavisnost ulaznih i izlaznih brojeva.

    Procena poznatih stanja koristi stvarne istorijske podatke.
    Ne dodaje se uniformna ili normalna raspodela stanja.

    Za procenu binarnih uslovnih događaja koriste se
    Jeffreysovi pseudobrojevi 0.5.

ZAJEDNIČKA RASPODELA

    Kvantni deo određuje masu okupacionog stanja.

    Unutar svake klase model uči pozitivne odnose
    prisustva brojeva prema prethodnom kolu.

    Za klasu G i broj izabranih elemenata k:

        Z_G(k) = sum_{T subset G, |T|=k} proizvod_i_u_T r_i

    Za kombinaciju S sa okupacionim stanjem (a,b,c):

        P(S) = Q(a,b,c)
               * proizvod_i_u_S r_i
               / (Z_A(a) * Z_B(b) * Z_C(c))

    Z_G se računa preko elementarnih simetričnih polinoma.

    Kvantna masa normalizuje se samo na fizički mogućim
    okupacionim stanjima trenutnih klasa.

    Celokupna raspodela obuhvata sve kombinacije 7/39
    koje imaju pozitivnu modelnu masu.

DEKODIRANJE

    Za svako okupaciono stanje formira se najbolji
    izbor elemenata bogatijih naučenim odnosima.

    Alternativne kombinacije obilaze se deterministički
    preko prioritetnog reda.

    Koristi se tačan maksimum dozvoljene raspodele.
    Nema ograničenog beam search pristupa.

    Najviše četiri uzastopna broja.

    Nema slučajnog generisanja, dopunjavanja,
    zaokruživanja ili popravljanja duplikata.

HRONOLOGIJA

    Prvih 70% prelaza: trening.
    Sledećih 15%: validacija.
    Poslednjih 15%: odvojeni test.

    Parametri se biraju isključivo na validaciji.
    Za test se model uči na prvih 85% prelaza.
    Za NEXT se model uči na svih N - 1 prelaza.

    Model ostaje zamrznut tokom svakog evaluacionog bloka.
    Istorijski ulaz koristi samo tada poznata kola.

OGRANIČENJE

    Neposredni kontekst koristi poslednja dva poznata kola.
    Završno učenje obuhvata celu raspoloživu istoriju.

    SU(3) struktura opisuje odnose tri istorijske klase.
    Ne modeluje svaku proizvoljnu interakciju sedam brojeva.

PROVERE

    Ugrađene provere se izvršavaju pri pokretanju fajla.

OKRUŽENJE

    Python 3.11
    NumPy
    Qiskit 1.4.4
    Lokalna Statevector simulacija
    Apple M1, 16 GB RAM
"""

import hashlib
import heapq
import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import HamiltonianGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



DETAILS = False

NUMBER_COUNT = 39
PICK_COUNT = 7
MAX_CONSECUTIVE = 4

N_QUBITS = 6
QUANTUM_DIMENSION = 2 ** N_QUBITS

TRAIN_FRACTION = 0.70
VALID_END_FRACTION = 0.85
MIN_DRAWS = 100

# Parametri se biraju samo na validaciji.
EVOLUTION_GRID = (
    0.10,
    0.30,
    0.70,
    1.30,
    2.30,
)

CONTEXT_GRID = (
    8.0,
    32.0,
    128.0,
)

RELATION_GRID = (
    0.25,
    0.50,
    1.00,
)

OCCUPATIONS = np.asarray(
    [
        (a, b, PICK_COUNT - a - b)
        for a in range(PICK_COUNT + 1)
        for b in range(PICK_COUNT - a + 1)
    ],
    dtype=np.int64,
)

STATE_COUNT = len(OCCUPATIONS)

STATE_INDEX = {
    tuple(int(value) for value in row): index
    for index, row in enumerate(OCCUPATIONS)
}

CONTEXT_COUNT = PICK_COUNT + 1


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_draws(path):
    """
    Učitavanje CSV bez zaglavlja.
    Redosled kola se ne menja.
    """
    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()

            if not text:
                continue

            fields = re.split(r"[,;\s]+", text)
            fields = [item.strip('"') for item in fields]

            require(
                len(fields) == PICK_COUNT,
                f"{path.name}, red {line_number}: očekivano je 7 brojeva.",
            )

            require(
                all(
                    re.fullmatch(r"[+-]?\d+", item)
                    for item in fields
                ),
                f"{path.name}, red {line_number}: neispravan ceo broj.",
            )

            numbers = tuple(
                int(item) for item in fields
            )

            require(
                all(
                    1 <= number <= NUMBER_COUNT
                    for number in numbers
                ),
                f"{path.name}, red {line_number}: broj van opsega 1–39.",
            )

            require(
                len(set(numbers)) == PICK_COUNT,
                f"{path.name}, red {line_number}: ponovljen broj.",
            )

            # Sortiranje važi samo unutar kola.
            rows.append(sorted(numbers))

    require(
        len(rows) >= MIN_DRAWS,
        f"{path.name}: potrebno je najmanje {MIN_DRAWS} kola.",
    )

    return np.asarray(rows, dtype=np.int64)


def longest_run(numbers):
    if len(numbers) == 0:
        return 0

    longest = 1
    current = 1

    for left, right in zip(numbers[:-1], numbers[1:]):
        if right == left + 1:
            current += 1
        else:
            current = 1

        longest = max(longest, current)

    return longest


def binary_draws(draws):
    bits = np.zeros(
        (len(draws), NUMBER_COUNT),
        dtype=np.int8,
    )

    np.put_along_axis(
        bits,
        draws - 1,
        1,
        axis=1,
    )

    require(
        np.all(bits.sum(axis=1) == PICK_COUNT),
        "Binarno kodiranje nije sačuvalo sedam brojeva.",
    )

    return bits


def make_contexts(bits):
    """
    Kontekst t koristi samo kola do t.

    Za prvo kolo ne postoji pretposlednje kolo.
    Klasa B je tada prazna.

    Time se čuva i prvi raspoloživi istorijski prelaz.
    """
    n = len(bits)

    previous = np.zeros_like(bits)
    previous[1:] = bits[:-1]

    current_presence = bits == 1
    previous_presence = previous == 1

    groups = np.full(
        (n, NUMBER_COUNT),
        2,
        dtype=np.int8,
    )

    groups[
        previous_presence & ~current_presence
    ] = 1

    groups[current_presence] = 0

    overlap = np.sum(
        current_presence & previous_presence,
        axis=1,
    ).astype(np.int64)

    # Posebno početno stanje bez lažnog pretposlednjeg kola.
    # Zbog prazne klase B početni kontekst koristi kapacitet
    # jednak slučaju potpunog preklapanja.
    overlap[0] = PICK_COUNT

    capacities = np.stack(
        [
            np.sum(groups == group, axis=1)
            for group in range(3)
        ],
        axis=1,
    ).astype(np.int64)

    require(
        np.all(capacities.sum(axis=1) == NUMBER_COUNT),
        "Istorijske klase ne obuhvataju sve brojeve.",
    )

    require(
        np.all(capacities[:, 0] == PICK_COUNT),
        "Klasa poslednjeg kola nema sedam elemenata.",
    )

    return groups, overlap, capacities


def target_occupations(groups, bits):
    """
    Za prelaz t računa okupaciju stvarnog kola t+1
    u klasama poznatim u trenutku t.
    """
    target_bits = bits[1:]

    counts = np.stack(
        [
            np.sum(
                (groups[:-1] == group) * target_bits,
                axis=1,
            )
            for group in range(3)
        ],
        axis=1,
    ).astype(np.int64)

    require(
        np.all(counts.sum(axis=1) == PICK_COUNT),
        "Ciljno okupaciono stanje nije ispravno.",
    )

    indices = np.asarray(
        [
            STATE_INDEX[tuple(int(value) for value in row)]
            for row in counts
        ],
        dtype=np.int64,
    )

    return counts, indices


def exchange_generator(destination, source):
    """
    Schwingerov operator E_ij = a_i^dagger a_j.
    """
    matrix = np.zeros(
        (STATE_COUNT, STATE_COUNT),
        dtype=np.complex128,
    )

    for column, state in enumerate(OCCUPATIONS):
        if state[source] == 0:
            continue

        following = state.copy()

        following[destination] += 1
        following[source] -= 1

        row = STATE_INDEX[
            tuple(int(value) for value in following)
        ]

        matrix[row, column] = math.sqrt(
            (int(state[destination]) + 1)
            * int(state[source])
        )

    return matrix


def build_generators():
    """
    Osam generatora SU(3) u simetričnoj reprezentaciji
    sa ukupnom okupacijom sedam.
    """
    e01 = exchange_generator(0, 1)
    e10 = exchange_generator(1, 0)

    e02 = exchange_generator(0, 2)
    e20 = exchange_generator(2, 0)

    e12 = exchange_generator(1, 2)
    e21 = exchange_generator(2, 1)

    n0 = OCCUPATIONS[:, 0].astype(np.float64)
    n1 = OCCUPATIONS[:, 1].astype(np.float64)
    n2 = OCCUPATIONS[:, 2].astype(np.float64)

    generators = (
        e01 + e10,
        -1j * (e01 - e10),
        np.diag(n0 - n1).astype(np.complex128),
        e02 + e20,
        -1j * (e02 - e20),
        e12 + e21,
        -1j * (e12 - e21),
        np.diag(
            (n0 + n1 - 2.0 * n2) / math.sqrt(3.0)
        ).astype(np.complex128),
    )

    for generator in generators:
        require(
            np.allclose(
                generator,
                generator.conj().T,
                atol=1e-12,
            ),
            "SU(3) generator nije hermitski.",
        )

        require(
            abs(np.trace(generator)) < 1e-10,
            "SU(3) generator nema nulti trag.",
        )

    return generators


@dataclass
class LearnedStructure:
    global_probability: np.ndarray
    context_counts: np.ndarray
    context_totals: np.ndarray
    relationship_log_odds: np.ndarray
    hamiltonian: np.ndarray
    transition_count: int


def fit_structure(
    bits,
    occupancy_counts,
    occupancy_indices,
    overlap,
    transition_count,
    generators,
):
    """
    Uči strukturu isključivo iz prvih zadatih prelaza.
    """
    require(
        2 <= transition_count < len(bits),
        "Neispravan broj istorijskih prelaza.",
    )

    observed = occupancy_counts[
        :transition_count
    ].astype(np.float64)

    observed_indices = occupancy_indices[
        :transition_count
    ]

    contexts = overlap[:transition_count]

    global_counts = np.bincount(
        observed_indices,
        minlength=STATE_COUNT,
    ).astype(np.float64)

    global_probability = (
        global_counts / transition_count
    )

    context_counts = np.zeros(
        (CONTEXT_COUNT, STATE_COUNT),
        dtype=np.float64,
    )

    np.add.at(
        context_counts,
        (contexts, observed_indices),
        1.0,
    )

    context_totals = context_counts.sum(axis=1)

    require(
        int(context_totals.sum()) == transition_count,
        "Nisu obuhvaćena sva istorijska stanja.",
    )

    # Okupacioni momenti.
    mean = observed.mean(axis=0)

    centered = observed - mean

    covariance = (
        centered.T @ centered
    ) / transition_count

    # Orijentisani istorijski momenti.
    # Svi parovi vremenski pripadaju trening delu.
    previous_state = observed[:-1]
    following_state = observed[1:]

    previous_centered = (
        previous_state - previous_state.mean(axis=0)
    )

    following_centered = (
        following_state - following_state.mean(axis=0)
    )

    temporal = (
        previous_centered.T @ following_centered
    ) / len(previous_state)

    direction = 0.5 * (
        temporal - temporal.T
    )

    # Jačina prelaza potiče iz kovarijanse i vremenskih odnosa.
    # Ne uvodi se fiksna geometrija numeričkih zona.
    coefficients = np.asarray(
        [
            covariance[0, 1],
            direction[0, 1],
            (mean[0] - mean[1]) / PICK_COUNT,
            covariance[0, 2],
            direction[0, 2],
            covariance[1, 2],
            direction[1, 2],
            (
                mean[0] + mean[1] - 2.0 * mean[2]
            ) / (math.sqrt(3.0) * PICK_COUNT),
        ],
        dtype=np.float64,
    )

    hamiltonian = np.zeros(
        (STATE_COUNT, STATE_COUNT),
        dtype=np.complex128,
    )

    for coefficient, generator in zip(
        coefficients,
        generators,
    ):
        hamiltonian += coefficient * generator

    require(
        np.allclose(
            hamiltonian,
            hamiltonian.conj().T,
            atol=1e-10,
        ),
        "Naučeni Hamiltonijan nije hermitski.",
    )

    spectral_radius = float(
        np.max(
            np.abs(
                np.linalg.eigvalsh(hamiltonian)
            )
        )
    )

    require(
        spectral_radius > 1e-12,
        "Istorija ne daje netrivijalan Hamiltonijan.",
    )

    # Spektralna normalizacija za poređenje vremena evolucije.
    hamiltonian /= spectral_radius

    # Učenje odnosa između prisustva u prethodnom
    # i prisustva u narednom kolu.
    previous_bits = bits[
        :transition_count
    ].astype(np.float64)

    next_bits = bits[
        1:transition_count + 1
    ].astype(np.float64)

    exposures = previous_bits.sum(axis=0)

    joint_counts = (
        previous_bits.T @ next_bits
    )

    # Jeffreysova stabilizacija binarnog događaja.
    conditional_probability = (
        joint_counts + 0.5
    ) / (
        exposures[:, None] + 1.0
    )

    relationship_log_odds = (
        np.log(conditional_probability)
        - np.log1p(-conditional_probability)
    )

    require(
        np.isfinite(relationship_log_odds).all(),
        "Naučeni odnosi sadrže neispravne vrednosti.",
    )

    return LearnedStructure(
        global_probability=global_probability,
        context_counts=context_counts,
        context_totals=context_totals,
        relationship_log_odds=relationship_log_odds,
        hamiltonian=hamiltonian,
        transition_count=transition_count,
    )


class QuantumGellMann:
    """
    Komprimovana kvantna evolucija okupacionih stanja.

    Qiskit računa HamiltonianGate i Operator.
    Statevector se neposredno koristi za završnu predikciju.
    """

    def __init__(self, hamiltonian, evolution_time):
        padded = np.zeros(
            (
                QUANTUM_DIMENSION,
                QUANTUM_DIMENSION,
            ),
            dtype=np.complex128,
        )

        padded[
            :STATE_COUNT,
            :STATE_COUNT,
        ] = hamiltonian

        self.circuit = QuantumCircuit(N_QUBITS)

        self.circuit.append(
            HamiltonianGate(
                padded,
                float(evolution_time),
            ),
            range(N_QUBITS),
        )

        self.operator = np.asarray(
            Operator(self.circuit).data,
            dtype=np.complex128,
        )

        require(
            np.allclose(
                self.operator.conj().T @ self.operator,
                np.eye(QUANTUM_DIMENSION),
                atol=1e-9,
                rtol=0.0,
            ),
            "Qiskit operator nije unitaran.",
        )

        require(
            np.allclose(
                self.operator[STATE_COUNT:, :STATE_COUNT],
                0.0,
                atol=1e-11,
            ),
            "Kvantna evolucija ulazi u neaktivna stanja.",
        )

        self.active_operator = self.operator[
            :STATE_COUNT,
            :STATE_COUNT,
        ]

    @staticmethod
    def initial_states(model, context_strength):
        """
        Uslovna raspodela poznatih okupacionih stanja.

        Slabo zastupljeni konteksti oslanjaju se
        na globalnu naučenu raspodelu.
        """
        probability = (
            model.context_counts
            + context_strength
            * model.global_probability[None, :]
        ) / (
            model.context_totals[:, None]
            + context_strength
        )

        require(
            np.all(probability >= 0.0)
            and np.allclose(
                probability.sum(axis=1),
                1.0,
                atol=1e-11,
            ),
            "Početno amplitudno stanje nije ispravno.",
        )

        return np.sqrt(
            probability
        ).astype(np.complex128)

    @staticmethod
    def condition_on_capacity(
        raw_probability,
        capacities,
    ):
        """
        Uklanja samo matematički nemoguća stanja.

        Primer:
            Ako klasa B ima dva broja,
            nije moguće iz nje izabrati tri broja.
        """
        raw_probability = np.atleast_2d(
            raw_probability
        )

        capacities = np.atleast_2d(
            capacities
        )

        require(
            len(raw_probability) == len(capacities),
            "Kapaciteti nisu usklađeni sa raspodelom.",
        )

        possible = np.all(
            OCCUPATIONS[None, :, :]
            <= capacities[:, None, :],
            axis=2,
        )

        probability = np.where(
            possible,
            raw_probability,
            0.0,
        )

        mass = probability.sum(
            axis=1,
            keepdims=True,
        )

        require(
            np.all(mass > 1e-14),
            "Moguća okupaciona stanja nemaju dovoljnu masu.",
        )

        probability /= mass

        require(
            np.allclose(
                probability.sum(axis=1),
                1.0,
                atol=1e-11,
            ),
            "Uslovna kvantna raspodela nije normalizovana.",
        )

        return probability

    def probability_table(self, model, context_strength):
        """
        Grupni račun svih osam istorijskih konteksta.
        """
        initial = self.initial_states(
            model,
            context_strength,
        )

        output = (
            initial @ self.active_operator.T
        )

        raw = np.abs(output) ** 2

        require(
            np.allclose(
                raw.sum(axis=1),
                1.0,
                atol=1e-9,
            ),
            "Qiskit evolucija nije sačuvala normu.",
        )

        capacities = np.asarray(
            [
                (
                    PICK_COUNT,
                    PICK_COUNT - overlap,
                    NUMBER_COUNT - 2 * PICK_COUNT + overlap,
                )
                for overlap in range(CONTEXT_COUNT)
            ],
            dtype=np.int64,
        )

        return self.condition_on_capacity(
            raw,
            capacities,
        )

    def direct_next(
        self,
        model,
        context_strength,
        context,
        capacities,
    ):
        """
        Direktna Statevector simulacija za NEXT.
        """
        initial_states = self.initial_states(
            model,
            context_strength,
        )

        prepared = np.zeros(
            QUANTUM_DIMENSION,
            dtype=np.complex128,
        )

        prepared[:STATE_COUNT] = initial_states[
            int(context)
        ]

        state = Statevector(prepared).evolve(
            self.circuit
        )

        leakage = float(
            np.sum(
                np.abs(state.data[STATE_COUNT:]) ** 2
            )
        )

        require(
            leakage < 1e-12,
            "Završno stanje ima masu izvan aktivnog prostora.",
        )

        raw = np.abs(
            state.data[:STATE_COUNT]
        ) ** 2

        return self.condition_on_capacity(
            raw[None, :],
            np.asarray(capacities)[None, :],
        )[0]


def relation_scores(
    model,
    previous_draws,
    groups,
    relation_strength,
):
    """
    Uslovni odnosi konkretnih brojeva prema prethodnom kolu.

    Za svaki broj kandidat kombinuju se logaritamski odnosi
    sedam istorijskih uslovnih događaja.

    Oduzimanje maksimuma unutar pojedinačne klase
    ne menja raspodelu pri fiksnoj okupaciji te klase.
    """
    previous_draws = np.atleast_2d(
        previous_draws
    )

    groups = np.atleast_2d(groups)

    scores = np.mean(
        model.relationship_log_odds[
            previous_draws - 1
        ],
        axis=1,
    )

    scores *= relation_strength

    for group in range(3):
        selected = groups == group

        maximum = np.max(
            np.where(
                selected,
                scores,
                -np.inf,
            ),
            axis=1,
        )

        maximum = np.where(
            np.isfinite(maximum),
            maximum,
            0.0,
        )

        scores -= (
            selected * maximum[:, None]
        )

    require(
        np.isfinite(scores).all(),
        "Uslovni odnosi nisu konačni.",
    )

    return scores


def elementary_polynomials(
    scores,
    groups,
    pick_count=PICK_COUNT,
):
    """
    Za svaku klasu računa sve elementarne simetrične polinome
    reda 0..pick_count.

    F_G(x) = proizvod_i_u_G (1 + exp(score_i) * x)

    Koeficijent uz x^k jednak je zbiru masa svih
    k-elementnih podskupova klase G.
    """
    scores = np.atleast_2d(
        np.asarray(scores, dtype=np.float64)
    )

    groups = np.atleast_2d(
        np.asarray(groups, dtype=np.int64)
    )

    batch, n = scores.shape

    require(
        groups.shape == scores.shape,
        "Neusklađene klase i odnosi.",
    )

    weights = np.exp(scores)

    polynomials = np.zeros(
        (batch, 3, pick_count + 1),
        dtype=np.float64,
    )

    polynomials[:, :, 0] = 1.0

    for group in range(3):
        coefficients = polynomials[:, group, :]

        for position in range(n):
            candidate = np.where(
                groups[:, position] == group,
                weights[:, position],
                0.0,
            )

            # Kopija sprečava ponovljeni izbor istog broja.
            previous = coefficients[:, :-1].copy()

            coefficients[:, 1:] += (
                previous * candidate[:, None]
            )

    require(
        np.isfinite(polynomials).all()
        and np.all(polynomials >= 0.0),
        "Neispravni simetrični polinomi.",
    )

    require(
        np.allclose(
            polynomials[:, :, 0],
            1.0,
            atol=1e-12,
        ),
        "Polinom nultog reda nije jednak jedan.",
    )

    return polynomials


def selected_log_normalizers(
    polynomials,
    target_counts,
):
    n = len(polynomials)

    rows = np.arange(n)
    result = np.zeros(n, dtype=np.float64)

    for group in range(3):
        mass = polynomials[
            rows,
            group,
            target_counts[:, group],
        ]

        require(
            np.all(mass > 0.0),
            "Stvarna kombinacija nema pozitivan normalizator.",
        )

        result += np.log(mass)

    return result


@dataclass
class Metrics:
    count: int
    nll: float
    occupation_brier: float
    zero_mass: int


def evaluate_grid(
    model,
    draws,
    groups,
    overlap,
    target_counts,
    target_indices,
    start,
    stop,
    evolution_grid,
    context_grid,
    relation_grid,
):
    """
    Hronološka evaluacija zamrznutog modela.

    Nijedno buduće kolo ne učestvuje u učenju parametara
    ovog evaluacionog bloka.
    """
    previous_draws = draws[start:stop]
    actual_draws = draws[start + 1:stop + 1]

    input_groups = groups[start:stop]
    input_contexts = overlap[start:stop]

    actual_counts = target_counts[start:stop]
    actual_indices = target_indices[start:stop]

    n = len(previous_draws)
    rows = np.arange(n)

    require(
        n > 0
        and model.transition_count == start,
        "Neispravan hronološki evaluacioni blok.",
    )

    # Odvojena komponenta konkretnih brojeva unutar klasa.
    relation_losses = {}

    for relation_strength in relation_grid:
        scores = relation_scores(
            model,
            previous_draws,
            input_groups,
            relation_strength,
        )

        polynomials = elementary_polynomials(
            scores,
            input_groups,
        )

        log_normalizers = selected_log_normalizers(
            polynomials,
            actual_counts,
        )

        selected_scores = np.take_along_axis(
            scores,
            actual_draws - 1,
            axis=1,
        ).sum(axis=1)

        losses = (
            log_normalizers - selected_scores
        )

        require(
            np.isfinite(losses).all()
            and np.min(losses) >= -1e-8,
            "Neispravna greška uslovnog izbora brojeva.",
        )

        relation_losses[relation_strength] = losses

    results = {}

    for evolution_time in evolution_grid:
        quantum = QuantumGellMann(
            model.hamiltonian,
            evolution_time,
        )

        for context_strength in context_grid:
            table = quantum.probability_table(
                model,
                context_strength,
            )

            probability = table[input_contexts]

            selected = probability[
                rows,
                actual_indices,
            ]

            zero_mass = int(
                np.count_nonzero(selected == 0.0)
            )

            with np.errstate(divide="ignore"):
                structural_losses = -np.log(selected)

            brier = (
                np.sum(
                    probability ** 2,
                    axis=1,
                )
                - 2.0 * selected
                + 1.0
            )

            require(
                np.isfinite(brier).all()
                and np.min(brier) >= -1e-9
                and np.max(brier) <= 2.0 + 1e-9,
                "Neispravna Brier greška okupacionih stanja.",
            )

            for relation_strength in relation_grid:
                total_losses = (
                    structural_losses
                    + relation_losses[relation_strength]
                )

                require(
                    not np.isnan(total_losses).any()
                    and np.min(total_losses) >= -1e-8,
                    "Neispravna zajednička NLL greška.",
                )

                key = (
                    float(evolution_time),
                    float(context_strength),
                    float(relation_strength),
                )

                results[key] = Metrics(
                    count=n,
                    nll=float(np.mean(total_losses)),
                    occupation_brier=float(np.mean(brier)),
                    zero_mass=zero_mass,
                )

    return results


def print_metrics(label, metrics):
    print(
        f"{label}: NLL {metrics.nll:.6f}"
        f" | Brier stanja {metrics.occupation_brier:.6f}"
        f" | kola {metrics.count}"
    )

    if metrics.zero_mass:
        print(
            f"{label}: nulta masa stvarnog stanja "
            f"{metrics.zero_mass} puta."
        )


@dataclass
class MapResult:
    numbers: np.ndarray
    occupation: tuple
    log_probability: float
    visited: int


def tuple_numbers(
    indices,
    ordered_members,
):
    selected = []

    for group in range(3):
        members = ordered_members[group]

        for position in indices[group]:
            selected.append(
                int(members[position])
            )

    return np.asarray(
        sorted(selected),
        dtype=np.int64,
    )


def candidate_score(
    indices,
    ordered_members,
    scores,
    structural_score,
):
    terms = [float(structural_score)]

    for group in range(3):
        members = ordered_members[group]

        for position in indices[group]:
            number = int(members[position])
            terms.append(
                float(scores[number - 1])
            )

    return math.fsum(terms)


def decode_maximum(
    quantum_probability,
    groups,
    scores,
    max_run=MAX_CONSECUTIVE,
):
    """
    Globalni maksimum na svim mogućim okupacionim stanjima.

    Za svako stanje:

        1. Rangira se lokalni odnos članova svake klase.
        2. Formira se najbolji k-elementni podskup klase.
        3. Kandidati se obrađuju preko zajedničkog prioriteta.
        4. Ako kandidat krši dozvoljenu dužinu niza,
           generišu se njegovi sledeći slabiji susedi.

    Svaka zamena može samo zadržati ili smanjiti masu.

    Svaki k-elementni sabrani izbor može se dobiti
    povećavanjem koordinata početnog izbora.

    Prva dozvoljena kombinacija izvučena iz reda
    ima globalno najveću dozvoljenu masu.
    """
    groups = np.asarray(
        groups,
        dtype=np.int64,
    )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    quantum_probability = np.asarray(
        quantum_probability,
        dtype=np.float64,
    )

    require(
        quantum_probability.shape == (STATE_COUNT,)
        and np.isfinite(quantum_probability).all()
        and np.all(quantum_probability >= 0.0)
        and np.isclose(
            quantum_probability.sum(),
            1.0,
            atol=1e-10,
        ),
        "Neispravna okupaciona raspodela dekodera.",
    )

    require(
        scores.shape == groups.shape,
        "Neispravne dimenzije skorova dekodera.",
    )

    ordered_members = []

    for group in range(3):
        members = np.flatnonzero(
            groups == group
        ) + 1

        order = np.lexsort(
            (
                members,
                -scores[members - 1],
            )
        )

        ordered_members.append(
            members[order]
        )

    capacities = np.asarray(
        [
            len(members)
            for members in ordered_members
        ],
        dtype=np.int64,
    )

    polynomials = elementary_polynomials(
        scores,
        groups,
    )[0]

    possible = np.all(
        OCCUPATIONS <= capacities[None, :],
        axis=1,
    )

    require(
        np.all(
            quantum_probability[~possible] <= 1e-13
        ),
        "Kvantna raspodela sadrži nemoguća stanja.",
    )

    # Nezavisna provera ukupne mase.
    normalization_terms = []

    queue = []
    seen = set()

    structural_scores = {}

    for state_index, occupation in enumerate(OCCUPATIONS):
        if not possible[state_index]:
            continue

        state_mass = float(
            quantum_probability[state_index]
        )

        if state_mass <= 0.0:
            continue

        occupation = tuple(
            int(value) for value in occupation
        )

        factors = [
            float(
                polynomials[
                    group,
                    occupation[group],
                ]
            )
            for group in range(3)
        ]

        require(
            all(value > 0.0 for value in factors),
            "Pozitivno stanje nema pozitivan normalizator.",
        )

        structural_score = (
            math.log(state_mass)
            - math.fsum(
                math.log(value)
                for value in factors
            )
        )

        structural_scores[state_index] = structural_score

        normalization_terms.append(
            math.exp(structural_score)
            * math.prod(factors)
        )

        initial_indices = tuple(
            tuple(range(occupation[group]))
            for group in range(3)
        )

        score = candidate_score(
            initial_indices,
            ordered_members,
            scores,
            structural_score,
        )

        key = (
            state_index,
            initial_indices,
        )

        seen.add(key)

        heapq.heappush(
            queue,
            (
                -score,
                state_index,
                initial_indices,
            ),
        )

    total_mass = math.fsum(normalization_terms)

    require(
        np.isclose(
            total_mass,
            1.0,
            atol=1e-9,
            rtol=0.0,
        ),
        "Zajednička raspodela nije normalizovana.",
    )

    visited = 0

    while queue:
        negative_score, state_index, indices = (
            heapq.heappop(queue)
        )

        score = -negative_score
        visited += 1

        numbers = tuple_numbers(
            indices,
            ordered_members,
        )

        require(
            len(numbers) == PICK_COUNT
            and len(np.unique(numbers)) == PICK_COUNT,
            "Kandidat nema sedam različitih brojeva.",
        )

        if longest_run(numbers) <= max_run:
            occupation = tuple(
                int(value)
                for value in OCCUPATIONS[state_index]
            )

            reconstructed = (
                structural_scores[state_index]
                + math.fsum(
                    float(scores[number - 1])
                    for number in numbers
                )
            )

            require(
                np.isclose(
                    reconstructed,
                    score,
                    atol=1e-10,
                    rtol=0.0,
                ),
                "Masa izabranog maksimuma nije dosledna.",
            )

            require(
                score <= 1e-8,
                "Verovatnoća izabrane kombinacije prelazi jedan.",
            )

            return MapResult(
                numbers=numbers,
                occupation=occupation,
                log_probability=score,
                visited=visited,
            )

        # Kandidat sa predugim uzastopnim nizom
        # ostavlja svoje slabije susede u pretrazi.
        for group in range(3):
            coordinates = indices[group]
            capacity = len(ordered_members[group])

            for position in range(len(coordinates)):
                following = coordinates[position] + 1

                upper = (
                    coordinates[position + 1]
                    if position + 1 < len(coordinates)
                    else capacity
                )

                if following >= upper:
                    continue

                changed = list(coordinates)
                changed[position] = following

                neighbor = list(indices)
                neighbor[group] = tuple(changed)
                neighbor = tuple(neighbor)

                key = (
                    state_index,
                    neighbor,
                )

                if key in seen:
                    continue

                seen.add(key)

                neighbor_score = candidate_score(
                    neighbor,
                    ordered_members,
                    scores,
                    structural_scores[state_index],
                )

                require(
                    neighbor_score <= score + 1e-10,
                    "Pretraga je narušila monotoni red masa.",
                )

                heapq.heappush(
                    queue,
                    (
                        -neighbor_score,
                        state_index,
                        neighbor,
                    ),
                )

    raise ValueError(
        "Nema dozvoljene kombinacije sa pozitivnom masom."
    )


def internal_checks(generators):
    """
    Determinističke matematičke i kvantne provere.
    Izvršavaju se tek pri pokretanju ovog fajla.
    """
    require(
        STATE_COUNT == 36,
        "Simetrična reprezentacija nema 36 stanja.",
    )

    require(
        len(STATE_INDEX) == STATE_COUNT,
        "Okupaciona stanja nisu jedinstvena.",
    )

    require(
        np.all(
            OCCUPATIONS.sum(axis=1) == PICK_COUNT
        ),
        "Okupaciona stanja ne čuvaju ukupan broj elemenata.",
    )

    # Provera Lie algebre za prva tri generatora.
    g1, g2, g3 = generators[:3]

    commutator = (
        g1 @ g2 - g2 @ g1
    )

    require(
        np.allclose(
            commutator,
            2j * g3,
            atol=1e-10,
        ),
        "SU(3) komutator nije ispravan.",
    )

    # Provera hermitske konjugacije operatora razmene.
    e01 = exchange_generator(0, 1)
    e10 = exchange_generator(1, 0)

    require(
        np.allclose(
            e01.conj().T,
            e10,
            atol=1e-12,
        ),
        "Operatori razmene nisu međusobno adjungovani.",
    )

    # Direktna kvantna provera prenosa amplitude
    # iz poznatog u prethodno prazno stanje.
    example_hamiltonian = g1 / PICK_COUNT

    quantum = QuantumGellMann(
        example_hamiltonian,
        0.7,
    )

    origin = STATE_INDEX[(7, 0, 0)]
    neighbor = STATE_INDEX[(6, 1, 0)]

    prepared = np.zeros(
        QUANTUM_DIMENSION,
        dtype=np.complex128,
    )

    prepared[origin] = 1.0

    direct = Statevector(prepared).evolve(
        quantum.circuit
    )

    direct_probability = np.abs(
        direct.data
    ) ** 2

    require(
        direct_probability[neighbor] > 1e-8,
        "Kvantna evolucija ne prenosi amplitudu susednom stanju.",
    )

    require(
        np.allclose(
            direct.data,
            quantum.operator @ prepared,
            atol=1e-10,
        ),
        "Direktna simulacija se razlikuje od Qiskit operatora.",
    )

    require(
        np.isclose(
            direct_probability.sum(),
            1.0,
            atol=1e-10,
        ),
        "Direktna kvantna raspodela nije normalizovana.",
    )

    # Vreme nula mora dati identitet.
    identity = QuantumGellMann(
        example_hamiltonian,
        0.0,
    )

    require(
        np.allclose(
            identity.operator,
            np.eye(QUANTUM_DIMENSION),
            atol=1e-10,
        ),
        "Nulta evolucija ne daje identitet.",
    )

    # Mala potpuna enumeracija.
    # Dvanaest brojeva, izbor sedam.
    small_groups = np.asarray(
        [
            0, 0, 1, 2,
            1, 0, 2, 1,
            2, 0, 1, 2,
        ],
        dtype=np.int64,
    )

    small_scores = -np.asarray(
        [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
            0.06,
            0.07,
            0.60,
            0.80,
            0.35,
            0.44,
            0.21,
        ],
        dtype=np.float64,
    )

    capacities = np.bincount(
        small_groups,
        minlength=3,
    )

    possible = np.all(
        OCCUPATIONS <= capacities[None, :],
        axis=1,
    )

    small_probability = np.zeros(
        STATE_COUNT,
        dtype=np.float64,
    )

    positions = np.arange(
        STATE_COUNT,
        dtype=np.float64,
    )

    small_probability[possible] = (
        1.0 + positions[possible] ** 2
    )

    small_probability /= small_probability.sum()

    polynomials = elementary_polynomials(
        small_scores,
        small_groups,
    )[0]

    # Nezavisan potpuni račun lokalnih normalizatora.
    for group in range(3):
        members = np.flatnonzero(
            small_groups == group
        )

        for count in range(PICK_COUNT + 1):
            exact = math.fsum(
                math.exp(
                    math.fsum(
                        float(small_scores[index])
                        for index in subset
                    )
                )
                for subset in combinations(
                    members,
                    count,
                )
            )

            require(
                np.isclose(
                    polynomials[group, count],
                    exact,
                    atol=1e-11,
                ),
                "Elementarni simetrični polinom nije ispravan.",
            )

    brute_total = []
    brute_best = -np.inf

    for row in combinations(
        range(1, len(small_groups) + 1),
        PICK_COUNT,
    ):
        indices = np.asarray(row) - 1

        occupation = tuple(
            int(value)
            for value in np.bincount(
                small_groups[indices],
                minlength=3,
            )
        )

        state_index = STATE_INDEX[occupation]

        denominator = math.prod(
            float(
                polynomials[
                    group,
                    occupation[group],
                ]
            )
            for group in range(3)
        )

        mass = (
            small_probability[state_index]
            * math.exp(
                float(
                    np.sum(small_scores[indices])
                )
            )
            / denominator
        )

        brute_total.append(mass)

        if longest_run(row) <= 3:
            brute_best = max(
                brute_best,
                mass,
            )

    require(
        np.isclose(
            math.fsum(brute_total),
            1.0,
            atol=1e-10,
        ),
        "Potpuna enumeracija nije dala masu jedan.",
    )

    result = decode_maximum(
        small_probability,
        small_groups,
        small_scores,
        max_run=3,
    )

    require(
        np.isclose(
            math.exp(result.log_probability),
            brute_best,
            atol=1e-11,
            rtol=0.0,
        ),
        "Dekoder se razlikuje od potpunog dozvoljenog maksimuma.",
    )

    # Provera prazne klase.
    empty_group_probability = np.zeros(
        STATE_COUNT,
        dtype=np.float64,
    )

    empty_group_probability[
        STATE_INDEX[(2, 0, 5)]
    ] = 1.0

    empty_group_labels = np.asarray(
        [0, 0, 0, 2, 2, 2, 2, 2, 2, 2],
        dtype=np.int64,
    )

    empty_group_scores = np.linspace(
        -0.8,
        -0.1,
        len(empty_group_labels),
    )

    empty_result = decode_maximum(
        empty_group_probability,
        empty_group_labels,
        empty_group_scores,
        max_run=7,
    )

    require(
        empty_result.occupation == (2, 0, 5),
        "Prazna klasa nije pravilno obrađena.",
    )

    # Hronologija istorijskih konteksta.
    example_draws = np.asarray(
        [
            [1, 6, 11, 16, 21, 26, 39],
            [2, 7, 12, 17, 22, 27, 38],
            [3, 8, 13, 18, 23, 28, 37],
            [4, 9, 14, 19, 24, 29, 36],
            [1, 5, 10, 15, 20, 25, 30],
        ],
        dtype=np.int64,
    )

    example_bits = binary_draws(
        example_draws
    )

    all_groups, all_overlap, _ = make_contexts(
        example_bits
    )

    prefix_groups, prefix_overlap, _ = make_contexts(
        example_bits[:3]
    )

    require(
        np.array_equal(
            all_groups[:3],
            prefix_groups,
        )
        and np.array_equal(
            all_overlap[:3],
            prefix_overlap,
        ),
        "Buduća kola menjaju ranije istorijske kontekste.",
    )


def run_file(path, generators):
    draws = read_draws(path)
    bits = binary_draws(draws)

    groups, overlap, capacities = make_contexts(
        bits
    )

    target_counts, target_indices = target_occupations(
        groups,
        bits,
    )

    transition_count = len(draws) - 1

    train_end = int(
        TRAIN_FRACTION * transition_count
    )

    valid_end = int(
        VALID_END_FRACTION * transition_count
    )

    require(
        2 <= train_end < valid_end < transition_count,
        "Neispravna hronološka podela.",
    )

    print()
    print(path.name)

    # 1. Trening.
    train_model = fit_structure(
        bits,
        target_counts,
        target_indices,
        overlap,
        train_end,
        generators,
    )

    # 2. Validacija.
    validation_results = evaluate_grid(
        train_model,
        draws,
        groups,
        overlap,
        target_counts,
        target_indices,
        train_end,
        valid_end,
        EVOLUTION_GRID,
        CONTEXT_GRID,
        RELATION_GRID,
    )

    candidates = [
        (
            metrics.nll,
            metrics.occupation_brier,
            parameters,
            metrics,
        )
        for parameters, metrics
        in validation_results.items()
        if math.isfinite(metrics.nll)
    ]

    require(
        len(candidates) > 0,
        "Validacija nije pronašla konačnu prediktivnu raspodelu.",
    )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[2],
        )
    )

    _, _, best_parameters, validation_metrics = candidates[0]

    (
        best_time,
        best_context,
        best_relation,
    ) = best_parameters

    # Parametri su zaključani.
    # Test ne učestvuje u njihovom izboru.

    # 3. Odvojeni test.
    test_model = fit_structure(
        bits,
        target_counts,
        target_indices,
        overlap,
        valid_end,
        generators,
    )

    test_results = evaluate_grid(
        test_model,
        draws,
        groups,
        overlap,
        target_counts,
        target_indices,
        valid_end,
        transition_count,
        (best_time,),
        (best_context,),
        (best_relation,),
    )

    test_metrics = test_results[
        best_parameters
    ]

    # 4. Završno učenje na celoj istoriji.
    final_model = fit_structure(
        bits,
        target_counts,
        target_indices,
        overlap,
        transition_count,
        generators,
    )

    require(
        final_model.transition_count == len(draws) - 1,
        "Završni model nije upotrebio sve istorijske prelaze.",
    )

    quantum = QuantumGellMann(
        final_model.hamiltonian,
        best_time,
    )

    # Direktna kvantna NEXT predikcija.
    next_probability = quantum.direct_next(
        final_model,
        best_context,
        overlap[-1],
        capacities[-1],
    )

    # Provera istog operatora u grupnom računu.
    table = quantum.probability_table(
        final_model,
        best_context,
    )

    require(
        np.allclose(
            next_probability,
            table[overlap[-1]],
            atol=1e-10,
            rtol=0.0,
        ),
        "Direktni Qiskit izlaz se razlikuje od grupnog računa.",
    )

    next_scores = relation_scores(
        final_model,
        draws[-1:],
        groups[-1:],
        best_relation,
    )[0]

    # 5. Tačan dozvoljeni maksimum.
    result = decode_maximum(
        next_probability,
        groups[-1],
        next_scores,
    )

    next_numbers = result.numbers

    require(
        len(next_numbers) == PICK_COUNT
        and len(np.unique(next_numbers)) == PICK_COUNT,
        "NEXT nema sedam različitih brojeva.",
    )

    require(
        np.all(
            (next_numbers >= 1)
            & (next_numbers <= NUMBER_COUNT)
        ),
        "NEXT ima broj van opsega 1–39.",
    )

    require(
        longest_run(next_numbers) <= MAX_CONSECUTIVE,
        "NEXT sadrži više od četiri uzastopna broja.",
    )

    unrestricted = decode_maximum(
        next_probability,
        groups[-1],
        next_scores,
        max_run=PICK_COUNT,
    )

    require(
        result.log_probability
        <= unrestricted.log_probability + 1e-9,
        "Dozvoljeni maksimum prelazi neograničeni maksimum.",
    )

    # Provera neposrednog uticaja kvantne evolucije.
    initial = quantum.initial_states(
        final_model,
        best_context,
    )[overlap[-1]]

    initial_probability = (
        QuantumGellMann.condition_on_capacity(
            np.abs(initial[None, :]) ** 2,
            capacities[-1:],
        )[0]
    )

    quantum_change = 0.5 * float(
        np.sum(
            np.abs(
                next_probability - initial_probability
            )
        )
    )

    repeated = bool(
        np.any(
            np.all(
                draws == next_numbers[None, :],
                axis=1,
            )
        )
    )

    print_metrics("Validacija", validation_metrics)
    print_metrics("Test", test_metrics)

    print(
        "NEXT:",
        " ".join(
            f"{int(number):02d}"
            for number in next_numbers
        ),
    )

    if quantum_change < 1e-10:
        print(
            "Provera modela: kvantna evolucija gotovo ne menja raspodelu."
        )

    if DETAILS:
        print(
            f"Kola: {len(draws)}"
            f" | Završnih prelaza: {transition_count}"
        )

        print(
            f"Trening: {train_end}"
            f" | Validacija: {valid_end - train_end}"
            f" | Test: {transition_count - valid_end}"
        )

        print(
            f"Vreme evolucije: {best_time:g}"
            f" | Kontekst: {best_context:g}"
            f" | Odnosi: {best_relation:g}"
        )

        print(
            "Kapaciteti klasa:",
            tuple(
                int(value)
                for value in capacities[-1]
            ),
        )

        print(
            "Izabrano okupaciono stanje:",
            result.occupation,
        )

        print(
            f"Promena raspodele posle Qiskit evolucije: "
            f"{quantum_change:.10f}"
        )

        print(
            f"Pregledanih kandidata: {result.visited}"
        )

        print(
            f"Masa NEXT unutar modela: "
            f"{math.exp(result.log_probability):.12g}"
        )

        print(
            "NEXT postoji u istoriji:",
            "DA" if repeated else "NE",
        )

        selected_index = STATE_INDEX[
            result.occupation
        ]

        if (
            final_model.global_probability[selected_index]
            == 0.0
        ):
            print(
                "Izabrano okupaciono stanje ranije nije opaženo."
            )

        if longest_run(unrestricted.numbers) > MAX_CONSECUTIVE:
            print(
                "Neograničeni maksimum ima predug uzastopni niz."
            )
            print(
                "NEXT je dozvoljeni maksimum iste raspodele."
            )

        if next_numbers[-1] - next_numbers[0] <= 10:
            print(
                "Dijagnostika: izrazito grupisana NEXT kombinacija."
            )

    return {
        "file": path.name,
        "next": tuple(
            int(number)
            for number in next_numbers
        ),
        "history_hash": hashlib.sha256(
            draws.tobytes()
        ).hexdigest(),
        "probability": next_probability.copy(),
        "scores": next_scores.copy(),
        "groups": groups[-1].copy(),
        "hamiltonian": final_model.hamiltonian.copy(),
    }


def check_cross_file_results(results):
    groups = {}

    for result in results:
        groups.setdefault(
            result["next"],
            [],
        ).append(result)

    for group in groups.values():
        if len(group) < 2:
            continue

        print()
        print(
            "Provera istog NEXT:",
            " | ".join(
                item["file"]
                for item in group
            ),
        )

        histories = {
            item["history_hash"]
            for item in group
        }

        if len(histories) == 1:
            print("Učitane istorije su identične.")
        else:
            print("Istorije se razlikuju.")

        reference = group[0]

        same_quantum = all(
            np.allclose(
                reference["probability"],
                item["probability"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        same_scores = all(
            np.allclose(
                reference["scores"],
                item["scores"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        same_groups = all(
            np.array_equal(
                reference["groups"],
                item["groups"],
            )
            for item in group[1:]
        )

        same_hamiltonian = all(
            np.allclose(
                reference["hamiltonian"],
                item["hamiltonian"],
                atol=1e-12,
                rtol=0.0,
            )
            for item in group[1:]
        )

        if same_quantum and same_scores and same_groups:
            print(
                "Završni parametri raspodele su jednaki."
                " Potreban je detaljniji pregled."
            )
        else:
            print(
                "Završne konstrukcije se razlikuju."
                " Isti maksimum ostaje nepromenjen."
            )

        if DETAILS:
            print(
                "Jednaki Hamiltonijani:",
                "DA" if same_hamiltonian else "NE",
            )

            print(
                "Jednake kvantne raspodele:",
                "DA" if same_quantum else "NE",
            )


def main():
    print("Quantum Gell-Mann V1")
    print("SU(3) | 36 okupacionih stanja | kvantna rekonstrukcija")
    print("NLL kombinacije i Brier stanja: niže je bolje.")

    generators = build_generators()

    internal_checks(generators)

    if DETAILS:
        print("Ugrađene matematičke i kvantne provere: prošle.")

    results = []
    failures = []

    for path in FILES:
        try:
            results.append(
                run_file(path, generators)
            )

        except Exception as error:
            failures.append(path.name)

            print()
            print(f"GREŠKA — {path.name}")
            print(f"{type(error).__name__}: {error}")

    check_cross_file_results(results)

    if failures:
        print()
        print("Nisu završeni svi CSV fajlovi.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()



"""
Quantum Gell-Mann V1
SU(3) | 36 okupacionih stanja | kvantna rekonstrukcija
NLL kombinacije i Brier stanja: niže je bolje.

loto7_4736_k99.csv
Validacija: NLL 16.567592 | Brier stanja 0.902967 | kola 710
Test: NLL 16.550550 | Brier stanja 0.897570 | kola 711
NEXT: 03 07 09 25 31 34 37

loto7_4736_k99_loto_2990.csv
Validacija: NLL 16.548674 | Brier stanja 0.904823 | kola 448
Test: NLL 16.563856 | Brier stanja 0.906953 | kola 449
NEXT: 07 08 09 12 23 24 26

loto7_4736_k99_loto_plus_1746.csv
Validacija: NLL 16.561032 | Brier stanja 0.897988 | kola 262
Test: NLL 16.543572 | Brier stanja 0.911522 | kola 262
NEXT: 01 02 04 08 18 19 30
"""



"""
Gel-Manova ideja predviđanja nedostajućeg stanja na osnovu poznate strukture. 

Gel-Man je pomoću približne simetrije SU(3) prepoznao nedostajuće mesto u dekupletu bariona i predvideo osobine čestice Ω⁻. 

Moja adaptacija:
- Iz istorijskih kola učim strukturu međusobnih odnosa brojeva.
- Prepoznajem nepotpune obrasce i učimo kako su se ranije razvijali.
- Qiskit amplitudama modelujem moguće nastavke tih struktura.
- Iz zajedničke raspodele biram najverovatniju dozvoljenu kombinaciju.

Ključna ideja je rekonstrukcija nedostajućeg stanja iz naučene strukture, bez favorizovanja dugo neizvučenih brojeva.

Koristim trougaoni raspored stanja po uzoru na Gel-Manov postupak. 
Model iz ranijih prelaza uči kako da proceni slabije poznata mesta u tom rasporedu, a Qiskit amplitude neposredno određuju njihovu masu u NEXT raspodeli.


V1 koristi trougaonu strukturu od 36 stanja i generatore simetrije SU(3). 
Kvantna evolucija prenosi amplitude između povezanih stanja i omogućava procenu nedostajućih obrazaca.

Matematička osnova je Švingerova reprezentacija SU(3). 

Qiskit koristi šest kubita za komprimovano predstavljanje 36 aktivnih stanja. 
Klasični deo uči istorijske odnose između brojeva i računa tačan dozvoljeni maksimum.

Ograničenje V1 je predstavljanje strukture preko poslednja dva kola, dok se parametri uče iz cele istorije. 
"""
