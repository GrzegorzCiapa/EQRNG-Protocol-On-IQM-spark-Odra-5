import numpy as np
import pytest
from scipy.stats import chisquare

from eqrng.roles import (assign_roles, commitment, create_seed_file, load_revealed_seed, reveal_seed, role_names,
                         role_permutations)


def test_reproducible_with_seed():
    seed = bytes(range(32))
    a = role_permutations(seed, 1000, 4)
    b = role_permutations(seed, 1000, 4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, role_permutations(bytes(32), 1000, 4))
    assert all(sorted(r) == [0, 1, 2, 3] for r in a[:50])


@pytest.mark.parametrize("n", [3, 4, 5])
def test_uniform_positions(n):
    perms = role_permutations(b"\x07" * 32, 60_000, n)
    for role in range(n):
        counts = np.bincount(perms[:, role], minlength=n)
        assert chisquare(counts).pvalue > 0.001


def test_assign_roles():
    words = np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8)
    perms = np.array([[2, 0, 1], [0, 1, 2]], dtype=np.int8)
    s = assign_roles(words, perms)
    assert list(s) == role_names(3) == ["S_pub", "S_priv_1", "S_ctrl"]
    assert s["S_pub"].tolist() == [1, 0] and s["S_priv_1"].tolist() == [1, 1] and s["S_ctrl"].tolist() == [0, 1]
    # suma parzysta => każda rola wynika z pozostałych
    assert ((s["S_pub"] ^ s["S_priv_1"]) == s["S_ctrl"]).all()


def test_commit_reveal(tmp_path):
    sec, camp = tmp_path / "secrets", tmp_path / "camp"
    camp.mkdir()
    c = create_seed_file(sec, "X")
    assert create_seed_file(sec, "X") == c          # nie nadpisuje istniejącego ziarna
    assert create_seed_file(sec, "X", fresh=True) != c      # nowa kampania nie przejmuje starego ziarna
    assert len(list(sec.glob("X_roles_seed.hex.superseded_*"))) == 1
    c = create_seed_file(sec, "X")
    with pytest.raises(FileNotFoundError):
        load_revealed_seed(camp, c)
    doc = reveal_seed(sec, "X", camp, c)
    assert commitment(bytes.fromhex(doc["roles_seed_hex"])) == c
    assert load_revealed_seed(camp, c) == bytes.fromhex(doc["roles_seed_hex"])
    with pytest.raises(RuntimeError):
        load_revealed_seed(camp, "0" * 64)
