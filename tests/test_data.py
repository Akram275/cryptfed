import numpy as np
import pytest

from cryptfed.data import (dirichlet_split, group_split, iid_split, label_distribution,
                           MIN_CLIENT_SAMPLES)


def _is_partition(parts, n):
    allidx = np.concatenate(parts)
    return len(allidx) == n and len(np.unique(allidx)) == n


def test_iid_split_is_a_balanced_partition():
    parts = iid_split(1003, 10, seed=1)
    assert _is_partition(parts, 1003)
    assert {len(p) for p in parts} <= {100, 101}
    assert all(np.array_equal(a, b) for a, b in zip(parts, iid_split(1003, 10, seed=1)))


def test_iid_split_rejects_too_many_clients():
    with pytest.raises(ValueError):
        iid_split(5, 10)


@pytest.mark.parametrize('alpha', [0.1, 0.5, 100.0])
def test_dirichlet_split_partitions_with_min_size(alpha):
    y = np.repeat(np.arange(10), 500)
    parts = dirichlet_split(y, 20, alpha, seed=0)
    assert _is_partition(parts, len(y))
    assert min(len(p) for p in parts) >= MIN_CLIENT_SAMPLES


def test_dirichlet_skew_decreases_with_alpha():
    y = np.repeat(np.arange(10), 500)

    def skew(alpha):
        d = label_distribution(y, dirichlet_split(y, 20, alpha, seed=0))
        return float(np.mean(np.abs(d - 0.1).sum(1)))     # mean total-variation x2 to uniform

    assert skew(0.1) > skew(1.0) > skew(100.0)
    assert skew(100.0) < 0.2


def test_dirichlet_split_impossible_raises():
    with pytest.raises(ValueError):
        dirichlet_split(np.zeros(100), 10, 0.5)


def test_group_split_keeps_order_and_groups():
    g = np.array(['b', 'a', 'b', 'c', 'a'])
    parts = group_split(g, order=['c', 'b', 'a'])
    assert list(parts) == ['c', 'b', 'a']
    assert parts['b'].tolist() == [0, 2] and parts['a'].tolist() == [1, 4]
    assert list(group_split(g)) == ['a', 'b', 'c']
