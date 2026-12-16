
import pytest

from src.barrels import BarrelIndex


class FakeInvertedIndex:
    def get_all(self):
        return {
            0: {1: {"title": [0]}},
            1: {1: {"content": [0]}},
            2: {2: {"title": [0]}},
            3: {2: {"content": [0]}},
            4: {3: {"title": [0]}}
        }


def test_barrel_id_calculation():
    barrels = BarrelIndex(terms_per_barrel=2)

    assert barrels.get_barrel_id(0) == 0
    assert barrels.get_barrel_id(1) == 0
    assert barrels.get_barrel_id(2) == 1
    assert barrels.get_barrel_id(4) == 2


def test_divide_inverted_index_into_barrels():
    barrels = BarrelIndex(terms_per_barrel=2)
    barrels.build(FakeInvertedIndex())

    assert len(barrels.barrels) == 3
    assert list(barrels.barrels[0].keys()) == [0, 1]
    assert list(barrels.barrels[1].keys()) == [2, 3]
    assert list(barrels.barrels[2].keys()) == [4]


def test_save_barrels_to_separate_files(tmp_path):
    barrels = BarrelIndex(terms_per_barrel=2)
    barrels.build(FakeInvertedIndex())

    barrels.save(str(tmp_path))

    assert (tmp_path / "barrel_0.bin").exists()
    assert (tmp_path / "barrel_1.bin").exists()
    assert (tmp_path / "barrel_2.bin").exists()
    assert (tmp_path / "term_directory.npy").exists()


def test_load_only_required_barrel(tmp_path):
    barrels = BarrelIndex(terms_per_barrel=2)
    barrels.build(FakeInvertedIndex())
    barrels.save(str(tmp_path))

    # Fresh object simulates a new program session
    disk_barrels = BarrelIndex(terms_per_barrel=2)

    results = disk_barrels.search(2, str(tmp_path))

    assert results == {2: {"title": [0]}}
    assert list(disk_barrels.loaded_barrels.keys()) == [1]


def test_repeated_search_uses_cached_barrel(tmp_path):
    barrels = BarrelIndex(terms_per_barrel=2)
    barrels.build(FakeInvertedIndex())
    barrels.save(str(tmp_path))

    disk_barrels = BarrelIndex(terms_per_barrel=2)

    first_result = disk_barrels.search(2, str(tmp_path))
    second_result = disk_barrels.search(3, str(tmp_path))

    assert first_result == second_result or second_result == {
        2: {"content": [0]}
    }

    # Both terms belong to barrel 1.
    # The barrel should only be loaded once.
    assert len(disk_barrels.loaded_barrels) == 1


def test_invalid_barrel_size():
    with pytest.raises(ValueError):
        BarrelIndex(terms_per_barrel=0)


# ---------------------------------------------------------------------------
# Size-capped barrels: a barrel is closed when it reaches terms_per_barrel
# terms OR max_positions_per_barrel positions, whichever comes first.
# ---------------------------------------------------------------------------

from src.barrels import count_positions


class SkewedInvertedIndex:
    """
    Term 0 is a very common word (like "the"), the rest are rare words,
    the same pattern that made barrel 0 huge with fixed term ranges.
    """

    def get_all(self):
        return {
            0: {1: {"content": list(range(50))}, 2: {"context": list(range(50))}},
            1: {1: {"title": [0]}},
            2: {2: {"title": [0]}},
            3: {3: {"content": [0, 1]}},
            4: {3: {"title": [0]}},
            5: {4: {"content": [0]}},
        }


def test_count_positions():
    postings = {1: {"title": [0], "content": [3, 7]}, 2: {"context": [1]}}

    assert count_positions(postings) == 4
    assert count_positions({}) == 0


def test_positions_limit_puts_common_term_in_its_own_barrel():
    barrels = BarrelIndex(terms_per_barrel=1000, max_positions_per_barrel=10)
    barrels.build(SkewedInvertedIndex())

    # Term 0 alone is bigger than the limit, so it gets barrel 0 to itself
    assert list(barrels.barrels[0].keys()) == [0]

    # Every other barrel stays within the limit
    for barrel_id, barrel in barrels.barrels.items():
        size = sum(count_positions(p) for p in barrel.values())
        assert size <= 10 or len(barrel) == 1


def test_positions_limit_closes_barrels_early():
    barrels = BarrelIndex(terms_per_barrel=1000, max_positions_per_barrel=2)
    barrels.build(SkewedInvertedIndex())

    # term sizes: 0 -> 100, 1 -> 1, 2 -> 1, 3 -> 2, 4 -> 1, 5 -> 1
    assert [list(b.keys()) for b in barrels.barrels.values()] == [
        [0], [1, 2], [3], [4, 5]
    ]
    assert barrels.barrel_starts == [0, 1, 3, 4]


def test_terms_limit_still_applies():
    barrels = BarrelIndex(terms_per_barrel=2, max_positions_per_barrel=1000)
    barrels.build(SkewedInvertedIndex())

    assert [list(b.keys()) for b in barrels.barrels.values()] == [
        [0, 1], [2, 3], [4, 5]
    ]


def test_no_positions_limit_gives_fixed_term_ranges():
    barrels = BarrelIndex(terms_per_barrel=2, max_positions_per_barrel=None)
    barrels.build(FakeInvertedIndex())

    assert [list(b.keys()) for b in barrels.barrels.values()] == [
        [0, 1], [2, 3], [4]
    ]


def test_get_barrel_id_uses_saved_ranges():
    barrels = BarrelIndex()
    barrels.barrel_starts = [0, 5, 9]

    assert barrels.get_barrel_id(0) == 0
    assert barrels.get_barrel_id(4) == 0
    assert barrels.get_barrel_id(5) == 1
    assert barrels.get_barrel_id(8) == 1
    assert barrels.get_barrel_id(9) == 2
    assert barrels.get_barrel_id(500) == 2


def test_fresh_index_reads_ranges_and_loads_one_barrel(tmp_path):
    barrels = BarrelIndex(terms_per_barrel=1000, max_positions_per_barrel=2)
    barrels.build(SkewedInvertedIndex())
    barrels.save(str(tmp_path))

    assert (tmp_path / "barrel_ranges.json").exists()

    # A fresh object with different settings must still find the terms,
    # because the saved ranges decide which barrel holds which term
    disk_barrels = BarrelIndex()

    assert disk_barrels.search(3, str(tmp_path)) == {3: {"content": [0, 1]}}
    assert list(disk_barrels.loaded_barrels.keys()) == [2]

    assert disk_barrels.search(5, str(tmp_path)) == {4: {"content": [0]}}
    assert sorted(disk_barrels.loaded_barrels.keys()) == [2, 3]


def test_unknown_term_returns_nothing(tmp_path):
    barrels = BarrelIndex(terms_per_barrel=1000, max_positions_per_barrel=2)
    barrels.build(SkewedInvertedIndex())
    barrels.save(str(tmp_path))

    assert BarrelIndex().search(999, str(tmp_path)) == {}


def test_invalid_positions_limit():
    with pytest.raises(ValueError):
        BarrelIndex(max_positions_per_barrel=0)
