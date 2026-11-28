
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

    assert (tmp_path / "barrel_0.json").exists()
    assert (tmp_path / "barrel_1.json").exists()
    assert (tmp_path / "barrel_2.json").exists()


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
