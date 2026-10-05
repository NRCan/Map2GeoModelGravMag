from UBC_util.UBC_util import ubc_read


def test_ubc_read_reads_observations_while_file_is_open(tmp_path) -> None:
    input_file = tmp_path / "gravity.dat"
    input_file.write_text(
        "2\n"
        "100 200 80 1.5 0.1\n"
        "110 210 80 2.5 0.2\n",
        encoding="utf-8",
    )

    x, y, z, data, uncertainty, incl, decl, total_field, count = ubc_read(str(input_file), 2)

    assert count == 2
    assert x == [100.0, 110.0]
    assert y == [200.0, 210.0]
    assert z == [80.0, 80.0]
    assert data == [1.5, 2.5]
    assert uncertainty == [0.1, 0.2]
    assert (incl, decl, total_field) == (0, 0, 0)
