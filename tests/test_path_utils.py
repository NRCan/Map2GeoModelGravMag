from Util.path_utils import build_output_path


def test_build_output_path_does_not_require_trailing_separator(tmp_path) -> None:
    output_dir = tmp_path / "results"

    result = build_output_path(str(output_dir), "sample.npz")

    assert result == output_dir / "sample.npz"
    assert output_dir.is_dir()
