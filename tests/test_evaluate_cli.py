import pytest

from scripts.evaluate import parse_args, selected_sequences


def test_evaluation_defaults_to_sequence_01_only():
    args = parse_args([])
    assert selected_sequences(args) == ("01",)


def test_held_out_sequence_requires_explicit_opt_in():
    with pytest.raises(SystemExit):
        parse_args(["--sequence", "02"])
    with pytest.raises(SystemExit):
        parse_args(["--sequence", "both"])


def test_held_out_sequence_can_be_requested_explicitly():
    args = parse_args(["--sequence", "02", "--include-held-out"])
    assert selected_sequences(args) == ("02",)
    args = parse_args(["--sequence", "both", "--include-held-out"])
    assert selected_sequences(args) == ("01", "02")
