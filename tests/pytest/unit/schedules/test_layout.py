#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
import pytest

from xtc.schedules.exceptions import ScheduleParseError, ScheduleValidationError
from xtc.schedules.layout import Layout, LayoutPiece, parse_layout


def test_parse() -> None:
    layout = parse_layout(" ( k , j )  -> (j, k, j # 16) ")
    assert layout == Layout(
        ("k", "j"),
        (LayoutPiece("j"), LayoutPiece("k"), LayoutPiece("j", 16)),
    )
    assert str(layout) == "(k,j)->(j,k,j#16)"
    assert parse_layout(str(layout)) == layout


def test_parse_pad() -> None:
    layout = parse_layout("(k,j)->(j, k + 1, j # 16 + P)")
    assert layout.pieces == (
        LayoutPiece("j"),
        LayoutPiece("k", extra=1),
        LayoutPiece("j", 16, "P"),
    )
    assert str(layout) == "(k,j)->(j,k+1,j#16+P)"
    layout = layout.apply_sample({"P": 0})
    assert [piece.pad for piece in layout.pieces] == [0, 1, 0]
    assert str(layout) == "(k,j)->(j,k+1,j#16)"


def test_apply_sample() -> None:
    layout = parse_layout("(j)->(j,j#jc,j#4,j#1)").apply_sample({"jc": 8})
    assert [piece.cut for piece in layout.pieces] == [None, 8, 4, 1]
    assert str(layout) == "(j)->(j,j#8,j#4,j#1)"


def test_parameter_not_replaced() -> None:
    piece = parse_layout("(j)->(j,j#jR)").pieces[1]
    with pytest.raises(AssertionError, match="parameter not replaced"):
        _ = piece.cut


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "expected a layout"),
        ("()->(j)", "expected a dimension name"),
        ("(j)->()", "expected name or name#size"),
        ("(j,j)->(j)", "j is repeated on the left side"),
        ("(j)->(k)", "unknown dimension k"),
        ("(k,j)->(j)", "k is missing on the right side"),
        ("(j)->(j#4,j)", "plain j must come first"),
        ("(j)->(j,j)", "plain j is used twice"),
        ("(j)->(j+1)", "the outermost dimension cannot be padded"),
    ],
)
def test_parse_error(text: str, message: str) -> None:
    with pytest.raises(ScheduleParseError, match=message):
        parse_layout(text)


@pytest.mark.parametrize(
    "text, sample, message",
    [
        ("(j)->(j,j#jR)", {}, "jR has no value"),
        ("(j)->(j,j#jR)", {"jR": "4"}, "jR is not an integer"),
        ("(j)->(j,j#jR)", {"jR": True}, "jR is not an integer"),
        ("(j)->(j,j#0)", {}, "less than 1"),
        ("(k,j)->(k,j+P)", {"P": -1}, "the padding -1 is negative"),
        ("(j)->(j,j#4,j#4)", {}, "must be smaller than, and divide"),
        ("(j)->(j,j#4,j#3)", {}, "must be smaller than, and divide"),
    ],
)
def test_sample_error(text: str, sample: dict[str, object], message: str) -> None:
    with pytest.raises(ScheduleValidationError, match=message):
        parse_layout(text).apply_sample(sample)


def test_check_shape() -> None:
    parse_layout("(k,j)->(j,k,j#4,j#2)").apply_sample({}).check_shape((3, 8))


@pytest.mark.parametrize(
    "text, shape, message",
    [
        ("(j)->(j)", (1, 1), "the operand has 2 dimensions, not 1"),
        ("(j)->(j,j#4)", (6,), "the cut 4 does not divide the size 6 of j"),
    ],
)
def test_check_shape_error(text: str, shape: tuple[int, ...], message: str) -> None:
    layout = parse_layout(text).apply_sample({})
    with pytest.raises(ScheduleValidationError, match=message):
        layout.check_shape(shape)
