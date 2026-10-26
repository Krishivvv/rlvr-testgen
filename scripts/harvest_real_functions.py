"""Harvest the out-of-distribution `real` split from published package source.

    uv run python scripts/harvest_real_functions.py            # writes data/real_functions.jsonl
    uv run python scripts/build_datasets.py                     # verifies them in the sandbox

What this does, and what it does not do:

* Each function is copied VERBATIM from the source file of a published package
  installed on this machine - the CPython 3.11 standard library (PSF-2.0) or a
  pure-Python package in the project environment (``requests``, Apache-2.0) -
  located by name and extracted through the syntax tree. Nothing is generated,
  paraphrased or "cleaned up". The file path, line range, package version,
  licence and a SHA-256 of the extracted text are recorded per function
  (SRS FR-CR-06).
* A function is accepted only if every free name it uses is a builtin or a
  standard-library module imported at the top of its own file; those import
  lines are prepended unchanged. The sandbox has only the standard library.
* The selection of WHICH functions to take was made by the AI assistant during
  the autonomous run of 26-27 Oct 2026, by the criteria in
  ``docs/curating_real_functions.md`` (clear contract, real branching,
  self-contained, mixed difficulty). It has NOT yet been reviewed by the
  student; ``review_status`` says so on every record.
* The reference tests are NOT from the packages. They were written by the AI
  assistant for this project and are kept only because they pass against the
  real implementation in the sandbox. ``tests_origin`` says so on every record.

Contamination note: standard-library and ``requests`` source is almost
certainly in the base model's pre-training data. The split is outside the two
benchmark corpora (FR-CR-04), which is what it is for; it is not claimed to be
unseen code.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
import sysconfig
import textwrap
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "data" / "real_functions.jsonl"

REVIEW_STATUS = (
    "selected and extracted by the AI assistant (autonomous run 26-27 Oct 2026); "
    "pending manual review by the student"
)
TESTS_ORIGIN = (
    "written by the AI assistant for this project, verified to pass against the "
    "real implementation in the sandbox; not from the source package; pending student review"
)
_STDLIB_NAMES = set(sys.stdlib_module_names)


@dataclass(frozen=True)
class Candidate:
    module: str
    function: str
    difficulty: str
    why: str
    tests: str


def _t(code: str) -> str:
    return textwrap.dedent(code).strip() + "\n"


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        "pydoc",
        "cram",
        "easy",
        "truncation with boundary arithmetic",
        _t("""
        def test_short_text_unchanged():
            assert cram("short", 10) == "short"

        def test_long_text_is_crammed():
            assert cram("abcdefghij", 7) == "ab...ij"

        def test_exact_length_unchanged():
            assert cram("abcdefg", 7) == "abcdefg"
        """),
    ),
    Candidate(
        "pydoc",
        "splitdoc",
        "easy",
        "three-way branching on docstring shape",
        _t("""
        def test_single_line():
            assert splitdoc("One line.") == ("One line.", "")

        def test_title_and_body():
            assert splitdoc("Title\\n\\nBody text\\nmore") == ("Title", "Body text\\nmore")

        def test_no_blank_separator():
            assert splitdoc("a\\nb") == ("", "a\\nb")
        """),
    ),
    Candidate(
        "pydoc",
        "replace",
        "easy",
        "variadic pairwise replacement loop",
        _t("""
        def test_single_pair():
            assert replace("a-b-c", "-", "+") == "a+b+c"

        def test_two_pairs():
            assert replace("abc", "a", "x", "c", "z") == "xbz"

        def test_no_pairs():
            assert replace("abc") == "abc"
        """),
    ),
    Candidate(
        "urllib.request",
        "parse_http_list",
        "hard",
        "quote/escape state machine",
        _t("""
        def test_quoted_comma_kept_together():
            assert parse_http_list('a, b, "c, d"') == ["a", "b", '"c, d"']

        def test_empty():
            assert parse_http_list("") == []

        def test_escape_inside_quotes():
            assert parse_http_list('x="a\\\\"b", y') == ['x="a"b"', "y"]

        def test_empty_element():
            assert parse_http_list("a,,b") == ["a", "", "b"]
        """),
    ),
    Candidate(
        "urllib.request",
        "parse_keqv_list",
        "medium",
        "split and unquote key=value",
        _t("""
        import pytest

        def test_plain_and_quoted():
            assert parse_keqv_list(["a=1", 'b="two"']) == {"a": "1", "b": "two"}

        def test_value_may_contain_equals():
            assert parse_keqv_list(["k=a=b"]) == {"k": "a=b"}

        def test_missing_value_raises():
            with pytest.raises(ValueError):
                parse_keqv_list(["novalue"])
        """),
    ),
    Candidate(
        "urllib.parse",
        "unwrap",
        "easy",
        "strip angle brackets and URL: prefix",
        _t("""
        def test_full_wrapping():
            assert unwrap("<URL:type://host/path>") == "type://host/path"

        def test_whitespace():
            assert unwrap("  http://x  ") == "http://x"

        def test_brackets_only():
            assert unwrap("<http://x>") == "http://x"
        """),
    ),
    Candidate(
        "urllib.parse",
        "_splituser",
        "easy",
        "rpartition with optional user",
        _t("""
        def test_with_user():
            assert _splituser("user:pw@host") == ("user:pw", "host")

        def test_without_user():
            assert _splituser("host") == (None, "host")

        def test_last_at_wins():
            assert _splituser("a@b@c") == ("a@b", "c")
        """),
    ),
    Candidate(
        "urllib.parse",
        "_splittag",
        "easy",
        "fragment split",
        _t("""
        def test_fragment():
            assert _splittag("/p#frag") == ("/p", "frag")

        def test_no_fragment():
            assert _splittag("/p") == ("/p", None)

        def test_empty_fragment():
            assert _splittag("/p#") == ("/p", "")
        """),
    ),
    Candidate(
        "urllib.parse",
        "_splitvalue",
        "easy",
        "attribute=value split",
        _t("""
        def test_pair():
            assert _splitvalue("a=b") == ("a", "b")

        def test_no_value():
            assert _splitvalue("a") == ("a", None)

        def test_empty_value():
            assert _splitvalue("a=") == ("a", "")
        """),
    ),
    Candidate(
        "urllib.parse",
        "_splitquery",
        "easy",
        "query split",
        _t("""
        def test_query():
            assert _splitquery("/p?x=1") == ("/p", "x=1")

        def test_no_query():
            assert _splitquery("/p") == ("/p", None)

        def test_last_question_mark():
            assert _splitquery("/p?a?b") == ("/p?a", "b")
        """),
    ),
    Candidate(
        "http.server",
        "_url_collapse_path",
        "hard",
        "path normalisation with dot segments",
        _t("""
        import pytest

        def test_parent_segment():
            assert _url_collapse_path("/a/b/../c") == "/a/c"

        def test_dot_and_trailing_slash():
            assert _url_collapse_path("/a/./b/") == "/a/b/"

        def test_query_preserved():
            assert _url_collapse_path("/a/b?x=1") == "/a/b?x=1"

        def test_escaping_root_raises():
            with pytest.raises(IndexError):
                _url_collapse_path("/../x")
        """),
    ),
    Candidate(
        "colorsys",
        "rgb_to_hsv",
        "medium",
        "max/min branching per channel",
        _t("""
        import pytest

        def test_red():
            assert rgb_to_hsv(1.0, 0.0, 0.0) == pytest.approx((0.0, 1.0, 1.0))

        def test_grey_has_no_hue():
            assert rgb_to_hsv(0.5, 0.5, 0.5) == pytest.approx((0.0, 0.0, 0.5))

        def test_green_and_blue():
            assert rgb_to_hsv(0.0, 1.0, 0.0) == pytest.approx((1 / 3, 1.0, 1.0))
            assert rgb_to_hsv(0.0, 0.0, 1.0) == pytest.approx((2 / 3, 1.0, 1.0))
        """),
    ),
    Candidate(
        "colorsys",
        "hsv_to_rgb",
        "medium",
        "six-way sector dispatch",
        _t("""
        import pytest

        def test_no_saturation():
            assert hsv_to_rgb(0.3, 0.0, 0.5) == pytest.approx((0.5, 0.5, 0.5))

        def test_primary_hues():
            assert hsv_to_rgb(0.0, 1.0, 1.0) == pytest.approx((1.0, 0.0, 0.0))
            assert hsv_to_rgb(1 / 3, 1.0, 1.0) == pytest.approx((0.0, 1.0, 0.0))
            assert hsv_to_rgb(2 / 3, 1.0, 1.0) == pytest.approx((0.0, 0.0, 1.0))

        def test_secondary_hue():
            assert hsv_to_rgb(1 / 6, 1.0, 1.0) == pytest.approx((1.0, 1.0, 0.0))
        """),
    ),
    Candidate(
        "colorsys",
        "yiq_to_rgb",
        "medium",
        "clamping at both ends",
        _t("""
        import pytest

        def test_black_and_white():
            assert yiq_to_rgb(0.0, 0.0, 0.0) == pytest.approx((0.0, 0.0, 0.0))
            assert yiq_to_rgb(1.0, 0.0, 0.0) == pytest.approx((1.0, 1.0, 1.0))

        def test_clamped_high_and_low():
            assert yiq_to_rgb(2.0, 0.0, 0.0) == pytest.approx((1.0, 1.0, 1.0))
            assert yiq_to_rgb(-1.0, 0.0, 0.0) == pytest.approx((0.0, 0.0, 0.0))
        """),
    ),
    Candidate(
        "colorsys",
        "rgb_to_hls",
        "medium",
        "lightness-dependent saturation",
        _t("""
        import pytest

        def test_red():
            assert rgb_to_hls(1.0, 0.0, 0.0) == pytest.approx((0.0, 0.5, 1.0))

        def test_grey():
            assert rgb_to_hls(0.5, 0.5, 0.5) == pytest.approx((0.0, 0.5, 0.0))

        def test_light_colour():
            h, l, s = rgb_to_hls(1.0, 0.5, 0.5)
            assert (h, l, s) == pytest.approx((0.0, 0.75, 1.0))
        """),
    ),
    Candidate(
        "calendar",
        "isleap",
        "easy",
        "Gregorian leap rule",
        _t("""
        def test_century_rules():
            assert isleap(2000) is True
            assert isleap(1900) is False

        def test_ordinary_years():
            assert isleap(2024) is True
            assert isleap(2023) is False
        """),
    ),
    Candidate(
        "calendar",
        "leapdays",
        "easy",
        "count with floor arithmetic",
        _t("""
        def test_range():
            assert leapdays(2000, 2025) == 7

        def test_empty_range():
            assert leapdays(1900, 1901) == 0

        def test_century_excluded():
            assert leapdays(1896, 1905) == 2  # 1896 and 1904; 1900 is not a leap year
        """),
    ),
    Candidate(
        "datetime",
        "_cmp",
        "easy",
        "three-way comparison",
        _t("""
        def test_less_equal_greater():
            assert _cmp(1, 2) == -1
            assert _cmp(2, 2) == 0
            assert _cmp(3, 2) == 1
        """),
    ),
    Candidate(
        "datetime",
        "_divide_and_round",
        "hard",
        "round-half-to-even division",
        _t("""
        def test_half_rounds_to_even():
            assert _divide_and_round(7, 2) == 4
            assert _divide_and_round(5, 2) == 2

        def test_negative_numerator():
            assert _divide_and_round(-7, 2) == -4

        def test_below_and_above_half():
            assert _divide_and_round(1, 3) == 0
            assert _divide_and_round(2, 3) == 1
        """),
    ),
    Candidate(
        "datetime",
        "_days_before_year",
        "easy",
        "leap-day arithmetic",
        _t("""
        def test_known_values():
            assert _days_before_year(1) == 0
            assert _days_before_year(2) == 365
            assert _days_before_year(5) == 1461
        """),
    ),
    Candidate(
        "heapq",
        "_siftdown",
        "medium",
        "heap invariant restoration",
        _t("""
        def test_moves_small_item_up():
            heap = [1, 3, 5, 2]
            _siftdown(heap, 0, 3)
            assert heap == [1, 2, 5, 3]

        def test_new_minimum_reaches_root():
            heap = [2, 4, 0]
            _siftdown(heap, 0, 2)
            assert heap == [0, 4, 2]

        def test_already_in_place():
            heap = [1, 2, 3]
            _siftdown(heap, 0, 2)
            assert heap == [1, 2, 3]
        """),
    ),
    Candidate(
        "bisect",
        "bisect_left",
        "medium",
        "binary search with bounds and key",
        _t("""
        import pytest

        def test_leftmost_insertion_point():
            assert bisect_left([1, 2, 2, 3], 2) == 1

        def test_past_the_end():
            assert bisect_left([1, 2, 3], 4) == 3

        def test_negative_lo_raises():
            with pytest.raises(ValueError):
                bisect_left([1], 1, lo=-1)

        def test_key():
            assert bisect_left([(1, "a"), (3, "b")], 2, key=lambda t: t[0]) == 1
        """),
    ),
    Candidate(
        "bisect",
        "bisect_right",
        "medium",
        "binary search, rightmost",
        _t("""
        def test_rightmost_insertion_point():
            assert bisect_right([1, 2, 2, 3], 2) == 3

        def test_empty():
            assert bisect_right([], 5) == 0

        def test_hi_bound():
            assert bisect_right([1, 2, 3], 3, hi=2) == 2
        """),
    ),
    Candidate(
        "quopri",
        "unhex",
        "medium",
        "hex digit classification",
        _t("""
        import pytest

        def test_lower_and_upper():
            assert unhex(b"ff") == 255
            assert unhex(b"1A") == 26

        def test_empty():
            assert unhex(b"") == 0

        def test_non_hex_digit():
            with pytest.raises(AssertionError):
                unhex(b"g")
        """),
    ),
    Candidate(
        "optparse",
        "_parse_num",
        "medium",
        "radix detection by prefix",
        _t("""
        def test_prefixes():
            assert _parse_num("0x1f", int) == 31
            assert _parse_num("0b101", int) == 5
            assert _parse_num("017", int) == 15
            assert _parse_num("42", int) == 42

        def test_bare_binary_prefix():
            assert _parse_num("0b", int) == 0
        """),
    ),
    Candidate(
        "platform",
        "_norm_version",
        "easy",
        "numeric normalisation with fallback",
        _t("""
        def test_plain():
            assert _norm_version("10.0.19045") == "10.0.19045"

        def test_with_build():
            assert _norm_version("6.1", "7601") == "6.1.7601"

        def test_leading_zeros_and_truncation():
            assert _norm_version("1.02.3.4") == "1.2.3"

        def test_non_numeric_kept():
            assert _norm_version("1.a.3") == "1.a.3"
        """),
    ),
    Candidate(
        "wsgiref.util",
        "guess_scheme",
        "easy",
        "membership test on environ",
        _t("""
        def test_https_values():
            for value in ("yes", "on", "1"):
                assert guess_scheme({"HTTPS": value}) == "https"

        def test_default_http():
            assert guess_scheme({}) == "http"
            assert guess_scheme({"HTTPS": "off"}) == "http"
        """),
    ),
    Candidate(
        "wsgiref.util",
        "shift_path_info",
        "hard",
        "path shifting with normalisation",
        _t("""
        def test_shifts_one_segment():
            env = {"SCRIPT_NAME": "/a", "PATH_INFO": "/b/c"}
            assert shift_path_info(env) == "b"
            assert env["SCRIPT_NAME"] == "/a/b"
            assert env["PATH_INFO"] == "/c"

        def test_empty_path_info():
            assert shift_path_info({"PATH_INFO": ""}) is None

        def test_trailing_slash():
            env = {"SCRIPT_NAME": "", "PATH_INFO": "/x/"}
            assert shift_path_info(env) == "x"
            assert env["PATH_INFO"] == "/"
        """),
    ),
    Candidate(
        "xml.dom.minidom",
        "_nssplit",
        "easy",
        "qualified-name split",
        _t("""
        def test_prefixed():
            assert list(_nssplit("a:b")) == ["a", "b"]

        def test_unprefixed():
            assert _nssplit("b") == (None, "b")
        """),
    ),
    Candidate(
        "operator",
        "length_hint",
        "hard",
        "protocol fallbacks and validation",
        _t("""
        import pytest

        def test_sized():
            assert length_hint([1, 2, 3]) == 3

        def test_iterator_hint():
            assert length_hint(iter([1, 2])) == 2

        def test_default_when_unknown():
            assert length_hint(object(), 5) == 5

        def test_non_int_default_raises():
            with pytest.raises(TypeError):
                length_hint([], "x")
        """),
    ),
    Candidate(
        "operator",
        "concat",
        "easy",
        "sequence check before addition",
        _t("""
        import pytest

        def test_sequences():
            assert concat([1], [2]) == [1, 2]
            assert concat("a", "b") == "ab"

        def test_non_sequence_raises():
            with pytest.raises(TypeError):
                concat(1, 2)
        """),
    ),
    Candidate(
        "ipaddress",
        "_count_righthand_zero_bits",
        "medium",
        "bit arithmetic with cap",
        _t("""
        def test_zero_returns_bits():
            assert _count_righthand_zero_bits(0, 32) == 32

        def test_trailing_zeros():
            assert _count_righthand_zero_bits(8, 32) == 3
            assert _count_righthand_zero_bits(1, 32) == 0

        def test_capped_at_bits():
            assert _count_righthand_zero_bits(2 ** 40, 32) == 32
        """),
    ),
    Candidate(
        "ipaddress",
        "v4_int_to_packed",
        "easy",
        "range validation via exception",
        _t("""
        import pytest

        def test_loopback():
            assert v4_int_to_packed(0x7F000001) == b"\\x7f\\x00\\x00\\x01"

        def test_out_of_range():
            with pytest.raises(ValueError):
                v4_int_to_packed(2 ** 32)
            with pytest.raises(ValueError):
                v4_int_to_packed(-1)
        """),
    ),
    Candidate(
        "genericpath",
        "commonprefix",
        "medium",
        "min/max comparison scan",
        _t("""
        def test_strings():
            assert commonprefix(["/usr/lib", "/usr/local"]) == "/usr/l"

        def test_empty_list():
            assert commonprefix([]) == ""

        def test_identical():
            assert commonprefix(["abc", "abc"]) == "abc"

        def test_lists():
            assert commonprefix([[1, 2], [1, 3]]) == [1]
        """),
    ),
    Candidate(
        "genericpath",
        "_splitext",
        "hard",
        "extension split with leading dots",
        _t("""
        def test_simple():
            assert _splitext("a/b.txt", "/", None, ".") == ("a/b", ".txt")

        def test_hidden_file():
            assert _splitext(".bashrc", "/", None, ".") == (".bashrc", "")

        def test_dot_in_directory_only():
            assert _splitext("a.b/c", "/", None, ".") == ("a.b/c", "")

        def test_last_extension():
            assert _splitext("x.tar.gz", "/", None, ".") == ("x.tar", ".gz")
        """),
    ),
    Candidate(
        "textwrap",
        "indent",
        "medium",
        "optional predicate over lines",
        _t("""
        def test_indents_each_line():
            assert indent("a\\nb", "> ") == "> a\\n> b"

        def test_blank_lines_skipped_by_default():
            assert indent("a\\n\\nb", "  ") == "  a\\n\\n  b"

        def test_predicate():
            assert indent("a\\n\\nb", "+", lambda line: True) == "+a\\n+\\n+b"
        """),
    ),
    Candidate(
        "difflib",
        "_format_range_unified",
        "easy",
        "range formatting edge cases",
        _t("""
        def test_single_line():
            assert _format_range_unified(0, 1) == "1"

        def test_range():
            assert _format_range_unified(0, 3) == "1,3"

        def test_empty_range():
            assert _format_range_unified(5, 5) == "5,0"
        """),
    ),
    Candidate(
        "difflib",
        "_format_range_context",
        "easy",
        "context-format ranges",
        _t("""
        def test_single_line():
            assert _format_range_context(0, 1) == "1"

        def test_range():
            assert _format_range_context(0, 3) == "1,3"

        def test_empty_range():
            assert _format_range_context(5, 5) == "5"
        """),
    ),
    Candidate(
        "email.utils",
        "unquote",
        "medium",
        "quote and bracket stripping",
        _t("""
        def test_double_quotes():
            assert unquote('"a b"') == "a b"

        def test_angle_brackets():
            assert unquote("<x@y>") == "x@y"

        def test_single_character():
            assert unquote('"') == '"'

        def test_escaped_quote():
            assert unquote('"a\\\\"b"') == 'a"b'
        """),
    ),
    Candidate(
        "html",
        "escape",
        "easy",
        "optional quote escaping",
        _t("""
        def test_markup():
            assert escape('<a href="x">&') == "&lt;a href=&quot;x&quot;&gt;&amp;"

        def test_quote_flag():
            assert escape("'") == "&#x27;"
            assert escape("'", quote=False) == "'"
        """),
    ),
    Candidate(
        "smtplib",
        "quoteaddr",
        "medium",
        "address normalisation",
        _t("""
        def test_display_name_dropped():
            assert quoteaddr("John <j@x.com>") == "<j@x.com>"

        def test_bare_address():
            assert quoteaddr("j@x.com") == "<j@x.com>"

        def test_empty_angle_address():
            assert quoteaddr("<>") == "<>"
        """),
    ),
    Candidate(
        "string",
        "capwords",
        "easy",
        "split/capitalise/join",
        _t("""
        def test_collapses_whitespace():
            assert capwords("hello   world") == "Hello World"

        def test_custom_separator():
            assert capwords("a-b", "-") == "A-B"
        """),
    ),
    Candidate(
        "glob",
        "_ishidden",
        "easy",
        "leading-dot check",
        _t("""
        def test_hidden_and_visible():
            assert _ishidden(".git") is True
            assert _ishidden("src") is False
        """),
    ),
    Candidate(
        "requests.utils",
        "unquote_header_value",
        "medium",
        "quoted header values",
        _t("""
        def test_quoted():
            assert unquote_header_value('"abc"') == "abc"

        def test_unquoted():
            assert unquote_header_value("abc") == "abc"

        def test_escaped_quote():
            assert unquote_header_value('"a\\\\"b"') == 'a"b'
        """),
    ),
    Candidate(
        "requests.utils",
        "dotted_netmask",
        "easy",
        "bit mask to dotted quad",
        _t("""
        def test_common_masks():
            assert dotted_netmask(24) == "255.255.255.0"
            assert dotted_netmask(8) == "255.0.0.0"
            assert dotted_netmask(32) == "255.255.255.255"
        """),
    ),
    Candidate(
        "requests.utils",
        "is_ipv4_address",
        "easy",
        "validation via exception",
        _t("""
        def test_valid_and_invalid():
            assert is_ipv4_address("127.0.0.1") is True
            assert is_ipv4_address("300.1.1.1") is False
            assert is_ipv4_address("abc") is False
        """),
    ),
    Candidate(
        "requests.utils",
        "is_valid_cidr",
        "hard",
        "nested validation with early returns",
        _t("""
        def test_valid():
            assert is_valid_cidr("192.168.0.0/24") is True

        def test_mask_out_of_range():
            assert is_valid_cidr("192.168.0.0/33") is False
            assert is_valid_cidr("192.168.0.0/0") is False

        def test_malformed():
            assert is_valid_cidr("192.168.0.0") is False
            assert is_valid_cidr("1.2.3.4/x") is False
            assert is_valid_cidr("a/24") is False
        """),
    ),
)


def _package_of(module: str) -> tuple[str, str, str]:
    """(distribution, version, licence) for a module."""
    root = module.split(".")[0]
    if root in _STDLIB_NAMES:
        return "cpython", platform.python_version(), "PSF-2.0"
    for dist in importlib.metadata.packages_distributions().get(root, []):
        meta = importlib.metadata.metadata(dist)
        licence = meta.get("License-Expression") or meta.get("License") or ""
        if not licence or len(licence) > 40:
            classifiers = [
                c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
            ]
            licence = classifiers[0].rsplit("::", 1)[-1].strip() if classifiers else "unknown"
        return dist, importlib.metadata.version(dist), licence
    return root, "unknown", "unknown"


def _module_imports(tree: ast.Module) -> dict[str, str]:
    """Names bound by top-level imports of standard-library modules only."""
    bound: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _STDLIB_NAMES:
                    name = alias.asname or alias.name.split(".")[0]
                    bound[name] = ast.unparse(ast.Import(names=[alias]))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.split(".")[0] in _STDLIB_NAMES
        ):
            for alias in node.names:
                bound[alias.asname or alias.name] = ast.unparse(
                    ast.ImportFrom(module=node.module, names=[alias], level=0)
                )
    return bound


def _free_names(node: ast.FunctionDef) -> set[str]:
    bound = {a.arg for a in ast.walk(node) if isinstance(a, ast.arg)}
    bound |= {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    bound |= {
        n.name
        for n in ast.walk(node)
        if isinstance(n, ast.FunctionDef | ast.ClassDef) and n is not node
    }
    for n in ast.walk(node):
        if isinstance(n, ast.Import | ast.ImportFrom):
            bound |= {(a.asname or a.name).split(".")[0] for a in n.names}
    loads = {
        n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    return loads - bound - set(dir(builtins)) - {node.name}


def harvest(candidate: Candidate) -> tuple[dict[str, object] | None, str]:
    module = importlib.import_module(candidate.module)
    path = Path(module.__file__ or "")
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == candidate.function),
        None,
    )
    if node is None:
        return None, "no top-level pure-Python definition"
    if node.decorator_list:
        return None, "decorated"
    start = node.lineno
    segment = "\n".join(text.splitlines()[start - 1 : node.end_lineno]) + "\n"
    imports = _module_imports(tree)
    free = _free_names(node)
    unresolved = sorted(free - imports.keys())
    if unresolved:
        return None, f"depends on module globals {unresolved}"
    header = "\n".join(sorted({imports[name] for name in free}))
    function_code = f"{header}\n\n\n{segment}" if header else segment

    dist, version, licence = _package_of(candidate.module)
    stdlib_root = Path(sysconfig.get_paths()["stdlib"])
    try:
        relative = "Lib/" + path.relative_to(stdlib_root).as_posix()
    except ValueError:
        relative = path.as_posix().split("site-packages/")[-1]
    return {
        "id": f"real/{candidate.module}.{candidate.function}",
        "source": "real",
        "function_code": function_code,
        "function_name": candidate.function,
        "docstring": ast.get_docstring(node),
        "reference_solution": function_code,
        "reference_tests": candidate.tests,
        "imports": sorted({name for name in free if name in imports}),
        "difficulty": candidate.difficulty,
        "origin": f"{dist} {version}: {relative} lines {start}-{node.end_lineno}",
        "licence": licence,
        "source_revision": f"{dist}=={version}; extracted text sha256 "
        + hashlib.sha256(segment.encode("utf-8")).hexdigest(),
        "review_status": REVIEW_STATUS,
        "tests_origin": TESTS_ORIGIN,
        "selection_reason": candidate.why,
    }, "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    records = []
    for candidate in CANDIDATES:
        record, reason = harvest(candidate)
        status = "ok " if record else "SKIP"
        print(f"{status} {candidate.module}.{candidate.function}: {reason}")
        if record:
            records.append(record)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as sink:
        for record in records:
            record = {k: v for k, v in record.items() if k != "selection_reason"} | {
                "difficulty": f"{record['difficulty']} ({record['selection_reason']})"
            }
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\n{len(records)} functions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
