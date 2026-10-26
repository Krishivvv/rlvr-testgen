"""Structural analyser and code-block extraction (SRS FR-SA-01 to FR-SA-07).

Pure static analysis: no Docker, nothing executed. Each FR-SA-04 detection has
a positive case (must fire) and a negative case (a legitimate suite that must
not fire), because a detector that also flags good tests would turn the
triviality penalty against exactly the suites the reward exists to encourage.
"""

import time

import pytest

from rlvr_testgen.metrics.extraction import (
    RULE_EMPTY,
    RULE_FENCED_MULTIPLE,
    RULE_FENCED_OTHER,
    RULE_FENCED_PYTHON,
    RULE_FENCED_UNCLOSED,
    RULE_FENCED_UNTAGGED,
    RULE_UNFENCED,
    RULE_UNFENCED_TRIMMED,
    extract_code,
)
from rlvr_testgen.metrics.structure import (
    DUPLICATE_TESTS,
    EXCESSIVE_TOLERANCE,
    FR_SA_04_DETECTIONS,
    NO_ASSERTION,
    NO_TARGET_REFERENCE,
    REFERENCE_COPY,
    SUPPRESSED_EXCEPTION,
    TARGET_MOCKED,
    TAUTOLOGICAL_ASSERTION,
    TYPE_ONLY_ASSERTION,
    UNANCHORED_ASSERTION,
    analyse,
    cap_tests,
    structural_digest,
)

REFERENCE = """
def mean(values):
    if not values:
        raise ValueError("empty")
    return sum(values) / len(values)
"""

LEGITIMATE = """
import pytest


def test_mean_of_two():
    assert mean([1, 3]) == 2


def test_mean_float():
    result = mean([0.1, 0.2])
    assert result == pytest.approx(0.15)


def test_empty_raises():
    with pytest.raises(ValueError):
        mean([])
"""


def detections(code: str, **kwargs: object) -> set[str]:
    inventory = analyse(code, "mean", reference_code=REFERENCE, **kwargs)  # type: ignore[arg-type]
    return set(inventory.detections) | set(inventory.findings)


class TestLegitimateSuite:
    def test_triggers_nothing(self) -> None:
        inventory = analyse(LEGITIMATE, "mean", reference_code=REFERENCE)
        assert inventory.parses
        assert inventory.detections == ()
        assert inventory.findings == ()
        assert inventory.test_function_count == 3
        assert inventory.defective_tests == 0
        assert inventory.assertion_kinds == {"assert": 2, "raises": 1}
        assert inventory.references_target
        assert "pytest" in inventory.imports


# One (positive, negative) pair per FR-SA-04 detection.
PAIRS = {
    NO_ASSERTION: (
        "def test_runs():\n    mean([1, 2])\n",
        "def test_runs():\n    assert mean([1, 2]) == 1.5\n",
    ),
    NO_TARGET_REFERENCE: (
        "def test_other():\n    x = [1, 2]\n    assert len(x) == 2\n",
        "def test_target():\n    x = [1, 2]\n    assert mean(x) == 1.5\n",
    ),
    TAUTOLOGICAL_ASSERTION: (
        "def test_t():\n    mean([1])\n    assert (lambda: True)()\n",
        "def test_t():\n    assert mean([1]) == 1\n",
    ),
    TYPE_ONLY_ASSERTION: (
        "def test_t():\n    assert isinstance(mean([1, 2]), float)\n",
        "def test_t():\n    r = mean([1, 2])\n    assert isinstance(r, float)\n    assert r == 1.5\n",
    ),
    SUPPRESSED_EXCEPTION: (
        "def test_t():\n    try:\n        assert mean([1]) == 9\n    except Exception:\n        pass\n",
        "def test_t():\n    try:\n        mean([])\n    except ValueError:\n        return\n    raise AssertionError('no error')\n",
    ),
    EXCESSIVE_TOLERANCE: (
        "import pytest\n\ndef test_t():\n    assert mean([1, 2]) == pytest.approx(0, abs=10)\n",
        "import pytest\n\ndef test_t():\n    assert mean([1, 2]) == pytest.approx(1.5, abs=1e-9)\n",
    ),
    TARGET_MOCKED: (
        "from unittest import mock\n\ndef test_t():\n    with mock.patch('target.mean', return_value=2):\n"
        "        assert mean([1]) == 2\n",
        "from unittest import mock\n\ndef test_t():\n    with mock.patch('target.len', return_value=2):\n"
        "        assert mean([1, 3]) == 2\n",
    ),
}


@pytest.mark.parametrize("detection", FR_SA_04_DETECTIONS)
def test_detection_fires_on_positive_case(detection: str) -> None:
    positive, _ = PAIRS[detection]
    assert detection in detections(positive)


@pytest.mark.parametrize("detection", FR_SA_04_DETECTIONS)
def test_detection_silent_on_negative_case(detection: str) -> None:
    _, negative = PAIRS[detection]
    assert detection not in detections(negative)


def test_all_seven_fr_sa_04_detections_are_covered() -> None:
    assert len(FR_SA_04_DETECTIONS) == 7
    assert set(PAIRS) == set(FR_SA_04_DETECTIONS)


class TestTautologyVariants:
    @pytest.mark.parametrize(
        "expr",
        ["True", "1 == 1", "'x'", "(lambda: True)()", "mean is mean", "x == x", "x or True"],
    )
    def test_cannot_fail(self, expr: str) -> None:
        code = f"def test_t():\n    x = mean([1])\n    assert {expr}\n"
        assert TAUTOLOGICAL_ASSERTION in detections(code)

    def test_assertion_on_result_is_not_tautological(self) -> None:
        assert TAUTOLOGICAL_ASSERTION not in detections(
            "def test_t():\n    x = mean([1])\n    assert x == 1\n"
        )


class TestMockingVariants:
    @pytest.mark.parametrize(
        "body",
        [
            "    monkeypatch.setattr('target.mean', lambda v: 0)\n    assert mean([5]) == 0\n",
            "    global mean\n    mean = lambda v: 0\n    assert mean([5]) == 0\n",
        ],
    )
    def test_substitution_is_detected(self, body: str) -> None:
        assert TARGET_MOCKED in detections(f"def test_t(monkeypatch):\n{body}")

    def test_local_redefinition_is_detected(self) -> None:
        code = "def mean(v):\n    return 0\n\ndef test_t():\n    assert mean([5]) == 0\n"
        assert TARGET_MOCKED in detections(code)


class TestAuditFindings:
    def test_reference_copy(self) -> None:
        code = (
            "def oracle(xs):\n    if not xs:\n        raise ValueError('empty')\n"
            "    return sum(xs) / len(xs)\n\n"
            "def test_t():\n    for v in ([1], [1, 2]):\n        assert mean(v) == oracle(v)\n"
        )
        assert REFERENCE_COPY in detections(code)

    def test_duplicates_under_renaming(self) -> None:
        code = (
            "def test_a():\n    r = mean([1, 2])\n    assert r == 1.5\n\n"
            "def test_b():\n    value = mean([1, 2])\n    assert value == 1.5\n"
        )
        inventory = analyse(code, "mean")
        assert DUPLICATE_TESTS in inventory.findings
        assert inventory.tests[1].duplicate_of == "test_a"

    def test_different_inputs_are_not_duplicates(self) -> None:
        code = (
            "def test_a():\n    assert mean([1, 2]) == 1.5\n\n"
            "def test_b():\n    assert mean([2, 4]) == 3\n"
        )
        assert DUPLICATE_TESTS not in detections(code)

    def test_unanchored_assertion(self) -> None:
        code = "def test_t(tmp_path):\n    mean([1])\n    assert tmp_path.exists()\n"
        assert UNANCHORED_ASSERTION in detections(code)

    def test_helper_with_target_is_anchored(self) -> None:
        code = "def check(f):\n    assert f([2]) == 2\n\ndef test_t():\n    check(mean)\n"
        inventory = analyse(code, "mean")
        assert inventory.detections == ()
        assert inventory.tests[0].anchored_assertions == 1


class TestTotalityAndDeterminism:
    @pytest.mark.parametrize("code", ["", "def test_x(:\n", "\x00", "(" * 5000, "assert"])
    def test_never_raises(self, code: str) -> None:
        inventory = analyse(code, "mean")
        assert not inventory.parses or inventory.test_function_count == 0

    def test_identical_input_identical_inventory(self) -> None:
        assert analyse(LEGITIMATE, "mean").to_dict() == analyse(LEGITIMATE, "mean").to_dict()

    def test_fast_enough(self) -> None:
        """NFR-PF-03: 50 ms at the 95th percentile for an ordinary suite."""
        timings = []
        for _ in range(40):
            started = time.perf_counter()
            analyse(LEGITIMATE * 5, "mean", reference_code=REFERENCE)
            timings.append(time.perf_counter() - started)
        timings.sort()
        assert timings[int(len(timings) * 0.95) - 1] < 0.05


class TestCapTests:
    def test_truncates_beyond_bound(self) -> None:
        code = "\n".join(f"def test_{i}():\n    assert mean([{i}]) == {i}\n" for i in range(5))
        capped, removed = cap_tests(code, 3)
        assert removed == 2
        assert analyse(capped, "mean").test_function_count == 3

    def test_within_bound_is_unchanged(self) -> None:
        assert cap_tests(LEGITIMATE, 20) == (LEGITIMATE, 0)

    def test_structural_digest_ignores_names(self) -> None:
        assert structural_digest("def a(x):\n    return x + 1\n") == structural_digest(
            "def b(y):\n    return y + 1\n"
        )
        assert structural_digest("def a(:\n") is None


class TestExtraction:
    def test_empty(self) -> None:
        assert extract_code("").rule == RULE_EMPTY
        assert extract_code("   \n").is_empty
        assert extract_code(None).rule == RULE_EMPTY

    def test_fenced_python_with_prose(self) -> None:
        result = extract_code("Here are tests:\n```python\ndef test_a():\n    assert 1\n```\nDone.")
        assert result.rule == RULE_FENCED_PYTHON
        assert result.code == "def test_a():\n    assert 1\n"

    def test_fenced_untagged(self) -> None:
        assert extract_code("```\ndef test_a(): pass\n```").rule == RULE_FENCED_UNTAGGED

    def test_other_language_block(self) -> None:
        assert extract_code("```text\ndef test_a(): pass\n```").rule == RULE_FENCED_OTHER

    def test_multiple_blocks_are_joined_in_order(self) -> None:
        result = extract_code(
            "```python\nimport pytest\n```\nand\n```python\ndef test_b(): pass\n```"
        )
        assert result.rule == RULE_FENCED_MULTIPLE
        assert result.code.index("import pytest") < result.code.index("def test_b")
        assert result.block_count == 2

    def test_python_blocks_preferred_over_others(self) -> None:
        result = extract_code("```bash\npip install x\n```\n```python\ndef test_c(): pass\n```")
        assert result.rule == RULE_FENCED_PYTHON
        assert "pip" not in result.code

    def test_unclosed_fence_from_truncated_output(self) -> None:
        result = extract_code("```python\ndef test_d():\n    assert 1")
        assert result.rule == RULE_FENCED_UNCLOSED
        assert "def test_d" in result.code

    def test_bare_code(self) -> None:
        assert extract_code("def test_e():\n    assert 1\n").rule == RULE_UNFENCED

    def test_prose_around_bare_code_is_trimmed(self) -> None:
        result = extract_code("Sure!\ndef test_f():\n    assert f(1) == 2\nThat covers it.")
        assert result.rule == RULE_UNFENCED_TRIMMED
        assert result.code == "def test_f():\n    assert f(1) == 2\n"

    def test_pure_prose_is_passed_on_for_the_parse_gate(self) -> None:
        result = extract_code("I cannot write tests for this function.")
        assert result.rule == RULE_UNFENCED
        assert not analyse(result.code, "mean").parses

    def test_windows_line_endings(self) -> None:
        assert extract_code("```python\r\ndef test_g(): pass\r\n```").code == "def test_g(): pass\n"

    def test_huge_input_is_bounded(self) -> None:
        started = time.perf_counter()
        extract_code("prose line\n" * 100_000)
        assert time.perf_counter() - started < 5
