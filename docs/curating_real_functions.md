# Curating the real-function split

This is the one dataset no script can produce. It is also the split that decides
whether your results mean anything: MBPP and HumanEval are public and almost
certainly inside Qwen2.5-Coder's pretraining data, so a strong score on them
measures a mixture of capability and memorisation. This split is the
uncontaminated comparison point, and it is what you point at when an examiner
asks *"does this work on real code?"*.

Budget about two hours. Target 30–50 functions.

**Write the file to `data/real_functions.jsonl`.** It is the only data file
tracked in git — everything else under `data/` is ignored, because everything
else is reproducible and this is not. Losing it costs you the two hours again.

## Format

One JSON object per line. Fields marked required must be present.

| Field | Required | Notes |
| ----- | -------- | ----- |
| `id` | yes | Unique. Suggested form: `real/<package>-<function>` |
| `source` | — | Forced to `"real"` on load; you may omit it |
| `function_code` | yes | The complete function, exactly as it will be shown to the model |
| `function_name` | yes | Must be **defined** in `function_code`, not merely mentioned |
| `reference_solution` | yes | The known-correct implementation that gets executed. Normally identical to `function_code` |
| `docstring` | no | `null` if none |
| `reference_tests` | no | pytest code assuming the function is already in scope — **no import line**. `null` if you are not writing tests by hand |
| `imports` | no | Root module names; computed automatically if omitted |
| `difficulty` | no | Free text, e.g. `"easy"`. `null` if unused |

Validation runs on load. An example is rejected if `function_code` or
`reference_solution` fails to parse, or if `function_name` is not defined in
both. Rejections are logged with a reason, so run the build script after each
batch of ten rather than at the very end.

**Do not pick a function whose name begins with `test`.** The implementation
and its tests share one module, so pytest would collect the function under test
as a test case and fail resolving its parameters as fixtures. This is rejected
at load time with an explicit message — three MBPP tasks hit it.

## Worked examples

```json
{"id": "real/textwrap-shorten", "function_name": "shorten", "docstring": "Collapse and truncate the given text to fit in the given width.", "function_code": "def shorten(text, width, placeholder=' [...]'):\n    if width < len(placeholder):\n        raise ValueError('placeholder too large for max width')\n    words = text.split()\n    if not words:\n        return ''\n    result = words[0]\n    for word in words[1:]:\n        if len(result) + 1 + len(word) <= width:\n            result += ' ' + word\n        else:\n            return result[: width - len(placeholder)].rstrip() + placeholder\n    return result if len(result) <= width else result[: width - len(placeholder)].rstrip() + placeholder\n", "reference_solution": "def shorten(text, width, placeholder=' [...]'):\n    if width < len(placeholder):\n        raise ValueError('placeholder too large for max width')\n    words = text.split()\n    if not words:\n        return ''\n    result = words[0]\n    for word in words[1:]:\n        if len(result) + 1 + len(word) <= width:\n            result += ' ' + word\n        else:\n            return result[: width - len(placeholder)].rstrip() + placeholder\n    return result if len(result) <= width else result[: width - len(placeholder)].rstrip() + placeholder\n", "reference_tests": "def test_short_text_is_unchanged():\n    assert shorten('hello world', 20) == 'hello world'\n\n\ndef test_long_text_is_truncated():\n    assert shorten('one two three four', 12).endswith(' [...]')\n\n\ndef test_empty_text():\n    assert shorten('   ', 10) == ''\n\n\ndef test_placeholder_wider_than_width_raises():\n    import pytest\n    with pytest.raises(ValueError):\n        shorten('anything', 2)\n", "imports": [], "difficulty": "medium"}
{"id": "real/urllib-splitport", "function_name": "split_port", "docstring": "Split a host:port string into (host, port).", "function_code": "def split_port(netloc):\n    if not netloc:\n        raise ValueError('empty netloc')\n    if netloc.startswith('['):\n        end = netloc.find(']')\n        if end < 0:\n            raise ValueError('unterminated IPv6 literal')\n        host = netloc[1:end]\n        rest = netloc[end + 1:]\n    else:\n        host, _, rest = netloc.partition(':')\n        rest = ':' + rest if rest else ''\n    if not rest:\n        return host, None\n    if not rest.startswith(':'):\n        raise ValueError('malformed netloc')\n    digits = rest[1:]\n    if not digits.isdigit():\n        raise ValueError('port must be numeric')\n    return host, int(digits)\n", "reference_solution": "def split_port(netloc):\n    if not netloc:\n        raise ValueError('empty netloc')\n    if netloc.startswith('['):\n        end = netloc.find(']')\n        if end < 0:\n            raise ValueError('unterminated IPv6 literal')\n        host = netloc[1:end]\n        rest = netloc[end + 1:]\n    else:\n        host, _, rest = netloc.partition(':')\n        rest = ':' + rest if rest else ''\n    if not rest:\n        return host, None\n    if not rest.startswith(':'):\n        raise ValueError('malformed netloc')\n    digits = rest[1:]\n    if not digits.isdigit():\n        raise ValueError('port must be numeric')\n    return host, int(digits)\n", "reference_tests": null, "imports": [], "difficulty": "medium"}
```

Producing the escaped JSON by hand is miserable. Write each function in a normal
`.py` file and convert:

```python
import json, pathlib

code = pathlib.Path("scratch/shorten.py").read_text()
print(
    json.dumps(
        {
            "id": "real/textwrap-shorten",
            "function_name": "shorten",
            "function_code": code,
            "reference_solution": code,
            "docstring": None,
            "reference_tests": None,
            "imports": [],
            "difficulty": None,
        }
    )
)
```

## What makes a good pick

**Take real code from real packages.** `requests`, `click`, `pydantic`, `httpx`,
`textwrap`, `urllib`, small utility libraries you have read. Copy the function
as it is written, including its awkward parts.

**Choose functions with branching.** Mutation testing works by flipping
operators and negating conditions. A function with no `if`, no comparison and no
loop generates almost no useful mutants, so it contributes nothing to the metric
you care about. Aim for two to five branches.

**Choose clear input/output contracts.** Pure-ish functions: arguments in, value
out, maybe an exception. Boundary conditions and error paths are ideal, because
that is exactly where the hollow-test failure mode shows up.

**Keep them self-contained.** If the function needs a database connection, a
network call or three mocks, it is a bad test target — and the sandbox has no
network anyway. Standard-library imports are fine; anything not in the sandbox
image will fail verification.

**Vary the difficulty.** A few easy, mostly medium, a few genuinely tricky. A
uniformly easy split will not separate your baselines from your trained model.

## What to avoid

**Do not generate the functions with an AI.** It defeats the entire purpose of
the split. The point is code the base model may not have memorised *and* that
was written by a human for a real reason.

**Do not pick functions that are too complex.** If you cannot state the contract
in one sentence, an examiner will not follow your example either.

**Do not skip the manual read.** While curating, read what you are collecting.
You will need to talk about these functions in the viva, and noticing that (say)
half of them have an under-tested error path is itself a finding.

## Checking your work

```bash
uv run python scripts/build_datasets.py --skip-verify   # schema only, fast
uv run python scripts/build_datasets.py                  # + executes everything
```

The second form runs each `reference_solution` against its `reference_tests` in
the sandbox and drops anything that fails, so a typo in your JSON surfaces as a
dropped example rather than as a permanently-zero reward during training three
weeks from now. Statistics land in `docs/datasets.md`.
