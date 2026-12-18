"""Execute the documented synthetic input-contract example."""
from pathlib import Path


def test_documented_input_contract_example():
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/INPUT_CONTRACT.md").read_text(encoding="utf-8")
    opening = "~~~python" + chr(10)
    closing = chr(10) + "~~~"

    assert text.count(opening) == 1
    code = text.split(opening, 1)[1].split(closing, 1)[0]
    namespace = {}
    exec(compile(code, "INPUT_CONTRACT.md", "exec"), namespace)
    assert namespace["result"]["passes"].shape == (2, 2, 2, 3)
