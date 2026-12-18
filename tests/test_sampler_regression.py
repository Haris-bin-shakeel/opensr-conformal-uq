
import ast
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SAMPLER = Path(__file__).resolve().parents[1] / "uq2_sampler.py"


def sampler_nodes():
    tree = ast.parse(SAMPLER.read_text())
    function = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "process_split"
    )
    loop = next(n for n in function.body if isinstance(n, ast.For))
    return function, loop


def assigned_name(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
        if isinstance(target, ast.Name):
            return target.id
    return None


def actual_sampler_scores(samples):
    # Extract and execute the original score statements, not the whole
    # sampler script. CPU is intentional for this synthetic regression.
    _, loop = sampler_nodes()
    names = [assigned_name(n) for n in loop.body]
    start = names.index("mean_sq")
    end = names.index("sigma_raw_np")

    block = ast.Module(body=loop.body[start:end + 1], type_ignores=[])
    code = compile(ast.fix_missing_locations(block), str(SAMPLER), "exec")

    namespace = {
        "torch": torch,
        "F": F,
        "device": "cpu",
        "stack_t": torch.tensor(samples, dtype=torch.float32),
    }
    exec(code, namespace)

    return namespace["sigma_raw_np"], namespace["sigma_patch_np"]


def box5(array):
    padded = np.pad(array, ((0, 0), (2, 2), (2, 2)))
    channels, height, width = array.shape

    return np.array([
        [
            [padded[c, y:y+5, x:x+5].sum() / 25.0
             for x in range(width)]
            for y in range(height)
        ]
        for c in range(channels)
    ])


def test_sampler_scores_against_numpy():
    rng = np.random.default_rng(123)
    samples = rng.uniform(0.1, 0.9, size=(4, 4, 7, 7)).astype(np.float32)

    raw, patch = actual_sampler_scores(samples)

    # Independent formulas, computed in float64 for numerical stability.
    x = samples.astype(np.float64)
    expected_raw = x.std(axis=0, ddof=1).mean(axis=0)
    second = box5((x * x).mean(axis=0))
    mean = box5(x.mean(axis=0))
    expected_patch = np.sqrt(np.maximum((second - mean * mean).mean(axis=0), 1e-12))

    np.testing.assert_allclose(raw, expected_raw, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(patch, expected_patch, rtol=2e-5, atol=2e-6)


def test_identical_gradient_can_have_nonzero_patch_score():
    gradient = np.tile(np.linspace(0, 1, 7, dtype=np.float32), (7, 1))
    image = np.stack([gradient] * 4)
    samples = np.stack([image] * 4)

    raw, patch = actual_sampler_scores(samples)

    assert np.max(np.abs(raw)) < 1e-7
    assert patch[3, 3] > 0.1


def test_seed_expression_is_split_local_in_original_source():
    _, loop = sampler_nodes()

    # process_split enumerates its own roi_list.
    assert isinstance(loop.iter, ast.Call)
    assert isinstance(loop.iter.func, ast.Name)
    assert loop.iter.func.id == "enumerate"
    assert len(loop.iter.args) == 1
    assert isinstance(loop.iter.args[0], ast.Name)
    assert loop.iter.args[0].id == "roi_list"

    seed_calls = [
        n for n in ast.walk(loop)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "torch"
        and n.func.attr == "manual_seed"
    ]
    assert len(seed_calls) == 1
    expression = ast.Expression(body=seed_calls[0].args[0])
    code = compile(ast.fix_missing_locations(expression), "<seed>", "eval")

    def seed(idx, i):
        return eval(code, {"__builtins__": {}}, {"idx": idx, "i": i})

    assert seed(0, 0) == 1000
    assert seed(0, 9) == 1009
    assert seed(24, 0) == 25000
