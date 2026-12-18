# Optional LR input contract

`input_contract.validate_lr_input` is an **opt-in** check. It is not
automatically called by the existing inference interface and does not change
legacy behavior.

It compares caller-declared band names and units against caller-supplied
expectations, checks tensor shape/dtype/finiteness, and requires an all-valid
boolean spatial mask. An optional value range is also caller-supplied.

These checks cannot prove that declarations match the physical sensor data.
The function does not infer bands, detect nodata, normalize, reorder, resample,
or process partially masked images. Zero values are not automatically treated
as nodata. Verify provenance and validity masks independently.

## Executable synthetic example

The names, units and all-valid mask below are invented **only for this toy
example**. Do not treat them as a Sentinel-2 data specification.

~~~python
import torch

from input_contract import validate_lr_input
from hr_free_inference import generate_and_summarize

lr = torch.zeros((2, 2, 3), dtype=torch.float32)
synthetic_mask = torch.ones((2, 3), dtype=torch.bool)

validate_lr_input(
    lr,
    declared_bands=["band_a", "band_b"],
    expected_bands=["band_a", "band_b"],
    declared_units="synthetic",
    expected_units="synthetic",
    valid_mask=synthetic_mask,
    value_range=(0.0, 1.0),
)

def toy_generator(value, index):
    return value + index * 0.1

result = generate_and_summarize(lr, toy_generator, n_runs=2)
assert result["passes"].shape == (2, 2, 2, 3)
assert result["sigma_raw"].shape == (2, 3)
~~~

This toy generator is not LDSR-S2 and does not demonstrate 4×
super-resolution, real-data calibration or a risk guarantee. A real adapter
has its own model, preprocessing, checkpoint and output-shape requirements.
