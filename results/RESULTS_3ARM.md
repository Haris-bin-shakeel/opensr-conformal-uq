# Three-arm sampler comparison (2026-08, RTX 3090; protocol: ../PROTOCOL.md)
| Arm | Sampler | Spearman raw | Spearman patch | Test FNR raw | Test FNR patch | t_alpha raw |
|---|---|---|---|---|---|---|
| June original (Kaggle T4) | DDIM-50, eta .95, HM on | 0.5142 | 0.5879 | 0.0542 | 0.0210 | 0.001908 |
| V = June re-run (3090) | DDIM-50, eta .95, HM on | 0.4963 | 0.5707 | 0.0670 | 0.0430 | 0.001960 |
| A | DDPM-1000, eta 1.0, HM on | 0.5158 | 0.5758 | 0.0639 | 0.0443 | 0.001953 |
| B | DDIM-50, eta .95, HM off | 0.5018 | 0.5712 | 0.0633 | 0.0449 | 0.002336 |

Reading: 20x more sampling steps leave the sigma scale unchanged (t_alpha 0.4% shift) and per-pass spectral correction compresses sigma magnitude (~19%) without changing its correlation structure => the weak sigma-error correlation is model-level, not a sampler or correction artifact. Patch pooling + CRC improves every arm; FNR <= 0.10 everywhere.
