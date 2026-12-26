"""SC203: kilobyte-scale quantized PCA-complement subspaces for anomaly localization.

Typical use (CPU is fine once features exist)::

    from lasq_ad import fit_pca_spectrum, compute_build_cov_f64, encode_bank, load_bank, score_images

    spectra = [fit_pca_spectrum(t) for t in build_tokens]           # one per scale (392, 784)
    covs = [compute_build_cov_f64(t)[1] for t in build_tokens]      # GPTQ Hessians
    bank = encode_bank(spectra, "Comp-LDCT-GPTQ4", budget_kib=64, covs=covs)
    loaded = load_bank(bank["payload"])                              # dequantize + QR
    scores, maps = score_images(test_tokens, loaded)

Method names are defined in :mod:`lasq_ad.naming` (see NAMING.md).
"""

from .bank import RECIPES, encode_bank, load_bank
from .metrics import evaluate_predictions, exact_aupro_reference, paired_image_bootstrap
from .naming import METHOD_BY_NAME, METHODS, parse_legacy
from .pca import PCASpectrum, compute_build_cov_f64, fit_pca_spectrum, make_spectrum_for_tau
from .scoring import score_images
from .stats import holm_bonferroni_adjust, stratified_class_level_inference

__all__ = [
    "METHODS",
    "METHOD_BY_NAME",
    "PCASpectrum",
    "RECIPES",
    "compute_build_cov_f64",
    "encode_bank",
    "evaluate_predictions",
    "exact_aupro_reference",
    "fit_pca_spectrum",
    "holm_bonferroni_adjust",
    "load_bank",
    "make_spectrum_for_tau",
    "paired_image_bootstrap",
    "parse_legacy",
    "score_images",
    "stratified_class_level_inference",
]
__version__ = "1.0.0"
