from importlib import import_module

METHODS = {
    "ours_s2_64k": ("ours", "OursS2"), "ours_bplus_256k": ("ours", "OursBPlus"), "subspacead_g": ("ours", "SubspaceAD"), "local_subspace_b": ("ours", "LocalSubspace"),
    "patchcore_edge": ("official", "PatchCoreEdge"), "patchcore_lite_official": ("official", "PatchCoreLite"), "patchcore_lite_paper": ("official", "PatchCoreLitePaper"),
    "padim_edge": ("official", "PadimEdge"), "padim_lite": ("official", "PadimLiteM"), "procon": ("official", "ProCon"),
    "adit_base": ("official", "ADiT"), "adit_small": ("official", "ADiTSmall"),
    "tinyglass": ("official", "TinyGLASS"), "tinyglass_released_ckpt": ("official", "TinyGLASSReleased"),
    "patchcore_wrn50_1pct": ("anomalib_models", "PatchCore"), "patchcore_wrn50_10pct": ("anomalib_models", "PatchCore10"),
    "anomalydino_s": ("anomalib_models", "AnomalyDINO"), "rad": ("anomalib_models", "RAD"),
    "efficientad_s": ("anomalib_models", "EfficientAD"), "efficientad_m": ("anomalib_models", "EfficientADM"), "stfpm_mbv2": ("anomalib_models", "STFPMEdge"),
    "supersimplenet": ("anomalib_models", "SuperSimpleNet"), "dinomaly_b": ("anomalib_models", "Dinomaly"), "inp_former_b": ("anomalib_models", "INPFormer"),
}


def get(name):
    mod, cls = METHODS[name]
    return getattr(import_module(f"harness.adapters.{mod}"), cls)
