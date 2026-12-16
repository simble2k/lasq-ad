"""The Colab work split into three equal shares BY CLASS: each person runs every method on their own classes, so a difference between
two people's GPUs can never favour one method over another. Balanced on image counts (MVTec AD, VisA) and archive size (Real-IAD)."""
PARTS = {
    1: {"mvtec_ad": "cable carpet pill screw toothbrush".split(),
        "visa": "cashew chewinggum pcb3 pcb4".split(),
        "realiad": "mint mounts pcb plastic_nut plastic_plug switch toy transistor1 usb woodstick".split()},
    2: {"mvtec_ad": "capsule leather tile wood zipper".split(),
        "visa": "candle macaroni1 macaroni2 pipe_fryum".split(),
        "realiad": "end_cap eraser fire_hood phone_battery porcelain_doll rolled_strip_base sim_card_set toothbrush vcpill zipper".split()},
    3: {"mvtec_ad": "bottle grid hazelnut metal_nut transistor".split(),
        "visa": "capsules fryum pcb1 pcb2".split(),
        "realiad": "audiojack bottle_cap button_battery regulator tape terminalblock toy_brick u_block usb_adaptor wooden_beads".split()},
}


def classes(part, dataset):
    from .data import CLASSES
    return PARTS[part][dataset.replace("realiad_c1", "realiad")] if part else CLASSES[dataset]
