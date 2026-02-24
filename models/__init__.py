from .srcnn import SRCNN
from .esrgan import ESRGAN
from .bsrgan import BSRGAN
from .swinir import SwinIR
from .restormer import Restormer
from .mirnetv2 import Mirnetv2
from .fenet import Fenet
from .haunet import Haunet
from .neuropdiff import Neuropdiff


def get_model(name):
    name = name.lower()

    if name == "srcnn":
        return SRCNN()
    elif name == "esrgan":
        return ESRGAN()
    elif name == "bsrgan":
        return BSRGAN()
    elif name == "swinir":
        return SwinIR()
    elif name == "restormer":
        return Restormer()
    elif name == "mirnetv2":
        return Mirnetv2()
    elif name == "fenet":
        return Fenet()
    elif name == "haunet":
        return Haunet()
    elif name == "neuropdiff":
        return Neuropdiff()
    else:
        raise ValueError("Invalid model name")