import numpy as np


def xywh2ltwh(box):
    result = np.array(box, copy=True)
    result[..., :2] -= result[..., 2:4] / 2
    return result
