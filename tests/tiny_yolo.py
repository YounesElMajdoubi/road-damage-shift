"""Mini-modèle ONNX qui imite la sortie de YOLO11 ([1, 8, 8400]) avec des boîtes plantées à des positions connues.

Sert aux tests du service et au test de fumée de l'image Docker dans la CI :
    python tests/tiny_yolo.py <chemin.onnx>
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

N = 8400


def planted() -> np.ndarray:
    out = np.zeros((8, N), dtype=np.float32)
    out[:4, :] = [[320], [320], [4], [4]]  # boîtes vides ailleurs, score nul
    for k, (cx, cy, w, h, c, s) in enumerate([
        (320, 320, 128, 64, 2, 0.9),  # gardée
        (330, 322, 128, 64, 2, 0.8),  # même classe, IoU élevée : supprimée par la NMS
        (330, 322, 128, 64, 0, 0.7),  # autre classe : gardée (NMS par classe)
        (100, 100, 40, 40, 3, 0.1),  # sous le seuil 0,18
    ]):  # fmt: skip
        out[:4, k] = [cx, cy, w, h]
        out[4 + c, k] = s
    return out[None]


def tiny_yolo_onnx(path) -> str:
    const = helper.make_tensor("C", TensorProto.FLOAT, [1, 8, N], planted().ravel())
    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["images"], ["m"], keepdims=0),
         helper.make_node("Mul", ["m", "zero"], ["z"]),
         helper.make_node("Add", ["z", "C"], ["output0"])],
        "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 8, N])],
        [const, helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])],
    )  # fmt: skip
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    meta = {"stride": "32", "task": "detect", "batch": "1", "imgsz": "[640, 640]", "channels": "3",
            "names": "{0: 'D00', 1: 'D10', 2: 'D20', 3: 'D40'}", "license": "AGPL-3.0"}  # fmt: skip
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(path))
    return str(path)


if __name__ == "__main__":
    print(tiny_yolo_onnx(sys.argv[1]))
