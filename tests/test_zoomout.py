"""Sonde zoom arrière : géométrie de la réduction et retour des boîtes aux coordonnées d'origine."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from roadshift.serve.zoomout import FILL, probe, to_original, zoom_out  # noqa: E402


def test_zoom_out_centers_the_reduced_image_on_gray():
    img = np.full((100, 200, 3), 7, np.uint8)
    canvas, (ox, oy) = zoom_out(img, 0.5)
    assert canvas.shape == img.shape and (ox, oy) == (50, 25)
    assert (canvas[25:75, 50:150] == 7).all() and canvas[0, 0, 0] == FILL and canvas[99, 199, 0] == FILL
    same, off = zoom_out(img, 1.0)
    assert same is img and off == (0, 0)


def test_boxes_come_back_to_original_coordinates():
    # boîte d'origine [40, 20, 120, 60] -> toile (échelle 0,5, décalage 50, 25) : [70, 35, 110, 55]
    assert to_original([70, 35, 110, 55], 0.5, (50, 25), (200, 100)) == [40, 20, 120, 60]
    assert to_original([0, 0, 300, 300], 0.5, (50, 25), (200, 100)) == [0, 0, 200, 100]  # bornée à l'image


class FixedDetector:
    """Renvoie toujours la même boîte, en coordonnées de la toile reçue."""

    def predict(self, img, conf):
        return {"detections": [{"label": "D40", "score": 0.5, "class_id": 3, "box": [70.0, 35.0, 110.0, 55.0]}]}


def test_probe_maps_each_scale():
    r = probe(FixedDetector(), np.zeros((100, 200, 3), np.uint8), [1.0, 0.5])
    assert [x["scale"] for x in r] == [1.0, 0.5]
    assert r[0]["detections"][0]["box"] == [70.0, 35.0, 110.0, 55.0]
    assert r[1]["detections"][0]["box"] == [40.0, 20.0, 120.0, 60.0]
