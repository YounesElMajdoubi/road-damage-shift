"""Convertisseur du jeu de Kent : doublons de l'archive, contrôle des TXT, classe D40, découpage, manifeste."""

import copy
import csv

import numpy as np
import pytest
from PIL import Image

from roadshift.data.convert import load_config
from roadshift.data.kent import best_transform, kent_stem, run, yolo_max_diff_px

CFG = load_config("configs/default.yaml")

XML = """<annotation><filename>{name}.jpg</filename><size><width>200</width><height>100</height><depth>3</depth></size>
<object><name>pothole</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>50</ymax></bndbox></object>
</annotation>"""
TXT = "0 0.200000 0.300000 0.200000 0.400000\n"  # même boîte, format YOLO de Kent (classe 0)


def _raw(root, n=12, copies=2, txt=TXT):
    for c in range(copies):
        base = root / f"copie{c}"
        for sub in ("IMG", "XML", "TXT"):
            (base / sub).mkdir(parents=True)
        (base / "ReadMe.txt").write_text("contenu")
        for k in range(1, n + 1):
            name = f"Pothole-{k:03d}"
            Image.new("RGB", (200, 100), (k, k, k)).save(base / "IMG" / f"{name}.jpg")
            (base / "XML" / f"{name}.xml").write_text(XML.format(name=name))
            (base / "TXT" / f"{name}.txt").write_text(txt)
    return root


def _manifest(out):
    return list(csv.reader((out / "manifest.csv").read_text(encoding="utf-8").splitlines()))


def _cfg(block_size=2):
    c = copy.deepcopy(CFG)
    c["kent"]["block_size"] = block_size
    c["data"]["image_mode"] = "copy"
    return c


def test_kent_stem():
    assert kent_stem("Pothole-001.jpg") == "Kent_001" and kent_stem("Pothole-713") == "Kent_713"
    with pytest.raises(ValueError):
        kent_stem("ReadMe.txt")


def test_yolo_max_diff_px(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text(TXT)
    assert yolo_max_diff_px(["3 0.2 0.3 0.2 0.4"], f, 200, 100) == pytest.approx(0)
    assert yolo_max_diff_px(["3 0.205 0.3 0.2 0.4"], f, 200, 100) == pytest.approx(1.0)  # 1 px : cas réel de Kent
    assert yolo_max_diff_px(["3 0.2 0.3 0.2 0.4", "3 0.5 0.5 0.1 0.1"], f, 200, 100) is None


def test_best_transform_finds_flips_and_rotations():
    xml = np.array([[0.2, 0.3, 0.1, 0.2], [0.7, 0.6, 0.2, 0.1]])
    assert best_transform(xml, xml.copy(), 200, 100) == ("identique", 0.0)
    flipped = np.stack([1 - xml[:, 0], xml[:, 1], xml[:, 2], xml[:, 3]], 1)
    assert best_transform(xml, flipped, 200, 100) == ("miroir_gauche_droite", 0.0)
    swapped = xml[:, [1, 0, 3, 2]]
    assert best_transform(xml, swapped, 200, 100) == ("x_y_inverses", 0.0)
    assert best_transform(xml, xml[:1], 200, 100) == ("", None)


def test_run_converts_dedupes_and_splits(tmp_path):
    raw, out = _raw(tmp_path / "raw"), tmp_path / "data"
    out.mkdir()
    (out / "manifest.csv").write_text("country,stem\nJapan,Japan_001\n")  # jeu RDD déjà converti (abrégé)
    s = run(raw, out, _cfg())
    assert s["n_images"] == 12 and s["boxes_kept"] == {"D40": 12} and s["yolo_txt_disagree"] == []
    assert s["yolo_txt_checked"] == 12 and s["images_without_box"] == 0 and s["yolo_txt_max_diff_px"] == 0
    assert s["xml_size_differs_from_image"] == 0 and s["exif_orientation_counts"] == {1: 12}
    check = list(csv.DictReader((out / "check_Kent.csv").read_text(encoding="utf-8").splitlines()))
    assert len(check) == 12 and check[0]["diff_px_img_size"] == "0.0" and check[0]["n_txt"] == "1"
    assert (out / "labels" / "Kent" / "Kent_001.txt").read_text() == "3 0.200000 0.300000 0.200000 0.400000\n"
    lists = {k: (out / f"list_{k}.txt").read_text().split() for k in ("kent_train", "kent_val", "test_Kent")}
    assert sum(map(len, lists.values())) == 12 and len(set().union(*lists.values())) == 12
    assert s["split_images"] == {k: len(v) for k, v in lists.items()}
    for v in lists.values():  # jamais de bloc coupé : Kent_001 et Kent_002 ensemble, etc.
        nums = {int(p.rsplit("_", 1)[1][:3]) for p in v}
        assert all(((n + 1) if n % 2 else (n - 1)) in nums for n in nums)
    rows = _manifest(out)
    assert rows[1] == ["Japan", "Japan_001"] and sum(r[0] == "Kent" for r in rows) == 12
    with pytest.raises(FileExistsError):
        run(raw, out, _cfg())
    run(raw, out, _cfg(), overwrite=True)  # rejouable : pas de lignes Kent en double
    rows = _manifest(out)
    assert sum(r[0] == "Kent" for r in rows) == 12


def test_run_flags_txt_disagreement_and_different_copies(tmp_path):
    raw, out = _raw(tmp_path / "raw", copies=1, txt="0 0.9 0.9 0.1 0.1\n"), tmp_path / "data"
    assert len(run(raw, out, _cfg())["yolo_txt_disagree"]) == 12
    shifted = _raw(tmp_path / "raw1px", copies=1, txt="0 0.205000 0.310000 0.200000 0.400000\n")  # +1 px, comme Kent
    s = run(shifted, tmp_path / "data1px", _cfg())
    assert s["yolo_txt_disagree"] == [] and s["yolo_txt_max_diff_px"] == pytest.approx(1.0)
    flip = _raw(tmp_path / "flip", copies=1, txt="0 0.800000 0.300000 0.200000 0.400000\n")  # miroir du XML
    s = run(flip, tmp_path / "data_flip", _cfg(), draw=3)
    assert s["txt_disagreement_explained_by"] == {"miroir_gauche_droite": 12}
    assert len(list((tmp_path / "data_flip" / "check_Kent").glob("*.jpg"))) == 3
    rot = _raw(tmp_path / "rot", copies=1)
    Image.new("RGB", (100, 200)).save(rot / "copie0" / "IMG" / "Pothole-005.jpg")  # XML : 200 x 100
    s = run(rot, tmp_path / "data_rot", _cfg())
    assert s["xml_size_differs_from_image"] == 1 and s["xml_size_is_image_size_swapped"] == 1
    raw2 = _raw(tmp_path / "raw2")
    Image.new("RGB", (200, 100), (255, 0, 0)).save(raw2 / "copie1" / "IMG" / "Pothole-003.jpg")
    with pytest.raises(ValueError, match="copies différentes de Pothole-003"):
        run(raw2, tmp_path / "data2", _cfg())
