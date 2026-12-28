"""Read an HMI screen picture with OCR and list the values in screen order.

Install:  python -m pip install -U rapidocr onnxruntime opencv-python numpy
Run:      python hmi_sequence.py photo.jpeg
"""
import re
import sys

import cv2
import numpy as np
from rapidocr import RapidOCR

ocr = RapidOCR()
VALUE = re.compile(r"^(-?\d+([.,]\d+)?|\d{4}-\d{1,2}-\d{1,2}|\d{1,2}:\d{2}(:\d{2})?|.*\b(ON|OFF))$", re.I)


def find_screen(img):
    """Find the lit screen and straighten it. Falls back to the full image."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return img
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if cv2.contourArea(hull) < 0.08 * gray.size:
        return img
    quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    if len(quad) != 4:
        return img
    p = quad.reshape(4, 2).astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    tl, tr, br, bl = p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]),
                                    np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h))


def read_text(img):
    result = ocr(img)
    items = []
    if result.txts is None:
        return items
    for box, text, score in zip(result.boxes, result.txts, result.scores):
        xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
        text = re.sub(r"^.*(ion|on)\s*O(FF|FT|FR|F)$", "OFF", text.strip())
        text = re.sub(r"^.*ion\s*ON$", "ON", text)
        items.append(dict(text=text, score=float(score), x1=min(xs), x2=max(xs),
                          y1=min(ys), y2=max(ys), cx=sum(xs) / 4, cy=sum(ys) / 4))
    return sorted(items, key=lambda i: (i["cy"], i["cx"]))


def overlaps_x(a, b):
    return min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]) > 0


def structure(items):
    """Pair each value with its label using only the positions on screen."""
    values = [i for i in items if VALUE.match(i["text"])]
    labels = [i for i in items if not VALUE.match(i["text"])]
    headers = [i for i in labels if re.fullmatch(r"[A-Z]", i["text"])]
    fields, table = [], {}

    # if OCR misses a column letter (A, B, D), work out where it must be
    headers.sort(key=lambda c: c["cx"])
    for a, b in list(zip(headers, headers[1:])):
        gap = ord(b["text"]) - ord(a["text"])
        for k in range(1, gap):
            dx = (b["cx"] - a["cx"]) * k / gap
            headers.append(dict(a, text=chr(ord(a["text"]) + k),
                                **{key: a[key] + dx for key in ("x1", "x2", "cx")}))

    cells = []
    for v in values:
        h = v["y2"] - v["y1"]
        header = next((c for c in headers if overlaps_x(c, v) and c["cy"] < v["cy"]), None)
        if header:
            cells.append((v, header["text"]))
            continue
        # otherwise collect the label lines stacked directly above the value
        name, edge = [], v["y1"]
        for l in sorted(labels, key=lambda l: -l["cy"]):
            if l["cy"] < v["cy"] and overlaps_x(l, v) and edge - l["y2"] < 1.4 * h:
                name.insert(0, l["text"])
                edge = l["y1"]
        fields.append([" ".join(name) or "(no label)", v["text"], v["cy"], v["cx"], h])

    # group table cells into rows by height, then name each row from the labels on its left
    groups = []
    for v, col in sorted(cells, key=lambda c: c[0]["cy"]):
        if groups and v["cy"] - groups[-1][-1][0]["cy"] < 0.7 * (v["y2"] - v["y1"]):
            groups[-1].append((v, col))
        else:
            groups.append([(v, col)])
    if groups:
        first_x = min(c["x1"] for c in headers)
        centres = [sum(v["cy"] for v, _ in g) / len(g) for g in groups]
        names = [[] for _ in groups]
        for l in sorted(labels, key=lambda l: l["cy"]):
            if l["x1"] < first_x - (l["y2"] - l["y1"]):
                n = min(range(len(centres)), key=lambda i: abs(centres[i] - l["cy"]))
                if abs(centres[n] - l["cy"]) < 1.3 * (l["y2"] - l["y1"]):
                    names[n].append(l["text"])
        for g, name in zip(groups, names):
            default = "Status" if re.search("ON|OFF", g[0][0]["text"]) else "(no label)"
            table[" ".join(name) or default] = {col: v["text"] for v, col in g}

    rows = []
    for f in sorted(fields, key=lambda f: f[2]):
        if rows and f[2] - rows[-1][-1][2] < 0.4 * f[4]:
            rows[-1].append(f)
        else:
            rows.append([f])
    fields = [f[:2] for row in rows for f in sorted(row, key=lambda f: f[3])]

    return {"fields": fields, "table": table,
            "all_text": [[i["text"], round(i["score"], 2)] for i in items]}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit("Could not open the image")
    screen = find_screen(img)
    items = read_text(screen)
    data = structure(items)

    lines = ["SCREEN VALUES"]
    for number, (name, value) in enumerate(data["fields"], 1):
        if name == "(no label)":
            name = "Screen Time" if ":" in value else "Screen Date" if value.count("-") == 2 else name
        lines.append(f"{number:2}. {name:32} {value}")
    if data["table"]:
        cols = sorted({c for row in data["table"].values() for c in row})
        lines += ["", "TABLE", " " * 26 + "".join(f"{c:>8}" for c in cols)]
        for name, cells in data["table"].items():
            lines.append(f"{name:26}" + "".join(f"{cells.get(c, '-'):>8}" for c in cols))

    buttons = [i["text"] for i in items
               if i["x1"] > 0.8 * screen.shape[1] and i["cy"] > 0.4 * screen.shape[0]]
    lines += ["", "RIGHT SIDE BUTTONS (top to bottom)", *buttons]
    print("\n".join(lines))
    with open("screen_values.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
