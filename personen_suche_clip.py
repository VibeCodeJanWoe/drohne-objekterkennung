"""
Personensuche mit SigLIP-Farberkennung (schlanke Fassung von personen_suche_schnell_lab.py --farbe clip)

Je Bild: YOLO findet Personen -> Tracker vergibt IDs -> nur fällige Personen (alle --neu-alle Bilder,
höchstens --max-analyse pro Bild) werden analysiert: SegFormer zerlegt in Kopf/Jacke/Hose/Schuhe,
SigLIP bestimmt je Teil die Farbe ("a photo of a blue jacket", ...). Eine Person ist bestätigt, wenn
K der letzten N frischen Analysen passen (--bestaetigung 2/5). Kopf und Jacke müssen erkannt sein;
am Bildrand jedes gesuchte Teil – sonst keine Wertung (oranger Rahmen).

Beispiele:
    python personen_suche_clip.py --kopf weiss --jacke blau --video flug.mp4 --dauer 60 --debug
    python personen_suche_clip.py --jacke rot --cam 2 --senden-aufloesung 1280x720 --jpeg-qualitaet 80
    python personen_suche_clip.py --jacke blau --bild bild2.jpg
Tasten: q = Ende (Video wird gespeichert), d = Debug, +/- = Schwelle, Leertaste = Pause
Einmalig: python -m pip install transformers sentencepiece protobuf
"""
import argparse
import math
import os
import platform
import threading
import time
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ERGEBNIS_ORDNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aufnahmen", "ergebnisse")
SEGFORMER = "mattmdjaga/segformer_b2_clothes"
CLIP_STANDARD = "google/siglip-base-patch16-224"
GERAET = "cuda" if torch.cuda.is_available() else "cpu"

FARBEN = {"schwarz": "black", "blau": "blue", "braun": "brown", "grau": "gray", "gruen": "green", "orange": "orange",
          "rosa": "pink", "lila": "purple", "rot": "red", "weiss": "white", "gelb": "yellow"}
FARBNAMEN = list(FARBEN)
TEILE = {"kopf": ("Hat", "Hair"), "jacke": ("Upper-clothes", "Dress"), "hose": ("Pants", "Skirt"),
         "schuhe": ("Left-shoe", "Right-shoe")}
OBJEKT_EN = {"kopf": "hat", "jacke": "jacket", "hose": "pants", "schuhe": "shoes", "rucksack": "backpack"}
PFLICHT = ("kopf", "jacke")              # müssen erkannt sein; Hose/Schuhe/Rucksack dürfen fehlen (neutral)
PERSONEN_KLASSEN = ("person", "pedestrian", "people")
DEBUG_FARBE = {"kopf": (0, 0, 255), "jacke": (0, 230, 255), "hose": (255, 80, 0), "schuhe": (255, 0, 255)}

MIN_PIXEL = 40              # kleinere Masken gelten als "nicht erkannt"
SEG_MIN_SICHERHEIT = 0.5    # SegFormer-Pixel unter dieser Wahrscheinlichkeit ignorieren
DOMINANZ = 0.8              # Zielfarbe muss >= 80 % der stärksten Farbe haben
AUSSCHNITT_RAND = 0.10      # Personenkasten für SegFormer um 10 % vergrößern
RUCKSACK_CONF, RUCKSACK_ZUORDNUNG = 0.15, 0.5


def tensorrt_modell(pfad, imgsz, halb):
    """Exportiert den YOLO-Detektor einmalig als TensorRT-Engine (nur NVIDIA) und gibt deren Pfad zurück.
    Engines passen nur zu dieser GPU und TensorRT-Version -> auf anderem Rechner neu erzeugen."""
    ziel = f"{os.path.splitext(pfad)[0]}_{imgsz}_{'fp16' if halb else 'fp32'}.engine"
    if not os.path.exists(ziel):
        print(f"Erzeuge TensorRT-Engine {ziel} (einmalig, dauert einige Minuten) ...")
        os.replace(YOLO(pfad).export(format="engine", imgsz=imgsz, half=halb, device=0, verbose=False), ziel)
    return ziel


def halb_option(halb):
    """16-Bit für Ultralytics: neuere Versionen 'quantize', ältere 'half'."""
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return ({"quantize": 16} if halb else {}) if "quantize" in DEFAULT_CFG_DICT else {"half": halb}


class Zeitmesser:
    def __init__(self):
        self.summen, self.anzahl, self.t = defaultdict(float), 0, 0.0

    def start(self):
        self.t = time.perf_counter()

    def stufe(self, name):
        jetzt = time.perf_counter()
        self.summen[name] += jetzt - self.t
        self.t = jetzt

    def bericht(self):
        n = max(self.anzahl, 1)
        gesamt = sum(self.summen.values()) / n * 1000
        teile = "  ".join(f"{k} {v / n * 1000:5.1f}" for k, v in self.summen.items())
        self.summen, self.anzahl = defaultdict(float), 0
        return f"[ms/Bild] {teile}  | gesamt {gesamt:5.1f} ms = {1000 / max(gesamt, 1e-3):4.1f} Bilder/s"


# =============================================================================
# MODELLE
# =============================================================================
class Kleidung:
    """SegFormer auf der GPU: je Person {teil: Bool-Maske in Ausschnittsgröße oder None}.
    Mütze zählt vor Haaren; der äußerste Maskenrand (Mischpixel mit Haut/Boden) wird abgeschnitten."""

    def __init__(self, groesse, halb):
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        proc = SegformerImageProcessor.from_pretrained(SEGFORMER)
        self.mittel = torch.tensor(proc.image_mean, device=GERAET).view(1, 3, 1, 1)
        self.streu = torch.tensor(proc.image_std, device=GERAET).view(1, 3, 1, 1)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(SEGFORMER).eval().to(GERAET)
        self.halb, self.groesse = halb, groesse
        if halb:
            self.model.half()
        namen = {int(k): n for k, n in self.model.config.id2label.items()}
        self.teil_von = np.full(len(namen), -1, np.int8)          # SegFormer-Klasse -> Index in TEILE
        for ti, klassen in enumerate(TEILE.values()):
            for k, n in namen.items():
                if n in klassen:
                    self.teil_von[k] = ti
        self.hut = next(k for k, n in namen.items() if n == "Hat")

    def teile(self, frame, boxen):
        h, w, s = frame.shape[0], frame.shape[1], self.groesse
        rahmen = []
        for x1, y1, x2, y2 in boxen:
            rx, ry = AUSSCHNITT_RAND * (x2 - x1), AUSSCHNITT_RAND * (y2 - y1)
            rahmen.append((int(max(x1 - rx, 0)), int(max(y1 - ry, 0)), int(min(x2 + rx, w)), int(min(y2 + ry, h))))
        stapel = np.stack([cv2.resize(frame[b:d, a:c], (s, s)) for a, b, c, d in rahmen])
        x = torch.from_numpy(stapel).to(GERAET)[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255)
        x = (x - self.mittel) / self.streu
        ergebnis = []
        with torch.inference_mode():
            logits = self.model(pixel_values=x.half() if self.halb else x).logits.float()      # (N, K, s/4, s/4)
            # alle Personen auf einmal auf s x s hochrechnen; Klasse = 255, wo SegFormer unsicher ist
            sicher, klasse = torch.nn.functional.interpolate(logits, size=(s, s), mode="bilinear",
                                                             align_corners=False).softmax(1).max(1)
            klasse[sicher < SEG_MIN_SICHERHEIT] = 255
            klassen = klasse.to(torch.uint8).cpu().numpy()                                  # EINE Übertragung
        for i, (x1, y1, x2, y2) in enumerate(rahmen):
            klasse = cv2.resize(klassen[i], (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            ok = klasse != 255
            klasse = np.where(ok, klasse, 0)
            masken = {}
            teil_idx = self.teil_von[klasse]
            for ti, teil in enumerate(TEILE):
                m = (teil_idx == ti) & ok
                if teil == "kopf" and (m & (klasse == self.hut)).sum() >= MIN_PIXEL:
                    m &= klasse == self.hut                       # Mütze sichtbar -> Haare ignorieren
                innen = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                m = innen if innen.sum() >= MIN_PIXEL else m
                masken[teil] = m if m.sum() >= MIN_PIXEL else None
            ergebnis.append((rahmen[i], masken))
        return ergebnis


def vektor(x):
    """Normierter Merkmalsvektor (transformers 4: Tensor, transformers 5: Objekt mit .pooler_output)."""
    x = (x if torch.is_tensor(x) else x.pooler_output).float()
    return x / x.norm(dim=-1, keepdim=True)


class Farben:
    """SigLIP/CLIP: Ausschnitt eines Kleidungsteils vs. 11 Texte -> {farbe: anteil} (Softmax)."""

    def __init__(self, modell, halb):
        from transformers import AutoModel, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(modell)
        self.model = AutoModel.from_pretrained(modell).eval().to(GERAET)
        self.halb = halb
        if halb:
            self.model.half()
        padding = "max_length" if "siglip" in self.model.config.model_type else True   # SigLIP braucht max_length
        bp = self.proc.image_processor                         # Vorverarbeitung selbst auf der GPU (schneller)
        self.seite = self.model.config.vision_config.image_size
        self.mittel = torch.tensor(bp.image_mean, device=GERAET).view(1, 3, 1, 1)
        self.streu = torch.tensor(bp.image_std, device=GERAET).view(1, 3, 1, 1)
        with torch.no_grad():
            self.text = {teil: vektor(self.model.get_text_features(**self.proc(
                text=[f"a photo of a {en} {obj}" for en in FARBEN.values()], padding=padding,
                return_tensors="pt").to(GERAET))) for teil, obj in OBJEKT_EN.items()}
            self.skala = float(self.model.logit_scale.exp())
        print(f"Farbe: {modell} ({GERAET.upper()}, {'16' if halb else '32'}-Bit)")

    def verteilungen(self, personen):
        """[{teil: BGR-Ausschnitt oder None}, ...] -> [{teil: {farbe: anteil} oder None}, ...]
        Alle Teile ALLER Personen in einem GPU-Durchlauf."""
        liste = [(pi, t, a) for pi, teile in enumerate(personen) for t, a in teile.items() if a is not None]
        aus = [dict.fromkeys(teile) for teile in personen]
        if not liste:
            return aus
        n = self.seite
        with torch.inference_mode():
            x = torch.cat([torch.nn.functional.interpolate(
                torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).to(GERAET).permute(2, 0, 1)[None].float(),
                size=(n, n), mode="bilinear", antialias=True, align_corners=False) for _, _, a in liste])
            x = (x / 255 - self.mittel) / self.streu
            e = vektor(self.model.get_image_features(pixel_values=x.half() if self.halb else x))
            texte = torch.stack([self.text[t] for _, t, _ in liste])                   # (M, 11, D)
            w = (self.skala * torch.einsum("md,mkd->mk", e, texte)).softmax(1).cpu().numpy()
        for (pi, t, _), wi in zip(liste, w):
            aus[pi][t] = dict(zip(FARBNAMEN, map(float, wi)))
        return aus


def ausschnitt(bild, maske):
    """Kleinster Rahmen um die Maske; Hintergrund mit der mittleren Teilfarbe gefüllt."""
    ys, xs = np.nonzero(maske)
    a, m = bild[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(), maske[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    a[~m] = np.median(a[m], axis=0)
    return a


class Rucksaecke:
    """YOLOE mit Textprompt 'backpack': Liste (Kasten, Konfidenz, Rahmen, Maske in Rahmengröße)."""

    def __init__(self, modell, halb):
        from ultralytics import YOLOE
        self.model, self.halb = YOLOE(modell), halb
        self.model.set_classes(["backpack"], self.model.get_text_pe(["backpack"]))

    def finde(self, frame):
        r = self.model.predict(frame, conf=RUCKSACK_CONF, **halb_option(self.halb), verbose=False)[0]
        h, w = frame.shape[:2]
        treffer = []
        for i, box in enumerate(r.boxes.xyxy.cpu().numpy()):
            x1, y1, x2, y2 = int(max(box[0], 0)), int(max(box[1], 0)), int(min(np.ceil(box[2]), w)), int(min(np.ceil(box[3]), h))
            if x2 <= x1 or y2 <= y1:
                continue
            maske = np.ones((y2 - y1, x2 - x1), np.uint8)
            if r.masks is not None and len(r.masks.xy[i]) >= 3:
                maske[:] = 0
                cv2.fillPoly(maske, [np.round(r.masks.xy[i] - [x1, y1]).astype(np.int32)], 1)
            treffer.append((box, float(r.boxes.conf[i]), (x1, y1, x2, y2), maske.astype(bool)))
        return treffer


def rucksack_zu_person(box, rucksaecke):
    """Stärkster Rucksack, der zu >= 50 % im Personenkasten liegt: (Konfidenz, Rahmen, Maske) oder None."""
    beste = None
    for (rx1, ry1, rx2, ry2), c, rahmen, maske in rucksaecke:
        ix = max(0.0, min(box[2], rx2) - max(box[0], rx1))
        iy = max(0.0, min(box[3], ry2) - max(box[1], ry1))
        if ix * iy / max((rx2 - rx1) * (ry2 - ry1), 1.0) >= RUCKSACK_ZUORDNUNG and (beste is None or c > beste[0]):
            beste = (c, rahmen, maske)
    return beste


def rucksaecke_abziehen(masken, rahmen, rucksaecke):
    """Rucksackflächen aus den Kleidungsmasken entfernen (sonst färbt der Rucksack die Jacke)."""
    x1, y1, x2, y2 = rahmen
    for _, _, (rx1, ry1, rx2, ry2), rm in rucksaecke:
        ox1, oy1, ox2, oy2 = max(x1, rx1), max(y1, ry1), min(x2, rx2), min(y2, ry2)
        if ox2 > ox1 and oy2 > oy1:
            for m in masken.values():
                if m is not None:
                    m[oy1 - y1:oy2 - y1, ox1 - x1:ox2 - x1] &= ~rm[oy1 - ry1:oy2 - ry1, ox1 - rx1:ox2 - rx1]
    return {t: (m if m is not None and m.sum() >= MIN_PIXEL else None) for t, m in masken.items()}


# =============================================================================
# TRACKING UND BEWERTUNG
# =============================================================================
class Tracker:
    """Nächster Mittelpunkt (< max_abstand px) = gleiche Person; Spur lebt max_alter Bilder ohne Treffer."""

    def __init__(self, n, max_abstand=120, max_alter=15):
        self.spuren, self.naechste_id, self.n = {}, 1, n
        self.max_abstand, self.max_alter = max_abstand, max_alter

    def zuordnen(self, zentren):
        ids, frei = [], set(self.spuren)
        for z in zentren:
            tid = min(frei, key=lambda t: math.dist(z, self.spuren[t]["pos"]), default=None)
            if tid is None or math.dist(z, self.spuren[tid]["pos"]) >= self.max_abstand:
                tid, self.naechste_id = self.naechste_id, self.naechste_id + 1
                self.spuren[tid] = {"scores": deque(maxlen=self.n), "analyse": None, "analyse_nr": -10 ** 9}
            frei.discard(tid)
            self.spuren[tid].update(pos=z, alter=0)
            ids.append(tid)
        for tid in frei:
            self.spuren[tid]["alter"] += 1
            if self.spuren[tid]["alter"] > self.max_alter:
                del self.spuren[tid]
        return ids


def bewerte(vert, ziele, rucksack, abgeschnitten):
    """-> ({merkmal: score oder None}, gesamt). gesamt None = keine Wertung (Pflichtteil fehlt / Rand)."""
    einzel = {}
    for teil, farbe in ziele.items():
        if teil == "rucksack":
            einzel[teil] = None if rucksack is None else float(farbe == "ja")
            continue
        v = vert.get("rucksack" if teil == "rucksackfarbe" else teil)
        einzel[teil] = None if v is None else (v[farbe] if v[farbe] >= DOMINANZ * max(v.values()) else 0.0)
    if any(s is None and t in TEILE and (abgeschnitten or t in PFLICHT) for t, s in einzel.items()):
        return einzel, None
    werte = [s for s in einzel.values() if s is not None]
    return einzel, (min(werte) if werte else 0.0)


def weissabgleich(frame):
    """Shades-of-Gray-Faktoren je Farbkanal, begrenzt auf 0,8..1,25 (viel Wiese darf nicht umfärben)."""
    klein = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float64)
    norm = np.power(np.power(klein, 6).mean(axis=0), 1 / 6)
    return np.clip(norm.mean() / np.maximum(norm, 1e-6), 0.8, 1.25)


# =============================================================================
# VERARBEITUNG EINES BILDES
# =============================================================================
class Suche:
    def __init__(self, a, ziele):
        self.a, self.ziele = a, ziele
        self.halb = GERAET == "cuda" and not a.voll32
        self.k, n = (int(x) for x in a.bestaetigung.split("/"))
        torch.backends.cudnn.benchmark = True                 # schnellste Faltungsvariante suchen (feste Größen)
        self.detektor = YOLO(tensorrt_modell(a.model, a.imgsz, self.halb) if a.tensorrt else a.model)
        self.klassen = [i for i, n_ in self.detektor.names.items() if n_ in PERSONEN_KLASSEN]
        if not self.klassen:
            raise SystemExit(f"Modell hat keine Personenklasse: {list(self.detektor.names.values())}")
        self.kleidung = Kleidung(a.seg_groesse, self.halb)
        self.farben = Farben(a.clip_modell, self.halb)
        self.rucksack_sucher = None if a.rucksack_modell.lower() == "aus" else Rucksaecke(a.rucksack_modell, self.halb)
        self.tracker, self.zeit = Tracker(n), Zeitmesser()
        self.rucksaecke, self.rucksack_nr = [], -10 ** 9
        print("GPU:", torch.cuda.get_device_name(0) if GERAET == "cuda" else "keine (alles auf CPU - langsam)")

    def analysiere(self, frame, box, rahmen, masken, wb):
        if self.rucksaecke:
            masken = rucksaecke_abziehen(masken, rahmen, self.rucksaecke)
        x1, y1, x2, y2 = rahmen
        bild = frame[y1:y2, x1:x2] if wb is None else np.clip(frame[y1:y2, x1:x2] * wb, 0, 255).astype(np.uint8)
        teile = {t: (None if m is None else ausschnitt(bild, m)) for t, m in masken.items()}
        rs = rucksack_zu_person(box, self.rucksaecke)
        teile["rucksack"] = None
        if rs is not None and rs[2].sum() >= MIN_PIXEL:
            rx1, ry1, rx2, ry2 = rs[1]
            rbild = frame[ry1:ry2, rx1:rx2] if wb is None else np.clip(frame[ry1:ry2, rx1:rx2] * wb, 0, 255).astype(np.uint8)
            teile["rucksack"] = ausschnitt(rbild, rs[2])
        return teile, dict(rucksack=None if rs is None else rs[0], masken=masken, rahmen=rahmen)

    def verarbeite(self, frame, nr, schwelle, debug, einzelbild=False):
        a, z = self.a, self.zeit
        z.start()
        boxen = self.detektor.predict(frame, conf=a.conf, classes=self.klassen, agnostic_nms=True, imgsz=a.imgsz,
                                      **halb_option(self.halb), verbose=False)[0].boxes.xyxy.cpu().numpy()
        z.stufe("detektor")
        h, w = frame.shape[:2]
        am_rand = [b[0] <= a.rand or b[1] <= a.rand or b[2] >= w - a.rand or b[3] >= h - a.rand for b in boxen]
        ids = self.tracker.zuordnen([((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxen])
        spuren = [self.tracker.spuren[t] for t in ids]
        # fällig: nie oder vor >= neu_alle Bildern analysiert; die ältesten zuerst
        auswahl = list(range(len(ids))) if einzelbild else sorted(
            (i for i, sp in enumerate(spuren) if nr - sp["analyse_nr"] >= a.neu_alle),
            key=lambda i: spuren[i]["analyse_nr"])[:a.max_analyse]
        z.stufe("tracking")
        if auswahl and self.rucksack_sucher and (einzelbild or nr - self.rucksack_nr >= a.rucksack_alle):
            self.rucksaecke, self.rucksack_nr = self.rucksack_sucher.finde(frame), nr
        z.stufe("rucksack")
        seg = self.kleidung.teile(frame, boxen[auswahl]) if auswahl else []
        z.stufe("segformer")
        wb = weissabgleich(frame) if auswahl and a.weissabgleich else None
        neu = [self.analysiere(frame, boxen[i], rahmen, masken, wb) for i, (rahmen, masken) in zip(auswahl, seg)]
        for i, (_, an), vert in zip(auswahl, neu, self.farben.verteilungen([t for t, _ in neu])):
            sp = spuren[i]
            sp["analyse"] = dict(an, verteilungen=vert, rand=am_rand[i])
            sp["analyse_nr"] = nr
            _, gesamt = bewerte(sp["analyse"]["verteilungen"], self.ziele, sp["analyse"]["rucksack"], am_rand[i])
            if gesamt is not None:                    # nur FRISCHE, wertbare Analysen zählen
                sp["scores"].append(gesamt)
        z.stufe("farben")

        personen = []
        for i, (box, tid, sp) in enumerate(zip(boxen, ids, spuren)):
            an = sp["analyse"]
            p = dict(box=box, id=tid, analysiert=an is not None, frisch=i in auswahl, einzelbild=einzelbild)
            if an is not None:
                einzel, gesamt = bewerte(an["verteilungen"], self.ziele, an["rucksack"], an["rand"])
                p.update(an, einzel=einzel, gesamt=gesamt or 0.0, unvollstaendig=gesamt is None)
                p["treffer"] = int(p["gesamt"] >= schwelle) if einzelbild else sum(s >= schwelle for s in sp["scores"])
                p["bestaetigt"] = p["treffer"] >= (1 if einzelbild else self.k)
            personen.append(p)

        ausgabe = frame.copy()
        if debug:
            overlay = ausgabe.copy()
            for p in personen:
                if p["analysiert"] and p["frisch"]:
                    x1, y1, x2, y2 = p["rahmen"]
                    for teil, m in p["masken"].items():
                        if m is not None:
                            overlay[y1:y2, x1:x2][m] = DEBUG_FARBE[teil]
            cv2.addWeighted(overlay, 0.5, ausgabe, 0.5, 0, ausgabe)
        for p in personen:
            zeichne_person(ausgabe, p, self.ziele, schwelle, debug, self.tracker.n)
        z.stufe("zeichnen")
        z.anzahl += 1
        return ausgabe, personen, len(auswahl)


# =============================================================================
# ANZEIGE
# =============================================================================
def text(img, t, pos, farbe=(255, 255, 255), groesse=0.55):
    dicke = 2 if groesse >= 0.8 else 1
    (b, h), base = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, groesse, dicke)
    cv2.rectangle(img, (pos[0] - 2, pos[1] - h - 3), (pos[0] + b + 2, pos[1] + base), (0, 0, 0), -1)
    cv2.putText(img, t, pos, cv2.FONT_HERSHEY_SIMPLEX, groesse, farbe, dicke)


def zeige(fenster, bild):
    f = min(1400 / bild.shape[1], 850 / bild.shape[0], 1.0)
    cv2.namedWindow(fenster, cv2.WINDOW_NORMAL)
    cv2.imshow(fenster, cv2.resize(bild, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else bild)


def farb_text(v, ziel):
    dom = max(v, key=v.get)
    return f"{dom} {v[dom] * 100:.0f}%" + (f" | Ziel {ziel} {v[ziel] * 100:.0f}%" if ziel else "")


def zeichne_person(img, p, ziele, schwelle, debug, n):
    x1, y1, x2, y2 = p["box"].astype(int)
    if not p["analysiert"]:
        cv2.rectangle(img, (x1, y1), (x2, y2), (160, 160, 160), 1)
        text(img, f"ID {p['id']} (wird analysiert)", (x1, max(y1 - 6, 15)), (180, 180, 180), 0.45)
        return
    farbe = ((0, 220, 0) if p["bestaetigt"] else (0, 140, 255) if p["unvollstaendig"]
             else (0, 220, 220) if p["gesamt"] >= schwelle else (0, 0, 220))
    cv2.rectangle(img, (x1, y1), (x2, y2), farbe, 2)
    status = ("PASST" if p["bestaetigt"] else "passt nicht") if p["einzelbild"] else \
             ("BESTAETIGT" if p["bestaetigt"] else f"{p['treffer']}/{n}")
    if p["unvollstaendig"] and not p["bestaetigt"]:
        fehlt = ", ".join(t for t in ziele if t in TEILE and p["verteilungen"][t] is None)
        zeilen = [(f"ID {p['id']}  unvollstaendig ({fehlt} fehlt), keine Wertung  [{status}]", farbe)]
    else:
        zeilen = [(f"ID {p['id']}  Score {p['gesamt']:.2f}  [{status}]", farbe)]
    for teil in TEILE:
        v = p["verteilungen"][teil]
        if v is not None:
            t = f"{teil}: {farb_text(v, ziele.get(teil))}"
            if teil in ziele and v[ziele[teil]] > 0 and p["einzel"][teil] == 0.0:
                t += " (nicht vorherrschend)"
            zeilen.append((t, (255, 255, 255)))
        elif teil in ziele:
            neutral = teil not in PFLICHT and not p["unvollstaendig"]
            zeilen.append((f"{teil}: ? (nicht erkannt{', neutral' if neutral else ''})", (180, 180, 180)))
    if p["rucksack"] is not None:
        rv = p["verteilungen"]["rucksack"]
        farbe_rs = f", {farb_text(rv, ziele.get('rucksackfarbe'))}" if rv else ""
        zeilen.append((f"rucksack: ja ({p['rucksack']:.2f}){farbe_rs}", (255, 255, 0)))
    elif "rucksack" in ziele or "rucksackfarbe" in ziele:
        zeilen.append(("rucksack: ? (keiner erkannt, neutral)", (180, 180, 180)))
    if p["gesamt"] < 0.5 * schwelle and not debug and not p["unvollstaendig"]:
        zeilen = zeilen[:1]
    y = max(y1 - 8 - 20 * (len(zeilen) - 1), 15)
    for t, f in zeilen:
        text(img, t, (x1, y), f)
        y += 20


def zeichne_kopfzeile(img, ziele, schwelle, ms, analysiert, personen):
    text(img, "Gesucht: " + ", ".join(f"{k}={v}" for k, v in ziele.items()) + "  (SigLIP)", (10, 25))
    text(img, f"Schwelle {schwelle:.2f} | {ms:.0f} ms = {1000 / max(ms, 1e-3):.1f} Bilder/s | "
              f"neu analysiert: {analysiert} | Leertaste = Pause", (10, 50))
    bestaetigt = [str(p["id"]) for p in personen if p.get("bestaetigt")]
    if bestaetigt:
        titel = "PASST (Einzelbild)" if personen[0]["einzelbild"] else "TAETER BESTAETIGT"
        text(img, f"{titel}: ID {', '.join(bestaetigt)}", (10, 85), (0, 255, 0), 0.9)


# =============================================================================
# QUELLEN: Kamera (immer neuestes Bild) und Sende-Simulation
# =============================================================================
class NeuestesBild:
    """Liest die Kamera in einem Thread und gibt nur das NEUESTE Bild heraus (sonst wächst die Verzögerung)."""

    def __init__(self, cap):
        self.cap, self.bild, self.nr, self.abgeholt, self.ok = cap, None, 0, 0, True
        self.bedingung = threading.Condition()
        threading.Thread(target=self._lesen, daemon=True).start()

    def _lesen(self):
        while self.ok:
            ok, bild = self.cap.read()
            with self.bedingung:
                self.ok = ok
                if ok:
                    self.bild, self.nr = bild, self.nr + 1
                self.bedingung.notify_all()

    def read(self):
        with self.bedingung:
            self.bedingung.wait_for(lambda: self.nr > self.abgeholt or not self.ok, timeout=5)
            if self.nr == self.abgeholt:
                return False, None
            self.abgeholt = self.nr
            return True, self.bild

    def release(self):
        self.ok = False
        self.cap.release()


def kamera_oeffnen(a):
    cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {a.cam} nicht verfuegbar")
    breite, hoehe = (int(x) for x in a.cam_aufloesung.lower().split("x"))
    for eig, wert in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, breite),
                      (cv2.CAP_PROP_FRAME_HEIGHT, hoehe), (cv2.CAP_PROP_FPS, a.cam_fps)):
        cap.set(eig, wert)                                     # MJPEG: nur so volle Auflösung flüssig
    ok, bild = cap.read()
    if not ok:
        raise SystemExit(f"Kamera {a.cam} liefert kein Bild (Trigger-Modus aktiv? anderes Programm offen?)")
    print(f"Kamera {a.cam}: {bild.shape[1]}x{bild.shape[0]} (angefragt {breite}x{hoehe}, MJPEG)")
    return NeuestesBild(cap)


GESENDET_KB = []


def wie_gesendet(frame, a):
    """Simuliert das WLAN: verkleinern (--senden-aufloesung) und als JPEG neu packen (--jpeg-qualitaet)."""
    if a.senden_aufloesung:
        groesse = tuple(int(x) for x in a.senden_aufloesung.lower().split("x"))
        if (frame.shape[1], frame.shape[0]) != groesse:
            frame = cv2.resize(frame, groesse, interpolation=cv2.INTER_AREA)
    if a.jpeg_qualitaet:
        daten = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_qualitaet])[1]
        GESENDET_KB.append(len(daten) / 1024)
        frame = cv2.imdecode(daten, cv2.IMREAD_COLOR)
    return frame


def sende_bericht(a):
    if GESENDET_KB:
        kb = float(np.mean(GESENDET_KB))
        print(f"Gesendet (simuliert): {a.senden_aufloesung or 'Originalgröße'}, JPEG-Qualität {a.jpeg_qualitaet}: "
              f"im Mittel {kb:.0f} KiB/Bild = {kb * 8192 / 1e6:.2f} Mbit/Bild")


# =============================================================================
# HAUPTPROGRAMM
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Personensuche mit SigLIP-Farberkennung (Video/Kamera/Bild)")
    for teil in TEILE:
        p.add_argument(f"--{teil}", choices=FARBNAMEN, help=f"Farbe {teil}")
    p.add_argument("--rucksack", choices=["ja", "nein"])
    p.add_argument("--rucksack-farbe", choices=FARBNAMEN)
    # Quelle
    p.add_argument("--video", help="Videodatei (oder Bildfolge bild_%%06d.jpg); Ergebnis wird gespeichert")
    p.add_argument("--start", type=float, default=0.0, help="Video: ab dieser Sekunde")
    p.add_argument("--dauer", type=float, help="Video: nur so viele Sekunden (z. B. 60)")
    p.add_argument("--jedes", type=int, default=1, help="Video: nur jedes N-te Bild analysieren")
    p.add_argument("--bild", help="Einzelbild (alle Personen werden analysiert)")
    p.add_argument("--cam", type=int, default=0, help="Kameranummer (DECXIN am Surface meist 2)")
    p.add_argument("--cam-aufloesung", default="1920x1080", help="Standard = Auflösung der Kamerakalibrierung")
    p.add_argument("--cam-fps", type=int, default=30)
    p.add_argument("--senden-aufloesung", help="simuliert die gesendete Größe, z. B. 1280x720")
    p.add_argument("--jpeg-qualitaet", type=int, help="simuliert das JPEG-Neupacken auf dem Radxa, z. B. 85")
    # Modelle und Schwellen
    p.add_argument("--model", default="yolo26m.pt", help="Personendetektor")
    p.add_argument("--imgsz", type=int, default=640, help="Detektor-Eingang (1280 = kleine Personen besser)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--schwelle", type=float, default=0.30, help="Mindestscore je Analyse")
    p.add_argument("--bestaetigung", default="2/5", help="K/N: K der letzten N frischen Analysen müssen passen")
    p.add_argument("--rand", type=int, default=8, help="Abstand zum Bildrand (px), ab dem eine Person abgeschnitten ist")
    p.add_argument("--seg-groesse", type=int, default=256, help="SegFormer-Eingang (256 schnell, 512 genauer)")
    p.add_argument("--clip-modell", default=CLIP_STANDARD, help="oder z. B. openai/clip-vit-base-patch32")
    p.add_argument("--weissabgleich", action="store_true", help="Farbstich der Kamera pro Bild ausgleichen")
    p.add_argument("--neu-alle", type=int, default=5, help="Person alle N Bilder neu analysieren")
    p.add_argument("--max-analyse", type=int, default=3, help="höchstens so viele Personen pro Bild analysieren")
    p.add_argument("--rucksack-alle", type=int, default=10, help="Rucksack-Suche alle N Bilder")
    p.add_argument("--rucksack-modell", default="yoloe-26s-seg.pt", help="YOLOE-Modell oder 'aus'")
    p.add_argument("--voll32", action="store_true", help="16-Bit-Rechnung auf der GPU abschalten")
    p.add_argument("--tensorrt", action="store_true", help="Detektor als TensorRT-Engine (NVIDIA, einmaliger Export)")
    # Ausgabe
    p.add_argument("--speichern", action="store_true", help="Kamera: Ergebnisvideo speichern (Video: immer)")
    p.add_argument("--ohne-anzeige", action="store_true")
    p.add_argument("--profil", action="store_true", help="alle 30 Bilder Zeit je Stufe ausgeben")
    p.add_argument("--debug", action="store_true", help="Kleidungsmasken einblenden, alle Zeilen zeigen")
    a = p.parse_args()
    k, n = (int(x) for x in a.bestaetigung.split("/"))
    if not 1 <= k <= n:
        p.error("--bestaetigung muss K/N mit 1 <= K <= N sein, z. B. 2/5")
    if a.rucksack_farbe and a.rucksack_modell.lower() == "aus":
        p.error("--rucksack-farbe braucht die Rucksack-Erkennung")
    return a


def main():
    a = parse_args()
    ziele = {k: v for k, v in (("kopf", a.kopf), ("jacke", a.jacke), ("hose", a.hose), ("schuhe", a.schuhe),
                               ("rucksack", a.rucksack), ("rucksackfarbe", a.rucksack_farbe)) if v}
    if not ziele:
        raise SystemExit("Bitte mindestens ein Merkmal angeben, z. B. --jacke blau")
    suche, schwelle, debug = Suche(a, ziele), a.schwelle, a.debug
    fenster = "Personensuche (SigLIP)"
    os.makedirs(ERGEBNIS_ORDNER, exist_ok=True)

    if a.bild:                                                  # ---------- Einzelbild
        frame = cv2.imread(a.bild)
        if frame is None:
            raise SystemExit(f"Bild nicht lesbar: {a.bild}")
        frame = wie_gesendet(frame, a)
        t0 = time.perf_counter()
        ausgabe, personen, n = suche.verarbeite(frame, 0, schwelle, debug, einzelbild=True)
        zeichne_kopfzeile(ausgabe, ziele, schwelle, (time.perf_counter() - t0) * 1000, n, personen)
        ziel = os.path.join(ERGEBNIS_ORDNER, "ergebnis_clip_" + os.path.basename(a.bild))
        cv2.imwrite(ziel, ausgabe)
        print(suche.zeit.bericht(), "\nGespeichert:", ziel)
        sende_bericht(a)
        zeige(fenster, ausgabe)
        cv2.waitKey(0)
        return

    if a.video:                                                 # ---------- Video oder Kamera
        cap = cv2.VideoCapture(a.video)
        if not cap.isOpened():
            raise SystemExit(f"Video nicht lesbar: {a.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        gelesen = int(a.start * fps)
        if gelesen:
            cap.set(cv2.CAP_PROP_POS_FRAMES, gelesen)
        ende = gelesen + int(a.dauer * fps) if a.dauer else None
        print(f"Video: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} Bilder, {fps:.1f} Bilder/s, ab {a.start:.1f} s"
              + (f" für {a.dauer:.0f} s" if a.dauer else ""))
        name = os.path.splitext(os.path.basename(a.video))[0].replace("%", "")
    else:
        cap, fps, gelesen, ende = kamera_oeffnen(a), 10.0, 0, None
        name = time.strftime("%Y%m%d_%H%M%S")
    jedes = max(a.jedes, 1) if a.video else 1
    ziel = os.path.join(ERGEBNIS_ORDNER, f"ergebnis_clip_{name}.mp4") if (a.video or a.speichern) else None
    schreiber, nr, pause, gefunden, rechenzeit, start = None, 0, False, {}, 0.0, time.perf_counter()

    while True:
        if not pause:
            if ende is not None and gelesen >= ende:
                print(f"\nAbschnitt von {a.dauer:.0f} s fertig.")
                break
            gelesen += 1
            if (gelesen - 1) % jedes:                            # übersprungene Bilder nur weiterspulen
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            frame = wie_gesendet(frame, a)
            t0 = time.perf_counter()
            ausgabe, personen, n = suche.verarbeite(frame, nr, schwelle, debug)
            ms = (time.perf_counter() - t0) * 1000
            rechenzeit, nr = rechenzeit + ms, nr + 1
            zeichne_kopfzeile(ausgabe, ziele, schwelle, ms, n, personen)
            sekunde = (gelesen - 1) / fps if a.video else time.perf_counter() - start
            if a.video:
                text(ausgabe, f"Video {sekunde:6.1f} s  (Bild {gelesen})", (10, ausgabe.shape[0] - 15))
            for p in personen:
                if p.get("bestaetigt") and p["id"] not in gefunden:
                    gefunden[p["id"]] = sekunde
                    print(f"\n  -> ID {p['id']} BESTAETIGT bei {sekunde:.1f} s (Score {p['gesamt']:.2f})")
            if ziel:
                if schreiber is None:
                    schreiber = cv2.VideoWriter(ziel, cv2.VideoWriter_fourcc(*"mp4v"), max(fps / jedes, 1.0),
                                                (ausgabe.shape[1], ausgabe.shape[0]))
                    print("Speichere nach:", ziel)
                schreiber.write(ausgabe)
            if not a.ohne_anzeige:
                zeige(fenster, ausgabe)
            if a.profil and nr % 30 == 0:
                print(suche.zeit.bericht())
            elif a.video and not a.profil:
                print(f"\r  {nr} Bilder | {rechenzeit / nr:.0f} ms/Bild", end="", flush=True)
        if not a.ohne_anzeige:
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            pause ^= k == ord(" ")
            debug ^= k == ord("d")
            schwelle = min(max(schwelle + 0.05 * ((k in (ord("+"), ord("="))) - (k == ord("-"))), 0.05), 0.95)

    cap.release()
    if schreiber is not None:
        schreiber.release()
    cv2.destroyAllWindows()
    if nr:
        print(f"\nFertig: {nr} Bilder, im Mittel {rechenzeit / nr:.0f} ms/Bild (inkl. GPU-Aufwärmen)")
    if schreiber is not None:
        print("Gespeichert:", ziel)
    print("Bestätigte IDs:", ", ".join(f"{i} ({t:.1f} s)" for i, t in gefunden.items()) or "keine")
    sende_bericht(a)


if __name__ == "__main__":
    main()
