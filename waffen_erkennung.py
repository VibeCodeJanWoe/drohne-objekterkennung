"""
Waffenerkennung – Erkennen und Klassifizieren gefährlicher Objekte (Flugaufgabe 1)
==================================================================================
STANDARD (sobald waffen_klassifikator.pt neben dem Skript liegt) – ZWEISTUFIG, ohne Beispiele aus der Prüfung:
  Stufe 1: YOLOE (Text-Prompts, niedrige Schwelle) findet alle Kandidaten – die LAGE trifft YOLOE gut.
  Stufe 2: waffen_klassifikator.pt entscheidet je Kandidat: pistole | gewehr | messer | schlaeger | kein.
           Trainiert mit waffen_daten.py auf ~800 freien Produktfotos von Waffen (OD-WeaponDetection, CC BY 4.0),
           die gedreht, verkleinert und auf Luftbild-Untergründe gelegt wurden (liegende Waffe von oben = Profil).
           Die Testbilder waffe1/waffe2 waren NICHT im Training.
    python waffen_erkennung.py --bild waffe1.jpg
    python waffen_erkennung.py --video flug.mp4 --jedes 3
  Standard: ganzes Bild mit 1280 px (--imgsz). --kacheln nur noch für sehr große Bilder (z. B. 4K) nötig;
  die Kacheln sind dann 1280 x 1280 groß.

Ältere Modi (einstufig, --ohne-klassifikator) – Ablauf je Bild:
  1. ERKENNEN: ein YOLO-Detektor sucht nur nach waffenrelevanten Klassen.
     Standard: yolov8m-oiv7.pt (Open Images V7, 601 Klassen, darunter Handgun, Rifle, Shotgun, Knife,
     Kitchen knife, Dagger, Sword, Baseball bat, Hammer, Axe, Bomb, Weapon, Box).
     Alternativ: YOLOE mit Text-Prompts (--model yoloe-26l-seg.pt) oder später euer eigenes Modell.
     EMPFOHLEN für Drohnenbilder: YOLOE mit BILD-BEISPIELEN (--beispiele beispiele.txt). Statt eines Wortes
     ("pistol") lernt YOLOE aus ein paar umrandeten Beispielen, wie eine Pistole VON OBEN aussieht – ohne Training.
     Beispiele anlegen:  python waffen_erkennung.py --markieren foto.jpg   (Kästen ziehen, Namen eintippen)
  2. KLASSIFIZIEREN: Die feine Klasse wird einer Kategorie zugeordnet (Tabelle KATEGORIEN):
     Schusswaffe | Messer/Klinge | Schlagwaffe | Sprengkoerper | Waffe (unbestimmt) | Box
  3. KACHELN (--kacheln): Das Bild wird in überlappende Kacheln zerlegt, jede Kachel in voller Auflösung
     geprüft. Wichtig aus der Höhe: Ein 40 px großes Messer in einem 4000 px breiten Bild wäre nach dem
     Verkleinern auf 640 px nur noch ~6 px groß – zu klein für jeden Detektor.
  4. BESTÄTIGEN (Video/Webcam): Ein Objekt gilt erst als gefunden, wenn es in >= K der letzten N Bilder
     erkannt wurde. Die Klasse wird per Mehrheitsentscheid über alle Bilder bestimmt.
     -> weniger Falschmeldungen (kosten laut Regelwerk Punkte).
     Bestätigte Objekte: Meldung in der Konsole; Ergebnisvideo in aufnahmen/ergebnisse/.

Beispiele:
    python waffen_erkennung.py                                       (Webcam, Open-Images-Modell)
    python waffen_erkennung.py --bild messer.jpg
    python waffen_erkennung.py --ordner aufnahmen                    (alle Bilder eines Ordners)
    python waffen_erkennung.py --video flug.mp4 --jedes 3 --kacheln
    python waffen_erkennung.py --model yoloe-26l-seg.pt --bild messer.jpg           (YOLOE, Text-Prompts)
    python waffen_erkennung.py --model yoloe-26l-seg.pt --prompts "pistol,knife,baseball bat,crowbar"
    python waffen_erkennung.py --box --bild kiste.jpg                (auch Kisten melden)
    python waffen_erkennung.py --markieren waffe2.jpg                (Beispiele in beispiele.txt eintragen)
    python waffen_erkennung.py --beispiele beispiele.txt --bild waffe1.jpg --kacheln
    python waffen_erkennung.py --beispiele beispiele.txt --video flug.mp4 --jedes 3 --kacheln

beispiele.txt: eine Zeile je Kasten  "bild ; name ; x1,y1,x2,y2"  (Pixel im Originalbild, # = Kommentar).
  Name frei wählbar, Kategorie über die Tabelle KATEGORIEN (pistole, gewehr, messer, brechstange, ...).
  Je mehr verschiedene Beispiele (Untergrund, Höhe, Licht, Objekte), desto besser.

Tasten: q = Ende, Leertaste = Pause, s = Rohbild speichern, +/- = Konfidenzschwelle
"""

import argparse
import math
import os
import platform
import time
from collections import Counter, deque

import cv2
import numpy as np
from ultralytics import YOLO

BASIS = os.path.dirname(os.path.abspath(__file__))
AUFNAHME_ORDNER = os.path.join(BASIS, "aufnahmen")
ERGEBNIS_ORDNER = os.path.join(AUFNAHME_ORDNER, "ergebnisse")

# Feine Klasse (Kleinbuchstaben, wie im Modell bzw. im Prompt) -> Kategorie
KATEGORIEN = {
    "Schusswaffe": ("handgun", "rifle", "shotgun", "pistol", "gun", "revolver", "pistole", "gewehr",
                    "sturmgewehr", "schusswaffe"),
    "Messer/Klinge": ("knife", "kitchen knife", "dagger", "sword", "machete", "messer",
                      "kuechenmesser", "kampfmesser"),
    "Schlagwaffe": ("baseball bat", "hammer", "axe", "crowbar", "baseballschlaeger", "schlaeger", "axt",
                    "brechstange", "schlagstock", "hammer", "beil"),
    "Sprengkoerper": ("bomb", "grenade"),
    "Waffe (unbestimmt)": ("weapon", "waffe"),
    "Box": ("box", "box with warning sign", "hazard box", "kiste"),
    "Fahrzeug": ("car", "truck", "van", "bus", "fahrzeug", "auto"),
}
KATEGORIE_VON = {k.lower(): kat for kat, klassen in KATEGORIEN.items() for k in klassen}
KATEGORIE_FARBE = {"Schusswaffe": (0, 0, 255), "Messer/Klinge": (0, 140, 255), "Schlagwaffe": (255, 0, 200),
                   "Sprengkoerper": (0, 255, 255), "Waffe (unbestimmt)": (180, 180, 255), "Box": (255, 200, 0),
                   "Fahrzeug": (0, 200, 0)}
KATEGORIE_IDX = {kat: i for i, kat in enumerate(KATEGORIEN)}

STANDARD_PROMPTS = ["pistol", "rifle", "knife", "baseball bat", "axe", "hammer"]   # nur für YOLOE
BOX_PROMPT = "box with warning sign"
BEISPIEL_MODELL = "yoloe-26l-seg.pt"
# Zweistufig (Standard, sobald waffen_klassifikator.pt neben dem Skript liegt):
#   Stufe 1 YOLOE sucht mit niedriger Schwelle ALLE Kandidaten (findet die Lage gut, rät aber die Klasse schlecht),
#   Stufe 2 ein auf Draufsicht-Waffen trainierter Klassifikator entscheidet pistole/gewehr/messer/schlaeger/kein.
KLASSIFIKATOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "waffen_klassifikator.pt")
VORSCHLAG_PROMPTS = ["handgun", "pistol", "assault rifle", "shotgun", "knife", "crowbar", "baseball bat", "weapon"]
# Fahrzeuge: YOLOE erkennt Autos von oben schon ohne Training gut -> gleiche Suche (kein zusätzlicher Rechenaufwand),
# aber OHNE Klassifikator (der kennt keine Fahrzeuge); gemeldet ab FAHRZEUG_CONF.
FAHRZEUG_PROMPTS = ["car", "truck", "van"]
FAHRZEUG_CONF = 0.3
FAHRZEUG_BESTAETIGUNG_K = 2     # Fahrzeuge sind eindeutig: 2 frische Treffer reichen (Waffen: BESTAETIGUNG_K)
FAHRZEUG_NAMEN = ("car", "truck", "van", "bus")      # Klassennamen, die in COCO/VisDrone-Modellen Fahrzeuge sind
VORSCHLAG_CONF = 0.02
AUSSCHNITT_RAND = 0.15        # muss zu waffen_daten.py passen
AUSSCHNITT_GROESSE = 128     # wird für --beispiele benutzt, falls --model kein YOLOE ist
ZUSAMMENFASSEN = 0.6           # kleinerer Kasten liegt zu >= 60 % im größeren -> dasselbe Objekt

KACHEL_UEBERLAPPUNG = 0.2      # 20 % Überlappung, damit Objekte an Kachelgrenzen nicht zerschnitten werden
NMS_IOU = 0.5                  # doppelte Kästen (Kacheln / Gesamtbild / ähnliche Klassen) zusammenfassen
BESTAETIGUNG_N, BESTAETIGUNG_K = 10, 4
# Zusätzlich muss die MITTLERE Konfidenz der letzten Treffer hoch genug sein: Fehlalarme (z. B. Gras in Pflasterfugen)
# tauchen oft in mehreren Bildern hintereinander auf, aber immer nur mit 0,3–0,45; echte Waffen meist mit 0,8+.
BESTAETIGUNG_MIN_CONF = 0.5
MAX_ANZEIGE_BREITE, MAX_ANZEIGE_HOEHE = 1400, 850
BILDENDUNGEN = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def praezision(halb):
    """16-Bit-Option für Ultralytics: neuere Versionen heißen 'quantize', ältere 'half'."""
    from ultralytics.cfg import DEFAULT_CFG_DICT
    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": 16} if halb else {}
    return {"half": halb}


# =============================================================================
# ERKENNUNG
# =============================================================================
class Waffendetektor:
    def __init__(self, args):
        import torch
        self.halb = torch.cuda.is_available()
        self.imgsz, self.kacheln = args.imgsz or 640, args.kacheln
        self.fz_model, self.fz_alle, self.fz_cache = None, 1, []
        self.zeiten = {"waffen": [], "fahrzeuge": []}
        name = os.path.basename(args.model).lower()
        if args.eigenes_modell:
            # NACHTRAINIERTES YOLOE (train_yoloe_waffen.py): kennt pistol/knife/baseball bat selbst ->
            # eine Stufe, keine Text-Prompts (sie würden die gelernten Klassen überschreiben), kein Klassifikator.
            from ultralytics import YOLOE
            self.model = YOLOE(args.eigenes_modell)
            self.imgsz = args.imgsz or 1280
            self.halb = self.halb and args.halb
            self.zweistufig, self.fehl_ordner = False, None
            self.kategorie = {i: KATEGORIE_VON.get(n.lower(), "Waffe (unbestimmt)") for i, n in self.model.names.items()}
            print(f"EIGENES MODELL {os.path.basename(args.eigenes_modell)}: {list(self.model.names.values())}, "
                  f"{self.imgsz} px")
            self.model = beschleunigen(self.model, args.eigenes_modell, list(self.model.names.values()),
                                       self.imgsz, args)
            if args.fahrzeug_modell == "mit":     # im eigenen Modell gibt es keine gemeinsame Suche
                print("Hinweis: eigenes Modell kennt keine Fahrzeuge -> eigenes Fahrzeugmodell yoloe-26s-seg.pt")
                args.fahrzeug_modell = "yoloe-26s-seg.pt"
            self._fahrzeuge_starten(args)
            print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "keine (CPU, langsam)")
            return
        klassifikator = args.klassifikator or (KLASSIFIKATOR if os.path.exists(KLASSIFIKATOR) else None)
        self.zweistufig = bool(klassifikator) and not args.beispiele and not args.ohne_klassifikator
        self.fehl_ordner = args.fehlvorschlaege
        if self.fehl_ordner:
            self.zweistufig = False
        if self.zweistufig or self.fehl_ordner:
            # Ganzes Bild in hoher Auflösung statt Kacheln: kleine Objekte bleiben erkennbar, und nichts wird an
            # Kachelgrenzen zerschnitten (Kacheln machen bei dicht liegenden Objekten Fehler).
            # Test auf 7 Bildern / 54 Waffen: 1280 ohne Kacheln 52 gefunden, 0 Fehlalarme;
            # 640 mit Kacheln 50 gefunden; 640 ohne Kacheln 46 gefunden.
            self.imgsz = args.imgsz or 1280
            # Stufe 1 arbeitet mit sehr niedrigen Konfidenzen (kleines Messer: ~0.06). In 16-Bit-Rechnung auf der
            # GPU können solche schwachen Kandidaten wegfallen -> Stufe 1 standardmäßig in 32 Bit (--halb = 16 Bit).
            self.halb = self.halb and args.halb
            from ultralytics import YOLOE
            if not name.startswith("yoloe"):
                args.model, name = BEISPIEL_MODELL, BEISPIEL_MODELL
            self.model = YOLOE(args.model)
            prompts = [p.strip() for p in args.prompts.split(",")] if args.prompts else list(VORSCHLAG_PROMPTS)
            if args.ohne_fahrzeuge:
                args.fahrzeug_modell = "aus"
            if args.fahrzeug_modell == "mit" and not self.fehl_ordner:
                prompts += [p for p in FAHRZEUG_PROMPTS if p not in prompts]
            self.model.set_classes(prompts, self.model.get_text_pe(prompts))
            self.model = beschleunigen(self.model, args.model, prompts, self.imgsz, args)
            self.kategorie = {i: "Vorschlag" for i in self.model.names}
            if self.zweistufig:
                self.klassifikator = YOLO(klassifikator)
                self.klass_schwelle = args.klass_schwelle
                print(f"ZWEISTUFIG: Kandidaten mit {args.model} ({', '.join(prompts)}), "
                      f"Entscheidung mit {os.path.basename(klassifikator)} {list(self.klassifikator.names.values())}")
            print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "keine (CPU)")
            self._fahrzeuge_starten(args)
            return
        if args.beispiele:
            from ultralytics import YOLOE
            if not name.startswith("yoloe"):
                print(f"--beispiele braucht YOLOE -> verwende {BEISPIEL_MODELL}")
                args.model, name = BEISPIEL_MODELL, BEISPIEL_MODELL
            self.model = YOLOE(args.model)
            lade_beispiele(self.model, args.beispiele, self.imgsz)
        elif name.startswith("yoloe"):
            from ultralytics import YOLOE
            self.model = YOLOE(args.model)
            prompts = [p.strip() for p in args.prompts.split(",")] if args.prompts else list(STANDARD_PROMPTS)
            if args.box and BOX_PROMPT not in prompts:
                prompts.append(BOX_PROMPT)
            self.model.set_classes(prompts, self.model.get_text_pe(prompts))
            unbekannt = [p for p in prompts if p.lower() not in KATEGORIE_VON]
            if unbekannt:
                print("Hinweis: diese Prompts haben keine Kategorie -> 'Waffe (unbestimmt)':", unbekannt)
        else:
            self.model = YOLO(args.model)
        # Nur Klassen abfragen, die einer Kategorie zugeordnet sind (Box nur mit --box)
        self.kategorie = {}
        for i, n in self.model.names.items():
            kat = KATEGORIE_VON.get(n.lower(), "Waffe (unbestimmt)" if name.startswith("yoloe") else None)
            if kat and (kat != "Box" or args.box):
                self.kategorie[i] = kat
        if not self.kategorie:
            raise SystemExit(f"Modell {args.model} kennt keine Waffenklasse. Klassen: {list(self.model.names.values())[:30]} ...")
        print("Gesuchte Klassen:", ", ".join(f"{self.model.names[i]} -> {k}" for i, k in self.kategorie.items()))
        print("GPU:", torch.cuda.get_device_name(0) if self.halb else "keine (CPU, langsam)")

    def _kacheln(self, frame):
        h, w = frame.shape[:2]
        s = self.imgsz
        if max(h, w) <= s * 1.2:          # Bild kaum größer als eine Kachel -> Kacheln bringen nichts
            return []
        schritt = int(s * (1 - KACHEL_UEBERLAPPUNG))
        xs = list(range(0, max(w - s, 0) + 1, schritt)) + ([w - s] if w > s and (w - s) % schritt else [])
        ys = list(range(0, max(h - s, 0) + 1, schritt)) + ([h - s] if h > s and (h - s) % schritt else [])
        return [(x, y, frame[y:y + s, x:x + s]) for y in ys for x in xs]

    # ------------------------------------------------------------------ Fahrzeuge + Zeitmessung
    def _fahrzeuge_starten(self, args):
        """Getrenntes Fahrzeugmodell laden (oder keins: 'mit' = in der YOLOE-Suche, 'aus' = keine Fahrzeuge)."""
        self.fz_model, self.fz_alle, self.fz_cache = None, max(args.fahrzeug_alle, 1), []
        self.zeiten = {"waffen": [], "fahrzeuge": []}
        wahl = args.fahrzeug_modell
        if wahl in ("mit", "aus"):
            print("Fahrzeuge:", "in derselben YOLOE-Suche (0 ms extra)" if wahl == "mit" else "aus")
            return
        from ultralytics import YOLOE
        self.fz_imgsz = args.fahrzeug_imgsz
        if os.path.basename(wahl).lower().startswith("yoloe"):
            m = YOLOE(wahl)
            m.set_classes(FAHRZEUG_PROMPTS, m.get_text_pe(FAHRZEUG_PROMPTS))
            task = "segment"
        else:
            m = YOLO(wahl)
            task = m.task
        self.fz_klassen = [i for i, n in m.names.items() if n.lower() in FAHRZEUG_NAMEN]
        if not self.fz_klassen:
            raise SystemExit(f"{wahl} kennt keine Fahrzeugklasse: {list(m.names.values())[:20]}")
        m = beschleunigen(m, wahl, [m.names[i] for i in self.fz_klassen], self.fz_imgsz, args, task=task)
        self.fz_model = m
        print(f"Fahrzeuge: eigenes Modell {os.path.basename(wahl)}, {self.fz_imgsz} px, jedes {self.fz_alle}. Bild, "
              f"Klassen {[m.names[i] for i in self.fz_klassen]}")

    def _fahrzeuge(self, frame):
        r = self.fz_model.predict(frame, imgsz=self.fz_imgsz, conf=FAHRZEUG_CONF, classes=self.fz_klassen,
                                  agnostic_nms=True, verbose=False)[0]      # agnostisch: ein Wagen = eine Meldung
        return [dict(box=b.cpu().numpy(), conf=float(c), klasse=r.names[int(k)], kategorie="Fahrzeug")
                for b, c, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)]

    def erkenne_alles(self, frame, conf, nr=0):
        """Waffen in jedem Bild, Fahrzeuge (eigenes Modell) nur in jedem fz_alle-ten Bild.
        Dazwischen wird das letzte Fahrzeugergebnis angezeigt, zählt aber nicht für die Bestätigung."""
        t0 = time.perf_counter()
        treffer = self.erkenne(frame, conf)
        t1 = time.perf_counter()
        self.zeiten["waffen"].append((t1 - t0) * 1000)
        if self.fz_model is not None:
            if nr % self.fz_alle == 0:
                self.fz_cache = self._fahrzeuge(frame)
                self.zeiten["fahrzeuge"].append((time.perf_counter() - t1) * 1000)
                treffer += [dict(t) for t in self.fz_cache]
            else:
                treffer += [dict(t, frisch=False) for t in self.fz_cache]
        return treffer

    def zeit_text(self):
        w = self.zeiten["waffen"][-1] if self.zeiten["waffen"] else 0
        if self.fz_model is None:
            return f"Waffen {w:.0f} ms"
        f = self.zeiten["fahrzeuge"][-1] if self.zeiten["fahrzeuge"] else 0
        return f"Waffen {w:.0f} ms | Fahrzeuge {f:.0f} ms (jedes {self.fz_alle}. Bild)"

    def zeit_bericht(self):
        if not self.zeiten["waffen"]:
            return ""
        n = len(self.zeiten["waffen"])
        w = np.mean(self.zeiten["waffen"][1:] or self.zeiten["waffen"])      # erstes Bild = Aufwärmen
        zeilen = [f"Mittlere Rechenzeit über {n} Bilder (ohne erstes Bild): Waffen {w:.0f} ms"]
        if self.fz_model is not None and self.zeiten["fahrzeuge"]:
            f = np.mean(self.zeiten["fahrzeuge"][1:] or self.zeiten["fahrzeuge"])
            zeilen.append(f"  Fahrzeuge {f:.0f} ms pro Lauf, jedes {self.fz_alle}. Bild -> {f / self.fz_alle:.0f} ms "
                          f"pro Bild im Mittel; zusammen {w + f / self.fz_alle:.0f} ms pro Bild")
        return "\n".join(zeilen)

    def erkenne(self, frame, conf):
        """Liste von dict(box, conf, klasse, kategorie) – Kachel- und Gesamtbild-Treffer zusammengeführt."""
        import torch
        from torchvision.ops import batched_nms
        teile = [(0, 0, frame)] + (self._kacheln(frame) if self.kacheln else [])
        if self.zweistufig or self.fehl_ordner:
            conf = VORSCHLAG_CONF                # Stufe 1: lieber zu viele Kandidaten, Stufe 2 sortiert aus
        ergebnisse = self.model.predict([t[2] for t in teile], imgsz=self.imgsz, conf=conf,
                                        classes=list(self.kategorie), verbose=False, **praezision(self.halb))
        boxen, scores, klassen = [], [], []
        H, W = frame.shape[:2]
        for (ox, oy, stueck), r in zip(teile, ergebnisse):
            if not len(r.boxes):
                continue
            b = r.boxes.xyxy.cpu()
            ok = torch.ones(len(b), dtype=torch.bool)
            if stueck is not frame:
                # Kästen, die eine INNERE Kachelkante berühren, sind meist abgeschnittene Objekte -> verwerfen.
                # Das ganze Objekt liefert die Nachbarkachel (Überlappung) oder der Durchlauf übers Gesamtbild.
                sh, sw = stueck.shape[:2]
                rand = 4
                if ox > 0:
                    ok &= b[:, 0] > rand
                if oy > 0:
                    ok &= b[:, 1] > rand
                if ox + sw < W:
                    ok &= b[:, 2] < sw - rand
                if oy + sh < H:
                    ok &= b[:, 3] < sh - rand
            if ok.any():
                boxen.append(b[ok] + torch.tensor([ox, oy, ox, oy]))
                scores.append(r.boxes.conf.cpu()[ok])
                klassen.append(r.boxes.cls.cpu().long()[ok])
        if not boxen:
            return []
        boxen, scores, klassen = torch.cat(boxen), torch.cat(scores), torch.cat(klassen)
        # 1. NMS über ALLE Klassen: ein Objekt bekommt genau EINE Klasse (die sicherste).
        #    Sonst meldet z. B. YOLOE dasselbe Gewehr als "rifle" UND als "knife" -> Doppelmeldung.
        behalten = batched_nms(boxen.float(), scores.float(), torch.zeros(len(boxen), dtype=torch.long),
                               NMS_IOU).tolist()
        treffer = [dict(box=boxen[i].numpy(), conf=float(scores[i]), klasse=self.model.names[int(klassen[i])],
                        kategorie=self.kategorie[int(klassen[i])]) for i in behalten]
        if self.fehl_ordner:
            return treffer
        if self.zweistufig:
            # Erst jeden Kandidaten einzeln klassifizieren, dann zusammenfassen – sonst schluckt ein großer
            # Kasten über Pistole + Messer das Messer (passiert bei YOLOE, wenn Objekte nah beieinander liegen).
            return doppelte_entfernen(zusammenfassen(self.klassifiziere(frame, treffer), gleiche_klasse=True))
        return zusammenfassen(treffer, gleiche_klasse=False)

    def klassifiziere(self, frame, treffer):
        """Stufe 2: quadratischen Ausschnitt je Kandidat klassifizieren, 'kein' und Unsichere verwerfen."""
        if not treffer:
            return []
        stuecke = [ausschnitt(frame, t["box"]) for t in treffer]
        ergebnisse = self.klassifikator.predict(stuecke, imgsz=AUSSCHNITT_GROESSE, verbose=False)
        behalten = []
        for t, r in zip(treffer, ergebnisse):
            if t["klasse"] in FAHRZEUG_PROMPTS:            # Fahrzeug: YOLOE entscheidet allein
                if t["conf"] >= FAHRZEUG_CONF:
                    t.update(kategorie="Fahrzeug", vorschlag=t["conf"])
                    behalten.append(t)
                continue
            name = r.names[int(r.probs.top1)]
            p = float(r.probs.top1conf)
            if name == "kein" or p < self.klass_schwelle:
                continue
            t.update(klasse=name, conf=p, kategorie=KATEGORIE_VON.get(name, "Waffe (unbestimmt)"),
                     vorschlag=t["conf"])
            behalten.append(t)
        return behalten


def _ueberlappung(a, b):
    """Schnittfläche / Fläche des KLEINEREN Kastens."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    fa = max((a[2] - a[0]) * (a[3] - a[1]), 1.0)
    fb = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
    return ix * iy / min(fa, fb)


def doppelte_entfernen(treffer):
    """Nach der Klassifikation: 1) Sammelkästen weg (Kasten, in dem die Mitten von >= 2 anderen Treffern liegen),
    2) stark überlappende Treffer verschiedener Klassen -> nur der sicherste bleibt (ein Objekt = eine Meldung)."""
    def mitte_in(o, t):
        cx, cy = (o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2
        return t["box"][0] <= cx <= t["box"][2] and t["box"][1] <= cy <= t["box"][3]

    def flaeche(t):
        return (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1])

    treffer = [t for t in treffer
               if sum(mitte_in(o, t) and flaeche(o) < flaeche(t) for o in treffer if o is not t) < 2]
    ergebnis = []
    for t in sorted(treffer, key=lambda t: -t["conf"]):
        if all(_ueberlappung(t["box"], e["box"]) < ZUSAMMENFASSEN for e in ergebnis):
            ergebnis.append(t)
    return ergebnis


def zusammenfassen(treffer, gleiche_klasse):
    """An Kachelgrenzen abgeschnittene Teilkästen haben wenig IoU mit dem ganzen Kasten -> NMS greift nicht.
    Liegt der kleinere von zwei Kästen zu >= 60 % im anderen, werden beide zu EINEM Kasten (umschließendes
    Rechteck); Klasse und Konfidenz vom sichereren. gleiche_klasse=True: nur Kästen derselben Klasse."""
    treffer = sorted(treffer, key=lambda t: -t["conf"])
    ergebnis = []
    for t in treffer:
        for e in ergebnis:
            if gleiche_klasse and e["klasse"] != t["klasse"]:
                continue
            if _ueberlappung(t["box"], e["box"]) >= ZUSAMMENFASSEN:
                e["box"] = np.concatenate([np.minimum(e["box"][:2], t["box"][:2]), np.maximum(e["box"][2:], t["box"][2:])])
                break
        else:
            ergebnis.append(dict(t, box=np.asarray(t["box"], dtype=np.float32).copy()))
    # Sammelkästen verwerfen: ein Kasten, der >= 2 andere Treffer fast ganz enthält, umrandet eine Gruppe
    return [t for t in ergebnis
            if sum(_ueberlappung(t["box"], o["box"]) >= 0.8 and (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])
                   < (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]) for o in ergebnis if o is not t) < 2]


def beschleunigen(model, modellpfad, prompts, imgsz, args, task="segment"):
    """--openvino (Prozessor) oder --tensorrt (NVIDIA-GPU); ohne beides bleibt es beim PyTorch-Modell."""
    if args.tensorrt:
        return tensorrt_modell(model, modellpfad, prompts, imgsz, args.halb, task)
    if args.openvino:
        return openvino_modell(model, modellpfad, prompts, imgsz, task)
    return model


def tensorrt_modell(model, modellpfad, prompts, imgsz, halb, task="segment"):
    """Export als TensorRT-Engine (nur NVIDIA-GPU). Die Engine passt nur zu dieser Grafikkarte und TensorRT-Version,
    sie wird darum auf dem Zielrechner gebaut und zwischengespeichert. fp16 nur mit --halb."""
    import hashlib
    import shutil
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("--tensorrt braucht eine NVIDIA-GPU mit CUDA-PyTorch.")
    kennung = hashlib.md5((",".join(prompts) + f"|{imgsz}|{halb}").encode()).hexdigest()[:8]
    ziel = os.path.join(BASIS, f"{os.path.splitext(os.path.basename(modellpfad))[0]}_{imgsz}_"
                               f"{'fp16' if halb else 'fp32'}_{kennung}.engine")
    if not os.path.isfile(ziel):
        print(f"Exportiere nach TensorRT ({imgsz} px, {'fp16' if halb else 'fp32'}), einmalig ca. 3–10 min ...")
        pfad = model.export(format="engine", imgsz=imgsz, half=halb, dynamic=False, device=0, verbose=False)
        shutil.move(pfad, ziel)
    print("TensorRT:", os.path.basename(ziel))
    return YOLO(ziel, task=task)


def openvino_modell(model, modellpfad, prompts, imgsz, task="segment"):
    """YOLOE samt Suchbegriffen nach OpenVINO exportieren (schneller auf Intel-/AMD-Prozessoren, ohne GPU).
    Der Export wird zwischengespeichert und nur neu gebaut, wenn sich Suchbegriffe oder Bildgröße ändern."""
    import hashlib
    import shutil
    kennung = hashlib.md5((",".join(prompts) + f"|{imgsz}").encode()).hexdigest()[:8]
    ziel = os.path.join(BASIS, f"{os.path.splitext(os.path.basename(modellpfad))[0]}_{imgsz}_{kennung}_openvino_model")
    if not os.path.isdir(ziel):
        print(f"Exportiere nach OpenVINO ({imgsz} px), einmalig ca. 1–2 min ...")
        pfad = model.export(format="openvino", imgsz=imgsz, half=False, dynamic=False, verbose=False)
        shutil.move(pfad, ziel)
    print("OpenVINO:", os.path.basename(ziel))
    return YOLO(ziel, task=task)


def ausschnitt(frame, box, rand=AUSSCHNITT_RAND, groesse=AUSSCHNITT_GROESSE):
    """Quadratischer Ausschnitt um den Kasten (Seite = längste Kante * (1+2*rand)), am Bildrand aufgefüllt."""
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    halb = max(x2 - x1, y2 - y1) * (1 + 2 * rand) / 2
    a, b, c, d = int(cx - halb), int(cy - halb), int(cx + halb), int(cy + halb)
    h, w = frame.shape[:2]
    stueck = cv2.copyMakeBorder(frame[max(b, 0):min(d, h), max(a, 0):min(c, w)],
                                max(-b, 0), max(d - h, 0), max(-a, 0), max(c - w, 0), cv2.BORDER_REPLICATE)
    return cv2.resize(stueck, (groesse, groesse), interpolation=cv2.INTER_AREA)


# =============================================================================
# BILD-BEISPIELE (YOLOE Visual Prompts)
# =============================================================================
def lese_beispiele(pfad):
    """{bildpfad: [(name, [x1,y1,x2,y2]), ...]} aus beispiele.txt"""
    if not os.path.exists(pfad):
        raise SystemExit(f"Beispieldatei fehlt: {pfad}  -> erst mit --markieren <bild> anlegen")
    ordner = os.path.dirname(os.path.abspath(pfad))
    eintraege = {}
    for nr, zeile in enumerate(open(pfad, encoding="utf-8"), 1):
        zeile = zeile.split("#")[0].strip()
        if not zeile:
            continue
        try:
            bild, name, box = [t.strip() for t in zeile.split(";")]
            box = [float(v) for v in box.split(",")]
            assert len(box) == 4 and box[2] > box[0] and box[3] > box[1]
        except (ValueError, AssertionError):
            print(f"Zeile {nr} in {pfad} ungültig, übersprungen: {zeile}")
            continue
        if not os.path.exists(bild) and os.path.exists(os.path.join(ordner, bild)):
            bild = os.path.join(ordner, bild)       # relativ zur Beispieldatei
        eintraege.setdefault(bild, []).append((name.lower(), box))
    return eintraege


def lade_beispiele(model, pfad, imgsz):
    """Berechnet aus den umrandeten Beispielen je Name einen 'Bild-Prompt' (Mittel über alle Beispiele)."""
    import torch
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    eintraege = lese_beispiele(pfad)
    sammlung = {}
    for bild, liste in eintraege.items():
        img = cv2.imread(bild)
        if img is None:
            print("Beispielbild nicht lesbar, übersprungen:", bild)
            continue
        ih, iw = img.shape[:2]
        if any(bx[2] > iw + 2 or bx[3] > ih + 2 for _, bx in liste):
            print(f"WARNUNG: Kästen in {bild} liegen außerhalb des Bildes ({iw}x{ih}) – andere Auflösung? "
                  "Beispiele neu markieren.")
            liste = [(n, bx) for n, bx in liste if bx[2] <= iw + 2 and bx[3] <= ih + 2]
            if not liste:
                continue
        lokal = sorted({n for n, _ in liste})        # YOLOE liefert je Bild eine Einbettung pro Name (sortiert)
        pred = YOLOEVPSegPredictor(overrides=dict(task="segment", mode="predict", save=False, batch=1,
                                                  imgsz=imgsz, conf=0.05, verbose=False))
        pred.set_prompts(dict(bboxes=np.array([b for _, b in liste], np.float32),
                              cls=np.array([lokal.index(n) for n, _ in liste])))
        pred.setup_model(model=model.model, verbose=False)
        vpe = pred.get_vpe(img)                      # (1, Anzahl Namen, D)
        for k, n in enumerate(lokal):
            sammlung.setdefault(n, []).append(vpe[0, k].float().cpu())
    if not sammlung:
        raise SystemExit("Keine gültigen Beispiele gefunden.")
    namen = sorted(sammlung)
    vpe = torch.stack([torch.nn.functional.normalize(torch.stack(sammlung[n]).mean(0), dim=-1) for n in namen])
    model.set_classes(namen, vpe.unsqueeze(0))
    print("Bild-Beispiele:", ", ".join(f"{n} ({len(sammlung[n])} Bilder)" for n in namen))
    ohne = [n for n in namen if n not in KATEGORIE_VON]
    if ohne:
        print("Hinweis: keine Kategorie für", ohne, "-> 'Waffe (unbestimmt)'. Tabelle KATEGORIEN ergänzen.")


def markieren(bildpfad, ziel):
    """Kästen mit der Maus ziehen, Namen in der Konsole eintippen -> Zeilen in beispiele.txt."""
    img = cv2.imread(bildpfad)
    if img is None:
        raise SystemExit(f"Bild nicht lesbar: {bildpfad}")
    h, w = img.shape[:2]
    f = min(MAX_ANZEIGE_BREITE / w, MAX_ANZEIGE_HOEHE / h, 1.0)
    zustand = dict(start=None, aktuell=None, neu=None)
    kaesten = []

    def maus(ereignis, x, y, *_):
        if ereignis == cv2.EVENT_LBUTTONDOWN:
            zustand["start"], zustand["aktuell"] = (x, y), (x, y)
        elif ereignis == cv2.EVENT_MOUSEMOVE and zustand["start"]:
            zustand["aktuell"] = (x, y)
        elif ereignis == cv2.EVENT_LBUTTONUP and zustand["start"]:
            (x0, y0), zustand["start"] = zustand["start"], None
            x1, x2 = sorted((x0 / f, x / f))
            y1, y2 = sorted((y0 / f, y / f))
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w - 1), min(y2, h - 1)
            if x2 - x1 >= 5 and y2 - y1 >= 5:          # versehentliche Klicks ignorieren
                zustand["neu"] = (int(x1), int(y1), int(x2), int(y2))

    fenster = "Beispiele markieren: Kasten ziehen | z = rueckgaengig | q = speichern & Ende"
    cv2.namedWindow(fenster, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(fenster, maus)
    print("Kasten um ein Objekt ziehen, dann Namen in DIESER Konsole eintippen (Enter = letzter Name).")
    letzter = "pistole"
    while True:
        anzeige = cv2.resize(img, (int(w * f), int(h * f))) if f < 1 else img.copy()
        for name, (x1, y1, x2, y2) in kaesten:
            cv2.rectangle(anzeige, (int(x1 * f), int(y1 * f)), (int(x2 * f), int(y2 * f)), (0, 255, 0), 2)
            text(anzeige, name, (int(x1 * f), max(int(y1 * f) - 5, 15)), (0, 255, 0))
        if zustand["start"]:
            cv2.rectangle(anzeige, zustand["start"], zustand["aktuell"], (0, 255, 255), 1)
        cv2.imshow(fenster, anzeige)
        k = cv2.waitKey(20) & 0xFF
        if zustand["neu"]:
            box, zustand["neu"] = zustand["neu"], None
            name = input(f"Name für Kasten {box} [{letzter}]: ").strip().lower() or letzter
            if name not in KATEGORIE_VON:
                print(f"  Hinweis: '{name}' steht nicht in KATEGORIEN -> wird 'Waffe (unbestimmt)'")
            kaesten.append((name, box))
            letzter = name
        if k == ord("z") and kaesten:
            print("Entfernt:", kaesten.pop())
        elif k in (ord("q"), 27, 13):
            break
    cv2.destroyAllWindows()
    if kaesten:
        with open(ziel, "a", encoding="utf-8") as datei:
            for name, box in kaesten:
                datei.write(f"{bildpfad} ; {name} ; {','.join(map(str, box))}\n")
        print(f"{len(kaesten)} Beispiele an {ziel} angehängt.")
    else:
        print("Keine Kästen gezogen, nichts gespeichert.")


# =============================================================================
# BESTÄTIGUNG ÜBER MEHRERE BILDER
# =============================================================================
class ObjektTracker:
    def __init__(self, max_abstand=100, max_alter=15, min_conf=BESTAETIGUNG_MIN_CONF):
        self.spuren, self.naechste_id = {}, 1
        self.min_conf = min_conf
        self.max_abstand, self.max_alter = max_abstand, max_alter

    def update(self, treffer):
        frei = set(self.spuren)
        for t in sorted(treffer, key=lambda t: -t["conf"]):
            z = ((t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2)
            beste, bester = None, self.max_abstand
            for tid in frei:
                d = math.dist(z, self.spuren[tid]["pos"])
                if d < bester:
                    beste, bester = tid, d
            if beste is None:
                beste = self.naechste_id
                self.naechste_id += 1
                self.spuren[beste] = dict(gesehen=deque(maxlen=BESTAETIGUNG_N), stimmen=Counter(),
                                          kat_stimmen=Counter(), confs=[], bestaetigt=False, gemeldet=False)
            else:
                frei.discard(beste)
            sp = self.spuren[beste]
            sp.update(pos=z, alter=0, box=t["box"])
            t["id"] = beste
            if not t.get("frisch", True):        # wiederholtes Fahrzeugergebnis: Spur halten, aber nicht zählen
                continue
            sp["gesehen"].append(True)
            sp["stimmen"][t["klasse"]] += t["conf"]          # Mehrheitsentscheid, gewichtet mit Konfidenz
            sp["kat_stimmen"][t["kategorie"]] += t["conf"]
            sp["confs"].append(t["conf"])
            k = FAHRZEUG_BESTAETIGUNG_K if t["kategorie"] == "Fahrzeug" else BESTAETIGUNG_K
            if sum(sp["gesehen"]) >= k and np.mean(sp["confs"][-BESTAETIGUNG_N:]) >= self.min_conf:
                sp["bestaetigt"] = True
            t["id"] = beste
        for tid in frei:
            sp = self.spuren[tid]
            sp["gesehen"].append(False)
            sp["alter"] += 1
            if sp["alter"] > self.max_alter:
                del self.spuren[tid]
        for t in treffer:      # angezeigt wird die Mehrheitsklasse der Spur
            sp = self.spuren[t["id"]]
            t["kategorie_mehrheit"] = sp["kat_stimmen"].most_common(1)[0][0] if sp["kat_stimmen"] else t["kategorie"]
            t["klasse_mehrheit"] = sp["stimmen"].most_common(1)[0][0] if sp["stimmen"] else t["klasse"]
            t["bestaetigt"], t["gesehen"] = sp["bestaetigt"], sum(sp["gesehen"])
        return treffer


# =============================================================================
# ANZEIGE
# =============================================================================
def text(img, t, pos, farbe=(255, 255, 255), groesse=0.55):
    dicke = 2 if groesse >= 0.8 else 1
    (b, h), base = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, groesse, dicke)
    x, y = pos
    cv2.rectangle(img, (x - 2, y - h - 3), (x + b + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, t, pos, cv2.FONT_HERSHEY_SIMPLEX, groesse, farbe, dicke)


def zeige(fenster, bild):
    h, w = bild.shape[:2]
    f = min(MAX_ANZEIGE_BREITE / w, MAX_ANZEIGE_HOEHE / h, 1.0)
    if f < 1.0:
        bild = cv2.resize(bild, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    cv2.namedWindow(fenster, cv2.WINDOW_NORMAL)
    cv2.imshow(fenster, bild)


def zeichne(img, treffer, mit_tracking):
    for t in treffer:
        x1, y1, x2, y2 = t["box"].astype(int)
        kat = t.get("kategorie_mehrheit", t["kategorie"])
        farbe = KATEGORIE_FARBE.get(kat, (255, 255, 255))
        dick = 3 if t.get("bestaetigt", not mit_tracking) else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), farbe, dick)
        zeile = f"{kat}: {t['klasse']} {t['conf']:.2f}"
        if mit_tracking:
            status = "BESTAETIGT" if t["bestaetigt"] else f"{t['gesehen']}/{BESTAETIGUNG_K}"
            zeile = f"ID {t['id']} {kat} ({t['klasse_mehrheit']}) {t['conf']:.2f} [{status}]"
        text(img, zeile, (x1, max(y1 - 6, 15)), farbe)


def kopfzeile(img, conf, ms, treffer, kacheln):
    zaehler = Counter(t.get("kategorie_mehrheit", t["kategorie"]) for t in treffer)
    text(img, f"Waffenerkennung | conf {conf:.2f} (+/-) | {ms:.0f} ms | Kacheln {'an' if kacheln else 'aus'}", (10, 25))
    text(img, "  ".join(f"{k}: {n}" for k, n in zaehler.items()) or "keine Treffer", (10, 50))


# =============================================================================
# HAUPTPROGRAMM
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Waffen erkennen und klassifizieren")
    p.add_argument("--model", default="yolov8m-oiv7.pt",
                   help="yolov8s/m/l/x-oiv7.pt (Open Images), yoloe-26l-seg.pt (Text-Prompts) oder eigenes Modell")
    p.add_argument("--prompts", default=None, help="nur YOLOE: kommagetrennte Begriffe (englisch)")
    p.add_argument("--beispiele", default=None,
                   help="Datei mit umrandeten Bild-Beispielen (YOLOE Visual Prompts), z. B. beispiele.txt")
    p.add_argument("--markieren", default=None, metavar="BILD",
                   help="Beispiele in einem Bild markieren; werden an --beispiele (Standard beispiele.txt) angehängt")
    p.add_argument("--ohne-fahrzeuge", action="store_true", help="keine Fahrzeuge melden")
    p.add_argument("--fahrzeug-modell", default="mit",
                   help="'mit' = in derselben YOLOE-Suche (nur zweistufig, 0 ms extra), 'aus', oder ein eigenes "
                        "Modell: yolo26s.pt / yolo26m.pt / yolo26l.pt / yoloe-26s-seg.pt / yoloe-26m-seg.pt / "
                        "yoloe-26l-seg.pt / yolo26l_visdrone_27ep.pt")
    p.add_argument("--fahrzeug-alle", type=int, default=4, help="eigenes Fahrzeugmodell nur jedes N-te Bild")
    p.add_argument("--fahrzeug-imgsz", type=int, default=640, help="Bildgröße für das Fahrzeugmodell")
    p.add_argument("--tensorrt", action="store_true",
                   help="Kandidatensuche als TensorRT-Engine (nur NVIDIA-GPU, z. B. RTX 2060); fp16 mit --halb")
    p.add_argument("--openvino", action="store_true",
                   help="Kandidatensuche über OpenVINO: auf dem Laptop-Prozessor (ohne NVIDIA-GPU) 2–5x schneller")
    p.add_argument("--eigenes-modell", default=None, metavar="PT",
                   help="nachtrainiertes YOLOE (waffen_yoloe_voll.pt / _linear.pt): einstufig, Schwelle = --conf")
    p.add_argument("--klassifikator", default=None,
                   help="Waffen-Klassifikator (Standard: waffen_klassifikator.pt neben dem Skript, falls vorhanden)")
    p.add_argument("--ohne-klassifikator", action="store_true", help="einstufig wie früher")
    p.add_argument("--halb", action="store_true", help="Stufe 1 in 16 Bit (schneller, findet evtl. weniger)")
    p.add_argument("--bestaetigung-conf", type=float, default=BESTAETIGUNG_MIN_CONF,
                   help="Video: mittlere Konfidenz, die ein Objekt für die Bestätigung mindestens braucht")
    p.add_argument("--klass-schwelle", type=float, default=0.6, help="Mindestsicherheit des Klassifikators")
    p.add_argument("--fehlvorschlaege", default=None, metavar="ORDNER",
                   help="alle Kandidaten als Ausschnitte speichern (auf Bildern OHNE Waffen -> Gegenbeispiele)")
    p.add_argument("--box", action="store_true", help="auch Kisten/Boxen melden (viele Fehlalarme möglich)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=None,
                   help="Eingangsgröße des Detektors = Kachelgröße (Standard: 1280 zweistufig, sonst 640)")
    p.add_argument("--kacheln", action="store_true", help="Bild zusätzlich in Kacheln prüfen (kleine Objekte)")
    p.add_argument("--bild", default=None)
    p.add_argument("--ordner", default=None, help="alle Bilder eines Ordners prüfen")
    p.add_argument("--video", default=None)
    p.add_argument("--jedes", type=int, default=1, help="Video: nur jedes N-te Bild")
    p.add_argument("--ohne-anzeige", action="store_true")
    p.add_argument("--cam", type=int, default=0, help="Kameranummer (DECXIN am Surface meist 2)")
    p.add_argument("--cam-aufloesung", default="1920x1080",
                   help="Standard 1920x1080 = Auflösung der Kamerakalibrierung (andere nur zum Testen)")
    p.add_argument("--cam-fps", type=int, default=30)
    return p.parse_args()


def einzelbilder(args, detektor):
    if args.bild:
        pfade = [args.bild]
    else:
        pfade = sorted(os.path.join(args.ordner, f) for f in os.listdir(args.ordner)
                       if f.lower().endswith(BILDENDUNGEN))
    os.makedirs(ERGEBNIS_ORDNER, exist_ok=True)
    for pfad in pfade:
        frame = cv2.imread(pfad)
        if frame is None:
            print("Nicht lesbar:", pfad)
            continue
        t0 = time.perf_counter()
        treffer = detektor.erkenne_alles(frame, args.conf) if not detektor.fehl_ordner else detektor.erkenne(frame, args.conf)
        ms = (time.perf_counter() - t0) * 1000
        if detektor.fehl_ordner:
            os.makedirs(detektor.fehl_ordner, exist_ok=True)
            stamm = os.path.splitext(os.path.basename(pfad))[0]
            for k, t in enumerate(treffer):
                cv2.imwrite(os.path.join(detektor.fehl_ordner, f"{stamm}_{k:03d}.jpg"), ausschnitt(frame, t["box"]))
            print(f"{os.path.basename(pfad)}: {len(treffer)} Kandidaten gespeichert")
            continue
        ausgabe = frame.copy()
        zeichne(ausgabe, treffer, mit_tracking=False)
        kopfzeile(ausgabe, args.conf, ms, treffer, args.kacheln)
        text(ausgabe, detektor.zeit_text(), (10, 75))
        print(f"{os.path.basename(pfad)}: " + (", ".join(f"{t['kategorie']} ({t['klasse']} {t['conf']:.2f})"
                                                         for t in treffer) or "keine Treffer"))
        cv2.imwrite(os.path.join(ERGEBNIS_ORDNER, "ergebnis_waffen_" + os.path.basename(pfad)), ausgabe)
        if not args.ohne_anzeige:
            zeige("Waffenerkennung", ausgabe)
            if (cv2.waitKey(0 if len(pfade) == 1 else 1500) & 0xFF) in (ord("q"), 27):
                break
    print("Ergebnisse in:", ERGEBNIS_ORDNER)
    cv2.destroyAllWindows()


class NeuestesBild:
    """Liest die Kamera in einem eigenen Thread und gibt immer nur das NEUESTE Bild heraus.
    Ohne das stauen sich bei langsamer Erkennung alte Bilder im Kamerapuffer -> wachsende Verzögerung."""

    def __init__(self, cap):
        import threading
        self.cap, self.bild, self.nr, self.abgeholt = cap, None, 0, 0
        self.ok, self.bedingung = True, threading.Condition()
        threading.Thread(target=self._lesen, daemon=True).start()

    def _lesen(self):
        while self.ok:
            ok, bild = self.cap.read()
            with self.bedingung:
                if not ok:
                    self.ok = False
                else:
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


def kamera_oeffnen(args):
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.cam} nicht verfuegbar")
    breite, hoehe = (int(x) for x in args.cam_aufloesung.lower().split("x"))
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # nur MJPEG schafft volle Auflösung flüssig
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, breite)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hoehe)
    cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
    ok, bild = cap.read()
    if not ok:
        raise SystemExit(f"Kamera {args.cam} liefert kein Bild (Trigger-Modus aktiv? anderes Programm offen?)")
    print(f"Kamera {args.cam}: {bild.shape[1]}x{bild.shape[0]} (angefragt {breite}x{hoehe}, MJPEG)")
    return NeuestesBild(cap)


def strom(args, detektor):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"Video nicht lesbar: {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        name = os.path.splitext(os.path.basename(args.video))[0]
    else:
        cap = kamera_oeffnen(args)
        fps, name = 10.0, time.strftime("%Y%m%d_%H%M%S")
    jedes = max(args.jedes, 1) if args.video else 1
    os.makedirs(ERGEBNIS_ORDNER, exist_ok=True)
    schreiber, conf, conf_start = None, args.conf, time.perf_counter()
    tracker = ObjektTracker(min_conf=args.bestaetigung_conf)
    gelesen, analysiert, rechenzeit, pause = 0, 0, 0.0, False
    print("Tasten: q = Ende, Leertaste = Pause, s = Rohbild speichern, +/- = Konfidenz")
    while True:
        if not pause:
            ok, frame = cap.read()
            if not ok:
                break
            gelesen += 1
            if (gelesen - 1) % jedes:
                continue
            t0 = time.perf_counter()
            treffer = tracker.update(detektor.erkenne_alles(frame, conf, analysiert))
            ms = (time.perf_counter() - t0) * 1000
            rechenzeit += ms
            analysiert += 1
            sek = (gelesen - 1) / fps if args.video else time.perf_counter() - conf_start
            ausgabe = frame.copy()
            zeichne(ausgabe, treffer, mit_tracking=True)
            kopfzeile(ausgabe, conf, ms, treffer, args.kacheln)
            text(ausgabe, detektor.zeit_text(), (10, 75))
            if args.video:
                text(ausgabe, f"Video {sek:6.1f} s (Bild {gelesen})", (10, ausgabe.shape[0] - 15))
            # neu bestätigte Objekte melden (einmal je ID)
            for t in treffer:
                sp = tracker.spuren[t["id"]]
                if sp["bestaetigt"] and not sp["gemeldet"]:
                    sp["gemeldet"] = True
                    x, y = sp["pos"]
                    kat, kl = t["kategorie_mehrheit"], t["klasse_mehrheit"]
                    print(f"\n  -> ID {t['id']} BESTAETIGT: {kat} ({kl}), Konfidenz {np.mean(sp['confs']):.2f}, "
                          f"bei {sek:.1f} s, Bildposition ({x:.0f}, {y:.0f}) px")
            if schreiber is None:
                schreiber = cv2.VideoWriter(os.path.join(ERGEBNIS_ORDNER, f"ergebnis_waffen_{name}.mp4"),
                                            cv2.VideoWriter_fourcc(*"mp4v"), max(fps / jedes, 1.0),
                                            (ausgabe.shape[1], ausgabe.shape[0]))
            schreiber.write(ausgabe)
            print(f"\r  {analysiert} Bilder | {rechenzeit / analysiert:.0f} ms/Bild", end="", flush=True)
            if not args.ohne_anzeige:
                zeige("Waffenerkennung", ausgabe)
        if not args.ohne_anzeige:
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord(" "):
                pause = not pause
            elif k == ord("s") and not pause:
                pfad = os.path.join(AUFNAHME_ORDNER, time.strftime("%Y%m%d_%H%M%S") + ".jpg")
                cv2.imwrite(pfad, frame)
                print("\nGespeichert:", pfad)
            elif k in (ord("+"), ord("=")):
                conf = min(conf + 0.05, 0.95)
            elif k == ord("-"):
                conf = max(conf - 0.05, 0.05)
    cap.release()
    if schreiber is not None:
        schreiber.release()
    cv2.destroyAllWindows()
    print(f"\nFertig: {analysiert} Bilder.")
    print(detektor.zeit_bericht())
    print(f"Ergebnisvideo: {os.path.join(ERGEBNIS_ORDNER, f'ergebnis_waffen_{name}.mp4')}")


def main():
    args = parse_args()
    if args.markieren:
        markieren(args.markieren, args.beispiele or os.path.join(BASIS, "beispiele.txt"))
        return
    detektor = Waffendetektor(args)
    if args.bild or args.ordner:
        einzelbilder(args, detektor)
    else:
        strom(args, detektor)


if __name__ == "__main__":
    main()
