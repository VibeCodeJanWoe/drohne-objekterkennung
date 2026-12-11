# Drohnen Challenge Brunswick – Objekterkennung

Erkennung aus Drohnensicht für Flugaufgabe 1 und die Personensuche:

- **Waffen** (Pistole, Messer, Schläger, Gewehr) und **Fahrzeuge** – zweistufig: YOLOE findet Kandidaten, ein eigener Klassifikator entscheidet
- **Personen nach Beschreibung** (Farbe von Kopf, Jacke, Hose, Schuhe, Rucksack) – YOLO + SegFormer + SigLIP

## Inhalt

| Datei | Zweck |
|---|---|
| `waffen_erkennung.py` | Waffen- und Fahrzeugerkennung auf Bild, Ordner, Video oder Kamera |
| `waffen_klassifikator.pt` | Stufe 2 der Waffenerkennung (YOLO26s-cls, trainiert auf synthetischen Luftbildern) |
| `personen_suche_clip.py` | Personensuche nach Kleidungsfarben |

Alle Skripte erklären ihre Optionen im Dateikopf und mit `python <skript> -h`.

## Einrichten

```bash
git clone <URL dieses Repos>
cd drohne-objekterkennung
python -m pip install -r requirements.txt
```

- **NVIDIA-GPU:** PyTorch mit CUDA installieren (Befehl von pytorch.org), sonst läuft alles auf dem Prozessor und ist langsam.
- **Windows mit Device Guard:** `python -m pip ...` statt `pip ...` verwenden.
- **Modelle** werden beim ersten Start automatisch heruntergeladen (Ultralytics: `yoloe-26l-seg.pt`, `yoloe-26s-seg.pt`, `yolo26m.pt`; Hugging Face: SegFormer `mattmdjaga/segformer_b2_clothes`, SigLIP `google/siglip-base-patch16-224`).
- **Nicht im Repo** (zu groß, bei Bedarf separat weitergeben): `waffen_yoloe_voll.pt` (nachtrainiertes YOLOE, ~300 MB, nutzbar mit `--eigenes-modell`).

## Schnellstart

```bash
# Waffen – Laptop ohne NVIDIA (OpenVINO) bzw. PC mit NVIDIA (TensorRT)
python waffen_erkennung.py --video flug.mp4 --openvino --ohne-fahrzeuge --jedes 10
python waffen_erkennung.py --video flug.mp4 --tensorrt
python waffen_erkennung.py --bild bild.jpg

# Personensuche
python personen_suche_clip.py --kopf weiss --jacke blau --video flug.mp4 --dauer 60 --debug
python personen_suche_clip.py --jacke rot --cam 0          # Live-Kamera
```

Ergebnisse (Bilder/Videos mit eingezeichneten Treffern) landen in `aufnahmen/ergebnisse/`.

## Stand und bekannte Grenzen

- Waffen-Klassifikator: trainiert auf synthetischen Bildern (Waffen-Produktfotos auf Luftbild-Untergründen).
- Waffenerkennung arbeitet intern mit 1280 px (kleine Messer); auf dem Prozessor ohne OpenVINO mehrere Sekunden pro Bild.
- Personensuche: Kopf und Jacke müssen erkannt werden; am Bildrand abgeschnittene Personen werden nicht gewertet.
- Kamera-Standard 1920×1080 = Auflösung der Kamerakalibrierung (DECXIN AR0234).

## Quellen und Lizenzen

- Trainingsbilder des Klassifikators: Waffenfotos aus [OD-WeaponDetection](https://github.com/ari-dasci/OD-WeaponDetection) (Univ. Granada, CC BY 4.0).
- Ultralytics YOLO/YOLOE: AGPL-3.0. SegFormer- und SigLIP-Gewichte: Lizenzen der jeweiligen Hugging-Face-Seiten.
