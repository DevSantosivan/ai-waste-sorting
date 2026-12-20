# Waste classifier image collections

The model scans only three categories: **metal, paper, plastic**. All other
materials were removed from training, so the app can no longer return glass,
organic, residual, e-waste or hazardous as a result. Local source counts are:

| Model class | Source images | Examples |
| --- | ---: | --- |
| Metal | 1,387 | cans, rebar/steel bar, yero/galvanized sheet, foil, pipes, scrap |
| Paper | 2,044 | newspaper, cardboard, office paper, magazines, envelopes, paper bags |
| Plastic | 1,501 | bottles, bags, cups, jars, crates, caps, spoons, toys |

The three classes total 4,932 images from RealWaste, TrashNet and licensed
Commons/Openverse photos. RealWaste contains messy in-situ photos; TrashNet adds
clean single-item shots from many angles; the extra photos cover item types
beyond bottles and cans. Training also applies random crop, flips, affine
rotation/shear, perspective, color and brightness shifts, and partial occlusion
so the model sees many more views of each item. No classifier can guarantee
every angle or item type, so add real photos of items that look alike to the
matching collection folder when a scan is wrong.

## Add labeled phone photos

Put photos in the matching folder. The training script creates these folders:

```text
ml/data/category-collection/
  metal/
  paper/
  plastic/
```

Use JPG, PNG, or WebP. Include different backgrounds, distances, lighting, and
examples of items that look alike. Keep one item in focus per photo. Avoid
copies, screenshots of the app, and near-identical frames from one video.

Aim for a few hundred varied real photos for any weak class. The training
script requires at least 10 images for a class to be included. Photos placed
in folders for other materials are ignored.

## Train and export

```powershell
ml\.venv-export\Scripts\python.exe ml\train_realwaste_categories.py --epochs 10
ml\.venv-export\Scripts\python.exe ml\export_onnx.py
```

Training evaluates held-out images and writes the active class list. By default
it reuses the previous checkpoint's backbone and keeps only the output rows for
metal, paper and plastic; use `--fresh` to start from ImageNet weights instead.
Export copies the ONNX model and class metadata into the Angular app's
`public/models` folder. Then build and deploy the PWA to update the offline model.

To reproduce the accuracy report (validation for selection, held-out test as
proof), run:

```powershell
ml\.venv-export\Scripts\python.exe ml\validate_model.py ml\models\waste-classifier-v6.onnx
```

Images in `ml/data` stay local and are not sent to a backend. Only the exported
ONNX model needs to be deployed with the app.
