# Waste classifier image collections

The current model uses six classes from the RealWaste photo collection. The local source counts are:

| Model class | Source images | Source classes combined |
| --- | ---: | --- |
| Glass | 420 | Glass |
| Metal | 790 | Metal |
| Organic | 847 | Food Organics, Vegetation |
| Paper | 961 | Paper, Cardboard |
| Plastic | 921 | Plastic |
| Residual | 813 | Miscellaneous Trash, Textile Trash |
| E-waste | 0 | No source collection yet |
| Hazardous | 0 | No source collection yet |

The six existing classes total 4,752 images. After fine-tuning, the held-out test accuracy is 88.78%, so individual live scans can still be wrong. The RealWaste photos also differ from phone camera photos and local packaging. The clear water bottle in the user's report belongs in the plastic collection; add its original camera photo there, plus glass-bottle examples to the glass folder, so training sees those confusing cases.

## Add labeled phone photos

Put photos in the matching folder. The training script creates all eight folders when it runs.

```text
ml/data/category-collection/
  plastic/
  paper/
  metal/
  glass/
  organic/
  residual/
  ewaste/
  hazardous/
```

Use JPG, PNG, or WebP. Include different backgrounds, distances, lighting, and examples of items that look alike. Keep one item in focus per photo. Avoid copies, screenshots of the app, and near-identical frames from one video. Label by the disposal category you want the app to recommend: watches, phones, and batteries belong in E-waste, even when their cases contain metal or plastic.

Aim for a few hundred varied real photos for each newly added or weak class. A small collection can be included for experimentation, but it cannot guarantee reliable predictions. The training script requires at least 10 images for any class it includes and leaves empty classes out of the model.

## Train and export

```powershell
ml\.venv-export\Scripts\python.exe ml\train_realwaste_categories.py --epochs 10
ml\.venv-export\Scripts\python.exe ml\export_onnx.py
```

Training evaluates held-out images and writes the active class list. Export copies the ONNX model and class metadata into the Angular app's `public/models` folder. Then build and deploy the PWA to update the offline model on phones.

Images in `ml/data` stay local and are not sent to a backend. Only the exported ONNX model needs to be deployed with the app.
