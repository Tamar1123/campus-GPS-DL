# campus-GPS-DL

## Project roadmap

### 1. Data collection and infrastructure

- [ ] Collect approximately 700 photos, including views of the same location from different angles.

- [ ] including pictures with varying amounts of disturbances (people, etc..)

- [ ] Create a database to store the photos and their coordinates.

- [ ] Convert each photo into a feature vector and store it alongside the corresponding photo.

- [ ] Generate an evaluation report showing model loss, distance error in meters, and the percentage of predictions within a chosen distance of the true location.

### 2. Triangle classification

- [ ] Select reference points with known coordinates, potentially from the training data.

- [ ] Connect the reference points to form triangular regions and assign each triangle a class label.

- [ ] Use each photo's coordinates to determine its triangle label.

### 3. Coordinate regression

- [ ] Train a regression model to estimate the camera's coordinates from the photo's feature vector and its triangle label.

- [ ] Evaluate the full pipeline on held-out photos using the classifier's predicted triangle.

- [ ] Compare localization errors across camera angles to see how viewpoint affects accuracy.

## Code: from photos to `predict_gps`

Everything around the model is ready. The model itself is still open: no network, input size, loss, region type
(triangles, nearest pin, ...) or augmentation has been chosen. The only model for now is `center`, which always answers
the center of the training photos. Every real model must beat it.

**Never commit photos.** This repo is public, and sharing images with other teams is forbidden. Photos stay on Drive,
and `.gitignore` blocks image files, `data/` and `runs/`.

### Setup

```
git clone https://github.com/Tamar1123/campus-GPS-DL
cd campus-GPS-DL
pip install -r requirements.txt
```

### 1. Build the dataset

Download the session folders from the `raw photos` folder on Drive, then:

```
python scripts/build_dataset.py --raw "path/to/raw photos" --map
```

- `sessions.csv` decides the split of every session. A new session needs its folder, one new line there, and a rebuild.
  Every session listed there must be in the folder, except `train_optional` ones, which are skipped with a note.
- Splits: `train`, `val`, `test`, `train_optional` (off by default), `passage` (never for training or model choice).
- If your folders are organized differently, see `local_paths.example.yaml`.
- `--official` also copies the full-size originals, which gives the dataset format of the course
  (`data/dataset_root/images` + `gt.csv`, without the passage photos).

### 2. Train and compare

```
python scripts/train.py configs/center.yaml
python scripts/train.py configs/my_model.yaml --tiny 10      # bug check: a network should memorize 10 photos
python scripts/train.py --resume runs/<run>                  # continue a run that was cut off
python scripts/compare_runs.py                               # all runs in one table
```

For the bug check, set `epochs` and `patience` high (about 150): 10 photos give only one or two learning steps per epoch.

Each run gets its own folder in `runs/`: settings, history, scores, predictions, a map, the worst photos and the model.
The best epoch is the one with the lowest median validation error in meters.

### 3. Final test, once

```
python scripts/evaluate.py --run runs/<run> --split test --final-test --who <name>
```

The test set is locked without `--final-test`, and every opening is written to `test_set_log.csv` (commit that file).

### 4. Use a model in `predict_gps`

```
python scripts/use_model.py runs/<run>
```

This copies the model to `weights/`. Then:

```python
from predict_gps import predict_gps
predict_gps(image)   # RGB uint8 array (H, W, 3) -> np.array([latitude, longitude], dtype=np.float32)
```

### Adding a model

Create a file in `campus_gps/models/`, import it at the bottom of `campus_gps/models/__init__.py`, and write a config.

- **Any kind of model** inherits from `LocationModel` and writes `fit`, `predict`, `save` and `load`.
  `predict` returns `[east, north]` in meters.
- **A neural network** inherits from `NeuralModel`, which already uses the shared `Trainer`. It must have `build_network`
  and `compute_loss`. If it does not output a location directly (for example, it chooses a region), it also has
  `prepare` (make the labels) and `to_location` (turn the output into a location).

- **Several networks** (for example a region classifier, then a location network): inherit from `LocationModel` and call
  `Trainer` once per network, each with its own sub-folder.
- **Another preprocessing method** (crop, tiles, ...): inherit from `Preprocessor` in `campus_gps/preprocessing.py`,
  register it, and name it in the config under `input: method`.

`tests/toy_models.py` has a small example of each. A neural config looks like this
(the `...` values are decisions we have not made):

```yaml
name: my_model
seed: 0
model: {type: my_model, ...}      # anything else here is read by your model, such as its loss
input: {method: pad, height: ..., width: ..., multiple_of: ..., mean: [...], std: [...]}
training: {optimizer: ..., lr: ..., batch_size: ..., epochs: ..., patience: ...}
augmentation: []                  # off by default; add new ones in campus_gps/preprocessing.py
```

### Tests

```
python -m pytest
```
