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
