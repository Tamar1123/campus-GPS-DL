# campus-GPS-DL
Introduction to Deep Learning final project

## TODO
1. Basic infrastructure
  1. ~700 images for input
    - Take pictures under the buildings where there is a problematic GPS signal and add coordinates artificially afterwards
  2. Create a database
  3. Translate the images to vectors and add to database
    - Need to make sure we can know to process angled pictures
  4. Add an output processing (report)
    - Calculate loss
    - Calculate the success rate
2. We want to build and choose a categorization model
3. Create a regression model to calculate the coordinates 
Ideas so far for classification
  1. Split the area to smaller subareas and classify each
  2. Take known points (could be from the data), and create triangular spaces between them for the classification
