# Historical Structure Image Classifier

## Project Overview

This project uses a Convolutional Neural Network (CNN) built with TensorFlow and Keras to classify images of historical architectural structures into 10 categories.

The model was trained on labeled images, validated during training, and evaluated on a separate unseen test dataset.

## Structure Categories

The model classifies the following categories:

- altar
- apse
- bell_tower
- column
- dome(inner)
- dome(outer)
- flying_buttress
- gargoyle
- stained_glass
- vault

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Pillow

## Model Architecture

The CNN contains:

- Conv2D layer with 32 filters
- MaxPooling2D
- Conv2D layer with 64 filters
- MaxPooling2D
- Conv2D layer with 128 filters
- MaxPooling2D
- Flatten layer
- Dense layer with 128 neurons
- Dropout layer with a rate of 0.5
- Softmax output layer for 10 classes

## Training

Images were resized to 128 × 128 pixels and normalized by dividing pixel values by 255.

The training dataset was split into:

- 80% training data
- 20% validation data

The model used:

- Adam optimizer
- Categorical crossentropy loss
- Accuracy metric

EarlyStopping was used to monitor validation loss and stop training when validation performance stopped improving.

## Results

The improved model achieved approximately:

- Test Accuracy: 67%
- Test Loss: approximately 1.0

The original model showed strong overfitting, with training accuracy approaching 99% while test accuracy remained around 64%.

Dropout and EarlyStopping reduced overfitting and improved test performance.

## Training Accuracy

The training and validation accuracy graph shows that training accuracy continued to improve while validation accuracy began to level off.

## Training Loss

The training and validation loss graph shows validation loss reaching its lowest point before beginning to increase, indicating the beginning of overfitting.

## Model Improvements

To improve generalization, the following techniques were added:

- Dropout regularization
- EarlyStopping
- Restoration of the best validation weights

These changes improved test performance and reduced overfitting.

## Saved Model

The trained model is saved as:

```text
structure_classifier.keras