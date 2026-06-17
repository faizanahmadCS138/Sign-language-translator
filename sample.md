# Kaggle ASL Alphabet Integration Walkthrough

I have updated your application to use the `grassknoted/asl-alphabet` dataset from Kaggle, which **includes all 26 letters** (including J and Z) as static representations.

Here are the major changes that were implemented:

## 1. CNN Architecture
Because the Kaggle dataset provides raw images instead of MediaPipe landmarks, your app now uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras.
- `train_model.py` was rewritten to download the ASL alphabet dataset automatically, load the images, and train a CNN.
- The trained model is now saved as a `.h5` file.

## 2. Image Cropping Pipeline
To use the CNN in the live webcam app (`app.py`), we updated the prediction pipeline:
- **Before:** The app fed MediaPipe's 63 landmark coordinates directly into the Random Forest.
- **Now:** The app still uses MediaPipe, but *only to locate the hand*. It calculates a bounding box around the hand, crops the hand from the video frame, resizes it to 64x64 grayscale, and passes that image to the CNN for prediction.

## Next Steps

A background task is currently running to install `tensorflow` and `kagglehub` to your environment.

Once it completes (or if you prefer to run it manually), follow these steps to test the new model:

1. **Train the Model:**
   ```bash
   python train_model.py
   ```
   > [!NOTE]
   > This will download the dataset (~1GB) and train the CNN for 5 epochs. It may take 5-15 minutes depending on your computer.

2. **Run the App:**
   ```bash
   python app.py
   ```
   Hold your hand up to the webcam and try out the signs!
