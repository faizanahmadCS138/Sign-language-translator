"""
Model training for the sign language app.

This script trains two complementary models:
- A CNN on the Kaggle ASL alphabet image dataset.
- A landmark classifier on the collected CSV data.
"""

from collections import Counter
from pathlib import Path

import joblib
import kagglehub
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils import get_feature_names

MODEL_DIR = Path('model')
IMAGE_MODEL_FILE = MODEL_DIR / 'sign_model.h5'
IMAGE_ENCODER_FILE = MODEL_DIR / 'label_encoder.pkl'
LANDMARK_MODEL_FILE = MODEL_DIR / 'landmark_knn.joblib'
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 25


def resolve_image_dataset_dir() -> str:
    """Find the local ASL alphabet image directory or download it."""
    for candidate in [
        Path('asl_alphabet_train') / 'asl_alphabet_train',
        Path('asl_alphabet_train'),
    ]:
        if candidate.exists() and any(candidate.iterdir()):
            print(f"Found local training directory: {candidate}")
            return str(candidate.resolve())

    print('Local dataset not found. Downloading dataset from Kaggle...')
    path = kagglehub.dataset_download('grassknoted/asl-alphabet')
    downloaded_root = Path(path)

    for candidate in [
        downloaded_root / 'asl_alphabet_train' / 'asl_alphabet_train',
        downloaded_root / 'asl_alphabet_train',
        downloaded_root,
    ]:
        if candidate.exists():
            return str(candidate.resolve())

    raise FileNotFoundError('Could not locate the ASL alphabet dataset directory')


def train_image_model() -> bool:
    """Train the CNN used for the image-based fallback path."""
    print('\n[1/3] Loading ASL alphabet images...')
    train_dir = resolve_image_dataset_dir()
    print(f'Dataset path: {train_dir}')

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset='training',
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset='validation',
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        color_mode='grayscale',
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f'Classes found ({num_classes}): {class_names}')

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(class_names, IMAGE_ENCODER_FILE)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    data_augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomTranslation(0.06, 0.06),
        layers.RandomContrast(0.10),
    ], name='augment')

    print('\n[2/3] Building CNN...')
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1))
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = data_augmentation(x)

    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )

    print('\n[3/3] Training CNN...')
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    best_val_acc = max(history.history.get('val_accuracy', [0.0]))
    print(f'Best validation accuracy: {best_val_acc:.4f}')

    model.save(IMAGE_MODEL_FILE)
    print(f'Image model saved to {IMAGE_MODEL_FILE}')
    print(f'Image labels saved to {IMAGE_ENCODER_FILE}')
    return True


def load_landmark_csvs() -> pd.DataFrame:
    """Load and merge all available landmark CSV files."""
    csv_paths = [
        Path('data') / 'sign_data.csv',
        Path('data') / 'sign_data_original.csv',
    ]

    frames = []
    for csv_path in csv_paths:
        if csv_path.exists():
            frame = pd.read_csv(csv_path)
            frames.append(frame)
            print(f'Loaded {len(frame)} rows from {csv_path}')

    if not frames:
        raise FileNotFoundError('No landmark CSV files were found in data/')

    data = pd.concat(frames, ignore_index=True)
    data = data.dropna().drop_duplicates().reset_index(drop=True)

    expected_columns = get_feature_names() + ['label']
    missing_columns = [column for column in expected_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f'CSV is missing required columns: {missing_columns[:5]}')

    return data[expected_columns]


def train_landmark_model() -> bool:
    """Train a landmark classifier from the collected CSV data."""
    print('\n[Landmarks] Loading collected CSV data...')
    data = load_landmark_csvs()

    feature_columns = get_feature_names()
    x = data[feature_columns].astype(float)
    y = data['label'].astype(str)

    class_names = sorted(y.unique().tolist())
    print(f'Landmark classes found ({len(class_names)}): {class_names}')
    print('Sample balance:', Counter(y).most_common(10))

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=3, weights='distance')),
    ])
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Landmark model accuracy: {accuracy:.4f}')

    joblib.dump({'model': model, 'class_names': class_names}, LANDMARK_MODEL_FILE)
    print(f'Landmark model saved to {LANDMARK_MODEL_FILE}')
    return True


def main():
    print('\n' + '=' * 60)
    print('  SIGN LANGUAGE MODEL TRAINING')
    print('=' * 60)

    image_trained = False
    landmark_trained = False

    try:
        image_trained = train_image_model()
    except Exception as exc:
        print(f'[ERROR] Image model training failed: {exc}')

    try:
        landmark_trained = train_landmark_model()
    except Exception as exc:
        print(f'[ERROR] Landmark model training failed: {exc}')

    print('\n' + '=' * 60)
    print('  Training complete')
    print(f"  Image model:   {'ready' if image_trained else 'failed'}")
    print(f"  Landmark model: {'ready' if landmark_trained else 'failed'}")
    print("  Run 'python app.py' to start the web app.")
    print('=' * 60 + '\n')


if __name__ == '__main__':
    main()
