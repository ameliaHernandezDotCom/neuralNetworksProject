import os 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

if os.path.isfile("emotion_cnn_sparse_model.h5") == False:

    TRAIN_DIR = '/Users/maxhernandez/Downloads/images/images/train'

    emotion_classes = [d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))]

    # Data Preparation and Augmentation
    train_datagen = ImageDataGenerator(
        rescale = 1./255,
        rotation_range=15,
        #shear_range=0.0,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale = 1./255)

    # Data Generators 
    train_generator = train_datagen.flow_from_directory(
        '/Users/maxhernandez/Downloads/images/images/train',
        target_size = (48, 48),
        color_mode = 'grayscale',    batch_size = 32,
        shuffle=True,
        classes=emotion_classes,
        class_mode= 'sparse'
    )

    val_generator = val_datagen.flow_from_directory(
        '/Users/maxhernandez/Downloads/images/images/validation',
        target_size = (48, 48),
        color_mode = 'grayscale',
        batch_size = 32,
        shuffle=False,
        classes=emotion_classes,
        class_mode= 'sparse'
    )

    class_names = list(train_generator.class_indices.keys())
    NUM_CLASSES = train_generator.num_classes

    # Model Building
    model = Sequential([
        
        Conv2D(32, kernel_size= (3,3), activation='relu', input_shape = (48, 48, 1)),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(64, kernel_size= (3,3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(128, kernel_size= (3,3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),

        # Dense Layers
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax") 
    ])

    # Compile
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    model.summary()

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=3
    )

    model.save("emotion_cnn_sparse_model.h5")
    print("✅ CNN sparse model saved successfully!")

# WEBCAM CODE — CUSTOM CNN (GRAYSCALE, SPARSE)
if os.path.isfile("emotion_cnn_sparse_model.h5") == True:
    import cv2
    import numpy as np
    import tensorflow as tf

    # ==========================
    # Load Haar Cascade
    # ==========================
    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    # ==========================
    # Load Trained CNN Model
    # ==========================
    IMG_SIZE = 48   # must match training
    MODEL_PATH = "emotion_cnn_sparse_model.h5"

    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Grayscale CNN emotion model loaded")

    # ==========================
    # Class Names (MUST match training order)
    # ==========================
    class_names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

    # ==========================
    # Start Webcam
    # ==========================
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert full frame to grayscale (for face detection + model)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces on grayscale frame
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:

            # --------------------
            # Crop face (grayscale)
            # --------------------
            face_gray = gray[y:y+h, x:x+w]

            if face_gray.size == 0:
                continue

            # --------------------
            # Preprocess for CNN
            # --------------------
            face_gray = cv2.resize(face_gray, (IMG_SIZE, IMG_SIZE))

            # Normalize
            face_array = face_gray.astype("float32") / 255.0

            # Add channel dimension -> (H, W, 1)
            face_array = np.expand_dims(face_array, axis=-1)

            # Add batch dimension -> (1, H, W, 1)
            face_array = np.expand_dims(face_array, axis=0)

            # --------------------
            # Predict Emotion
            # --------------------
            preds = model.predict(face_array, verbose=0)[0]
            pred_index = np.argmax(preds)
            confidence = preds[pred_index] * 100
            label = class_names[pred_index]

            text = f"{label} ({confidence:.2f}%)"

            # --------------------
            # Draw Results
            # --------------------
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow("Emotion Detection (CNN Grayscale)", frame)

        # ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()