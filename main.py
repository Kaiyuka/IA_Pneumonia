import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Configurações
IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# Dataset de treino
train_dataset = tf.keras.utils.image_dataset_from_directory(
    "chest_xray/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale"
)

# Dataset de teste
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "chest_xray/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    shuffle=False
)

# Data Augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
])

# Modelo CNN
model = tf.keras.Sequential([
    tf.keras.Input(shape=(150, 150, 1)),

    tf.keras.layers.Rescaling(1./255),

    data_augmentation,

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compilação
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Treinamento
history = model.fit(
    train_dataset,
    epochs=8,
    validation_data=test_dataset
)

# ===== GRÁFICO DE ACURÁCIA =====
plt.figure(figsize=(10, 5))

plt.plot(history.history['accuracy'], label='Treino')
plt.plot(history.history['val_accuracy'], label='Teste')

plt.title('Acurácia por Época')
plt.xlabel('Época')
plt.ylabel('Acurácia')
plt.legend()

plt.show()

# ===== GRÁFICO DE LOSS =====
plt.figure(figsize=(10, 5))

plt.plot(history.history['loss'], label='Treino')
plt.plot(history.history['val_loss'], label='Teste')

plt.title('Loss por Época')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()

plt.show()

# Avaliação
loss, acc = model.evaluate(test_dataset)

print("\n==============================")
print(f"Acurácia final: {acc:.4f}")
print("==============================")

# Previsões
y_true = []
y_pred = []

for imagens, rotulos in test_dataset:
    previsoes = model.predict(imagens, verbose=0)

    previsoes = (previsoes > 0.5).astype(int)

    y_true.extend(rotulos.numpy())
    y_pred.extend(previsoes.flatten())

# Matriz de Confusão
print("\n=== MATRIZ DE CONFUSÃO ===")
print(confusion_matrix(y_true, y_pred))

# Relatório de Classificação
print("\n=== RELATÓRIO DE CLASSIFICAÇÃO ===")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["NORMAL", "PNEUMONIA"]
    )
)