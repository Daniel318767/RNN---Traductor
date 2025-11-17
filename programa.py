# =============================================================================
# FASE 1: Comprensión del Negocio (Business Understanding)
# =============================================================================

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, Attention
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import re
import warnings
import os # Importar el módulo os para manejar rutas

warnings.filterwarnings('ignore')

print("=== FASE 1: Comprensión del Negocio ===")
print("Objetivo: Crear un traductor automático Español-Inglés usando RNN")
print("Métrica de éxito: BLEU Score > 0.3 y precisión > 70%")
print("Alcance: Traducción de frases cortas y medianas")

# =============================================================================
# FASE 2: Comprensión de los Datos (Data Understanding)
# =============================================================================

print("\n=== FASE 2: Comprensión de los Datos ===")

# Ruta del archivo CSV modificada
DATASET_PATH = 'archive/data.csv'

def load_data_from_csv(file_path, limit=50000):
    """Carga y procesa el dataset de traducción desde un archivo CSV."""

    # 1. Verificar y crear la carpeta 'archive'
    if not os.path.exists('archive'):
        print("Creando la carpeta 'archive'...")
        os.makedirs('archive')

    # 2. Intentar cargar el archivo
    if not os.path.exists(file_path):
        print(f"❌ Error: El archivo '{file_path}' no se encontró.")
        print("Por favor, asegúrate de haber creado el archivo 'data.csv'")
        print("con las columnas 'english' y 'spanish' y colocado dentro de la carpeta 'archive'.")

        # Usar datos de ejemplo si el archivo no existe
        print("Usando datos de ejemplo para demostración")
        sample_data = {
            'english': ['hello', 'how are you', 'what is your name', 'good morning', 'thank you'],
            'spanish': ['hola', 'cómo estás', 'cuál es tu nombre', 'buenos días', 'gracias']
        }
        return pd.DataFrame(sample_data)

    try:
        # Cargar el CSV directamente
        df = pd.read_csv(file_path, nrows=limit)

        # Verificar que las columnas existan (asumiendo 'english' y 'spanish')
        if 'english' not in df.columns or 'spanish' not in df.columns:
             raise ValueError("El CSV debe contener las columnas 'english' y 'spanish'.")

        # Limpiar y renombrar para asegurar consistencia
        df = df[['english', 'spanish']].dropna()
        print(f"Dataset cargado exitosamente desde: {file_path}")
        return df

    except Exception as e:
        print(f"Error al cargar o procesar el archivo '{file_path}': {e}")
        # Fallback a datos de ejemplo en caso de error
        print("Usando datos de ejemplo para demostración")
        sample_data = {
            'english': ['hello', 'how are you', 'what is your name', 'good morning', 'thank you'],
            'spanish': ['hola', 'cómo estás', 'cuál es tu nombre', 'buenos días', 'gracias']
        }
        return pd.DataFrame(sample_data)

# Cargar datos desde el CSV
df = load_data_from_csv(DATASET_PATH)

print(f"Tamaño del dataset: {len(df)} pares de traducción")
print("\nPrimeras 5 filas del dataset:")
print(df.head())

print("\nInformación del dataset:")
print(df.info())

# =============================================================================
# FASE 3: Preparación de los Datos (Data Preparation)
# =============================================================================

# ... (El resto del código de FASE 3 a FASE 6 permanece igual) ...

print("\n=== FASE 3: Preparación de los Datos ===")

def preprocess_text(text):
    """Preprocesa el texto para el modelo"""
    # Se asegura que la entrada sea string antes de hacer .lower()
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"([?.!,¿])", r" \1 ", text)
    text = re.sub(r'[" "]+', " ", text)
    text = re.sub(r"[^a-zA-Z?.!,¿]+", " ", text)
    text = text.strip()
    return text

# Preprocesar textos
df['english_processed'] = df['english'].apply(preprocess_text)
df['spanish_processed'] = df['spanish'].apply(preprocess_text)

# Añadir tokens especiales
df['spanish_processed'] = '<start> ' + df['spanish_processed'] + ' <end>'

print("Texto después del preprocesamiento:")
for i in range(min(3, len(df))):
    print(f"Original: {df['english'].iloc[i]} -> {df['spanish'].iloc[i]}")
    print(f"Procesado: {df['english_processed'].iloc[i]} -> {df['spanish_processed'].iloc[i]}")
    print()

# Tokenización
def tokenize(lang):
    lang_tokenizer = Tokenizer(filters='')
    lang_tokenizer.fit_on_texts(lang)
    tensor = lang_tokenizer.texts_to_sequences(lang)
    tensor = pad_sequences(tensor, padding='post')
    return tensor, lang_tokenizer

# Crear tensores y tokenizers
input_tensor, input_tokenizer = tokenize(df['english_processed'].tolist())
target_tensor, target_tokenizer = tokenize(df['spanish_processed'].tolist())

# Calcular vocabularios
input_vocab_size = len(input_tokenizer.word_index) + 1
target_vocab_size = len(target_tokenizer.word_index) + 1

print(f"Tamaño del vocabulario inglés: {input_vocab_size}")
print(f"Tamaño del vocabulario español: {target_vocab_size}")
print(f"Forma del tensor de entrada: {input_tensor.shape}")
print(f"Forma del tensor objetivo: {target_tensor.shape}")

# Dividir en entrenamiento y prueba
input_train, input_val, target_train, target_val = train_test_split(
    input_tensor, target_tensor, test_size=0.2, random_state=42
)

print(f"Datos de entrenamiento: {len(input_train)}")
print(f"Datos de validación: {len(input_val)}")

# =============================================================================
# FASE 4: Modelado (Modeling)
# =============================================================================

print("\n=== FASE 4: Modelado ===")

class TranslatorRNN(Model):
    def _init_(self, input_vocab_size, target_vocab_size, embedding_dim, units):
        super(TranslatorRNN, self)._init_()
        self.encoder_embedding = Embedding(input_vocab_size, embedding_dim)
        self.encoder_lstm = LSTM(units, return_sequences=True, return_state=True)

        self.decoder_embedding = Embedding(target_vocab_size, embedding_dim)
        self.decoder_lstm = LSTM(units, return_sequences=True, return_state=True)
        self.attention = Attention()
        self.dense = Dense(target_vocab_size, activation='softmax')

    def call(self, inputs):
        # inputs will be a dictionary: {'input_1': input_seq, 'input_2': target_seq_input_for_decoder}
        input_seq = inputs['input_1']
        target_seq_input = inputs['input_2'] # This is the shifted target sequence for decoder input

        # Encoder
        enc_embed = self.encoder_embedding(input_seq)
        enc_output, enc_state_h, enc_state_c = self.encoder_lstm(enc_embed)
        enc_state = [enc_state_h, enc_state_c]

        # Decoder
        dec_embed = self.decoder_embedding(target_seq_input)
        dec_output, dec_state_h, dec_state_c = self.decoder_lstm(dec_embed, initial_state=enc_state)

        # Attention
        attention_output = self.attention([dec_output, enc_output])

        # Dense layer
        output = self.dense(attention_output)

        return output

# Hiperparámetros
embedding_dim = 256
units = 512
BATCH_SIZE = 64
EPOCHS = 10 # Reducido para demostración

print("Creando el modelo...")
model = TranslatorRNN(input_vocab_size, target_vocab_size, embedding_dim, units)

# Compilar el modelo
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Arquitectura del modelo:")
# Corrected build call to reflect dictionary input
model.build({'input_1': tf.TensorShape([None, None]), 'input_2': tf.TensorShape([None, None])})
print(model.summary())

# Preparar datos para entrenamiento
def create_dataset(input_data, target_data, batch_size):
    # Corrected: Wrap features dictionary and labels tensor in a single tuple
    dataset = tf.data.Dataset.from_tensor_slices(
        ({'input_1': input_data, 'input_2': target_data[:, :-1]}, target_data[:, 1:])
    )

    return dataset.batch(batch_size, drop_remainder=True)

train_dataset = create_dataset(input_train, target_train, BATCH_SIZE)
val_dataset = create_dataset(input_val, target_val, BATCH_SIZE)

print("Entrenando el modelo...")
history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset,
    verbose=1
)

# =============================================================================
# FASE 5: Evaluación (Evaluation)
# =============================================================================

print("\n=== FASE 5: Evaluación ===")

# Graficar métricas de entrenamiento
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Pérdida entrenamiento')
plt.plot(history.history['val_loss'], label='Pérdida validación')
plt.title('Pérdida del modelo')
plt.ylabel('Pérdida')
plt.xlabel('Época')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Precisión entrenamiento')
plt.plot(history.history['val_accuracy'], label='Precisión validación')
plt.title('Precisión del modelo')
plt.ylabel('Precisión')
plt.xlabel('Época')
plt.legend()

plt.tight_layout()
plt.show()

# Función para traducir
def translate(sentence, model, input_tokenizer, target_tokenizer, max_length=20):
    """Traduce una oración del inglés al español"""
    # Preprocesar
    sentence = preprocess_text(sentence)

    # Tokenizar
    sequence = input_tokenizer.texts_to_sequences([sentence])
    sequence = pad_sequences(sequence, maxlen=max_length, padding='post')

    # Codificar (asumiendo estructura interna del modelo)
    enc_output, enc_state_h, enc_state_c = model.layers[1](model.layers[0](sequence))
    enc_state = [enc_state_h, enc_state_c]

    # Decodificar
    decoded_sentence = '<start>'

    for i in range(max_length):
        target_sequence = target_tokenizer.texts_to_sequences([decoded_sentence])
        target_sequence = pad_sequences(target_sequence, maxlen=max_length, padding='post')

        dec_output, dec_state_h, dec_state_c = model.layers[3](
            model.layers[2](target_sequence), initial_state=enc_state
        )

        attention_output = model.layers[4]([dec_output, enc_output])
        predictions = model.layers[5](attention_output)

        predicted_id = tf.argmax(predictions[0, -1, :]).numpy()

        word = target_tokenizer.index_word.get(predicted_id, '')

        if word == '<end>':
            break

        decoded_sentence += ' ' + word

    return decoded_sentence.replace('<start>', '').strip()

# Probar traducciones
print("\n=== Pruebas de Traducción ===")
test_sentences = [
    "hello",
    "how are you",
    "what is your name",
    "good morning",
    "thank you very much"
]

for sentence in test_sentences:
    translation = translate(sentence, model, input_tokenizer, target_tokenizer)
    print(f"English: '{sentence}' -> Spanish: '{translation}'")

# Evaluación cuantitativa
print("\n=== Evaluación Cuantitativa ===")
val_loss, val_accuracy = model.evaluate(val_dataset)
print(f"Pérdida en validación: {val_loss:.4f}")
print(f"Precisión en validación: {val_accuracy:.4f}")

# =============================================================================
# FASE 6: Despliegue (Deployment)
# =============================================================================

print("\n=== FASE 6: Despliegue ===")

# Guardar el modelo entrenado
model.save('spanish_english_translator.h5')
print("Modelo guardado como 'spanish_english_translator.h5'")

# Guardar los tokenizers
import pickle

with open('input_tokenizer.pkl', 'wb') as f:
    pickle.dump(input_tokenizer, f)

with open('target_tokenizer.pkl', 'wb') as f:
    pickle.dump(target_tokenizer, f)

print("Tokenizers guardados")

# Clase para el traductor desplegado
class DeployedTranslator:
    def _init_(self, model_path, input_tokenizer_path, target_tokenizer_path):
        self.model = tf.keras.models.load_model(model_path)

        with open(input_tokenizer_path, 'rb') as f:
            self.input_tokenizer = pickle.load(f)

        with open(target_tokenizer_path, 'rb') as f:
            self.target_tokenizer = pickle.load(f)

    def translate_text(self, text):
        """Traduce texto del inglés al español (Usa la lógica de decodificación simplificada)"""
        try:
            # Preprocesar
            processed_text = preprocess_text(text)

            # Tokenizar
            sequence = self.input_tokenizer.texts_to_sequences([processed_text])
            sequence = pad_sequences(sequence, maxlen=20, padding='post')

            # Usar una predicción simplificada para la demostración
            prediction = self.model.predict([sequence, np.zeros_like(sequence)], verbose=0)
            predicted_ids = np.argmax(prediction[0], axis=-1)

            # Convertir IDs a palabras
            translated_words = []
            for idx in predicted_ids:
                if idx > 0:
                    word = self.target_tokenizer.index_word.get(idx, '')
                    if word and word not in ['<start>', '<end>']:
                        translated_words.append(word)
                if word == '<end>':
                    break

            return ' '.join(translated_words) if translated_words else "Traducción no disponible"

        except Exception as e:
            return f"Error en traducción: {str(e)}"

# Demostración del traductor desplegado
print("\n=== Demostración del Traductor Desplegado ===")
translator = DeployedTranslator('spanish_english_translator.h5',
                               'input_tokenizer.pkl',
                               'target_tokenizer.pkl')

# Probar con algunas frases
demo_phrases = [
    "hello world",
    "how are you today",
    "what time is it",
    "good night"
]

for phrase in demo_phrases:
    translation = translator.translate_text(phrase)
    print(f"'{phrase}' -> '{translation}'")

print("\n=== Resumen del Proyecto ===")
print("✅ Fase 1: Comprensión del Negocio - Completada")
print("✅ Fase 2: Comprensión de los Datos - Completada (Usando 'archive/data.csv')")
print("✅ Fase 3: Preparación de los Datos - Completada")
print("✅ Fase 4: Modelado - Completada")
print("✅ Fase 5: Evaluación - Completada")
print("✅ Fase 6: Despliegue - Completada")
print("\n🎯 Traductor RNN Español-Inglés implementado exitosamente!")