# CycleGAN — Traducción de Dominio de Edificios

Proyecto de Redes generativas antagónicas. Utiliza la arquitectura CycleGAN en PyTorch para realizar traducción de imagen a imagen sin pares alineados, transformando edificios en buen estado (Dominio A) en edificios deteriorados o envejecidos (Dominio B), y viceversa.

El proyecto está dividido en dos capas independientes: un backend en PyTorch que maneja el preprocesamiento, entrenamiento e inferencia, y un frontend en Gradio que permite cargar una imagen y ver el resultado lado a lado con la original.

---

## Tabla de contenidos

1. [Instalación y ejecución rápida](#instalación-y-ejecución-rápida)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Cómo funciona](#cómo-funciona)
4. [Backend en detalle](#backend-en-detalle)
5. [Frontend en detalle](#frontend-en-detalle)
6. [Entrenar tu propio modelo](#entrenar-tu-propio-modelo)
7. [Monitoreo del entrenamiento](#monitoreo-del-entrenamiento)
8. [Ejecutar en Google Colab](#ejecutar-en-google-colab)
9. [Solución de problemas](#solución-de-problemas)

---

## Instalación y ejecución rápida

### Requisitos previos

- Python 3.10 o superior
- pip
- Opcional: GPU NVIDIA con CUDA para entrenamiento más rápido (no es necesario para solo probar la interfaz)

### Pasos

```bash
# 1. Clonar o entrar a la carpeta del proyecto
cd proyecto-cyclegan

# 2. Crear un entorno virtual
python3 -m venv .venv

# 3. Activar el entorno virtual
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 4. Instalar las dependencias
pip install -r requirements.txt

# 5. Colocar los pesos entrenados (.pth) en la carpeta weights/
mkdir -p weights
cp /ruta/a/G_A2B.pth weights/
cp /ruta/a/G_B2A.pth weights/

# 6. Ejecutar la aplicación
python app.py
```

Una vez ejecutado, la terminal mostrará una URL local. Abre esa dirección en el navegador para usar la interfaz.

```
Running on local URL:  http://127.0.0.1:7860
```

Si el entorno virtual está activo, el prompt de la terminal debe mostrar `(.venv)` al inicio de la línea. Si ves el error `ModuleNotFoundError: No module named 'gradio'`, significa que el entorno no está activado o las dependencias no se instalaron; repite los pasos 3 y 4.

---

## Estructura del proyecto

```
proyecto-cyclegan/
├── app.py              Interfaz Gradio, punto de entrada de la aplicación
├── inference.py        Arquitectura del generador y pipeline de inferencia
├── train.py             Script de entrenamiento del modelo
├── monitor.py            Herramienta de monitoreo del entrenamiento en terminal
├── requirements.txt      Lista de dependencias del proyecto
├── weights/               Pesos entrenados del generador (.pth)
│   ├── G_A2B.pth          Generador: buen estado → deteriorado
│   └── G_B2A.pth          Generador: deteriorado → buen estado
├── dataset/                Imágenes de entrenamiento (no incluido en el repositorio)
│   ├── trainA/              Imágenes del Dominio A
│   └── trainB/              Imágenes del Dominio B
├── checkpoints/             Checkpoints generados durante el entrenamiento
└── samples/                 Imágenes de muestra generadas durante el entrenamiento
```

---

## Cómo funciona

CycleGAN aprende a traducir imágenes entre dos dominios sin necesitar pares de imágenes alineadas (es decir, no se requiere una foto del mismo edificio en ambos estados). Esto se logra entrenando simultáneamente dos generadores y dos discriminadores:

- Un generador transforma imágenes del Dominio A al Dominio B.
- Otro generador transforma imágenes del Dominio B al Dominio A.
- Dos discriminadores evalúan si las imágenes generadas son convincentes dentro de su dominio.
- Una pérdida de consistencia de ciclo obliga a que, si una imagen se traduce y luego se traduce de vuelta, el resultado sea similar a la imagen original.

El resultado es un modelo capaz de aplicar el estilo visual de un dominio (deterioro, envejecimiento) sobre cualquier imagen del otro dominio, preservando la estructura general de la escena.

---

## Backend en detalle

### `inference.py`

Contiene la arquitectura `GeneratorResNet` (un encoder, nueve bloques residuales y un decoder, siguiendo la arquitectura estándar de CycleGAN) y la clase `CycleGANInference`, que encapsula todo el flujo de inferencia:

1. Recibe una imagen en formato PIL Image.
2. La redimensiona a 256x256 píxeles y la normaliza al rango [-1, 1].
3. La pasa por el generador cargado.
4. Revierte la normalización y devuelve una nueva imagen PIL Image.

Los pesos del generador se cargan una sola vez al instanciar la clase, evitando recargarlos en cada inferencia. Esto reduce el tiempo de respuesta y el consumo de memoria cuando la interfaz recibe múltiples solicitudes.

Puede probarse de forma aislada, sin la interfaz, con:

```bash
python inference.py weights/G_A2B.pth imagen_de_prueba.jpg
```

Esto genera un archivo `output_test.png` con el resultado.

### `train.py`

Script completo de entrenamiento. Implementa:

- Los dos generadores (A→B y B→A) y los dos discriminadores tipo PatchGAN.
- Las tres pérdidas del paper original: adversarial, de ciclo y de identidad.
- Un buffer de reproducción (replay buffer) que estabiliza el entrenamiento del discriminador.
- Un programador de tasa de aprendizaje con decaimiento lineal.
- Guardado periódico de checkpoints y de imágenes de muestra para revisar el progreso visualmente.
- Soporte para reanudar un entrenamiento interrumpido.

Ver la sección [Entrenar tu propio modelo](#entrenar-tu-propio-modelo) para el detalle de uso.

### `monitor.py`

Lee el archivo de registro generado por `train.py` y muestra en la terminal un resumen del progreso: porcentaje de avance, valores de las distintas pérdidas, tendencia de las últimas épocas y un diagnóstico simple sobre el balance entre generador y discriminador.

---

## Frontend en detalle

### `app.py`

Construye la interfaz web con Gradio. Sus componentes principales son:

- Un selector de dirección de traducción (A→B o B→A).
- Un campo de carga de imagen mediante arrastrar y soltar.
- Un panel de resultado que muestra la imagen transformada junto a la original.
- Manejo de errores cuando no se encuentran los archivos de pesos.

La carga de los modelos se realiza de forma diferida: el modelo correspondiente solo se carga en memoria la primera vez que se utiliza esa dirección de traducción, y luego se reutiliza en las solicitudes siguientes.

Las rutas de los archivos de pesos pueden configurarse mediante variables de entorno, sin modificar el código:

```bash
export WEIGHTS_A2B="ruta/a/mi_generador_a2b.pth"
export WEIGHTS_B2A="ruta/a/mi_generador_b2a.pth"
python app.py
```

---

## Entrenar tu propio modelo

### 1. Preparar el dataset

Las imágenes no necesitan estar alineadas ni emparejadas. Es suficiente con organizarlas en dos carpetas:

```
dataset/
├── trainA/   Imágenes de edificios en buen estado
└── trainB/   Imágenes de edificios deteriorados
```

Se recomienda un mínimo de 300 a 500 imágenes por dominio para obtener resultados razonables.

### 2. Ejecutar el entrenamiento

```bash
python train.py --data_root dataset/ --epochs 200
```

Parámetros principales:

| Parámetro | Valor por defecto | Descripción |
|---|---|---|
| `--data_root` | `dataset` | Carpeta raíz que contiene `trainA/` y `trainB/` |
| `--epochs` | 200 | Número total de épocas de entrenamiento |
| `--batch_size` | 1 | Tamaño del lote (se recomienda mantener en 1) |
| `--lr` | 0.0002 | Tasa de aprendizaje inicial |
| `--lambda_cyc` | 10.0 | Peso de la pérdida de consistencia de ciclo |
| `--lambda_id` | 5.0 | Peso de la pérdida de identidad |
| `--resume` | ninguno | Ruta a un checkpoint `.pth` para reanudar el entrenamiento |

### 3. Resultado del entrenamiento

Al finalizar, los pesos finales del generador quedan disponibles en:

```
checkpoints/G_A2B.pth
checkpoints/G_B2A.pth
```

Estos archivos deben copiarse a la carpeta `weights/` para que `app.py` pueda utilizarlos.

---

## Monitoreo del entrenamiento

Mientras el entrenamiento corre en una terminal, se puede abrir una segunda terminal y ejecutar:

```bash
python monitor.py --watch
```

Esto muestra en tiempo real el progreso por época, las pérdidas del generador y los discriminadores, y un diagnóstico simple del estado del entrenamiento. Como referencia general:

- Valores de pérdida de los discriminadores cercanos a 0.3-0.5 indican un buen equilibrio entre generador y discriminador.
- Valores muy bajos (por debajo de 0.1) en los discriminadores pueden indicar que el generador no está logrando producir imágenes convincentes.
- La señal más confiable es revisar las imágenes de muestra guardadas en la carpeta `samples/`, ya que muestran directamente la calidad de las traducciones generadas.

---

## Ejecutar en Google Colab

Este flujo es útil si el dataset está almacenado en Google Drive o si no se dispone de una GPU local.

```python
from google.colab import drive
drive.mount('/content/drive')

!pip install torch torchvision gradio --quiet
```

El entrenamiento puede ejecutarse apuntando directamente a las carpetas dentro de Drive, de forma que los checkpoints no se pierdan al finalizar la sesión de Colab:

```python
!python train.py \
    --data_root "/content/drive/MyDrive/proyecto-cyclegan/dataset" \
    --checkpoint_dir "/content/drive/MyDrive/proyecto-cyclegan/checkpoints" \
    --sample_dir "/content/drive/MyDrive/proyecto-cyclegan/samples" \
    --epochs 200
```

Para exponer la interfaz de Gradio con un enlace público temporal, modificar la última línea de `app.py`:

```python
demo.launch(share=True)
```

---

## Solución de problemas

**`ModuleNotFoundError: No module named 'gradio'`**
El entorno virtual no está activado, o las dependencias no se instalaron. Verificar que el prompt de la terminal muestre `(.venv)` y ejecutar `pip install -r requirements.txt` nuevamente.

**La aplicación indica que no encuentra los archivos `.pth`**
Verificar que los archivos `G_A2B.pth` y `G_B2A.pth` existan dentro de la carpeta `weights/`, o que las variables de entorno `WEIGHTS_A2B` y `WEIGHTS_B2A` apunten a rutas válidas.

**El entrenamiento es muy lento**
Confirmar si hay una GPU disponible ejecutando `python -c "import torch; print(torch.cuda.is_available())"`. Si devuelve `False` y se cuenta con una GPU NVIDIA, reinstalar PyTorch con soporte CUDA siguiendo las instrucciones de [pytorch.org](https://pytorch.org/get-started/locally/).

**Las imágenes generadas no se parecen al dominio objetivo**
Esto suele resolverse con más épocas de entrenamiento o con un dataset más grande. Revisar las muestras en `samples/` a lo largo de las distintas épocas para confirmar que la calidad mejora de forma progresiva.
