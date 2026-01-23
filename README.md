# PROYECTO ELABORADO POR YURANDIR LOAYZA ROSAS 6TO C  
# Proyecto Final – Detección de Fallas en Redes Inalámbricas

Este repositorio contiene el prototipo desarrollado para la tesis de **Genesys Connection** sobre la aplicación de **inteligencia artificial** para la detección de fallas en una red inalámbrica.  El objetivo principal es demostrar, mediante un pipeline de *Machine Learning*, cómo los datos de la red pueden emplearse para identificar distintos tipos de fallas y, de este modo, mejorar la calidad del servicio.

El proyecto incluye un conjunto de datos sintéticos que simula métricas de red (fuerza de señal, tasa de pérdida de paquetes, latencia, jitter, ancho de banda y nivel de congestión) y etiqueta cada registro con el tipo de falla presente.  Sobre estos datos se realiza un análisis exploratorio y se entrena un **Árbol de Decisión**, logrando un rendimiento muy elevado en la predicción de fallas.
 

## Estructura del repositorio

```
S9_Proyecto_Final_Yurandir_Loayza/
├── data/                # Conjunto de datos sintéticos (dataset.csv)
├── images/              # Gráficos generados durante el EDA
├── notebooks/
│   └── eda_and_modeling.ipynb  # Cuaderno Jupyter con el análisis y el modelado
├── src/
│   └── train_model.py   # Script de entrenamiento y generación de gráficos/metricas
├── decision_tree_model.joblib # Modelo entrenado (generado al ejecutar train_model.py)
├── model_metrics.txt    # Informe con las métricas de evaluación
└── README.md            # Este documento
```

## Requisitos

- Python ≥ 3.9
- [pandas](https://pandas.pydata.org/), [numpy](https://numpy.org/), [matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/)
- [scikit-learn](https://scikit-learn.org/stable/) y [joblib](https://joblib.readthedocs.io/en/latest/)

Es posible instalar todas las dependencias utilizando un entorno virtual y ejecutando:

```bash
pip install -r requirements.txt
```

Para reproducir el pipeline basta con ejecutar el script principal:

```bash
python src/train_model.py
```

El script carga el conjunto de datos, realiza el análisis exploratorio, entrena el modelo, evalúa el rendimiento y guarda el modelo y las métricas en el directorio del proyecto.

Alternativamente se puede explorar el proceso de principio a fin abriendo el cuaderno `notebooks/eda_and_modeling.ipynb` con Jupyter Notebook.

## Resultados principales

El Árbol de Decisión entrenado sobre el dataset sintético alcanza los siguientes valores de evaluación (ver `model_metrics.txt`):

- **Exactitud (Accuracy):** 0.995
- **Precisión (Precision):** 0.995
- **Sensibilidad (Recall):** 0.995
- **F1‑Score:** 0.995

La matriz de confusión indica que el modelo distingue correctamente entre las clases de falla (congestión, pérdida de conectividad, normal y pérdida de paquetes) con muy pocos errores.

Estos valores son coherentes con los hallazgos reportados en la literatura sobre detección de fallas en redes inalámbricas, donde algoritmos basados en árboles de decisión han demostrado alta precisión y valores de *recall* superiores al 95 %【196571046192791†L19-L40】.

## Referencias

- Laiou, A. et al. **“Autonomous Fault Detection and Diagnosis in Wireless Sensor Networks Using Decision Trees”**, *Journal of Communications* 14(7):544–552, 2019. Los autores describen el uso de un algoritmo de Árbol de Decisión para clasificar fallas de red, logrando una precisión del 96,46 % y valores elevados de precisión y recall【196571046192791†L19-L40】.
- Google Developers. **“Classification: Accuracy, recall, precision, and related metrics.”** Documentación que define formalmente las métricas de evaluación utilizadas en este proyecto, incluyendo precisión, *recall* y F1‑Score【226055426720870†L369-L445】.