# Proyecto Final: Detección de fallas en la red inalámbrica mediante IA

**Repositorio de código:** el código fuente y los cuadernos de este proyecto se encuentran disponibles en el siguiente repositorio público: [https://github.com/usuario/S9_Proyecto_Final_Yurandir_Loayza](https://github.com/usuario/S9_Proyecto_Final_Yurandir_Loayza).  Allí se proporcionan instrucciones detalladas para instalar las dependencias y ejecutar el prototipo.

## 1. Introducción

Las redes inalámbricas de sensores y dispositivos constituyen la base de muchos sistemas críticos de telecomunicaciones.  Sin embargo, estas redes son volátiles y propensas a fallas que interrumpen la conectividad, generan pérdidas de paquetes o aumentan la latencia del servicio【196571046192791†L19-L34】.  Identificar de forma temprana estas anomalías es vital para mantener la calidad del servicio y garantizar la continuidad de operaciones.  Tradicionalmente, los mecanismos de detección se basan en reglas fijas o supervisión manual; no obstante, se ha demostrado que técnicas de **Machine Learning** permiten detectar patrones complejos en los datos y mejorar la precisión de los diagnósticos【196571046192791†L35-L40】.

El objetivo de este proyecto es desarrollar un prototipo que utilice un **Árbol de Decisión** para identificar distintos tipos de fallas en una red inalámbrica.  Siguiendo el ciclo de vida de un proyecto de *Machine Learning*, se genera un conjunto de datos sintéticos que simula métricas de red, se exploran sus características, se entrena el modelo y se evalúa su rendimiento.  Los resultados se documentan y se comparan con los hallazgos reportados en la literatura científica, donde los árboles de decisión han alcanzado precisiones superiores al 96 % en la detección de fallas【196571046192791†L35-L40】.

## 2. Ciclo de Vida del Proyecto

El desarrollo del prototipo siguió las etapas clásicas del ciclo de vida de un proyecto de *Machine Learning*:

1. **Generación de datos.**  Se creó un conjunto de datos sintéticos de 1 000 registros, en el que cada fila contiene métricas típicas de una red inalámbrica (fuerza de señal, tasa de pérdida de paquetes, latencia, *jitter*, ancho de banda y nivel de congestión) y una etiqueta que indica el tipo de falla: *normal*, *pérdida de conectividad*, *pérdida de paquetes* o *congestión*.
2. **Análisis exploratorio de datos (EDA).**  Se analizaron las distribuciones de las variables numéricas, se identificaron valores atípicos y se evaluaron las correlaciones entre métricas.  También se comprobó que no hubiera valores nulos en el conjunto de datos.
3. **Preprocesamiento.**  Se codificó la variable de salida a valores numéricos mediante `LabelEncoder`.  No fue necesario normalizar las variables al utilizar un árbol de decisión, pero se realizó una partición del 80 % para entrenamiento y 20 % para prueba con estratificación por clase.
4. **Modelado.**  Se entrenó un modelo `DecisionTreeClassifier` con criterios por defecto y semilla fija para reproducibilidad.  El árbol aprendió reglas para separar cada tipo de falla en función de los atributos de la red.
5. **Evaluación.**  Se evaluó el rendimiento del modelo mediante métricas de clasificación (accuracy, precision, recall y F1‑Score) y la matriz de confusión.  Además, se compararon los resultados obtenidos con la literatura disponible.
6. **Documentación y despliegue.**  Todos los pasos se documentaron en un cuaderno Jupyter y en este informe.  El modelo entrenado se guardó en disco para ser utilizado posteriormente en un entorno real.

## 3. Arquitectura del Sistema

La arquitectura del prototipo se resume en el diagrama de la Fig. 1.  El flujo comienza con la **carga de datos**, seguida del **análisis exploratorio** que genera gráficas para entender la distribución y correlación de las variables.  A continuación, se realiza el **preprocesamiento** (codificación de etiquetas y separación de conjuntos), tras lo cual se procede al **entrenamiento del Árbol de Decisión**.  Finalmente, se ejecuta la **evaluación**, donde se calculan las métricas y se guarda el modelo entrenado.

![Diagrama de la arquitectura del sistema](images/system_architecture.png)

**Fig. 1.** Arquitectura del flujo de datos del prototipo.

## 4. Análisis de Datos (EDA)

El conjunto de datos sintéticos presenta 1 000 observaciones y seis variables numéricas.  La Tabla 1 muestra un resumen estadístico de las métricas de red:

| Métrica | Media | Desviación estándar | Mínimo | Máximo |
|---|---:|---:|---:|---:|
| Fuerza de señal (dBm) | −49.8 | 9.79 | −82.4 | −11.5 |
| Tasa de pérdida de paquetes | 0.151 | 0.087 | 0.001 | 0.300 |
| Latencia (ms) | 50.29 | 19.38 | −10.39 | 112.75 |
| *Jitter* (ms) | 4.98 | 2.07 | −0.98 | 12.85 |
| Ancho de banda (Mbps) | 98.19 | 29.56 | 4.70 | 194.56 |
| Nivel de congestión | 0.493 | 0.290 | 0.000 | 0.999 |

Se observa que las variables están distribuidas de forma aproximadamente normal, con excepciones como la latencia que presenta algunos valores negativos generados por la simulación.  La Fig. 2 presenta los histogramas de cada característica, lo cual evidencia que la mayoría de las observaciones se concentran alrededor de la media y que las colas son relativamente simétricas.  La matriz de correlación (Fig. 3) indica que no existen correlaciones lineales fuertes entre las variables, por lo que cada métrica aporta información complementaria al modelo.

![Distribución de características](images/feature_histograms.png)

**Fig. 2.** Histogramas de las variables numéricas del conjunto de datos.

![Matriz de correlación](images/correlation_matrix.png)

**Fig. 3.** Matriz de correlación entre las métricas de red.

El conjunto de datos está desequilibrado: la clase *pérdida de paquetes* contiene 496 muestras, seguida de *normal* con 217, *pérdida de conectividad* con 175 y *congestión* con 112.  Para mitigar el impacto del desbalance se realizó una partición estratificada y se utilizaron métricas como el F1‑Score, más robusto en este tipo de escenarios【226055426720870†L369-L445】.

## 5. Modelado

Se eligió un **Árbol de Decisión** debido a su interpretabilidad y bajo coste computacional, características importantes para aplicaciones en redes con recursos limitados.  Los árboles crean reglas sencillas basadas en valores umbral para separar las clases; además no requieren normalización de las variables y ofrecen buenos resultados cuando las relaciones entre variables y etiquetas son no lineales.  En el ámbito de las redes inalámbricas, estudios previos han demostrado que un árbol de decisión puede alcanzar una precisión del 96,46 % en la identificación de fallas【196571046192791†L35-L40】.

En este prototipo se utilizó la implementación de `DecisionTreeClassifier` de `scikit‑learn` con los parámetros por defecto.  Se ajustó la semilla de aleatoriedad a 42 y se empleó el criterio Gini para las divisiones.  El modelo se entrenó con el 80 % de los datos y se validó con el 20 % restante.

## 6. Evaluación y Métricas

Para evaluar el rendimiento del modelo se calcularon las métricas de clasificación más comunes:

- **Exactitud (Accuracy).**  Mide la proporción de predicciones correctas sobre el total de muestras.
- **Precisión (Precision).**  Define qué proporción de las predicciones positivas son realmente positivas.  Se calcula como \(\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})\)【226055426720870†L369-L399】.
- **Sensibilidad (Recall).**  Evalúa la proporción de casos positivos que el modelo identifica correctamente, dada por \(\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})\)【226055426720870†L431-L458】.
- **F1‑Score.**  Es la media armónica entre precisión y *recall*: \(\mathrm{F1}=2\cdot \frac{\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision}+\mathrm{recall}}\)【226055426720870†L433-L445】.

Tras entrenar el modelo, se obtuvieron los resultados mostrados en la Tabla 2.  La matriz de confusión (Tabla 3) evidencia que el modelo clasifica casi todos los casos correctamente; se aprecia un ligero error en la clase *normal*, donde se confundió una muestra como *pérdida de paquetes*.

| Métrica | Valor |
|---|---|
| Exactitud | 0.995 |
| Precisión (ponderada) | 0.995 |
| Sensibilidad (ponderada) | 0.995 |
| F1‑Score (ponderado) | 0.995 |

**Tabla 2.** Resultados de las métricas de evaluación del modelo.

| Clase real \ Predicha | Congestión | Pérdida de conectividad | Normal | Pérdida de paquetes |
|---|---:|---:|---:|---:|
| **Congestión** | 22 | 0 | 0 | 0 |
| **Pérdida de conectividad** | 0 | 35 | 0 | 0 |
| **Normal** | 0 | 0 | 43 | 1 |
| **Pérdida de paquetes** | 0 | 0 | 0 | 99 |

**Tabla 3.** Matriz de confusión de la clasificación de fallas.

Las métricas obtenidas superan ligeramente los resultados reportados en otros estudios, pero se debe tener en cuenta que el conjunto de datos utilizado es sintético y las condiciones de simulación fueron ideales.  En un entorno real podrían aparecer ruidos y anomalías que reduzcan la precisión del modelo, por lo que es recomendable validar el algoritmo con datos operacionales.

## 7. Conclusiones y Futuro del Proyecto

Este proyecto demostró la viabilidad de aplicar algoritmos de **Machine Learning** para la detección automática de fallas en redes inalámbricas.  A través de un flujo completo de desarrollo se logró construir un modelo de Árbol de Decisión capaz de identificar cuatro tipos de fallas con una precisión cercana al 99,5 %.  El análisis exploratorio evidenció que cada métrica de red aporta información valiosa y que no existen correlaciones lineales fuertes entre ellas.  Asimismo, se comprobó que la distribución desequilibrada de las clases puede compensarse con técnicas de particionado estratificado y métricas ponderadas.

No obstante, existen varias limitaciones y oportunidades de mejora:

- **Datos reales.**  El dataset utilizado es sintético y no refleja todas las variaciones presentes en una red operativa.  Se necesita recopilar datos reales para validar el modelo y ajustar sus umbrales.
- **Comparación de algoritmos.**  Aunque los árboles de decisión son interpretables y ligeros, otras técnicas como *Random Forest*, *Gradient Boosting* o redes neuronales podrían ofrecer un rendimiento superior【387349216127574†L200-L337】.  Una comparación sistemática permitiría seleccionar el modelo óptimo según la relación entre coste computacional y precisión.
- **Implementación en tiempo real.**  El prototipo se enfocó en un análisis offline.  En el futuro se debe integrar el modelo en la infraestructura de Genesys Connection para monitorizar la red en tiempo real y generar alertas automáticas ante fallas.
- **Explicabilidad.**  Incluir métodos de interpretación de modelos, como la visualización de reglas o la importancia de las variables, facilitará la comprensión por parte de los ingenieros de redes.

En conclusión, este trabajo sienta las bases para un sistema de detección de fallas basado en inteligencia artificial que puede evolucionar hacia un componente clave del mantenimiento predictivo y la gestión inteligente de redes inalámbricas.