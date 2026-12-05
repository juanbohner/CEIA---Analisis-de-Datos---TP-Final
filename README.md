# Trabajo Práctico Integrador — Análisis de Datos (CEIA · FIUBA)

**Predicción de Readmisión Hospitalaria Temprana (`<30 días`) en Pacientes con Diabetes**  
*Dataset: Diabetes 130-US Hospitals for Years 1999–2008 (Strack et al., 2014)*

---

## Presentación Visual del Trabajo

> **[Ver Infografía Final (PDF)](./Infografía%20·%20Readmisión%20temprana%20en%20diabetes.pdf)** — Resumen ejecutivo y visual completo de los hallazgos del EDA, decisiones de preprocesamiento sin *data leakage*, selección de *features* pre-codificación, extracción con PCA y desafíos para el modelado de Machine Learning.

---

## Descripción del Proyecto

Este repositorio contiene el desarrollo completo del **Trabajo Práctico Integrador** de la materia **Análisis de Datos** (Especialización en Inteligencia Artificial — CEIA, FIUBA), siguiendo la consigna en [Análisis de datos - Trabajo integrador - 5B2026.pdf](./Análisis%20de%20datos%20-%20Trabajo%20integrador%20-%205B2026.pdf).

El estudio aborda la formulación y preparación de datos para un problema de **clasificación supervisada binaria** al momento del alta hospitalaria: identificar si un paciente diabético será readmitido de forma temprana (**`<30 días`**, `y = 1`) frente a un alta sin reingreso temprano (**`NO` o `>30 días`**, `y = 0`).

### Qué se estudió y resolvió en el dataset

1. **Exploración Clínica y Planteo del Problema (Etapa 1):**
   - Análisis de `101.766` internaciones (`71.518` pacientes únicos) en `130` hospitales de EE. UU.
   - Identificación de la *paradoja del diagnóstico primario* (solo `8,6%` ingresa con `Diabetes` como `diag_1`), dependencia entre encuentros repetidos, exclusión de fallecidos y derivaciones a *hospice* (`−1.545` altas en primeros encuentros), caracterización de 3 mecanismos de datos faltantes (`weight` 96,9% MAR vs. `A1Cresult` estructural informativo) y auditoría de Entropía de Shannon ($H$) sobre los 23 fármacos antidiabéticos.
2. **Preprocesamiento sin *Data Leakage* y *Feature Engineering* (Etapa 2 — NB 04):**
   - Depuración de cohorte (`69.960` pacientes únicos) y partición estratificada `70% Train (48.972)` / `30% Test (20.988)` previa a cualquier transformación.
   - Tratamiento de *outliers* ($>P_{99}$) comparando `KNN (K=3)` vs. Media y *Capping*, creación de 5 variables clínicas (`total_prior_visits`, `hba1c_treatment_group`, `otros_farmacos`, `num_active_diabetes_meds`, `meds_per_day`), discretización de edad por cuantiles (`<60`, `60–80`, `>=80`), escalamiento híbrido (`StandardScaler` + `MinMaxScaler`) y Balanceo Híbrido Conservador en `Train` (`10.000` SMOTE + `10.000` Undersampling = `20.000` muestras, $H = 1,000$ bit).
3. **Selección de *Features* y Extracción con PCA (Etapa 2 — NB 05 y 06):**
   - Selección ejecutada **antes de codificar** (`36 → 19` variables completas) evaluando redundancia (*Spearman*, $\phi$, *Kendall* $\tau_b$, *Punto-Biserial*, $\eta^2$, *Cramér's V*), control de fuga de datos y relevancia predictiva (ANOVA $F$, $\chi^2$ global e Información Mutua), seguida de *Frequency Encoding* para diagnósticos y especialidades (`69 → 22` columnas, **`-68%`**).
   - Extracción de *features* con **PCA post-codificación**, reteniendo `17` componentes principales ortogonales (**`90,49%`** de varianza explicada, **`-75%`** respecto de las 69 columnas originales).

---

## Estructura del Repositorio

```text
.
├── Infografía · Readmisión temprana en diabetes.pdf      # Infografía final de presentación del TP
├── Análisis de datos - Trabajo integrador - 5B2026.pdf   # Enunciado oficial y criterios de evaluación
├── informes/
│   ├── Informe_Etapa1_EDA_Visualizacion_y_Planteo_ML.md
│   └── Informe_Etapa2_Preprocesamiento_y_Reduccion_Dimensionalidad.md
├── notebooks/
│   ├── 01_Exploracion_Inicial_Dataset_Diabetes.ipynb
│   ├── 02_Visualizaciones_Exploratorias.ipynb
│   ├── 03_EDA_Visualizacion_y_Planteo_ML.ipynb
│   ├── 04_Preprocesamiento_y_Feature_Engineering.ipynb
│   ├── 05_Reduccion_de_Dimensionalidad_y_Seleccion_de_Features.ipynb
│   └── 06_Extraccion_de_Features_PCA.ipynb
└── Dataset/                                              # diabetic_data.csv, IDS_mapping.csv y paper (Strack et al., 2014)
│   ├── 03_EDA_Visualizacion_y_Planteo_ML.ipynb                          # Entrega Final (Actividad Grupal 3)
│   ├── 04_Preprocesamiento_y_Feature_Engineering.ipynb                  # Entrega Final (Actividad Grupal 3)
│   ├── 05_Reduccion_de_Dimensionalidad_y_Seleccion_de_Features.ipynb    # Entrega Final (Actividad Grupal 3)
│   ├── 06_Extraccion_de_Features_PCA.ipynb                              # Entrega Final (Actividad Grupal 3)
│   └── Actividad grupal 2/                                              # Exploración previa (Actividad Grupal 2)
│       ├── 01_Exploracion_Inicial_Dataset_Diabetes.ipynb
│       └── 02_Visualizaciones_Exploratorias.ipynb
└── Dataset/                                                             # diabetic_data.csv, IDS_mapping.csv y paper (Strack et al., 2014)
```

### Acceso Rápido a Documentos e Informes

* **[Infografía Final (PDF)](./Infografía%20·%20Readmisión%20temprana%20en%20diabetes.pdf)**
* **[Enunciado del TP Final (PDF)](./Análisis%20de%20datos%20-%20Trabajo%20integrador%20-%205B2026.pdf)**
* **[Informe Etapa 1 — EDA, Visualización y Planteo ML](./informes/Informe_Etapa1_EDA_Visualizacion_y_Planteo_ML.md)**
* **[Informe Etapa 2 — Preprocesamiento, Selección de Features y PCA](./informes/Informe_Etapa2_Preprocesamiento_y_Reduccion_Dimensionalidad.md)**

---

## Requisitos para Reproducir los Notebooks

Los notebooks en [`notebooks/`](./notebooks/) utilizan **Python 3.10+** y librerías estándar de ciencia de datos (`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `missingno`, `category_encoders`). Están configurados con ruta relativa hacia `../Dataset/` para ejecutarse directamente desde la carpeta `notebooks/`.
