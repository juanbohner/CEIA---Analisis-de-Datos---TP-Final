# Informe Técnico — Etapa 1: Exploración de Datos (EDA), Visualización y Planteo de ML
**Trabajo Práctico Integrador — Análisis de Datos (CEIA - FIUBA)**  
**Dataset:** *Diabetes 130-US Hospitals for Years 1999–2008* (*Strack et al., 2014*)  
**Notebook documentado:** [`03_EDA_Visualizacion_y_Planteo_ML.ipynb`](./03_EDA_Visualizacion_y_Planteo_ML.ipynb)

---

## 1. Resumen Ejecutivo del Dataset y Criterios de Inclusión

El dataset proviene de la base clínica nacional *Health Facts* (Cerner Corporation, EE. UU.) y recopila **10 años de internaciones hospitalarias (1999–2008)** en **130 hospitales**. Según *Strack et al. (2014)*, los **101.766 registros** fueron extraídos cumpliendo 5 criterios simultáneos: (1) internación hospitalaria (*inpatient*), (2) paciente diabético (algún diagnóstico `250.xx` cargado en la internación), (3) estadía de 1 a 14 días, (4) análisis de laboratorio realizados y (5) medicación administrada.

### Radiografía Estructural del Dataset Bruto

| Dimensión | Valor / Detalle | Implicancia para el Análisis |
| :--- | :--- | :--- |
| **Volumen Total** | **`101.766` encuentros** (`71.518` pacientes únicos) | El **$23,5\%$ ($16.773$ pacientes)** tiene entre 2 y 40 internaciones $\to$ requiere filtrar al 1er encuentro para garantizar independencia estadística. |
| **Atributos** | **50 columnas** (`49` predictoras + `1` target `readmitted`) | 2 IDs, 8 numéricas discretas, 4 ordinales, 10 nominales, 25 de tratamiento/fármacos y 1 target. |
| **Inconsistencias Lógicas** | **`1.652` fallecidos** (`IDs 11, 19, 20, 21`) + **`771` *hospice*** (`IDs 13, 14`) + **`3` géneros inválidos** | Los pacientes fallecidos tienen $0,0\%$ de readmisión; deben excluirse para no sesgar las tasas reales. |
| **Variable Objetivo (`readmitted`)** | **`NO`: $53,9\%$** \| **`>30`: $34,9\%$** \| **`<30`: $11,2\%$** *(en cohorte depurada: $9,0\%$)* | Desbalance severo (~1:10 en formulación binaria `<30` vs. Resto). |

---

## 2. Aclaración Clínica Clave: ¿Por qué solo el 8,6% tiene Diabetes en `diag_1`?

Aunque el criterio de extracción garantiza que el **100% de los encuentros corresponde a pacientes diabéticos**, al inspeccionar `diag_1` (diagnóstico principal de ingreso) la diabetes (`250.xx`) aparece solo en el **$8,6\%$** de los casos:

![Posición de los códigos ICD-9 de diabetes en diag_1, diag_2 y diag_3](../figuras/nb03_01_icd9_primary_and_diabetes_position.png)

- **Explicación clínica (*Strack et al., 2014*)**: Un paciente diabético suele internarse por una **complicación aguda o comorbilidad** (por ej., insuficiencia cardíaca `Circulatory` $29,9\%$ o neumonía `Respiratory` $14,2\%$ en `diag_1`), quedando la diabetes registrada como diagnóstico secundario (`diag_2`: $12,3\%$, `diag_3`: $16,5\%$) o en posiciones `4..16` del expediente clínico (`number_diagnoses` hasta 16: **$62,6\%$**).

---

## 3. Análisis de Datos Faltantes y Mecanismos de Ausencia (`missingno`)

En el dataset los datos faltantes aparecen bajo **3 formas**: carácter `'?'` explícito, códigos administrativos `NULL` / `Not Mapped` en `IDS_mapping.csv`, y la cadena `'None'` en pruebas bioquímicas no solicitadas (`A1Cresult`, `max_glu_serum`).

![Matriz de faltantes y proporciones por variable](../figuras/nb03_02_msno_matrix_and_proportions.png)

![Mapa de calor y dendrograma de correlaciones de nulos](../figuras/nb03_03_msno_heatmap_and_dendrogram.png)

![Pruebas empíricas de los mecanismos de ausencia (MAR, MNAR, Estructural)](../figuras/nb03_04_missing_mechanisms_evidence.png)

### Diagnóstico y Criterio de Tratamiento Definido

| Variable(s) | % Faltante | Mecanismo | Criterio para Preprocesamiento |
| :--- | :---: | :---: | :--- |
| **`weight`** (`'?'`) | **96,9%** *(Alta $>70\%$)* | MAR / Sistema | **Eliminar columna** (prácticamente vacía). |
| **`medical_specialty`** (`'?'`) | **49,1%** *(Media)* | MAR | **Imputar categoría `"Missing"`** (criterio del paper). |
| **`payer_code`** (`'?'`) | **39,6%** *(Media)* | MAR / Admin | **Eliminar columna** (sin relevancia clínica directa). |
| **`race`** (`'?'`) | **2,2%** *(Muy baja)* | MAR / MNAR | **Imputar categoría `"Missing"`**. |
| **`diag_2`**, **`diag_3`** (`'?'`) | **0,4%** y **1,4%** | **Estructural** | **Conservar e imputar `"No_Secondary_Diag"`**. |
| **`A1Cresult`**, **`max_glu_serum`** (`'None'`) | **83,3%** y **94,8%** | **Estructural** | **Conservar `"None"`** (examen no solicitado por el médico; se pide en $37,2\%$ si ingresa por Diabetes vs. ~10% en otras causas). |
| **`gender`** inválido / **`diag_1 == '?'`** | **0,02%** | MCAR marginal | **Eliminar filas** afectadas. |

---

## 4. Exploración de Variables Categóricas y Filtrado por Entropía de Shannon ($H$)

![Perfil univariado del target, pruebas glucémicas, demografía y diagnósticos](../figuras/01_univariate_categorical_overview.png)

Para auditar las **23 columnas de medicamentos antidiabéticos**, se calculó la **Entropía de Shannon** ($H = -\sum p_i \log_2 p_i$):

![Entropía de Shannon en medicamentos y variables categóricas](../figuras/nb03_05_shannon_entropy_medications_and_categoricals.png)

- **Varianza cero absoluta ($H = 0,000$)**: `examide` y `citoglipton` son $100\%$ `'No'` $\to$ **descartables sin pérdida de información**.
- **Fármacos principales ($H \ge 0,10$, $>1.000$ prescripciones)**: Solo **8 medicamentos** (`insulin`, `metformin`, `glipizide`, `glyburide`, `pioglitazone`, `rosiglitazone`, `glimepiride`, `repaglinide`) aportan variabilidad relevante.
- **Fármacos raros ($H < 0,10$)**: Los **13 medicamentos restantes** tienen $<0,7\%$ de uso $\to$ candidatos a colapsarse en una variable agregada `otros_farmacos`.

### Análisis Bivariado de Riesgo de Readmisión Temprana (`<30` días)

![Tasas de readmisión temprana según edad, diagnóstico, HbA1c y especialidad](../figuras/04_bivariate_categorical_risk_analysis.png)

- **Edad**: Fuerte tendencia creciente; los mayores de 70 años superan el $11\text{–}12\%$ de readmisión temprana frente a $<6\%$ en menores de 30.
- **Control HbA1c $\times$ Cambio de medicación (`hba1c_treatment_group`)**: A nivel **marginal global** en toda la cohorte sin distinguir motivo de internación, el efecto parece contraintuitivo o débil (`No_Test`: $9,1\%$, `High + Changed`: $8,6\%$, `High + Not Changed`: $7,4\%$, tal como también figura en la Tabla 3 original de *Strack et al., 2014*: $9,4\%, 8,9\%, 7,6\%$) por **sesgo de indicación** en pacientes cardíacos/quirúrgicos. El efecto protector reportado en el paper recién emerge **en interacción con el diagnóstico primario** (cuando `diag_1 == Diabetes 250.xx`, donde no medir HbA1c sube la readmisión a $10,2\%$ frente a $4,8\%\text{–}6,7\%$ cuando se mide).
- **Diagnóstico primario (`diag_1`)**: Los ingresos por `Circulatory`, `Diabetes` y `Injury` muestran mayor riesgo relativo que `Musculoskeletal` o `Neoplasms`.

---

## 5. Variables Numéricas, Distribuciones, Outliers y Relaciones Multivariadas

### Distribuciones y Detección de Outliers (`IQR` vs. $3\sigma$)

![Distribuciones numéricas frente a ajustes paramétricos](../figuras/08_numerical_distributions_and_parametric_fits.png)

![Detección de outliers: Rango Intercuartílico vs 3 desviaciones estándar](../figuras/20_outliers_iqr_vs_3std_boxplots.png)

- **Normalidad**: **`num_lab_procedures`** es la única variable numérica con comportamiento simétrico cuasi-normal ($\mu \approx 43,1$, $\sigma \approx 19,7$). El resto (`time_in_hospital`, `num_medications`, `number_inpatient`, `number_emergency`, `number_outpatient`) presentan fuerte asimetría positiva.
- **Efecto techo administrativo**: `number_diagnoses` se concentra en `9` (límite del formulario hospitalario UB-92), con una cola atípica hasta `16`.
- **Impacto de internaciones previas**:

![Violinplots de estancia/medicación y escalada de riesgo por internaciones previas](../figuras/11_violin_iqr_and_prior_inpatient_escalation.png)

  - **`number_inpatient` es el predictor numérico más contundente**: la tasa de readmisión temprana se dispara desde **~8,5%** (0 internaciones previas) hasta **>30%** en pacientes con 4 o más internaciones en el año anterior.

### Interacciones Multivariadas y Matrices de Asociación

![Interacciones multivariadas y mapas de calor de hiperfrecuentación y riesgo](../figuras/16_multivariate_interactions_and_heatmaps.png)

![Matrices de asociación: Spearman, Punto-Biserial, V de Cramér, Phi y Eta²](../figuras/21_association_matrices_spearman_cramers_phi.png)

- **Relaciones entre predictoras**: Correlación más fuerte entre `num_medications` y `time_in_hospital` ($\rho = +0,46$) y entre `num_medications` y `num_procedures` ($\rho = +0,35$); asociación categórica notable entre `medical_specialty` y `diag_1_group` ($V = 0,27$).
- **Relaciones contra el Target (`<30d`)**: Lideran `number_inpatient` ($r_{pb} = +0,168$ en el dataset completo; predictor #1 numérico) y `discharge_disposition_id` ($V = 0,10$ sin fallecidos; predictor #1 categórico).

---

## 6. Planteo del Problema de Machine Learning Supervisado

- **Tipo de problema**: **Clasificación Supervisada Binaria**.
- **Variable Objetivo ($y$)**:
  $$y = \text{readmit\_early} = \begin{cases} 1 & \text{si } \text{readmitted} = \text{'<30'} \quad (\text{Readmisión temprana — clase minoritaria}) \\ 0 & \text{si } \text{readmitted} \in \{\text{'NO'}, \text{'>30'}\} \quad (\text{Alta sin reingreso temprano}) \end{cases}$$
- **Justificación clínica y operativa**: Una readmisión antes de los 30 días (criterio *CMS / Medicare* y *Strack et al., 2014*) indica falla en la estabilización o transición al alta y es **prevenible** mediante seguimiento intensivo post-alta; en cambio, una readmisión a $>30$ días (meses o años después) refleja la progresión crónica natural de la diabetes.
- **Métricas adecuadas**: Debido al desbalance (~1:10), **Accuracy es engañosa** (predecir siempre `0` da ~91% de accuracy con 0% de detección). Deben priorizarse **Recall (Sensibilidad de Clase 1)**, **F2-Score** (penaliza más los falsos negativos clínicos), **PR-AUC** y **ROC-AUC**.

---

## 7. Bloques y Datos Clave Listos para la Infografía Final (Etapa 1 — EDA)

1. **Bloque Contexto y Escala del Problema**:
   - **130 hospitales** de EE. UU. | **10 años** (1999–2008) | **101.766 internaciones** de **71.518 pacientes diabéticos** | **50 variables clínicas**.
   - **Objetivo ML**: Predecir al alta qué pacientes sufrirán una **readmisión temprana evitables en `<30` días** (clasificación binaria desbalanceada ~1:10).
2. **Bloque Hallazgo Clínico — "La Paradoja de `diag_1`"** (`nb03_01`):
   - **100%** son pacientes diabéticos, pero solo el **8,6%** ingresa con Diabetes como diagnóstico primario; el **62,6%** la registra en posiciones `4..16` porque ingresa por complicaciones (`Circulatory` 29,9%, `Respiratory` 14,2%).
3. **Bloque Calidad de Datos y Entropía** (`nb03_02`, `nb03_05`):
   - 3 tipos de faltantes (`?`, `NULL` admin, `None` clínico): `weight` (**96,9%**) y `payer_code` (**39,6%**) se descartan; `A1Cresult` (`83,3%` `'None'`) es faltante estructural informativo.
   - **Entropía de Shannon ($H$)**: `examide` y `citoglipton` tienen $H = 0$; solo **8 de 23 fármacos** superan $H = 0,10$.
4. **Bloque Señales Predictivas Clave del EDA** (`11_violin_iqr_and_prior_inpatient_escalation.png`, `04_bivariate_categorical_risk_analysis.png`):
   - **Internaciones previas (`number_inpatient`)**: dispara el riesgo de readmisión temprana de **~8,5% (0 previas) a >30% (4+ previas)**.
   - **Destino de alta (`discharge_disposition_id`)** y **Edad (>70 años)** destacan como factores críticos de vulnerabilidad post-alta.
