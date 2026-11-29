# Informe Técnico — Etapa 2: Preprocesamiento, Feature Engineering y Reducción de Dimensionalidad
**Trabajo Práctico Integrador — Análisis de Datos (CEIA - FIUBA)**  
**Dataset:** *Diabetes 130-US Hospitals for Years 1999–2008* (*Strack et al., 2014*)  
**Notebooks documentados:** [`04_Preprocesamiento_y_Feature_Engineering.ipynb`](./04_Preprocesamiento_y_Feature_Engineering.ipynb), [`05_Reduccion_de_Dimensionalidad_y_Seleccion_de_Features.ipynb`](./05_Reduccion_de_Dimensionalidad_y_Seleccion_de_Features.ipynb) y [`06_Extraccion_de_Features_PCA.ipynb`](./06_Extraccion_de_Features_PCA.ipynb)

---

## 1. Resumen Ejecutivo y Embudo de Transformación

A partir de los hallazgos del EDA ([`03_EDA_Visualizacion_y_Planteo_ML.ipynb`](./03_EDA_Visualizacion_y_Planteo_ML.ipynb)), esta segunda etapa transforma el dataset clínico bruto en un conjunto de entrenamiento y evaluación limpio, libre de sesgos (*data leakage*), balanceado y de baja dimensionalidad para predecir la **readmisión hospitalaria temprana (`<30` días)**.

### Embudo del Dataset (Registros y Dimensionalidad)

| Etapa del Pipeline | Registros (`Train` / `Test`) | Variables Completas | Columnas Finales | Hito / Decisión Clave |
| :--- | :---: | :---: | :---: | :--- |
| **0. Dataset Bruto Original** | `101.766` encuentros | 49 (+1 target) | `>900` *(si OHE bruto)* | Datos de 130 hospitales de EE. UU. (1999–2008). |
| **1. Cohorte Válida + Split `70/30`** | `48.972` Train / `20.988` Test | 43 (+1 target) | — | `69.973` primeros encuentros sin fallecidos/*hospice* $\to$ `69.960` tras quitar 13 filas MCAR. |
| **2. Preprocesamiento y Feature Eng. (NB 04)** | `48.972` Train / `20.988` Test | 36 (+1 target) | 69 *(con OHE)* | Nulos tratados, outliers por KNN ($K=3$), 5 features nuevos, discretización clínica y cuantiles. |
| **3. Selección de Features Pre-Encoding (NB 05)** | `48.972` Train / `20.988` Test | **19** (+1 target) | 49 *(con OHE)* | Eliminación de 17 features (redundantes o $p > 0,05$) evaluando variables completas sin fragmentar. |
| **4. Codificación Compacta + Balanceo Híbrido** | **`20.000` Train** / `20.988` Test | **19** (+1 target) | **22** | *Frequency Encoding* en diagnósticos y especialidad + Balanceo Híbrido Conservador ($1:1$, $H=1,000$ bit). |
| **5. Extracción de Features con PCA (NB 06)** | **`20.000` Train** / `20.988` Test | — *(ortogonal)* | **17 PCs** (+1 target) | Retiene **$90,49\%$ de la varianza total**, descarta `PC18–PC22` ($9,51\%$, colinealidad residual). |

---

## 2. Principio Rector contra *Data Leakage* y Orden Estratégico del Pipeline

Todas las transformaciones con parámetros aprendidos ($\mu, \sigma, \min, \max, P_{99}$, cuantiles `pd.qcut`, imputador KNN, frecuencias de *Frequency Encoding*, codificadores `OrdinalEncoder`/`OneHotEncoder` y balanceo) se ajustan **exclusivamente sobre el `Train Set` (`70%`)** y se transfieren sin modificación al `Test Set` (`30%`).

```mermaid
flowchart LR
    A["0. Cohorte Válida<br/>69.980 pacientes"] --> B["Split Estratificado<br/>70% Train / 30% Test"]
    B --> C["1. Nulos<br/>2. Outliers KNN (K=3)"]
    C --> D["3. Feature Eng.<br/>4. Discretización"]
    D --> E["Selección de Features<br/>(36 -> 19 variables completas)"]
    E --> F["5. Encoding Compacto<br/>(Frequency + Ordinal + OHE)"]
    F --> G["6. Escalamiento<br/>(Z-Score + MinMax)"]
    G --> H["7. Balanceo Híbrido<br/>(20.000 Train 1:1)"]
    H --> I["8. Extracción PCA<br/>(22 -> 17 PCs | 90.5% var)"]
```

> **Decisión clave de arquitectura:** Ubicar la **Selección de Features después de Discretizar y antes de Codificar** evita que *One-Hot Encoding* divida una variable nominal en múltiples columnas *dummy* y distorsione sus $p$-valores individuales.

---

## 3. Parte I — Preprocesamiento, Limpieza y Feature Engineering (Notebook 04)

### 3.1. Depuración Inicial y Tratamiento de Valores Faltantes
- **Exclusión estructural**: Se retuvo únicamente el **primer encuentro por `patient_nbr`** (independencia estadística entre `Train` y `Test`), se excluyeron fallecidos y derivados a *hospice* (`discharge_disposition_id` $\in \{11, 13, 14, 19, 20, 21\}$) y se eliminaron 6 columnas descartadas en el EDA: `encounter_id`, `patient_nbr`, `weight` (96% nulo), `payer_code` (43% nulo), `examide` y `citoglipton` ($H = 0$).
- **Imputación según mecanismo de ausencia**:

| Variable(s) | Mecanismo / Proporción | Acción Aplicada |
| :--- | :--- | :--- |
| `gender == 'Unknown/Invalid'`, `diag_1 == '?'` | MCAR marginal ($0,02\%$, 13 filas) | Eliminación de las 13 filas. |
| `race` ($2,7\%$), `medical_specialty` ($48,1\%$) | MAR / MNAR | Imputación explícita como categoría `"Missing"` (Tabla 3 de *Strack et al., 2014*). |
| `diag_2` ($0,4\%$), `diag_3` ($1,7\%$) | Faltante estructural (sin 2do/3er diagnóstico) | Conservación de columnas e imputación con `"No_Secondary_Diag"`. |
| Códigos nulos en `admission_type_id`, `admission_source_id`, `discharge_disposition_id` | Faltante administrativo | Absorción en categoría `"Otherwise"` al agrupar. |
| `A1Cresult`, `max_glu_serum` | Estudio no solicitado | Conservación de la categoría `"None"`. |

---

### 3.2. Tratamiento de Outliers: Comparativa `KNN (K=3)` vs. `Media` vs. `Capping P99`
Para los valores extremos superiores al percentil **$P_{99,\text{train}}$** en las 6 variables de conteo con cola pesada (`num_medications`, `num_lab_procedures`, `number_inpatient`, `number_emergency`, `number_outpatient`, `number_diagnoses`), se compararon tres técnicas mediante sus histogramas Antes vs. Después:

![Evaluación visual de outliers: Original vs KNN vs Media vs Capping](../figuras/nb04_01_outliers_knn_vs_mean_vs_capping_histograms.png)

- **Capping en $P_{99}$**: Genera un escalón/pico artificial en el último bin (`43` en medicamentos, `5` en internaciones).
- **Imputación por Media**: Deforma el centro de la distribución ignorando el perfil clínico del paciente.
- **Imputación Multivariada por KNN ($K=3$) [ADOPTADA]**: Escalando previamente con `MinMaxScaler` en `Train`, imputa cada extremo a partir de los 3 pacientes clínicamente más similares, **conservando la caída suave y natural de la cola derecha**.

---

### 3.3. Creación de Nuevos Features (*Feature Engineering*)
Se construyeron 5 variables determinísticas y se validó su capacidad discriminativa sobre `Train`:

![Validación empírica de los nuevos features en Train](../figuras/nb04_02_engineered_features_validation.png)

1. **`otros_farmacos`**: Colapsa los **13 fármacos con Entropía $H < 0,10$** en una sola variable ordinal (`No`, `Down`, `Steady`, `Up`), eliminando esas 13 columnas ralas y manteniendo los 8 fármacos principales.
2. **`hba1c_treatment_group`**: Replica los 4 grupos clínicos de *Strack et al. (2014)* (`No_Test`, `Normal_or_Mod`, `High_Not_Changed`, `High_Changed`).
3. **`total_prior_visits`**: Suma de `inpatient + emergency + outpatient` (inspirado en el índice clínico LACE); muestra monotonía creciente de readmisión del $8,0\%$ (0 visitas) al $21,8\%$ (5+ visitas).
4. **`num_active_diabetes_meds`**: Cantidad de fármacos antidiabéticos activos ($\neq \text{'No'}$), separando tratamiento diabético específico de la polimedicación general.
5. **`meds_per_day`**: Cociente `num_medications / time_in_hospital` para desacoplar su correlación ($\rho = +0,46$).

---

### 3.4. Discretización de Edad (`age`) y Agrupación Clínica de Alta Cardinalidad
Para reducir los 10 decenios de `age`, se contrastó el criterio del paper (`<=30`, `30-60`, `>60`) frente a la discretización por cuantiles (`pd.qcut` en `Train`):

![Comparación de discretización de edad: Paper vs Cuantiles](../figuras/nb04_03_age_discretization_paper_vs_quantiles.png)

- **Decisión**: Los terciles calculados por **`pd.qcut(age_mid, q=3)` en `Train`** fijan cortes en `55` y `75` años (**`Q1: [0-60)`** con $33,8\%$, **`Q2: [60-80)`** con $47,8\%$ y **`Q3: [80-100)`** con $18,4\%$ —frente a solo $2,6\%$ en $\le 30$ del paper—) y capturan un gradiente monótono de riesgo en `Train` de **$7,17\% \to 9,51\% \to 10,86\%$** *(nota: si se cortara manualmente en `60` y `70` años `[0-60) / [60-70) / [70-100)`, las tasas serían $7,2\% \to 8,7\% \to 10,5\%$; el corte automático `pd.qcut` separa específicamente a los $\ge 80$ años, logrando mayor poder discriminativo $\chi^2 = 113,3$)*.
- **Agrupaciones clínicas (Tablas 2 y 3 del paper)**: `diag_1/2/3` ($>700$ códigos ICD-9 $\to$ 9 grupos clínicos + `No_Secondary_Diag`), `medical_specialty` ($84 \to 6$ grupos), `discharge_disposition_id` (`Home` vs. `Otherwise`), `admission_source_id` (`Emergency_Room`, `Referral`, `Otherwise`), `admission_type_id` (`Emergency_Urgent`, `Elective`, `Otherwise`) y `race` (`Caucasian`, `AfricanAmerican`, `Other`, `Missing`).

---

### 3.5. Definición del Target Binario, Escalamiento y Balanceo Híbrido
- **Target Binario Definitivo (`y = target_bin` $\in \{0, 1\}$)**: `1` si `readmitted == '<30'` ($8,97\%$) y `0` si `readmitted in {'NO', '>30'}` ($91,03\%$). Se descartó usar 3 clases porque `'NO'` y `'>30'` representan el mismo desenlace clínico exitoso al alta y el formato `{0, 1}` es simultáneamente discreto entero y acotado en $[0, 1]$.
- **Escalamiento diferenciado según Test de Normalidad en `Train`**:

![Test de normalidad Q-Q Plot y comparación de escalamiento](../figuras/nb04_04_scaling_normality_and_comparison.png)

  - **`StandardScaler` (Z-Score)** para `num_lab_procedures` (única variable cuasi-normal: $\text{Skew} = -0,23$, $\text{Kurt} = -0,32$, Q-Q plot lineal).
  - **`MinMaxScaler` ($[0, 1]$)** para las demás variables numéricas asimétricas y todas las variables categóricas ordinales.
- **Balanceo del `Train Set` (Enfoque Híbrido Conservador)**:

![Balanceo Híbrido Conservador Antes vs Después en Train](../figuras/nb04_05_class_balancing_comparison.png)

  - En `Train` original ($48.972$ filas, ratio $10,15 : 1$, Entropía $H = 0,435$ bits), se aplica **SMOTE moderado** sobre la clase `1 (<30d)` ($4.392 \to 10.000$, solo $5.608$ sintéticas) + **Random Undersampling** sobre la clase `0` ($44.580 \to 10.000$), logrando **`20.000` muestras balanceadas ($1:1$, $H = 1,000$ bit)** sin crear un exceso de datos artificiales y manteniendo `Test` intacto.

---

## 4. Parte II — Reducción de Dimensionalidad y Selección de Features (Notebook 05)

### 4.1. Criterios (A) y (B): Detección de Redundancias (*Feature–Feature*)
Se evaluaron las **36 variables completas** sobre `Train` aplicando estrictamente la medida de asociación correspondiente a cada combinación de tipos: **Spearman** (Num–Num), **Phi** (Bin–Bin), **Kendall Tau-b** (Ord–Ord y Num–Ord), **Punto-Biserial** (Num–Bin), **Eta²** (Num–Nom) y **Cramér's V** (Nom–Nom / Nom–Bin / Nom–Ord / Bin–Ord).

![Matrices de asociación Feature-Feature para detección de redundancias](../figuras/nb05_01_feature_feature_redundancy.png)

| Par Redundante Detectado | Tipo de Par | Medida Exacta | Valor | Decisión |
| :--- | :---: | :---: | :---: | :--- |
| `age_quantile_grp` $\leftrightarrow$ `age_paper_grp` | Ord – Ord | Kendall Tau-b ($\tau_b$) | **0,83** | Se conserva `age_quantile_grp` (mayor $\chi^2$ y MI). |
| `A1Cresult` $\leftrightarrow$ `hba1c_treatment_group` | Nom – Ord | Cramér's V | **0,82** | Se descarta `A1Cresult` ($p = 0,53$). |
| `num_active_diabetes_meds` $\leftrightarrow$ `diabetesMed` / `change` | Num – Bin | Punto-Biserial ($|r_{pb}|$) | **0,70** | Se conservan `insulin` y `diabetesMed`. |
| `meds_per_day` $\leftrightarrow$ `time_in_hospital` | Num – Num | Spearman ($|\rho|$) | **0,70** | Se descarta `meds_per_day` ($MI = 0$). |
| `total_prior_visits` $\leftrightarrow$ `number_outpatient` / `inpatient` | Num – Num | Spearman ($|\rho|$) | **0,69 / 0,62** | Se conservan `number_inpatient` y `number_emergency`. |
| `change` $\leftrightarrow$ `insulin` / `diabetesMed` | Bin – Ord / Bin | Cramér's V / Phi | **0,61 / 0,51** | Se descarta `change` (menor $\chi^2$). |
| `adm_source_grp` $\leftrightarrow$ `adm_type_grp` | Nom – Nom | Cramér's V | **0,53** | Se conserva `adm_source_grp` (mejor $p$-valor). |

---

### 4.2. Criterios (C) y (D): Control de *Leakage*, Relevancia Predictiva y Efecto One-Hot
- **Control de *Data Leakage* (Criterio C)**: Evaluando cada variable contra el target binario (`Punto-Biserial` para numéricas, `Phi` para binarias y `Cramér's V` para nominales/ordinales), el máximo valor es $\phi = 0,096$ (`discharge_grp`) y $|r_{pb}| = 0,079$ (`number_inpatient`), confirmando **0% de fuga de datos**.
- **Verificación de Supuestos de ANOVA y Advertencia One-Hot**:

![Verificación de supuestos ANOVA y efecto de fragmentación One-Hot en diag_1_grp](../figuras/nb05_02_anova_assumptions_and_onehot_warning.png)

  - **Supuestos ANOVA**: Las variables de conteo como `number_inpatient` son fuertemente asimétricas intra-grupo (solo `num_lab_procedures` es simétrica), por lo que es indispensable complementar ANOVA con **Información Mutua (MI)**.
  - **Demostración empírica del efecto One-Hot**: `diag_1_grp` evaluado como variable completa tiene $\chi^2 = 59,43$ ($p = 6,0 \times 10^{-10}$); al dividirlo en 9 columnas *dummy*, **5 de las 9 columnas quedan con $p > 0,05$**, validando la decisión de seleccionar features antes de aplicar One-Hot.

- **Ranking Comparativo Normalizado [0, 1] (`ANOVA_F`, `Chi² Completo` y `MI`)**:

![Heatmap comparativo normalizado de relevancia predictiva](../figuras/nb05_03_predictive_relevance_heatmap.png)

  - **Top Predictores Confirmados**: `discharge_grp` ($\chi^2 = 454,1$, $p = 9 \times 10^{-101}$), `number_inpatient` ($F = 304,0$, $p = 7 \times 10^{-68}$), `time_in_hospital` ($F = 178,1$), `age_quantile_grp` ($\chi^2 = 113,3$), `number_diagnoses` ($F = 91,1$), `num_medications` ($F = 77,6$), `diag_1_grp` ($\chi^2 = 59,4$), `diag_3_grp` ($\chi^2 = 49,2$), `diag_2_grp` ($\chi^2 = 41,5$) e `insulin` ($\chi^2 = 36,1$).
  - **Descartadas por irrelevancia ($p > 0,05$ y $MI \approx 0$)**: `num_procedures` ($p=0,49$), `gender` ($p=0,43$), `glimepiride` ($p=0,87$), `rosiglitazone` ($p=0,75$), `pioglitazone` ($p=0,51$), `otros_farmacos` ($p=0,27$), `glyburide` ($p=0,18$), `max_glu_serum` ($p=0,11$) y `race_grp` ($MI = 0,0001$, además evita sesgo demográfico).
  - **Excepción justificada por criterio de dominio (`hba1c_treatment_group`, $\chi^2 p = 0,098$)**: Aunque a nivel univariado marginal supera el umbral $0,05$ (`High_Changed`: $8,6\%\text{–}9,0\%$ vs. `High_Not_Changed`: $7,2\%\text{–}7,4\%$), **se conserva deliberadamente** porque los filtros univariados no detectan interacciones: tal como demuestran *Strack et al. (2014, Fig. 1)* y verificamos en la cohorte, su efecto protector actúa **condicionado al diagnóstico primario (`diag_1 == Diabetes`)** (`10,2%` sin test vs. `4,8%–6,7%` con test), y además constituye el eje dominante de `PC2` (`8,4%` de varianza en PCA).

---

### 4.3. Codificación Compacta con *Frequency Encoding* y Dataset Final (22 Columnas)
Tras reducir de **36 a 19 variables completas**, aplicar One-Hot Encoding a las 6 nominales generaba **49 columnas** (31 solo para `diag_1/2/3_grp` y `specialty_grp`). Para comprimir sin colisiones de hash ni *target leakage*:
- Se aplicó **Frequency Encoding** (frecuencias relativas aprendidas en `Train` y mapeadas a `Test`) a **`diag_1_grp`, `diag_2_grp`, `diag_3_grp` y `specialty_grp`**, convirtiendo 31 columnas en **4 columnas numéricas en $[0, 1]$** que embeben la prevalencia clínica.
- Se conservó **One-Hot (`drop='first'`)** solo para `adm_source_grp` (2 cols) y `hba1c_treatment_group` (3 cols).

**Resultado Final Listo para Modelado / PCA:**
- **`X_train_final` / `y_train_final`**: **`20.000 filas x 22 columnas`** (balanceado 1:1, $H = 1,000$ bit).
- **`X_test_red` / `y_test`**: **`20.988 filas x 22 columnas`** (distribución real intacta, 0% *data leakage*).
- **Reducción dimensional neta**: De **69 columnas** (Notebook 04) $\to$ **22 columnas finales** (**-68%**).

---

### 4.4. Parte III — Extracción de Features con PCA ($22 \to 17$ Componentes Principales, Notebook 06)

- **Posición exacta en el flujo**: A diferencia de la **Selección de Features** (que se ejecuta *antes* de codificar usando tablas de contingencia), **PCA se aplica obligatoriamente *después* de la codificación y estandarización** (`StandardScaler`: $\mu = 0, \sigma = 1$ ajustado solo en `Train`), porque necesita calcular medias, matriz de covarianza y combinaciones lineales sobre una matriz puramente numérica.
- **Criterio de corte ($K = 17 \to 90,50\%$ de varianza)**: Sobre las **22 columnas codificadas** del Notebook 05, retenemos los primeros **$K = 17$ componentes principales (`90,50%` de varianza acumulada)** y descartamos las **5 componentes de menor energía (`PC18` a `PC22`, que juntas solo explican el `9,50%`)**.

![Scree Plot y Curva de Varianza Acumulada con corte en K=17](../figuras/nb06_01_pca_scree_and_cumulative_variance.png)

| Grupo de Componentes | Varianza | Interpretación Clínica / Técnica (según *Loadings*) |
| :--- | :---: | :--- |
| **`PC1` (Conservada)** | **10,5%** | **Complejidad de la internación**: `time_in_hospital` ($+0,45$), `num_medications` ($+0,43$), `num_lab_procedures` ($+0,38$), `number_diagnoses` ($+0,30$). |
| **`PC2` (Conservada)** | **8,4%** | **Medición y control de `HbA1c`**: `hba1c_treatment_group_No_Test` ($+0,61$) vs. `Normal_or_Mod` ($-0,50$) y `High_Not_Changed` ($-0,32$). |
| **`PC3` (Conservada)** | **7,6%** | **Esquema antidiabético**: `diabetesMed_yes` ($+0,53$), `insulin_ord` ($+0,41$), `metformin_ord` ($+0,34$). |
| **`PC4`–`PC17` (Conservadas)** | **64,0%** | Señal ortogonal propia de diagnósticos (`_freq`), especialidad, edad, destino de alta e historial previo. |
| **`PC18`–`PC22` (Descartadas)** | **9,5%** | **Colinealidad residual**: `PC22` ($0,8\%$) absorbe dummies OHE de `hba1c`; `PC21` ($1,6\%$) el vínculo `diabetesMed` $\leftrightarrow$ `insulin`; `PC19–PC20` la correlación `estadía` $\leftrightarrow$ `meds`/`lab`; `PC18` ($2,8\%$) el contraste `discharge_home` $\leftrightarrow$ `edad`. |

![Loadings de PC1-PC3 vs componentes descartadas PC18-PC22](../figuras/nb06_02_pca_loadings_and_contributions.png)

- **Salida final lista para Machine Learning (sin codificación posterior)**: Las 17 componentes (`PC1` a `PC17`) son variables numéricas continuas ortogonales listas para entrar directo a cualquier algoritmo:
  - **`df_train_pca`**: **`20.000 filas x 17 PCs + target_bin`** (balanceado 1:1).
  - **`df_test_pca`**: **`20.988 filas x 17 PCs + target_bin`** (proyectado con los ejes de `Train`, 0% *data leakage*).
  - **Reducción dimensional total**: De **69 columnas** (Notebook 04) $\to$ **22 columnas** (Selección + *Frequency Encoding*, `-68%`) $\to$ **17 componentes principales** (`-75%`).

![Biplot PC1 vs PC2 en Train y Test](../figuras/nb06_03_pca_biplot_train_test.png)

---

## 5. Bloques y Datos Clave Listos para la Infografía Final

Para alimentar el diseño de la infografía del Trabajo Integrador, se estructuran **5 bloques visuales**:

1. **Bloque KPI — Embudo Completo del Dataset**:
   - **Registros**: `101.766` brutos $\to$ `69.960` pacientes únicos elegibles (`48.972` Train / `20.988` Test) $\to$ **`20.000` muestras balanceadas en Train** (`10k + 10k`).
   - **Dimensionalidad**: `49` atributos originales $\to$ `69` cols (OHE, NB 04) $\to$ **`22` cols** (Selección pre-encoding + *Frequency Encoding*, `-68%`) $\to$ **`17` PCs con PCA** (`90,49%` varianza, **`-75%`**).
2. **Bloque Decisiones de Preprocesamiento (3 Mini-Gráficos)**:
   - *Outliers*: **KNN ($K=3$)** vence a Media y Capping $P_{99}$ conservando colas naturales (`nb04_01`).
   - *Edad*: **Cuantiles `pd.qcut` (`[0-60)`, `[60-80)`, `[80-100)`)** equilibran grupos y revelan escalón de riesgo **$7,17\% \to 9,51\% \to 10,86\%$** (`nb04_03`).
   - *Balanceo*: **Híbrido Conservador** lleva la Entropía de $0,435$ bits a $1,000$ bit creando solo $5.608$ sintéticas (`nb04_05`).
3. **Bloque Hallazgo Metodológico (Selección ANTES de One-Hot vs. PCA DESPUÉS)**:
   - Mostrar Panel 3 de `nb05_02`: `diag_1_grp` completo tiene $p = 6 \times 10^{-10}$, pero en One-Hot 5 de 9 columnas pierden significancia ($p > 0,05$).
   - Contrastar: **Selección de Features** va *antes* de codificar; **PCA** va *después* de codificar y estandarizar.
4. **Bloque Top Predictores y *Frequency Encoding***:
   - Top 5 de `nb05_03`: **1. Destino de alta (`discharge_grp`)**, **2. Internaciones previas (`number_inpatient`)**, **3. Días de internación (`time_in_hospital`)**, **4. Cantidad de diagnósticos (`number_diagnoses`)** y **5. Edad por cuantiles (`age_quantile_grp`)**, más el ahorro de **31 $\to$ 4 columnas** con **Frequency Encoding**.
5. **Bloque Cierre — Extracción con PCA ($K = 17$, `90,5%` varianza)**:
   - Usar `nb06_01` (Scree Plot con corte rojo en `K=17`) + los 3 ejes clínicos principales (`PC1`: complejidad clínica, `PC2`: control HbA1c, `PC3`: medicación) y el descarte de `PC18–PC22` (colinealidad residual).
