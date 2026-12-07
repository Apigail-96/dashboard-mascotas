
import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pathlib import Path

# ==========================================
# CONFIGURACION GENERAL
# ==========================================

st.set_page_config(
    page_title="Cuidado de mascotas",
    page_icon="🐾",
    layout="wide"
)

st.title("🐾 Análisis de hábitos de cuidado de mascotas")
st.caption("Proyecto integrador | Análisis y Exploración de Datos")

DB_PATH = Path(__file__).parent / "proyecto_mascotas_publico.db"


@st.cache_resource
def conectar():
    return duckdb.connect(str(DB_PATH), read_only=True)


con = conectar()


@st.cache_data
def cargar_tabla(nombre):
    tablas = con.execute("SHOW TABLES").df()["name"].tolist()
    if nombre not in tablas:
        return pd.DataFrame()
    return con.execute(f'SELECT * FROM "{nombre}"').df()


raw = cargar_tabla("datos_raw")
sucios = cargar_tabla("datos_raw_sucios")
imputados = cargar_tabla("datos_imputados")
limpios = cargar_tabla("datos_limpios")
preparados = cargar_tabla("datos_preparados")
segmentados = cargar_tabla("datos_segmentados")

if limpios.empty:
    st.error("No se encontró la tabla datos_limpios en la base de datos.")
    st.stop()


# ==========================================
# FILTRO GENERAL
# ==========================================

st.sidebar.title("🐾 Navegación")

seccion = st.sidebar.radio(
    "Selecciona una sección:",
    [
        "Inicio",
        "Unidad 1. Datos",
        "Unidad 2. Análisis exploratorio",
        "Unidad 3. Limpieza",
        "Unidad 4. Inferencia",
        "Unidad 5. K-means",
        "Conclusiones"
    ]
)

tipos = sorted(limpios["tipo_mascota"].dropna().unique().tolist())

tipo_seleccionado = st.sidebar.multiselect(
    "Filtrar por tipo de mascota:",
    tipos,
    default=tipos
)

df = limpios[
    limpios["tipo_mascota"].isin(tipo_seleccionado)
].copy()

st.sidebar.divider()
st.sidebar.caption("Datos simulados para fines académicos.")


# ==========================================
# INICIO
# ==========================================

if seccion == "Inicio":

    st.header("Presentación del proyecto")

    st.markdown("""
    Este proyecto analiza los hábitos de cuidado de mascotas
    mediante técnicas de análisis y exploración de datos.

    Se estudian principalmente dos variables:

    - **Visitas veterinarias:** cantidad de visitas realizadas al año.
    - **Gasto mensual:** dinero destinado a alimentación,
      higiene y cuidados, expresado en pesos mexicanos.

    También se considera el tipo de mascota para explorar
    diferencias entre grupos y reconocer patrones de cuidado.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Registros originales", len(raw))
    c2.metric("Registros limpios", len(limpios))
    c3.metric("Tipos de mascota", limpios["tipo_mascota"].nunique())

    st.subheader("Vista general de los datos")

    st.caption("""
    Las siguientes gráficas ofrecen una primera aproximación
    al comportamiento de las visitas veterinarias y los gastos
    mensuales de los dueños de mascotas.
    """)

    a, b = st.columns(2)

    with a:
        st.markdown("""
        **Distribución de visitas veterinarias**

        Permite observar cuántas veces al año los dueños llevan
        a sus mascotas al veterinario y qué frecuencias son
        más comunes.
        """)

        fig = px.histogram(
            limpios,
            x="visitas_veterinario",
            color="tipo_mascota",
            title="Distribución de visitas veterinarias",
            barmode="overlay"
        )
        st.plotly_chart(fig, use_container_width=True)

    with b:
        st.markdown("""
        **Gasto mensual por tipo de mascota**

        Compara los gastos destinados al cuidado de gatos,
        perros y otras mascotas, permitiendo observar
        diferencias en su distribución.
        """)

        fig = px.box(
            limpios,
            x="tipo_mascota",
            y="gasto_mensual",
            color="tipo_mascota",
            title="Gasto mensual por tipo de mascota"
        )
        st.plotly_chart(fig, use_container_width=True)

   
# ==========================================
# SECCION: PRIVACIDAD Y CIFRADO
# ==========================================

with st.expander(
    "🔐 Privacidad y protección de datos",
    expanded=False
):

    st.subheader("Protección de información privada")

    st.write("""
    Este proyecto incorpora un mecanismo de cifrado
    para proteger la información personal simulada
    de los dueños de mascotas.

    Los datos personales no se muestran en texto
    legible dentro del dashboard.
    """)

    st.markdown("### ¿Qué información se protege?")

    st.write("""
    - Nombre del dueño.
    - Número telefónico.
    - Correo electrónico.
    - Dirección.
    - Nombre de la mascota.
    """)

    st.markdown("### Método de protección")

    st.write("""
    Se utiliza el algoritmo Fernet de la biblioteca
    Cryptography de Python.

    La información se convierte en texto cifrado
    mediante una clave secreta que se almacena
    separada de la base de datos pública.
    """)

    # Consultar tabla cifrada.
    privados_cifrados = cargar_tabla(
        "datos_privados_cifrados"
    )

    if not privados_cifrados.empty:

        st.metric(
            "Registros con información cifrada",
            len(privados_cifrados)
        )

        st.markdown("### Ejemplo de información cifrada")

        st.caption(
            "Los siguientes valores son textos cifrados, "
            "no contienen los datos personales en texto legible."
        )

        st.dataframe(
            privados_cifrados[
                ["id_dueno", "datos_cifrados"]
            ].head(5),
            use_container_width=True,
            hide_index=True
        )

        st.success(
            "La información privada está almacenada "
            "en formato cifrado en la base pública."
        )

    else:

        st.warning(
            "No se encontraron registros cifrados."
        )

    st.info("""
    Los análisis estadísticos utilizan las variables
    de cuidado de mascotas, sin necesitar mostrar
    los datos personales de los propietarios.
    """)

    # ==========================================
    # DATOS UTILIZADOS
    # ==========================================

    st.subheader("Datos utilizados")

    st.caption("""
    Se muestra una pequeña vista de los registros utilizados
    en el análisis. Se omite el identificador del dueño
    para presentar únicamente las variables de estudio.
    """)

    datos_visibles = limpios.drop(
        columns=["id_dueno"],
        errors="ignore"
    )

    st.dataframe(
        datos_visibles.head(10),
        use_container_width=True
    )


# ==========================================
# UNIDAD 1: DATOS
# ==========================================

elif seccion == "Unidad 1. Datos":

    st.header("Unidad 1. Obtención y estructura de los datos")

    st.markdown("""
    En esta unidad se construyó un conjunto de datos
    simulado sobre los hábitos de cuidado de mascotas.
    Se identificaron sus variables y se organizó la
    información para realizar los análisis posteriores.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Registros", len(raw))
    c2.metric("Variables", len(raw.columns))
    c3.metric("Tipos de mascota", raw["tipo_mascota"].nunique())

    st.subheader("Estructura del conjunto de datos")

    st.caption("""
    Esta tabla describe la estructura del conjunto de datos.
    Muestra el nombre de cada variable, su tipo de dato
    y la cantidad de valores diferentes que contiene.
    """)

    estructura = pd.DataFrame({
        "Variable": raw.columns,
        "Tipo de dato": raw.dtypes.astype(str).values,
        "Valores únicos": [raw[col].nunique() for col in raw.columns]
    })

    st.dataframe(estructura, use_container_width=True)

    st.subheader("Datos originales")

    st.caption("""
    Se presentan los registros originales antes de aplicar
    los procesos de limpieza y preparación. Cada fila
    representa un dueño de mascota.
    """)

    st.dataframe(raw, use_container_width=True)

    st.download_button(
        "Descargar datos originales CSV",
        raw.to_csv(index=False).encode("utf-8"),
        "datos_originales.csv",
        "text/csv"
    )


# ==========================================
# UNIDAD 2: ANALISIS EXPLORATORIO
# ==========================================

elif seccion == "Unidad 2. Análisis exploratorio":

    st.header("Unidad 2. Análisis exploratorio de datos")

    st.markdown("""
    En esta unidad se exploran los datos mediante estadísticas
    descriptivas y representaciones gráficas.

    El objetivo es conocer cómo se comportan las visitas
    veterinarias y los gastos mensuales, identificar patrones
    y observar posibles relaciones entre las variables.
    """)

    variables = ["visitas_veterinario", "gasto_mensual"]

    estadisticas = df[variables].describe().T
    estadisticas["mediana"] = df[variables].median()
    estadisticas["moda"] = [
        df[col].mode().iloc[0] for col in variables
    ]
    estadisticas["rango"] = (
        df[variables].max() - df[variables].min()
    )

    st.subheader("Estadísticas descriptivas")

    st.caption("""
    Las medidas descriptivas resumen el comportamiento de las
    visitas veterinarias y los gastos mensuales. Permiten conocer
    sus promedios, valores centrales, dispersión y extremos.
    """)

    st.dataframe(estadisticas, use_container_width=True)

    a, b = st.columns(2)

    with a:

        st.markdown("**Frecuencia de visitas veterinarias**")

        st.caption("""
        Este histograma muestra cuántos dueños registran cada
        cantidad de visitas al veterinario durante el año.
        Las barras más altas representan las frecuencias
        que aparecen con mayor frecuencia en los datos.
        """)

        fig = px.histogram(
            df,
            x="visitas_veterinario",
            color="tipo_mascota",
            title="Frecuencia de visitas veterinarias",
            marginal="box"
        )

        st.plotly_chart(fig, use_container_width=True)

    with b:

        st.markdown("**Distribución del gasto mensual**")

        st.caption("""
        Este histograma agrupa los gastos mensuales en intervalos.
        Permite observar en qué cantidades se concentra
        la mayor parte de los dueños de mascotas.
        """)

        fig = px.histogram(
            df,
            x="gasto_mensual",
            color="tipo_mascota",
            title="Distribución del gasto mensual",
            marginal="box"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Comparación del gasto")

    st.caption("""
    Este diagrama de caja compara los gastos mensuales de gatos,
    perros y otras mascotas. La línea central representa
    la mediana, las cajas muestran la distribución central
    de los datos y los puntos permiten observar los registros
    individuales y posibles valores atípicos.
    """)

    fig = px.box(
        df,
        x="tipo_mascota",
        y="gasto_mensual",
        color="tipo_mascota",
        points="all"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matriz de correlación")

    st.caption("""
    La matriz permite observar la dirección y fuerza de la
    relación lineal entre las visitas al veterinario y el gasto
    mensual. Los valores cercanos a 1 indican una relación
    positiva fuerte; los cercanos a -1, una relación negativa
    fuerte; y los cercanos a 0, una relación lineal débil.
    """)

    corr = df[variables].corr()

    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlación entre variables"
    )

    st.plotly_chart(fig, use_container_width=True)

    valor_corr = corr.iloc[0, 1]

    if valor_corr > 0:
        st.info(
            f"**Interpretación:** se observa una relación positiva "
            f"entre las variables, con un coeficiente de "
            f"{valor_corr:.4f}. En general, cuando aumentan las "
            f"visitas veterinarias, también tiende a aumentar "
            f"el gasto mensual."
        )
    elif valor_corr < 0:
        st.info(
            f"**Interpretación:** se observa una relación negativa "
            f"entre las variables, con un coeficiente de "
            f"{valor_corr:.4f}. En general, cuando una variable "
            f"aumenta, la otra tiende a disminuir."
        )
    else:
        st.info(
            "No se observa una relación lineal entre las variables."
        )

    st.caption("""
    Importante: la correlación muestra una asociación entre
    variables, pero no demuestra que una sea la causa de la otra.
    """)


# ==========================================
# UNIDAD 3: LIMPIEZA
# ==========================================

elif seccion == "Unidad 3. Limpieza":

    st.header("Unidad 3. Limpieza y preparación de datos")

    st.markdown("""
    En esta unidad se introdujeron valores faltantes y datos
    atípicos para aplicar procedimientos de limpieza, imputación
    y tratamiento de valores extremos.

    El objetivo es obtener información más consistente
    y preparar las variables para los análisis posteriores.
    """)

    if not sucios.empty:

        st.subheader("Datos con valores faltantes y anomalías")

        st.caption("""
        Se presentan los datos antes de la limpieza. En esta etapa
        se identifican registros incompletos y posibles valores
        atípicos que pueden afectar los resultados estadísticos.
        """)

        st.dataframe(sucios.head(20), use_container_width=True)

        faltantes = pd.DataFrame({
            "Variable": sucios.columns,
            "Valores faltantes": sucios.isna().sum().values
        })

        st.subheader("Conteo de valores faltantes")

        st.caption("""
        Esta tabla indica cuántos valores vacíos existen en cada
        variable. Permite identificar dónde es necesario aplicar
        un procedimiento de imputación.
        """)

        st.dataframe(faltantes, use_container_width=True)

        fig = px.bar(
            faltantes,
            x="Variable",
            y="Valores faltantes",
            title="Valores faltantes por variable"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption("""
        Las barras representan la cantidad de datos faltantes
        en cada variable. Una barra más alta indica que esa
        columna contiene más información incompleta.
        """)

    if not imputados.empty:

        st.subheader("Datos después de la imputación")

        st.caption("""
        Se muestran los registros después de completar los valores
        faltantes mediante el procedimiento de imputación utilizado
        en el proyecto. Esto permite conservar los registros
        sin dejar vacíos en las variables tratadas.
        """)

        st.dataframe(imputados.head(10), use_container_width=True)

    st.subheader("Comparación antes y después de la limpieza")

    st.caption("""
    Se comparan los promedios de los datos con anomalías y los
    datos limpios. Esto permite observar cómo cambió el
    comportamiento de las variables después del tratamiento
    de los valores faltantes y atípicos.
    """)

    if not sucios.empty:

        comparacion = pd.DataFrame({
            "Con datos sucios": [
                sucios["visitas_veterinario"].mean(),
                sucios["gasto_mensual"].mean()
            ],
            "Datos limpios": [
                limpios["visitas_veterinario"].mean(),
                limpios["gasto_mensual"].mean()
            ]
        }, index=["Visitas veterinarias", "Gasto mensual"])

        st.dataframe(comparacion, use_container_width=True)

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name="Datos sucios",
            x=comparacion.index,
            y=comparacion["Con datos sucios"]
        ))

        fig.add_trace(go.Bar(
            name="Datos limpios",
            x=comparacion.index,
            y=comparacion["Datos limpios"]
        ))

        fig.update_layout(
            title="Promedios antes y después de la limpieza",
            barmode="group"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info("""
        **Interpretación:** las diferencias entre los promedios
        permiten observar cómo los valores extremos y los datos
        incompletos pueden modificar las estadísticas del conjunto
        de datos.
        """)

    st.subheader("Datos limpios")

    st.caption("""
    Este conjunto contiene los registros resultantes del proceso
    de limpieza. Se utiliza como base para realizar los análisis
    estadísticos y la segmentación posterior.
    """)

    st.dataframe(limpios, use_container_width=True)

    if not preparados.empty:

        st.subheader("Datos normalizados y estandarizados")

        st.caption("""
        Se presentan las variables transformadas a diferentes
        escalas. La normalización ajusta los valores a un intervalo,
        mientras que la estandarización los transforma considerando
        la media y la desviación estándar.

        Estos procedimientos facilitan la comparación entre
        variables con distintas magnitudes y ayudan a preparar
        los datos para algoritmos como K-means.
        """)

        st.dataframe(preparados.head(20), use_container_width=True)


# ==========================================
# UNIDAD 4: INFERENCIA
# ==========================================

elif seccion == "Unidad 4. Inferencia":

    st.header("Unidad 4. Inferencia estadística y regresión")

    st.markdown("""
    En esta unidad se aplican métodos estadísticos para estudiar
    diferencias y relaciones entre las variables.

    Se comparan los gastos mensuales de perros y gatos,
    se analiza la relación entre visitas veterinarias y gasto,
    y se construye un modelo de regresión lineal.
    """)

    perros = limpios[
        limpios["tipo_mascota"] == "Perro"
    ]["gasto_mensual"]

    gatos = limpios[
        limpios["tipo_mascota"] == "Gato"
    ]["gasto_mensual"]

    if len(perros) > 1 and len(gatos) > 1:

        levene = stats.levene(perros, gatos, center="median")
        igual_varianza = levene.pvalue > 0.05

        prueba_t = stats.ttest_ind(
            perros,
            gatos,
            equal_var=igual_varianza
        )

        diferencia = perros.mean() - gatos.mean()

        n1, n2 = len(perros), len(gatos)
        var1, var2 = perros.var(ddof=1), gatos.var(ddof=1)

        if igual_varianza:

            var_combinada = (
                ((n1 - 1) * var1 + (n2 - 1) * var2)
                / (n1 + n2 - 2)
            )

            error = np.sqrt(
                var_combinada * (1/n1 + 1/n2)
            )

            gl = n1 + n2 - 2

        else:

            error = np.sqrt(var1/n1 + var2/n2)

            gl = (
                (var1/n1 + var2/n2)**2
                /
                (
                    (var1/n1)**2/(n1-1)
                    + (var2/n2)**2/(n2-1)
                )
            )

        critico = stats.t.ppf(0.975, gl)
        inferior = diferencia - critico * error
        superior = diferencia + critico * error

        st.subheader("Prueba t para muestras independientes")

        st.caption("""
        Esta prueba compara el gasto mensual promedio de los dueños
        de perros y gatos. Su objetivo es determinar si la diferencia
        observada entre ambos grupos es estadísticamente significativa.
        """)

        c1, c2, c3 = st.columns(3)

        c1.metric("Promedio perros", f"${perros.mean():,.2f}")
        c2.metric("Promedio gatos", f"${gatos.mean():,.2f}")
        c3.metric("Valor p", f"{prueba_t.pvalue:.5f}")

        st.write(
            "**Método utilizado:**",
            "Student" if igual_varianza else "Welch"
        )

        st.write(f"**Prueba de Levene, valor p:** {levene.pvalue:.5f}")
        st.write(f"**Diferencia de medias:** ${diferencia:,.2f}")

        st.write(
            f"**Intervalo de confianza del 95 %:** "
            f"[${inferior:,.2f}, ${superior:,.2f}]"
        )

        if prueba_t.pvalue < 0.05:

            st.success(
                "Se rechaza H0: existe evidencia de una diferencia "
                "estadísticamente significativa entre los promedios."
            )

        else:

            st.info(
                "No se rechaza H0: no existe evidencia suficiente "
                "para afirmar que los promedios son diferentes."
            )

        st.caption("""
        **Interpretación:** un valor p menor a 0.05 proporciona
        evidencia para rechazar la hipótesis de igualdad de promedios.
        Si es mayor o igual a 0.05, no existe evidencia suficiente
        para afirmar que los promedios son diferentes.
        """)

        fig = px.box(
            limpios[
                limpios["tipo_mascota"].isin(["Perro", "Gato"])
            ],
            x="tipo_mascota",
            y="gasto_mensual",
            color="tipo_mascota",
            title="Comparación del gasto mensual"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption("""
        Este diagrama permite comparar visualmente la distribución
        de los gastos de perros y gatos. Complementa la prueba t
        al mostrar sus medianas, dispersión y posibles valores
        atípicos.
        """)

    else:

        st.warning("No hay suficientes registros de perros y gatos.")

    st.subheader("Correlación de Pearson")

    st.caption("""
    El coeficiente de Pearson mide la fuerza y dirección de la
    relación lineal entre las visitas al veterinario y el gasto
    mensual. Su resultado toma valores entre -1 y 1.
    """)

    x = limpios["visitas_veterinario"]
    y = limpios["gasto_mensual"]

    correlacion, p_corr = stats.pearsonr(x, y)

    c1, c2 = st.columns(2)

    c1.metric("Coeficiente de Pearson", f"{correlacion:.4f}")
    c2.metric("Valor p", f"{p_corr:.5f}")

    fig = px.scatter(
        limpios,
        x="visitas_veterinario",
        y="gasto_mensual",
        color="tipo_mascota",
        trendline="ols",
        title="Visitas veterinarias y gasto mensual"
    )

    st.plotly_chart(fig, use_container_width=True)

    if correlacion > 0:

        st.info(
            f"**Interpretación:** el coeficiente de Pearson es "
            f"{correlacion:.4f}. Se observa una relación positiva: "
            f"cuando aumentan las visitas veterinarias, el gasto "
            f"mensual tiende a aumentar."
        )

    elif correlacion < 0:

        st.info(
            f"**Interpretación:** el coeficiente de Pearson es "
            f"{correlacion:.4f}. Se observa una relación negativa "
            f"entre las variables."
        )

    else:

        st.info(
            "No se observa una relación lineal entre las variables."
        )

    st.caption("""
    Importante: la correlación indica una asociación estadística,
    pero no demuestra que una variable sea la causa de la otra.
    """)

    st.subheader("Regresión lineal OLS")

    st.caption("""
    La regresión lineal OLS estudia cómo cambia el gasto mensual
    en función de las visitas al veterinario. El modelo calcula
    una línea que representa la relación estimada entre ambas
    variables y permite realizar predicciones.
    """)

    X = sm.add_constant(
        limpios[["visitas_veterinario"]]
    )

    Y = limpios["gasto_mensual"]

    modelo = sm.OLS(Y, X).fit()

    st.write(
        f"**Intercepto:** {modelo.params.iloc[0]:.4f}"
    )

    st.write(
        f"**Pendiente:** {modelo.params.iloc[1]:.4f}"
    )

    st.write(f"**R² del modelo OLS:** {modelo.rsquared:.4f}")

    with st.expander("Ver resumen estadístico completo"):
        st.text(modelo.summary().as_text())

    st.subheader("Evaluación con datos de prueba")

    st.caption("""
    Se evalúa el desempeño de un modelo utilizando registros
    que no participaron en su entrenamiento. Las métricas
    permiten comparar los gastos reales con los estimados.
    """)

    X_train, X_test, y_train, y_test = train_test_split(
        limpios[["visitas_veterinario"]],
        Y,
        test_size=0.20,
        random_state=42
    )

    regresion = LinearRegression()
    regresion.fit(X_train, y_train)

    pred = regresion.predict(X_test)

    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    a, b, c = st.columns(3)

    a.metric("R²", f"{r2:.4f}")
    b.metric("MAE", f"${mae:,.2f}")
    c.metric("RMSE", f"${rmse:,.2f}")

    st.markdown("""
    **¿Qué significan estas métricas?**

    - **R²:** indica qué proporción de la variación del gasto
      puede explicar el modelo.
    - **MAE:** representa el error absoluto promedio de las
      predicciones, expresado en pesos.
    - **RMSE:** mide el error de predicción dando mayor peso
      a los errores grandes. También se expresa en pesos.
    """)

    predicciones = pd.DataFrame({
        "Gasto real": y_test.values,
        "Gasto predicho": pred,
        "Residuo": y_test.values - pred
    })

    st.markdown("**Valores reales frente a valores predichos**")

    st.caption("""
    Cada punto representa un registro de prueba. Se comparan
    el gasto real y el gasto estimado por el modelo para observar
    qué tan cercanas son las predicciones.
    """)

    fig = px.scatter(
        predicciones,
        x="Gasto real",
        y="Gasto predicho",
        title="Valores reales frente a predichos"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Análisis de residuos**")

    st.caption("""
    Los residuos son las diferencias entre los valores reales
    y los predichos. Esta gráfica ayuda a identificar patrones
    en los errores del modelo.
    """)

    fig = px.scatter(
        predicciones,
        x="Gasto predicho",
        y="Residuo",
        title="Análisis de residuos"
    )

    fig.add_hline(y=0, line_dash="dash")

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Distribución de los residuos**")

    st.caption("""
    El histograma muestra cómo se distribuyen los errores
    de predicción. Permite observar si se concentran alrededor
    de cero o si existen errores especialmente grandes.
    """)

    fig = px.histogram(
        predicciones,
        x="Residuo",
        title="Distribución de los residuos"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "La correlación y la regresión muestran asociaciones "
        "estadísticas; no demuestran causalidad."
    )


# ==========================================
# UNIDAD 5: K-MEANS
# ==========================================

elif seccion == "Unidad 5. K-means":

    st.header("Unidad 5. Segmentación mediante K-means")

    st.markdown("""
    En esta unidad se aplicó el algoritmo K-means para agrupar
    a los dueños de mascotas según sus visitas veterinarias
    y gasto mensual.

    El objetivo es identificar grupos con características
    y patrones de cuidado similares. La selección del número
    de grupos se realizó mediante el coeficiente de silueta.
    """)

    if segmentados.empty:

        st.warning(
            "No se encontró datos_segmentados. "
            "Verifica que la tabla esté en la base de datos."
        )

    else:

        st.subheader("Selección del número de grupos")

        st.caption("""
        Se utiliza el coeficiente de silueta para comparar
        diferentes cantidades de grupos. Este indicador evalúa
        qué tan bien se encuentra cada registro dentro de su
        propio grupo en comparación con los demás.

        Un valor más alto indica una mejor separación
        y agrupación de los registros.
        """)

        k_values = pd.DataFrame({
            "k": [2, 3, 4, 5, 6],
            "silueta": [0.6722, 0.6426, 0.6209, 0.5763, 0.5970]
        })

        fig = px.line(
            k_values,
            x="k",
            y="silueta",
            markers=True,
            title="Coeficiente de silueta por número de grupos"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "El número óptimo de grupos obtenido fue k = 2, "
            "con un coeficiente de silueta de 0.6722."
        )

        st.subheader("Distribución de los segmentos")

        st.caption("""
        Esta gráfica circular muestra la cantidad y proporción
        de dueños asignados a cada cluster. Permite observar
        el tamaño de los segmentos identificados por K-means.
        """)

        cluster_col = (
            "cluster"
            if "cluster" in segmentados.columns
            else "Cluster"
        )

        if cluster_col in segmentados.columns:

            conteo = (
                segmentados[cluster_col]
                .value_counts()
                .sort_index()
                .reset_index()
            )

            conteo.columns = ["Cluster", "Cantidad"]

            fig = px.pie(
                conteo,
                names="Cluster",
                values="Cantidad",
                title="Proporción de registros por segmento"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Visualización de los grupos")

            st.caption("""
            Cada punto representa un dueño de mascota. Su posición
            depende de las visitas veterinarias y el gasto mensual,
            mientras que el color identifica el grupo al que pertenece.

            Los puntos cercanos tienen características más parecidas
            en las variables utilizadas para la segmentación.
            """)

            fig = px.scatter(
                segmentados,
                x="visitas_veterinario",
                y="gasto_mensual",
                color=cluster_col,
                hover_data=["tipo_mascota"],
                title="Segmentación de dueños de mascotas"
            )

            st.plotly_chart(fig, use_container_width=True)

            perfil = (
                segmentados.groupby(cluster_col)
                .agg(
                    cantidad=("id_dueno", "count"),
                    visitas_promedio=("visitas_veterinario", "mean"),
                    gasto_promedio=("gasto_mensual", "mean")
                )
                .reset_index()
            )

            st.subheader("Perfil de los segmentos")

            st.caption("""
            Esta tabla resume las características de cada grupo
            mediante la cantidad de registros, el promedio de visitas
            y el gasto mensual promedio. Estos valores permiten
            interpretar y describir los segmentos obtenidos.
            """)

            st.dataframe(perfil, use_container_width=True)

            st.markdown("""
            **Interpretación de los resultados:**

            - **Cluster 0: Cuidado intensivo.** Grupo con mayor
              frecuencia de visitas veterinarias y mayor gasto mensual.
            - **Cluster 1: Cuidado moderado.** Grupo con menor
              frecuencia de visitas y menor gasto mensual.

            Los nombres describen los patrones observados en los
            datos y no representan una clasificación médica.
            """)

        st.subheader("Registros segmentados")

        st.caption("""
        Se muestran los registros individuales junto con el cluster
        asignado por el algoritmo K-means. Esto permite consultar
        cómo quedaron clasificados los dueños de mascotas.
        """)

        st.dataframe(segmentados, use_container_width=True)

        st.download_button(
            "Descargar datos segmentados CSV",
            segmentados.to_csv(index=False).encode("utf-8"),
            "datos_segmentados.csv",
            "text/csv"
        )


# ==========================================
# CONCLUSIONES
# ==========================================

elif seccion == "Conclusiones":

    st.header("Conclusiones generales")

    st.markdown("""
    El proyecto permitió aplicar distintas técnicas de análisis
    y exploración de datos a un conjunto de información sobre
    hábitos de cuidado de mascotas.

    **Unidad 1.** Se construyó y organizó el conjunto de datos,
    identificando las variables necesarias para el estudio.

    **Unidad 2.** Se exploraron las distribuciones y estadísticas
    descriptivas para comprender el comportamiento de los datos.

    **Unidad 3.** Se aplicaron procedimientos de limpieza,
    imputación y tratamiento de valores atípicos para preparar
    la información.

    **Unidad 4.** Se realizaron pruebas de inferencia,
    correlación y regresión para estudiar diferencias y
    relaciones entre las variables.

    **Unidad 5.** Se utilizó K-means para identificar dos
    segmentos con patrones distintos de cuidado: intensivo
    y moderado.

    En conjunto, las técnicas permitieron transformar los
    registros en información útil para interpretar los hábitos
    de cuidado y apoyar la toma de decisiones.
    """)

    st.subheader("Recomendaciones")

    st.markdown("""
    - Promover revisiones veterinarias preventivas.
    - Fomentar la planeación del gasto destinado a las mascotas.
    - Identificar las necesidades de cada segmento de dueños.
    - Utilizar los resultados como apoyo para organizar
      servicios y campañas de cuidado.
    """)


st.divider()

st.caption(
    "Proyecto académico | Análisis y Exploración de Datos | "
    "Datos simulados"
)
