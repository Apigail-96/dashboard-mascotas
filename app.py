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

DB_PATH = Path(__file__).parent / "proyecto_mascotas.db"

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

    a, b = st.columns(2)

    with a:
        fig = px.histogram(
            limpios,
            x="visitas_veterinario",
            color="tipo_mascota",
            title="Distribución de visitas veterinarias",
            barmode="overlay"
        )
        st.plotly_chart(fig, use_container_width=True)

    with b:
        fig = px.box(
            limpios,
            x="tipo_mascota",
            y="gasto_mensual",
            color="tipo_mascota",
            title="Gasto mensual por tipo de mascota"
        )
        st.plotly_chart(fig, use_container_width=True)

     
    # ==========================================
    # PRIVACIDAD Y PROTECCION DE DATOS
    # ==========================================

    st.markdown("---")
    st.subheader("🔒 Privacidad y protección de datos")

    st.markdown("""
    Este proyecto incorpora medidas para proteger la información
    personal de los propietarios y sus mascotas.

    Para demostrar estas medidas, se creó una tabla independiente
    llamada `datos_privados_duenos`, relacionada mediante
    el identificador `id_dueno`.

    Esta tabla contiene información ficticia como nombres,
    teléfonos, correos electrónicos y direcciones.
    """)

    with st.expander("Consultar medidas de privacidad"):

        st.write("Información protegida:")

        privacidad = {
            "Campo": [
                "nombre_dueno",
                "telefono",
                "correo_electronico",
                "direccion",
                "nombre_mascota"
            ],
            "Protección": [
                "No se muestra",
                "No se muestra",
                "No se muestra",
                "No se muestra",
                "No se muestra"
            ]
        }

        st.table(privacidad)

        st.success(
            "Los datos privados se conservan en la base de datos "
            "local, pero se excluyen de la versión pública."
        )

    st.info(
        "Los análisis estadísticos utilizan únicamente "
        "las variables necesarias para estudiar los hábitos "
        "de cuidado de mascotas."
    )


    # ==========================================
    # DATOS UTILIZADOS
    # ==========================================

    st.subheader("Datos utilizados")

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
    estructura = pd.DataFrame({
        "Variable": raw.columns,
        "Tipo de dato": raw.dtypes.astype(str).values,
        "Valores únicos": [raw[col].nunique() for col in raw.columns]
    })
    st.dataframe(estructura, use_container_width=True)

    st.subheader("Datos originales")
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
    Se calcularon medidas descriptivas para conocer
    la distribución, tendencia central y dispersión
    de las variables principales.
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
    st.dataframe(estadisticas, use_container_width=True)

    a, b = st.columns(2)

    with a:
        fig = px.histogram(
            df,
            x="visitas_veterinario",
            color="tipo_mascota",
            title="Frecuencia de visitas veterinarias",
            marginal="box"
        )
        st.plotly_chart(fig, use_container_width=True)

    with b:
        fig = px.histogram(
            df,
            x="gasto_mensual",
            color="tipo_mascota",
            title="Distribución del gasto mensual",
            marginal="box"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Comparación del gasto")
    fig = px.box(
        df,
        x="tipo_mascota",
        y="gasto_mensual",
        color="tipo_mascota",
        points="all"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matriz de correlación")
    corr = df[variables].corr()
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlación entre variables"
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# UNIDAD 3: LIMPIEZA
# ==========================================

elif seccion == "Unidad 3. Limpieza":

    st.header("Unidad 3. Limpieza y preparación de datos")

    st.markdown("""
    Se introdujeron valores faltantes y datos atípicos
    para aplicar procedimientos de limpieza, imputación
    y tratamiento de valores extremos.
    """)

    if not sucios.empty:

        st.subheader("Datos con valores faltantes y anomalías")
        st.dataframe(sucios.head(20), use_container_width=True)

        faltantes = pd.DataFrame({
            "Variable": sucios.columns,
            "Valores faltantes": sucios.isna().sum().values
        })

        st.subheader("Conteo de valores faltantes")
        st.dataframe(faltantes, use_container_width=True)

        fig = px.bar(
            faltantes,
            x="Variable",
            y="Valores faltantes",
            title="Valores faltantes por variable"
        )
        st.plotly_chart(fig, use_container_width=True)

    if not imputados.empty:
        st.subheader("Datos después de la imputación")
        st.dataframe(imputados.head(10), use_container_width=True)

    st.subheader("Comparación antes y después de la limpieza")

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

    st.subheader("Datos limpios")
    st.dataframe(limpios, use_container_width=True)

    if not preparados.empty:
        st.subheader("Datos normalizados y estandarizados")
        st.dataframe(preparados.head(20), use_container_width=True)

# ==========================================
# UNIDAD 4: INFERENCIA
# ==========================================

elif seccion == "Unidad 4. Inferencia":

    st.header("Unidad 4. Inferencia estadística y regresión")

    st.markdown("""
    Se compararon los gastos mensuales de perros y gatos,
    se estudió la relación entre visitas veterinarias y gasto,
    y se ajustó un modelo de regresión lineal.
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

    else:
        st.warning("No hay suficientes registros de perros y gatos.")

    st.subheader("Correlación de Pearson")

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

    st.subheader("Regresión lineal OLS")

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

    predicciones = pd.DataFrame({
        "Gasto real": y_test.values,
        "Gasto predicho": pred,
        "Residuo": y_test.values - pred
    })

    fig = px.scatter(
        predicciones,
        x="Gasto real",
        y="Gasto predicho",
        title="Valores reales frente a predichos"
    )
    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        predicciones,
        x="Gasto predicho",
        y="Residuo",
        title="Análisis de residuos"
    )
    fig.add_hline(y=0, line_dash="dash")
    st.plotly_chart(fig, use_container_width=True)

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
    Se aplicó el algoritmo K-means para agrupar a los dueños
    de mascotas según sus visitas veterinarias y gasto mensual.
    La selección del número de grupos se realizó mediante
    el coeficiente de silueta.
    """)

    if segmentados.empty:
        st.warning(
            "No se encontró datos_segmentados. "
            "Verifica que la tabla esté en la base de datos."
        )
    else:

        st.subheader("Selección del número de grupos")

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

        cluster_col = "cluster" if "cluster" in segmentados.columns else "Cluster"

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

