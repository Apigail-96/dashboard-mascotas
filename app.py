
import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

from scipy import stats
import statsmodels.api as sm

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="Proyecto Integrador - Cuidado de Mascotas",
    page_icon="🐾",
    layout="wide"
)

st.title("🐾 Análisis de hábitos de cuidado de mascotas")
st.caption(
    "Proyecto integrador de análisis y exploración de datos | "
    "Unidades 1 a 5"
)

DB_PATH = Path(__file__).parent / "proyecto_mascotas_publico.db"


# ============================================================
# 2. CONEXIÓN CON DUCKDB
# ============================================================

@st.cache_resource
def conectar():
    if not DB_PATH.exists():
        st.error(
            f"No se encontró la base de datos: {DB_PATH.name}"
        )
        st.stop()

    return duckdb.connect(
        str(DB_PATH),
        read_only=True
    )


con = conectar()


@st.cache_data
def cargar_tabla(nombre):
    tablas = con.execute("SHOW TABLES").df()
    nombres = tablas.iloc[:, 0].tolist()

    if nombre not in nombres:
        return pd.DataFrame()

    return con.execute(
        f'SELECT * FROM "{nombre}"'
    ).df()


# ============================================================
# 3. CARGA DE TABLAS
# ============================================================

raw = cargar_tabla("datos_raw")
sucios = cargar_tabla("datos_raw_sucios")
imputados = cargar_tabla("datos_imputados")
limpios = cargar_tabla("datos_limpios")
preparados = cargar_tabla("datos_preparados")
segmentados = cargar_tabla("datos_segmentados")
privados_cifrados = cargar_tabla("datos_privados_cifrados")


# ============================================================
# 4. VALIDACIÓN DE DATOS
# ============================================================

if limpios.empty:
    st.error(
        "No se encontró la tabla datos_limpios en la base de datos. "
        "Verifica que estés utilizando la base pública correcta."
    )
    st.stop()


columnas_requeridas = [
    "tipo_mascota",
    "visitas_veterinario",
    "gasto_mensual"
]

for columna in columnas_requeridas:
    if columna not in limpios.columns:
        st.error(
            f"No se encontró la columna necesaria: {columna}"
        )
        st.stop()


# ============================================================
# 5. PREPARACIÓN DE LOS DATOS
# ============================================================

limpios["visitas_veterinario"] = pd.to_numeric(
    limpios["visitas_veterinario"],
    errors="coerce"
)

limpios["gasto_mensual"] = pd.to_numeric(
    limpios["gasto_mensual"],
    errors="coerce"
)

limpios = limpios.dropna(
    subset=[
        "tipo_mascota",
        "visitas_veterinario",
        "gasto_mensual"
    ]
)

if limpios.empty:
    st.error("No existen registros válidos para realizar el análisis.")
    st.stop()


# ============================================================
# 6. FILTROS LATERALES
# ============================================================

st.sidebar.title("🐾 Panel de navegación")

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

st.sidebar.divider()

st.sidebar.subheader("Filtros")

tipos_disponibles = sorted(
    limpios["tipo_mascota"].dropna().unique().tolist()
)

tipos_seleccionados = st.sidebar.multiselect(
    "Tipo de mascota:",
    tipos_disponibles,
    default=tipos_disponibles
)

df = limpios[
    limpios["tipo_mascota"].isin(tipos_seleccionados)
].copy()

if df.empty:
    st.warning("No hay registros para los filtros seleccionados.")
    st.stop()


# ============================================================
# 7. FUNCIONES AUXILIARES
# ============================================================

def mostrar_tabla(datos, mensaje="No hay datos disponibles."):
    if datos.empty:
        st.info(mensaje)
    else:
        st.dataframe(
            datos,
            use_container_width=True,
            hide_index=True
        )


def descargar_csv(datos, nombre):
    if not datos.empty:
        st.download_button(
            label="📥 Descargar datos CSV",
            data=datos.to_csv(index=False).encode("utf-8"),
            file_name=nombre,
            mime="text/csv"
        )


def formato_dinero(valor):
    return f"${valor:,.2f}"


# ============================================================
# 8. INICIO
# ============================================================

if seccion == "Inicio":

    st.header("Bienvenido al proyecto")

    st.markdown(
        """
        Este proyecto analiza los hábitos de cuidado de mascotas
        mediante un conjunto de datos simulados.

        Se estudian principalmente dos aspectos:

        - La cantidad de visitas al veterinario.
        - El gasto mensual destinado al cuidado de las mascotas.

        El dashboard integra los procedimientos desarrollados
        durante las unidades 1 a 5.
        """
    )

    st.divider()

    st.subheader("Indicadores generales")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total de registros",
            len(df)
        )

    with col2:
        st.metric(
            "Promedio de visitas",
            f"{df['visitas_veterinario'].mean():.2f}"
        )

    with col3:
        st.metric(
            "Gasto mensual promedio",
            formato_dinero(df["gasto_mensual"].mean())
        )

    with col4:
        st.metric(
            "Tipos de mascotas",
            df["tipo_mascota"].nunique()
        )

    st.divider()

    st.subheader("Distribución de visitas al veterinario")

    figura_visitas = px.histogram(
        df,
        x="visitas_veterinario",
        nbins=10,
        title="Frecuencia de visitas al veterinario",
        labels={
            "visitas_veterinario": "Visitas al veterinario",
            "count": "Cantidad de propietarios"
        }
    )

    st.plotly_chart(
        figura_visitas,
        use_container_width=True
    )

    st.subheader("Gasto mensual por tipo de mascota")

    figura_gastos = px.box(
        df,
        x="tipo_mascota",
        y="gasto_mensual",
        color="tipo_mascota",
        title="Distribución del gasto mensual",
        labels={
            "tipo_mascota": "Tipo de mascota",
            "gasto_mensual": "Gasto mensual ($)"
        }
    )

    st.plotly_chart(
        figura_gastos,
        use_container_width=True
    )

    st.divider()

    st.subheader("Datos utilizados")

    st.write(
        "Se muestran únicamente las variables necesarias para "
        "el análisis. El identificador del propietario se omite "
        "en esta vista."
    )

    datos_visibles = df.drop(
        columns=["id_dueno"],
        errors="ignore"
    )

    mostrar_tabla(datos_visibles.head(10))

    st.divider()

    # --------------------------------------------------------
    # PRIVACIDAD Y PROTECCIÓN DE DATOS
    # --------------------------------------------------------

    st.subheader("🔒 Privacidad y protección de datos")

    st.markdown(
        """
        Para este proyecto se creó una tabla independiente
        denominada `datos_privados_duenos`.

        Esta tabla contiene información personal simulada,
        como nombres, teléfonos, correos electrónicos,
        direcciones y nombres de mascotas.

        Para proteger esos campos se preparó una versión
        pública de la base de datos en la que la información
        personal se almacena cifrada.
        """
    )

    with st.expander("Consultar medidas de privacidad"):

        st.markdown("**Campos protegidos:**")

        st.write("- Nombre del propietario")
        st.write("- Teléfono")
        st.write("- Correo electrónico")
        st.write("- Dirección")
        st.write("- Nombre de la mascota")

        if not privados_cifrados.empty:

            st.success(
                "Se encontró la tabla de datos privados cifrados."
            )

          st.metric(
    "Registros privados cifrados",
    len(privados_cifrados)
)

st.write("**Ejemplo de información cifrada:**")

if "datos_cifrados" in privados_cifrados.columns:

    st.dataframe(
        privados_cifrados[
            ["id_dueno", "datos_cifrados"]
        ].head(5),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Los textos que comienzan con gAAAAA son ejemplos "
        "de valores cifrados mediante Fernet."
    )

st.info(
    "La información original no se muestra. Para descifrarla "
    "se necesita la llave privada, que se mantiene fuera "
    "de la aplicación pública."
)

        else:

            st.warning(
                "No se encontró la tabla datos_privados_cifrados "
                "en la base pública."
            )

        st.markdown(
            """
            **Medida aplicada:** los datos personales no se presentan
            en las tablas ni en las gráficas del dashboard. La versión
            pública conserva los datos necesarios para el análisis,
            pero no incluye la tabla original con información personal
            sin cifrar.
            """
        )


# ============================================================
# 9. UNIDAD 1. DATOS
# ============================================================

elif seccion == "Unidad 1. Datos":

    st.header("Unidad 1. Obtención y estructura de los datos")

    st.markdown(
        """
        En esta unidad se trabajó con la obtención y organización
        de un conjunto de datos simulado sobre el cuidado de mascotas.

        Cada registro representa a un propietario y contiene
        información sobre el tipo de mascota, las visitas al
        veterinario y el gasto mensual.
        """
    )

    st.subheader("Estructura del conjunto de datos")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Cantidad de registros", len(limpios))

    with col2:
        st.metric("Cantidad de variables", len(limpios.columns))

    st.write("**Columnas disponibles:**")

    estructura = pd.DataFrame({
        "Variable": limpios.columns,
        "Tipo de dato": [
            str(limpios[col].dtype)
            for col in limpios.columns
        ]
    })

    mostrar_tabla(estructura)

    st.subheader("Datos originales")

    if not raw.empty:
        mostrar_tabla(raw.head(20))
        descargar_csv(raw, "datos_originales.csv")
    else:
        st.warning("No se encontró la tabla datos_raw.")

    st.subheader("Datos limpios")

    mostrar_tabla(limpios.head(20))
    descargar_csv(limpios, "datos_limpios.csv")


# ============================================================
# 10. UNIDAD 2. ANÁLISIS EXPLORATORIO
# ============================================================

elif seccion == "Unidad 2. Análisis exploratorio":

    st.header("Unidad 2. Estadística descriptiva y exploratoria")

    st.markdown(
        """
        En esta unidad se utilizaron medidas estadísticas
        y gráficas para conocer el comportamiento de los datos,
        identificar distribuciones y observar posibles relaciones
        entre las variables.
        """
    )

    st.subheader("Estadística descriptiva")

    estadisticas = df[
        ["visitas_veterinario", "gasto_mensual"]
    ].describe().T

    estadisticas = estadisticas.rename(
        columns={
            "count": "Cantidad",
            "mean": "Media",
            "std": "Desviación estándar",
            "min": "Mínimo",
            "25%": "Primer cuartil",
            "50%": "Mediana",
            "75%": "Tercer cuartil",
            "max": "Máximo"
        }
    )

    mostrar_tabla(estadisticas.reset_index().rename(
        columns={"index": "Variable"}
    ))

    st.divider()

    st.subheader("Histograma de visitas")

    fig1 = px.histogram(
        df,
        x="visitas_veterinario",
        nbins=10,
        title="Distribución de visitas al veterinario",
        labels={
            "visitas_veterinario": "Visitas",
            "count": "Frecuencia"
        }
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Histograma de gastos")

    fig2 = px.histogram(
        df,
        x="gasto_mensual",
        nbins=10,
        title="Distribución del gasto mensual",
        labels={
            "gasto_mensual": "Gasto mensual ($)",
            "count": "Frecuencia"
        }
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Diagrama de cajas")

    fig3 = px.box(
        df,
        x="tipo_mascota",
        y="gasto_mensual",
        color="tipo_mascota",
        title="Comparación de gastos por tipo de mascota"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Matriz de correlación")

    correlacion = df[
        ["visitas_veterinario", "gasto_mensual"]
    ].corr(method="pearson")

    fig4 = px.imshow(
        correlacion,
        text_auto=".3f",
        color_continuous_scale="RdBu_r",
        title="Correlación entre visitas y gasto mensual"
    )

    st.plotly_chart(fig4, use_container_width=True)

    r, p = stats.pearsonr(
        df["visitas_veterinario"],
        df["gasto_mensual"]
    )

    st.info(
        f"El coeficiente de correlación de Pearson es {r:.4f} "
        f"y su valor p es {p:.6f}. "
        "Una correlación positiva indica que, en estos datos, "
        "un mayor número de visitas tiende a relacionarse con "
        "un mayor gasto mensual. Esto no demuestra causalidad."
    )


# ============================================================
# 11. UNIDAD 3. LIMPIEZA Y PREPARACIÓN
# ============================================================

elif seccion == "Unidad 3. Limpieza":

    st.header("Unidad 3. Limpieza y preparación de datos")

    st.markdown(
        """
        En esta etapa se revisaron los datos faltantes y los
        valores atípicos. Posteriormente se realizó el tratamiento
        de los datos y se prepararon las variables para los análisis
        posteriores.
        """
    )

    st.subheader("Datos originales con posibles problemas")

    if not sucios.empty:

        mostrar_tabla(sucios.head(20))

        faltantes = sucios.isnull().sum().reset_index()

        faltantes.columns = [
            "Variable",
            "Valores faltantes"
        ]

        st.subheader("Diagnóstico de valores faltantes")

        mostrar_tabla(faltantes)

    else:

        st.warning("No se encontró la tabla datos_raw_sucios.")

    st.divider()

    st.subheader("Datos después de la imputación")

    if not imputados.empty:

        mostrar_tabla(imputados.head(20))

        st.write(
            "La imputación permite sustituir valores faltantes "
            "mediante un valor estimado, por ejemplo, la media "
            "o la mediana."
        )

    else:

        st.warning("No se encontró la tabla datos_imputados.")

    st.divider()

    st.subheader("Comparación de medias antes y después de la limpieza")

    if not sucios.empty:

        comparacion = []

        for variable in [
            "visitas_veterinario",
            "gasto_mensual"
        ]:

            if variable in sucios.columns and variable in limpios.columns:

                media_antes = pd.to_numeric(
                    sucios[variable],
                    errors="coerce"
                ).mean()

                media_despues = pd.to_numeric(
                    limpios[variable],
                    errors="coerce"
                ).mean()

                comparacion.append({
                    "Variable": variable,
                    "Media antes": media_antes,
                    "Media después": media_despues
                })

        if comparacion:

            tabla_comparacion = pd.DataFrame(comparacion)

            mostrar_tabla(tabla_comparacion)

            grafica_comparacion = tabla_comparacion.melt(
                id_vars="Variable",
                var_name="Etapa",
                value_name="Media"
            )

            fig5 = px.bar(
                grafica_comparacion,
                x="Variable",
                y="Media",
                color="Etapa",
                barmode="group",
                title="Comparación de medias"
            )

            st.plotly_chart(
                fig5,
                use_container_width=True
            )

    st.divider()

    st.subheader("Datos limpios")

    mostrar_tabla(limpios.head(20))

    st.write(
        f"Total de registros después de la limpieza: **{len(limpios)}**"
    )

    st.divider()

    st.subheader("Datos preparados y transformados")

    if not preparados.empty:

        mostrar_tabla(preparados.head(20))

        columnas_transformadas = [
            col for col in preparados.columns
            if "minmax" in col.lower()
            or "zscore" in col.lower()
            or "normal" in col.lower()
            or "standard" in col.lower()
        ]

        if columnas_transformadas:

            st.write("**Variables transformadas identificadas:**")

            for columna in columnas_transformadas:
                st.write(f"- {columna}")

    else:

        st.warning("No se encontró la tabla datos_preparados.")


# ============================================================
# 12. UNIDAD 4. INFERENCIA ESTADÍSTICA
# ============================================================

elif seccion == "Unidad 4. Inferencia":

    st.header("Unidad 4. Análisis inferencial")

    st.markdown(
        """
        En esta unidad se aplicaron pruebas estadísticas para
        estudiar diferencias entre grupos y relaciones entre
        variables. También se construyó un modelo de regresión
        para estimar el gasto mensual.
        """
    )

    # --------------------------------------------------------
    # PRUEBA T: PERROS VS GATOS
    # --------------------------------------------------------

    st.subheader("1. Prueba t para muestras independientes")

    perros = df[
        df["tipo_mascota"].str.lower() == "perro"
    ]["gasto_mensual"].dropna()

    gatos = df[
        df["tipo_mascota"].str.lower() == "gato"
    ]["gasto_mensual"].dropna()

    if len(perros) >= 2 and len(gatos) >= 2:

        st.write("Se comparan los gastos mensuales de perros y gatos.")

        estadistico_levene, p_levene = stats.levene(
            perros,
            gatos
        )

        igualdad_varianzas = p_levene >= 0.05

        estadistico_t, p_t = stats.ttest_ind(
            perros,
            gatos,
            equal_var=igualdad_varianzas
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Gasto promedio en perros",
                formato_dinero(perros.mean())
            )

        with col2:
            st.metric(
                "Gasto promedio en gatos",
                formato_dinero(gatos.mean())
            )

        st.write(
            f"Prueba de Levene: p = {p_levene:.6f}"
        )

        st.write(
            "Varianzas consideradas: "
            + (
                "iguales"
                if igualdad_varianzas
                else "diferentes (Welch)"
            )
        )

        st.write(
            f"Estadístico t: {estadistico_t:.4f}"
        )

        st.write(
            f"Valor p: {p_t:.6f}"
        )

        if p_t < 0.05:

            st.success(
                "Existe una diferencia estadísticamente significativa "
                "entre los gastos promedio de ambos grupos."
            )

        else:

            st.info(
                "No se encontró evidencia estadística suficiente "
                "para afirmar que los gastos promedio sean diferentes."
            )

    else:

        st.warning(
            "Se necesitan al menos dos registros de perros "
            "y dos de gatos para realizar la prueba."
        )

    st.divider()

    # --------------------------------------------------------
    # CORRELACIÓN DE PEARSON
    # --------------------------------------------------------

    st.subheader("2. Correlación de Pearson")

    r, p = stats.pearsonr(
        df["visitas_veterinario"],
        df["gasto_mensual"]
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Coeficiente de Pearson",
            f"{r:.4f}"
        )

    with col2:
        st.metric(
            "Valor p",
            f"{p:.6f}"
        )

    fig6 = px.scatter(
        df,
        x="visitas_veterinario",
        y="gasto_mensual",
        color="tipo_mascota",
        trendline="ols",
        title="Relación entre visitas y gasto mensual",
        labels={
            "visitas_veterinario": "Visitas al veterinario",
            "gasto_mensual": "Gasto mensual ($)"
        }
    )

    st.plotly_chart(
        fig6,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # MODELO DE REGRESIÓN
    # --------------------------------------------------------

    st.subheader("3. Modelo de regresión lineal")

    st.write(
        "Se utiliza el número de visitas al veterinario y el "
        "tipo de mascota para estimar el gasto mensual."
    )

    datos_modelo = df[
        [
            "visitas_veterinario",
            "tipo_mascota",
            "gasto_mensual"
        ]
    ].dropna().copy()

    if len(datos_modelo) >= 10:

        variables = pd.get_dummies(
            datos_modelo[
                [
                    "visitas_veterinario",
                    "tipo_mascota"
                ]
            ],
            columns=["tipo_mascota"],
            drop_first=True,
            dtype=int
        )

        objetivo = datos_modelo["gasto_mensual"]

        X_train, X_test, y_train, y_test = train_test_split(
            variables,
            objetivo,
            test_size=0.20,
            random_state=42
        )

        modelo = LinearRegression()

        modelo.fit(
            X_train,
            y_train
        )

        predicciones = modelo.predict(X_test)

        r2 = r2_score(
            y_test,
            predicciones
        )

        mae = mean_absolute_error(
            y_test,
            predicciones
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predicciones
            )
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "R² de prueba",
                f"{r2:.4f}"
            )

        with col2:
            st.metric(
                "MAE",
                formato_dinero(mae)
            )

        with col3:
            st.metric(
                "RMSE",
                formato_dinero(rmse)
            )

        # Modelo OLS con todos los registros
        X_ols = sm.add_constant(
            variables.astype(float)
        )

        modelo_ols = sm.OLS(
            objetivo.astype(float),
            X_ols
        ).fit()

        st.write(
            f"R² del modelo OLS: **{modelo_ols.rsquared:.4f}**"
        )

        with st.expander("Consultar resumen estadístico del modelo"):

            st.text(
                modelo_ols.summary().as_text()
            )

        resultados = pd.DataFrame({
            "Valor real": y_test.values,
            "Valor estimado": predicciones
        })

        fig7 = px.scatter(
            resultados,
            x="Valor real",
            y="Valor estimado",
            title="Valores reales frente a valores estimados"
        )

        fig7.add_trace(
            go.Scatter(
                x=[
                    resultados["Valor real"].min(),
                    resultados["Valor real"].max()
                ],
                y=[
                    resultados["Valor real"].min(),
                    resultados["Valor real"].max()
                ],
                mode="lines",
                name="Referencia ideal"
            )
        )

        st.plotly_chart(
            fig7,
            use_container_width=True
        )

        # Gráfica de residuos
        residuos = (
            resultados["Valor real"]
            - resultados["Valor estimado"]
        )

        figura_residuos = px.scatter(
            x=resultados["Valor estimado"],
            y=residuos,
            labels={
                "x": "Valores estimados",
                "y": "Residuos"
            },
            title="Gráfica de residuos"
        )

        figura_residuos.add_hline(y=0)

        st.plotly_chart(
            figura_residuos,
            use_container_width=True
        )

        figura_hist_residuos = px.histogram(
            x=residuos,
            nbins=15,
            title="Distribución de los residuos",
            labels={"x": "Residuos"}
        )

        st.plotly_chart(
            figura_hist_residuos,
            use_container_width=True
        )

    else:

        st.warning(
            "No hay suficientes registros para entrenar "
            "el modelo de regresión."
        )


# ============================================================
# 13. UNIDAD 5. K-MEANS
# ============================================================

elif seccion == "Unidad 5. K-means":

    st.header("Unidad 5. Segmentación mediante K-Means")

    st.markdown(
        """
        K-Means es un algoritmo de agrupamiento que permite
        dividir los registros en grupos de acuerdo con sus
        características.

        En este proyecto se utilizaron las visitas al veterinario
        y el gasto mensual para identificar diferentes patrones
        de cuidado de mascotas.
        """
    )

    st.subheader("1. Evaluación del número de clusters")

    resultados_silhouette = pd.DataFrame({
        "Número de clusters": [2, 3, 4, 5, 6],
        "Coeficiente silhouette": [
            0.6722,
            0.6426,
            0.6209,
            0.5763,
            0.5970
        ]
    })

    mostrar_tabla(resultados_silhouette)

    figura_silhouette = px.line(
        resultados_silhouette,
        x="Número de clusters",
        y="Coeficiente silhouette",
        markers=True,
        title="Comparación del coeficiente silhouette"
    )

    st.plotly_chart(
        figura_silhouette,
        use_container_width=True
    )

    st.info(
        "En los resultados obtenidos, k = 2 presentó el mayor "
        "coeficiente silhouette (0.6722), por lo que se seleccionó "
        "esa cantidad de clusters."
    )

    st.divider()

    st.subheader("2. Datos segmentados")

    if not segmentados.empty:

        mostrar_tabla(segmentados.head(20))

        descargar_csv(
            segmentados,
            "datos_segmentados.csv"
        )

        # Identificar la columna del cluster
        columna_cluster = next(
            (
                col for col in segmentados.columns
                if "cluster" in col.lower()
            ),
            None
        )

        if columna_cluster is not None:

            datos_cluster = segmentados.copy()

            datos_cluster[columna_cluster] = (
                datos_cluster[columna_cluster].astype(str)
            )

            st.subheader("3. Distribución de los clusters")

            conteo_clusters = (
                datos_cluster[columna_cluster]
                .value_counts()
                .reset_index()
            )

            conteo_clusters.columns = [
                "Cluster",
                "Cantidad"
            ]

            fig8 = px.pie(
                conteo_clusters,
                names="Cluster",
                values="Cantidad",
                title="Distribución de propietarios por cluster"
            )

            st.plotly_chart(
                fig8,
                use_container_width=True
            )

            # Gráfica de dispersión
            if (
                "visitas_veterinario" in datos_cluster.columns
                and "gasto_mensual" in datos_cluster.columns
            ):

                st.subheader("4. Visualización de los segmentos")

                fig9 = px.scatter(
                    datos_cluster,
                    x="visitas_veterinario",
                    y="gasto_mensual",
                    color=columna_cluster,
                    title="Segmentación de propietarios",
                    labels={
                        "visitas_veterinario": "Visitas al veterinario",
                        "gasto_mensual": "Gasto mensual ($)"
                    }
                )

                st.plotly_chart(
                    fig9,
                    use_container_width=True
                )

        st.divider()

        st.subheader("5. Perfil de los segmentos")

        if not segmentados.empty:

            columna_cluster = next(
                (
                    col for col in segmentados.columns
                    if "cluster" in col.lower()
                ),
                None
            )

            if columna_cluster is not None:

                columnas_numericas = [
                    col for col in [
                        "visitas_veterinario",
                        "gasto_mensual"
                    ]
                    if col in segmentados.columns
                ]

                if columnas_numericas:

                    perfil = segmentados.groupby(
                        columna_cluster
                    )[columnas_numericas].agg(
                        ["count", "mean", "median"]
                    )

                    mostrar_tabla(
                        perfil.reset_index()
                    )

            else:

                st.info(
                    "No se identificó una columna de cluster "
                    "en la tabla segmentada."
                )

    else:

        st.warning(
            "No se encontró la tabla datos_segmentados. "
            "Verifica que esté incluida en la base de datos pública."
        )

    st.divider()

    st.subheader("Interpretación de los segmentos")

    st.markdown(
        """
        **Cluster 0: Cuidado intensivo**

        Este grupo presenta un promedio más alto de visitas al
        veterinario y un gasto mensual mayor. Representa a los
        propietarios que destinan más recursos al cuidado de
        sus mascotas.

        **Cluster 1: Cuidado moderado**

        Este grupo concentra la mayor cantidad de propietarios.
        Presenta menos visitas al veterinario y un gasto mensual
        promedio menor en comparación con el primer grupo.
        """
    )


# ============================================================
# 14. CONCLUSIONES
# ============================================================

elif seccion == "Conclusiones":

    st.header("Conclusiones del proyecto")

    st.markdown(
        """
        El desarrollo de este proyecto permitió integrar diferentes
        técnicas de análisis de datos para estudiar los hábitos de
        cuidado de mascotas.

        Durante la primera unidad se organizó el conjunto de datos
        simulado y se identificaron sus variables principales.

        En la segunda unidad se aplicaron medidas estadísticas
        y visualizaciones para conocer la distribución de las
        visitas al veterinario y los gastos mensuales.

        En la tercera unidad se trabajó con la limpieza de datos,
        el tratamiento de valores faltantes, la revisión de valores
        atípicos y la transformación de variables.

        En la cuarta unidad se realizaron pruebas estadísticas,
        análisis de correlación y un modelo de regresión para
        estudiar la relación entre las visitas y el gasto mensual.

        Finalmente, en la quinta unidad se utilizó K-Means para
        identificar dos grupos de propietarios con diferentes
        patrones de cuidado.

        Los resultados permiten observar que los hábitos de cuidado
        pueden variar entre propietarios. También se integró una
        medida de protección para evitar que la información personal
        simulada se muestre directamente en la versión pública
        del dashboard.

        Es importante señalar que los datos utilizados son simulados.
        Por ello, los resultados sirven para demostrar los métodos
        aplicados, pero no representan necesariamente el comportamiento
        de todos los propietarios de mascotas.
        """
    )

    st.divider()

    st.subheader("Resumen del proyecto")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Registros analizados",
            len(limpios)
        )

    with col2:
        st.metric(
            "Unidades integradas",
            "5"
        )

    with col3:
        st.metric(
            "Método de segmentación",
            "K-Means"
        )


# ============================================================
# 15. PIE DE PÁGINA
# ============================================================

st.divider()

st.caption(
    "Proyecto Integrador | Análisis y Exploración de Datos | "
    "Instituto Tecnológico de Cuautla | 2026"
)
