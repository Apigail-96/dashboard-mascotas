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

        st.subheader("Protección de datos personales")

        if not privados_cifrados.empty:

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
                    "Los textos que comienzan con gAAAAA son "
                    "ejemplos de valores cifrados mediante Fernet."
                )

            else:
                st.warning(
                    "No se encontró la columna datos_cifrados."
                )

            st.info(
                "La información original no se muestra. Para "
                "descifrarla se necesita la llave privada, que "
                "se mantiene fuera de la aplicación pública."
            )

        else:
            st.warning(
                "No hay registros cifrados disponibles."
            )
