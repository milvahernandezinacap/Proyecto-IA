from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def main():
    # Cargar el catálogo desde la misma carpeta que este programa.
    ruta_csv = Path(__file__).with_name("products.csv")
    productos = pd.read_csv(ruta_csv)

    # El modelo usa características numéricas para aprender la categoría.
    caracteristicas = ["precio", "valoracion", "popularidad"]
    X = productos[caracteristicas]
    y = productos["categoria"]

    # Separar los datos para medir el desempeño con ejemplos no usados al entrenar.
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    # Escalar los valores evita que el precio domine por tener una escala mayor.
    escalador = StandardScaler()
    X_entrenamiento_escalado = escalador.fit_transform(X_entrenamiento)
    X_prueba_escalado = escalador.transform(X_prueba)

    # Entrenar el clasificador KNN y calcular su precisión sobre el conjunto de prueba.
    modelo = KNeighborsClassifier(n_neighbors=3)
    modelo.fit(X_entrenamiento_escalado, y_entrenamiento)
    predicciones = modelo.predict(X_prueba_escalado)
    precision = accuracy_score(y_prueba, predicciones)

    # Perfil de ejemplo: presupuesto/precio deseado, valoración y popularidad.
    perfil = pd.DataFrame(
        [{"precio": 500, "valoracion": 4.5, "popularidad": 75}],
        columns=caracteristicas,
    )
    perfil_escalado = escalador.transform(perfil)
    categoria_recomendada = modelo.predict(perfil_escalado)[0]

    # Buscar productos de la categoría predicha y ordenarlos por cercanía al perfil.
    candidatas = productos[productos["categoria"] == categoria_recomendada].copy()
    candidatas_escaladas = escalador.transform(candidatas[caracteristicas])
    candidatas["distancia"] = np.linalg.norm(
        candidatas_escaladas - perfil_escalado[0], axis=1
    )
    recomendaciones = candidatas.sort_values("distancia").head(3)

    # Mostrar las métricas y recomendaciones de forma legible en la terminal.
    print("Sistema de recomendación de productos")
    print(f"Precisión del modelo: {precision:.2%}")
    print(f"Categoría recomendada para el perfil: {categoria_recomendada}")
    print("\nProductos recomendados:")
    for _, producto in recomendaciones.iterrows():
        print(
            f"- {producto['producto']} "
            f"(precio: ${producto['precio']:.2f}, "
            f"valoración: {producto['valoracion']:.1f}, "
            f"popularidad: {producto['popularidad']})"
        )


if __name__ == "__main__":
    main()