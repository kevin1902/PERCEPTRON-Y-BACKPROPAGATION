"""
PERCEPTÓN - ¿Compro un helado?
--------------------------------
Decisión: compro helado SOLO si hace calor Y tengo dinero.
Es una compuerta AND con nombres cotidianos.
"""

import numpy as np

# Datos: [hace_calor?, tengo_dinero?] -> ¿compro_helado?
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])

w = np.array([0.0, 0.0])  # pesos: importancia de cada factor
b = 0.0                    # sesgo
lr = 0.1


def step(x):
    return 1 if x >= 0 else 0


print("Entrenando percepción para decidir si comprar helado...\n")
for epoca in range(5):
    print(f"--- Vuelta {epoca+1} ---")
    for i in range(len(X)):
        z = w[0]*X[i][0] + w[1]*X[i][1] + b
        pred = step(z)
        error = y[i] - pred

        # Ajustar según el error
        w[0] += lr * error * X[i][0]
        w[1] += lr * error * X[i][1]
        b   += lr * error

        calor = "sí" if X[i][0] else "no"
        dinero = "sí" if X[i][1] else "no"
        decision = "comprar" if pred else "no comprar"
        deberia = "comprar" if y[i] else "no comprar"
        print(f"  ¿Calor? {calor}  ¿Dinero? {dinero}  -> {decision} (debía {deberia})")

print(f"\nPesos finales: calor={w[0]:.2f}  dinero={w[1]:.2f}  sesgo={b:.2f}")
print("\n--- Probando ---")
for i in range(len(X)):
    z = w[0]*X[i][0] + w[1]*X[i][1] + b
    pred = step(z)
    calor = "sí" if X[i][0] else "no"
    dinero = "sí" if X[i][1] else "no"
    print(f"  ¿Calor? {calor}  ¿Dinero? {dinero}  -> {'SI comprar' if pred else 'NO comprar'}")
