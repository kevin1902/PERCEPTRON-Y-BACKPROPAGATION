"""
BACKPROPAGATION SIMPLE - ¿Voy al restaurante?

Regla:
- Cerca + barato  -> NO voy
- Cerca + caro    -> SÍ voy
- Lejos + barato  -> SÍ voy
- Lejos + caro    -> NO voy

Esto es XOR:
solo voy cuando las entradas son diferentes.

Arquitectura:
2 entradas -> 2 neuronas ocultas -> 1 salida
"""

import numpy as np
# X:
# primer valor = lejos? (0 = cerca, 1 = lejos)
# segundo valor = caro? (0 = barato, 1 = caro)

X = np.array([
    [0, 0],  # cerca y barato
    [0, 1],  # cerca y caro
    [1, 0],  # lejos y barato
    [1, 1]   # lejos y caro
])

# y:
# 0 = NO voy
# 1 = SÍ voy

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# =========================
# 2. PESOS INICIALES
# =========================

np.random.seed(1)

# pesos entrada -> capa oculta
w1 = np.random.rand(2, 2)

# pesos capa oculta -> salida
w2 = np.random.rand(2, 1)

# tasa de aprendizaje
lr = 0.5

# =========================
# 3. FUNCIÓN SIGMOIDE
# =========================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# derivada de la sigmoide
def derivada_sigmoid(x):
    return x * (1 - x)

# =========================
# 4. ENTRENAMIENTO
# =========================

print("Entrenando red neuronal...\n")

for epoca in range(5000):

    # -------- FORWARD --------

    # capa oculta
    hidden = sigmoid(np.dot(X, w1))

    # capa de salida
    salida = sigmoid(np.dot(hidden, w2))

    # -------- ERROR --------

    error = y - salida

    # -------- BACKPROPAGATION --------

    # corrección salida
    d_salida = error * derivada_sigmoid(salida)

    # corrección capa oculta
    error_hidden = d_salida.dot(w2.T)
    d_hidden = error_hidden * derivada_sigmoid(hidden)

    # actualizar pesos
    w2 += hidden.T.dot(d_salida) * lr
    w1 += X.T.dot(d_hidden) * lr

    # mostrar error cada 1000 vueltas
    if epoca % 1000 == 0:
        print(f"Iteración {epoca} -> error: {np.mean(np.abs(error)):.4f}")

# =========================
# 5. PRUEBA FINAL
# =========================

print("\n--- RESULTADO FINAL ---")

for i in range(len(X)):
    hidden = sigmoid(np.dot(X[i], w1))
    salida = sigmoid(np.dot(hidden, w2))

    lugar = "lejos" if X[i][0] else "cerca"
    precio = "caro" if X[i][1] else "barato"

    decision = "SI voy" if salida >= 0.5 else "NO voy"

    print(f"{lugar} y {precio} -> {salida[0]:.2f} -> {decision}")