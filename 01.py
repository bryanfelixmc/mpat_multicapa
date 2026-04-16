# Código ejecutable: Inversión multicapa simple para mediciones Wenner (dos ejes)
# - Entrada: archivo CSV 'measurements.csv' con columnas: a, rho_long, rho_trans
#   (a = spacing en m; rho_* = resistividad aparente medida en ohm·m)
# - Salida: la "mejor" estratificación (lista de rho_j y h_j) para N en 1..5 por ajuste no lineal (LM).
# - Nota importante (lectura): este código implementa el forward usando la recursión de reflectividad R_j(p)
#   y evalúa la integral Hankel por cuadratura numérica (rejilla log-espaciada en p) con kernel J0.
#   Esta implementación es una **versión práctica y numérica** para interpretar VES tipo Wenner.
#   Ver referencias: Loke (1999), Ghosh (1971), Koefoed (1965), IEEE Std 81 (guía de mediciones).
#
# Limitaciones y recomendaciones:
#  - El forward/inversión en resistividad VES es intrínsecamente no único; el algoritmo prueba N=1..5 y
#    selecciona el modelo con menor AIC aproximado (misfit + penalización por complejidad).
#  - La evaluación numérica de la integral requiere parámetros (límites y número de puntos p). Se han elegido
#    valores robustos para la mayoría de sondajes Wenner con a ≤ decenas de metros, pero revísalos si tus
#    medidas usan a mucho mayor escala.
#  - Si prefieres, puedo adaptar el formato de entrada (por ejemplo arrays en memoria) o añadir constraints.
#
# Dependencias: numpy, scipy, pandas, matplotlib
# Ejecuta en este notebook; al finalizar imprimirá la mejor estratigrafía (rho list, h list) y graficará ajuste.
#
# Ejemplo rápido: si no existe 'measurements.csv', el script usará datos de ejemplo sintetizados.
from math import pi
import numpy as np
import pandas as pd
from scipy.special import j0
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

'''
# ------------------------------  UTILIDADES  ------------------------------
def read_measurements(csv_path='measurements.csv'):
    """
    Lee measurements.csv con columnas: a, rho_long, rho_trans
    Si no existe, crea un dataset de ejemplo.
    """
    try:
        df = pd.read_csv(csv_path)
        if not {'a','rho_long','rho_trans'}.issubset(df.columns):
            raise ValueError("CSV debe contener columnas: a, rho_long, rho_trans")
        return df[['a','rho_long','rho_trans']].dropna().reset_index(drop=True)
    except Exception as e:
        print(f"No se pudo leer '{csv_path}' ({e}). Usando datos de ejemplo.")
        # Datos de ejemplo: a = [2,4,8,16,32], respuesta con 3 capas sintética
        a = np.array([2,4,8,16,32], dtype=float)
        # Modelo verdadero (solo para generar ejemplo): rho = [150, 30, 400], h=[3, 8]
        rho_true = [150., 30., 400.]
        h_true = [3., 8.]
        rho_a = forward_wenner(a, rho_true, h_true)  # function definida luego (se reimportará)
        # añadir ruido pequeño
        rng = np.random.default_rng(0)
        rho_long = rho_a * (1 + 0.03 * rng.standard_normal(len(rho_a)))
        rho_trans = rho_a * (1 + 0.05 * rng.standard_normal(len(rho_a)))
        return pd.DataFrame({'a':a, 'rho_long':rho_long, 'rho_trans':rho_trans})

# Necesitamos forward_wenner definido antes de usar; definiremos forward luego y volveremos a crear ejemplo si falla.
# Para asegurar esto, encapsulamos la lectura de ejemplo después de declarar forward.
'''

# ------------------------------  FORWARD (multicapa, Wenner)  ------------------------------
def reflectivity_recursion(p, rho, h):
    """
    Recursión de reflectividad R_j(p) desde capa más profunda hacia arriba.
    - rho: lista o array de resistividades [rho1,...,rhoN] (ohm·m)
    - h: lista de espesores [h1,...,h_{N-1}] en m. La capa N es semi-infinita.
    - p: array de valores de transformada (float o array)
    Devuelve R1(p) evaluada en cada p (array same shape as p)
    """
    rho = np.asarray(rho, dtype=float)
    # asegurar h con longitud N-1
    assert len(rho) >= 1
    if len(rho) == 1:
        # semi-infinito, no reflexión
        return np.zeros_like(np.atleast_1d(p), dtype=float)
    N = len(rho)
    # operamos vectorialmente: p puede ser array
    p = np.atleast_1d(p)
    R = np.zeros_like(p, dtype=complex)  # iniciar con 0 en la base (semi-infinito)
    # bucle desde j = N-1 downto 1  (índices python)
    for j in range(N-2, -1, -1):
        rj = (rho[j+1] - rho[j]) / (rho[j+1] + rho[j])
        ej = np.exp(-2.0 * p * h[j])
        # fórmula de recursión (componentes complejas permitidas por p real * ej decaído)
        R = (rj + R * ej) / (1.0 + rj * R * ej)
    return R

def transfer_T_from_R(R, rho_surface):
    """
    Construye la función transferencia T(p) a partir de R(p).
    Basado en la convención usada en teoría VES: para una capa superficial rho1,
    una elección práctica es T(p) = rho1/(2*pi) * (1 - R(p)).
    Esta forma asegura la correcta normalización en el caso homogéneo (R=0).
    """
    return (rho_surface / (2.0 * pi)) * (1.0 - R)

def hankel_integral_wenner(a, rho, h, pgrid=None, w=None):
    """
    Calcula rho_a para un conjunto de espaciamientos 'a' (array) dado un modelo multicapa (rho,h).
    Implementación numérica de: rho_a(a) = 2*pi*a * integral_0^inf T(p) * J0(p*a) dp
    - pgrid: array de puntos p a usar en la cuadratura (si None, se genera logspace apropiado)
    - w: pesos de integración (si None, se usa trapecio en la malla logaritmica transformada)
    Retorna array rho_a del mismo tamaño que 'a'.
    """
    a = np.atleast_1d(a).astype(float)
    # construir pgrid si no fue pasado
    if pgrid is None:
        # p debería cubrir ~ [1e-4, 50/max(a)] en escala log para capturar contribuciones.
        pmin = 1e-5
        pmax = max(200.0 / np.max(a), 1e1)  # heurística
        npts = 800  # suficiente para convergencia en la mayoría de sondajes Wenner
        pgrid = np.logspace(np.log10(pmin), np.log10(pmax), npts)
    else:
        pgrid = np.asarray(pgrid)
    # pesos usando método del trapecio en p (no en log p) para simplicidad
    dp = np.diff(pgrid)
    weights = np.empty_like(pgrid)
    weights[0] = dp[0] / 2.0
    weights[-1] = dp[-1] / 2.0
    weights[1:-1] = 0.5 * (dp[:-1] + dp[1:])
    # calcular R1(p) y T(p)
    R = reflectivity_recursion(pgrid, rho, h)
    T = transfer_T_from_R(R, rho[0])
    # evaluar integral para cada a
    rho_a = np.zeros_like(a, dtype=float)
    for i, ai in enumerate(a):
        J = j0(pgrid * ai)  # J0
        integrand = T * J
        integral = np.sum(integrand * weights)
        rho_a[i] = 2.0 * pi * ai * integral.real  # tomar parte real por seguridad
    return rho_a

# Ahora definimos forward_wenner (envoltura)
def forward_wenner(a, rho, h, **kwargs):
    """
    Interfaz directa: a -> rho_a calculada a partir del modelo (rho,h).
    """
    return hankel_integral_wenner(a, rho, h, **kwargs)

# ------------------------------  INVERSIÓN (paramétrica, LM)  ------------------------------
def pack_params(rho, h, n_layers):
    """
    Empaqueta rho y h en vector de parámetros log-espaciados:
    params = [log(rho1), ..., log(rhoN), log(h1), ..., log(h_{N-1})]
    """
    rho = np.asarray(rho, dtype=float)
    h = np.asarray(h, dtype=float) if len(h)>0 else np.array([])
    prho = np.log(rho[:n_layers])
    ph = np.log(h[:max(0, n_layers-1)]) if n_layers>1 else np.array([])
    return np.concatenate([prho, ph])

def unpack_params(params, n_layers):
    """
    Inversa de pack_params. Asegura positividad.
    """
    params = np.asarray(params, dtype=float)
    prho = params[:n_layers]
    ph = params[n_layers: n_layers + max(0, n_layers-1)]
    rho = np.exp(prho)
    h = np.exp(ph) if len(ph)>0 else []
    return rho.tolist(), list(h)

def residuals_params(params, a, rho_obs, n_layers, weight=None):
    """
    Residuals entre rho_obs (vector) y rho_calc(model(params)).
    Usamos residuo en log-space: log10(obs) - log10(calc) para equilibrar órdenes de magnitud.
    """
    rho_model, h_model = unpack_params(params, n_layers)
    rho_calc = forward_wenner(a, rho_model, h_model)
    # evitar ceros
    rho_calc = np.maximum(rho_calc, 1e-8)
    res = np.log10(rho_obs) - np.log10(rho_calc)
    if weight is not None:
        return (res * np.sqrt(weight))
    return res

def invert_for_N(a, rho_obs, n_layers, initial_guess=None):
    """
    Realiza una inversión no-lineal (Levenberg-Marquardt) para n_layers capas.
    initial_guess: optional tuple (rho0_list, h0_list)
    Retorna dict con campos: rho, h, rms, success, params
    """
    # inicialización heurística
    if initial_guess is None:
        # dividir resistividad observada en percentiles para inicial rho
        pcts = np.percentile(rho_obs, np.linspace(10, 90, n_layers))
        rho0 = pcts.tolist()
        # espesores: geometría escalada: h_i roughly ~ a_max / (2^(i+1))
        amax = np.max(a)
        h0 = [amax / (2**(i)) for i in range(1, n_layers)]
        if len(h0)==0:
            h0 = []
    else:
        rho0, h0 = initial_guess
    params0 = pack_params(rho0, h0, n_layers)
    # bounds: rho in [0.1, 1e6], h in [0.01, 1e3] (en log-space se convierten)
    lower = np.log([0.1]*n_layers + [0.01]*(n_layers-1))
    upper = np.log([1e6]*n_layers + [1e3]*(n_layers-1))
    # correr LM (least_squares)
    res_lsq = least_squares(residuals_params, params0, args=(a, rho_obs, n_layers),
                            bounds=(lower, upper), method='trf', max_nfev=4000)
    rho_est, h_est = unpack_params(res_lsq.x, n_layers)
    rho_calc = forward_wenner(a, rho_est, h_est)
    rms = np.sqrt(np.mean((np.log10(rho_obs) - np.log10(np.maximum(rho_calc,1e-8)))**2))
    return {
        'rho': rho_est,
        'h': h_est,
        'rms': rms,
        'success': res_lsq.success,
        'params': res_lsq.x,
        'rho_calc': rho_calc
    }

# ------------------------------  Selección del "mejor" modelo  ------------------------------
def select_best_model(a, rho_obs_combined, max_layers=5):
    """
    Prueba N=1..max_layers, invierte cada uno y selecciona el mejor según AICc-like:
    score = N_params * ln(RSS) + 2*N_params  (simplificado). Aquí usamos RMS con penalización.
    """
    results = {}
    best_score = np.inf
    bestN = None
    for N in range(1, max_layers+1):
        out = invert_for_N(a, rho_obs_combined, N)
        # criterio simple: rms + 0.08*(N-1) penaliza complejidad (ajustable)
        score = out['rms'] + 0.08 * (N-1)
        results[N] = out
        if score < best_score:
            best_score = score
            bestN = N
    return bestN, results[bestN], results

# ------------------------------  MAIN / flujo  ------------------------------
def run_pipeline(csv_path, max_layers=5, plot=True):
    # leer (o crear) mediciones
    try:
        df = pd.read_csv(csv_path)
        if not {'a','rho_long','rho_trans'}.issubset(df.columns):
            raise ValueError("CSV debe contener columnas: a, rho_long, rho_trans")
    except Exception:
        # si no existe, generamos ejemplo sintético usando modelo conocido
        print("CSV no encontrado o inválido -> generando ejemplo sintético.")
        a = np.array([2.,4.,8.,16.,32.])
        rho_true = [150., 30., 400.]
        h_true = [3., 8.]
        rho_a = forward_wenner(a, rho_true, h_true)
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            'a': a,
            'rho_long': rho_a * (1 + 0.03 * rng.standard_normal(len(a))),
            'rho_trans': rho_a * (1 + 0.04 * rng.standard_normal(len(a)))
        })
    # agregar control de calidad básico: promedio de ejes si hay ambos
    # convertir a arrays ordenados por 'a'
    df = df.sort_values('a').reset_index(drop=True)
    a = df['a'].values.astype(float)
    rho_long = df['rho_long'].values.astype(float)
    rho_trans = df['rho_trans'].values.astype(float)
    # combinamos ejes: promedia geométrica (log-mean) para robustez
    rho_combined = 10**(0.5*(np.log10(np.maximum(rho_long,1e-8)) + np.log10(np.maximum(rho_trans,1e-8))))
    # seleccionamos mejor modelo
    bestN, best_out, all_results = select_best_model(a, rho_combined, max_layers=max_layers)
    # mostrar resultado
    print(f"Mejor número de capas: N = {bestN}")
    print("Estratigrafía (rho_j [ohm·m]):", np.round(best_out['rho'],3))
    print("Espesores (h_j [m]):", np.round(best_out['h'],3))
    print("RMS (log10 space):", best_out['rms'])
    # graficar ajuste
    if plot:
        plt.figure(figsize=(6,4))
        plt.loglog(a, rho_combined, 'ko', label='obs (combinada)')
        plt.loglog(a, best_out['rho_calc'], 'r-x', label=f'fit N={bestN}')
        plt.xlabel('a (m)'); plt.ylabel('rho_a (ohm·m)'); plt.grid(True, which='both', ls='--')
        plt.legend(); plt.title('Ajuste VES (Wenner)')
        plt.show()
    # retornar matriz solicitada [[rho_x],[h_x]]
    return np.array(best_out['rho']), np.array(best_out['h'])

# Ejecutar pipeline de ejemplo (si corres aquí, producirá salida y gráfico)
rho_res, h_res = run_pipeline(csv_path='Libro1.csv', max_layers=5, plot=True)

print("\nSalida final (matriz):")
print("[[rho_x], [h_x]] =")
print("[", rho_res.tolist(), ",", h_res.tolist(), "]")
