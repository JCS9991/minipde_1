# MiniPDE — Actividad 1: difusión estacionaria con conductividad variable

Solver de diferencias finitas (volúmenes finitos 1D) para

    -(k(x) u')' = q(x),   0 < x < L
    u(0) = u_left,        -k(L) u'(L) = h_c (u(L) - u_inf)

Unidades (SI): x, L [m]; u [K]; k [W/(m·K)]; q [W/m³]; h_c [W/(m²·K)].

## Instalación y ejecución

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # equivale a: pip install -e ".[dev]"
pytest -q
python examples/activity1_diffusion.py
```

## Estructura

```
src/minipde/
├── mesh.py                 malla uniforme (N nodos, h = L/(N-1))
├── boundary_conditions.py  Dirichlet (izq.) y Robin (der.)
├── operators.py            media en interfaces y filas interiores
├── linear_solvers.py       sistema tridiagonal, Thomas, SciPy, residuo
├── verification.py         normas L∞/L2, orden observado, estudios de refinamiento
└── models/diffusion_stationary.py   problema, casos A y B, balance global
examples/activity1_diffusion.py      caso completo reproducible (figuras y tablas)
examples/activity1_sensitivity.py    (opcional) diagnóstico: ¿detecta el estudio esquemas erróneos?
tests/test_diffusion_stationary.py   ensamblaje, contorno y referencia
tests/test_verification.py           normas, orden, convergencia y balance
reports/  figures/                   informe y figuras/tablas generadas
```

## Convenciones numéricas

- Nodos `i = 0..N-1`; nodo 0 = frontera Dirichlet, nodo `N-1` = frontera Robin.
- Cada fila del sistema es el balance de flujos de su celda de control
  (multiplicado por `h` en nodos interiores y por `h/2` en el nodo Robin).
- `k` en interfaces: media `arithmetic` o `harmonic` (parámetro `interface`).
- Solvers: `thomas` (propio) y `scipy` (`solve_banded`, referencia).

## Casos

- **Caso A (verificación):** `L=1`, `k=1+x`, `u_ex = u_left + sin(πx/3)`;
  `q` y `u_inf` se deducen de `u_ex`.
- **Caso A2 (verificación con k brusca):** misma `k(x)` que el caso B pero con
  solución manufacturada `u_ex = u_left + 10 sin(πx/(3L))`.
- **Caso B (físico):** barra de dos materiales con transición suave (tanh).

## Verificación (qué mide cada cosa)

- **Errores L∞ y L2:** L2 discreta con regla del trapecio; orden observado
  `p = log(E_h/E_{h/2}) / log 2` entre mallas consecutivas (N = 21, 41, 81, 161).
- **Residuo `‖Au−b‖∞`:** mide la precisión de la resolución lineal, no el error de
  discretización (con un solver directo sale ~1e-11).
- **Balance global:** `J(L) − J(0) − ∫q` con `J = −k u'`. Con el esquema conservativo
  debe ser del orden del redondeo; detecta errores de conservación y de fronteras,
  pero no errores locales en el interior.
- **Caso B (sin solución exacta):** orden por autoconvergencia con mallas anidadas.
- **Solvers:** Thomas (propio) frente a `scipy.linalg.solve_banded` y `np.linalg.solve`.
- **Sensibilidad (opcional):** `activity1_sensitivity.py` rompe a propósito la Robin y la
  media de `k` y comprueba que el orden observado cae a 1.

## Estado

- [x] Malla, contornos, ensamblaje, solvers, tests, ejemplo.
- [x] Estudio de convergencia (4 mallas, normas L∞ y L2, orden observado).
- [x] Balance global de flujo y fuente.
- [ ] Informe (6–8 páginas) y declaración de uso de IA.
- [ ] Etiqueta `actividad1-v1.0` y hash del commit en el informe.

## Uso de herramientas de IA

_Pendiente de completar: herramienta, tareas, partes afectadas, comprobaciones
realizadas y cambios tras la revisión personal._
