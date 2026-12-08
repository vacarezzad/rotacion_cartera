# Auditoría cuantitativa independiente: E4 + sorpresa de earnings (top 5, 30 CEDEARs)

Fecha: 2026-12-08 · Datos hasta 2026-12-03 · Rama `claude/project-thread-b8ny99`, carpeta `audit/`.

## Veredicto: PARCIALMENTE VALIDADA

- **Lo que se valida.** No hay look-ahead ni leakage: 19 tests automatizados lo verifican y pasan. El resultado se reproduce en orden de magnitud desde precios crudos, con un motor independiente que coincide al centavo con el original. El modelo E4 tiene poder de ranking real dentro del universo: IC 0,08, t Newey-West 3,0. Además resiste los cuatro escenarios de costos (38,5% CAGR con 2% por lado).
- **Lo que no se valida.**
  1. El **48,1% publicado no es reproducible desde el repo** (depende de un pickle no versionado). Desde cero da **43,4%**, y con otras semillas de LightGBM queda entre 38,6% y 46,9% (mediana 41,3%; ninguna llega a 48,1%).
  2. **La sorpresa de earnings no agrega valor:** E4 solo rinde 45,2% contra 43,4% de E4 + sorpresa (p = 0,60).
  3. **Ajustado por riesgo no supera al B&H equiponderado del mismo universo.** La diferencia de Sharpe es −0,00, con IC95 [−0,33; +0,31]. La volatilidad es de 34% contra 20%, con beta 1,43 contra SPY.
  4. El exceso de CAGR sobre el EW (+18,6 pp) es significativo aislado (p = 0,01), pero **no sobrevive a Bonferroni** con las ~90 variantes probadas (p ajustado 0,9).
  5. **Está muy concentrado.** Sin las 5 mejores operaciones de 111, el CAGR cae a 21%, por debajo del EW (25%). Los años 2026 y 2020 explican el 63% del exceso.
  6. **El universo tiene sesgo de supervivencia** que no se puede corregir con los datos disponibles. El propio B&H de esos 30 tiene un alfa Fama-French de 12% anual (t = 6), señal de que son ganadores ex post. Contra SPY, el resultado **no es evidencia de implementabilidad histórica**.

Conclusión operativa: el modelo **ordena mejor que el azar y que el momentum simple** dentro de un universo de ganadores, pero el número de 48% no debe usarse como expectativa. Lo defendible es esto: **más retorno que el EW del mismo universo, con mucho más riesgo, y sin mejor Sharpe**. La parte de sorpresa de earnings no está respaldada.

---

## 1. Reproducibilidad

| Pregunta | Respuesta |
|---|---|
| Script del 48,1% | `experiments/exp_30e.py`, fila "T1 E4 + sorpresa k=5" de `results/results_30e/u30e_resumen.csv`. No es `exp_30f.py`, que solo produce "E4 + fundamentals" dentro del modelo (37,5%). |
| Predicciones | `exp_30e.py` lee `results_30f/preds30f.pkl[reg63]`, que a su vez copia `results_30/preds30.pkl` de `exp_30.py`. **Ninguno de los dos pickles está versionado** (`.gitignore: *.pkl`). |
| Datos | `data_etf/` de la rama `claude/ml-ohlcv-backfill` de App-Financiera (yfinance `auto_adjust=True`), bajados alrededor del 2026-11-24. El repo hoy tiene `data/prices/` con la misma fuente, re-bajada cada viernes. |
| Configuración | `tml/config.py` (costo por lado = 0,5%·1,21 + 0,08% + 0,25% = **0,935%**), walk-forward trimestral desde 2012, validación de 12 meses, purga de 63 + 5 días, LGBM Huber + Ridge(α = 1000) y ensamble por rank. Score = 0,75·rank(E4) + 0,25·rank(sorpresa, NaN → 0,5). Top 5 con buffer top 7, rebalanceo el último hábil de ene/abr/jul/oct y ejecución en la apertura siguiente. |
| Motor | `experiments/exp_v3.run_weights` (apertura → apertura, costo = Σ\|Δw\|·c). **No es** `tml/backtest.py`, que es el motor triple-barrier de la versión v2 y no se usa para este resultado. |
| Versión de código del README | Commit `adb083d`/`8adca69` (2026-11-26); el README no cambió los números desde `exp_30e`. |
| Costos descontados | 0,935% por lado sobre el turnover real (comisión IOL + IVA + derechos + medio spread estimado). No incluye prima/descuento del CEDEAR, CCL ni retención de dividendos. |

**Reproducción desde cero** (`r01_reproduce.py`: precios → features → walk-forward → score → equity, sin leer ningún resultado previo):

| | CAGR | Sharpe (rf = 0) | MaxDD |
|---|---|---|---|
| README | 48,1% | 1,32 | −37% |
| Reproducción, motor original | 43,4% | 1,23 | −44,3% |
| Reproducción, motor independiente `audit/engine.py` | 43,4% | 1,23 | −44,3% (diferencia diaria máxima 0,0) |
| Rango con 6 semillas de LightGBM (`r01b_seeds.py`) | 38,6% a 46,9% (mediana 41,3%) | 1,14 a 1,29 | −37% a −40% |

La correlación de retornos diarios entre la curva publicada y la reproducida es 0,98. La diferencia viene de la aleatoriedad del modelo (semilla, versión de LightGBM) y de la re-descarga de precios ajustados. **El 48,1% es una realización favorable dentro de un rango, no un valor puntual estable.**

Trazabilidad completa en `audit/out/`: `preds_u30.pkl` (predicciones OOS por fecha y activo), `01_score_T1.csv`, `01_pesos_T1.csv` (pesos en cada ejecución), `01_trades_T1.csv` (cada orden con fecha y precio de apertura) y `01_equity_T1.csv`.

## 2. Look-ahead y leakage

Tests en `audit/tests/test_lookahead.py` (`cd audit && python -m pytest -q tests`): **19 de 19 pasan**.

| Control | Test | Resultado |
|---|---|---|
| Features disponibles al cierre de t | Se recalculan con los datos cortados en t, en 6 fechas, y deben ser idénticas | OK |
| Sorpresa de earnings | El valor en t usa solo reportes con fecha < t, en 6 fechas × 30 activos. NVDA 2026-11-17 (after-close) no es visible el 17 y sí el 18 | OK |
| Alineación de labels | y(t) = apertura(t + 64) / apertura(t + 1) − 1 | OK |
| Purging y embargo | En cada uno de los 60 folds, la última etiqueta de train/val termina antes de la primera fecha de test | OK |
| Invariancia de predicciones | Se perturban con ruido todos los precios posteriores al 2020-02-14 y las predicciones OOS hasta esa fecha quedan idénticas | OK |
| Ejecución t + 1 | Un salto entre la decisión y la apertura siguiente no se captura | OK |
| Costos por lado | Comprar 100% cuesta c; rotar 100% cuesta 2c | OK |
| Historia mínima | Ningún activo recibe score antes de tener 1 año de precios | OK |

Observaciones que no son leakage pero conviene saber:
- La sorpresa se usa recién desde el **día hábil siguiente** al reporte, lo que es conservador. El consenso y el EPS reportado vienen de yfinance, que no garantiza datos point-in-time (no se pueden verificar revisiones ni la base GAAP/ajustada). No hay estados financieros en el score: EDGAR es solo semáforo.
- Los splits y dividendos vienen del ajuste de yfinance, que es hacia atrás. Las features usan ratios y ranks, que son invariantes a la escala, así que el ajuste no filtra información.
- Los ratios CEDEAR no intervienen: el backtest es sobre el subyacente en USD.

## 3. Universo

El universo son los 30 CEDEARs más líquidos de BYMA en **noviembre de 2026**. **No se puede construir un universo point-in-time**: no hay historia de listados de CEDEARs en BYMA ni de su liquidez (Supabase `cedear_ccl_diario` arranca en nov-2026), y desde este entorno no hay acceso a bases de constituyentes históricos. Sesgo cuantificado:

- El **B&H equiponderado de los 30 rinde 24,9% contra 14,0% de SPY**, con un alfa Fama-French 5 + Momentum de **12,2% anual (t = 6,1)**. Ningún índice investible tiene ese alfa: es la marca de un universo elegido entre ganadores ex post.
- La estrategia **amplifica** ese sesgo: sobrepondera los nombres que después resultaron los grandes ganadores (TSLA, MRNA, NVDA y AMD explican el 57% de la contribución).

Re-entrenando **todo** el pipeline en cada universo (`r03_universe.py`, costos base, Sharpe con rf = 0):

| Universo | E4 + sorpresa | E4 solo | Mom 12-1 | B&H EW | SPY | T1 − EW |
|---|---|---|---|---|---|---|
| 30 actuales | 43,4% / 1,23 | 45,2% / 1,26 | 35,3% | 24,9% / 1,22 | 14,0% | +18,6 pp |
| Subconjunto común con historia ≤ 2010 (25) | 34,3% / 1,06 | 35,9% / 1,07 | 24,6% | 23,8% / 1,19 | 14,0% | +10,4 pp |
| Sin NVDA, MELI, TSLA, META (26) | 34,3% / 1,16 | 31,7% / 1,08 | 23,3% | 22,0% / 1,17 | 14,0% | +12,3 pp |
| Sin los 5 mayores ganadores B&H (NVDA, TSLA, AVGO, AMD, TSM) | 31,0% / 1,07 | 30,9% / 1,03 | 20,9% | 20,5% / 1,13 | 14,0% | +10,5 pp |
| Sin los 5 mayores contribuyentes del modelo (TSLA, MRNA, NVDA, AMD, VIST) | 17,9% / 0,72 | 18,1% / 0,72 | 18,2% | 19,4% / 1,07 | 14,0% | **−1,5 pp** |

Lectura: fuera del universo original, el exceso contra el EW se reduce a unos 10 a 12 pp y **en ningún universo el Sharpe supera al del EW**. Si se quitan los cinco nombres que generaron el resultado, el modelo no le gana ni al EW ni al momentum. Este último test es adverso por construcción, porque esos nombres se eligen ex post; se reporta porque estaba pedido.

## 4. Benchmarks y ablaciones (tabla única)

Mismo motor, mismas fechas (rebalanceos trimestrales desde el 2012-01-31) y mismo universo elegible. Costo base 0,94% por lado. Sharpe y Sortino con tasa libre de riesgo BIL. Detalle completo en `out/02_tabla_benchmarks.csv`.

| # | Estrategia | CAGR | Vol | Sharpe | Sortino | MaxDD | Calmar | Turnover/año | ΔCAGR vs SPY | ΔCAGR vs EW | IR vs EW |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SPY B&H (retorno total) | 14,0% | 16,0% | 0,81 | 1,12 | −32,0% | 0,44 | 0,07 | 0 | −10,9 pp | −1,21 |
| 2 | B&H equiponderado del universo | 24,9% | 19,9% | 1,15 | 1,62 | −30,3% | 0,82 | 0,51 | +10,9 pp | 0 | |
| 3 | Momentum 12-1 top 5 | 35,3% | 32,7% | 1,05 | 1,50 | −42,9% | 0,82 | 2,54 | +21,3 pp | +10,4 pp | 0,58 |
| 4 | Momentum relativo a SPY (dual) top 5 | 35,3% | 32,7% | 1,05 | 1,50 | −42,9% | 0,82 | 2,54 | +21,3 pp | +10,4 pp | 0,58 |
| 5 | **E4 sin sorpresa** | **45,2%** | 34,2% | **1,22** | 1,79 | −43,8% | 1,03 | 2,83 | +31,1 pp | +20,3 pp | 0,89 |
| 6 | Sorpresa sin E4 | 31,0% | 29,6% | 1,01 | 1,47 | −41,5% | 0,75 | 3,75 | +17,0 pp | +6,1 pp | 0,43 |
| 7 | **E4 + sorpresa (estrategia)** | **43,4%** | 34,2% | 1,18 | 1,74 | −44,3% | 0,98 | 3,25 | +29,4 pp | +18,5 pp | 0,85 |
| 8 | Ranking aleatorio (mediana de 1000) | 17,2% | | | | | | | | −7,7 pp | |
| 9 | Top 5 por retorno de 3 meses | 34,3% | 32,5% | 1,03 | 1,51 | −41,9% | 0,82 | 5,14 | +20,3 pp | +9,4 pp | 0,51 |

Notas:
- (4) "Momentum relativo a SPY" ordenado por (r_i − r_SPY) es matemáticamente idéntico a (3). Se implementó como dual: el slot pasa a SPY si el activo no le gana a SPY en 12-1. En ninguna de las 59 fechas pasó, así que la curva coincide con (3).
- (8) Distribución de 1000 rankings aleatorios con el mismo top 5 y buffer: CAGR p5/p50/p95 = 10,9 / 17,2 / 24,4%. La estrategia queda en el **percentil 100**. El aleatorio rinde menos que el EW por costos y por concentración.
- **Valor incremental.** E4 sobre momentum suma +9,9 pp de CAGR (IC95 −3,8 a +25,5; p = 0,09) y +0,17 de Sharpe: probable pero no concluyente. La sorpresa sobre E4 suma **−1,8 pp** (IC95 −14,6 a +11,4; p = 0,60): **ningún valor**.

## 5. Retornos y datos

`r05_data.py` compara la fuente de la estrategia con una descarga fresca de yfinance sin ajustar (con dividendos y splits) y con la API de Nasdaq (ajustada solo por splits, desde 2016-12), ambas bajadas por GitHub Actions (`.github/workflows/audit_ext.yml`). Tiingo no se evaluó: no hay API key.

- **Todos los activos y SPY usan retorno total** (Adj Close). No se mezclan series: el diferencial TR − precio coincide con el rendimiento por dividendo de cada activo (SPY 1,7 contra 1,4%, PBR 14 contra 13%, KO 3,4 contra 3,1%).
- Las aperturas están ajustadas con el mismo factor que los cierres (error máximo 1%, solo en PEP y UNH en fechas aisladas).
- No hay días faltantes contra el calendario NYSE, ni rachas de precios congelados, ni splits mal aplicados: 0 días con diferencia mayor a 2% contra Nasdaq, salvo PBR (21 días, por dividendos extraordinarios) y TSM (3).
- Los saltos mayores a 30% son eventos reales que confirman ambas fuentes (por ejemplo, NVDA +31% el 2026-11-23).
- Ejecutando la estrategia en 2017-2026 con precios de Nasdaq (sin dividendos): 44,8% contra 49,0% con retorno total, y SPY 12,2% contra 14,2%. Es consistente.
- Pendiente para un inversor en CEDEARs: EE.UU. retiene 30% de los dividendos, así que el retorno total de la cartera está sobrestimado en unos 0,1 a 0,4 pp por año. Es menor para esta cartera growth.

## 6. Costos y ejecución

| Costo por lado | E4 + sorpresa | E4 solo | Momentum | EW | SPY | T1 − EW |
|---|---|---|---|---|---|---|
| Optimista 0,50% | 45,5% | 47,0% | 36,9% | 25,2% | 14,1% | +20,3 pp |
| Base 0,94% | 43,4% | 45,2% | 35,3% | 24,9% | 14,0% | +18,5 pp |
| Conservador 1,50% | 40,8% | 42,9% | 33,4% | 24,6% | 14,0% | +16,2 pp |
| Stress 2,00% | 38,5% | 40,8% | 31,7% | 24,2% | 13,9% | +14,3 pp |

- **Supuestos:** todos los porcentajes anteriores, incluido el medio spread de 0,25% del base.
- **Observado** (Supabase `cedear_ccl_diario`, 19 ruedas de nov-dic 2026): la prima del CEDEAR contra el subyacente al CCL mediano tiene un desvío absoluto medio de 0,3% (MSFT, AAPL) a 1,5% (MRVL), y de 2,2% en NVDA por desfase horario. Es ruido de ejecución que el 0,25% del base subestima; el escenario conservador lo cubre. Todavía no hay órdenes reales en `operaciones.csv` para medir comisiones efectivas.
- **Operabilidad:** los 30 tienen CEDEAR con volumen diario medio entre ARS 374 millones (UNH) y 31.000 millones (NVDA), varios órdenes de magnitud por encima de una orden de ARS 100-200 mil. Ninguno de los activos seleccionados es inoperable hoy. No se puede verificar si cada CEDEAR existía y era líquido en cada fecha histórica (ver sección 3).
- El turnover es de 3,25 por año: unas 2,6 rotaciones completas de cartera. El costo es de unos 3 pp por año en el escenario base.

## 7. Robustez estadística

**IC cross-seccional** contra el retorno a 63 días, en fechas de rebalanceo (59 trimestres, sin solapamiento):

| Señal | IC medio | IC IR | t | % IC > 0 | t Newey-West (semanal) |
|---|---|---|---|---|---|
| E4 + sorpresa | 0,087 | 0,33 | 2,55 | 59% | 3,26 |
| E4 | 0,083 | 0,31 | 2,38 | 56% | 3,03 |
| Sorpresa | 0,055 | 0,24 | 1,83 | 58% | 2,14 |
| Momentum 12-1 | 0,062 | 0,25 | 1,90 | 58% | 1,31 |
| Retorno 3m | 0,049 | 0,22 | 1,72 | 63% | 0,68 |

**Bootstrap circular por bloques** (bloque de 63 días, 5000 réplicas; p con H0 impuesta centrando el diferencial; robusto a bloques de 21, 126 y 252 días):

| Comparación | ΔCAGR | IC95 | p | ΔSharpe | IC95 |
|---|---|---|---|---|---|
| E4 + sorpresa vs SPY | +29,5 pp | [11,1; 51,8] | 0,001 | +0,32 | [−0,11; 0,73] |
| E4 + sorpresa vs EW | +18,6 pp | [2,9; 37,0] | 0,010 | −0,00 | [−0,33; 0,31] |
| E4 + sorpresa vs momentum | +8,1 pp | [−8,5; 25,8] | 0,16 | +0,13 | [−0,22; 0,47] |
| Valor de la sorpresa (T1 vs E4) | −1,8 pp | [−14,6; 11,4] | 0,60 | −0,04 | [−0,29; 0,22] |
| Valor de E4 (E4 vs momentum) | +9,9 pp | [−3,8; 25,5] | 0,09 | +0,17 | [−0,12; 0,47] |
| EW universo vs SPY | +10,9 pp | [6,1; 16,2] | 0,000 | +0,32 | [0,12; 0,51] |

**Pruebas múltiples.** El README declara unas 90 variantes probadas.
- Bonferroni sobre p = 0,010 (T1 contra EW) da **0,9**: no es significativo.
- El Deflated Sharpe Ratio (Bailey y López de Prado), usando el IR contra EW y la varianza de los 31 Sharpes documentados de variantes de rotación, da una probabilidad de 0,98 de que el IR verdadero sea mayor que 0 con N = 90. El SR absoluto pasa trivialmente, pero no es la pregunta relevante.
- El IC tiene t de 2,5 a 3,3, en el límite del umbral t > 3 que recomiendan Harvey, Liu y Zhu.
- Conclusión: **evidencia moderada de exceso de retorno contra el EW y nula de mejor ajuste por riesgo.**

**Dependencia:** autocorrelación del exceso trimestral 0,17 (Ljung-Box p = 0,20) y correlación media entre activos 0,29. Los 59 trimestres son la muestra efectiva; no se usó ningún test t sobre datos diarios solapados.

**Por año** (`out/04_por_anio.csv`): le gana al EW en 9 de 15 años. Pierde 2012 (−17 pp), 2014, 2015, 2017, 2023 y 2025 (−43 pp). **Hasta 2025 inclusive:** 36,9% de CAGR contra 24,8% del EW, **Sharpe 1,11 contra 1,22**; un solo año, 2026 (+142 pp contra el EW), sube el resultado total.

| Período | E4 + sorpresa | E4 solo | Momentum | EW | SPY |
|---|---|---|---|---|---|
| 2012-2015 | 18,3% | 22,9% | 25,8% | 16,0% | 13,7% |
| 2016-2019 | 51,5% | 52,7% | 32,9% | 30,1% | 14,7% |
| 2020-2022 | 67,4% | 87,3% | 49,4% | 21,3% | 7,3% |
| 2023-2026 | 46,4% | 34,3% | 39,0% | 32,0% | 19,4% |

## 8. Robustez económica

- **Por activo** (`out/06_por_activo.csv`): TSLA 19%, MRNA 17%, NVDA 12%, AMD 9% y VIST 8% de la contribución. 23 de los 30 activos pasaron por la cartera alguna vez.
- **Por operación:** 111 tramos de tenencia, 65% ganadores, mediana +10,5% y media +55%. La distribución es muy asimétrica. Las mejores operaciones son MRNA 2020-22 (+693%), TSLA 2019-22 (+1010%), AMD 2016-19 (+752%) y NVDA 2015-18 (+994%).
- **Sin las mejores N operaciones** (ese tramo rinde 0): N = 1 da 38,0%, N = 3 da 28,7%, **N = 5 da 21,2%, por debajo del EW** (24,9%), y N = 10 da 11,1%.
- **Por año:** 2026 aporta el 37% del exceso logarítmico total contra el EW, 2020 el 26% y 2016 el 25%. 2025 resta 21%.
- **Episodios de estrés:** Q4-2018 −25% (EW −12%), abr-2025 −16% (EW −10%), COVID feb-abr 2020 +9% (EW −4%) y 2022 −19% (EW −23%). En los días con VIX > 30 cae más que el EW y que SPY.
- **Factores** (semanal, HAC):
  - Contra FF5 + Momentum, el alfa es de 28% anual (t = 4,0), con beta de mercado 0,90 y RMW −0,55 (sesgo a empresas de baja rentabilidad o growth). Pero el EW del universo también tiene un alfa de 12% (t = 6,1): el alfa FF mide sobre todo la selección del universo.
  - Contra los factores del propio universo (EW, momentum del universo, QQQ − EW), **el alfa es de 2,4% anual (t = 0,5)**, con beta 1,25 al EW y 0,37 al momentum del universo.
  - Exposición: 70% del peso en tecnología/growth contra 60% del EW; beta diaria contra SPY 1,43.
  - **El resultado se explica por apalancamiento implícito al universo (beta 1,25) más una carga de momentum. No hay selección superior estadísticamente detectable una vez descontados esos factores.**

## 9. Errores encontrados (priorizados)

| # | Prioridad | Hallazgo | Efecto |
|---|---|---|---|
| 1 | Alta | El número publicado (48,1% / 1,32 / −37%) no es reproducible desde el repo: depende de pickles no versionados y de una corrida con semilla y datos no fijados. | Desde cero da 43,4% / 1,23 / −44%; con 6 semillas, 38,6% a 46,9% (mediana 41,3%) |
| 2 | Alta | Universo elegido por la liquidez de hoy (sesgo de supervivencia); no hay universo point-in-time. | El EW del universo tiene alfa FF de 12% por año; fuera de este universo el exceso cae a 10-12 pp. El resultado contra SPY no es implementable históricamente. |
| 3 | Alta | El resultado está concentrado en pocas operaciones y años. | Sin las 5 mejores operaciones de 111, queda por debajo del EW; hasta 2025, Sharpe por debajo del EW. |
| 4 | Media | El aporte de la sorpresa de earnings (+2,6 pp en `exp_30e`) no se replica. | Desde cero: −1,8 pp (p = 0,60). La mejora del README es ruido de una corrida. |
| 5 | Media | La significancia se presentó sin corrección por pruebas múltiples ("t = 3,5"). | p = 0,01 aislado; Bonferroni con 90 variantes da 0,9; DSR del IR 0,98. |
| 6 | Media | El README compara Sharpe con rf = 0 y omite que el ajuste por riesgo no mejora. | ΔSharpe contra EW = 0,00 [−0,33; 0,31]; vol 34% contra 20%; beta 1,43. |
| 7 | Baja | El benchmark EW del README usa otro motor (cierre → cierre, rebalanceo mensual, sin costos). | EW pasa de 25,7% a 24,9% con el motor común; el efecto es chico. |
| 8 | Baja | `make_signal.py` entrena el Ridge con fit + validación, mientras el backtest lo entrena solo con fit. | El modelo en producción no es idéntico al backtesteado; el efecto es menor. |
| 9 | Baja | Costos sin prima/CCL del CEDEAR ni retención de dividendos de 30%. | Cubierto por los escenarios de 1,5 a 2%. |
| 10 | Baja | Consenso y EPS de yfinance sin garantía point-in-time. | No verificable con fuentes gratuitas. |
| 11 | Informativo | `tml/backtest.py` no es el motor de este resultado (es el triple-barrier de la versión v2). | Solo documentación. |

No se encontraron errores de look-ahead, de alineación temporal ni de ejecución.

## Cómo reproducir

```bash
pip install -r requirements.txt pytest statsmodels matplotlib
cd audit
python r01_reproduce.py      # ~2 min: predicciones desde cero + equity (cachea out/preds_u30.pkl)
python r01b_seeds.py         # sensibilidad a semilla (~15 min)
python r02_ablations.py      # benchmarks, ablaciones, costos, 1000 aleatorios
python r03_universe.py       # re-entrena en 4 universos alternativos
python r04_stats.py          # IC, bootstrap, DSR, por año/subperíodo
python r05_data.py           # auditoría de datos (requiere audit/ext/data, ver workflow audit_ext.yml)
python r06_economic.py       # concentración y factores
python r08_plots.py          # out/curvas_auditoria.png
python -m pytest -q tests    # 19 tests de look-ahead / alineación / ejecución
```

Restricciones respetadas: no se optimizó ningún parámetro, no se agregaron features, no se cambió la estrategia y se reportan todos los resultados, incluidos los negativos. El único benchmark central es SPY, junto con el EW del mismo universo.
