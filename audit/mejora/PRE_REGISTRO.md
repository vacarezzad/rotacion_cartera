# Fase de mejora: pre-registro (escrito ANTES de correr, 2026-12-08)

Pedido de Diego: hasta 20 pruebas combinando más CEDEARs, distintos topes, más modelos y variantes que aporten.
Motor: `audit/engine.py` (el auditado). Costos base 0,94% por lado; se reporta también el stress 2%.
Sin sorpresa de earnings (la auditoría mostró que no aporta). Hiperparámetros de los modelos SIN tocar.

## Modelos
- **E4-1**: LGBM Huber + Ridge, 1 semilla (la estrategia actual sin sorpresa).
- **E4-5**: igual, pero LGBM promediado en 5 semillas (0-4) antes del ensamble por rank → señal estable.
- **E4+ET**: E4-5 + ExtraTreesRegressor (300 árboles, min_samples_leaf=200, max_features=0,5, imputación mediana),
  ensamble por promedio de ranks de los tres. Mismo walk-forward, purga y embargo.

## Universos
- **U30**: los 30 actuales.
- **U50**: U30 + los 20 de `exp_50.py` (RIOT NFLX CAT LLY BBD PG VALE QCOM ADBE NKE JNJ CRM AMAT AXP C GE MA ANF SID ITUB).
- **PIT30**: en cada rebalanceo, solo son elegibles los 30 de U50 con mayor volumen en dólares (60 días) del subyacente a esa fecha.
  Aproxima un universo point-in-time por liquidez; el pool de 50 sigue elegido con información de hoy.

## Pesos
- **EW**: equiponderado. **IV**: inversa de la volatilidad de 63 días (normalizada a 1).
Buffer de rotación igual que la estrategia: lo que está en cartera se mantiene mientras siga en top k+2.

## Las 20 variantes
| id | universo | modelo | k | pesos | extra |
|---|---|---|---|---|---|
| V01 | U30 | E4-1 | 5 | EW | (referencia: estrategia actual sin sorpresa) |
| V02 | U30 | E4-5 | 5 | EW | |
| V03 | U30 | E4-5 | 8 | EW | |
| V04 | U30 | E4-5 | 10 | EW | |
| V05 | U30 | E4-5 | 8 | IV | |
| V06 | U30 | E4-5 | 10 | IV | |
| V07 | U30 | E4+ET | 5 | EW | |
| V08 | U30 | E4+ET | 8 | EW | |
| V09 | U30 | E4+ET | 8 | IV | |
| V10 | U30 | 50% rank E4-5 + 50% rank momentum 12-1 | 8 | EW | |
| V11 | U50 | E4-5 | 5 | EW | |
| V12 | U50 | E4-5 | 8 | EW | |
| V13 | U50 | E4-5 | 10 | IV | |
| V14 | U50 | E4+ET | 8 | EW | |
| V15 | PIT30 | E4-5 (entrenado en U50) | 5 | EW | |
| V16 | PIT30 | E4-5 | 8 | EW | |
| V17 | PIT30 | E4-5 | 10 | IV | |
| V18 | PIT30 | E4+ET | 8 | EW | |
| V19 | U30 | E4-5 | 5 | EW | core-satellite: 50% EW del universo + 50% top 5 |
| V20 | U30 | E4-5 | 8 | IV | filtro de régimen: si SPY < SMA200 al rebalanceo, 50% de la cartera pasa a BIL |

## Selección y validación
- **Período de selección**: 2012-01 a 2021-12. **Holdout**: 2022-01 a 2026-12 (no se mira para elegir).
- Criterio: mayor Sharpe (rf = BIL) en selección; para pasar, Sharpe ≥ Sharpe del EW del mismo universo y MaxDD no peor que −45%.
  Desempate: menor MaxDD. Se eligen las 3 mejores.
- Se reporta TODO (las 20) en selección, holdout y completo, contra SPY y EW del mismo universo.
- Pruebas múltiples: N = 110 (≈90 previas + 20). DSR del IR contra EW y Bonferroni del p del bootstrap por bloques.
- El ganador se congela para paper trading prospectivo; los números de backtest no se presentan como expectativa.
