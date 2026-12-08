# Fase de mejora: resultados de las 20 variantes

Pre-registro: [`PRE_REGISTRO.md`](PRE_REGISTRO.md), commiteado antes de correr (`e4c6b1b`). Scripts: `m01_models.py` (modelos) y `m02_variants.py` (variantes). Datos: `audit/out/mejora_resultados.csv` y `mejora_curvas.csv`.

## Veredicto

**Ninguna variante pasa el criterio pre-registrado:** ninguna tiene un Sharpe mayor o igual al del B&H equiponderado de su universo en el período de selección (2012-2021). Ninguna sobrevive a la corrección por 110 pruebas: el Bonferroni mínimo es 0,69 y el DSR máximo 0,946, por debajo de 0,95. **No hay una "ganadora" en sentido estricto.**

Lo que sí sale claro:
1. **Promediar 5 semillas** estabiliza la señal sin perder retorno: V02 da 44,1% contra 46,0% de V01 con una sola semilla, dentro del ruido de semilla (38-47%).
2. **Diversificar más (top 8 o 10)** baja el MaxDD de −41/−43% a −33% y acerca el Sharpe al del EW. Lo paga con CAGR: 34-37% contra 44%.
3. **Ampliar a 50 CEDEARs** sube el CAGR (V11: 49,9%), pero el drawdown se va a −61%.
4. **El universo point-in-time por liquidez** (el más honesto) empeora todo: 33% de CAGR y Sharpe 0,92, contra 19,3% y 0,93 de su EW. Con selección de universo más realista, la ventaja ajustada por riesgo desaparece.
5. **No suman:** ExtraTrees, pesos por volatilidad inversa, el núcleo de 50% EW, el filtro SMA200 y la mezcla con momentum.

## Tabla (costos base 0,94% por lado; Sharpe con rf = BIL)

| id | Variante | Sharpe sel. (EW) | MaxDD sel. | CAGR holdout 22-26 | Sharpe hold. (EW) | CAGR total | Sharpe total | MaxDD total | CAGR stress 2% | p vs EW | DSR N = 110 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V04 | U30, E4 5 semillas, top 10 | 1,40 (1,40) | −32% | 23,7% | 0,71 (0,73) | 33,9% | 1,13 | −33% | 30,6% | 0,012 | 0,85 |
| V01 | U30, E4 1 semilla, top 5 | 1,39 (1,40) | −43% | 36,7% | 0,89 (0,73) | 46,0% | 1,20 | −43% | 41,5% | 0,006 | 0,95 |
| V03 | U30, E4 5 semillas, top 8 | 1,37 (1,40) | −33% | 27,0% | 0,78 (0,73) | 36,5% | 1,15 | −33% | 33,0% | 0,010 | 0,87 |
| V10 | U30, E4 + momentum, top 8 | 1,35 (1,40) | −37% | 25,0% | 0,72 (0,73) | 34,8% | 1,10 | −37% | 31,3% | 0,009 | 0,76 |
| V07 | U30, E4 + ET, top 5 | 1,32 (1,40) | −41% | 33,7% | 0,87 (0,73) | 43,2% | 1,16 | −41% | 39,4% | 0,012 | 0,90 |
| V08 | U30, E4 + ET, top 8 | 1,32 (1,40) | −33% | 26,2% | 0,74 (0,73) | 35,1% | 1,10 | −34% | 31,7% | 0,024 | 0,80 |
| V06 | U30, E4 5 semillas, top 10, vol. inv. | 1,32 (1,40) | −34% | 20,4% | 0,65 (0,73) | 29,0% | 1,06 | −34% | 25,2% | 0,086 | 0,44 |
| V19 | U30, top 5 + 50% núcleo EW | 1,30 (1,40) | −34% | 19,0% | 0,61 (0,73) | 27,9% | 1,03 | −34% | 24,9% | 0,18 | 0,31 |
| V05 | U30, E4 5 semillas, top 8, vol. inv. | 1,30 (1,40) | −36% | 24,7% | 0,75 (0,73) | 32,1% | 1,09 | −36% | 28,0% | 0,034 | 0,63 |
| V02 | U30, E4 5 semillas, top 5 | 1,28 (1,40) | −41% | **41,6%** | **1,01** (0,73) | 44,1% | 1,18 | −41% | 39,7% | 0,010 | 0,92 |
| V09 | U30, E4 + ET, top 8, vol. inv. | 1,26 (1,40) | −36% | 24,6% | 0,72 (0,73) | 31,2% | 1,05 | −36% | 27,2% | 0,062 | 0,57 |
| V11 | U50, E4 5 semillas, top 5 | 1,24 (1,26) | −61% | 36,9% | 0,84 (0,64) | 49,9% | 1,10 | −61% | 44,1% | 0,010 | 0,94 |
| V12 | U50, top 8 | 1,23 (1,26) | −48% | 26,7% | 0,70 (0,64) | 39,5% | 1,04 | −48% | 34,4% | 0,015 | 0,88 |
| V20 | U30, top 8, vol. inv. + régimen SMA200 | 1,21 (1,40) | −36% | 19,8% | 0,66 (0,73) | 26,9% | 1,01 | −36% | 22,6% | 0,29 | 0,16 |
| V15 | Point-in-time 30, top 5 | 1,19 (1,20) | −41% | 20,5% | 0,56 (0,52) | 32,9% | 0,92 | −54% | 28,3% | 0,025 | 0,80 |
| V14 | U50, E4 + ET, top 8 | 1,19 (1,26) | −46% | 33,6% | 0,84 (0,64) | 40,7% | 1,07 | −46% | 35,7% | 0,014 | 0,90 |
| V13 | U50, top 10, vol. inv. | 1,15 (1,26) | −34% | 30,8% | 0,84 (0,64) | 32,3% | 1,03 | −37% | 27,1% | 0,022 | 0,77 |
| V16 | Point-in-time 30, top 8 | 1,11 (1,20) | −36% | 20,8% | 0,60 (0,52) | 27,0% | 0,89 | −52% | 23,1% | 0,041 | 0,68 |
| V17 | Point-in-time 30, top 10, vol. inv. | 1,03 (1,20) | −32% | 16,5% | 0,53 (0,52) | 21,4% | 0,82 | −48% | 17,1% | 0,22 | 0,26 |
| V18 | Point-in-time 30, E4 + ET, top 8 | 1,02 (1,20) | −37% | 16,5% | 0,49 (0,52) | 23,9% | 0,80 | −55% | 20,2% | 0,15 | 0,41 |
| — | B&H EW U30 | 1,40 | −29% | 19,2% | 0,73 | 24,9% | 1,15 | −30% | 24,2% | | |
| — | B&H EW U50 | 1,26 | −32% | 16,3% | 0,64 | 22,5% | 1,04 | −32% | 21,8% | | |
| — | B&H EW point-in-time 30 | 1,20 | −30% | 13,6% | 0,52 | 19,3% | 0,93 | −38% | 18,3% | | |
| — | SPY | 1,01 | −32% | 10,6% | 0,45 | 14,0% | 0,81 | −32% | 13,9% | | |

"p vs EW" es el bootstrap por bloques de 63 días (una cola) sobre todo el período, sin corregir. Con Bonferroni N = 110, todas dan ≥ 0,69.

## Recomendación para congelar y hacer paper trading

Como ninguna pasa el criterio, no hay una ganadora estadística. Si igual querés operar, la elección es de **perfil de riesgo**, no de evidencia:

- **Conservadora: V04** (U30, E4 promediado en 5 semillas, sin sorpresa, top 10 equiponderado, trimestral, buffer top 12). Es la mejor por el criterio pre-registrado y la de menor drawdown: −33% en total y en holdout. En el holdout supera al EW por +4,5 pp, con el mismo Sharpe.
- **Agresiva: V02** (igual, pero top 5). Es la mejor del holdout (41,6%, Sharpe 1,01 contra 0,73 del EW, p = 0,05), con drawdown de −41%. Elegirla mirando el holdout es, en parte, data snooping.
- **Benchmark obligatorio en el paper:** el B&H EW U30 y SPY, en paralelo.

Ambas sacan la sorpresa de earnings y fijan las semillas 0-4, así que la señal deja de depender del azar del entrenamiento.
