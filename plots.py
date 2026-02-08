import matplotlib.pyplot as plt
import pandas as pd


stepDf = pd.read_csv("runs.csv").sort_values("timePercent")

plt.figure(figsize=(9, 5))
plt.plot(stepDf["timePercent"], stepDf["avgExactCount"], marker="o", label="F0^t (истинное)")
plt.plot(stepDf["timePercent"], stepDf["avgHllEstimate"], marker="s", label="Nt (HLL)")
plt.xlabel("t, % обработанного потока")
plt.ylabel("Количество уникальных элементов")
plt.title("График 1: сравнение F0^t и Nt")
plt.grid(alpha=0.25)
plt.legend()

plt.figure(figsize=(9, 5))
timeAxis = stepDf["timePercent"]
hllMean = stepDf["avgHllEstimate"]
hllStd = stepDf["hllEstimateStd"]
plt.plot(timeAxis, hllMean, marker="s", label="E(Nt)")
plt.fill_between(timeAxis, hllMean - hllStd, hllMean + hllStd, alpha=0.25, label="E(Nt) ± sigma")
plt.xlabel("t, % обработанного потока")
plt.ylabel("Оценка уникальных элементов")
plt.title("График 2: статистики оценки")
plt.grid(alpha=0.25)
plt.legend()

bScanDf = pd.read_csv("B_analize.csv").sort_values("bBits")
plt.figure(figsize=(8.5, 5))
plt.plot(bScanDf["bBits"], bScanDf["avgRelError"], marker="o", label="meanRE")
plt.plot(bScanDf["bBits"], bScanDf["theoryBound104"], marker="s", linestyle="--", label="1.04/sqrt(2^B)")
plt.plot(bScanDf["bBits"], bScanDf["theoryBound130"], marker="^", linestyle="--", label="1.3/sqrt(2^B)")
plt.xlabel("B")
plt.ylabel("Относительная ошибка")
plt.title("Сравнение ошибки по B")
plt.grid(alpha=0.25)
plt.legend()

plt.show()
