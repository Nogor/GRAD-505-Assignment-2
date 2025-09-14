import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
iris = datasets.load_iris(as_frame= True)

import pandas as pd
data = { "weight": [4.17, 5.58, 5.18, 6.11, 4.50, 4.61, 5.17, 4.53, 5.33, 5.14, 4.81, 4.17, 4.41, 3.59, 5.87, 3.83, 6.03,
                     4.89, 4.32, 4.69, 6.31, 5.12, 5.54, 5.50, 5.37, 5.29, 4.92, 6.15, 5.80, 5.26], "group": ["ctrl"] * 10 + ["trt1"] * 10 + ["trt2"] * 10}
PlantGrowth = pd.DataFrame(data)


plt.scatter(iris.frame["sepal length (cm)"],iris.frame["sepal width (cm)"], color = 'red')
plt.scatter(iris.frame["sepal length (cm)"],iris.frame["petal length (cm)"], color = 'yellow')
plt.scatter(iris.frame["sepal length (cm)"],iris.frame["petal width (cm)"], color = 'green')
plt.scatter(iris.frame["sepal width (cm)"],iris.frame["petal length (cm)"], color = 'blue')
plt.scatter(iris.frame["sepal width (cm)"],iris.frame["petal width (cm)"], color = 'black')
plt.scatter(iris.frame["petal length (cm)"],iris.frame["petal width (cm)"], color = 'pink')
plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.show()
mean = np.mean(iris.frame["sepal width (cm)"])
median = np.median(iris.frame["sepal width (cm)"])

print("Mean = ", mean)
print("Median = ", median)

#Since the percentile function will show me the value such that 27% of flowers have a LOWER THAN. i subract 100 from this to see the value that 27% of flowers are higher than
twosevenquant = np.percentile(iris.frame["sepal width (cm)"], [100-27])

print(twosevenquant)



sns.histplot(PlantGrowth["weight"], binwidth = 0.3, color = 'red')
plt.title("wEIGHT with bins 0.3")
plt.xlabel('Value')
plt.xticks([3.3,3.6,3.9,4.2,4.5,4.8,5.1,5.4,5.7,6.0,6.3])
plt.ylabel('Frequency')
plt.show()
print(PlantGrowth)
trt1 = PlantGrowth[(PlantGrowth["group"] == "trt1")]
trt2 = PlantGrowth[(PlantGrowth["group"] == "trt2")]
print(trt1)

trt1sub2 = trt1[(trt1['weight'] < trt2["weight"].min())]
print(trt1sub2)
ctrl_heavy = PlantGrowth[(PlantGrowth["group"] == "ctrl") & (PlantGrowth["weight"] > 5)]

sns.boxplot(x = 'group', y = 'weight', data= PlantGrowth,palette= 'coolwarm')
plt.show()

abovefive = PlantGrowth[(PlantGrowth["weight"] > 5.5)]

freqtable = abovefive['group'].value_counts()
print (freqtable)
labelsint = freqtable.index.to_list()
labels = list(map(str, labelsint))
values = freqtable.values

sns.barplot(x = labels, y = values, palette= 'Accent')
plt.title("Bar Chart showing Weights above 5.5")

plt.xlabel("Group")
plt.ylabel("Frequency")

plt.show()