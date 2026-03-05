import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/Titanic-Dataset.csv")
'''--ilk kontrol--
EDA başlangıcı (Exploratory Data Analysis)
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
'''
#Eksik verileri temizleyelim
df["Age"] = df["Age"].fillna(df["Age"].median()) #ortalama yerine medyan daha mantıklıymış özellikle uç değerler varsa

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0]) #en çok kullanılan değerle doldurdum null'ları
#print(df["Embarked"].tail())

#cabinde çok eksik var o yüzden drop et
df = df.drop(columns=["Cabin"])

#hayatta kalıp kalmamasını tahmin edeceğinden bazı colums gereksiz mesela passengerId, Name, Ticket silelim
df = df.drop(columns=["PassengerId", "Name", "Ticket"]) #feature selection
#şimdi de yeni columns üretelim
df["FamilySize"] = df["SibSp"] + df["Parch"] +1 #SibSp kardeşler ve eş sayısını veren sütun parch ebevyen çocuk sayısı falan 

#Ageleri gruplara ayıralım
df["AgeGroup"] = pd.cut(
  df["Age"], 
  bins=[0,12,18,35,60,100], 
  labels=["Child","Teen","Young","Adult","Senior"])
df = pd.get_dummies(df, columns=["AgeGroup"]) #makine stringten çok anlamıyor get_dummies yeni sütunlar oluşturarak bool değerler atar
df = df.drop(columns=["SibSp",  "Parch"]) #agegroup yaptın artık age gereksiz sibsp ve parchta yeni sütunlar oluşturdun artık gereksizler - YAŞ SÜTUNUNU GRAFİK İÇİN TUTUYORUZ

df["IsAlone"] = (df["FamilySize"] == 1).astype(int) #booldan intye çevirdim

#kategorik verileri sayıya çevirelim
df["Sex"] = df["Sex"] .map({"male":0, "female":1})

#one-hot encoding
df = pd.get_dummies(df, columns=["Embarked"], dtype=int) #bu kod embarked sütununu alıp içinde c q s var ya embarked_c gibi yeni sütun oluşturup eğer o limadan binmişse 1 binmemişse 0 olarak atıyor . bool olarak da atanabilir
'''--Son kontrol--'''
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

#EDA grafiği çizme

#cinsiyete göre hayatta kalma grafiği verdi kadın(1) erkek(0) x ekseni
#hayatta kalma(1), ölme(0)
"""
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival Count by Sex")
plt.show()


sns.histplot(df["Age"], bins=30)
plt.title("Age Distribution")
plt.show()

sns.countplot(x="Embarked_S", hue="Survived", data=df)
plt.title("Survival by Embark Port")
plt.show()
"""
