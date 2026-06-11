import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import sys

def create_dataframe() :
    tmp_value = ""

    df = pd.read_csv("Student_Dataset.csv", sep=",", header=None, names=["id", "Color", "Testimony"])
    df.fillna("0x000000", inplace=True)
    for i in df.index :
        if df.at[i, 'Testimony'] == "0x000000" :
            tmp_value = df.at[i, 'Color']
            df.at[i, 'Color'] = df.at[i, 'Testimony']
            df.at[i, 'Testimony'] = tmp_value
    return df

def vectorize_data(df) :
    stop_words_list = (list(ENGLISH_STOP_WORDS) +
                       ["ve", "ll", "re", "d", "s", "t", "m", "doctor", "doc", "or", "and","feel", "especially"])

    vectorizer = TfidfVectorizer(stop_words=stop_words_list, max_df=0.80, min_df=2, lowercase=True)

    vectorized_datas = vectorizer.fit_transform(df['Testimony'])
    return vectorized_datas, vectorizer

def create_model(vectorized_datas) :
    kmeans_no_pca = KMeans(n_clusters=10, random_state=42)

    kmeans_no_pca.fit(vectorized_datas)
    return kmeans_no_pca

def predict_new_data(new_datas, vectorizer, kmeans) :
    new_patients = pd.DataFrame(new_datas)
    vectorized_new_patients = vectorizer.transform(new_patients['Testimony'])
    predicted_cluster = kmeans.predict(vectorized_new_patients)

    print(f"Predicted cluster for each new point:")
    for i in range(len(predicted_cluster)) :
        print(f"Testimony number : {i}, Predicted cluster : {predicted_cluster[i]}")

def predict_with_user_input(line, vectorizer, kmeans) :
    new_datas = {"Testimony": [line]}
    new_patients = pd.DataFrame(new_datas)
    vectorized_new_patients = vectorizer.transform(new_patients['Testimony'])
    predicted_cluster = kmeans.predict(vectorized_new_patients)

    print(f"Predicted cluster for each new point:")
    for i in range(len(predicted_cluster)) :
        print(f"Testimony number : {i}, Predicted cluster : {predicted_cluster[i]}")

def predict_cluster() :
    df = create_dataframe()
    vectorized_data, vectorizer = vectorize_data(df)
    kmeans = create_model(vectorized_data)

    for line in sys.stdin:
        if "exit" == line.rstrip():
            break
        predict_with_user_input(line, vectorizer, kmeans)
    print("Thank you for using CVRIE ! <3")



