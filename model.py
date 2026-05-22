import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

texts = [
    "I love this product",
    "This is absolutely amazing",
    "Best purchase I ever made",
    "Really happy with this",
    "Excellent quality and service",
    "Very satisfied with my order",
    "I hate this product",
    "Worst purchase ever",
    "Terrible quality",
    "Very disappointed",
    "Complete waste of money",
    "Awful experience overall"
]

labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

def train_model(texts,labels):
    vectorizer=TfidfVectorizer()
    X=vectorizer.fit_transform(texts)
    X_train,X_test,Y_train,Y_test=train_test_split(X,labels,random_state=42,test_size=0.2)
    model=LogisticRegression()
    model.fit(X_train,Y_train)
    predictions=model.predict(X_test)
    print(classification_report(Y_test,predictions))
    with open("model.pkl","wb") as f:
        pickle.dump(model,f)
    with open("vectorizer.pkl","wb") as f:
        pickle.dump(vectorizer,f)

def load_model():
    with open("model.pkl","rb") as f:
        model=pickle.load(f)
    with open("vectorizer.pkl","rb") as f:
        vectorizer=pickle.load(f)
    return model,vectorizer


def predict(text,model,vectorizer):
    transformed_text=vectorizer.transform([text])
    return model.predict(transformed_text)

if __name__=="__main__":
    train_model(texts,labels)
