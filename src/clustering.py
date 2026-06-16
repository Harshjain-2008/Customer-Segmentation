from sklearn.cluster import KMeans
import joblib

def train_kmeans(X, clusters=5):
    model = KMeans(n_clusters=clusters,random_state=42,n_init=10)

    model.fit(X)

    joblib.dump(model,"model/Kmeans_model.pkl")
    
    return model


def predict_customer(model, scaler, age, income, spendingscore):

    customer = [[age,income,spendingscore]]

    customer_scaler = scaler.transform(customer)

    cluster = model.predict(customer_scaler)

    return cluster[0]
