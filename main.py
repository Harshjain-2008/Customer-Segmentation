from src.data_loader import load_data
from src.preprocessing import scale_features
from src.clustering import train_kmeans, predict_customer
from src.visualization import plot_cluster

def main():

    print("Load Dataset....")

    df = load_data("data/customer.csv")

    x_scaled, scaler = scale_features(df)

    model = train_kmeans(x_scaled, clusters=5)

    df["cluster"] = model.labels_
    
    print("\n cluster distribution ")
    print(df["cluster"].value_counts())

    # USER INPUT SECTION 

    print("\n Enter Customer Details")

    age = int(input("Age: "))
    income = float(input("Income: "))
    spendingscore = float(input("SpendingScore: "))

    cluster = predict_customer(
        model, 
        scaler,
        age,
        income,
        spendingscore
    )

    print("\n predict cluster: ", cluster)

    # CUSTOMER TYPE MAPPING 

    cluster_name = {
        0 : "Premium Customer",
        1 : "Budget Customer",
        2 : "Regular Customer",
        3 : "Luxry Shopper",
        4 : "Occasion Buyer"
    }

    print("Cluster Segment: ", cluster_name.get(cluster, "unknown"))

    plot_cluster(df)

if __name__ == "__main__":
    main()