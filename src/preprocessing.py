from sklearn.preprocessing import StandardScaler

def scale_features(df):

    features = df[['Age','Income','SpendingScore']]

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(features)

    return scaled_data, scaler