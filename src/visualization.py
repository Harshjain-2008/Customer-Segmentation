import seaborn as sns
import matplotlib.pyplot as plt

def plot_cluster(df):

    plt.figure(figsize=(8,6))

    sns.scatterplot(
        x = 'Income',
        y = 'SpendingScore',
        hue='cluster',
        palette='viridis',
        data=df,
        s = 100
    )

    plt.title("Customer Segments")
    plt.savefig("cluster_plot")
    plt.show()