import pandas as pd
import networkx as nx
from pyvis.network import Network
import streamlit as st
import torch
import tempfile
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ======================
# 0️⃣ GPU / MPS Check
# ======================
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

st.set_page_config(page_title="Social Graph Analysis", layout="wide")
st.title("📡 Interactive Social Graph Analysis with Story Explanation")
st.caption(f"Using device: **{device}** for computation")

# ======================
# 1️⃣ Load Dataset
# ======================
@st.cache_data
def load_data():
    return pd.read_csv("cyberbullying_tweets 3.csv")

df = load_data()

with st.expander("📂 Step 1: Load and Preview Dataset", expanded=False):
    st.write("""
    **What did we do?**
    - Imported the dataset containing tweets.
    - This dataset includes possible cyberbullying tweets.

    **Why did we do it?**
    - We need a source of text data to extract relationships from.
    - The 'tweet_text' column contains the mentions that will form our graph.

    **How did we do it?**
    - Used `pandas.read_csv()` to load the data.
    """)
    st.dataframe(df.head())
    
    # Add simple graph - Tweet length distribution
    fig, ax = plt.subplots(figsize=(10, 4))
    df['tweet_length'] = df['tweet_text'].str.len()
    sns.histplot(df['tweet_length'], bins=30, ax=ax)
    ax.set_title('Distribution of Tweet Lengths')
    ax.set_xlabel('Character Count')
    ax.set_ylabel('Frequency')
    st.pyplot(fig)

# ======================
# 2️⃣ Extract Relationships
# ======================
edges = []
all_mentions = []
for tweet in df["tweet_text"].dropna():
    words = tweet.split()
    mentions = [w for w in words if w.startswith("@") and len(w) > 1]
    all_mentions.extend(mentions)
    if len(mentions) >= 2:
        for i in range(len(mentions) - 1):
            edges.append((mentions[i], mentions[i + 1]))

with st.expander("🔗 Step 2: Build Relationships from Mentions", expanded=False):
    st.write("""
    **What did we do?**
    - Scanned each tweet for usernames (words starting with `@`).
    - Linked users who were mentioned together in the same tweet.

    **Why did we do it?**
    - Co-mentions often mean there's some kind of interaction or shared topic.
    - In cyberbullying cases, multiple names may appear in the same negative context.

    **How did we do it?**
    - For each tweet, extracted `@username` items.
    - If more than one mention exists, created edges between them.
    """)
    
    # Add simple graph - Top mentioned users
    mention_counts = Counter(all_mentions)
    top_mentions = mention_counts.most_common(10)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(x=[m[0] for m in top_mentions], y=[m[1] for m in top_mentions], ax=ax)
    ax.set_title('Top 10 Most Mentioned Users')
    ax.set_ylabel('Mention Count')
    ax.set_xlabel('Username')
    plt.xticks(rotation=45)
    st.pyplot(fig)

# ======================
# 3️⃣ Build the Graph
# ======================
G = nx.Graph()
G.add_edges_from(edges)

with st.expander("🌐 Step 3: Create the Social Graph", expanded=False):
    st.write("""
    **What did we do?**
    - Created a graph where each **node** = user, each **edge** = co-mention.
    
    **Why did we do it?**
    - A social graph makes it easier to **see clusters**, **influencers**, and **isolated users**.
    
    **How did we do it?**
    - Used NetworkX to store relationships.
    """)
    
    # Add simple graph - Degree distribution
    degrees = [d for n, d in G.degree()]
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(degrees, bins=30, ax=ax)
    ax.set_title('Degree Distribution of Users')
    ax.set_xlabel('Number of Connections')
    ax.set_ylabel('Count')
    st.pyplot(fig)

# ======================
# 4️⃣ Visualize Interactively
# ======================
net = Network(height="700px", width="100%", bgcolor="#222222", font_color="white")
net.barnes_hut()
net.from_nx(G)

with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
    net.save_graph(tmp.name)
    graph_html = tmp.name

with open(graph_html, "r") as f:
    html_content = f.read()

st.subheader("🖱 Interactive Social Graph Viewer")
st.components.v1.html(html_content, height=750, scrolling=True)

# ======================
# 5️⃣ Analyze the Graph
# ======================
num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()
density = nx.density(G)
degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G)
top_influencers = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:5]
top_betweenness = sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)[:5]

with st.expander("📊 Step 5: Graph Analysis & Insights", expanded=True):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        ### Basic Metrics
        - **Total Users (Nodes)**: {num_nodes}  
        - **Total Connections (Edges)**: {num_edges}  
        - **Graph Density**: {density:.4f}  
        """)
        
        # Add simple graph - Centrality comparison
        fig, ax = plt.subplots(figsize=(10, 4))
        top_users = [u[0] for u in top_influencers]
        degree_values = [degree_centrality[u] for u in top_users]
        betweenness_values = [betweenness_centrality[u] for u in top_users]
        
        width = 0.35
        x = range(len(top_users))
        ax.bar(x, degree_values, width, label='Degree Centrality')
        ax.bar([p + width for p in x], betweenness_values, width, label='Betweenness Centrality')
        
        ax.set_title('Top Users: Degree vs Betweenness Centrality')
        ax.set_xticks([p + width/2 for p in x])
        ax.set_xticklabels(top_users)
        ax.legend()
        st.pyplot(fig)
    
    with col2:
        st.markdown("""
        ### Top Influential Users (Degree Centrality)
        These users have the most direct connections
        """)
        for user, score in top_influencers:
            st.write(f"- {user} (Score: {score:.3f})")
            
        st.markdown("""
        ### Top Bridge Users (Betweenness Centrality)
        These users connect different parts of the network
        """)
        for user, score in top_betweenness:
            st.write(f"- {user} (Score: {score:.3f})")

    st.write("""
    **Reason for doing this:**
    - Node count shows how many unique users are involved.
    - Edge count shows how connected the network is.
    - Density tells us if the network is tight-knit or sparse.
    - Centrality identifies key influencers — these could be:
      - Aggressors (spreading bullying)
      - Defenders (speaking up)
      - Victims (often mentioned)

    **What we can see live:**
    - Zoom into the graph to find **clusters** — these may be bullying groups or active defenders.
    - Hover over nodes to see their connections.
    - Look for isolated nodes — they may be one-time victims or unrelated mentions.
    """)

st.success("✅ Analysis Complete — Explore the graph above and expand the steps to learn the reasoning behind each stage.")