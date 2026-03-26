# LastFM Asia Network Analysis

##  Overview
This project performs a comprehensive **network analysis of the LastFM Asia dataset**, a graph-based dataset representing user relationships in a music-based social network.

The objective is to demonstrate the application of **graph theory, data analysis, and feature integration** in extracting meaningful insights from relational data. The project reflects both **academic rigor** and **industry-relevant data science practices**, including structured workflows, reproducibility, and clear documentation.

---

##  Objectives
- Construct a graph from user relationship data
- Integrate node-level feature information
- Analyze structural properties of the network
- Prepare data for machine learning tasks (e.g., node classification)
- Generate reproducible outputs for reporting

---

##  Skills & Technologies

**Programming & Tools**
- Python
- Pandas
- NumPy
- NetworkX

**Concepts**
- Graph Theory
- Network Analysis
- Feature Engineering
- Exploratory Data Analysis (EDA)
- Data Processing Pipelines

---

##  Dataset Description

The dataset consists of three main components:

### 1. Edge List (`lastfm_asia_edges.csv`)
- Defines connections between users
- Each row represents an edge in the graph

### 2. Node Features (`lastfm_asia_features.json`)
- Contains feature vectors for each user
- Used for machine learning and analysis

### 3. Target Labels (`lastfm_asia_target.csv`)
- Provides labels for nodes
- Enables supervised learning tasks

---

##  Methodology

### 1. Data Loading
- CSV and JSON files are loaded into Python
- Data is cleaned and validated for consistency

### 2. Graph Construction
- A graph is created using the edge list
- Nodes represent users; edges represent relationships

### 3. Feature Integration
- Node features are mapped to corresponding graph nodes
- Ensures compatibility for graph-based ML tasks

### 4. Label Assignment
- Target labels are linked to nodes
- Prepares dataset for classification problems

### 5. Network Analysis
Key analytical steps include:
- Degree distribution analysis
- Connectivity and structure evaluation
- Identification of patterns within the network

### 6. Output Generation
- Results are stored for further use and reporting
- Enables reproducibility of analysis

---

##  How to Run

### Step 1: Install Dependencies
```bash
pip install pandas numpy networkx

AUTHOR
Aditya Yadav