# NLP-Project

Welcome to the **NLP Project** repository!  
This project was developed as part of the *Natural Language Processing* course at **Politecnico di Milano**.

Subject: 088946 - Natural Language Processing

Professor: Carman Mark James

Academic Year: 2024/2025

## Overview

This repository contains code, notebooks, demos, and resources related to various Natural Language Processing (NLP) tasks and techniques explored throughout the course. Key topics include:

- Text Classification  
- Clustering & Topic Modeling  
- Audio Processing  
- Generative Models  
- Retrieval-Augmented Generation (RAG)  
- Dataset Analysis & Visualization  

A major focus of the project was the analysis of a large collection of **recipes**. We built and evaluated multiple models capable of:

- **Retrieving** recipes based on ingredients, cuisine, or dish name
- **Generating** new recipes using advanced generative techniques
- Exploring **different approaches** to recipe recommendation and content synthesis

## Interface screenshots 

<div align="center">

<table>
  <tr>
    <td valign="top" align="center">
        <h4>CLIP chatbot</h4>
      <img src="data/Screenshot 2025-06-06 182006.png" alt="Screenshot 1" width="400"/>
      <br/>
    </td>
    <td valign="top" align="center">
        <h4>Generative chatbot</h4>
      <img src="data/Screenshot 2025-06-06 181826.png" alt="Screenshot 2" width="400"/>
      <br/>
    </td>
  </tr>
</table>

</div>

## Project Structure
```bash
NLP-Project/
├── demo/               # Python demo scripts for generative and RAG models
│   ├── Demo_Generative.py
│   └── Demo_RAG.py
│
├── notebooks/          # Main Jupyter notebooks for each topic
│   ├── Audio_Processing.ipynb
│   ├── Classification.ipynb
│   ├── Clustering_and_Topic_Modeling.ipynb
│   └── ...
│
├── test_notebooks/     # Supplementary notebooks for testing and analysis
│   ├── chatbot_generator.ipynb
│   ├── dataset_analysis.ipynb
│   └── ...
│
├── HTML/               # HTML exports of the main notebooks
│   ├── Audio_Processing.html
│   ├── Classification.html
│   └── ...
│
├── videos/             # Demo videos showcasing project features
│   ├── Demo_Gen.mp4
│   ├── Demo_RAG.mp4
│   └── NLP_Project_final.mp4
│
└── README.md           # Project documentation (this file)
```

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd NLP-Project
    ```

2. **Set up your environment**:
It is recommended to use a virtual environment (e.g., `venv` or `conda`).
Install the required dependencies as specified in the relevant notebooks or scripts.

3. **Explore the notebooks**:
Open the Jupyter notebooks in the `notebooks/` folder to explore the main topics and experiments.

4. **Run the demos**:
The `demo/` folder contains Python scripts demonstrating generative and retrieval-augmented generation models.

## Features
- **Interactive Notebooks**: Each topic is explored through well-documented Jupyter notebooks.
- **Demo Scripts**: Ready-to-run Python scripts for key models and pipelines.
- **Exported HTML**: Notebooks are also available as HTML files for easy viewing.
- **Videos**: Demo videos showcase the interface and results of the project.

## Description of the Notebooks
There are 8 notebooks, each of them highlighting a particular analysis on the dataset.

### Preliminary Analysis
It shows some preliminary analyses on the dataset RecipeNLG, to understand how it is structured, what are the tasks that can be performed and how can be performed.  
The dataset contains a lot of recipes, with their features describing how a recipe is made up and how can be cooked. It is a very versatile dataset, we identified a lot of possible tasks it was designed for, such as classification, NER (Named Entity Recognition), Clustering, RAG, Generative chatbots, and so on.  
The notebook is [Preliminary Analysis](notebooks/Preliminary_Analysis.ipynb).  

<div align="center">

<table>
  <tr>
    <td valign="top" align="center">
        <h4></h4>
      <img src="data/preliminary_1.png" alt="Screenshot 1" width="400"/>
      <br/>
    </td>
    <td valign="top" align="center">
        <h4></h4>
      <img src="data/preliminary_2.png" alt="Screenshot 2" width="400"/>
      <br/>
    </td>
  </tr>
</table>

</div>

## Authors
This project was developed by:
- Marco Conti
- Davide Corradina
- Federico de Introna
- Francesco Di Giore
- Daniele Di Giorgio

## License
This project is for educational purposes.
