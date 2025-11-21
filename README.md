# RAG Document Chatter

This is a Retrieval-Augmented Generation (RAG) application built with Streamlit, LangChain, and Google Gemini. It allows you to upload PDF or Text documents and ask questions about them.

## Features
- Upload multiple PDF or TXT files.
- Uses **Google Gemini Pro** for reasoning and **Google Generative AI Embeddings**.
- Uses **ChromaDB** for local vector storage.
- Interactive Chat Interface.

## Setup

1.  **Clone the repository**:
    ```bash
    git clone <your-repo-url>
    cd <repo-name>
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```

4.  **Usage**:
    - Enter your Google API Key in the sidebar.
    - Upload your documents.
    - Click "Process Documents".
    - Start chatting!

## Deployment to GitHub

1.  Initialize Git (if not already done):
    ```bash
    git init
    ```
2.  Add files:
    ```bash
    git add .
    ```
3.  Commit:
    ```bash
    git commit -m "Initial commit"
    ```
4.  Push to GitHub:
    - Create a new repository on GitHub.
    - Run the commands shown by GitHub, e.g.:
      ```bash
      git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
      git branch -M main
      git push -u origin main
      ```
