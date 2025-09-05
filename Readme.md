# AI-Powered Communication Assistant for Email Management

## Project Overview
This project builds an AI-powered communication assistant designed to intelligently manage incoming support-related emails. It automates the process of sifting through emails, prioritizing them, extracting key information, and drafting professional responses, ultimately aiming to improve efficiency, response quality, and customer satisfaction.

## Core Features Implemented:

1.  **Email Retrieval & Filtering:** Fetches emails from a user's inbox and filters them based on support-related keywords in the subject line.
2.  **Categorization & Prioritization:**
    *   Performs sentiment analysis (Positive/Negative/Neutral) on email bodies.
    *   Assigns a priority level (Urgent/Medium/Low) based on keywords and sentiment.
3.  **Information Extraction:**
    *   Extracts contact details (phone numbers, alternate emails) using regular expressions.
    *   Extracts the main issue and any mentioned products from the email body using a local Large Language Model (LLM).
4.  **Context-Aware Auto-Responses:** Generates draft replies using the local LLM, incorporating extracted information, sentiment, and a simulated knowledge base (Retrieval-Augmented Generation - RAG).
5.  **Dashboard / User Interface (CLI-based):** Presents all processed emails, extracted details, auto-generated responses, and overall analytics directly in the terminal for easy review.

## Technical Stack:

*   **Programming Language:** Python 3.x
*   **Email Retrieval:** `imaplib` (Python's built-in IMAP client)
*   **Email Parsing:** `email` (Python's built-in email package), `BeautifulSoup4` for HTML to text conversion.
*   **Data Handling:** `pandas`
*   **Environment Variables:** `python-dotenv`
*   **Natural Language Processing (NLP):**
    *   **Sentiment Analysis:** Hugging Face `transformers` library with `distilbert-base-uncased-finetuned-sst-2-english` model.
    *   **LLM (Information Extraction & Response Generation):** Hugging Face `transformers` library with `google/flan-t5-base` model (runs locally on CPU/GPU).
*   **Computational Backend:** `torch` (for Hugging Face models)

## Setup Instructions:

### Prerequisites
*   Python 3.8+ installed on your system.
*   Git (optional, for cloning the repository if you created one).
*   A Gmail or Outlook account with **2-Step Verification enabled** and an **App Password generated** for email access. (Using your main password is insecure and often blocked by email providers).

### Steps to Run:

1.  **Clone the repository (if applicable) or create your project folder:**
    ```bash
    git clone <your-repo-link>
    cd AI_Email_Assistant
    ```
    If you didn't use git, just navigate to your `AI_Email_Assistant` folder.

2.  **Create and Activate a Python Virtual Environment:**
    This isolates your project dependencies.
    ```bash
    python -m venv .venv
    ```
    *   **On Windows:**
        ```bash
        .venv\Scripts\activate
        ```
    *   **On macOS/Linux:**
        ```bash
        source .venv/bin/activate
        ```
    You should see `(.venv)` in your terminal prompt.

3.  **Install Required Python Libraries:**
    ```bash
    pip install beautifulsoup4 pandas python-dotenv transformers scipy scikit-learn torch
    ```
    *   *Note: `imaplib` is a built-in Python library and does not need to be installed via pip.*
    *   The `transformers` and `torch` libraries will download large model files (several hundred MB to 1GB+) the first time they are used. This is normal.

4.  **Configure Environment Variables (`.env` file):**
    Create a file named `.env` in the root of your `AI_Email_Assistant` directory (next to `main.py`).
    Add your email credentials to this file:
    ```
    EMAIL_ADDRESS=your_email@gmail.com
    EMAIL_APP_PASSWORD=your_generated_app_password
    ```
    *   **Important:** Replace `your_email@gmail.com` and `your_generated_app_password` with your actual email address and the specific **App Password** you generated for your email account. **Do NOT use your main email password.**

5.  **Run the Assistant:**
    ```bash
    python main.py
    ```
    The assistant will connect to your inbox, process support-related emails, and display the categorized, prioritized, and auto-responded results in your terminal.

## Impact:
This assistant has the potential to significantly streamline customer support operations by reducing manual workload, ensuring faster and more empathetic responses, and extracting actionable insights from unstructured emails, thereby improving customer satisfaction and retention.

## Future Enhancements (Hackathon Bonus Points!):
*   **Persistent Storage:** Integrate a database (SQLite, PostgreSQL, MongoDB) to store processed emails and their states (e.g., 'Pending', 'Resolved').
*   **Web Dashboard:** Develop a simple web interface using Flask/Streamlit/React for a more interactive and visually appealing dashboard.
*   **Email Sending:** Implement functionality to actually send the AI-generated draft responses.
*   **Advanced RAG:** Integrate a vector database (e.g., ChromaDB, FAISS) with embeddings for more sophisticated knowledge retrieval.
*   **Fine-tuning LLM:** Fine-tune a local LLM on a custom dataset of support emails for even higher quality responses.