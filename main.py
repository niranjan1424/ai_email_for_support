import pandas as pd
from dotenv import load_dotenv
import os
import datetime
import re
from bs4 import BeautifulSoup

# For Sentiment Analysis
from transformers import pipeline

# For Local LLM-based Information Extraction and Response Generation
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
# EMAIL_ADDRESS and EMAIL_APP_PASSWORD are no longer needed for CSV processing
# IMAP_SERVER is also no longer needed

CSV_FILE_PATH = 'sample_emails.csv' # Path to your CSV file
FILTER_KEYWORDS = ["Support", "Query", "Request", "Help"]
URGENT_KEYWORDS = ["immediately", "critical", "cannot access", "urgent", "down", "fatal", "emergency", "asap", "not working", "system access blocked", "downtime", "billing error"]

# --- Simulated Knowledge Base (RAG Component) ---
KNOWLEDGE_BASE = {
    "password reset": "To reset your password, please visit our self-service portal at www.example.com/password-reset. If you continue to have issues, contact our support line at 555-1234.",
    "product x performance": "For issues with Product X performance, please ensure you have the latest software update. You can find troubleshooting steps and updates on our support page for Product X at www.example.com/productx-support. Sometimes clearing cache can also help.",
    "account access": "If you cannot access your account, please try resetting your password first. If that fails, please provide your username or account ID so we can investigate further.",
    "billing statements": "You can access your billing statements by logging into your account dashboard and navigating to the 'Billing History' section. If you need older statements or have specific queries, please provide your account number.",
    "new feature": "Thank you for your interest in our new features! You can find detailed guides and FAQs about our latest updates on our blog or our product documentation page.",
    "general inquiry": "For general inquiries, we recommend checking our comprehensive FAQ section on our website. If you can't find your answer there, please specify your question.",
    "account verification": "For account verification issues, please ensure you check your spam folder for the verification email. If it's still missing, we can resend it or manually verify your account with additional details.",
    "billing error": "Regarding your billing error, please provide your account details and the transaction ID. We will investigate the double charge and initiate a correction immediately.",
    "system access blocked": "If your system access is blocked, please ensure your internet connection is stable and try clearing your browser's cache. If the issue persists, we will need your account ID to unblock it."
}

def retrieve_relevant_info(query_text):
    """Simple keyword-based retrieval from knowledge base."""
    query_text_lower = query_text.lower()
    # Prioritize more specific keys
    for key, value in KNOWLEDGE_BASE.items():
        if key in query_text_lower:
            return value
    return "We are looking into your query and will provide an update shortly."


# --- Initialize NLP Models ---
sentiment_analyzer = None
try:
    sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    print("Sentiment analysis model loaded successfully.")
except Exception as e:
    print(f"Error loading sentiment analysis model: {e}")
    print("Sentiment analysis will not be performed.")

LOCAL_LLM_MODEL_NAME = "google/flan-t5-base"
llm_tokenizer = None
llm_model = None
llm_pipeline = None

try:
    print(f"Loading local LLM model: {LOCAL_LLM_MODEL_NAME}...")
    llm_tokenizer = AutoTokenizer.from_pretrained(LOCAL_LLM_MODEL_NAME)
    llm_model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_LLM_MODEL_NAME)
    
    device = 0 if torch.cuda.is_available() else -1
    llm_pipeline = pipeline("text2text-generation", model=llm_model, tokenizer=llm_tokenizer, device=device)
    print(f"Local LLM model '{LOCAL_LLM_MODEL_NAME}' loaded successfully on device: {'cuda' if device == 0 else 'cpu'}.")
except Exception as e:
    print(f"Error loading local LLM model '{LOCAL_LLM_MODEL_NAME}': {e}")
    print("Local LLM-based features will not be available.")

MAX_LLM_INPUT_LENGTH = llm_tokenizer.model_max_length if llm_tokenizer else 512


# --- Helper Functions (Simplified for CSV) ---
# No longer need connect_to_email, decode_subject, get_email_body directly as we parse CSV

def analyze_sentiment(text):
    """Performs sentiment analysis on the given text."""
    if sentiment_analyzer:
        truncated_text = text[:500] if len(text) > 500 else text
        try:
            result = sentiment_analyzer(truncated_text)
            return result[0]['label'], result[0]['score']
        except Exception as e:
            print(f"Error during sentiment analysis: {e}")
            return "ERROR", 0.0
    return "UNKNOWN", 0.0

def determine_priority(subject, body, sentiment_label):
    """Determines the urgency priority based on keywords and sentiment."""
    text_to_check = (subject + " " + body).lower()
    
    is_urgent_keyword_present = any(keyword in text_to_check for keyword in URGENT_KEYWORDS)

    priority_score = 0
    priority_level = "Not Urgent"

    if is_urgent_keyword_present:
        priority_score += 2
        priority_level = "Urgent"
    
    if sentiment_label == 'NEGATIVE':
        priority_score += 1
        if not is_urgent_keyword_present:
            priority_level = "Medium"
    elif sentiment_label == 'POSITIVE' and not is_urgent_keyword_present:
        priority_score -= 1
        if priority_score < 0: priority_score = 0
        priority_level = "Low"

    return priority_level, priority_score

# --- Information Extraction Functions ---

def extract_contact_info(text):
    """Extracts phone numbers and email addresses using regex."""
    phone_pattern = r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?:\s*(?:ext|x|ext\.|x\.)\s*\d{2,5})?\b'
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    
    phones = list(set(re.findall(phone_pattern, text)))
    emails = list(set(re.findall(email_pattern, text)))
    
    filtered_phones = []
    for p in phones:
        if not re.match(r'^\d{4}-\d{2}-\d{2}$', p) and not re.match(r'^\d{2}-\d{2}-\d{4}$', p):
            filtered_phones.append(p)

    return {'phones': filtered_phones, 'emails': emails}


def extract_llm_info(subject, body):
    """Extracts key information using a local LLM (Flan-T5)."""
    if not llm_pipeline:
        return "Local LLM not available for extraction."

    prompt_template = f"""
    Extract the Main Issue and Product (if any) from the following email.
    Email Subject: {subject}
    Email Body: {body}
    Main Issue:
    Product:
    """
    
    inputs = llm_tokenizer(f"extract information: {prompt_template}", max_length=MAX_LLM_INPUT_LENGTH, truncation=True, return_tensors="pt")
    
    try:
        input_ids = inputs.input_ids.to(llm_model.device)
        attention_mask = inputs.attention_mask.to(llm_model.device)

        outputs = llm_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=150,
            do_sample=False,
        )
        return llm_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    except Exception as e:
        return f"Error with local LLM extraction: {e}"

# --- Auto-Response Generation Function ---

def generate_llm_response(sender_name, email_subject, email_body, sentiment_label, priority_level, extracted_contacts, llm_extracted_info):
    """Generates a draft reply using the local LLM (Flan-T5)."""
    if not llm_pipeline:
        return "Local LLM not available for response generation."

    relevant_kb_info = retrieve_relevant_info(email_subject + " " + email_body + " " + llm_extracted_info)

    frustration_ack = ""
    if sentiment_label == "NEGATIVE" or priority_level == "Urgent":
        frustration_ack = "I understand this must be frustrating for you, and we are here to help."
    
    contact_details_str = ""
    if extracted_contacts['phones'] or extracted_contacts['emails']:
        contact_details_str = "We have noted your contact details."
        if extracted_contacts['phones']:
            contact_details_str += f" Your phone: {', '.join(extracted_contacts['phones'])}."
        if extracted_contacts['emails']:
            contact_details_str += f" Your alternate email: {', '.join(extracted_contacts['emails'])}."

    response_prompt_template = f"""
    Draft a brief, empathetic customer support email response.
    Acknowledge the customer's sentiment, state the main issue concisely, and suggest a clear next step using the relevant information.
    
    Customer Email Subject: {email_subject}
    Customer Email Body: {email_body}
    Customer Sentiment: {sentiment_label}
    Email Priority: {priority_level}
    Extracted Key Information: {llm_extracted_info}
    Relevant Knowledge Base Information: {relevant_kb_info}
    {frustration_ack}
    {contact_details_str}

    Draft Response (Start directly with "Dear [Customer Name or 'Customer'],"):
    """
    try:
        inputs = llm_tokenizer(f"generate response: {response_prompt_template}", max_length=MAX_LLM_INPUT_LENGTH, truncation=True, return_tensors="pt")
        
        input_ids = inputs.input_ids.to(llm_model.device)
        attention_mask = inputs.attention_mask.to(llm_model.device)

        outputs = llm_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=150,
            do_sample=False,
        )
        
        response_text = llm_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        
        if response_text.lower().startswith("dear [customer name or 'customer'],"):
            response_text = "Dear Customer," + response_text[len("dear [customer name or 'customer'],"):].strip()
        elif response_text.lower().startswith("draft response:"):
            response_text = response_text[len("draft response:"):].strip()
        elif response_text.lower().startswith("here is a draft response:"):
            response_text = response_text[len("here is a draft response:"):].strip()
        
        return response_text

    except Exception as e:
        return f"Error with local LLM response generation: {e}"


def process_csv_emails(file_path, keywords):
    """Loads emails from CSV, filters, adds sentiment/priority, extracts info, and generates responses."""
    try:
        df_raw_emails = pd.read_csv(file_path)
        print(f"Loaded {len(df_raw_emails)} emails from {file_path}.")
    except FileNotFoundError:
        print(f"Error: CSV file not found at {file_path}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return pd.DataFrame()

    filtered_emails_data = []

    for idx, row in df_raw_emails.iterrows():
        subject = row['subject'] if pd.notna(row['subject']) else ''
        body = row['body'] if pd.notna(row['body']) else ''
        sender = row['sender'] if pd.notna(row['sender']) else 'unknown'
        date_received_str = row['sent_date'] if pd.notna(row['sent_date']) else datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Convert date string to a consistent format
        try:
            date_received = pd.to_datetime(date_received_str).strftime('%Y-%m-%d %H:%M:%S')
        except Exception:
            date_received = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S') # Fallback

        # Check if any keyword is in the subject (case-insensitive)
        if any(keyword.lower() in subject.lower() for keyword in keywords):
            sentiment_label, sentiment_score = analyze_sentiment(body)
            priority_level, priority_score = determine_priority(subject, body, sentiment_label)

            contact_info = extract_contact_info(body)
            llm_extracted_info = extract_llm_info(subject, body)
            auto_response = generate_llm_response(sender, subject, body, sentiment_label, priority_level, contact_info, llm_extracted_info)

            filtered_emails_data.append({
                'id': f"CSV_ID_{idx}", # Unique ID for CSV entries
                'sender': sender,
                'subject': subject,
                'body': body,
                'date_received': date_received,
                'sentiment_label': sentiment_label,
                'sentiment_score': round(sentiment_score, 2),
                'priority_level': priority_level,
                'priority_score': priority_score,
                'extracted_contacts': contact_info,
                'llm_extracted_info': llm_extracted_info,
                'auto_response': auto_response
            })
    
    print(f"Filtered {len(filtered_emails_data)} emails based on keywords: {', '.join(keywords)}.")
    
    df_filtered_emails = pd.DataFrame(filtered_emails_data)
    if not df_filtered_emails.empty:
        df_filtered_emails = df_filtered_emails.sort_values(by='priority_score', ascending=False).reset_index(drop=True)
    
    return df_filtered_emails

# --- Main execution block ---
if __name__ == "__main__":
    # No need for email credentials or IMAP connection
    
    df_filtered_emails = process_csv_emails(CSV_FILE_PATH, FILTER_KEYWORDS)

    print("\n" + "="*80)
    print(" " * 25 + "AI-Powered Communication Assistant")
    print("="*80)

    # --- Analytics and Stats ---
    total_emails_found = len(df_filtered_emails)
    emails_resolved = 0 # Placeholder for now
    emails_pending = total_emails_found - emails_resolved

    print(f"\nTotal Support Emails Processed from CSV: {total_emails_found}")
    print(f"Emails Pending Action: {emails_pending}")
    print(f"Emails Resolved: {emails_resolved} (Simulated)")
    
    if total_emails_found > 0:
        sentiment_dist = df_filtered_emails['sentiment_label'].value_counts()
        priority_dist = df_filtered_emails['priority_level'].value_counts()
        
        print("\n--- Sentiment Distribution ---")
        print(sentiment_dist.to_string())
        print("\n--- Priority Distribution ---")
        print(priority_dist.to_string())
    else:
        print("\nNo support emails to analyze in the CSV.")


    print("\n" + "="*80)
    print(" " * 25 + "FILTERED SUPPORT EMAILS DETAIL")
    print("="*80)
    if not df_filtered_emails.empty:
        display_df = df_filtered_emails[['date_received', 'sender', 'subject', 'sentiment_label', 'priority_level']]
        
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        pd.set_option('display.max_colwidth', 150) 
        print(display_df.to_string())

        print("\n" + "="*80)
        print(" " * 20 + "TOP URGENT EMAILS (FULL DETAILS)")
        print("="*80)
        num_to_display = min(5, len(df_filtered_emails)) # Display top 5 from CSV
        for idx, row in df_filtered_emails.head(num_to_display).iterrows():
            print(f"\nEmail ID: {row['id']}")
            print(f"  Sender: {row['sender']}")
            print(f"  Subject: {row['subject']}")
            print(f"  Date: {row['date_received']}")
            print(f"  Sentiment: {row['sentiment_label']} (Score: {row['sentiment_score']})")
            print(f"  Priority: {row['priority_level']} (Score: {row['priority_score']})")
            print(f"  Extracted Contacts (Regex): {row['extracted_contacts']}")
            print(f"\n  --- Local LLM Extracted Details ---")
            print(f"  {row['llm_extracted_info']}")
            print(f"\n  --- Auto-Generated Draft Response ---")
            print(f"  {row['auto_response']}")
            print(f"\n  Original Body (Snippet): {row['body'][:300]}...")
            print("-" * 80)
    else:
        print("No support-related emails found to display details for.")