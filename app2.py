import os
import re
import pandas as pd
from flask import Flask, request, render_template, redirect, url_for, session, flash
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from docx import Document
import fitz  # PyMuPDF for PDF handling
import pypandoc # For extracting text from various file types
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient
import random
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure that the 'uploads' folder exists
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load dataset from external CSV file
def load_dataset(csv_path):
    df = pd.read_csv(csv_path, encoding='latin1')[['v1', 'v2']]  # Using correct columns
    df.columns = ['label', 'text']  # Rename columns for clarity
    return df['text'].tolist(), df['label'].tolist()

# Load dataset
csv_file_path = 'dataset.csv'  # Change this to the actual CSV file path
texts, labels = load_dataset(csv_file_path)

# Function to preprocess text (email or document)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    return text

# Preprocess all texts
texts = [preprocess_text(text) for text in texts]

# Feature extraction using CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Label encoding (ham, spam)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize classifiers
svm_model = SVC(kernel='linear')
knn_model = KNeighborsClassifier(n_neighbors=5)

# Train SVM model
svm_model.fit(X_train, y_train)

# Train KNN model
knn_model.fit(X_train, y_train)

# Predictions and accuracy
svm_pred = svm_model.predict(X_test)
knn_pred = knn_model.predict(X_test)

# Calculate accuracy for both models
svm_accuracy = accuracy_score(y_test, svm_pred)
knn_accuracy = accuracy_score(y_test, knn_pred)

# Confusion matrices for analysis
svm_conf_matrix = confusion_matrix(y_test, svm_pred)
knn_conf_matrix = confusion_matrix(y_test, knn_pred)

print("SVM Confusion Matrix:\n", svm_conf_matrix)
print("KNN Confusion Matrix:\n", knn_conf_matrix)

# Function to read and preprocess files (PDF, Word, TXT, RTF, and ODT files)
def extract_text_from_file(file_path):
    file_extension = os.path.splitext(file_path)[1].lower()

    try:
        # Process .txt files
        if file_extension == ".txt":
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()

        # Process .docx files
        elif file_extension == ".docx":
            try:
                doc = Document(file_path)
                return "\n".join([para.text.strip() for para in doc.paragraphs if para.text.strip()])
            except Exception as e:
                return f"Error reading .docx file: {str(e)}"

        # Process .pdf files
        elif file_extension == ".pdf":
            try:
                text = ""
                doc = fitz.open(file_path)
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    text += page.get_text("text") + "\n"
                return text.strip() if text else "Error: No extractable text found in PDF."
            except Exception as e:
                return f"Error reading .pdf file: {str(e)}"

        # Process .rtf, .odt, and other text-based formats
        elif file_extension in [".rtf", ".odt"]:
            try:
                return pypandoc.convert_file(file_path, "plain")
            except Exception as e:
                return f"Error reading {file_extension} file: {str(e)}"

        else:
            return "Unsupported file format"

    except Exception as e:
        return f"Error reading file: {str(e)}"

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'your_secret_key'  # Set a strong secret key for sessions

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")  # e.g., "mongodb://localhost:27017/"
db = client['phishguard']
users_collection = db['users']

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/classify')
def classify():
    if 'username' not in session:
        flash('Please login first', 'error')
        return redirect(url_for('login'))
    return render_template('index.html')

# Update your predict route to redirect to /classify
@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))
    # Check if a file is part of the request
    if 'file' not in request.files:
        return render_template('index.html', prediction_text="No file part")
    
    file = request.files['file']
    
    # If no file is selected
    if file.filename == '':
        return render_template('index.html', prediction_text="No selected file")
    
    # Save the uploaded file to the 'uploads' folder
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)
    
    # Extract text from the uploaded file
    extracted_text = extract_text_from_file(file_path)
    
    # If file reading failed, return error message
    if "Error" in extracted_text or "Unsupported" in extracted_text:
        return render_template('index.html', prediction_text=extracted_text)
    
    # Preprocess the extracted text
    preprocessed_text = preprocess_text(extracted_text)
    
    # Vectorize the extracted and preprocessed text
    file_vector = vectorizer.transform([preprocessed_text])
    
    # Predict using both models
    svm_prediction = svm_model.predict(file_vector)
    knn_prediction = knn_model.predict(file_vector)
    
    # Decode the predictions to the original class
    svm_result = label_encoder.inverse_transform(svm_prediction)[0]
    knn_result = label_encoder.inverse_transform(knn_prediction)[0]
    
    # Return the results for both models along with the accuracy
    return render_template('index.html', 
                           svm_prediction_text=f'SVM Prediction: {svm_result} (Accuracy: {svm_accuracy:.2f})',
                           knn_prediction_text=f'KNN Prediction: {knn_result} (Accuracy: {knn_accuracy:.2f})')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['email']
        password = request.form['password']
        user = users_collection.find_one({'username': username})
        
        if user and check_password_hash(user['password'], password):
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('classify'))
        else:
            flash('Invalid username or password', 'error')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['email']
        password = request.form['password']
        fullname = request.form.get('fullname')  # This line already exists to get the fullname
        # Check if user already exists
        if users_collection.find_one({'username': username}):
            flash('Username already exists')
        else:
            hashed_password = generate_password_hash(password)
            users_collection.insert_one({'username': username, 'password': hashed_password, 'fullname': fullname})
            flash('Signup successful! Please log in.')
            return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('home'))

@app.route('/admin')
def admin():
    if 'username' not in session or session['username'] != 'admin@example.com':
        return redirect(url_for('login'))
    users = list(users_collection.find({}, {'_id': 0, 'username': 1}))
    return render_template('admin.html', users=users)

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        user = users_collection.find_one({'username': email})
        
        if user:
            # Generate OTP
            otp = str(random.randint(100000, 999999))
            expiry = datetime.utcnow() + timedelta(minutes=15)
            
            # Store OTP in database
            users_collection.update_one(
                {'username': email},
                {'$set': {'reset_otp': otp, 'otp_expiry': expiry}}
            )
            
            # Send email
            try:
                send_otp_email(email, otp)
                flash('OTP has been sent to your email', 'success')
                return redirect(url_for('verify_otp', email=email))
            except Exception as e:
                flash('Error sending OTP. Please try again.', 'error')
                print(f"Email error: {str(e)}")
        else:
            flash('Email not found', 'error')
    
    return render_template('forgot_password.html')

@app.route('/verify-otp/<email>', methods=['GET', 'POST'])
def verify_otp(email):
    if request.method == 'POST':
        entered_otp = request.form['otp']
        new_password = request.form['new_password']
        confirm_password = request.form['confirm_password']
        
        if new_password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('verify_otp.html', email=email)
            
        user = users_collection.find_one({
            'username': email,
            'reset_otp': entered_otp,
            'otp_expiry': {'$gt': datetime.utcnow()}
        })
        
        if user:
            hashed_password = generate_password_hash(new_password)
            users_collection.update_one(
                {'username': email},
                {
                    '$set': {'password': hashed_password},
                    '$unset': {'reset_otp': "", 'otp_expiry': ""}
                }
            )
            flash('Password updated successfully', 'success')
            return redirect(url_for('login'))
        else:
            flash('Invalid or expired OTP', 'error')
    
    return render_template('verify_otp.html', email=email)

def send_otp_email(email, otp):
    try:
        sender_email = os.getenv('EMAIL_ADDRESS')
        sender_password = os.getenv('EMAIL_PASSWORD')
        smtp_server = os.getenv('SMTP_SERVER')
        smtp_port = int(os.getenv('SMTP_PORT'))
        
        if not all([sender_email, sender_password, smtp_server, smtp_port]):
            raise ValueError("Missing email configuration in .env file")
        
        message = MIMEMultipart()
        message['From'] = sender_email
        message['To'] = email
        message['Subject'] = 'Password Reset OTP - PhishGuard'
        
        body = f"""
        Your OTP for password reset is: {otp}
        
        This OTP will expire in 15 minutes.
        If you didn't request this, please ignore this email.
        
        Best regards,
        PhishGuard Team
        """
        
        message.attach(MIMEText(body, 'plain'))
        
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(message)
            
    except Exception as e:
        print(f"Detailed email error: {str(e)}")
        raise Exception(f"Failed to send email: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
