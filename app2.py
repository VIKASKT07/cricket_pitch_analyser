import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder # Needed for type hinting/clarity
import altair as alt
import plotly.express as px
import speech_recognition as sr
import re
import nltk
from textblob import TextBlob
from transformers import pipeline
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics import renderPDF
import io
import base64
from datetime import datetime

# --- Global Page Config & Theming ---
st.set_page_config(
    page_title="Cricket Pitch Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Subtle modern styles
st.markdown(
    """
    <style>
    /* Background gradient */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1f2937 50%, #0b1020 100%);
        color: #e5e7eb;
    }
    /* Headings */
    h1, h2, h3 { color: #f3f4f6 !important; }
    /* Metrics (labels/values) */
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 900 !important;
        text-shadow: 0 1px 2px rgba(0,0,0,0.55);
    }
    div[data-testid="stMetricLabel"] {
        color: #e5e7eb !important;
        font-weight: 700 !important;
        letter-spacing: .2px;
    }
    div[data-testid="stMetricDelta"] span { color: #ffffff !important; }
    /* Increase base font contrast */
    .stMarkdown, .stText, label, .stRadio, .stSelectbox, .stNumberInput, .stDataFrame { color: #f3f4f6 !important; }
    /* Inputs: ensure dark text on light fields */
    input, textarea, select { color: #111827 !important; }
    ::placeholder { color: #374151 !important; opacity: 0.9; }
    /* Streamlit input shells */
    .stTextInput input, .stNumberInput input, .stSelectbox > div > div, .stTextArea textarea {
        background: #f9fafb !important; /* near-white */
        color: #111827 !important;      /* dark text */
        border: 1px solid #e5e7eb !important;
        border-radius: 10px !important;
    }
    /* Increment/decrement controls visibility */
    .stNumberInput button[kind="secondary"] { color: #111827 !important; opacity: 0.9; }
    .stNumberInput svg { stroke: #111827 !important; }
    /* Cards */
    .card {
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.08);
        background: rgba(255,255,255,0.06);
        box-shadow: 0 6px 22px rgba(0,0,0,0.35);
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #22c55e 0%, #10b981 100%);
        color: white;
        border: 0;
        border-radius: 12px;
        padding: 0.85rem 1.25rem; /* larger */
        font-size: 1.05rem;       /* larger text */
        font-weight: 700;
        box-shadow: 0 10px 28px rgba(16,185,129,0.38);
    }
    .stButton>button:hover { filter: brightness(1.07); }
    .stButton>button:focus { outline: 3px solid rgba(16,185,129,0.45); }
    /* Segmented button group for Strategy */
    .segmented {
        display: inline-flex; gap: 8px; padding: 6px; border-radius: 12px;
        background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08);
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.04);
    }
    .segmented button {
        background: rgba(255,255,255,0.1);
        color: #f8fafc; border: 0; border-radius: 10px; padding: 0.55rem 0.9rem;
        font-weight: 700; cursor: pointer;
    }
    .segmented button.active {
        background: linear-gradient(135deg, #ef4444, #f97316);
        box-shadow: 0 8px 20px rgba(239,68,68,0.4);
    }
    /* Tabs as buttons - broad selectors for Streamlit/BaseWeb */
    div[role="tablist"], [data-baseweb="tab-list"] { gap: 10px; }
    div[role="tablist"] > div[role="tab"], [data-baseweb="tab"] , button[role="tab"] {
        padding: 10px 18px !important;
        font-size: 1.02rem !important;
        font-weight: 800 !important;
        color: #e5e7eb !important;
        text-shadow: 0 1px 2px rgba(0,0,0,0.35);
        border: 1px solid rgba(255,255,255,0.14) !important;
        background: rgba(255,255,255,0.06) !important;
        border-radius: 999px !important;
        box-shadow: 0 6px 16px rgba(0,0,0,0.25);
        transition: transform .06s ease, filter .12s ease, background .2s ease;
    }
    div[role="tablist"] > div[role="tab"]:hover, [data-baseweb="tab"]:hover, button[role="tab"]:hover {
        filter: brightness(1.08);
        transform: translateY(-1px);
    }
    div[role="tablist"] > div[aria-selected="true"], [data-baseweb="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #22c55e, #06b6d4) !important;
        color: #ffffff !important;
        border-color: transparent !important;
        box-shadow: 0 10px 24px rgba(6,182,212,0.35);
    }
    /* Remove default underline */
    div[role="tablist"] > div[aria-selected="true"]::after, [data-baseweb="tab-highlight"] { display: none !important; }
    /* Dataframe glass effect */
    .stDataFrame { background: rgba(255,255,255,0.04); border-radius: 12px; }
    /* Pretty HTML table */
    table.pretty-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        overflow: hidden;
        border-radius: 12px;
        background: rgba(255,255,255,0.9);
        color: #0f172a;
        box-shadow: 0 8px 24px rgba(0,0,0,0.2);
    }
    table.pretty-table thead th {
        background: linear-gradient(135deg, #111827, #1f2937);
        color: #f9fafb;
        text-align: left;
        padding: 12px 14px;
        position: sticky; top: 0;
    }
    table.pretty-table tbody td {
        padding: 12px 14px;
        border-top: 1px solid #e5e7eb;
    }
    table.pretty-table tbody tr:nth-child(odd) td { background: #f8fafc; }
    table.pretty-table tbody tr:hover td { background: #eef2ff; }
    /* Progress bar for pretty tables */
    .progress-wrap { width: 100%; background: #e5e7eb; border-radius: 999px; height: 10px; overflow: hidden; }
    .progress-bar { height: 10px; background: linear-gradient(90deg, #60a5fa, #22d3ee, #34d399); }
    /* Sidebar */
    section[data-testid="stSidebar"] { background: rgba(255,255,255,0.04); }

    /* Info/Alert callouts (e.g., st.info) - increase readability */
    .stAlert {
        background: linear-gradient(135deg, rgba(59,130,246,0.18), rgba(37,99,235,0.12)) !important;
        border: 1px solid rgba(147,197,253,0.6) !important;
        color: #eaf2ff !important;
        border-radius: 12px !important;
    }
    .stAlert p, .stAlert div {
        color: #eaf2ff !important;
        font-weight: 600 !important;
        text-shadow: 0 1px 1px rgba(0,0,0,0.35);
    }
    .stAlert a { color: #bfdbfe !important; text-decoration: underline; }
    </style>
    """,
    unsafe_allow_html=True
)

# --- 1. Load All Assets (Model and Encoders) ---
# Use @st.cache_resource to load these files only once for fast performance
@st.cache_resource
def load_assets():
    try:
        # Load the trained model
        with open('predictor.pkl', 'rb') as file:
            model = pickle.load(file)
        # Load the dictionary of X (feature) encoders
        with open('x_label.pkl', 'rb') as file:
            x_encoders = pickle.load(file)
        # Load the Y (target) encoder
        with open('y_label.pkl', 'rb') as file:
            y_encoder = pickle.load(file)
        
        return model, x_encoders, y_encoder
    except FileNotFoundError:
        st.error("Error: Model or Encoder files not found. Make sure 'rf_pitch_predictor.pkl', 'x_label_encoders.pkl', and 'y_label_encoder.pkl' are in the same directory.")
        return None, None, None

assets = load_assets()

if assets[0] is None:
    st.stop() # Stop the app if files are missing

rf_model, x_encoders, y_encoder = assets

# --- 2. Define Options from Loaded Encoders ---
# Use the .classes_ attribute of the loaded encoders to populate selectboxes
STADIUMS = x_encoders['Stadium'].classes_
WEATHERS = x_encoders['Weather'].classes_
PITCH_TYPES = x_encoders['Pitch Type'].classes_
MATCH_FORMATS = x_encoders['Match Format'].classes_

# --- 2a. Voice Input Processing ---
def parse_voice_input(text: str) -> dict:
    """
    Parse natural language input to extract cricket pitch parameters.
    Enhanced to capture all 11 required inputs for prediction.
    """
    extracted = {}
    text_lower = text.lower()
    
    # Temperature patterns - Enhanced
    temp_patterns = [
        r'temperature\s+is\s+(\d+(?:\.\d+)?)\s*°?c',
        r'temperature\s+(\d+(?:\.\d+)?)\s*°?c',
        r'temp\s+is\s+(\d+(?:\.\d+)?)\s*°?c',
        r'temp\s+(\d+(?:\.\d+)?)\s*°?c',
        r'(\d+(?:\.\d+)?)\s*°?c',
        r'(\d+(?:\.\d+)?)\s*degrees?\s+celsius',
        r'(\d+(?:\.\d+)?)\s*degrees?',
        r'(\d+(?:\.\d+)?)\s*celsius'
    ]
    for pattern in temp_patterns:
        match = re.search(pattern, text_lower)
        if match:
            temp_val = float(match.group(1))
            if 10 <= temp_val <= 50:  # Valid temperature range
                extracted['temperature'] = temp_val
                break
    
    # Humidity patterns - Enhanced
    humidity_patterns = [
        r'humidity\s+is\s+(\d+(?:\.\d+)?)\s*%',
        r'humidity\s+(\d+(?:\.\d+)?)\s*%',
        r'(\d+(?:\.\d+)?)\s*%\s+humidity',
        r'(\d+(?:\.\d+)?)\s*percent\s+humidity',
        r'(\d+(?:\.\d+)?)\s*percent\s+moisture'
    ]
    for pattern in humidity_patterns:
        match = re.search(pattern, text_lower)
        if match:
            humidity_val = float(match.group(1))
            if 0 <= humidity_val <= 100:  # Valid humidity range
                extracted['humidity'] = humidity_val
                break
    
    # Stadium/Ground patterns - Enhanced
    stadium_patterns = [
        r'ground\s+is\s+([^,\.]+)',
        r'stadium\s+is\s+([^,\.]+)',
        r'venue\s+is\s+([^,\.]+)',
        r'playing\s+at\s+([^,\.]+)',
        r'at\s+([^,\.]+)',
        r'location\s+is\s+([^,\.]+)',
        r'field\s+is\s+([^,\.]+)'
    ]
    for pattern in stadium_patterns:
        match = re.search(pattern, text_lower)
        if match:
            stadium_name = match.group(1).strip()
            # Try to match with available stadiums
            for stadium in STADIUMS:
                if stadium.lower() in stadium_name or stadium_name in stadium.lower():
                    extracted['stadium'] = stadium
                    break
            if 'stadium' not in extracted:  # If no exact match, store the spoken name
                extracted['stadium'] = stadium_name.title()
            break
    
    # Weather patterns - Enhanced
    weather_keywords = {
        'sunny': 'Sunny',
        'cloudy': 'Cloudy', 
        'overcast': 'Overcast',
        'rainy': 'Rainy',
        'clear': 'Clear',
        'partly cloudy': 'Partly Cloudy',
        'cloudy': 'Cloudy',
        'overcast': 'Overcast',
        'drizzle': 'Rainy',
        'showers': 'Rainy',
        'storm': 'Rainy'
    }
    for keyword, weather in weather_keywords.items():
        if keyword in text_lower:
            extracted['weather'] = weather
            break
    
    # Pitch type patterns - Enhanced
    pitch_keywords = {
        'green': 'Green',
        'dry': 'Dry',
        'hard': 'Hard',
        'soft': 'Soft',
        'flat': 'Flat',
        'dusty': 'Dusty',
        'moist': 'Soft',
        'cracked': 'Dry',
        'lively': 'Green',
        'dead': 'Flat',
        'spinning': 'Dry',
        'seaming': 'Green'
    }
    for keyword, pitch_type in pitch_keywords.items():
        if keyword in text_lower:
            extracted['pitch_type'] = pitch_type
            break
    
    # Match format patterns - Enhanced
    format_keywords = {
        't20': 'T20',
        'twenty20': 'T20',
        'twenty twenty': 'T20',
        'odi': 'ODI',
        'one day': 'ODI',
        'one day international': 'ODI',
        'test': 'Test',
        'test match': 'Test',
        'test cricket': 'Test'
    }
    for keyword, match_format in format_keywords.items():
        if keyword in text_lower:
            extracted['match_format'] = match_format
            break
    
    # Bounce patterns - Enhanced
    bounce_patterns = [
        r'bounce\s+is\s+(\d+(?:\.\d+)?)',
        r'bounce\s+(\d+(?:\.\d+)?)',
        r'(\d+(?:\.\d+)?)\s+bounce',
        r'pitch\s+bounce\s+is\s+(\d+(?:\.\d+)?)',
        r'ball\s+bounce\s+is\s+(\d+(?:\.\d+)?)',
        r'surface\s+bounce\s+is\s+(\d+(?:\.\d+)?)'
    ]
    for pattern in bounce_patterns:
        match = re.search(pattern, text_lower)
        if match:
            bounce_val = float(match.group(1))
            if 1 <= bounce_val <= 10:  # Reasonable bounce range
                extracted['bounce'] = bounce_val
                break
    
    # Grass cover patterns - Enhanced
    grass_patterns = [
        r'grass\s+cover\s+is\s+(\d+(?:\.\d+)?)\s*%',
        r'grass\s+cover\s+(\d+(?:\.\d+)?)\s*%',
        r'grass\s+(\d+(?:\.\d+)?)\s*%',
        r'(\d+(?:\.\d+)?)\s*%\s+grass',
        r'(\d+(?:\.\d+)?)\s*%\s+grass\s+cover',
        r'(\d+(?:\.\d+)?)\s*percent\s+grass'
    ]
    for pattern in grass_patterns:
        match = re.search(pattern, text_lower)
        if match:
            grass_val = float(match.group(1))
            if 0 <= grass_val <= 100:  # Valid grass cover range
                extracted['grass_cover'] = grass_val
                break
    
    # Average runs patterns - Enhanced
    runs_patterns = [
        r'average\s+runs?\s+is\s+(\d+(?:\.\d+)?)',
        r'average\s+runs?\s+(\d+(?:\.\d+)?)',
        r'(\d+(?:\.\d+)?)\s+average\s+runs?',
        r'(\d+(?:\.\d+)?)\s+runs?\s+average',
        r'typical\s+score\s+is\s+(\d+(?:\.\d+)?)',
        r'normal\s+score\s+is\s+(\d+(?:\.\d+)?)',
        r'expected\s+score\s+is\s+(\d+(?:\.\d+)?)'
    ]
    for pattern in runs_patterns:
        match = re.search(pattern, text_lower)
        if match:
            runs_val = float(match.group(1))
            if 50 <= runs_val <= 500:  # Reasonable runs range
                extracted['avg_runs'] = runs_val
                break
    
    # Spin/Seam friendly patterns - Enhanced
    spin_patterns = [
        r'spin\s+friendly',
        r'spinning\s+pitch',
        r'spinner\s+friendly',
        r'good\s+for\s+spin',
        r'spin\s+will\s+work',
        r'spinners\s+will\s+be\s+effective'
    ]
    anti_spin_patterns = [
        r'not\s+spin\s+friendly',
        r'no\s+spin',
        r'anti\s+spin',
        r'bad\s+for\s+spin',
        r'spin\s+won\'t\s+work'
    ]
    
    for pattern in spin_patterns:
        if re.search(pattern, text_lower):
            extracted['spin_friendly'] = 'True'
            break
    for pattern in anti_spin_patterns:
        if re.search(pattern, text_lower):
            extracted['spin_friendly'] = 'False'
            break
    
    seam_patterns = [
        r'seam\s+friendly',
        r'seaming\s+pitch',
        r'seamer\s+friendly',
        r'good\s+for\s+seam',
        r'seam\s+will\s+work',
        r'seamers\s+will\s+be\s+effective'
    ]
    anti_seam_patterns = [
        r'not\s+seam\s+friendly',
        r'no\s+seam',
        r'anti\s+seam',
        r'bad\s+for\s+seam',
        r'seam\s+won\'t\s+work'
    ]
    
    for pattern in seam_patterns:
        if re.search(pattern, text_lower):
            extracted['seam_friendly'] = 'True'
            break
    for pattern in anti_seam_patterns:
        if re.search(pattern, text_lower):
            extracted['seam_friendly'] = 'False'
            break
    
    return extracted

def get_voice_input():
    """Get voice input using basic speech recognition"""
    try:
        r = sr.Recognizer()
        with sr.Microphone() as source:
            st.info("🎤 Listening... Speak now!")
            r.adjust_for_ambient_noise(source, duration=1)
            audio = r.listen(source, timeout=10, phrase_time_limit=15)
        
        st.info("🔄 Processing speech...")
        text = r.recognize_google(audio)
        return text
    except sr.WaitTimeoutError:
        st.error("⏰ No speech detected. Please try again.")
        return None
    except sr.UnknownValueError:
        st.error("❌ Could not understand speech. Please try again.")
        return None
    except sr.RequestError as e:
        st.error(f"❌ Speech recognition service error: {e}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        return None

# --- 2a. NLP Pitch Report Analyzer ---
@st.cache_resource
def load_nlp_model():
    """Load NLP model for text analysis"""
    try:
        # Use a lightweight sentiment analysis model
        classifier = pipeline("sentiment-analysis", 
                            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                            return_all_scores=True)
        return classifier
    except Exception as e:
        st.warning(f"NLP model loading failed: {e}")
        return None

def extract_features_from_text(text):
    """Extract cricket pitch features from textual description using enhanced NLP"""
    extracted = {}
    text_lower = text.lower()
    
    # Enhanced patterns for better extraction with improved regex
    patterns = {
        'temperature': [
            r'temperature\s+is\s+(\d+(?:\.\d+)?)\s*°?c',
            r'temperature\s+(\d+(?:\.\d+)?)\s*°?c',
            r'temp\s+is\s+(\d+(?:\.\d+)?)\s*°?c',
            r'temp\s+(\d+(?:\.\d+)?)\s*°?c',
            r'(\d+(?:\.\d+)?)\s*°?c',
            r'(\d+(?:\.\d+)?)\s*degrees?\s+celsius',
            r'(\d+(?:\.\d+)?)\s*degrees?',
            r'(\d+(?:\.\d+)?)\s*celsius',
            r'hot\s+weather', r'cold\s+weather', r'warm\s+conditions'
        ],
        'humidity': [
            r'humidity\s+is\s+(\d+(?:\.\d+)?)\s*%',
            r'humidity\s+(\d+(?:\.\d+)?)\s*%',
            r'(\d+(?:\.\d+)?)\s*%\s+humidity',
            r'(\d+(?:\.\d+)?)\s*percent\s+humidity',
            r'(\d+(?:\.\d+)?)\s*percent\s+moisture',
            r'humid\s+conditions', r'dry\s+air', r'moist\s+atmosphere'
        ],
        'stadium': [
            # Improved stadium patterns with better capture groups
            r'playing\s+at\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            r'at\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            r'ground\s+is\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            r'venue\s+is\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            r'stadium\s+is\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            r'location\s+is\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            r'field\s+is\s+([^,\.\n]+?)(?:\s+(?:stadium|ground|venue|field)|$)',
            # Match stadium names with proper capitalization
            r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:stadium|ground|venue|field)',
            r'(?:stadium|ground|venue|field)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            # Common stadium names
            r'(eden\s+gardens|wankhede|mcg|lord\'s|oval|trent\s+bridge|headingley|old\s+trafford)',
            r'(melbourne\s+cricket\s+ground|sydney\s+cricket\s+ground|gabba|adelaide\s+oval)',
            r'(cape\s+town|johannesburg|durban|centurion|wanderers)',
            r'(bangalore|chennai|delhi|mumbai|kolkata|hyderabad|rajkot|indore)'
        ],
        'weather': [
            r'sunny', r'cloudy', r'overcast', r'rainy', r'clear',
            r'partly\s+cloudy', r'drizzle', r'showers', r'storm',
            r'weather\s+is\s+(sunny|cloudy|overcast|rainy|clear)',
            r'(sunny|cloudy|overcast|rainy|clear)\s+weather'
        ],
        'pitch_type': [
            r'pitch\s+is\s+green', r'green\s+pitch', r'green\s+with',
            r'pitch\s+is\s+dry', r'dry\s+pitch', r'dry\s+surface',
            r'pitch\s+is\s+hard', r'hard\s+surface', r'hard\s+and',
            r'pitch\s+is\s+soft', r'soft\s+pitch', r'soft\s+surface',
            r'pitch\s+is\s+flat', r'flat\s+track', r'flat\s+surface',
            r'pitch\s+is\s+dusty', r'dusty\s+surface', r'dusty\s+pitch',
            r'lively\s+pitch', r'dead\s+pitch', r'spinning\s+track',
            r'surface\s+is\s+(green|dry|hard|soft|flat|dusty)',
            r'(green|dry|hard|soft|flat|dusty)\s+surface',
            r'track\s+is\s+(green|dry|hard|soft|flat|dusty)',
            r'(green|dry|hard|soft|flat|dusty)\s+track'
        ],
        'match_format': [
            r't20', r'twenty20', r'twenty\s+twenty', r'odi', r'one\s+day',
            r'one\s+day\s+international', r'test\s+match', r'test\s+cricket',
            r'limited\s+overs', r'match\s+format\s+is\s+(t20|odi|test)',
            r'(t20|odi|test)\s+match', r'(t20|odi|test)\s+format'
        ],
        'bounce': [
            r'bounce\s+is\s+(\d+(?:\.\d+)?)',
            r'bounce\s+(\d+(?:\.\d+)?)',
            r'(\d+(?:\.\d+)?)\s+bounce',
            r'pitch\s+bounce\s+is\s+(\d+(?:\.\d+)?)',
            r'ball\s+bounce\s+is\s+(\d+(?:\.\d+)?)',
            r'surface\s+bounce\s+is\s+(\d+(?:\.\d+)?)',
            r'good\s+bounce', r'low\s+bounce', r'high\s+bounce',
            r'variable\s+bounce', r'even\s+bounce', r'irregular\s+bounce'
        ],
        'grass_cover': [
            r'grass\s+cover\s+is\s+(\d+(?:\.\d+)?)\s*%',
            r'grass\s+cover\s+(\d+(?:\.\d+)?)\s*%',
            r'grass\s+(\d+(?:\.\d+)?)\s*%',
            r'(\d+(?:\.\d+)?)\s*%\s+grass',
            r'(\d+(?:\.\d+)?)\s*%\s+grass\s+cover',
            r'(\d+(?:\.\d+)?)\s*percent\s+grass',
            r'green\s+grass', r'no\s+grass', r'minimal\s+grass',
            r'minimal\s+grass\s+cover', r'low\s+grass\s+cover',
            r'moderate\s+grass\s+cover', r'high\s+grass\s+cover',
            r'grass\s+cover\s+(minimal|low|moderate|high)',
            r'(minimal|low|moderate|high)\s+grass\s+cover'
        ],
        'avg_runs': [
            r'average\s+runs?\s+is\s+(\d+(?:\.\d+)?)',
            r'average\s+runs?\s+(\d+(?:\.\d+)?)',
            r'(\d+(?:\.\d+)?)\s+average\s+runs?',
            r'(\d+(?:\.\d+)?)\s+runs?\s+average',
            r'typical\s+score\s+is\s+(\d+(?:\.\d+)?)',
            r'typical\s+score\s+(\d+(?:\.\d+)?)',
            r'normal\s+score\s+is\s+(\d+(?:\.\d+)?)',
            r'normal\s+score\s+(\d+(?:\.\d+)?)',
            r'expected\s+score\s+is\s+(\d+(?:\.\d+)?)',
            r'expected\s+score\s+(\d+(?:\.\d+)?)',
            r'high\s+scoring', r'low\s+scoring', r'balanced\s+track'
        ],
        'spin_friendly': [
            # Positive spin patterns
            r'spin\s+friendly', r'spinning\s+pitch', r'spinner\s+friendly',
            r'good\s+for\s+spin', r'spin\s+will\s+work', r'spinners\s+will\s+be\s+effective',
            r'turning\s+track', r'spin\s+assistance', r'assistance\s+for\s+spin',
            r'pitch\s+will\s+turn', r'surface\s+will\s+turn', r'track\s+will\s+turn',
            r'favorable\s+for\s+spin', r'conducive\s+to\s+spin', r'spin\s+bowling\s+will\s+work',
            r'spinners\s+will\s+thrive', r'spin\s+bowling\s+effective', r'turning\s+conditions',
            r'spin\s+bowlers\s+will\s+enjoy', r'spin\s+will\s+be\s+key', r'spin\s+dominant',
            r'pitch\s+offers\s+spin', r'surface\s+helps\s+spin', r'spin\s+bowling\s+advantage'
        ],
        'seam_friendly': [
            # Positive seam patterns
            r'seam\s+friendly', r'seaming\s+pitch', r'seamer\s+friendly',
            r'good\s+for\s+seam', r'seam\s+will\s+work', r'seamers\s+will\s+be\s+effective',
            r'pace\s+friendly', r'seam\s+movement', r'movement\s+for\s+seam',
            r'pitch\s+will\s+seam', r'surface\s+will\s+seam', r'track\s+will\s+seam',
            r'favorable\s+for\s+seam', r'conducive\s+to\s+seam', r'seam\s+bowling\s+will\s+work',
            r'pace\s+bowling\s+will\s+work', r'fast\s+bowling\s+will\s+work',
            r'seamers\s+will\s+thrive', r'seam\s+bowling\s+effective', r'seaming\s+conditions',
            r'pace\s+bowlers\s+will\s+enjoy', r'seam\s+will\s+be\s+key', r'pace\s+dominant',
            r'pitch\s+offers\s+seam', r'surface\s+helps\s+seam', r'seam\s+bowling\s+advantage',
            r'early\s+movement', r'new\s+ball\s+movement', r'pace\s+and\s+bounce'
        ]
    }
    
    # Extract using patterns with enhanced logic
    for feature, pattern_list in patterns.items():
        if feature in ['temperature', 'humidity', 'avg_runs']:
            # Handle numerical features with capture groups
            for pattern in pattern_list:
                match = re.search(pattern, text_lower)
                if match and match.groups():
                    if feature == 'temperature':
                        val = float(match.group(1)) if match.group(1) else None
                        if val and 10 <= val <= 50:
                            extracted[feature] = val
                            break
                    elif feature == 'humidity':
                        val = float(match.group(1)) if match.group(1) else None
                        if val and 0 <= val <= 100:
                            extracted[feature] = val
                            break
                    elif feature == 'avg_runs':
                        val = float(match.group(1)) if match.group(1) else None
                        if val and 50 <= val <= 500:
                            extracted[feature] = val
                            break
        elif feature == 'stadium':
            # Enhanced stadium extraction with better pattern matching
            for pattern in pattern_list:
                match = re.search(pattern, text_lower)
                if match and match.groups():
                    stadium_name = match.group(1).strip()
                    # Clean up the stadium name - remove extra words
                    stadium_name = re.sub(r'\s+(stadium|ground|venue|field).*$', '', stadium_name, flags=re.IGNORECASE)
                    stadium_name = stadium_name.strip()
                    if stadium_name and len(stadium_name) > 2:
                        # Handle special cases for common stadiums
                        stadium_mapping = {
                            'eden gardens': 'Eden Gardens',
                            'wankhede': 'Wankhede Stadium',
                            'mcg': 'Melbourne Cricket Ground',
                            'lord\'s': 'Lord\'s',
                            'oval': 'The Oval',
                            'trent bridge': 'Trent Bridge',
                            'headingley': 'Headingley',
                            'old trafford': 'Old Trafford',
                            'melbourne cricket ground': 'Melbourne Cricket Ground',
                            'sydney cricket ground': 'Sydney Cricket Ground',
                            'gabba': 'The Gabba',
                            'adelaide oval': 'Adelaide Oval',
                            'cape town': 'Newlands',
                            'johannesburg': 'Wanderers Stadium',
                            'durban': 'Kingsmead',
                            'centurion': 'Centurion',
                            'wanderers': 'Wanderers Stadium',
                            'bangalore': 'M. Chinnaswamy Stadium',
                            'chennai': 'M. A. Chidambaram Stadium',
                            'delhi': 'Arun Jaitley Stadium',
                            'mumbai': 'Wankhede Stadium',
                            'kolkata': 'Eden Gardens',
                            'hyderabad': 'Rajiv Gandhi International Stadium',
                            'rajkot': 'Saurashtra Cricket Association Stadium',
                            'indore': 'Holkar Stadium'
                        }
                        extracted[feature] = stadium_mapping.get(stadium_name.lower(), stadium_name.title())
                        break
        elif feature == 'bounce':
            # Handle bounce with both numerical and descriptive patterns
            for pattern in pattern_list:
                match = re.search(pattern, text_lower)
                if match:
                    if match.groups():  # Numerical pattern
                        val = float(match.group(1))
                        if 1 <= val <= 10:
                            extracted[feature] = val
                            break
                    else:  # Descriptive pattern
                        bounce_map = {
                            'good bounce': 4.0, 'low bounce': 2.5, 'high bounce': 4.5,
                            'variable bounce': 3.0, 'even bounce': 3.5, 'irregular bounce': 2.0
                        }
                        extracted[feature] = bounce_map.get(pattern, 3.5)
                        break
        elif feature == 'grass_cover':
            # Handle grass cover with both numerical and descriptive patterns
            for pattern in pattern_list:
                match = re.search(pattern, text_lower)
                if match:
                    if match.groups():  # Numerical pattern
                        try:
                            val = float(match.group(1))
                            if 0 <= val <= 100:
                                extracted[feature] = val
                                break
                        except (ValueError, TypeError):
                            # If conversion fails, try descriptive mapping
                            grass_map = {
                                'minimal': 5.0, 'low': 15.0, 'moderate': 25.0, 'high': 40.0
                            }
                            captured_text = match.group(1).lower()
                            if captured_text in grass_map:
                                extracted[feature] = grass_map[captured_text]
                                break
                    else:  # Descriptive pattern
                        grass_map = {
                            'green grass': 30.0, 'no grass': 0.0, 'minimal grass': 5.0,
                            'minimal grass cover': 5.0, 'low grass cover': 15.0,
                            'moderate grass cover': 25.0, 'high grass cover': 40.0
                        }
                        extracted[feature] = grass_map.get(pattern, 20.0)
                        break
        elif feature in ['spin_friendly', 'seam_friendly']:
            # Enhanced spin/seam friendly detection with context analysis
            positive_patterns = pattern_list
            negative_patterns = [
                r'not\s+spin\s+friendly' if feature == 'spin_friendly' else r'not\s+seam\s+friendly',
                r'no\s+spin' if feature == 'spin_friendly' else r'no\s+seam',
                r'anti\s+spin' if feature == 'spin_friendly' else r'anti\s+seam',
                r'bad\s+for\s+spin' if feature == 'spin_friendly' else r'bad\s+for\s+seam',
                r'won\'t\s+work\s+for\s+spin' if feature == 'spin_friendly' else r'won\'t\s+work\s+for\s+seam',
                r'not\s+conducive\s+to\s+spin' if feature == 'spin_friendly' else r'not\s+conducive\s+to\s+seam',
                r'poor\s+for\s+spin' if feature == 'spin_friendly' else r'poor\s+for\s+seam',
                r'limited\s+spin\s+assistance' if feature == 'spin_friendly' else r'limited\s+seam\s+assistance'
            ]
            
            # Check for negative patterns first
            for neg_pattern in negative_patterns:
                if re.search(neg_pattern, text_lower):
                    extracted[feature] = 'False'
                    break
            else:
                # Check for positive patterns
                for pos_pattern in positive_patterns:
                    if re.search(pos_pattern, text_lower):
                        extracted[feature] = 'True'
                        break
        else:
            # Handle other features with simple pattern matching
            for pattern in pattern_list:
                if re.search(pattern, text_lower):
                    if feature == 'weather':
                        weather_map = {
                            'sunny': 'Sunny', 'cloudy': 'Cloudy', 'overcast': 'Overcast',
                            'rainy': 'Rainy', 'clear': 'Clear', 'partly cloudy': 'Partly Cloudy',
                            'drizzle': 'Rainy', 'showers': 'Rainy', 'storm': 'Rainy'
                        }
                        extracted[feature] = weather_map.get(pattern, 'Clear')
                    elif feature == 'pitch_type':
                        # Priority-based pitch type extraction
                        if 'pitch is green' in pattern or 'green with' in pattern:
                            extracted[feature] = 'Green'
                        elif 'pitch is hard' in pattern or 'hard and' in pattern:
                            extracted[feature] = 'Hard'
                        elif 'pitch is dry' in pattern:
                            extracted[feature] = 'Dry'
                        elif 'pitch is soft' in pattern:
                            extracted[feature] = 'Soft'
                        elif 'pitch is flat' in pattern:
                            extracted[feature] = 'Flat'
                        elif 'pitch is dusty' in pattern:
                            extracted[feature] = 'Dusty'
                        else:
                            pitch_map = {
                                'green pitch': 'Green', 'dry pitch': 'Dry', 'hard surface': 'Hard',
                                'soft pitch': 'Soft', 'flat track': 'Flat', 'dusty surface': 'Dusty',
                                'lively pitch': 'Green', 'dead pitch': 'Flat', 'spinning track': 'Dry'
                            }
                            extracted[feature] = pitch_map.get(pattern, 'Flat')
                    elif feature == 'match_format':
                        format_map = {
                            't20': 'T20', 'twenty20': 'T20', 'odi': 'ODI',
                            'one day': 'ODI', 'test match': 'Test', 'test cricket': 'Test'
                        }
                        extracted[feature] = format_map.get(pattern, 'ODI')
                    break
    
    # Use NLP sentiment analysis for additional insights
    try:
        blob = TextBlob(text)
        sentiment = blob.sentiment.polarity
        
        # Map sentiment to pitch characteristics
        if sentiment > 0.3:  # Positive sentiment
            if 'pitch_type' not in extracted:
                extracted['pitch_type'] = 'Green'
            if 'bounce' not in extracted:
                extracted['bounce'] = 4.0
        elif sentiment < -0.3:  # Negative sentiment
            if 'pitch_type' not in extracted:
                extracted['pitch_type'] = 'Dry'
            if 'bounce' not in extracted:
                extracted['bounce'] = 2.5
    except:
        pass
    
    return extracted

def analyze_pitch_report(text):
    """Analyze a pitch report text and extract features with validation and fallbacks"""
    if not text or len(text.strip()) < 10:
        return {}, {}
    
    # Extract features using enhanced NLP
    features = extract_features_from_text(text)
    
    # Validation and fallback mechanisms
    validated_features = {}
    confidence_scores = {}
    
    # Define validation rules and fallbacks
    validation_rules = {
        'temperature': {'min': 10, 'max': 50, 'fallback': 25.0},
        'humidity': {'min': 0, 'max': 100, 'fallback': 60.0},
        'bounce': {'min': 1, 'max': 10, 'fallback': 3.5},
        'grass_cover': {'min': 0, 'max': 100, 'fallback': 20.0},
        'avg_runs': {'min': 50, 'max': 500, 'fallback': 300.0}
    }
    
    # Validate numerical features
    for feature, value in features.items():
        if feature in validation_rules:
            rules = validation_rules[feature]
            if isinstance(value, (int, float)) and rules['min'] <= value <= rules['max']:
                validated_features[feature] = value
                confidence_scores[feature] = 0.9
            else:
                # Use fallback value with lower confidence
                validated_features[feature] = rules['fallback']
                confidence_scores[feature] = 0.3
        else:
            # Non-numerical features
            validated_features[feature] = value
            confidence_scores[feature] = 0.8
    
    # Add intelligent fallbacks for missing critical features
    missing_features = []
    all_required = ['temperature', 'humidity', 'stadium', 'weather', 'pitch_type', 
                   'match_format', 'bounce', 'grass_cover', 'avg_runs', 'spin_friendly', 'seam_friendly']
    
    for feature in all_required:
        if feature not in validated_features:
            missing_features.append(feature)
            
            # Intelligent fallbacks based on context
            if feature == 'stadium':
                # Try to extract from any remaining text
                stadium_fallback = extract_stadium_fallback(text)
                if stadium_fallback:
                    validated_features[feature] = stadium_fallback
                    confidence_scores[feature] = 0.4
                else:
                    validated_features[feature] = 'Unknown Stadium'
                    confidence_scores[feature] = 0.1
            elif feature == 'weather':
                # Infer from temperature if available
                if 'temperature' in validated_features:
                    temp = validated_features['temperature']
                    if temp > 30:
                        validated_features[feature] = 'Sunny'
                    elif temp < 20:
                        validated_features[feature] = 'Cloudy'
                    else:
                        validated_features[feature] = 'Clear'
                else:
                    validated_features[feature] = 'Clear'
                confidence_scores[feature] = 0.5
            elif feature == 'pitch_type':
                # Infer from other features
                if 'spin_friendly' in validated_features and validated_features['spin_friendly'] == 'True':
                    validated_features[feature] = 'Dry'
                elif 'seam_friendly' in validated_features and validated_features['seam_friendly'] == 'True':
                    validated_features[feature] = 'Green'
                else:
                    validated_features[feature] = 'Flat'
                confidence_scores[feature] = 0.4
            elif feature == 'match_format':
                validated_features[feature] = 'ODI'  # Default fallback
                confidence_scores[feature] = 0.3
            elif feature == 'spin_friendly':
                # Infer from pitch type
                if 'pitch_type' in validated_features:
                    pitch = validated_features['pitch_type'].lower()
                    if pitch in ['dry', 'dusty']:
                        validated_features[feature] = 'True'
                    else:
                        validated_features[feature] = 'False'
                else:
                    validated_features[feature] = 'False'
                confidence_scores[feature] = 0.4
            elif feature == 'seam_friendly':
                # Infer from pitch type and grass cover
                if 'pitch_type' in validated_features:
                    pitch = validated_features['pitch_type'].lower()
                    if pitch in ['green', 'hard']:
                        validated_features[feature] = 'True'
                    else:
                        validated_features[feature] = 'False'
                else:
                    validated_features[feature] = 'False'
                confidence_scores[feature] = 0.4
            else:
                # Use validation rules fallback
                if feature in validation_rules:
                    validated_features[feature] = validation_rules[feature]['fallback']
                    confidence_scores[feature] = 0.2
    
    return validated_features, confidence_scores

def extract_stadium_fallback(text):
    """Extract stadium name using fallback methods"""
    text_lower = text.lower()
    
    # Common stadium keywords that might appear in text
    stadium_keywords = [
        'eden gardens', 'wankhede', 'mcg', 'lord\'s', 'oval', 'trent bridge',
        'headingley', 'old trafford', 'melbourne cricket ground', 'sydney cricket ground',
        'gabba', 'adelaide oval', 'cape town', 'johannesburg', 'durban', 'centurion',
        'wanderers', 'bangalore', 'chennai', 'delhi', 'mumbai', 'kolkata', 'hyderabad',
        'rajkot', 'indore', 'chinnaswamy', 'chidambaram', 'arun jaitley', 'holkar'
    ]
    
    for keyword in stadium_keywords:
        if keyword in text_lower:
            # Map to proper stadium names
            stadium_mapping = {
                'eden gardens': 'Eden Gardens',
                'wankhede': 'Wankhede Stadium',
                'mcg': 'Melbourne Cricket Ground',
                'lord\'s': 'Lord\'s',
                'oval': 'The Oval',
                'trent bridge': 'Trent Bridge',
                'headingley': 'Headingley',
                'old trafford': 'Old Trafford',
                'melbourne cricket ground': 'Melbourne Cricket Ground',
                'sydney cricket ground': 'Sydney Cricket Ground',
                'gabba': 'The Gabba',
                'adelaide oval': 'Adelaide Oval',
                'cape town': 'Newlands',
                'johannesburg': 'Wanderers Stadium',
                'durban': 'Kingsmead',
                'centurion': 'Centurion',
                'wanderers': 'Wanderers Stadium',
                'bangalore': 'M. Chinnaswamy Stadium',
                'chennai': 'M. A. Chidambaram Stadium',
                'delhi': 'Arun Jaitley Stadium',
                'mumbai': 'Wankhede Stadium',
                'kolkata': 'Eden Gardens',
                'hyderabad': 'Rajiv Gandhi International Stadium',
                'rajkot': 'Saurashtra Cricket Association Stadium',
                'indore': 'Holkar Stadium',
                'chinnaswamy': 'M. Chinnaswamy Stadium',
                'chidambaram': 'M. A. Chidambaram Stadium',
                'arun jaitley': 'Arun Jaitley Stadium',
                'holkar': 'Holkar Stadium'
            }
            return stadium_mapping.get(keyword, keyword.title())
    
    return None

# --- 2c. PDF Generation Module ---
def generate_pitch_prediction_pdf(prediction_data, strategy_data, team_data, input_data):
    """Generate a comprehensive PDF report with pitch prediction, strategy, and team composition"""
    
    # Create a BytesIO buffer to store the PDF
    buffer = io.BytesIO()
    
    # Create the PDF document
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, 
                           topMargin=72, bottomMargin=18)
    
    # Get styles
    styles = getSampleStyleSheet()
    
    # Create custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=colors.darkblue
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.darkgreen
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=14,
        spaceAfter=8,
        textColor=colors.darkred
    )
    
    # Build the story (content)
    story = []
    
    # Title
    story.append(Paragraph("🏏 Cricket Pitch Intelligence Report", title_style))
    story.append(Spacer(1, 12))
    
    # Date and time
    current_time = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    story.append(Paragraph(f"Generated on {current_time}", styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Executive Summary
    story.append(Paragraph("Executive Summary", heading_style))
    story.append(Paragraph(f"<b>Predicted Pitch Type:</b> {prediction_data['predicted_type']}", styles['Normal']))
    story.append(Paragraph(f"<b>Confidence Level:</b> {prediction_data['confidence']:.1f}%", styles['Normal']))
    story.append(Paragraph(f"<b>Uncertainty:</b> {prediction_data['uncertainty']:.1f}%", styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Input Parameters
    story.append(Paragraph("Match Conditions & Parameters", heading_style))
    
    # Create input parameters table
    input_table_data = [
        ['Parameter', 'Value'],
        ['Stadium', input_data.get('stadium', 'N/A')],
        ['Weather', input_data.get('weather', 'N/A')],
        ['Pitch Type', input_data.get('pitch_type', 'N/A')],
        ['Match Format', input_data.get('match_format', 'N/A')],
        ['Temperature (°C)', str(input_data.get('temperature', 'N/A'))],
        ['Humidity (%)', str(input_data.get('humidity', 'N/A'))],
        ['Bounce Index', str(input_data.get('bounce', 'N/A'))],
        ['Grass Cover (%)', str(input_data.get('grass_cover', 'N/A'))],
        ['Average Runs', str(input_data.get('avg_runs', 'N/A'))],
        ['Spin Friendly', input_data.get('spin_friendly', 'N/A')],
        ['Seam Friendly', input_data.get('seam_friendly', 'N/A')]
    ]
    
    input_table = Table(input_table_data, colWidths=[2*inch, 2*inch])
    input_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(input_table)
    story.append(Spacer(1, 20))
    
    # Prediction Probabilities
    story.append(Paragraph("Prediction Probabilities", heading_style))
    
    # Create probabilities table
    prob_table_data = [['Pitch Type', 'Probability (%)']]
    for pitch_type, prob in prediction_data['probabilities'].items():
        prob_table_data.append([pitch_type, f"{prob:.1f}%"])
    
    prob_table = Table(prob_table_data, colWidths=[2*inch, 2*inch])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(prob_table)
    story.append(Spacer(1, 20))
    
    # Strategy Recommendations
    story.append(Paragraph("Strategic Recommendations", heading_style))
    story.append(Paragraph(strategy_data['recommendation'], styles['Normal']))
    story.append(Spacer(1, 12))
    
    # Strategy Points
    story.append(Paragraph("Detailed Strategy Points", subheading_style))
    
    for category, points in strategy_data['strategy_points'].items():
        story.append(Paragraph(f"<b>{category}:</b>", styles['Normal']))
        for point in points:
            story.append(Paragraph(f"• {point}", styles['Normal']))
        story.append(Spacer(1, 8))
    
    story.append(Spacer(1, 20))
    
    # Team Composition
    story.append(Paragraph("Recommended Team Composition", heading_style))
    
    # Create team composition table
    team_table_data = [['Role', 'Count']]
    for role, count in team_data.items():
        team_table_data.append([role, str(count)])
    
    team_table = Table(team_table_data, colWidths=[2*inch, 1*inch])
    team_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.darkgreen),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightgreen),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(team_table)
    story.append(Spacer(1, 20))
    
    # Key Insights
    story.append(Paragraph("Key Insights & Recommendations", heading_style))
    
    insights = [
        f"• The pitch is predicted to be <b>{prediction_data['predicted_type']}</b> with {prediction_data['confidence']:.1f}% confidence",
        f"• Weather conditions ({input_data.get('weather', 'N/A')}) and temperature ({input_data.get('temperature', 'N/A')}°C) will significantly impact play",
        f"• {'Spin bowling' if input_data.get('spin_friendly') == 'True' else 'Seam bowling'} is expected to be more effective",
        f"• Target score should be around {input_data.get('avg_runs', 'N/A')} runs based on historical data",
        "• Monitor pitch behavior during the first 5-10 overs to validate predictions",
        "• Adjust strategy based on real-time conditions and match situation"
    ]
    
    for insight in insights:
        story.append(Paragraph(insight, styles['Normal']))
    
    story.append(Spacer(1, 20))
    
    # Footer
    story.append(Paragraph("Generated by Cricket Pitch Intelligence System", 
                          ParagraphStyle('Footer', parent=styles['Normal'], 
                                       alignment=TA_CENTER, fontSize=10, 
                                       textColor=colors.grey)))
    
    # Build PDF
    doc.build(story)
    
    # Get PDF bytes
    pdf_bytes = buffer.getvalue()
    buffer.close()
    
    return pdf_bytes

def create_download_button(pdf_bytes, filename):
    """Create a download button for the PDF"""
    b64 = base64.b64encode(pdf_bytes).decode()
    href = f'<a href="data:application/pdf;base64,{b64}" download="{filename}">📄 Download PDF Report</a>'
    return href

# --- 2b. Intelligent Modules: Strategy & Team Composition ---
def get_strategy_recommendation(pitch_label: str) -> str:
    """Return a short (2–3 lines) tactical note based on predicted pitch behavior."""
    key = (pitch_label or "").strip().lower()
    if "high" in key:
        return (
            "The pitch favors batting. Target aggressive stroke play in the powerplay and keep the run rate high.\n"
            "Bowlers should take pace off—use cutters, slower bouncers, and wide yorkers late."
        )
    if "low" in key:
        return (
            "The pitch is slow and low; batting will be challenging. Prioritize strike rotation and building partnerships.\n"
            "Spinners and change of pace will be effective; keep fields tight to squeeze singles."
        )
    # Balanced / default
    return (
        "Expect an even contest. Assess conditions in the first 3–5 overs before shifting gears.\n"
        "Seamers may find early movement; batters should settle first, then accelerate with intent."
    )


def get_team_composition(pitch_label: str) -> dict:
    """Suggest an ideal XI structure based on predicted pitch behavior."""
    key = (pitch_label or "").strip().lower()
    if "high" in key:
        return {
            "Batsmen": 5,
            "All-rounders": 2,
            "Bowlers": 3,
            "Spinners": 1,
            "Wicketkeeper": 1,
        }
    if "low" in key:
        return {
            "Batsmen": 4,
            "All-rounders": 2,
            "Bowlers": 3,
            "Spinners": 2,  # spin-heavy
            "Wicketkeeper": 1,
        }
    # Balanced / default
    return {
        "Batsmen": 4,
        "All-rounders": 3,
        "Bowlers": 3,
        "Spinners": 1,
        "Wicketkeeper": 1,
    }

def get_strategy_points(pitch_label: str) -> dict:
    """Return structured strategy points for Batting, Bowling, and Fielding."""
    key = (pitch_label or "").strip().lower()
    if "high" in key:
        return {
            "Batting": [
                "Exploit powerplay with hard lengths driven through the V.",
                "Target short square boundaries; keep intent high vs pace.",
                "Use ramps/scoops late; prioritize strike rotation between big hits.",
            ],
            "Bowling": [
                "Take pace off: cutters, slower bouncers, and wide yorkers.",
                "Pack the leg-side boundary riders; challenge batters to hit to the long side.",
                "Vary release and angles; hide the slower ball well.",
            ],
            "Fielding": [
                "Protect hotspots with best boundary riders.",
                "Be proactive with relay throws; save twos into the pockets.",
            ],
        }
    if "low" in key:
        return {
            "Batting": [
                "Value wickets; build partnerships with low-risk singles.",
                "Sweep and use the crease to disrupt spinner lengths.",
                "Target 4s over risky 6s; cash in on loose balls only.",
            ],
            "Bowling": [
                "Attack stumps with change of pace; invite mis-hits to infield.",
                "Use spinners in middle overs; crowd the bat with catching men.",
                "Hit back-of-a-length into the pitch; keep fields narrow.",
            ],
            "Fielding": [
                "Hunt in a ring; deny singles to build pressure.",
                "Sharp catching close-in; be ready for deflections.",
            ],
        }
    # Balanced/default
    return {
        "Batting": [
            "Assess movement for 3–5 overs; then accelerate in phases.",
            "Target matchups (left/right combos) to upset lengths.",
            "Rotate heavily; finish each over with intent.",
        ],
        "Bowling": [
            "New ball: hit the top of off; hold a 4:5 field split.",
            "Middle overs: mix hard length and slower variations based on surface response.",
            "Death: yorkers first plan; slower ball as change-up.",
        ],
        "Fielding": [
            "Adapt ring vs spread based on momentum swings.",
            "Prioritize best arms at long boundaries; protect twos.",
        ],
    }

# Small helper for Strategy tab view state
def _set_strategy_view(view: str) -> None:
    # Deprecated: segmented view removed per request
    st.session_state["strategy_view"] = view

# --- 3. Streamlit UI and Input Collection ---
st.title("🏏 Cricket Pitch Intelligence")
st.markdown("Gain tactical advantage with AI-driven pitch prediction, strategy, and team composition suggestions.")

st.sidebar.header("Match Inputs")
st.sidebar.info("Provide venue and conditions. The model will predict pitch behavior and propose an optimal game plan.")

# Voice Input Section
st.sidebar.markdown("---")
st.sidebar.subheader("🎤 Voice Input")
st.sidebar.markdown("Speak your conditions naturally!")


# Voice input button
if st.sidebar.button("🎤 Start Voice Input", type="secondary"):
    voice_text = get_voice_input()
    if voice_text:
        st.sidebar.success(f"🎯 Heard: *{voice_text}*")
        
        # Parse the voice input
        extracted_values = parse_voice_input(voice_text)
        
        if extracted_values:
            st.sidebar.info("📝 Extracted values:")
            for key, value in extracted_values.items():
                st.sidebar.write(f"• {key.title()}: {value}")
            
            # Check for missing inputs
            all_inputs = ['temperature', 'humidity', 'stadium', 'weather', 'pitch_type', 
                         'match_format', 'bounce', 'grass_cover', 'avg_runs', 'spin_friendly', 'seam_friendly']
            missing_inputs = [inp for inp in all_inputs if inp not in extracted_values]
            
            if missing_inputs:
                st.sidebar.warning(f"⚠️ Missing {len(missing_inputs)} inputs:")
                for missing in missing_inputs:
                    st.sidebar.write(f"• {missing.replace('_', ' ').title()}")
                
                st.sidebar.info("💡 Add missing inputs by saying:")
                suggestions = {
                    'temperature': '"temperature 30°C"',
                    'humidity': '"humidity 70%"',
                    'stadium': '"ground is Eden Gardens"',
                    'weather': '"weather is sunny"',
                    'pitch_type': '"pitch is green"',
                    'match_format': '"T20 match"',
                    'bounce': '"bounce is 3.5"',
                    'grass_cover': '"grass cover 20%"',
                    'avg_runs': '"average runs 300"',
                    'spin_friendly': '"spin friendly"',
                    'seam_friendly': '"seam friendly"'
                }
                for missing in missing_inputs[:3]:  # Show first 3 missing
                    st.sidebar.write(f"  {suggestions.get(missing, '')}")
            else:
                st.sidebar.success("✅ All inputs captured!")
            
            # Store in session state for form population
            st.session_state.voice_extracted = extracted_values
        else:
            st.sidebar.warning("⚠️ No values could be extracted. Try a complete example:")
            st.sidebar.markdown("""
            **"Temperature 30°C, humidity 70%, ground is Eden Gardens, weather sunny, pitch green, T20 match, bounce 3.5, grass cover 20%, average runs 300, spin friendly, seam friendly"**
            """)

# NLP Text Input Section
st.sidebar.markdown("---")
st.sidebar.subheader("📝 Text Report Analyzer")
st.sidebar.markdown("Paste a pitch report or description!")

# Text input for pitch report
pitch_report_text = st.sidebar.text_area(
    "Pitch Report Text",
    placeholder="Enter a detailed pitch report like: 'The pitch at Eden Gardens looks dry with minimal grass cover. Weather is sunny with temperature around 30°C. It's a T20 match and the surface appears to be spin-friendly with good bounce...'",
    height=100,
    help="Enter a paragraph describing pitch conditions, weather, venue, etc."
)

# Analyze text button
if st.sidebar.button("🔍 Analyze Text Report", type="secondary"):
    if pitch_report_text and len(pitch_report_text.strip()) > 10:
        st.sidebar.info("🔄 Analyzing text report...")
        
        # Analyze the text
        extracted_features, confidence_scores = analyze_pitch_report(pitch_report_text)
        
        if extracted_features:
            st.sidebar.success("✅ Text analysis completed!")
            st.sidebar.info("📝 Extracted features:")
            
            for feature, value in extracted_features.items():
                confidence = confidence_scores.get(feature, 0.8)
                st.sidebar.write(f"• {feature.title()}: {value} (confidence: {confidence:.1%})")
            
            # Check for missing inputs
            all_inputs = ['temperature', 'humidity', 'stadium', 'weather', 'pitch_type', 
                         'match_format', 'bounce', 'grass_cover', 'avg_runs', 'spin_friendly', 'seam_friendly']
            missing_inputs = [inp for inp in all_inputs if inp not in extracted_features]
            
            if missing_inputs:
                st.sidebar.warning(f"⚠️ Missing {len(missing_inputs)} features:")
                for missing in missing_inputs:
                    st.sidebar.write(f"• {missing.replace('_', ' ').title()}")
            else:
                st.sidebar.success("✅ All features extracted!")
            
            # Store in session state for form population
            st.session_state.text_extracted = extracted_features
        else:
            st.sidebar.warning("⚠️ No features could be extracted from the text.")
            st.sidebar.markdown("**Try including:**")
            st.sidebar.markdown("""
            • Weather conditions (sunny, cloudy, etc.)
            • Pitch description (green, dry, hard, etc.)
            • Temperature and humidity values
            • Stadium/venue name
            • Match format (T20, ODI, Test)
            • Bounce characteristics
            • Grass cover percentage
            • Spin/seam friendly indicators
            """)
    else:
        st.sidebar.error("❌ Please enter a detailed pitch report (at least 10 characters)")

# Clear text analysis button
if 'text_extracted' in st.session_state and st.session_state.text_extracted:
    if st.sidebar.button("🗑️ Clear Text Analysis", type="secondary"):
        del st.session_state.text_extracted
        st.sidebar.success("Text analysis cleared!")
        st.rerun()

# Show example text reports
with st.sidebar.expander("📋 Example Pitch Reports"):
    st.markdown("""
    **Example 1:**
    "The pitch at Eden Gardens looks dry with minimal grass cover. Weather is sunny with temperature around 30°C and humidity at 70%. It's a T20 match and the surface appears to be spin-friendly with good bounce. The track should offer assistance to spinners."
    
    **Example 2:**
    "Playing at Wankhede Stadium for an ODI. The pitch is green with about 20% grass cover. Weather is overcast, temperature 25°C. The surface looks hard and should provide good bounce. Seamers will be effective early on."
    
    **Example 3:**
    "Test match at MCG. The pitch is flat and dry with no grass. Weather is clear, temperature 22°C. Low bounce expected, typical score around 280. The track will be slow and low, favoring spinners."
    """)

# Additional voice input for missing values
if 'voice_extracted' in st.session_state and st.session_state.voice_extracted:
    all_inputs = ['temperature', 'humidity', 'stadium', 'weather', 'pitch_type', 
                 'match_format', 'bounce', 'grass_cover', 'avg_runs', 'spin_friendly', 'seam_friendly']
    missing_inputs = [inp for inp in all_inputs if inp not in st.session_state.voice_extracted]
    
    if missing_inputs:
        if st.sidebar.button("🎤 Add Missing Values", type="secondary"):
            additional_voice = get_voice_input()
            if additional_voice:
                st.sidebar.success(f"🎯 Additional input: *{additional_voice}*")
                additional_values = parse_voice_input(additional_voice)
                if additional_values:
                    # Merge with existing values
                    st.session_state.voice_extracted.update(additional_values)
                    st.sidebar.success("✅ Additional values added!")
                    st.rerun()
                else:
                    st.sidebar.warning("No additional values extracted")
    
    # Clear voice input button
    if st.sidebar.button("🗑️ Clear Voice Input", type="secondary"):
        del st.session_state.voice_extracted
        st.sidebar.success("Voice input cleared!")
        st.rerun()

# Show comprehensive example phrases
with st.sidebar.expander("💡 Complete Voice Input Examples"):
    st.markdown("""
    **🎯 Complete Examples (All 11 inputs):**
    
    **Example 1:**
    "Temperature is 30°C, humidity 70%, ground is Eden Gardens, weather is sunny, pitch is green, T20 match, bounce is 3.5, grass cover 20%, average runs 300, spin friendly, seam friendly"
    
    **Example 2:**
    "Playing at Wankhede Stadium, ODI match, temperature 25°C, humidity 60%, weather cloudy, dry pitch, bounce 4.0, grass cover 15%, typical score 320, not spin friendly, seam friendly"
    
    **Example 3:**
    "Test match at MCG, temperature 22°C, humidity 80%, overcast weather, hard pitch, bounce is 3.0, grass cover 25%, average runs 280, spin friendly, not seam friendly"
    
    **📝 Individual Input Examples:**
    
    **Temperature:** "30°C", "temperature 25", "temp is 28 degrees"
    
    **Humidity:** "70%", "humidity is 60", "80 percent humidity"
    
    **Stadium:** "Eden Gardens", "playing at Wankhede", "ground is MCG"
    
    **Weather:** "sunny", "cloudy", "overcast", "rainy", "clear"
    
    **Pitch Type:** "green", "dry", "hard", "soft", "flat", "dusty"
    
    **Match Format:** "T20", "ODI", "test match", "twenty twenty"
    
    **Bounce:** "bounce is 3.5", "pitch bounce 4.0", "3.0 bounce"
    
    **Grass Cover:** "grass cover 20%", "15% grass", "grass is 25%"
    
    **Average Runs:** "average runs 300", "typical score 320", "normal score 280"
    
    **Spin Friendly:** "spin friendly", "spinning pitch", "good for spin"
    
    **Seam Friendly:** "seam friendly", "seaming pitch", "good for seam"
    """)


# Quick reference for all inputs
with st.sidebar.expander("📋 All Required Inputs"):
    st.markdown("""
    **Complete list of 11 inputs needed:**
    
    1. **Temperature** (°C): 10-50
    2. **Humidity** (%): 0-100  
    3. **Stadium**: Venue name
    4. **Weather**: sunny/cloudy/overcast/rainy/clear
    5. **Pitch Type**: green/dry/hard/soft/flat/dusty
    6. **Match Format**: T20/ODI/Test
    7. **Bounce** (Index): 1-10
    8. **Grass Cover** (%): 0-100
    9. **Average Runs**: 50-500
    10. **Spin Friendly**: True/False
    11. **Seam Friendly**: True/False
    """)

st.sidebar.markdown("---")

# Arrange inputs into two columns for better layout
col1, col2 = st.columns(2)

# Initialize default values
default_values = {
    'stadium': STADIUMS[0] if len(STADIUMS) > 0 else '',
    'weather': WEATHERS[0] if len(WEATHERS) > 0 else '',
    'pitch_type': PITCH_TYPES[0] if len(PITCH_TYPES) > 0 else '',
    'match_format': MATCH_FORMATS[0] if len(MATCH_FORMATS) > 0 else '',
    'temperature': 30.0,
    'humidity': 50.0,
    'avg_runs': 300.0,
    'bounce': 3.5,
    'grass_cover': 20.0,
    'spin_friendly': 'False',
    'seam_friendly': 'False'
}

# Apply voice input values if available
voice_applied = False
if 'voice_extracted' in st.session_state:
    voice_values = st.session_state.voice_extracted
    for key, value in voice_values.items():
        if key in default_values:
            default_values[key] = value
    voice_applied = True

# Apply text analysis values if available
text_applied = False
if 'text_extracted' in st.session_state:
    text_values = st.session_state.text_extracted
    for key, value in text_values.items():
        if key in default_values:
            default_values[key] = value
    text_applied = True

# Show combined input status
if voice_applied and text_applied:
    st.info("🎤📝 Voice input and text analysis applied to form below!")
    
    # Show source breakdown
    with st.expander("📊 Input Sources"):
        voice_features = set(st.session_state.voice_extracted.keys()) if 'voice_extracted' in st.session_state else set()
        text_features = set(st.session_state.text_extracted.keys()) if 'text_extracted' in st.session_state else set()
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**🎤 Voice Input:**")
            for feature in voice_features:
                st.write(f"• {feature.replace('_', ' ').title()}")
        
        with col2:
            st.markdown("**📝 Text Analysis:**")
            for feature in text_features:
                st.write(f"• {feature.replace('_', ' ').title()}")
        
        # Show overlapping features
        overlap = voice_features.intersection(text_features)
        if overlap:
            st.markdown("**🔄 Both Sources:**")
            for feature in overlap:
                st.write(f"• {feature.replace('_', ' ').title()}")
                
elif voice_applied:
    st.info("🎤 Voice input applied to form below!")
elif text_applied:
    st.info("📝 Text analysis applied to form below!")

with col1:
    st.subheader("Match & Pitch Type")
    stadium_input = st.selectbox("Stadium", STADIUMS, index=STADIUMS.tolist().index(default_values['stadium']) if default_values['stadium'] in STADIUMS else 0)
    weather_input = st.selectbox("Weather", WEATHERS, index=WEATHERS.tolist().index(default_values['weather']) if default_values['weather'] in WEATHERS else 0)
    pitch_type_input = st.selectbox("Pitch Type", PITCH_TYPES, index=PITCH_TYPES.tolist().index(default_values['pitch_type']) if default_values['pitch_type'] in PITCH_TYPES else 0)
    match_format_input = st.selectbox("Match Format", MATCH_FORMATS, index=MATCH_FORMATS.tolist().index(default_values['match_format']) if default_values['match_format'] in MATCH_FORMATS else 0)
    
with col2:
    st.subheader("Numerical & Physical Factors")
    temp = st.number_input("Temperature (°C)", min_value=10.0, max_value=50.0, value=default_values['temperature'], step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=default_values['humidity'], step=0.1)
    avg_runs = st.number_input("Average Runs (Historical)", value=default_values['avg_runs'], step=1.0, help="Average 1st innings score at this venue/format.")
    bounce = st.number_input("Bounce (Index)", value=default_values['bounce'], step=0.1)
    grass_cover = st.number_input("Grass Cover (%)", value=default_values['grass_cover'], step=0.1)
    spin_friendly = st.selectbox("Spin Friendly?", ['False', 'True'], index=0 if default_values['spin_friendly'] == 'False' else 1)
    seam_friendly = st.selectbox("Seam Friendly?", ['False', 'True'], index=0 if default_values['seam_friendly'] == 'False' else 1)

st.markdown("---")

# --- 4. Prediction Logic ---
if st.button("PREDICT PITCH TYPE", type="primary"):
    
    # 1. Create a raw input DataFrame (Order MUST match X_train)
    raw_input_df = pd.DataFrame({
        'Stadium': [stadium_input],
        'Weather': [weather_input],
        'Temperature': [temp],
        'Humidity': [humidity],
        'Pitch Type': [pitch_type_input],
        'Match Format': [match_format_input],
        'Average Runs': [avg_runs],
        'Spin Friendly': [spin_friendly],
        'Seam Friendly': [seam_friendly],
        'Bounce': [bounce],
        'Grass Cover': [grass_cover]
    })

    # 2. Encode categorical inputs using the loaded X encoders
    X_new = raw_input_df.copy()
    for col, le in x_encoders.items():
        # transform() converts the single text input into the trained numerical code
        X_new[col] = le.transform(X_new[col])

    # 3. Encode boolean inputs to 0/1 (must match training encoding)
    X_new['Spin Friendly'] = X_new['Spin Friendly'].map({'True': 1, 'False': 0})
    X_new['Seam Friendly'] = X_new['Seam Friendly'].map({'True': 1, 'False': 0})

    # 4. Predict the encoded class (0, 1, or 2)
    prediction_encoded = rf_model.predict(X_new)[0]
    
    # 5. Convert the number back to the text label using the Y encoder
    prediction_text = y_encoder.inverse_transform([prediction_encoded])[0]

    # --- Results Layout in Tabs ---
    st.success(f"**Predicted Pitch Type: {prediction_text}**")

    probabilities = rf_model.predict_proba(X_new)[0]
    prob_df = pd.DataFrame({
        'Pitch Type': y_encoder.classes_,
        'Probability': probabilities
    }).sort_values(by='Probability', ascending=False)

    tab_results, tab_strategy, tab_team = st.tabs(["Results", "Strategy", "Team"])

    with tab_results:
        # KPI metrics
        top_label = prob_df.iloc[0]['Pitch Type']
        top_prob = float(prob_df.iloc[0]['Probability'])
        uncertainty = float(1.0 - top_prob)
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Predicted", str(prediction_text))
        with col_b:
            st.metric("Top Confidence", f"{top_prob*100:.1f}%")
        with col_c:
            st.metric("Uncertainty", f"{uncertainty*100:.1f}%")

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Class Probabilities")
        chart_df = prob_df.copy()
        chart_df['ProbabilityPct'] = (chart_df['Probability'] * 100).round(1)

        fig = px.bar(
            chart_df,
            x='ProbabilityPct',
            y='Pitch Type',
            orientation='h',
            text='ProbabilityPct',
            color='ProbabilityPct',
            color_continuous_scale=[[0, '#60a5fa'], [0.5, '#22d3ee'], [1, '#34d399']],
            labels={'ProbabilityPct':'Probability (%)', 'Pitch Type':'Pitch Type'},
            height=280,
            template='plotly_dark'
        )
        fig.update_traces(
            texttemplate='%{text:.1f}%',
            textposition='outside',
            textfont_color='#f8fafc',
            textfont_size=14,
            cliponaxis=False,
            marker_line_color='rgba(255,255,255,0.15)',
            marker_line_width=1
        )
        fig.update_layout(
            xaxis=dict(range=[0,100], gridcolor='rgba(255,255,255,0.08)', tickfont=dict(color='#e5e7eb', size=12), title=None),
            yaxis=dict(tickfont=dict(color='#f3f4f6', size=13), title=None),
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            bargap=0.25,
            font=dict(color='#f3f4f6')
        )
        st.plotly_chart(fig, use_container_width=True, theme=None)
        with st.expander("View probability table"):
            # Fancy table with progress bars
            html_rows = "".join([
                f"<tr><td>{row['Pitch Type']}</td>"
                f"<td style='width:55%'><div class='progress-wrap'><div class='progress-bar' style='width:{row['Probability']*100:.1f}%'></div></div></td>"
                f"<td style='text-align:right'><strong>{row['Probability']*100:.1f}%</strong></td></tr>"
                for _, row in prob_df.iterrows()
            ])
            html_table = (
                "<table class='pretty-table'>"
                "<thead><tr><th>Pitch Type</th><th>Confidence</th><th>Value</th></tr></thead>"
                f"<tbody>{html_rows}</tbody>"
                "</table>"
            )
            st.markdown(html_table, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_strategy:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Strategy Recommendation")
        st.info(get_strategy_recommendation(prediction_text))

        # Show all plans (clean view)
        pts = get_strategy_points(prediction_text)
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.markdown("**Batting Plan**")
            st.markdown("\n".join([f"- {p}" for p in pts["Batting"]]))
        with col_s2:
            st.markdown("**Bowling Plan**")
            st.markdown("\n".join([f"- {p}" for p in pts["Bowling"]]))
        with col_s3:
            st.markdown("**Fielding Plan**")
            st.markdown("\n".join([f"- {p}" for p in pts["Fielding"]]))

        st.caption("Adjust plans dynamically based on new-ball behavior and in-game data.")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_team:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Suggested Team Composition")
        comp = get_team_composition(prediction_text)
        comp_df = pd.DataFrame([{"Role": k, "Count": v} for k, v in comp.items()]).sort_values(by="Role")
        html_table = (
            "<table class='pretty-table'>"
            "<thead><tr><th>Role</th><th>Count</th></tr></thead>"
            "<tbody>" + "".join([f"<tr><td>{r['Role']}</td><td>{r['Count']}</td></tr>" for _, r in comp_df.iterrows()]) + "</tbody>" 
            "</table>"
        )
        st.markdown(html_table, unsafe_allow_html=True)
        st.caption("Tune balance for local conditions and player availability.")
        st.markdown("</div>", unsafe_allow_html=True)

    # --- PDF Generation Section ---
    st.markdown("---")
    st.markdown("### 📄 Generate PDF Report")
    st.markdown("Download a comprehensive PDF report with all predictions, strategy, and team composition.")
    
    # Prepare data for PDF generation
    prediction_data = {
        'predicted_type': prediction_text,
        'confidence': top_prob * 100,
        'uncertainty': uncertainty * 100,
        'probabilities': {row['Pitch Type']: row['Probability'] * 100 for _, row in prob_df.iterrows()}
    }
    
    strategy_data = {
        'recommendation': get_strategy_recommendation(prediction_text),
        'strategy_points': get_strategy_points(prediction_text)
    }
    
    team_data = get_team_composition(prediction_text)
    
    input_data = {
        'stadium': stadium_input,
        'weather': weather_input,
        'pitch_type': pitch_type_input,
        'match_format': match_format_input,
        'temperature': temp,
        'humidity': humidity,
        'bounce': bounce,
        'grass_cover': grass_cover,
        'avg_runs': avg_runs,
        'spin_friendly': spin_friendly,
        'seam_friendly': seam_friendly
    }
    
    # Generate PDF
    try:
        pdf_bytes = generate_pitch_prediction_pdf(prediction_data, strategy_data, team_data, input_data)
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Cricket_Pitch_Report_{stadium_input.replace(' ', '_')}_{timestamp}.pdf"
        
        # Create download button
        st.markdown(create_download_button(pdf_bytes, filename), unsafe_allow_html=True)
        
        st.success("✅ PDF report generated successfully! Click the download button above to save your comprehensive pitch analysis report.")
        
    except Exception as e:
        st.error(f"❌ Error generating PDF: {str(e)}")
        st.info("Please try again or contact support if the issue persists.")

else:
    st.caption("Tip: After setting inputs, click Predict to see strategy and team suggestions.")

st.markdown("---")
st.caption("Built with Streamlit • Cricket Pitch Intelligence 🏏")

# Run this app using: streamlit run app.py