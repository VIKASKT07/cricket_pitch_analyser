#!/usr/bin/env python3
"""
Test script for voice input parsing functionality
"""

import re

def parse_voice_input(text: str) -> dict:
    """
    Parse natural language input to extract cricket pitch parameters.
    Example: "Humidity is 70%, temperature 30°C, ground is Eden Gardens"
    """
    extracted = {}
    text_lower = text.lower()
    
    # Temperature patterns
    temp_patterns = [
        r'temperature\s+(\d+(?:\.\d+)?)\s*°?c',
        r'temp\s+(\d+(?:\.\d+)?)\s*°?c',
        r'(\d+(?:\.\d+)?)\s*°?c',
        r'(\d+(?:\.\d+)?)\s*degrees?\s+celsius'
    ]
    for pattern in temp_patterns:
        match = re.search(pattern, text_lower)
        if match:
            extracted['temperature'] = float(match.group(1))
            break
    
    # Humidity patterns
    humidity_patterns = [
        r'humidity\s+is\s+(\d+(?:\.\d+)?)\s*%',
        r'humidity\s+(\d+(?:\.\d+)?)\s*%',
        r'(\d+(?:\.\d+)?)\s*%\s+humidity'
    ]
    for pattern in humidity_patterns:
        match = re.search(pattern, text_lower)
        if match:
            extracted['humidity'] = float(match.group(1))
            break
    
    # Stadium/Ground patterns
    stadium_patterns = [
        r'ground\s+is\s+([^,\.]+)',
        r'stadium\s+is\s+([^,\.]+)',
        r'venue\s+is\s+([^,\.]+)',
        r'at\s+([^,\.]+)',
        r'playing\s+at\s+([^,\.]+)'
    ]
    for pattern in stadium_patterns:
        match = re.search(pattern, text_lower)
        if match:
            stadium_name = match.group(1).strip()
            extracted['stadium'] = stadium_name
            break
    
    # Weather patterns
    weather_keywords = {
        'sunny': 'Sunny',
        'cloudy': 'Cloudy', 
        'overcast': 'Overcast',
        'rainy': 'Rainy',
        'clear': 'Clear',
        'partly cloudy': 'Partly Cloudy'
    }
    for keyword, weather in weather_keywords.items():
        if keyword in text_lower:
            extracted['weather'] = weather
            break
    
    # Pitch type patterns
    pitch_keywords = {
        'green': 'Green',
        'dry': 'Dry',
        'hard': 'Hard',
        'soft': 'Soft',
        'flat': 'Flat',
        'dusty': 'Dusty'
    }
    for keyword, pitch_type in pitch_keywords.items():
        if keyword in text_lower:
            extracted['pitch_type'] = pitch_type
            break
    
    # Match format patterns
    format_keywords = {
        't20': 'T20',
        'twenty20': 'T20',
        'odi': 'ODI',
        'one day': 'ODI',
        'test': 'Test',
        'test match': 'Test'
    }
    for keyword, match_format in format_keywords.items():
        if keyword in text_lower:
            extracted['match_format'] = match_format
            break
    
    # Bounce patterns
    bounce_patterns = [
        r'bounce\s+is\s+(\d+(?:\.\d+)?)',
        r'bounce\s+(\d+(?:\.\d+)?)',
        r'(\d+(?:\.\d+)?)\s+bounce'
    ]
    for pattern in bounce_patterns:
        match = re.search(pattern, text_lower)
        if match:
            extracted['bounce'] = float(match.group(1))
            break
    
    # Grass cover patterns
    grass_patterns = [
        r'grass\s+cover\s+is\s+(\d+(?:\.\d+)?)\s*%',
        r'grass\s+(\d+(?:\.\d+)?)\s*%',
        r'(\d+(?:\.\d+)?)\s*%\s+grass'
    ]
    for pattern in grass_patterns:
        match = re.search(pattern, text_lower)
        if match:
            extracted['grass_cover'] = float(match.group(1))
            break
    
    # Average runs patterns
    runs_patterns = [
        r'average\s+runs?\s+is\s+(\d+(?:\.\d+)?)',
        r'average\s+(\d+(?:\.\d+)?)',
        r'(\d+(?:\.\d+)?)\s+average\s+runs?'
    ]
    for pattern in runs_patterns:
        match = re.search(pattern, text_lower)
        if match:
            extracted['avg_runs'] = float(match.group(1))
            break
    
    # Spin/Seam friendly patterns
    if 'spin friendly' in text_lower or 'spinning' in text_lower:
        extracted['spin_friendly'] = 'True'
    elif 'not spin friendly' in text_lower or 'no spin' in text_lower:
        extracted['spin_friendly'] = 'False'
        
    if 'seam friendly' in text_lower or 'seaming' in text_lower:
        extracted['seam_friendly'] = 'True'
    elif 'not seam friendly' in text_lower or 'no seam' in text_lower:
        extracted['seam_friendly'] = 'False'
    
    return extracted

# Test cases
test_phrases = [
    "Humidity is 70%, temperature 30°C, ground is Eden Gardens",
    "Weather is sunny, pitch is green, T20 match",
    "Temperature 25°C, humidity 60%, bounce is 4.0",
    "Playing at Wankhede, ODI, grass cover 15%",
    "Test match, dry pitch, seam friendly",
    "Humidity 80%, temp 28°C, spin friendly",
    "Ground is MCG, weather cloudy, average runs 320"
]

print("Testing Voice Input Parsing:")
print("=" * 50)

for i, phrase in enumerate(test_phrases, 1):
    print(f"\nTest {i}: {phrase}")
    result = parse_voice_input(phrase)
    if result:
        for key, value in result.items():
            print(f"  {key}: {value}")
    else:
        print("  No values extracted")